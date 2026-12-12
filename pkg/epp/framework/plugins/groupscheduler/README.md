# Group Scheduler

**Type:** `group-scheduler` (Alpha: the EPP needs `--allow-experimental-plugins`)
**Interfaces:** `flowcontrol.FairnessPolicy`, `flowcontrol.OrderingPolicy`, `flowcontrol.SaturationDetector`,
`flowcontrol.DispatchReservationTracker`, `scheduling.Filter`,
`requesthandling.RequestHeaderProcessor`, `requesthandling.PreRequest`,
`requesthandling.ResponseBodyProcessor`, `requesthandling.RequestAbandoned`

An agent session sends a request, waits for a tool call, and sends a longer one: each prompt
extends the last. When more sessions share a pod than its KV cache holds, each session's blocks are
evicted while it waits on its tool call, and its next request recomputes them. The group scheduler
prevents that thrashing: it seats a session on a pod only while the session's prompts fit in the
pod's KV space, keeps the other sessions in a first-come, first-served admission queue, and takes a
seat back only when a waiting session needs the room or a pod outgrows its space.

## How it works

- **Sessions and threads.** A session is the requests that carry one agent id; a thread is the
  requests of one thread id inside it (the main conversation, or one sub-agent). Both ids come from
  the `agent-identity` plugin. A request without an agent id is a session of its own, keyed by its
  `x-request-id` header, which a coordinator sends unchanged on every call of a turn. A session is
  admitted as a whole, and each of its threads is seated on one pod.
- **Two spaces per pod.** The *seat budget* is a share of the pod's CPU tier space (0.80 by
  default): room promised to the seated threads for their last prompts and the responses they got.
  Seating also keeps room for each one's next *growth*: as much as its last prompt grew (the
  response before it, and what the client added, such as a tool's output), or its last response
  when that is larger. A pod is over its budget only by what its threads hold and the responses they
  got, so their growth fills the kept room before a seat is given up for it. The *GPU budget* is a
  share of the pod's GPU space (0.80 by default), taken by the requests running on the pod. Each
  block counts once, however many prompts include it. Without a CPU tier both spaces have the GPU's
  size.
- **Admission.** Waiting sessions are seated newcomers first (sessions never seated, so that a new
  session's first turn does not wait for sessions that have had a stay; a request without an agent
  id is always one), then in the order they joined the admission queue, each on the pod where it
  fits, by the fewest tokens the pod's cache does not hold, then the most free
  space, then the pod id. An empty pod takes any session; a pod that has not reported its sizes
  takes none. A session that fits nowhere *claims* a pod, the one it is the least short of room on,
  and keeps it until it is seated there: seats are given up for it only on that pod, so it does not
  scatter victims over the pods, and nothing behind it is seated there meanwhile, so smaller
  sessions do not take the room freed for it. Those behind it are seated on the other pods; with one
  pod, or every pod claimed, they wait. New threads that go before it may still be seated there.
- **New threads.** A new thread of an admitted session, such as a sub-agent, is seated the same way,
  only where it fits, and claims a pod when it fits nowhere. It goes before the waiting sessions
  while its session has not completed its `quantum`, and after them once it has, so a session that
  keeps spawning threads cannot keep others out. In its session's queue, requests of threads that
  had a seat when they arrived go before it.
- **Serving.** On each pod one waiting request may go. It is that of the session served longest ago,
  whose blocks are the closest to the eviction end of the pod's cache, unless its write would evict
  the cached blocks of another waiting request: as many blocks as its uncached prompt exceeds the
  cache's free room, from the eviction end. That request then goes first when this saves more of
  the waiting requests' blocks than it puts at risk, while its session is within its `quantum`, or
  whenever no session waits for a seat (*protect-first*). The request chosen goes when it fits in
  the GPU budget beside the requests running there; one that does not fit holds the pod, so a
  large context is never overtaken by small ones, and with nothing running any request goes.
  Across pods, the oldest of the requests that may go goes.
- **Giving seats back.** A seat goes only when room is needed: on the pod claimed by a thread that
  fits nowhere, or on a pod whose seated threads have grown past its seat budget. At most one goes
  per dispatch decision. A thread with nothing waiting or running for `idleSeconds` goes first, the
  longest idle; the asking session's own threads count as idle even with requests waiting, since
  those wait behind its new thread. Otherwise the session with the most requests completed since it
  was seated leaves as a whole, the one seated longer on a tie: for a thread that fits nowhere, only
  a session that has completed its `quantum`, and never the asking one; on a pod over its budget,
  any session, but not the pod's only one. A session that loses its last seat, this way or because
  its pod is removed, joins the admission queue at that moment. Its blocks stay in the pod's
  cache.
- **Requests.** A tracked request is waiting from its arrival until flow control dispatches it, then
  running until its response ends or it is abandoned. A request still running after
  `runningRequestTimeoutSeconds` is taken as lost and stops counting. A session or thread with no
  seat, nothing waiting and nothing running is forgotten `forgetAfterSeconds` after its last
  activity; a session without an agent id, at the next cleanup, which runs every minute.
- **Disaggregated prefill and decode.** With the coordinator's `conditional-decode` step, a turn's
  first call is a probe: a decode call the P/D decider may refuse with a 412 when the seat caches
  too little of the prompt. The turn waits once, at its probe, which takes GPU space on the seat
  when it goes. A refused probe keeps that space for its turn; the turn's prefill call then goes at
  once to a prefill pod, taking no space, and its decode call goes at once to the pod holding the
  space and takes it over, so it pulls the prefilled KV within the lease the prefill pod keeps it
  for. A turn holding space with no call in flight for `idleSeconds` gives it back. Only a served
  probe or decode call counts toward the quantum and sets the thread's growth. Encode calls, and
  prefill calls of a turn that holds no space, pass through untracked. Seats live on decode pods
  only; prefill and encode pods are chosen by their own profiles.

The plugin plays four roles on one state, so their answers cannot disagree. As the fairness
policy, its `Pick` decides which session's request flow control dispatches next. As the ordering
policy, it puts the calls of a turn that holds GPU space first in their session's queue, and orders
the rest first come, first served. As the saturation detector, it reports the pool as never
saturated, since `Pick` itself holds requests back, and counts each request as running when flow
control dispatches it. As a filter, it sends each request to its
thread's seat. It reads each request's prompt token ids in `RequestHeader`, before flow control,
and hashes them into blocks once.

## Requirements

- **Flow control** with this plugin as the fairness policy, the ordering policy and the saturation
  detector of the band, and a request time-to-live of `0s`: with the default of 60 s, a request that
  waits longer for a seat fails. A missing role is not reported by the configuration; the plugin
  logs once when a request reaches a pod without a dispatch reservation. As the saturation detector, the EPP
  also adds it as a filter to every scheduling profile, so listing it in a profile is optional.
- **Room in the band's queues**: requests waiting for a seat count against
  `flowControl.defaultPriorityBand.maxRequests` and `maxBytes` (5000 requests and 1 GB by default);
  raise them to the most requests that may wait at once.
- **One flow-control queue per session**, as the `agent-identity` plugin keys them. A fairness-id
  header without `requestHandler.composeFairnessIDs`, or the `agent-lineage` plugin, puts several
  sessions in one queue; requests of seated threads still go first in it, but a session waiting for
  a seat at the head of a shared queue delays the others behind it.
- **The `agent-identity` plugin.** Configuration loading fails without it.
- **Prompt token ids on every request, before flow control.** The EPP tokenizes after flow control,
  so the plugin reads the ids the request carries: `kv_transfer_params.prompt_token_ids` on chat
  completions, Responses and Messages requests, a token-array completions prompt, or the
  `token_ids` of a generate request (HTTP or `vllm.Inference` gRPC). With the coordinator:
  - a `render` step;
  - for chat completions, Responses and Messages, `forward_prompt_token_ids: true` on the
    `conditional-decode` step, or on the `decode` step without disaggregation; the prefill and
    decode calls after a refused probe use the probe's blocks;
  - an EPP that trusts the coordinator, with `requestHandler.trustedCallerAuth` or
    `requestHandler.bodyFieldsSanitizationPolicy: trustCaller`; otherwise the EPP drops the ids.
- **Usage on streamed responses**, for growth: `requestHandler.requestStreamUsage: true`, or vLLM's
  `--enable-force-include-usage`.
- **Timeouts above the longest wait for a seat**: the coordinator's `gateway.timeout` and the
  gateway's route timeout. With disaggregation the probe carries the wait, and a probe that times
  out fails its turn.
- **With disaggregated prefill and decode:** the coordinator's `conditional-decode` step, and a
  `prefix-based-pd-decider` whose prefix producer covers the decode pods' CPU tier (the
  `approx-prefix-cache-producer` with `autoTune: true` and the default `capacityTiers`), so that a
  thread whose context sits in the tier is not sent to prefill.

## Configuration

```yaml
featureGates:
- flowControl
plugins:
- type: agent-identity
- type: group-scheduler
  parameters:
    cpuTierSpaceTokens: 1000000   # optional: else the pod's report, else the GPU space
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: group-scheduler
  - pluginRef: max-score-picker
flowControl:
  defaultRequestTTL: 0s
  saturationDetector:
    pluginRef: group-scheduler
  defaultPriorityBand:
    fairnessPolicyRef: group-scheduler
    orderingPolicyRef: group-scheduler
requestHandler:
  requestStreamUsage: true
  trustedCallerAuth:
    secretFile: /etc/llm-d/caller-auth/secret
```

| Parameter | Default | Meaning |
|---|---|---|
| `gpuSpaceTokens` | `0` | A pod's GPU KV space in tokens. `0` takes the pod's cache block size times its GPU blocks (vLLM `vllm:cache_config_info`). |
| `cpuTierSpaceTokens` | `0` | A pod's CPU tier KV space in tokens. `0` takes the tier the pod reports (vLLM `vllm:kv_offload_config_info`), else the GPU space. |
| `gpuSpaceFraction` | `0.80` | The share of the GPU space the running requests may take. |
| `cpuTierSpaceFraction` | `0.80` | The share of the CPU tier space the seated threads may take. |
| `blockSizeTokens` | `64` | Tokens per block in the scheduler's index. It need not match the model server's block size. |
| `quantum` | `8` | Completed requests, counted from its seating, after which a session may give its seats to a waiting one. |
| `idleSeconds` | `20` | How long a thread with nothing waiting or running keeps its seat before the seat may be given to another, and how long a turn whose probe was refused holds its GPU space with no call in flight. |
| `forgetAfterSeconds` | `3600` | How long a session or thread with no seat and nothing waiting or running is remembered. |
| `runningRequestTimeoutSeconds` | `9300` | How long a request may count as running before it is taken as lost. |

## Observability

Metrics carry the `plugin` label, the plugin's instance name; the per-pod gauges also carry `pod`.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `llm_d_epp_group_scheduler_seated_blocks` | Gauge | `pod` | CPU tier blocks promised to the seated threads. |
| `llm_d_epp_group_scheduler_seat_budget_blocks` | Gauge | `pod` | CPU tier blocks the seated threads may take. |
| `llm_d_epp_group_scheduler_running_blocks` | Gauge | `pod` | GPU blocks of the running requests and of the turns holding space. |
| `llm_d_epp_group_scheduler_running_budget_blocks` | Gauge | `pod` | GPU blocks the running requests may take. |
| `llm_d_epp_group_scheduler_seated_threads` | Gauge | `pod` | Threads seated on the pod. |
| `llm_d_epp_group_scheduler_running_requests` | Gauge | `pod` | Requests running on the pod, and turns holding space there. |
| `llm_d_epp_group_scheduler_admitted_sessions` | Gauge | | Sessions holding at least one seat. |
| `llm_d_epp_group_scheduler_waiting_sessions` | Gauge | | Sessions with a request waiting for a seat. |
| `llm_d_epp_group_scheduler_admissions_total` | Counter | | Sessions seated from the admission queue. |
| `llm_d_epp_group_scheduler_claims_total` | Counter | | Pods claimed by a session or new thread that fit on no pod. |
| `llm_d_epp_group_scheduler_seats_given_up_total` | Counter | `victim`, `trigger` | Seat give-ups: `victim` is `idle_thread`, `quantum_done` or `mid_quantum` (a session leaving as a whole counts once); `trigger` is `new_thread`, `waiting_session` or `over_budget`. |
| `llm_d_epp_group_scheduler_untracked_requests_total` | Counter | | Requests that carry no prompt token ids. |
| `llm_d_epp_group_scheduler_reaped_requests_total` | Counter | | Requests taken as lost: without an end for `runningRequestTimeoutSeconds`. It stays at zero unless an end goes unseen. |
| `llm_d_epp_group_scheduler_off_seat_requests_total` | Counter | | Requests sent to a pod other than their seat, which signals a configuration where another plugin chooses the pod. |
| `llm_d_epp_group_scheduler_expired_holds_total` | Counter | | Turns whose probe was refused and whose held GPU space was given back after `idleSeconds` with no call in flight: their decode never came. |

Flow control reports how long requests wait in its queue. The plugin logs once when a request
carries no prompt token ids, once when a prefill call arrives while its turn holds no space, and
once when a request reaches a pod without a dispatch reservation.

## Limitations

- **Text requests only.** A coordinator leaves the prompt token ids out of chat requests with
  images, `echo` or `return_prompt_text`, since vLLM renders those itself. Such requests, and any
  without ids, pass through: the group neither admits them nor counts them in a pod's spaces.
- **One EPP replica.** The state is held in memory.
- **A finished session keeps its seats for `idleSeconds`.** Nothing tells the plugin that an agent
  is done, so its seats go only once its threads have been idle that long (or it completed its
  quantum); until then, sessions waiting for that room wait.
- **Growth is an estimate.** How much a thread's next prompt grows is not known ahead; seating
  expects as much as the last one grew. When it grows more, seated prompts can exceed the seat
  budget until the next dispatch decision gives a seat up.
- **Disaggregated prefill and decode needs conditional decode.** Without it, a turn's decode call
  waits like a first call and may miss the prefill pod's KV lease. Prefill pods are not budgeted:
  their model servers queue the prefills they get. With the llm-d-router sidecar instead of the
  coordinator, a turn is one decode call, as without disaggregation.
- On a generate request with images, the image placeholders are hashed without the images' own
  hashes, so two images of the same size after the same text look alike to the index.
