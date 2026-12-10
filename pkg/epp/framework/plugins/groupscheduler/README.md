# Group Scheduler

**Type:** `group-scheduler` (Alpha: the EPP needs `--allow-experimental-plugins`)
**Interfaces:** `flowcontrol.FairnessPolicy`, `flowcontrol.SaturationDetector`, `scheduling.Filter`,
`requesthandling.RequestHeaderProcessor`, `requesthandling.PreRequest`,
`requesthandling.ResponseBodyProcessor`, `requesthandling.RequestAbandoned`

An agent session sends a request, waits for a tool call, and sends a longer one: each prompt
extends the last. When more sessions share a pod than its KV cache holds, each session's blocks are
evicted while it waits on its tool call, and its next request recomputes them. The group scheduler
prevents that thrashing: it seats a session on a pod only while the session's prompts fit in the
pod's KV space, keeps the other sessions in a first-come, first-served admission queue, and takes a
seat back only when a waiting session needs the room.

## How it works

- **Sessions and threads.** A session is the requests that carry one agent id; a thread is the
  requests of one thread id inside it (the main conversation, or one sub-agent). Both ids come from
  the `agent-identity` plugin. A request without an agent id is a session of its own, keyed by its
  `x-request-id` header, which a coordinator sends unchanged on every call of a turn. A session is
  admitted as a whole, and each of its threads is seated on one pod.
- **Two spaces per pod.** The *seat budget* is a share of the pod's CPU tier space (0.95 by
  default): room promised to the seated threads for their last prompts, plus their *growth*, the
  length of each one's last response, by which its next prompt is longer. The *GPU budget* is a
  share of the pod's GPU space (0.80 by default), taken by the requests running on the pod. Each
  block counts once, however many prompts include it. Without a CPU tier both spaces have the GPU's
  size.
- **Admission.** The waiting session that joined the admission queue first is seated on the pod
  where it fits, by the fewest tokens the pod's cache does not hold, then the most free space, then
  the pod id. An empty pod takes any session; a pod that has not reported its sizes takes none. When
  the first waiting session fits nowhere, no session behind it is tried.
- **Serving.** On each pod, only the first request in the serving order may go: when it fits in the
  GPU budget beside the requests running there, and the pod is below `maxNumSeqs`. A request that
  does not fit holds the pod, so a large context is never overtaken by small ones; with nothing
  running, any request goes. Across pods, the oldest of the requests that may go goes. A session
  has at most `maxInFlightRequestsPerSession` requests running.
- **Giving seats back.** A seat goes only when room is needed: for the first waiting session, or
  on a pod over its seat budget. At most one goes per dispatch decision: a thread with nothing
  waiting or running for `idleSeconds` first, the longest idle; otherwise a session that has
  completed its `quantum` of requests since it was seated, the longest seated, which leaves as a
  whole. A session that loses its last seat, this way or because its pod is removed, joins the
  admission queue at that moment. Its blocks stay in the pod's cache.
- **Cleanup.** A request counted as running for `runningRequestTimeoutSeconds` is taken as lost and
  stops counting. A session or thread with no seat, nothing waiting and nothing running is
  forgotten `forgetAfterSeconds` after its last activity.

The plugin plays three roles on one state, so their answers cannot disagree. As the fairness
policy, its `Pick` decides which session's request flow control dispatches next. As the saturation
detector, it reports the pool as never saturated, since `Pick` itself holds requests back. As a
filter, it sends each request to its thread's seat. It reads each request's prompt token ids in
`RequestHeader`, before flow control, and hashes them into blocks once.

## Requirements

- **Flow control** with this plugin as the fairness policy and the saturation detector, and a
  request time-to-live of `0s`: with the default of 60 s, a request that waits longer for a seat
  fails.
- **The plugin as a filter** in the scheduling profile of the decode pods.
- **The `agent-identity` plugin.** Configuration loading fails without it.
- **Prompt token ids on every request, before flow control.** The EPP tokenizes after flow control,
  so the plugin reads the ids the request carries: `kv_transfer_params.prompt_token_ids` on chat
  completions, Responses and Messages requests, a token-array completions prompt, or the
  `token_ids` of a generate request (HTTP or `vllm.Inference` gRPC). With the coordinator:
  - a `render` step;
  - for chat completions, Responses and Messages, `forward_prompt_token_ids: true` on the
    `conditional-decode` and `decode` steps;
  - an EPP that trusts the coordinator, with `requestHandler.trustedCallerAuth` or
    `requestHandler.bodyFieldsSanitizationPolicy: trustCaller`; otherwise the EPP drops the ids.
- **Usage on streamed responses**, for growth: `requestHandler.requestStreamUsage: true`, or vLLM's
  `--enable-force-include-usage`.
- **Timeouts above the longest wait for a seat**: the coordinator's `gateway.timeout` and the
  gateway's route timeout.

## Configuration

```yaml
featureGates:
- flowControl
plugins:
- type: agent-identity
- type: group-scheduler
  parameters:
    cpuTierSpaceTokens: 1000000   # optional: else the pod's report, else the GPU space
    maxNumSeqs: 256               # optional: the model server's --max-num-seqs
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
| `cpuTierSpaceFraction` | `0.95` | The share of the CPU tier space the seated threads may take. |
| `maxNumSeqs` | `0` | The model server's limit on running requests. `0`: only the spaces limit a pod. |
| `blockSizeTokens` | `64` | Tokens per block in the scheduler's index. It need not match the model server's block size. |
| `maxInFlightRequestsPerSession` | `64` | Requests of one session that may run at once. |
| `servingOrder` | `leastRecentlyServed` | The order a pod serves its waiting requests in: `leastRecentlyServed`, the session served longest ago first, or `fcfs`, the request that arrived first. |
| `quantum` | `8` | Completed requests, counted from its seating, after which a session may give its seats to a waiting one. |
| `idleSeconds` | `20` | How long a thread with nothing waiting or running keeps its seat before the seat may be given to another. |
| `forgetAfterSeconds` | `3600` | How long a session or thread with no seat and nothing waiting or running is remembered. |
| `runningRequestTimeoutSeconds` | `9300` | How long a request may count as running before it is taken as lost. |
| `cleanupIntervalSeconds` | `60` | How often lost requests and inactive sessions are looked for. |

## Observability

Metrics carry the `plugin` label, the plugin's instance name; the per-pod gauges also carry `pod`.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `llm_d_epp_group_scheduler_seated_blocks` | Gauge | `pod` | CPU tier blocks promised to the seated threads. |
| `llm_d_epp_group_scheduler_seat_budget_blocks` | Gauge | `pod` | CPU tier blocks the seated threads may take. |
| `llm_d_epp_group_scheduler_running_blocks` | Gauge | `pod` | GPU blocks of the running requests. |
| `llm_d_epp_group_scheduler_running_budget_blocks` | Gauge | `pod` | GPU blocks the running requests may take. |
| `llm_d_epp_group_scheduler_seated_threads` | Gauge | `pod` | Threads seated on the pod. |
| `llm_d_epp_group_scheduler_running_requests` | Gauge | `pod` | Requests running on the pod. |
| `llm_d_epp_group_scheduler_admitted_sessions` | Gauge | | Sessions holding at least one seat. |
| `llm_d_epp_group_scheduler_waiting_sessions` | Gauge | | Sessions with a request waiting for a seat. |
| `llm_d_epp_group_scheduler_admissions_total` | Counter | | Sessions seated from the admission queue. |
| `llm_d_epp_group_scheduler_seats_given_up_total` | Counter | `victim`, `trigger` | Seats given up: `victim` is `idle_thread` or `quantum_done`; `trigger` is `waiting_session` or `over_budget`. |
| `llm_d_epp_group_scheduler_untracked_requests_total` | Counter | | Requests that carry no prompt token ids. |
| `llm_d_epp_group_scheduler_reaped_requests_total` | Counter | | Requests taken as lost. It stays at zero unless an end goes unseen. |
| `llm_d_epp_group_scheduler_off_seat_requests_total` | Counter | | Requests sent to a pod other than their seat, which signals a configuration where another plugin chooses the pod. |

Flow control reports how long requests wait in its queue. The plugin logs once when a request
carries no prompt token ids.

## Limitations

- **Text requests only.** A coordinator leaves the prompt token ids out of chat requests with
  images, `echo` or `return_prompt_text`, since vLLM renders those itself. Such requests, and any
  without ids, pass through: the group neither admits them nor counts them in a pod's spaces.
- **One EPP replica.** The state is held in memory.
- **Disaggregated prefill and decode** is not handled: the plugin seats threads on decode pods and
  counts the decode calls.
- On a generate request with images, the image placeholders are hashed without the images' own
  hashes, so two images of the same size after the same text look alike to the index.
