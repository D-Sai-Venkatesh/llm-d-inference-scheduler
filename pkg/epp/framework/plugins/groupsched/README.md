# Group Scheduler

**Type:** `group-scheduler`

The Group Scheduler is a fairness policy that admits requests **per conversation**. It derives nothing itself: the thread-identity plugin reads every request's content, renders it through the model's own tokenizer and publishes a thread id, and this policy seats one *thread* per engine and charges that engine's KV budget with the thread's exact prefill blocks. A thread keeps its seat across turns, so a conversation's KV cache is not thrashed by the turns of other conversations; when several threads want the same engine, they rotate a fixed tenure rather than compete per request.

One plugin instance answers three questions: it is the band's **FairnessPolicy** (which request to dispatch), the **Filter** (which endpoint may serve it — the thread's seat) and the **SaturationDetector** (whether the pool is full). The three answers come from one state, so they cannot disagree.

Registered at **Alpha** stability, so the EPP requires `--allow-experimental-plugins`. Without the flag the EPP refuses to start.

## Why choose this policy?

Consider a pool of two model servers and a workload of multi-turn conversations — coding agents, chat sessions, anything where a later turn re-sends the history of the earlier ones.

**Under FCFS or a load-balancing policy**, consecutive turns of one conversation land wherever has room. Each turn's prompt contains the previous turns' tokens, so the KV blocks a turn just computed are useful to the next turn only if the next turn runs on the same engine. Spread across engines, a warm cache is hit at random, prefill is repeated, and TTFT carries the cost. The scheduler cannot see the difference: every request looks equally cheap.

**Under a prefix-cache or affinity score**, a request is placed where its prefix is likely cached, but placement is still decided per request and nothing bounds how many conversations share one engine. Under load the cache is larger than the KV budget, so every new turn evicts another conversation's blocks; the engines preempt, and the cache the scoring relied on is gone by the time it is used again.

**Under the Group Scheduler**, the unit is the conversation. A thread is seated once, its blocks are charged to the engine's budget for as long as it stays, and its later turns are pinned there. The seat budget (`groupBudgetFraction` of the engine's measured `num_gpu_blocks`) bounds how many conversations an engine holds, so the resident set fits the cache the engines actually have. A thread that has used its tenure (or gone quiet) leaves, and the next waiting thread takes the seat — so a burst of new conversations is admitted in a bounded number of rotations rather than by evicting everything at once.

## What it does

1.  **Tidy**: the pass reconciles its accounting with the requests it can see — a released turn whose window outlived the reap threshold is closed and counted (`anomalies_total{kind="reaped_window"}`), an in-flight turn likewise (`reaped_inflight`), and an engine whose endpoints are gone is torn down.
2.  **Queue**: the heads this pass was handed are reconciled with the shared admission queue. A seated thread's head stays on its engine; an unseated thread's head waits in **one** queue for any engine.
3.  **Derive the cold charges**: each seated thread's un-prefilled tokens (`ColdTokens`) are what it would have to prefill if served now. They feed the cold-start stagger.
4.  **Enforce the budget**: each engine's charged blocks (`ne_blocks`) are brought back under its seat budget by evicting residents in a fixed class order: a **sole oversize** resident is protected (Rule O's engine keeps the one thread it admitted); then a thread **past its rotation tenure**; then a thread with **no queued head**; then one with a queued head **mid-quantum**; then a **running** thread (one already marked exiting). Within a class the victim is the thread with the **oldest last completion**, and a tie breaks on the id — so the choice is reproducible from the trace. Exiting threads keep their blocks until their in-flight requests drain, and enforcement no longer evicts for them.
5.  **Seat waiters**: free budget admits waiting threads, newcomers before returners and then oldest first, with a cold-start stagger: an engine's outstanding cold-entry charge is capped at `(1 − groupBudgetFraction)` of its KV, so a burst of large prompts cannot make every resident prefill at once. **Rule O**: an empty engine admits one oversize head, charging its full exact chain, rather than refusing it — an over-budget counter is recoverable, an idle engine is not.
6.  **Dispatch**: among seated threads with a dispatchable head, the engine with the MOST queued turns per seat wins — an engine with many threads waiting is the one whose seats are most contended, so serving it first keeps the fleet's queues balanced; ties go to the older head. The dispatched turn's chain is charged to that engine in the same critical section as the decision, and the turn is handed to the framework. A head with no engine to serve it — anonymous traffic, a thread whose render produced no tokens, a stack whose capacity has not been measured yet — is served last, in arrival order, unseated and uncharged.

**With a CPU KV tier.** When the engines offload KV to a CPU tier (vLLM's offloading connector), set `tierCapacityTokens` and the CPU becomes a natural extension of the group:

*   **The group is sized by the tier.** The seat budget is `tierBudgetFraction` × the tier, charged exactly as without one (each seat's exact blocks, a shared prefix once). The tier keeps a copy of every block the engine computes, so a member's history is there even when the GPU dropped it, and its next turn reloads instead of re-prefilling.
*   **What runs is sized by the GPU, first come first served inside the group.** A member's oldest queued turn is dispatched only if it fits `groupBudgetFraction` × `num_gpu_blocks` beside the members already running (a shared prefix once). A turn that does not fit waits, and the younger turns of its engine wait behind it. With nothing running, the oldest turn runs whatever its size: a single request is bounded by the engine's `max-model-len`, which the engine sizes to fit its own KV.
*   Everything else is unchanged: quantum, idle S, newcomers first, the cold-start stagger, Rule O. A thread outside the group can be seated on any engine.

Without a tier (`tierCapacityTokens: 0`, the default) the GPU sizes the seats, every member fits the GPU by construction, and nothing waits for the GPU: the one-level policy, decision for decision.

**CPU-residency placement (optional, with a tier).** The seat index forgets a thread when it exits, but the engine's CPU tier does not: a returning thread's history is usually still on the tier of the engine it left. Name an `approx-prefix-cache-producer` instance in `cpuResidencyProducer`, sized to the tier, and placement reads it through the plugin handle:

*   Among the engines where the head **fits**, the one whose tier still holds the most of its prompt (the fewest tokens to really prefill) wins; ties fall to the usual most-free-budget order.
*   When the head fits nowhere, the one eviction the rotation makes anyway is made on the engine where the head is warm, among those with an eligible victim.
*   Nothing else changes: the entry order, the quantum and idle rotation, the cold valve, Rule O and the GPU run gate. The index never admits, waits, evicts or charges; it only orders the engines.

The producer must model the tier: `autoTune: false`, `blockSizeTokens` equal to this plugin's, `lruCapacityPerServer` = `tierCapacityTokens / blockSizeTokens`, and `maxPrefixTokensToMatch: 0` with `maxPrefixBlocksToMatch: 0` (whole prompts). The startup refuses anything else, naming both numbers. It indexes prompt blocks only, which is what the tier stores.

```yaml
- type: approx-prefix-cache-producer
  name: cpu-residency
  parameters:
    autoTune: false
    blockSizeTokens: 64
    lruCapacityPerServer: 87381   # 5592405 / 64
    maxPrefixTokensToMatch: 0
    maxPrefixBlocksToMatch: 0
    syncCrossReplicaState: false
- type: group-scheduler
  name: group
  parameters:
    tierCapacityTokens: 5592405
    cpuResidencyProducer: cpu-residency
```

**The room gate (optional, with a tier).** The seat budget says the seated threads *fit* the CPU tier; it does not make the tier *keep* them — vLLM's tier is an LRU over every block it was handed, seated or not, and a cold prefill's write evicts whatever is oldest, often a seated thread waiting for its turn. With `ownTierIndex` the group keeps its own model of each engine's tier (one block LRU per engine, the residency index's own `TierLRU`, capacity `tierCapacityTokens / blockSizeTokens`), touched at every dispatch; it is also placement's residency read (it replaces `cpuResidencyProducer`). With `roomGate` a head is seated only when what it will **write** (its prompt beyond the tier's resident prefix, plus `roomReserveTokens`) fits the **room** — free capacity plus the run of non-seated blocks at the LRU's eviction end, up to the first seated block — and its whole chain is recorded **at the seat**, so the next head sees the room it took. The cold-entry valve is off under the gate. A room-held head may rotate one eligible member (quantum-complete or idle, as always) out per pass, and only when that member's blocks would make room; a head held `roomHoldMaxSeconds` is seated anyway (`0` = never: it waits until the room opens). With `roomDisplace` the ELIGIBLE members' blocks count as room too (the walk stops only at the first block of a non-eligible member); a head that fits is seated and the eligible members whose blocks its write pushed out are rotated out at once (exit reason `displaced`, blocks booked as `tier_seated_evictions_total{cause="displaced"}`); the room-driven rotation is off. `room_blocker_total{state}` records, once per held head, what held it (running-last / running / between-turns / eligible / none). `quantumDoneLast` orders the turns inside a group while anyone waits outside: members still within their quantum first, quantum-complete members' turns only when nobody else has one queued (nobody waiting: plain oldest-first); `quantum_done_deferred_total` counts the deferrals. `quantumLastTurn` makes the quantum binding while anyone waits outside: at the first chunk of a member's quantum-ending (or later) turn it is marked exiting (its tier blocks become room, its prompt KV being in the GPU by then) and it leaves at the turn's end (`exits_total{reason="quantum-last"}`, `quantum_last_marks_total`); `room_blocker_total` splits running blockers into running (mid-quantum), running-last and running-past. `roomVictims` is the head-driven binding quantum: when the queue's head is held for room, quantum-complete members between turns leave for it (oldest dispatch first, only until their blocks cover its write; `exits_total{reason="quantum-head"}`), each queuing behind the head it left for (under either queue order); the head is admitted once their blocks reach the tail. `fairRotation` (fair.go) is ONE design for who leaves, exclusive with the older rotation switches: eligible = quantum done (Q turns this stay, or running the Q-th past its first token) or idle; the budget takes idle members first, then quantum-done members by the longest time in the group since joining (a removed member's seat budget is free at once — the stay side); the room counts free + non-member + idle + removed blocks and a held head removes only the member at the bottom, if eligible, else waits. `costFairRotation` (needs `fairRotation`) changes only the victim order among quantum-done members: the highest seat time ÷ cost leaves first, cost = the blocks only it holds among staying members + the staying blocks the head's write evicts from the tier tail anyway − those it alone holds there (idle members still first). `fairRotation` also runs UNGATED (`roomGate: false`, own tier index on): the CPU-warm group's admission with the fair, cost-aware victim; `fair_tail_saved_blocks_total` counts the thrash (ungated) or room block (gated) the victims' leaving removed. `sizeWaitOrder` orders the SEATED members' turns at the dispatch gate: a thread's first turn first, then the highest prompt tokens × time waited (strict head-of-line kept; `size_wait_overtakes_total` counts dispatches that overtook an older turn); exclusive with `quantumDoneLast`. `coldValveOff` turns the cold-entry valve off without the room gate (admission is the budget alone, as under `roomGate`). `exit_stay_turns{reason}`, `exit_stay_seconds{reason}` and `exit_stay_blocks{reason}` record every stay's turns, wall-clock seconds and tier blocks at its exit. With `roomDisplace`, `tier_seated_evictions_total` books a non-seat write's eviction of a block whose every holder is eligible as `cause="<cause>-eligible"`, apart from a protected member's. `victimOldestDispatch` orders the eligible victims by the oldest last dispatch (the oldest tier recency); `newcomersFirst: false` makes the shared queue plain oldest-first (a rotation victim then re-queues behind the head that triggered its rotation, never ahead of it).

**Rotation.** A seat is held for `quantum` completed busy periods (a busy period is one turn's work: released, run, settled) or until the thread has been idle for `idleSeconds`. Either makes the resident rotation-eligible — and a seat is only given up when a waiter needs it: the rotation is demand-driven, so an idle fleet keeps its seats. A thread that returns finds its seat if it is still there, and re-enters as a returner if it is not.

**The observed engine wins.** If a request's `PreRequest` reports an endpoint other than the seat, the thread is moved to the observed engine and the blocks are re-seated there (`affinity_violations_total` counts the event). The framework's choice is authoritative about where the request ran; the policy's model follows it.

## Unit of Fairness

**The thread** — one conversation, from thread identity. A thread is one FIFO of turns on one engine, so fairness is per conversation, not per request: a conversation with many short turns does not get a larger share of an engine than one with few long turns, it just uses its seat more often.

*   **Newcomers before returners.** Within a waiter queue, a thread's first turn precedes a returning thread's next turn, and among equals the older arrival goes first. A newcomer is a conversation that has not been served; a returner already has a seat's worth of history on the fleet.
*   **Nothing session-shaped is a unit.** Thread identity reads no session header, and this policy groups threads only by their own id: two threads are two units even when they belong to one client.
*   **The engine is the resource.** A thread's seat is on one engine; the budget it draws from is that engine's. Two engines are two budgets, and a thread does not span them.

## Inputs consumed

*   **Thread identity's attributes**: the thread id (the queue key and the seat identity), the arrival record (first turn or later, and which turn), and the rendered block keys the thread's prompt hashes to.
*   **The rendered tokens**: the block keys are hashed once, at arrival, by thread identity; this policy charges exactly those blocks. It performs no rendering of its own.
*   **Endpoint metrics**: `num_gpu_blocks` and the block size, read from the engine's own metric endpoint once per engine — from the candidate set the detector is handed, not from a timer an operator can see — **the only two things this policy ever takes from vLLM**. No live metric (queue depth, KV utilization, TTFT) enters any decision. The CPU tier's size is the deployment's statement (`tierCapacityTokens`).
*   **Lifecycle events**: an endpoint appearing or disappearing; a request's `PreRequest` (which engine actually served it), its first response chunk (prefill done) and its end of stream.

## Configuration

```yaml
- type: group-scheduler
  name: group
  parameters:
    groupBudgetFraction: 0.95    # the group's share of the engine's num_gpu_blocks
    tierCapacityTokens: 0        # the engine's CPU KV tier in tokens; 0 = no tier
    tierBudgetFraction: 0.95     # with a tier: the seats' share of it
    quantum: 4                   # completed busy periods a seat is held before rotation
    idleSeconds: 20              # silence after which a seat is rotation-eligible
    inFlightCap: 64              # how many of one thread's requests may be in flight
    blockSizeTokens: 64          # must equal vLLM's --block-size and thread-identity's
    inflightReapSeconds: 9300    # a tracked request older than this is closed by the reap
```

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `groupBudgetFraction` | float | `0.95` | Fraction of an engine's measured `num_gpu_blocks` the group may use: the seats without a tier, the running members with one. Must be in (0, 1]. |
| `tierCapacityTokens` | int | `0` | The engine's CPU KV tier in tokens: the offloading connector's `cpu_bytes_to_use` ÷ the model's KV bytes per token. `0` = no tier. Must be ≥ 0. |
| `tierBudgetFraction` | float | `0.95` | With a tier: the share of it the seats may hold. Must be in (0, 1]. |
| `quantum` | int | `4` | Q: completed busy periods a seat is held before it becomes rotation-eligible. Must be ≥ 1. |
| `idleSeconds` | float | `20` | S: silence after which a resident becomes rotation-eligible (it is not going to use its seat). Must be > 0. |
| `inFlightCap` | int | `64` | Maximum in-flight requests of one thread. Must be ≥ 1. |
| `blockSizeTokens` | int | `64` | The engine's KV block size in tokens. Must equal vLLM's `--block-size` and thread identity's `blockSizeTokens`; the startup refuses a disagreement, naming both numbers. |
| `inflightReapSeconds` | float | `9300` | Age beyond which a tracked request is closed by the reap. Must exceed the client's request timeout. |
| `cpuResidencyProducer` | string | `""` | Name of an `approx-prefix-cache-producer` sized to the CPU tier; orders placement by the tokens each engine would really prefill. Requires `tierCapacityTokens`. `""` = off. |
| `ownTierIndex` | bool | `false` | The group owns one CPU-tier block LRU per engine, touched at every dispatch (and, with `roomGate`, recorded at every seat); placement's residency read. Requires `tierCapacityTokens`; exclusive with `cpuResidencyProducer`. |
| `roomGate` | bool | `false` | Seat a head only when its tier write fits the room without evicting a seated block; record its chain at the seat; the cold valve off; room-driven rotation (one per pass, only if it makes room). Requires `ownTierIndex`. |
| `roomReserveTokens` | int | `0` | Held back from the room on every room test. |
| `roomHoldMaxSeconds` | float | `90` | The room gate's last resort: a head held this long (from its first room-held pass) is seated anyway. |
| `newcomersFirst` | bool | `true` | Shared queue order: a thread's first turn before returning threads, then oldest. `false` = oldest first for every head. |
| `victimOldestDispatch` | bool | `false` | Rotation victims (eligibility unchanged) ordered by the oldest last dispatch instead of queued-turn-first then earliest-seated. |
| `disaggregation` | string | `""` | P/D under the group: `"cold-entries"` prefills a seat entry on a prefill pod when its local prefill exceeds `localPrefillTokens` and is at least the CPU-tier prefix a split would recompute (see [Prefill/decode disaggregation](#prefilldecode-disaggregation)). `""` = off, today's behaviour exactly. Requires `coldValveOff`, no `roomGate`, and a residency read when there is a CPU tier. |
| `localPrefillTokens` | int | `0` | With `disaggregation`: the decode engines' prefill chunk (vLLM `--max-num-batched-tokens`). An entry whose local prefill fits one chunk stays local. Required by, and only read by, `disaggregation`. |

The parameters are decoded **strictly**: an unknown key fails the startup instead of being ignored.

### Which parameters to set

Most deployments set **one** of these.

*   **Set `blockSizeTokens` whenever the engine's `--block-size` is not 64.** It is the only parameter that can silently corrupt every cost: the policy charges the block keys thread identity hashed, so a disagreement means every charge is wrong. Both plugins refuse to start if they disagree.
*   **Leave `groupBudgetFraction` alone** unless the engine is shared with something else. `0.95` leaves 5% of the KV for the engine's own working room; the remainder doubles as the cold-start stagger cap.
*   **Set `tierCapacityTokens` only when the engines run a CPU KV tier.** For 98,304 bytes of KV per token and `cpu_bytes_to_use` of 512 GiB it is 5,592,405.
*   **Leave `inFlightCap` alone** unless a single conversation is expected to fan out wider than 64 parallel turns.
*   **`quantum` is a workload choice.** It trades locality for the wait of others: a larger Q keeps a conversation's cache resident longer (better hit rate) and makes a waiting conversation wait longer to be admitted. 4 fits conversational traffic; a fan-out agentic workload with many short conversations wants 1–2.
*   **`idleSeconds` is a workload choice.** Set it above the client's typical gap between turns — a tool call, a human reading — or a conversation's seat is released between its own turns. It is measured from the last activity, not from the last completion.
*   **`inflightReapSeconds` is a safety belt.** Set it above the client's request timeout. It exists for a termination no callback reported; a value below the timeout closes live requests.

### Required wiring

The policy is one plugin but it answers three interfaces, and it needs thread identity beside it. A configuration that omits any of these refuses to start rather than running a degraded policy.

```yaml
apiVersion: llm-d.ai/v1alpha1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: thread-identity
  parameters:
    blockSizeTokens: 64
    tokenProducer:
      modelName: your-model
      vllm:
        url: http://localhost:8000
- type: group-scheduler
  name: group
  parameters:
    groupBudgetFraction: 0.95
    quantum: 4
    idleSeconds: 20
    inFlightCap: 64
    blockSizeTokens: 64
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: group
flowControl:
  defaultRequestTTL: 0s
  maxBytes: "1000000000"
  maxRequests: 5000
  priorityBands:
  - priority: 0
    maxBytes: "1000000000"
    maxRequests: 5000
    fairnessPolicyRef: group
  saturationDetector:
    pluginRef: group
```

*   **`thread-identity` must be in the same config.** Without it every request is anonymous, Pick serves every head through the pass-through, and the stack looks healthy in every outcome metric while nothing is seated.
*   **The band's `fairnessPolicyRef` and the `saturationDetector` slot both name the instance**, and the instance also appears in the scheduling profile as its Filter. One instance behind three references is the supported shape; the loader's DAG validation rejects a reference whose producer sits in a later layer.
*   **The queue limits belong at the maximum** (the defaults shown). This policy decides admission; a flow-control TTL or a byte cap that binds first would deny requests the policy had decided to serve, and the denial would be invisible to it.
*   **`defaultRequestTTL: 0s`** means no queue TTL: a request waits for a seat rather than being dropped, which is the policy's own decision to make.
*   **No `token-producer` plugin is needed.** Thread identity renders the request's tokens itself, through the same upstream tokenizer, at arrival; a second producer in the chain would find the tokens already present.

## Observability

All series are under `llm_d_epp_group_`. Gauges are rendered at scrape from one snapshot; each engine's counters keep their series after the engine is gone, because totals sum them.

| Metric | Type | Labels | Meaning | Healthy reading |
| --- | --- | --- | --- | --- |
| `seats` | gauge | `engine` | seated threads on this engine | between 1 and the budget's capacity; a floor of 0 on a busy stack means nothing is being admitted |
| `ne_blocks` | gauge | `engine` | distinct blocks charged to the engine's budget | ≤ `budget_blocks`; above it is a transient the enforcement pass is correcting |
| `budget_blocks` | gauge | `engine` | the seat budget: `groupBudgetFraction` × `num_gpu_blocks`, or with a tier `tierBudgetFraction` × the tier | constant per engine |
| `run_budget_blocks` | gauge | `engine` | the GPU budget for the running members: `groupBudgetFraction` × `num_gpu_blocks` | constant per engine |
| `running_blocks` | gauge | `engine` | distinct blocks of the members with a turn running (tier only; 0 without one) | ≤ `run_budget_blocks`, except one member running alone or a turn the framework placed on another engine |
| `running_threads` | gauge | `engine` | members with a turn running (tier only; 0 without one) | follows the load |
| `exiting_threads` | gauge | `engine` | threads marked exiting that still hold their seat until their requests drain | returns to 0; a value that persists is a drain that is not happening |
| `exiting_blocks` | gauge | `engine` | the part of `ne_blocks` that belongs to exiting threads | bounded by `ne_blocks` |
| `exiting_oldest_age_seconds` | gauge | `engine` | how long the oldest exiting thread has been on its way out | stays small; only growing means a stuck drain |
| `cold_inflight_tokens` | gauge | `engine` | outstanding cold-entry charge against the stagger cap | ≤ `cold_cap_tokens` |
| `cold_cap_tokens` | gauge | `engine` | derived stagger cap: `floor((1 − groupBudgetFraction) × num_gpu_blocks) × blockSizeTokens` | constant per engine |
| `capacity_missing` | gauge | `engine` | 1 while the engine's `num_gpu_blocks` is unknown | 0 once the metrics arrive; 1 for long means nothing has learned that engine's capacity, so it serves FCFS only |
| `waiters_shared` | gauge | — | heads waiting in the one shared admission queue | the queue depth the policy sees |
| `dispatches_total` | counter | `engine` | dispatches served by each engine's seats; `engine="nocapacity"` counts the pre-capacity pass-through | the served request rate, per engine (a dispatch the policy did not seat is counted under `nocapacity`, not here) |
| `exits_total` | counter | `engine`, `reason` | thread exits by reason: `quantum-complete`, `idle`, `engine-idle`, `budget-idle`, `budget-noqueue`, `engine-gone`, `exiting-drain` | the mix shows whether tenure, silence or a budget rule is doing the releasing |
| `entry_wait_seconds` | histogram | `engine`, `kind` (`new`, `reentry`) | **seat** waits: how long admission made a thread wait, arrival to first seat | p99 well below the client's patience |
| `queue_wait_seconds` | histogram | `kind` (`new`, `returner`, `untracked`) | **queue** waits: dispatch time minus the head's arrival, per request — every dispatched turn, including a seated thread's turn waiting on the in-flight cap or the dispatch order | the wait a request actually experiences; its difference from `entry_wait_seconds` is what the seats cost |
| `dispatched_prompt_tokens_total` | counter | `engine` | prompt tokens of every dispatched turn, summed over a request's prompts | the denominator of the predicted hit rate |
| `predicted_cached_tokens_total` | counter | `engine` | prompt tokens the engine was predicted to hold as a resident prefix, measured read-only **before** the turn's own charge | ratio to the line above is the predicted prefix hit rate |
| `cold_valve_held_total` | counter | `engine` | Pick passes in which the head was held by this engine's cold-entry valve | a rate, not a count: Pick runs at ~1 kHz |
| `run_gate_held_total` | counter | `engine` | Pick passes in which the engine's oldest member turn waited for the GPU (tier only) | a rate; 0 without a tier |
| `anomalies_total` | counter | `kind` | should-be-zero events the policy could not act on (below) | `no_tokens_head` 0, `no_request_id` 0 in practice, `reaped_*` 0 |
| `affinity_violations_total` | counter | `from`, `to` | requests that landed on an engine other than the thread's seat (the thread was rebound) | 0 is the invariant; a value means the placement and the seat disagreed |
| `engine_gone_total` | counter | — | engines torn down by an endpoint delete | follows endpoint churn |
| `residency_placements_total` | counter | `outcome` (`warmest`, `cold-everywhere`, `not-warmest`) | seats by what the CPU-residency index said about the chosen engine | `not-warmest` small: a warmer engine could not take the head (no fit, its valve, no eligible victim) |
| `residency_seat_tokens_total` | counter | `engine`, `kind` (`resident`, `cold`) | seated heads' prompt tokens the chosen engine's tier held vs had to prefill | `resident` ≫ 0 for returners; all `cold` means the index keys do not match the chains |
| `room_held_total` | counter | `engine` | heads the room gate held (once per head) | > 0 under tier pressure; 0 with the gate off |
| `room_forced_seats_total` | counter | `engine` | heads seated by the gate's last resort | small; a steady rate means the room does not open in time |
| `room_rotations_total` | counter | `engine` | members rotated out to make room | read with `room_held_total` (one hold can take several rotations, one per pass) |
| `room_hold_seconds` | histogram | `engine`, `outcome` (`opened`, `forced`) | how long the room held a head before its seat | `forced` ≈ roomHoldMaxSeconds (may include budget-blocked time) |
| `tier_writes_total` | counter | `engine`, `cause` (`seat`, `dispatch`, `passthrough`, `rebind`) | writes into the group's own tier index | `dispatch` ≈ dispatches; `seat` ≈ seats with the gate |
| `tier_seated_evictions_total` | counter | `engine`, `cause` | seated (staying) blocks a tier-index write evicted — the in-group loss the gate prevents, in the index's model | ≈ 0 with the gate (a `dispatch` residue is per-turn deltas) |
| `tier_predicted_cached_tokens_total` / `tier_dispatched_prompt_tokens_total` | counter | `engine` | the own index's prediction at dispatch (before the touch) and its denominator | ratio ≈ the engine's own cached share |
| `tier_index_blocks` | gauge | `engine` | blocks held by the own tier index | ≤ capacity |
| `disagg_entries_total` | counter | `engine`, `kind`, `verdict` | seat entries (`new`, `reentry`) by P/D verdict (`split` = prefilled on a prefill pod, `local`, `no-prefill` = it would split but no dedicated prefill pod is known); only with `disaggregation` | split ≈ cold entries; no-prefill 0 once the prefill pods are up |
| `disagg_split_local_tokens_total` | counter | `engine` | the local prefill the split entries moved off this decode engine, as measured at the seat; only with `disaggregation` | — |
| `disagg_split_prompt_tokens_total` | counter | `engine` | the prompt tokens of the split entries: at most what the prefill pods computed and the engine pulled; only with `disaggregation` | ≥ the local sum; the gap is the split entries' resident prefixes |

**Anomaly kinds.** `no_tokens_head` — one Pick **pass** saw a thread head with no rendered tokens, so it could not be seated or charged; a render failure, and a rate rather than a request count. `no_request_id` — a turn was released for a request with no id; a boundary guard, 0 in practice because the router assigns every request one. `reaped_inflight` / `reaped_window` — a request (or a released window) outlived the reap and had to be closed by it. They are the signals that a termination was never reported, and **`reaped_window` can be non-zero without anything being wrong**: two framework paths (a head finalised but not swept, and a dispatch whose candidate set came back empty after admission) leave a released request with no later hook, so its window simply ages out and the reap closes it. Read them as "how many records the framework did not come back for", not as a leak.

**Span attributes** (set at `PreRequest`, only when the request's span is recording): `llm_d.epp.group.queue_wait_ms`, `llm_d.epp.group.predicted_cached_tokens`, `llm_d.epp.group.prompt_tokens`, `llm_d.epp.group.seat_engine`. Nothing from the response is read for them.

## Prefill/decode disaggregation

A seat **is** KV residency on one decode engine, and every later turn of a seated thread prefills a few
tokens on top of KV that already lives there. So the group splits only the requests that bring no KV:
a seat **entry** (a thread's first turn, or a returner re-seated). Its *local prefill* is the prompt
beyond the larger of the engine's two resident prefixes, the seated blocks and the CPU tier's leading
run. The entry is prefilled on a prefill pod when the local prefill exceeds one prefill chunk **and** is
at least the CPU-tier prefix beyond the seated one. That second test exists because the decode engine
pulls the prompt beyond its GPU hit (one connector loads per request, NIXL first), so a split recomputes
that tier prefix on the prefill pod instead of loading it: a split must save the decode engine no fewer
tokens than it throws away. A re-entry whose tier still holds most of its context stays local. While no
dedicated prefill pod (`llm-d.ai/role` `prefill` or `encode-prefill`) is known, an entry that would split
stays local and is counted as `no-prefill` (a split would fail its request). The verdict is taken at the
seat, before the seat reserves anything, and binds to the head request it was taken for. Everything else
— the queue, seats, budgets, victims, the quantum — is unchanged: a replay with the split on makes the
same decisions as one with it off.

With `disaggregation` on, only decode-role endpoints become engines (`llm-d.ai/role` `decode`,
`prefill-decode`, `encode-prefill-decode`, or no role label: the `decode-filter`'s set), so a prefill
pod never takes a seat, and a decode pod relabelled to prefill stops being one. The loader injects this
plugin's Filter into every profile (it occupies the detector slot). The Filter pins the seat among the
decode-role candidates and never removes a candidate that does not serve decode, so the prefill profile
keeps its prefill pods in any plugin order; when the seat is not among the candidates, the whole set
passes through, as without disaggregation. Keep the roles disjoint: a mixed `prefill-decode` pod is an
engine, and the stock `prefill-filter` also counts it prefill-capable, so it can be picked to prefill
another engine's split.

```yaml
- type: group-scheduler
  name: group
  parameters:
    tierCapacityTokens: 5592405
    ownTierIndex: true
    fairRotation: true
    costFairRotation: true
    coldValveOff: true
    roomHoldMaxSeconds: 0
    claimOrder: "compute"
    disaggregation: cold-entries
    localPrefillTokens: 8192     # the decode engines' --max-num-batched-tokens
- type: decode-filter
- type: prefill-filter
- type: token-load-scorer
- type: max-score-picker
- type: group-split-pd-decider   # reads the group's seat-time verdict; decides nothing itself
  name: split
  parameters:
    groupScheduler: group
- type: disagg-profile-handler
  name: pd
  parameters:
    deciders:
      prefill: split
```

with two profiles: `prefill` = `prefill-filter`, `token-load-scorer`, `max-score-picker`; `decode` =
`decode-filter`, `max-score-picker`. The startup refuses `disaggregation` unless a
`disagg-profile-handler`'s prefill decider is a `group-split-pd-decider` naming this plugin (it cannot see
the profiles: a missing `prefill` profile makes the handler skip the prefill stage). The runner auto-creates an
`inflight-load-producer` (the token-load scorer's input) and an `approx-prefix-cache-producer` (the
handler declares prefix data required for the stock deciders; nothing in this wiring reads it).

The decode engines need a KV connector that pulls from the prefill pods ahead of their CPU tier (vLLM
`MultiConnector` with `NixlConnector` first: one connector loads per request, so a split entry's
CPU-resident part is recomputed on the prefill pod, not loaded). That is the reason for the verdict's
second test.

## Trade-offs

*   **A returner's tail can wait behind newcomers.** Newcomers go before returners by design — a fresh conversation should not starve behind a fleet of established ones — so under saturation a conversation's next turn may wait for an admission while newer conversations are admitted. That is the choice; if returner latency matters more than newcomer fairness, a smaller `quantum` releases seats sooner.
*   **Nothing is admitted until capacity is measured.** Before an engine reports `num_gpu_blocks`, every request is served FCFS and unseated (`dispatches_total{engine="nocapacity"}`, `capacity_missing=1`). The policy cannot size a budget it does not know.
*   **One KV domain per endpoint.** The budget counts blocks on the endpoint it measures. An endpoint whose blocks are shared with another replica, or a deployment where two endpoints front one engine, breaks the model: the policy will over-count and under-admit.
*   **Prefix caching must be on.** The policy charges a thread's full block set and relies on the engine's prefix cache to make a later turn's shared blocks cheap. With `--no-enable-prefix-caching` (or a KV-cache-aware-off engine) the blocks are charged but not reused, so seats cost more than they return.
*   **The state is in-process, one instance per EPP.** Seats, the queue and the block index live in this process; a second EPP replica beside the first keeps its own, so two replicas will make independent admission decisions over the same pool and can each admit up to the full budget. Run one EPP per pool, or size the budget for the number of replicas.
*   **The seat is a prediction, not a reservation.** The engine may preempt a thread, and the observed placement can differ from the seat; the policy follows the observation and counts the violation, but a preemption it cannot see costs a re-prefill it did not budget for.

## Related Documentation

*   [Thread Identity](../threadidentity/README.md): the producer this policy depends on — it defines what a thread is
*   [Fairness Overview](../../fairness/README.md)
*   [Weighted Fair Share](../../fairness/weightedfairshare/README.md): the other fairness policy that divides a band by a declared weight
*   [Flow Control User Guide](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/v1.5.0/site-src/guides/flow-control.md)
