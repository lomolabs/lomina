# Concurrent split batch windows (LAMINA_BATCH_CONCURRENT)

Status: default off; on in the q6-dual and q6-quad profiles. The checks below were written before the GPU runs;
the measured results are in the report.

## What it does

With `LAMINA_BATCH_SPLIT=1`, a batch window whose rows are exactly two slots' runs is recorded as two token groups,
A (the first slot) and B (the second), cut at the slot boundary. The window is captured on one stream in the order

    pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | ...

so the CPU pool computes one group's experts while the GPU runs the other group's mixer and router. Both groups'
GPU work is still serial, and one group's work at one layer is too small to fill the GPU.

`LAMINA_BATCH_CONCURRENT=1` (opt-in, read once) records group B on a lane of its own. A lane is a main stream, its
branch streams, its events, its scratch buffers and its doorbell word. The GPU can then run A's and B's work side
by side. Each lane keeps the order above for its own group: `pre(0) post(0) pre(1) post(1) ...`.

The switch applies only to batch windows (`--batch`) with `LAMINA_BATCH_SPLIT=1` whose layout splits into two groups
(`batch_concurrent_groups`).

- Without `LAMINA_BATCH_SPLIT=1`, the engine prints that the switch is ignored.
- The single-stream path never reads the switch. With `--spec-split`, groups A and B are halves of one sequence and
  B's mixer reads A's K/V and GDN state of the same layer, so they stay on one stream.

With the switch off, both groups are recorded on A's lane, which is the existing set of members. Every stream,
event, kernel and buffer address is then what it was before. Group B's buffers are a separate allocation, made only
when the switch is on, so the window's arena layout does not move.

## Why A and B can run side by side

In a split batch window, A and B are different slots: two contiguous runs of different slot ids, as
`batch_rows_error` and `batch_split_groups` define them.

Each slot owns its own sequence state:

- the GDN recurrence and conv history (`gdn_state`)
- the K/V pools and page table
- the indexer's tail, dead key, pooled keys and block position
- the PLE history
- its index snapshot (`batch_tail_`)

Within one layer, every stateful kernel of the window runs per slot run (`groups()`). Every other buffer of the
window is indexed by token row or by token group:

- per token row: activations, router outputs, mapped rows for the pool, `hit_out`, `ymiss`
- per token group: hit plans, PCIe plan blocks, staging halves, GPU-tier lists, flag B, tier flags

The two groups share these buffers, all read-only during the window:

- weights
- RoPE tables
- the slot pointer table
- the VRAM expert cache
- the residency snapshot `res_`, which is written once at the start of the window

So B's layer l needs nothing from A's layer l. The design note's "B's mixer needs A's mixer of the same layer" holds
only for `--spec-split`.

## Buffers group B gets of its own

The sizes below use the Flash-Next defaults: window 8, k = 10, n_embd 2560, widest projection input 6144, n_ff 640,
hc 4. Each piece is rounded to 256 bytes, as in the arena.

| Buffer | Shared before | Size (bytes) |
|---|---|---|
| q8_1 columns (`xq_`) | quantized inputs of every projection and of the shared expert | 55,296 |
| interleaved copy (`xil_`) | the same, for the multi-token kernels | 104,448 |
| hyper-connection scratch (`grs_`) | block counters and partial sums of `fused_gr_read_multi` | 105,216 |
| grouped-expert scratch (`hit_scratch_`) | gate/up activations of `native_expert_grouped` | 57,856 (262,656 with Hadamard-rotated layers) |
| router block counter (`ring_count_[0]`) | last-block detection of `verify_router` | 256 |
| doorbell word (`m_seq_`) | mapped, 64 bytes | 64 |
| QSA top-k barrier state (`g_topk_sync`) | device global | `g_topk_sync_b`, 8 x 4,360 = 34,880 |

The lane's own allocation is 323,072 bytes of device memory, or 527,872 with rotated layers. The engine prints the
actual figure at start-up. The 64-byte mapped doorbell word is separate. `g_topk_sync_b` is a module global, so its
34,880 bytes exist with the switch off too; the switch-off path never touches them.

The scratch is zeroed when allocated, because the hyper-connection reads' and the router's counters must start at
zero. Each counter resets itself when its last block finishes.

B also gets its own streams: main, side, shs, kst, cps and one per GPU tier. It gets its own events: bfork, bjoin,
pfork, pjoin, iproj, kjoin, cpfork and g2fork. The per-group events `cpjoin_[1]` and `g2join_[1][t]` were already
B's.

## Stream topology and every edge between the lanes

```
origin (= A's main):  inputs, residency fork, PLE fork, embeddings --F--> [A: pre(0) post(0) pre(1) ...] <--J-- head
                                                                    \
B's main:                                                            `--> [B: pre(0) post(0) pre(1) ...] --J-->
```

Each lane forks its own branches (side, shs, kst, cps, g2s) from its own main stream. It joins them back into that
main stream within the same layer, as the single-lane window does.

| Edge | From | To | Why |
|---|---|---|---|
| F | origin after the embeddings | B's main | B reads the window's tokens, steps, positions and `R_` |
| R | `res_ready_` (residency copy on A's shs, forked at the window's start) | B's main, before B's layer-0 router | the router's hit plan reads `res_`; one lane had it only by stream order |
| P | `plejoin_`, the PLE branch beside layer 0 | B's main at layer 1 | B's PLE block reads the PLE rows |
| T1 | each top-k | the next top-k on the other lane | the QSA top-k kernels run in one total order: A(l) before B(l), B(l) before A's next |
| T2 | B's last top-k | the start of A's next layer | no A spin-wait for a later ring is live beside B's top-k (see below) |
| J | B's main after its last layer | origin, before the head | the head reads every token's `R_` |

Edge P has two forms:

- With the PLE branch, B waits for `plejoin_`.
- Without the branch, each lane spins on the PLE flag itself and copies its own rows. A no longer copies all T rows,
  so B never waits for A's layer 1.

The CPU handshakes are not graph edges: they go through the host (H). Each lane's router rings that lane's doorbell
word (`batch_ring_word`), and the host serves the rings in the fixed order `(0,A) (0,B) (1,A) (1,B) ...`. That order
is why the host-to-device flags can stay single words that only grow: the CPU rows' flag and the PCIe plan's flag
A. Each lane's waits compare with `>=` on its own absolute ring numbers.

The host writes a group's mapped rows and plan block for layer l only after that group's own router of layer l rang.
That router runs only after the group's post(l-1), which consumed the previous ones. This is the same argument as
the single-lane window, applied to each lane.

### Graph capture

- Every stream joins the capture through an event recorded on a capturing stream: B's main through F, and B's
  branches through forks from B's main.
- Every branch of B is joined into B's main within its layer: bjoin, pjoin, kjoin, `cpjoin_[1]`, `g2join_[1][t]`.
  Their last records are all waited on by B's main.
- B's main is joined into the origin by J before `cudaStreamEndCapture`.
- An event is waited on only if it was recorded earlier in the same capture: the top-k edges are skipped until the
  other lane has recorded one.

## Every spin-wait in the window, and why none can deadlock

Device-side spin-waits are `wait_flag_ge`: one thread polling a mapped word with `__nanosleep`. The only device
barrier is the multi-block QSA top-k.

| Spin-wait | Where | Raised by |
|---|---|---|
| S1 PLE rows flag (`m_pleflag_ >= 1`) | `ples_` beside layer 0, or each lane's main at layer 1 | the host, after reading the PLE rows and before waiting for any ring (`release()` on failure) |
| S2 CPU rows (`m_flag_ >= ring(l,g)`) | lane g's cps, forked after g's router of layer l | the host, after serving ring (l,g) |
| S3 PCIe plan (`m_flagA_ >= ring(l,g)`) | lane g's main in post(l,g) | the host: the pool's publish or the empty fallback, while serving (l,g) |
| S4 PCIe DMA landed (`m_flagB_[g] >= ring(l,g)`) | lane g's main in post(l,g) | a host function on the copy stream once the copy engine landed the blobs, or the host directly |
| S5 GPU tier rows (`m_flag2_[g][t] >= ring(l,g)`) | lane g's g2s[t], forked after g's router of layer l | tier t's GPU (its rows-out kernel), or the host when the share did not go out |
| B1 top-k barrier (`query_barrier`) | `block_topk_multi_kernel` on lane g's side stream | the query's own thread blocks |
| H1 doorbells | host, one word per lane | each lane's router, last block |

The following are host spins outside the graph and are unchanged:

- the split head's handoff, after J
- the GPU tiers' last-layer wait
- the prediction wait, which only exists in one-group windows

Last-block counters do not wait for anything. These are the router's `ring_count`, the hyper-connection reads'
counters and the argmax counter. They are per lane, so two concurrent launches never count each other's blocks; the
argmax counter is used by the head alone, after J.

Let k be the first ring the host has not yet served.

1. **Spinners for served rings finish without this GPU.** Every flag of a ring before k has been raised by the
   host, or will be raised without any work on this GPU's SMs: S4 needs only the copy engine, S5 only the tier
   GPUs or the host, and S1 is raised before any ring. Such spinners can only delay other work.
2. **The host never waits for anything but its rings.** Each ring word is written only by its own lane's routers,
   and its value only grows. Ring k = (l,g) needs:
   - lane g's work up to its router of layer l, which depends only on flags of rings before k
   - ordinary kernels
   - possibly a top-k of the other lane, through T1 or T2

   That top-k sits in the other lane before any of its spinners for rings >= k: B's top-k of layer l-1 needs only
   B's rings up to (l-2,B), and A's top-k of layer l needs only A's rings up to (l-1,A). Both are before k. The
   dependency graph therefore has no cycle through the host. A spinning kernel never waits, through the host, on
   work queued behind another spinning kernel whose ring is k or later.
3. **A spinner waiting for a ring after k ("blocked") belongs only to the lane that is not k's group, and only to its
   next ring.** A lane's spinners for ring r start only after its own router for r rang, and its next router waits
   (through its post) for r's CPU rows. Blocked spinners are single-thread blocks, at most 2 + n_tiers of them: S2,
   S3 or S4, and S5. Ordinary kernels still find room.
4. **The top-k barrier (B1) is the one kernel whose thread blocks wait for one another.** Its grid is at most
   `SMs x blocks per SM`, the residency of an otherwise empty GPU.
   - T1 chains every top-k of both lanes, so two never overlap. Each lane also has its own barrier state:
     `g_topk_sync` for A and `g_topk_sync_b` for B, through a second instantiation of the same kernel.
   - While any top-k runs, no blocked spinner exists. Lane X has not rung layer l yet (its router comes after the
     top-k), and its post(l-1) has consumed ring (l-1,X).
   - If X = A, B's router of layer l waits for B's top-k of layer l, which waits for A's (T1).
   - If X = B, A's whole layer l+1 waits for B's top-k of layer l (T2).

   So every spinner live beside a top-k waits for a ring the host can serve without this GPU's progress (1). All of
   the top-k's blocks become resident, the same condition as the single-lane split window. There, the other group's
   S2 for a ring that already rang can be live beside a top-k.
5. **Graph edges (F, R, P, T1, T2, J) are dependencies, not spin-waits.** Each points from earlier to later in the
   order of 2., so they add no cycle.

Nothing had to be serialised beyond the QSA top-k (T1, and T2 for the reason in 4).

## Why every value stays bitwise unchanged

- Lane B records exactly the launches the single-lane split window records for group B, with the same arguments.
  Only the stream, the scratch pointers, the doorbell word and the top-k barrier bank differ.
  - The scratch buffers are intermediates that each group writes before it reads them within its own launch
    sequence. Their content depends only on the group's inputs.
  - Every piece is 256-byte aligned, as in the arena.
  - No kernel's arithmetic or launch shape depends on these addresses.
- No kernel reads both groups' rows except those before F (inputs, embeddings) and after J (head, argmax, sampling),
  which are unchanged.
- The two slots share no mutable state: see "Why A and B can run side by side".
- The host serves the rings in the same order with the same inputs, so the CPU pool computes the same rows.
- The PCIe share, staging halves and GPU tiers are per group, as before.
- The top-k selection does not depend on its barrier bank. Bank 1 is zero-initialised state used exactly like
  bank 0, and each launch's last block clears it.
- Without the PLE branch, each lane copies its own PLE rows from the same mapped rows.

## Checks listed before the GPU runs

- Capture and instantiation of the two-lane graph on a real device, including that CUDA accepts B's branches being
  joined into the origin through B's main stream.
- Bitwise parity of LAMINA_BATCH_CONCURRENT=1 against LAMINA_BATCH_SPLIT=1 alone and against the unsplit window,
  greedy and sampled.
- That `block_topk_multi_kernel<0>` compiles to the same instructions as the former non-template kernel. It is the
  same source with `g_topk_sync` chosen at compile time.
- The speed-up. The estimate was about 0.66 ms per layer instead of 0.78 ms, which is not measured.
- Interaction with adaptive expert moves that are not `--deterministic-adapt`. Those are timing-dependent with or
  without this switch.

## Two slot runs per group (LAMINA_BATCH_SPLIT_MULTI)

With `LAMINA_BATCH_SPLIT=1`, a window of exactly two slots splits at the slot boundary. `LAMINA_BATCH_SPLIT_MULTI=1`
extends that to windows of three or four slots: two token groups of whole slot runs, cut at the run boundary that
balances the rows (`batch_split_groups`; a tie goes to the earlier boundary). Unset, a window of three or four slots
stays one group, as before; the four-argument `batch_split_groups` is unchanged and a test checks the two forms agree
on every layout of up to eight rows.

Why every token's arithmetic is unchanged:

1. A group is a contiguous range of whole slot runs; its code is the code of an unsplit window over that range. Every
   stateful operation walks the group run by run (`groups(tb, te, ...)` in `Verifier::run`: the indexer append, the
   block scores, the top-k, the K/V append and the attention), each with that run's own session. Dense operations see
   the group's rows; each row count T has its own parity-tested instantiation.
2. Slots share no mutable state (the list above), and the two groups hold disjoint slots.
3. The window keeps exactly two groups, so the ring order, the doorbell words (`batch_ring_word`), the host's row
   ranges, the plan capacity and lane B's scratch (carved for the window's largest T) are the two-group ones.
4. With `LAMINA_BATCH_CONCURRENT=1`, a group's top-k kernels of a layer run one after another on its lane's side
   stream with the lane's barrier bank; the wait for the other group's last top-k (`topk_done_`) is made before each
   of them (the same event again, harmless), and the group's own `topk_done_` is recorded after its last one. The
   order stays A(l: its runs) -> B(l: its runs) -> A(l+1), so no two grid-barrier top-k kernels overlap.

## First come, first served slot admission (`LAMINA_QUEUE_FIFO=1`)

- Without it, requests waiting for a batch slot (all slots busy; `max_queue` > 0) wake on `slot_cv_` and the first to
  take the control lines claims the freed slot: the order is arbitrary (queue probe: 3 of 3 trials out of
  submission order on q6-dual).
- With it, each request takes an arrival number as it reaches the engine (`generate_batched`), before it waits for the
  control lines. That wait (`ctl_`, a timed mutex polled in 0.5 s slices by `take_control`) has no order guarantee:
  requests that arrive while an admission reads its prompt win the lines in whatever order the mutex wakes them (on
  macOS libc++ the poll phase decides, engine_queue_fifo_test; the host's glibc order is not verified). The first
  version (9f311ff4) numbered a request only after it held the lines, so that order became the queue's (queue probe:
  2 of 3 trials out of order, exactly the ones where three waiters arrived during a holder's prompt
  read).
- From its arrival until it holds a slot or the solo path, a request is a contender (`SlotContenders`,
  `src/server/slot_queue.hpp`, under `slot_mu_`). Only the oldest contender may claim a free slot, and a claim is made
  only with the control lines held. A contender that may not claim yet, or finds no free slot, waits on `slot_cv_`
  without the control lines and takes them again only once it may claim, so the ones behind it no longer take the
  lines on every wakeup. Claiming wakes the others: the next can take a second free slot at once.
- A request goes solo (engine idle) only if no other request contends. A request that needs a slot again later (a
  solo leg stopped because another arrived, a slot the engine refused, #1994) contends with the number it came with,
  so it stays ahead of every later arrival and a decoding stream never waits behind a newcomer's prompt read. A
  request that leaves at any point (cancel, queue deadline, engine error, also while it waits for the control lines)
  gives its place up in a destructor. A waiter that skips the control lines still checks once a second that the
  engine is alive (#1012), as `take_control`'s wait does.
- It takes precedence over `LAMINA_ADMIT_SHORT_FIRST`: with both, slots go in arrival order (a shorter request may
  still take the control lines first, finds it may not claim, and gives them back). A read that gave way (`BYIELD`,
  not on Flash-Next: `batch_prompt_yield=0`) keeps its slot and is not a contender.
- Which slot the oldest contender gets is unchanged (`pick_slot`: the slot holding its conversation, else an empty
  one, else the least recently used; it returns some free slot whenever one is free). Output is unaffected: the BGEN
  line, its prompt and its sampling keys are the same; only the time and the slot of the admission change.
- Admit line (`LAMINA_ADMIT_LOG`, default on; `0`: off), one per admission, printed after `slot_mu_` is released and
  while the claimer holds the control lines (so the lines come in claim order):
  `[lamina] admit: claim=<n> arrival=<n> ticket=<n> slot=<b|solo> leg=<k> ahead=<n> waited_ms=<ms> prompt=<tokens>
  fifo=<0|1> correlation=<id>`. `claim`: the engine-wide admission order. `arrival`: the order requests reached the
  engine. `ticket`: the order they began to wait for a slot (0: found one at once). `leg`: 2 and up for a stopped
  solo leg's continuation or a refused slot's retry. `ahead`: older requests still without a slot (0 with the switch
  on; above 0 shows an overtake with it off). `correlation`: the public `lamina_correlation_id` of the stream, so a
  client joins the line to its request. The bookkeeping behind it runs with the switch off too, and changes nothing.
- Tests (CPU): `engine_queue_fifo_test` drives the real engine code against a scripted batch engine: waiters that
  arrive while an admission holds the control lines (the phase at which the lines come free swept over 6 rounds),
  slots full, the front waiter's deadline and a cancel, a solo leg promoted when another request arrives, a deadline
  and a cancel at the control lines, and the engine ending while requests wait; it checks the BGEN order and one admit
  line per admission. Against 9f311ff4 its first scenario is out of order in 5 or 6 of 6 rounds; with this version in
  none (macOS, clang: 10 runs, and 3 under ThreadSanitizer without a race report). `engine_queue_fifo_test --off` runs
  the scenarios with the switch unset (no order asserted). `slot_queue_test` covers the order itself.
- GPU test: the queue probe, read from the admit lines (claim order of every request in a trial, holders
  included) rather than from first-token order.

## A non-finite fault on concurrent lanes, and `LAMINA_BATCH_CONCURRENT_MIN_ROWS`

**The fault.** A test run (build `d175f877`, near32k + multi, 3 streams at T0) reproduced a non-finite fault. `LAMINA_BATCH_NANSCAN` placed it the same way every time:
- the first QSA layer, layer 3;
- group B's first row (window row = the cut);
- windows of three one-row slot runs, cut 1: group A holds one row, group B two slots of one row each;
- positions 567 to 1,683.

Bisection:

| `LAMINA_BATCH_CONCURRENT` | `LAMINA_BATCH_SPLIT_MULTI` | Result |
|---|---|---|
| off | on | 5 clean runs |
| on | off | 5 clean runs. A three-slot window is not split then, so these runs had little concurrent exposure, and the two-slot case is not cleared |
| on | on | faults |

A replay of a faulting window once came out finite and wrong (docs/FLASH_BATCH.md, "Recovering from a non-finite batch window"). It is not known whether the fault can also leave an untouched window finite and wrong.
- The fault is sticky. One window was non-finite in its first run and both replays, against a base rate of about one window in 3,000. Either that window's data, or state the first run left and the replays' restore does not cover, keeps it failing.
- A finite-wrong replay has two readings: the race leaving values finite that time, or a replay of poisoned state.

The mechanism was not found at first. `LAMINA_BATCH_NANSCAN=2` names the first stage that goes non-finite in each run of a window: compare the first run's with each replay's. The per-row, per-group and per-lane buffers in the table above were checked again, and so were the top-k barrier state, which these positions never use (one chunk a query), and the attention scratch's sizing.

**Found and fixed.** Both lanes quantized their expert input rows into one shared buffer: rows of 2,920 and
2,720 bytes overlapped by 200 bytes for each row of the cut, so one lane could overwrite the head of the other group's
rows. Commit 66 in
[PATCHES.md](PATCHES.md) gives the second lane its own buffer. With it, 338 answers with both lanes on came out
with 0 wrong, 391 checked in all, and `flash_batch_test` asserts that the two lanes' byte ranges never overlap.

**The interim gate.** `LAMINA_BATCH_CONCURRENT_MIN_ROWS=R` (opt-in, 2..8; unset or 1: as before) records a split window on two lanes only when every slot run in it holds at least R rows (`batch_runs_at_least`). Otherwise both groups go on A's lane, as without `LAMINA_BATCH_CONCURRENT`.
- The decision depends on the layout alone, the window graph's key. `record_window` and the host's ring words in `run()` make it from the same rows, so it is the same every time.
- A window on one lane computes the same values as on two: the arms with `LAMINA_BATCH_CONCURRENT` off gave the reference hashes.
- With R = 2, every layout of the observed fault class (a one-row slot run in either group) runs on one lane.
- A spec-2 window whose slots all carry a draft (2 rows or more each) keeps both lanes.
- A profile at --spec 1 then never runs concurrently: its cost is "multi on, concurrent off".

Test: `batch_runs_at_least` in `tests/program/flash_batch_test.cpp`.

## Falling back to one lane (`LAMINA_BATCH_NAN_FALLBACK=1`)

Opt-in. It needs `LAMINA_BATCH_NAN_RECOVER=1`; without it the switch is ignored, and the engine prints that it is. Unset: no fallback.

**What it does.** A non-finite window ends every slot of it (docs/FLASH_BATCH.md, "Recovering from a non-finite batch window"). If that window ran on two lanes, the process also turns the lanes off for good (`Verifier::batch_one_lane`):
- Every later split window records both groups on lane A, as with `LAMINA_BATCH_CONCURRENT` off.
- The cached slot-layout graphs are dropped. Each layout is captured again on one lane when it next runs, with the same split, cut and groups.

The server runs each ended request again from its prompt, with its delivered tokens checked one for one. The engine logs one line per fallback:
```
lamina batch fallback: window W was non-finite on two lanes: every split window runs on one lane from now on (LAMINA_BATCH_NAN_FALLBACK; N layout graphs dropped, captured again on one lane); its slots run again from their prompts
```
Each BDONE carries the process's count (`nan_fallbacks=`). The server shows it in `/v1/status` under `nonfinite.fallbacks`, next to `failures`, `resumes` and `resumes_verified`. That block exists only with `LAMINA_BATCH_NAN_RECOVER` on.

A fault on a window that ran on one lane has no fallback left: its slots run again, and the rules of `LAMINA_BATCH_NAN_RECOVER` apply. A second fault within 256 windows of the last one fails closed, since one lane has no known fault to blame. A later one ends its window again.

**Why turn off the lanes, and not raise `LAMINA_BATCH_CONCURRENT_MIN_ROWS` or turn off `LAMINA_BATCH_SPLIT_MULTI`:**
- One lane is the only setting whose runs at the fault's exposure were clean. That run's arm with `LAMINA_BATCH_CONCURRENT` off ran three-slot one-row windows for 5 runs at T0 and gave R. Its split windows and cuts were the lane path's, and only the lanes differed.
- `LAMINA_BATCH_SPLIT_MULTI` off still runs two-slot windows on two lanes, and that case was not cleared when this was written: the test runs had little such exposure.
- The minimum-rows gate is still being measured, and it would keep multi-row windows on two lanes, where the fault's mechanism was not known when this was written (it is found and fixed; see above).
- One lane also keeps every window's split and cut, so the CPU pool and the GPU tiers see the same groups as before.

**Why the outputs stay byte-identical:**
1. **A split window on one lane computes what it computes on two.** Lane B records exactly the launches a one-lane window records for group B, with the same arguments. Only the stream, the lane's scratch pointers, the doorbell word and the top-k barrier bank differ ("Why every value stays bitwise unchanged", above). The fault run's arms with the lanes off gave the reference hashes, the same as the lane path's clean runs.
2. **A request run again from its prompt is a fresh request.** Its slot's sessions are read from position 0 (`session_zero` resets the GDN state, K/V, indexer and PLE history). Its pass decodes the same positions with the same sampling: T0, its own seed, or the server's seed for the pass, so Philox(seed, position) draws the same numbers.
3. **The client never sees a changed token.** The server checks the delivered tokens one for one and does not send them again. A difference ends the request with an error, not a changed stream.
4. **Nothing of the faulting window was committed or printed.**
5. **The switch moves nothing until a fault.** It is read once, the lanes stay as configured, and graphs are dropped only at a fallback.

**What it does not cover.** A fault that leaves a window finite and wrong is not caught, by this or by `LAMINA_BATCH_NAN_RECOVER`. The fault above was of that kind at its cause, the shared buffer, which commit 66 fixes; this fallback stays as a guard.

Test: `fallback_scenario` in `tests/program/flash_batch_test.cpp`. It drives the real `NanRecovery` against a mock lane path that fails persistently in three-slot windows from window 40 on, while the one-lane path is clean, and its harness plays the server. It checks:
- one fallback;
- every slot of the window runs again with its delivered tokens checked;
- every request ends with exactly the clean run's tokens;
- no fatal line;
- a fourth request is then served by the same scheduler.

A clean run with the same harness gives the same tokens with no fallback.

**Operator message.** A batch engine that failed closed after non-finite logits now says so in its death note: a numerical fault, not memory. It no longer gives the RAM hint (`LaminaEngine::death_note`, from the fail-closed record's error).
