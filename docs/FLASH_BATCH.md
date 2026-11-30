# Flash-Next batch serving

This opt-in path is on in the q6-dual and q6-quad profiles. CPU protocol controls and host syntax checks alone do not establish CUDA correctness, GPU capacity, model quality, vision parity or throughput; the GPU results are in the report.

Use `--serve --batch 4 --max-context 262144 --kv int8 --spec 1` with the normal native model, profiled expert-cache and prefill options for the target-only reference. `--spec N --mtp DIR` (N >= 2) lets each slot verify up to N - 1 MTP drafts per window. Active slots share the eight-row verifier fairly (8 / active rows each, its own token included); the drafter's chain stops at the slot's share, and a draft is committed only while it equals the target's own pick, so the committed tokens are the target-only tokens. Four slots draft one each, two slots up to three each, one slot up to seven. An explicit `--prefill CHUNK` sets the prompt scheduling quantum; if omitted in batch mode it defaults to 512. The prompt-buffer fitter can reduce a requested chunk when buffers do not fit; `INFO prefill_chunk=` reports the effective value.

Every slot owns its full-context KV/index state, GDN state, PLE history/token window, image position table, sampling seed/history, and MTP state. Immutable trunk weights, PLE table, RoPE angle table, expert pool/cache, verifier scratch and prompt scratch are shared. The dense/expert window processes all active rows together. Stateful operations process each contiguous slot group independently; commit keeps only that slot's accepted prefix. A layout-specific graph cache keeps the 24 most recently used slot/draft layouts.

Without a switch, MTP keeps its own copy of the immutable runtime weights in each slot, alongside independent KV and scratch. `LAMINA_BATCH_MTP_SHARE=1` (commit 25 in [PATCHES.md](PATCHES.md)) lets every slot use slot 0's draft weights and draft head. No MTP, no tail-routing or approximation settings are required for the four-slot reference.

All requested full-context sessions are allocated and zeroed before `READY`; failures refuse startup rather than reduce the requested slot count or context. Allocation categories appear in `INFO` lines. At 262144 cells with INT8 KV, the four trunk session arenas with one shared RoPE angle table total 15450360832 bytes (14.3893 GiB), before model weights, expert caches, shared verifier/prefill buffers, MTP, CUDA context or graph overhead. This is a static source calculation; native allocation remains unqualified. MTP runtime weight bytes depend on the exact `DIR` files. `mtp_accounted_bytes` sums the drafter's existing byte counter; late full-head logits and residual staging are reported separately.

The existing `GEN`/`GENI`, `BGEN`/`BGENI`, `T`, `BT`, `PP`, `DONE`, `BADM`, `BDONE`, `STOP`, `BSTOP` and `QUIT` protocol is used. During a prompt read, every decoding slot gets one shared decode window between chunks. `BSTOP N` settles only slot N after its current window. Maximum intervals between scheduler turns appear as `scheduling_max_gap_ms` on `BDONE`; these are native scheduling intervals, not client delivery latency. The C++ server preserves the field in its request figures.

Batch slots currently start each admission fresh: `slot_cache=0`. Two opt-in switches keep what a slot read (text only, never after a non-finite or engine error, not with `LAMINA_BATCH_KV_GROW`): `LAMINA_BATCH_SLOT_RESUME=1` continues a slot whose sessions hold exactly the start of a prompt; `LAMINA_BATCH_TURN_REUSE=1` keeps turn checkpoints per slot (`LAMINA_BATCH_TURN_REUSE_DEPTH`, 1 to 4, default 1; 2 also keeps the previous turn's, for an edited last message, at twice the memory), the sessions' fixed-size state (`session_ckpt_*`: GDN recurrence and conv history, indexer tail, spare key, open pooled row and block position, PLE history and token window; 118,069,308 bytes on Flash-Next) at the last `<|im_start|>` of a prompt the slot read, in host buffers allocated before `READY` (`INFO turn_reuse=<depth>`, `INFO turn_ckpt_bytes=`). The prompt read ends a chunk there. A later prompt that agrees with the slot's tokens up to and including a checkpoint's `<|im_start|>` restores it and reads only from there; the K/V cells below it are the slot's own. With turn reuse, `DONE` field 8 and `BDONE reused=` give the prompt tokens not read again, a read that ends before decoding (cancelled, or `max_new=0`) keeps what it read, and the server admits a lone request into the slot that holds its conversation instead of the solo path (slot 0). Without it the engine and the server print and choose exactly as before the switch existed: `flash_batch_test` compares every protocol line of its scenarios (timing figures aside) with what ebf99df6's scheduler prints (`tests/program/flash_batch_baseline.inc`). Partial prompt admission yielding, prompt splitting, draft dumps and suffix lookup are unsupported together with this path. `batch_prompt_yield=0` prevents the server from issuing unsupported `BYIELD` requests. Use target-only solo mode for `score=` diagnostics. Public request correlation is a separate server concern.

### Decode windows inside a prompt chunk (`LAMINA_PREFILL_YIELD_MS`)

Default off; 500 in the q6-quad profile. Without the switch a decoding slot waits for a whole prompt chunk of another slot's read. One `--prefill` chunk is 65,536 tokens in the q6 configs: about 21-23 s on q6-dual (read from the progress lines, not a measured gap) and 120.7 s with `LAMINA_KV_NEAR_CELLS=4096` (the fillers' measured gap). That is the decoding slots' `scheduling_max_gap_ms`.

`LAMINA_PREFILL_YIELD_MS=Q` (milliseconds, > 0) lets the decoding slots in while a chunk is read. At the chunk's safe points (`Prefill::between`) the prompt path asks whether any slot decodes. If one does, it waits for its own queued GPU work, and the scheduler runs one window of the decoding slots once their last window is Q ms old. The safe points are before each layer after the first, before each of a layer's 2,048-token sub-chunks after the first, and before a layer's routed experts. There are none while the chunk's PLE rows are read on their thread (layer 0 and the start of layer 1). The reading slot is never in such a window. The stderr line `slot N read T prompt tokens with W decode windows inside its chunks (D ms of them)` counts them.

**More windows per safe point (`LAMINA_PREFILL_YIELD_WINDOWS=N`, `LAMINA_PREFILL_YIELD_SHARE=p`; with the yield only).** These set how much of a read the decoding slots get; scheduling only.
- At a safe point where a window is due, the scheduler runs up to N windows back to back (1 to 64, default 1: one window, as before). The second and later ones run only while a slot still decodes.
- With p (0 < p < 1, default off), the later ones also stop once this chunk's windows have taken p of its time so far. Set N high and p to the share wanted (for example N=16, p=0.5). With N=1, p does nothing.
- The first due window always runs, so the gap bound is unchanged. A decoding slot's gaps now fall only between safe points; the windows of one safe point follow each other like windows between chunks.
- Why the period alone is not enough: one run (build `d175f877`, near 4K with the stage) gave the peers 6-11% of their rate at both Q=250 and Q=500, with one window of about 45 ms about every 0.45 s. A layer's routed-expert phase has no safe point inside it, so a period below about one layer's time (about 0.4 s for a 60K chunk) yields no more often.
- Cost: the prompt time grows by the windows' time, `D` in the stderr line. Each window gives each decoding slot its 1-2 tokens. Peers get about N times the share at N windows a safe point, or about p of the read with the share set.
- Where a read's time goes (`LAMINA_PREFILL_TIMING=1`, counters only, with or without the yield): after each prompt chunk, a stderr line `slot N prompt chunk P+T timing: ...` gives:
  - the chunk's wall time, as take (adaptive join, loan) + run + refill;
  - from CUDA events on the prompt stream: the GPU spans of the dense steps (up to each layer's routing), the routed experts, the gaps between them, and the tail (last write, drafter K/V);
  - the stream's idle across the wanted safe points, sub-chunk ones and layer or expert ones;
  - the host's waits at those points, the time in the windows, and the bubbles (idle less windows);
  - the routing waits;
  - how late each layer's copies ahead landed after its experts began.

  Nothing scheduled, read or computed changes; unset, no event, clock or line.
- `LAMINA_PREFILL_YIELD_COPY_FIRST=1` (timing only): the safe point before a layer comes after the layer's copies ahead are queued (`ExpertRunner::prefetch_begin`, `Prefill::Between::after_copies`). They then land during a window there instead of after it. Without it the point waits for the previous layer's experts, runs the window, and only then queues the next layer's copies. The copies are the same blobs into the same places, decided from the same frozen residency; only their start moves. It pays only where copies ahead land late, as `copies ahead late` in the timing line shows.
- Exactness: each window is the same `step()` as one alone. It covers the same active slots, the same fair share and drafts, and the lent experts on the CPU (`--expert-math exact`). `Drive::frozen` holds for all of them, and the reading slot's M-RoPE table is set once after the last. The K/V stage (`LAMINA_KV_FAR_STAGE`) is the prompt path's buffer in the loan: no window reads it, and the frozen tiers write nothing into it, however many windows run. `LAMINA_BATCH_STATS` counts the gaps between one safe point's windows as decode gaps: no prompt work ran between them. After the last, the chunk's work is marked again.

Why the outputs stay the same:

- The scheduler cuts the same chunks, and `ops.prefill` reads each one with the same launches, order and inputs. The prompt path's arithmetic does not depend on time or on which experts are resident: MMQ batches are formed by expert id and row count, and an expert held, copied ahead or streamed differs only in where its bytes are read. Chunk sizes stay as they are, because MMQ's launch geometry (tile width, stream-k grid and fixup) follows the rows a launch holds.
- A window inside a chunk runs while the prompt path holds its loan of expert-cache slots. `SlotLoan::lend` marks them not resident, so the window computes those experts on the CPU. Under `--expert-math exact` that is bit-identical to the GPU.
- The tiers stage, pump, admit and rank nothing during such a window (`Drive::frozen`). No copy can land in a lent slot, and no resident that the chunk reads in place can move.
- After the window, the reading slot's M-RoPE table is set again.

The switch is refused (prompt chunks run whole) without `--expert-math exact`, with `LAMINA_BATCH_KV_GROW`, and with the prompt path's second-GPU share, helpers or `--prompt-split`.

Cost, from source arithmetic (not measured): each window inside a chunk is a window of the decoding slots, with the lent experts on the CPU. That is slower than a window between chunks, an estimated 55-70 ms with three slots, against the 49 ms measured for the windows of a long-prompt test case. On top of that come the host waits at sub-chunk points while slots decode, estimated at 1-3%. They do not hold up the copies ahead: the main GPU's are all queued at each layer's start (`ExpertRunner::prefetch_begin`). The reading request's prompt time grows by about w/Q + 0.03: about +10% at Q=1000 and +16% at Q=500. A decoding slot's longest gap is about Q plus the longest stretch between safe points, plus one window. The longest stretches are a layer's expert phase, layers 0-1 (both GDN, so no host-tier K/V reads there), and a chunk's end with the lent slots' refill (about 0.6 s).

Unset, or Q <= 0: `FlashBatchOps::prefill_yield` stays empty and the scheduler calls `ops.prefill` exactly as before. `flash_batch_test`'s ebf99df6 transcripts still pass. `flash_batch_yield_test` checks the scheduler's side with fake operations:

- the same chunks;
- the same per-slot tokens and lines;
- no reading slot in a window;
- a slot that ends, a read cancelled, and a window that fails inside a chunk;
- the gates.

With the other switches of the series:

- `LAMINA_KV_FAR_STAGE=1` (docs/KV_TIERS.md, "Far stage"): a window may run between the sub-chunks of a staged QSA layer, while the stage holds that layer's K/V and the chunk's new cells are not yet stored back. The stage is the prompt path's own buffer, carved from the same loan: `set_kv_stage(kv_stage_pays(from, n))` comes before `pbuf.take`, so the lent, not-resident slots cover it, and without a loan it sits in the prompt path's own allocation. A window reads no expert from it, the frozen tiers write nothing into it, and only the reading slot's own state lacks the chunk's cells until the store. The reading slot is never in a window, and its turn checkpoint is taken after the chunk. The load, appends, attention and store are the same launches in the same stream order, with the stream drained at each safe point.
- `LAMINA_QUEUE_FIFO=1` (server, docs/CONCURRENCY.md): it orders admissions, not windows. A window inside a chunk may end a stream (`BDONE`) and free its slot mid-read, as a window between chunks could. The oldest contender claims that slot once the reading request gives the control lines back at its `BADM`, so the order is unchanged. FIFO takes precedence over `LAMINA_ADMIT_SHORT_FIRST`, so with both a short prompt that arrives after a long one still waits for the long one's whole read (`BYIELD` is not on Flash-Next).
- `LAMINA_BATCH_STATS=1`: windows inside a chunk are counted with the others of their active-slot count, with the lent experts on the CPU. The `slot N read ...` line gives how many there were. After such a window the adapter marks prompt work again (`BatchGapClock::prompt`), so a `gap` never holds a stretch of the chunk. `flash_batch_combined_test` checks that, and that it would fail without the mark. Counters only: no value changes.

CPU controls run with `ctest -L cpu` when configured with tests, or directly:

```sh
BATCH_TEST_OUTPUT=build/flash_batch_test
c++ -std=c++20 -O1 -g -Wall -Wextra -Werror -pthread -Iinclude \
  tests/program/flash_batch_test.cpp src/program/serve_io.cpp -o "$BATCH_TEST_OUTPUT"
"$BATCH_TEST_OUTPUT"
c++ -std=c++20 -O1 -g -Wall -Wextra -Werror -pthread -Iinclude \
  tests/program/flash_batch_yield_test.cpp src/program/serve_io.cpp -o "$BATCH_TEST_OUTPUT-yield"
"$BATCH_TEST_OUTPUT-yield"
```

The test uses fake model operations. It checks four active slots, four/eight row layouts, accepted/rejected proposal groups, per-slot cancellation while peers complete, isolated token histories/seeds, bounded prefill scheduling, mock image admission and malformed/context-exceeding input. Checks remain active in Release builds. Cancellation uses per-request epoch snapshots: malformed slot IDs are ignored, later admissions cannot erase an active slot's cancellation, and requests queued after an earlier cancellation start fresh. It does not execute CUDA or an image encoder. Native CUDA build, four simultaneous full-context text/vision runs, target-only/MTP parity, request cancellation and 40 tok/s per stream were still open when this was written; the report has the GPU results.

A numerical batch failure emits a request-scoped terminal record for every affected live request before the engine exits. Only slots whose own verifier rows contain non-finite logits get `finish=nonfinite`; peers and an unrelated admission get `finish=error`. The optional hex-encoded terminal error field preserves the original numerical message without classifying messages by substring. The server maps numerical records to EngineNonFinite and peer aborts to EngineDied. The request counters therefore distinguish actual numerical failures from peers canceled by engine loss. Multiple bad verifier rows are collected, not just the first. This is fail-closed termination, not per-slot recovery.

## Batch window counters (`LAMINA_BATCH_STATS=1`)

Diagnostics only, default off. With the switch unset nothing is created, counted or printed, and no extra clock or CUDA call runs. With it on, the engine adds `lamina batch stats` lines to stderr each time a request ends; BDONE, the HTTP figures and every computed value are unchanged. The pure bookkeeping is `include/lamina/core/batch_stats.hpp` (test: `tests/core/batch_stats_test.cpp`, CPU only).

One line per active-slot count `s` that ran a window since the previous print:

| Field | Meaning |
|---|---|
| `windows`, `rows/w`, `split` | windows, rows a window, share split into two token groups |
| `window`, `pool`, `wait`, `other` | ms a window: wall, CPU pool (host), host waiting for a router doorbell (GPU on the critical path), the rest (staging, head, sync) |
| `gap (n)` | ms from a window's end to the next one's start (commit, drafts, scheduler), counted only when no prompt chunk ran between them and the gap is under 50 ms (a pause between requests is not a gap) |
| `commit`, `draft` | ms per commit (`commit_slot_prefixes`) and the slots' summed draft time per counted gap (`MtpDrafter::ms_draft`) |
| `rings/w`, `cpu_experts/w` | pool calls and distinct CPU (layer, expert) pairs a window |
| `cpu_entries/expert`, `cpu_nt` | rows a CPU expert served, and the histogram of 1..8 rows (totals over the windows) |
| `vram_*`, `tier_*`, `pcie_groups/w` | the same for the main GPU's cache hits, the GPU tier (second GPU) and the PCIe share |
| `pool busy` | the draining threads' time inside their drains over (threads x phase time) |
| `spin` | ms a window that fused down parts waited for their expert's h |
| `steal` | NUMA-split parts taken from the other node's queue |
| `GB/s`, `per busy thread` | expert bytes the pool computed per ms of pool time, and per ms a thread spent draining |

A `layouts` line lists the most frequent window layouts as `s<slots> T<rows> cut<first row of group B>` with their count and mean window ms. A `graphs` line gives the slot-layout graph cache since start: windows, misses (each captures a graph), re-captures (misses of a layout held before), evictions, captures (including the single-stream graphs), mean capture ms, cached layouts, layouts seen, and the least free VRAM right after a capture. Each capture also prints its own `lamina batch stats: the N-token capture took ...` line.

Cost when on: two clock reads per pool thread per phase, one per waiting down part, a 36-entry histogram per pool call, and `cudaMemGetInfo` after each graph capture. The pool and dispatch counters only time and count the same tasks in the same order; `numa_test` checks that a timed fused layer gives the untimed layer's bytes.

## Overlapped commit and drafts (`LAMINA_BATCH_CYCLE=1`)

Opt-in, default off, MTP only (ignored without `--mtp`). Between two windows the engine commits every slot's accepted rows and then drafts each slot's next proposals. Off, both are serial per slot:
- each slot's commit ends with a wait on the verifier's stream (`Verifier::commit_slot_prefixes`);
- each slot's draft copies the window's rows on the main stream, waits for the copy, launches the drafter's round and waits for it (the one-phase adapter `ops.draft`).

That is about 1 ms per slot per cycle outside the window: an estimate from the one-slot rows (no ramp), which `LAMINA_BATCH_STATS`'s `gap`, `commit` and `draft` columns measure.

On, a window's step (`FlashBatchServe::step`) does this:
1. It decides, with the loop's own test, which slots go on: the new token is not a stop, the slot is under its length, and it is not cancelled.
2. It starts those slots' drafts (`FlashBatchOps::draft_begin`). The adapter sets the slot's mrope table and chain limit, and calls `MtpDrafter::draft_launch`, which copies the window's rows to the drafter's staging and launches the round graph on the drafter's own stream, without waiting.
3. It commits. Each slot stages from a pinned block of its own and the verifier waits once for all slots (`Verifier::set_batch_cycle`).
4. In the usual loop, in slot order, it takes each draft (`draft_end`: `MtpDrafter::draft_collect` waits for that drafter only, runs the chain's steps as before, and keeps what `ops.draft` keeps).

The rounds of the slots and the commit then run side by side on the GPU, and the host launches the commit while the rounds run.

Why every value is unchanged:
1. **Committed tokens.** A draft is committed only while it equals the target's own pick after the row before it (`flash_batch.hpp`, the `keep` loop), and sampled rows draw `Philox(seed, pos)`. So no draft value, timing or order can change a committed token or a sampled draw.
2. **Draft values.** `MtpDrafter::draft` is exactly `draft_launch` then `draft_collect`: the same CUDA calls in the same order. Each drafter has its own stream, K/V state, mapped staging, scratch (argmax, router counter, expert groups, proxy scratch) and graphs. It shares only weights that are read-only once loaded (`LAMINA_BATCH_MTP_SHARE`: dense, experts, draft head, proxy) and the session's rope table, which nothing writes. The round reads only its staging (copied from the window's final rows, which the window completed and nothing writes before the next window), its own state, those weights and the token embedding. None of the drafter kernels spin on a flag or use the QSA top-k grid barrier (`g_topk_sync`). The only process-wide device scratch, `qsa.cu`'s legacy step upload, has no caller outside `qsa.cu`, and the other statics in the kernel files are per-device attribute caches or constant tables (checked over the callees of `record_front`, `record_rest`, `mtp_select` and the commit). So running rounds side by side, or beside the commit, cannot interleave state. A hang is not expected (no cross-stream waits), but the first GPU run of this switch is a new concurrency pattern: four drafter streams beside the commit, and a first capture of a round while other rounds run.
3. **Copy order.** The row copy now runs on the drafter's stream ahead of its round. Stream order gives the guarantee that the host's wait on the main stream gave before.
4. **Commit kernels.** They are unchanged, on the same stream in the same slot order. The device block they read (`commit_`) is rewritten only by the next slot's upload, which the stream orders after them. The per-slot pinned host blocks remove the only reason for the per-slot wait: the host rewriting the one staging block before the copy had read it. The commit writes only the slots' trunk states (GDN state and conv, indexer tail, PLE history), which no draft reads. The drafts write only drafter state, which the commit does not read.
5. **mrope table.** It is a host-side pointer passed to kernels at launch or capture. The adapter sets the slot's table before the round (whose first launch may capture) and again before the collect (a chain step may capture). This is what `ops.draft` does once for both.
6. **Decisions and protocol lines.** The begin test is the loop's `why` test made earlier. A cancel only ever turns on, so the loop can differ from it in one way only: a slot it finds cancelled after its draft began. That draft is ended and dropped, and the slot finishes as before, a cancel arriving a few microseconds later than the one-phase path sees it. Error paths fail at the same slot with the same message: a failed begin is reported where that slot's draft would have failed, after its tokens are printed. A failed commit, end or out-of-range count ends every begun draft first.

`flash_batch_test` runs these with a two-phase mock built from each scenario's one-phase draft, and checks that the transcripts are equal and that every begin is ended exactly once, before the commit / after it / in slot order:
- the 4-slot scenario;
- 5 multi-draft scenarios, including an out-of-range count;
- 5 edge cases: plain, a cancel during the commit, a failed begin, a failed end, a failed commit.

`test_batch_mtp_adapter.py` compiles the two-phase adapter block (from `ops.draft_begin` to the `LAMINA_BATCH_CYCLE adapter end` marker) against fixtures, under ASAN and UBSAN. It checks:
- the copy goes to the drafter, with the main stream never touched;
- the chain limit and the kept-prefix clamp;
- the mrope table at both halves;
- the failure paths.

The one-phase block is unchanged. Not yet run on the GPU.

With `LAMINA_BATCH_STATS=1`, `draft` counts each round from its launch to its collect, overlap included, and `gap` still measures the whole host time between windows: the gain shows as a smaller `gap`.

## The CPU pool's prefetch distance (`LAMINA_KQ_PREFETCH_BYTES`)

With `LAMINA_KQ_PREFETCH=1` the AVX2 expert kernels (`kq_avx2.cpp`: Q6_K, Q4_K and Q8_0 gate/up, Q5_1 and Q8_0 down) hint each weight block's lines 4096 bytes ahead. `LAMINA_KQ_PREFETCH_BYTES=N` sets that distance for a sweep:
- 64 to 65536, rounded down to a cache line;
- unset, or not a number in range, it stays 4096; an invalid value is reported once on stderr.

It is read on first use, like `LAMINA_KQ_PREFETCH`. A prefetch is only a hint: the loads, the dots and their order do not change. `kq_parity` checks the kernels bit for bit at 0, 4096 and 16384 bytes, and checks the variable's rule. The pool's rate per busy thread (`LAMINA_BATCH_STATS=1`) shows whether a distance helps under the pool's own load.

## Finer down parts in the fused pool (`LAMINA_POOL_DOWN_SPLIT=K`)

Default off (1). With `LAMINA_POOL_FUSED=1` and K = 2, 3 or 4, `run_fused_native` cuts each expert's down rows into K times as many parts as its gate/up rows (`fb = K * fa`; `fa = ceil(3 * threads / n)` as before). Nothing else changes: the queue order (each node's gate/up parts, then its down parts), the stealing, and which h each down part reads. The engine prints one line at start when it is on.

**Why.** A fused ring ends with down parts. Each thread stops when it finds no part left, and the ring ends when the last running part ends, so the threads' idle at the end is about half a down part each.

`LAMINA_BATCH_STATS`'s pool counters, for 4 slots on near4k + stage + multi (build `4261750c`), where the sampled four-slot runs show busy 93% and spin about 4.2 ms/w:
- 7% of the 16 threads' phase time is idle, about 2.4 ms/w of wall time.
- `spin` is the time down parts wait for their expert's h, **summed over the 16 draining threads**: 4.4 ms/w is 0.27 ms of wall time, under 1% of the pool. It is the dependency at the switch from gate/up to down parts: a thread claims a down part of an expert whose last gate/up part is still running, and no other part of its queue is ready.

A model of the ring (a small simulation, not shipped: Poisson(7) CPU experts per ring, half per node, 8 threads per node, the host 25 us late after submit2, stolen parts at 0.72 of the local rate) reproduces those counters: busy 93.3%, spin 3.9 ms/w, steal 16%. Its results:

| Change | Pool, ms/w |
|---|---|
| Down parts twice as fine | -0.66 to -0.84 (2% of the pool) |
| Down parts 3 or 4 times as fine | No further gain |
| A thread with an unready down part runs a part of the other queue first | +0.5 (worse: the down part finishes later, and the extra part is remote) |

Steal (16-18%) is the balancer for each ring's random split of experts between the nodes; only placement could reduce it.

**Exactness.** Every down row is computed by the same kernel from the same quantized h; the down kernels (`kq256_rows`, the `tq`/IQ rows, ggml's `vec_dot`) loop row by row. Today's cut already changes with every layer's expert count (fb from 1 to 48), and the T0 hashes are independent of it.

`numa_test` ("fused layer, finer down parts = as before") checks the bytes. It runs x2 and x4 with the two node queues and x3 with one, on 40 layers of 12 experts and 18 layers of 1, 2 and 5 experts. The formats are UD-Q6_K_XL's (Q6_K gate/up, Q8_0 down: the AVX2 rows with the prefetch), with 1-3 tokens per expert. They are compared with the plain single queue, bit for bit.

Build and run (host): `cmake --build <build> --target numa_test && <build>/numa_test`. The GPU arm is an earlier run's switch set plus `LAMINA_POOL_DOWN_SPLIT=2`. Compare ms per CPU expert and `pool busy` on the same cases. Case-to-case variance is larger than the expected gain: the temperature-0 four-slot run (busy 87%, spin 10.2) against the sampled four-slot runs (93%, 4.2).

## Finding a non-finite batch row (`LAMINA_BATCH_NANSCAN=1`)

Diagnostics only, default off. With it unset nothing is read or printed.

When on, every verify-window pool call checks two things for a NaN or an infinity (`core/nan_scan.hpp`, test `tests/core/nan_scan_test.cpp`):
- the FFN input rows it takes, as the GPU's mixer and router made them: the router's Q8_K rows' block scales, or the float rows the host quantizes for Q8_0 layers;
- the rows its CPU experts wrote.

The window's first finding is kept. A window whose logits are non-finite, or whose pool saw a non-finite row, prints one line on stderr, then the engine fails closed as before:

```
lamina batch nanscan: window W rows [slots] positions [...] groups G cut C; non-finite logit rows [...]; first non-finite pool row: layer L group g row r (slot s, position p): its FFN input, as the GPU's mixer and router made it | CPU expert e's output
```

If no pool row was non-finite, the line says so. The fault then lies after the pool: the second GPU tier's rows (written asynchronously, not scanned), the main GPU's experts and combine, or the head.

The checks read host memory the pool already holds, so no value changes. They cost about one pass over the group's input rows and its CPU rows per pool call. Q8_1 input layers (i-quant packs) are not scanned.

**`LAMINA_BATCH_NANSCAN=2`** does the same, and also has every window graph check each token group's rows on the GPU after each stage of each layer (`Verifier::set_stage_scan`, kernel `rows_nonfinite_mark`):
- mixer input;
- indexer projections, K, V, Q and attention (QSA layers);
- GDN output (GDN layers);
- mixer output, FFN input and FFN output.

Each stage that holds a NaN or an infinity sets its bit in a mapped word per layer and row, cleared before each window. The scan line then ends with the first layer that has a mark, and each of its rows' stages, for example:
```
... | first non-finite stage marks at layer 3: row 1: attention mixer output FFN input FFN output
```
The earliest stage in that list is the kernel whose output first went non-finite, so the fault is in that kernel or its inputs. Under `LAMINA_BATCH_NAN_RECOVER` each diagnostic replay prints its own line. If the replays start at a later stage than the first run (attention, say, where the first run started at the mixer input), they are failing from state the first run left, not from the fault again. Each stage has its own word per layer and row, written by one stream with a plain store. The checks only read. They are recorded into the graphs only with the scan on, so set it at engine start, and they cost a small kernel per stage, group and layer.

## Recovering from a non-finite batch window (`LAMINA_BATCH_NAN_RECOVER=1`)

Default off. Unset (anything but `1`), every non-finite window fails closed as before: no copy is made, nothing is asked, the server ends the request with an error.

When on, a window whose logits are non-finite commits nothing. **It is never continued from a replay.** In one test run a real fault (concurrent lanes, see docs/CONCURRENCY.md) gave one non-finite replay, then a finite one. The window went on, and that stream ended with another hash while the other slots stayed exact. A finite replay can be wrong. So:

1. **Every slot of the window ends:** `BDONE <slot> <n> nonfinite ... error_hex=...`, without `engine_fatal=1`.
   - The slots found non-finite carry the window's error. The others say they ended because of another slot's non-finite logits.
   - The scheduler (`FlashBatchServe::isolate`, asked once through `FlashBatchOps::nonfinite_recoverable`) then steps on with whatever is left.
   - The server runs each ended request again from its prompt, its delivered tokens checked one for one (below). Their next request in that slot is read from position 0 (`session_zero`).
2. **Diagnostic replays only.** Before the slots end, the adapter (`generate.cpp`, `ops.decode`) puts back what the window wrote in place and runs the same window up to `NanRecovery::kReplays` (2) times, to tell a transient fault from a persistent one. Nothing a replay computes is kept. One line on stderr:
   ```
   lamina batch recover: window W slots [s] non-finite (transient: replay k finite | persistent: non-finite in 2 replays; replays discarded): every slot of the window ends, the server runs each request again (windows ended E (transient T, persistent P), diagnostic replays R, failed closed C)
   ```
3. **Fail closed** (as without the switch) when:
   - every slot of a window of two or more is non-finite in its first run (a fault common to the window);
   - a non-finite window comes less than `NanRecovery::kSpacing` (256) windows after the last recovery (a fault that comes back is not transient);
   - a diagnostic replay or the restore fails for any other reason.

With `LAMINA_BATCH_NANSCAN=1` as well, the first non-finite window prints its scan line before any replay, and so does each non-finite replay.

### Why ending every slot of the window is exact

- **Nothing of the window reaches a client.** `restore_batch_state` clears `last_batch_`, and the decode fails, so the window is never committed. Its picks are never printed.
- **Each ended request is computed again from scratch.**
  - The server sends the pass's prompt again. Every ended slot is read from position 0 (`session_zero` resets the GDN state, K/V, indexer and PLE history), and the request decodes the same positions.
  - At temperature 0, an explicit seed, or the seed the server gave the pass, the sampler draws the same numbers (Philox(seed, position)).
  - The tokens already delivered must come back one for one: the server checks each and does not send it again. A difference ends the request with an error, never with a changed stream.
  - This is the path that came out exact in that test run: 1,471 tokens verified, final hash equal to R.
- **Why every slot, not only the non-finite ones.** The fault's mechanism was not known when this was written; it has since been found and fixed (docs/CONCURRENCY.md). A fault of that kind may reach a slot whose own rows stayed finite but wrong, so no slot of a faulting window is trusted to continue.
- **What stays shared.**
  - The weights and the expert caches are read-only during a window.
  - In the test run with the fault, NANSCAN placed the first non-finite value in one slot's FFN input, as the GPU's mixer and router made it.
  - The other slots of every faulting window ended with their reference hashes, also in the run whose faulting stream went wrong.
  - The 256-window spacing makes a fault that returns fail closed.
- **Requests outside the window go on.** A slot reading its prompt between windows was not in it.

The diagnostic replays restore the in-place state first, so they run the same inputs:

| State | Written by the window? | Before a replay |
|---|---|---|
| GDN recurrence and conv history | No. The window computes per-row values into scratch (`qkv_L_`, `h_L_`, gate, beta); only `commit_slot_prefixes` folds them into the state. | Nothing to put back. |
| PLE conv history (`ple.hist`) | Yes, in place, token by token (`native_ple_postops_tokens`). The commit takes its per-row snapshot `hist_snap_`. | Saved before every window (`Verifier::save_batch_state`, one D2D copy per slot on the window's stream, `NG_HIST*NG_HC_DIM` floats) and put back (`restore_batch_state`). |
| PLE token window (`ple_prev`, host) | No. The commit advances it. | Nothing to put back. |
| QSA indexer tail | Yes. The append snapshots it into `batch_tail_` first, and the commit restores it from there too. | Restored from `batch_tail_`. |
| QSA dead key, pooled rows, block position | The dead key is written only at position 0, never in a decode window. The pooled rows (a completed block's and the spare after it) and the block position are only written, from the tail, the rows and the positions (`native_qsa_indexer.cu`, `append_one`). | Rewritten by the replay's append before anything reads them. |
| K/V cells at the window's positions | Yes, by position. | Rewritten by the replay before they are read. |
| MTP drafter, sampler | Unchanged until the commit. | Nothing to put back. |

The argmax kernel writes every row's non-finite flag on every run (`argmax_rows_kernel`), so a replay never reads the first run's flags.

### Server (`lamina-server`)

The server reads the same switch from its environment or from its config's `"env"`. A non-fatal per-slot `nonfinite` end was already scoped to its own request.
- **Before the first token**, the #879 retry is unchanged when `nonfinite_retry` is on. When it is off (the quad configs), the switch runs the pass again itself, with nothing to check.
- **After the first token**, with the switch on, the request's current pass runs again from its prompt, but only when it can come out the same: temperature 0 (or none), an explicit `seed` > 0, or the seed the server gave the pass (next item). The tokens the pass already delivered come back first. They are checked one by one and not sent again, so the client reads the same bytes it would have read without the fault. While the run catches up, keep-alive pings go out as during a prompt.
- **A sampled pass without a seed of its own gets one from the server** (`NonfiniteResume::pass_seed`). This covers agent traffic: the model card samples at temperature 1.0 (0.7 without thinking) with no seed.
  - The server takes the seed at the pass's start, from the source the engine uses for an unseeded request: `steady_clock`'s count. The engine runs in the server's process, so it is the same clock.
  - The server sends the seed in the request's keys (`seed=N` in BGEN/GEN) and keeps it for that pass's run again.
  - Each pass gets a new seed, as each request line got one from the engine.
  - `/metrics` per request: `nonfinite_server_seeds`. Switch off: no seed is added, and the request line is as before.
- **The sampling stays the same.** Today the engine gives an unseeded request `steady_clock::now().time_since_epoch().count()` as its seed:
  - in the batch path, `FlashBatchServe::request`, where a seed of 0 is replaced;
  - in the `--serve` loop, `generate.cpp`'s `req_sp.seed`.

  From then on the seed is an ordinary `SamplerParams::seed`. The sampler draws `philox_uniform(seed, position)` for every request: the batch counter is the row's absolute position (`Verifier::run`), and the drafter uses `philox_uniform(pass_seed_, ...)`. So an unseeded request already samples with Philox and a clock seed. A seed taken by the server from the same clock a little earlier gives the same generator and the same distribution. Only who picks the number changes.
- **The request ends with a 503 error** when a token differs, when the pass cannot come out the same, when the pass had ended on its own (a stop or a budget), or on a second fault in the same request (`NonfiniteResume::kMax` = 1). The limit is per request, so each new request gets one resume. It counts across all of a request's passes: a continuation pass (a stop marker the reply named in its text, a thinking wrap-up) that faults after a resume ends the request.
- **The bound applies to the whole engine.** If the fault comes back while the server runs the request again, less than 256 windows after the ended window, the engine fails closed for every slot, as without the switch. Without the resume, only that one request would have ended. The spacing is what keeps a recurring fault from looping.
- **Counters:** `/metrics` shows per-request `nonfinite_resumes`, and in its totals `nonfinite_resumes` and `nonfinite_resumes_verified`. `/v1/status` has a `nonfinite` block: failures, resumes, resumes verified, and the engine's fallbacks to one lane (`LAMINA_BATCH_NAN_FALLBACK`, docs/CONCURRENCY.md). All of these appear only with the switch on.

### Tests

| Test | Covers |
|---|---|
| `tests/program/nan_recovery_test.cpp` | The adapter's decisions (`NanRecovery::after_nonfinite`, which `generate.cpp` calls with the real restore, run and check), against a mock window: a transient fault (replay 1 or 2 finite) and a persistent one both end the window and are never continued; one question to the scheduler; every slot non-finite fails closed; a second fault within the spacing fails closed without a replay; a replay or restore error. |
| `tests/program/flash_batch_test.cpp` (`recover_scenario` 0-3) | Every slot of the window ends, none fatal (the non-finite one with the window's error, the others saying why), and new requests are then served to their length; recoverable with no slot named fails closed; no recovery fails closed; a one-slot window followed by the next request. |
| `tests/server/nonfinite_retry_test.cpp` | The resume helper: prefix verified and skipped; mismatch, unseeded sampling and a second fault ending the request. The server seed: none when the switch is off, the pass is greedy or the request has its own seed; otherwise the clock's, kept for the run again and new for the next pass. |
| `tests/server/test_nonfinite_retry.py` (`PublicResume`, needs a built server and `LAMINA_TEST_GGUF`) | The resumed reply equals a clean one, streamed and not; mismatch -> 503; sampled with no seed (the server's seed) and with an explicit seed -> both resumed; second fault -> 503; before the first token with `nonfinite_retry` off and on; two requests resumed back to back; a fault in a later pass of a resumed request -> 503; switch off -> the old error. The mock's rerun script must end a sentence: a reply that stops inside its thinking without one continues with another pass (`literal_markers`), which takes the next script. |

The window replays need the GPU: `LAMINA_NAN_INJECT=N[,M...]` makes the Nth (and Mth) call of the batch verifier's non-finite check report row 0. The replays count as calls. So `N` alone is a transient fault and `N,N+1,N+2` a persistent one. Both end every slot of the window.
