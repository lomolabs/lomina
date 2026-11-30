# K/V tiers (`LAMINA_KV_NEAR_CELLS`)

Status: default off; on in the q6-quad profile. Off = byte-identical behaviour to the engine without it.

## What it does

- Switch: `LAMINA_KV_NEAR_CELLS=N` (cells), optional `LAMINA_KV_FAR_NODE=n` (host NUMA node, default 0 = the RTX 3090's node on the P920 test host), optional `LAMINA_KV_TIER_DRAFT=1`.
- Applies to every QSA state whose `max_cells > N`: the 12 attention layers of every batch slot. The MTP drafter's state only with `LAMINA_KV_TIER_DRAFT=1` (default: VRAM). Reason: the drafter attends densely to its last `--mtp-window` cells (default 32,768), the newest cells, which a long context puts in the host tier: up to ~ 35 MB per draft step per row over PCIe. `mtp.cpp` brackets its sizing and init with `KvTierPause`.
- Each K/V pool array (INT8: `k_q`, `v_q`, `k_scale`, `v_scale`; same for the other formats) gets its own CUDA VMM range:
  - chunks holding pages `[0, ceil(N / page_size))`: device memory (`cuMemCreate`, location device);
  - all later chunks: pinned host memory, `CU_MEM_LOCATION_TYPE_HOST_NUMA`, node `n`;
  - access: device read/write on the whole range (`cuMemSetAccess`).
- Stays in the state's VRAM arena (read whole or every step): indexer pooled keys, `idx_tail`/`idx_dead`, page table, rotary tables, step/status buffers.
- Mapped once in `qsa_state_init`, before READY. Never grown, shrunk, remapped or moved. Ranges live until process exit (like the elastic pools).
- `qsa_state_bytes` leaves the tiered K/V out of the arena; the near chunks are allocated before the expert cache is sized (`cudaMemGetInfo` after sessions and drafters), so the cache sees them.
- Server INFO (only when on): `kv_tier_near_cells`, `kv_tier_device_bytes`, `kv_tier_host_bytes`.

## Refusals (no silent fallback)

| Condition | Result |
|---|---|
| `--kv-grow` (elastic K/V) also on | exit 2, `LAMINA_KV_NEAR_CELLS refused: not with the elastic K/V` |
| CUDA VMM unavailable | exit 2 |
| host granularity does not divide the device chunk, or a host chunk cannot be created | that array fails, `qsa_state_init` returns 0, session start fails (`map_range` would otherwise back the chunk with VRAM; `tier_alloc` detects and refuses) |
| `max_cells <= N` | state not tiered (plain arena, as before) |

## Exactness argument

1. Addresses: every tiered array is one contiguous virtual range with the same size and the same `[page][kv_head][page_size][row]` layout as the arena carve. Kernels compute the same offsets from the same base pointer, page table (identity, set in `qsa_state_init`) and ids.
2. Values: a load from a host-located chunk returns the bytes last stored there (same device, stream-ordered kernels; kernel completion makes its writes visible to later work on the device). No kernel, launch shape, reduction order or precision changes. So every K/V read returns the same bytes as with the all-VRAM arena, and every output is the same.
3. Zeroing: `qsa_state_zero` keeps its full-array `cudaMemsetAsync` (both tiers), so a reset state is all-zero exactly as before.
4. Turn reuse, slot resume, prompt cache: they rely on cells staying in place. The tiers never move a cell (unlike the elastic K/V, which is why turn reuse is refused with `--kv-grow`, `generate.cpp` ~3732). Copies between states (`cudaMemcpy*` on device VAs) work on VMM ranges with host backing.
5. Captured CUDA graphs: pointers fixed for the process lifetime, so graphs stay valid.

Tests: `kv_tier_test` (tests/core, GPU, exit 77 = skipped): byte readback across the boundary; `qsa_decode_attn_batch` (plain and gated) and `qsa_prefill_attn` over selections crossing the boundary, tiered == all-VRAM bitwise; `qsa_state_zero` zeroes near, middle and last MiB; sizes; elastic turns tiers off. End to end: temperature-0 hashes per body against the reference set R.

## Costs, as estimated when this was written

- VRAM per 262K slot (INT8 K/V ~ 1,056 B per cell per layer x 12 layers ~ 12.7 KB per cell): near 64K ~ 0.81 GB instead of 3.32 GB.
- Host pinned per 262K slot at 64K near: ~ 2.5 GB. 4 slots ~ 10 GB on node 0. Drafter K/V stays in VRAM (~ 296 MiB per slot at 262K).
- Start-up maps thousands of 2 MiB host handles (~ 10 GB): time the first 4 x 262K start; if slow, one host handle per array is the fallback.
- Decode: only selected far cells cross PCIe (PCIe 3.0 x16 on the P920). Contexts <= N: no cost. Long contexts: the newest cells (sliding part of the selection) are far, so per-row reads up to ~ 2 MB per layer; probe `kv_tier_probe.cu` measures scattered 256-B row read bandwidth.
- Reset: `qsa_state_zero` memsets the host tier over PCIe (~ 2.5 GB per slot) and the slot reset synchronizes the main stream, so a new request stalls the batch for ~ 0.2 s (estimate). Bounded zeroing (previous occupant's high-water mark plus the verify window) was a possible follow-up then; a probe later measured the reset at about 0.86 s, and bounded zeroing
(`LAMINA_KV_ZERO_BOUNDED`, below) is on in the q6-quad profile.

## Far stage (`LAMINA_KV_FAR_STAGE=1`)

Status: default off; on in the q6-quad profile. Off = byte-identical (no buffer, no copy, the same loan).

### Why

The prompt path's attention (`qsa_prefill_attn`, a block per query and KV head) reads each query's 2,051 selected cells straight from the pools. With the tiers on, every selected far cell crosses PCIe once per query that selects it (~ 1 KB per cell and layer, ~ 26 MB per token over the 12 layers when the selection is all far). One run (near 4K) paid ~ 80 ns per far cell read, the PCIe 3.0 x16 read limit: 87,473-token TTFT 172.4 s against 31.6 s all in VRAM.

### What it does

- Switch: `LAMINA_KV_FAR_STAGE=1`, only with `LAMINA_KV_NEAR_CELLS`. Refused (exit 2) without the tiers, with `--prompt-split`, or with a value other than 1.
- The prompt path's buffers get one more chunk-long buffer, the stage: a VRAM copy of one QSA layer's K/V arrays in the state's layout (`qsa_kv_array_bytes`: 264 MiB at 262,144 INT8 cells). It is part of the prompt loan (the expert cache's last slots while a chunk runs), so it costs no decode VRAM. The batched path leaves it out of a chunk's loan when the chunk ends inside the near tier (`Prefill::set_kv_stage`); `bytes_needed` always counts it.
- A chunk `[p0, p0 + T)` that the stage pays for (below), for each tiered QSA layer, in stream order on the prompt stream:
  1. load: cells `[0, p0)` of the layer, state to stage (`qsa_kv_stage_copy`: whole pages in one copy per array; the near part is VRAM to VRAM);
  2. each sub-chunk: the append writes into the stage view (`qsa_kv_stage_view`: the state with its K/V arrays at the stage's, the same page table), and `qsa_prefill_attn` reads the stage view;
  3. store, after the last sub-chunk: cells `[p0, p0 + T)`, stage to state, exactly those cells' rows (a partial page row by row per KV head).
- The next layer's load overwrites the stage. Indexer, selection, decode and the drafter are unchanged.
- Which chunks (`kv_stage_pays(p0, T)`, position-only, the same rule for the loan and the run): past the near tier, and `(p0 - N)+ < 1024 T`, i.e. the two bulk copies move fewer cells than the queries' in-place reads would even if only half of each selection were far. A chunk inside the near tier, and a turn checkpoint's few-token tail on a long history (4 or 19 tokens at 87K: one load would move 1.06 GB to save ~0.1 GB of reads), run in place as before. Both paths are exact, so the rule is a cost choice only.

### Exactness argument

1. Same kernels, same launches: the append and the attention get a `QsaState` whose K/V pointers are the stage's; the page table (the identity of a tiered state), steps, ids, grid and shared memory are the same.
2. Same bytes: the attention of a query at position q reads only selected ids <= q (`block_topk_kernel`, qsa_select.cu: the identity below the width, complete blocks below `n_bid`, the tail's `n_kv - n_bid * 4` cells). At that point the stage holds, for every cell < p0, a byte copy of the state's row (loaded after the previous chunk's last write, nothing writes the state in between), and for every cell in `[p0, q]` the row the append wrote this sub-chunk or an earlier one. The prompt append is store-only (prefill/kernels.cu `kv_append_kernel`; `kv_append_q4_rows`), so its bytes do not depend on the destination. So every load the attention makes returns the byte it would read in place, and every output is bit-identical.
3. Same state afterwards: the store writes exactly the chunk's rows back; cells below p0 and from p0 + T on are not written; the in-place path would have written the same bytes to the same rows.
4. Stale stage bytes (the previous layer's, or expert data from the loan) sit only in rows past the current position: never selected.
5. No lifetime issue: everything is on the prompt stream, `Prefill::run` synchronizes it before returning, and the loan is given back after that.

Test: `kv_far_stage_test` (tests/core, GPU, exit 77 = skipped): INT8 at 262,144 cells (chunk `[131070, 135169)`, across the scale arrays' VRAM edge), K8V4, Q4 and FP16 at 65,536 (chunk `[2050, 6149)`, across the near edge); poisoned stage, sentinel past the chunk; attention bitwise equal to the all-VRAM state in place, every array bytewise equal after the store; the ranged copy writes exactly its cells' rows.

### Cost, as estimated when this was written

- Load per layer and chunk: `(p0 - N) x 1,056 B` host to device; store: the chunk's far cells, device to host; both bulk copies. 87,473 tokens: ~ 2 GB in all; 205,497: ~ 7.5 GB; ~ 0.2 s and ~ 0.6 s at 12.5 GB/s, against 141 s and 396 s of scattered reads at near 4K.
- Loan: +264 MiB (~ 63 expert slots lent during a staged chunk, refilled after it). The start-up planner halves the prompt chunk if the cache cannot lend `bytes_needed` (generate.cpp, setup_prompt_path): check that INFO still says `prefill_chunk=65536` and that `expert_cache_slots_main` equals the arm without the stage.

## Bounded zeroing (`LAMINA_KV_ZERO_BOUNDED=1`)

Status: default off; on in the q6-quad profile. Off = byte-identical (`session_zero` issues the same memsets; the only addition is a host integer).

### Why

A batch slot's reset (`ops.prepare` -> `session_zero`, then a main-stream synchronize) memsets every QSA state's whole K/V, the host tier too: at near 4,096 and 262,144 cells, 3.0 GiB a slot. A probe measured the host-tier memset at 3.75 GB/s, so ~0.86 s a fresh admission, every other slot's decode held meanwhile. In one run, cold short prompts on q6-quad near 4K + stage reached their first token 0.5-0.8 s later than on dual (cold prompts of 500 tokens 6.5 s against 5.7 s, 2,000 tokens 7.0 against 6.5, 8,000 tokens 8.4 against 7.9).

### What it does

- `SessionState::kv_dirty`: every QSA state's K/V rows of the cells from `kv_dirty` on are zero. 0 after `session_zero` / `session_zero_bounded`; `INT64_MAX` (unknown, the default of a new session) makes the next bounded zeroing a whole one.
- Every K/V writer raises it to the end of the cells it writes, on the host, before it queues the write (`session_kv_note`):
  - `Prefill::run`, at each chunk: `p0 + T` (the in-place append and the far stage's store both write cells of `[p0, p0 + T)` only);
  - `Verifier::run`, for each row of a window: `pos + 1` in the row's session (the batched rows of `run_slot_rows` and the solo window alike; a draft row's cell counts whether it is kept or not). The verify path's only K/V write is `qsa_kv_append_steps` at those rows' step records (graph capture records, it does not run).
- No other path writes a batch session's K/V:
  - turn-checkpoint save and load copy the GDN state, the indexer's tail, spare key, one pooled row and block position (`session.cpp` `ckpt_parts`), no K/V;
  - slot resume writes nothing;
  - the window commit writes GDN and indexer state;
  - the MTP drafter writes its own state;
  - `--batch` refuses `--prompt-split` (generate.cpp, the option checks);
  - the batch branch returns from `serving.run()` before the solo path builds its prompt cache (`prompt_cache.cpp`, the only other K/V copy into a session).
- Sessions are never copied by value: the batch sessions are `ss` and one `BatchSession` each behind a `unique_ptr`, always used through pointers and references, so no copy can carry an older mark back. `session_init` sets the mark to unknown.
- `ops.prepare` with the switch calls `session_zero_bounded`: everything as `session_zero` except each tiered QSA state's K/V (`qsa_state_zero_cells`): each array's VRAM chunks are zeroed whole (the near tier keeps its full memset, and the scale arrays' first 131,072 cells), the host chunks only as far as the whole pages holding cells `[0, kv_dirty)`. The indexer's pooled keys, tail and spare key: whole, as before. An untiered or elastic state, or an unknown mark: `qsa_state_zero` itself.
- One line a reset, with the switch only: `lamina batch: slot B reset, its host-tier K/V zeroed below cell N (M ms)` (M: the zeroing and the main-stream synchronize). Expected M ~ 1 ms + 12 x max(0, N - N_near) x 1,024 B (+ 32 B a cell past 131,072) at the host memset rate (3.75 GB/s measured), against ~ 860 ms for the whole host tier at near 4,096.
- Refused (exit 2) without `LAMINA_KV_NEAR_CELLS` or with a value other than 1; ignored (one line) without `--batch`.

### Exactness argument

1. Invariant: at every reset, the K/V rows of the cells from `kv_dirty` on are zero. It holds after the session's first zeroing (start-up, `session_zero`, mark 0). A write to a cell c is noted (mark >= c + 1) before it is queued, so it never lands at or above the mark; the mark only grows until the next zeroing.
2. So `session_zero_bounded` writes zeros to every row that may be non-zero (whole pages up to the mark, plus the VRAM chunks), and the rows it skips are zero already: afterwards every K/V byte is zero, the state `session_zero` leaves, and the mark is 0 again.
3. Independently, a cell at or above the mark is never read before it is written in the new request: the selection names only ids <= the query's position (`qsa_select.cu` `block_topk_kernel`), and a request writes cells in order from its start (or from a restored checkpoint, whose cells lie below the mark).
4. Ordering: a reset runs only from `FlashBatchServe::request()` (`ops.prepare`), before that request's own chunks, on the main stream, as the full memset does today. Every earlier write of that slot came from a `Prefill::run` or a verify run that synchronized before returning. The yield's windows inside another slot's chunk (`read_chunk` -> `step`) only decode the active slots, through `run_slot_rows` (noted), and never reset a slot.

Test: `kv_tier_test` (GPU) adds the following.

- **One tiered INT8 state at 262,144 cells:**
  - With cells `[0, 140003)` written, `qsa_state_zero_cells` at that bound leaves every array bytewise zero.
  - With a bound of 100: the VRAM chunks are zeroed whole, cells below the bound are zeroed, and host-tier rows written past the bound stay non-zero (so the test can tell a bounded zeroing from a whole one).
  - An untiered state, or a bound at the end, falls back to the whole zeroing.
- **A tiered session at 16,384 cells:**
  - A new session's mark is unknown, and `session_zero_bounded` then zeroes everything.
  - The note raises the mark and never lowers it.
  - After noted writes, `session_zero_bounded` leaves every K/V byte zero and the mark at 0.
  - A write the note does not cover stays in the host tier.
  - `session_zero` zeroes everything and resets the mark.

## Selection counters (`LAMINA_KV_SEL_STATS=1`)

Status: diagnostics only, default off, in no profile. Off = byte-identical (no buffer, no copy node, no counting).

- Why: the decode attention reads each row's 2,051 selected cells; with the tiers the far ones cross PCIe (~4.8 ms per single-stream window at 87K, near 4,096, in one run). Which reductions pay depends on what the selections are: how many far cells per row, how much the two rows of a window share, how much consecutive windows share, and where the cells lie (old cells: a bigger `[0, N)`; recent cells: a ring of the newest W).
- With the switch (batch serve, after `init_slots`, before any window graph is captured; refused after): every window graph copies each QSA layer's selections of its rows, after that layer's attention, into a pinned host buffer `[qsa layer][row][cap]` (`verify.cpp`, the QSA branch). After the window has synchronized, `Verifier::run` hands them with the rows' slots and positions to `SelStats` (`core/sel_stats.hpp`, CPU only). At BDONE, `ops.report` prints two lines per request (BDONE itself unchanged):
  - `lamina batch: slot B sel_stats near=N rows=R layers=12 sel_per_row far_per_row far_share pair_overlap pair_far_overlap win_far_union prev_windows prev_far_hit abs=... cells=... dist=...` (shares of the selected cells; `win_far_union` = far cells of the union of a window's rows over the sum over its rows; `prev_far_hit` = the window's first row's far cells found in the previous window's union, consecutive windows only);
  - `lamina batch: slot B sel_stats_layers far,<4K,<32K,d<1K,d<4K,d<16K,d<64K,d>=64K per row: L0=... L11=...` (cells per row and layer).
- Histograms: `abs` [ids < 4,096, then deciles of id/(p+1)]; `cells` [< 4K, < 16K, < 32K, < 64K, < 128K, >= 128K]; `dist` [p - id < 1K, < 4K, < 16K, < 64K, >= 64K]. `near`: LAMINA_KV_NEAR_CELLS (0 without the tiers: every id counts as far).
- Exactness: the copy reads `sel_` after the attention that consumed it and before the next QSA layer's top-k (which forks from the same stream later) rewrites it; it writes only the counters' own pinned buffer. No kernel, launch, input or output changes. Cost: one D2H copy node per QSA layer and group (<= 8 x 2,051 x 4 B = 66 KB) and ~ 0.2-0.5 ms of host counting per window, so a counters arm's tok/s is not a throughput figure.
- Caveats: a request that ends inside its admission window (no BDONE) is printed with the slot's next BDONE; a window replayed by LAMINA_BATCH_NAN_RECOVER is counted twice.
- Test: `sel_stats_test` (CPU): hand-checked counts, the previous-window rule, 120 random windows against a std::set reference, the printed lines, and a mock decode whose tokens depend on the selections it reads giving the same token stream with the counters on and off (the buffers' bytes untouched). The engine wiring is checked on the GPU host by the T0 hashes with the switch on and off.
