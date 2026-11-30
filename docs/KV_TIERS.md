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

## Costs (to measure)

- VRAM per 262K slot (INT8 K/V ~ 1,056 B per cell per layer x 12 layers ~ 12.7 KB per cell): near 64K ~ 0.81 GB instead of 3.32 GB.
- Host pinned per 262K slot at 64K near: ~ 2.5 GB. 4 slots ~ 10 GB on node 0. Drafter K/V stays in VRAM (~ 296 MiB per slot at 262K).
- Start-up maps thousands of 2 MiB host handles (~ 10 GB): time the first 4 x 262K start; if slow, one host handle per array is the fallback.
- Decode: only selected far cells cross PCIe (PCIe 3.0 x16 on the P920). Contexts <= N: no cost. Long contexts: the newest cells (sliding part of the selection) are far, so per-row reads up to ~ 2 MB per layer; probe `kv_tier_probe.cu` measures scattered 256-B row read bandwidth.
- Reset: `qsa_state_zero` memsets the host tier over PCIe (~ 2.5 GB per slot) and the slot reset synchronizes the main stream, so a new request stalls the batch for ~ 0.2 s (estimate). Bounded zeroing (previous occupant's high-water mark plus the verify window) is a possible follow-up only if a test shows the stall matters; it needs its own exactness argument.
