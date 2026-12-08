# L03: ggml-cpu, AVX-512BW Q8_0 x Q8_0 tiles in llamafile sgemm

Patch: `0003-ggml-cpu-AVX-512BW-Q8_0-x-Q8_0-tiles-in-llamafile-sg.patch`, on top of L02 (its `ggml-cpu.c` hunk sits next to L02's). Files: `ggml/src/ggml-cpu/llamafile/sgemm.cpp` (+251 / -5), `sgemm.h` (+4), `ggml-cpu.c` (+4). Base: llama.cpp 5bc3f57a4 + L02.

**Status: exact, with a small gain at best (+1.6% / +3.2% at 1 / 2 streams on 5bc3f57a4, inside the run-to-run spread). We do not use it**, because with our tuned settings no Q8_0 weight is left on the CPU of the RTX 3060 server. We keep it here with its measurements. It can only matter when `--fit` leaves Q8_0 dense layers on the CPU, and even there we measured no clear gain.

## Why

When `--fit` keeps whole layers on the CPU, their Q8_0 dense weights run in llamafile's `tinyBLAS_Q0_AVX<block_q8_0, block_q8_0>::gemm4xN` tiles. With MTP drafts that is 3 tokens per stream at each step. These tiles have no AVX-512 form. On the RTX 3060 with the default `--fit` placement, blocks 0-19 ran on the CPU, and in a `perf` profile (59b716523) these tiles took 27-31% of the decode CPU samples.

## What it does

- An AVX-512 F/BW/DQ/VL path for builds without VNNI (Skylake-SP) for `gemm4xN` with Q8_0 weights and Q8_0 activations. A 4-row tile runs as two zmm registers: rows i and i+1 share one register, row i in lanes 0-7 and row i+1 in lanes 8-15. The tile's weight rows are prefetched 4 KiB ahead. Width 256 is the stock ymm code plus the prefetch.
- Each output keeps the stock chain: per 32-value block the same byte pairs go into `vpmaddubsw` and `vpmaddwd` (8 int32 lanes per row), then one FMA per lane with the single-precision `d_a * d_b`, blocks in order, then the stock horizontal sum of the 8 lanes. AVX-512 has no `vpsignb` for zmm, so the kernel feeds `vpmaddubsw` with |a| (`vpabsb`) and with b negated where a < 0 (a masked `0 - b`). That gives the same products as `vpsignb`, also for -128.
- `gemm4xNsel<RN>` in the tinyBLAS class picks the path for Q8_0 x Q8_0 only. Other types and the remainder rows (`gemm<RM, RN>`) are unchanged.
- At start, `llamafile_q8sg_set()` runs a self-check of the chosen width against the stock tiles (10 rows, 1-8 columns, all byte classes including -128 and 0, normal and subnormal fp16 scales) and leaves the path off if anything differs.
- `llamafile_sgemm` declines a single token (n = 1), so single-token decode goes to the normal `vec_dot` path, which L03 does not touch. Every n of 2 or more can use it. x86 has no Q8_0 repack, so a CPU-only run also uses L03 for prompt reading.
- Build requirements: `GGML_LLAMAFILE` (on by default), and AVX-512 F/BW/DQ/VL, AVX2, F16C and FMA at compile time without AVX-512 VNNI or AVX-VNNI (`GGML_NATIVE=ON` on a Skylake-SP class CPU, or the `skylakex` variant). On VNNI builds (Cascade Lake and newer) the stock tiles already use `vpdpbusd`, so L03 compiles nothing there; it was never measured against VNNI. MSVC was not built or tested. Other builds compile nothing new.
- Switches: `GGML_CPU_Q8SG=0` keeps the stock tiles, `GGML_CPU_Q8SG_WIDTH=512|256` (default 512), `GGML_CPU_Q8SG_PREFETCH=N` bytes (default 4096, 0 = off).

How to see it is active: `perf record` on the server shows `gemm4xN_q8sg512` in place of `tinyBLAS_Q0_AVX<...>::gemm4xN<3>` (1 stream), `<4>` and `<2>` (2 streams).

## llama.cpp tests

All suite results for this patch, on 5bc3f57a4 and on llama.cpp master aa16847d7 (master as of 8 December 2026): [TEST-RESULTS.md#l03](TEST-RESULTS.md#l03).

- `test-backend-ops -o MUL_MAT -b CPU`: 3074/3074 passed, the same as stock. The CPU reference loop skips llamafile sgemm, so this compares L03's tiles with `vec_dot` (within the test's error tolerance).

Full suites, CPU-only builds of 5bc3f57a4 with L02 and L03 against stock (the server tests check the build as a whole; the new tiles are checked by test-backend-ops and the parity runs):

| suite | stock | with L02 + L03 |
|---|---|---|
| ctest | 77 of 77 | 77 of 77 |
| `test-backend-ops -b CPU`, all ops | 27,395 of 27,395 | 27,407 of 27,407 (L02's 12 new cases; L03 adds none) |
| server tests, `pytest unit/ -m "not slow"` as in `tests.sh` | 673 passed, 10 skipped, 0 failed | 673 passed, 10 skipped, 0 failed |

## Exactness on 5bc3f57a4

Reference: stock 5bc3f57a4's own compiled `llamafile/sgemm.cpp.o`, linked next to the patched library with its symbol renamed.

- Kernel parity: 0 differences, in every arm (path off, width 512, width 512 with prefetch, width 256 with prefetch). Inputs: all 412 Q8_0 tensors of the model, every row (1,352,128 rows), 2-8 tokens, 47,324,480 results per arm. Also random quantized, raw and extreme blocks (all -128, all 127, alternating, zeros; scales fp16 max, smallest subnormal, 0 and 1), m from 4 to 514 rows and n from 1 to 32 tokens, 2,271,370 results per arm each.
- As a control, llama.cpp's scalar `vec_dot_q8_0_q8_0`, which sums in another order, differs from the reference in 73% of the random quantized results and 79% of the model results we checked it on, so the comparison does see one-ulp differences.
- MUL_MAT op outputs at the model's shapes with 1-8, 12, 16 and 32 tokens: one sha256 across all four arms.

On 59b716523, greedy token ids from `llama-server` were identical to stock on both GPUs (5 prompts, 384 tokens each, with the same accepted drafts).

## Speed

On 5bc3f57a4: RTX 3060 at 100 W with the default `--fit on --fit-target 1280` placement (blocks 0-19 on the CPU) and the rest of the [README](README.md) command line, 512 tokens at temperature 0. One binary with L02 and L03, started with `GGML_CPU_Q8SG=0` and default in turn (off/on/off/on), 2 runs per start, tok/s:

| | off | on |
|---|---|---|
| 1 stream | 16.7, 16.2, 17.6, 16.9 (mean 16.9) | 16.5, 17.1, 17.2, 17.7 (mean 17.1, +1.6%) |
| 2 streams, total | 22.5, 21.7, 22.8, 22.6 (mean 22.4) | 23.3, 22.3, 23.5, 23.4 (mean 23.1, +3.2%) |

The ranges overlap, so this is no clear gain. L02 was on in both arms.

On 59b716523, same setup (RTX 3060 at 100 W, default `--fit` placement, 262K q8_0 cache, 2 slots, MTP 2, 512 tokens at temperature 0), two rounds in the order stock / L03 / L03 / stock, 3 runs per arm and round, median tok/s:

| | 1 stream, round 1 / round 2 | 2 streams, round 1 / round 2 | core clock |
|---|---|---|---:|
| stock (`GGML_CPU_Q8SG=0`) | 16.0 / 16.9 | 19.9 / 22.0 | 2.46 / 2.56 GHz |
| L03 (width 512, prefetch 4096) | 17.0 / 16.5 | 23.0 / 22.9 | 2.39 / 2.42 GHz |

The rule we set before that run: L03 must win both rounds at both stream counts. It won at 2 streams (+16%, +4%) but not at 1 stream (+6%, -2%). In a micro-benchmark of the large Q8_0 ops alone (59b716523), 16 threads, 3 tokens, L03 took 22% less time (19.0 to 14.8 ms). In the server most of that goes back: the AVX-512 multiplies lower the core clock, and the same cores also run the experts, attention and the gated delta net (GDN) layers.

With the tuned placement in [SETTINGS.md](SETTINGS.md) every dense weight is in VRAM, so no Q8_0 runs on the CPU and L03 does nothing. On the RTX 3090 only the one layer that `--fit` splits keeps Q8_0 on the CPU, about 1% of decode (59b716523 profile).

## Limits

- Sampled decode was not timed with L03. With a GPU and op offload, prompt matmuls run on the GPU, so prompt reading does not change there. CPU-only prompt reading does use L03 and was not timed.
- If other work shares the cores and suffers from the AVX-512 clock drop, set `GGML_CPU_Q8SG=0`.
