# L02: ggml-cpu, AVX-512BW vec_dot for Q4_K/Q5_K/Q6_K in MUL_MAT_ID

Patch: `0002-ggml-cpu-AVX-512BW-vec_dot-for-Q4_K-Q5_K-Q6_K-in-MUL.patch`. Files: `ggml/src/ggml-cpu/arch/x86/quants.c` (+476), `ggml-cpu.c` (+106), `quants.h` (+16), `tests/test-backend-ops.cpp` (+7). No line removed. Base: llama.cpp 5bc3f57a4. On by default where the CPU and the build have the instructions; `GGML_CPU_KQ512=0` turns it off.

## Why

In MoE decode with experts on the CPU, each expert gets only a few tokens per step: 1 token per stream without drafts, and with MTP drafts 1 plus the drafts, so usually 1-6 rows. The tiled path in `ggml-cpu/tiled` takes an expert only from 8 rows up, so the Q4_K, Q5_K and Q6_K experts go through `ggml_compute_forward_mul_mat_id_one_chunk` and the one-row AVX2 `vec_dot`, once per row. ggml has no AVX-512 form of these dots, also not with `GGML_NATIVE`. This is the AVX2 branch they run (Q4_K shown; Q5_K and Q6_K look the same):

https://github.com/ggml-org/llama.cpp/blob/5bc3f57a4c96b5dc1e3537404643a969db190c2e/ggml/src/ggml-cpu/arch/x86/quants.c#L2186-L2250

Each call decodes the same weight block again for every row, so with 3 rows the 4- to 6-bit unpacking is done three times. In a `perf` profile of the RTX 3090 server at one stream (59b716523, the experts that do not fit in VRAM on the CPU), these three dots took 39% of all CPU samples (Q5_K 27.6%, Q6_K 7.8%, Q4_K 3.8%), and most of the rest was OpenMP threads waiting for them.

## What it does

- New dots `ggml_vec_dot_q{4,5,6}_K_q8_K_kq256` and `_kq512` take one weight row and up to 8 activation rows. For each 256-value block they decode the scales, mins and quants once, then run the integer multiply-adds for every activation row from the same registers.
- `ggml_compute_forward_mul_mat_id_one_chunk_kq512` in `ggml-cpu.c` replaces the per-row loop for these three types: it collects the rows routed to an expert and calls the new dot once per weight row with all of them. It also prefetches the thread's next weight rows 4 KiB ahead, because each expert's rows are read once per step and never stay in cache.
- The float math is the AVX2 dot's, in the same order: per block an integer sum in 8 lanes, then one FMA with `d * y.d` into an 8-lane float accumulator, the mins term as in the AVX2 code, and the same horizontal sum at the end. Integer sums do not depend on grouping, and `vpmaddubsw` gets the same byte pairs, so the results are bit-identical to the stock loop.
- Width: the default (256) keeps the AVX2 code's ymm vectors. Its source is mostly the AVX2 intrinsics, with AVX-512BW/VL masked byte tests and adds in Q5_K; compiled for AVX-512VL, the compiler also uses the 16 extra ymm registers and AVX-512 forms such as `vpternlogq`. The ymm form beat the zmm form (below), so the gain does not come from wider vectors; it comes from decoding each block once for all rows and from the prefetch (the two were not measured apart). Whether an AVX2-only build of the same code keeps the gain was not measured. Width 512 processes two 32-byte groups per zmm register and folds the upper half onto the lower one. The zmm form lowered the core clock enough that it gained less than the ymm form in `llama-server` (+5% / +7% against +6% / +12% on an RTX 3060, 59b716523), so ymm is the default.
- At start, `ggml_cpu_init` runs a self-check of each type against the AVX2 dot and turns a type on only if it matches bit for bit. The CPU backend's reference mode (`use_ref`, used by `test-backend-ops` as the comparison side) keeps the stock loop.
- Build requirements: AVX-512 F/BW/DQ/VL and FMA at compile time, so `GGML_NATIVE=ON` on such a CPU, or the `skylakex` and newer backend variants with GCC or Clang. VNNI is not needed, so Skylake-SP gets it too. MSVC builds do not compile it (the guard checks `__x86_64__` and `__FMA__`), and builds without these instructions compile nothing new.
- Switches: `GGML_CPU_KQ512=0` keeps the stock loop, `GGML_CPU_KQ512_WIDTH=256|512` (default 256), `GGML_CPU_KQ512_PREFETCH=N` bytes (default 4096, 0 = off).

When it runs: 1-7 rows per expert with the tiled path on (the default); with `GGML_CPU_TILED_MM=0`, every row count, in groups of 8. Repack: on x86 only Q4_K of these types has a repack, and repacked tensors use the repack kernels. In a CPU-only run part of the Q4_K experts went to CPU_REPACK (6,912 MiB of this model). Q5_K and Q6_K have no x86 repack, so with 1-7 rows per expert they always take this path. In a CUDA build the CPU-side experts go to the CUDA host buffer (unless `--no-host`), so in our server runs the Q4_K experts most likely took this path too. That is read from the loader code; the logs do not say which tensors were repacked.

How to see it is active: `llama-server` does not print the init line in our runs. Use `perf record -g -p <server pid>` during decode: with L02 the profile shows `ggml_compute_forward_mul_mat_id_one_chunk_kq512` and the `_kq256` dots, without it `ggml_vec_dot_q5_K_q8_K` and the other AVX2 dots. Or compare speed with `GGML_CPU_KQ512=0`, as in the second table below.

## llama.cpp tests

All suite results for this patch, on 5bc3f57a4 and on llama.cpp master aa16847d7 (master as of 8 December 2026): [TEST-RESULTS.md#l02](TEST-RESULTS.md#l02).

- `test-backend-ops -o MUL_MAT_ID -b CPU` (the CPU backend with the new kernels against the CPU reference loop): 1526/1526 passed, with the 12 new cases (Q4_K, Q5_K and Q6_K, batches of 1, 3, 5 and 8 tokens). Stock: 1514/1514.

Full suites, CPU-only builds of 5bc3f57a4 with L02 against stock (the server tests check the build as a whole; the new kernels are checked by test-backend-ops and the parity runs):

| suite | stock | with L02 |
|---|---|---|
| ctest | 77 of 77 | 77 of 77 |
| `test-backend-ops -b CPU`, all ops | 27,395 of 27,395 | 27,407 of 27,407 (the 12 new cases added) |
| server tests, `pytest unit/ -m "not slow"` as in `tests.sh` | 673 passed, 10 skipped, 0 failed | 673 passed, 10 skipped, 0 failed |

## Exactness

- Kernel parity: 0 differences in 39,125,376 dot results against stock 5bc3f57a4's own compiled `quants.c` object (linked next to the patched library with its symbols renamed). Inputs: random quantized rows, raw random blocks, extreme blocks (all-max quants and scales, activations -128 and 127, fp16 max and subnormal scales), and every row of experts 0, 85, 170 and 255 of all 123 expert tensors of the model; both widths; 1-8 rows. As a control, ggml's scalar dot, which sums in another order, differs from the AVX2 dot in most of the same results, so the comparison does see one-ulp differences.
- MUL_MAT_ID op outputs (1-7 and 12 tokens, 256 experts, top-8) are identical with the path off, at width 256 and at width 512, with and without NUMA chunking.
- `llama-perplexity -c 512 -b 512 -ub 16 --chunks 8 -ngl 99 --cpu-moe --no-op-offload -t 16 -fa on` on llama.cpp's own `README.md`, `docs/build.md`, `docs/function-calling.md` and `tools/server/README.md` at 5bc3f57a4, concatenated: identical in every chunk, PPL 3.2564 in both.
- `llama-server` greedy token ids identical to stock, with the same accepted drafts (5 prompts of 38 to 16,030 tokens, 384 tokens each).

## Speed

Machine: 2x Xeon Gold 6138 (Skylake-SP, AVX-512 without VNNI), 16 threads on 16 physical cores (8 per socket), memory interleaved over both nodes. Qwen4-35B-A3B (Unsloth UD-Q4_K_XL). Build options: Linux, GCC 14, `GGML_NATIVE=ON`, CUDA. All on 5bc3f57a4.

`llama-server` with 2 slots, `--kv-unified`, 262K q8_0 cache, MTP drafts (`--spec-type draft-mtp --spec-draft-n-max 2`), `--fit on` with fit target 1280 (RTX 3060) or 1600 (RTX 3090), so the experts that do not fit in VRAM run on the CPU; the other flags as in the [README](README.md) command line. Temperature 0, 512 tokens per request. Each arm is a fresh server start, and the GPU cooled to 63 C before each arm.

RTX 3060 12 GB at 100 W, stock build against L02 build, started in turn (stock/L02/stock, then L02/stock/L02 in a second session half an hour later), 2 runs per start, so 6 runs per build, tok/s:

| | stock | L02 |
|---|---|---|
| 1 stream | 15.9, 15.3, 15.0, 15.7, 16.0, 16.3 (mean 15.7) | 16.4, 16.9, 17.4, 16.4, 16.4, 16.9 (mean 16.7, +6.6%) |
| 2 streams, total | 19.4, 20.0, 20.3, 19.4, 19.5, 20.4 (mean 19.8) | 22.0, 21.2, 22.5, 22.3, 21.6, 21.4 (mean 21.8, +10.1%) |

RTX 3060, the same L02 binary with the kernels off (`GGML_CPU_KQ512=0`) and on, started off/on/off/on, 2 runs per start. This shows the server really takes the new path:

| | off | on |
|---|---|---|
| 1 stream | 15.4, 15.6, 15.6, 15.9 (mean 15.6) | 16.5, 17.1, 17.0, 16.5 (mean 16.8, +7.4%) |
| 2 streams, total | 20.3, 19.8, 19.1, 20.1 (mean 19.8) | 22.3, 21.7, 21.8, 22.4 (mean 22.1, +11.2%) |

In both tables the ranges do not overlap.

RTX 3090 24 GB at 280 W (more experts in VRAM, so a smaller share of the work is on the CPU), stock/L02/L02/stock, 3 runs at 1 stream and 2 runs at 2 streams per start, tok/s:

| | stock | L02 |
|---|---|---|
| 1 stream | 44.9, 45.3, 44.5, 44.5, 45.1, 45.8 (mean 45.0) | 47.9, 48.7, 47.7, 44.7, 48.9, 49.6 (mean 47.9, +6.4%) |
| 2 streams, total | 54.1, 53.0, 56.1, 54.9 (mean 54.5) | 60.1, 62.6, 57.8, 61.5 (mean 60.5, +11.0%) |

At 2 streams the ranges do not overlap. At 1 stream one L02 run (44.7, the first run after a server start) falls in the stock range.

`llama-bench`, the same two builds, started stock/L02/L02/stock, 16 threads, `-fa on`, 3 repetitions each (the tool's own mean):

| | stock | L02 |
|---|---|---|
| RTX 3090 with every expert on the CPU (`-ngl 99 --n-cpu-moe 99`), tg128 | 23.4, 25.9 (mean 24.7) | 35.3, 30.0 (mean 32.7, +32%) |
| same, pp512 | 203.8, 233.3 | 204.2, 234.3 (no change) |
| CPU only (`-ngl 0`), tg64 | 6.25, 6.39 | 6.26, 6.69 |

With every expert on the CPU and one token per step (no drafts), L02 gave about a third more decode speed, and L02 won at both positions in the order. The spread between starts is large: pp512 was 15% faster in the last two starts than in the first two, for both builds. So take +32% as rough. Prompt speed does not change, as expected: the GPU does the prompt's expert matmuls (op offload). CPU-only is within noise: there part of the Q4_K experts are repacked, and the dense layers, attention and the GDN layers also run on the same 16 cores.

## Not measured

CPUs with VNNI (Cascade Lake and newer take the same path), AMD Zen 4 and Zen 5, Windows. Sampled decode on 5bc3f57a4 (on 59b716523 the sampled results followed T0). Prompt reading cannot change with a GPU: op offload runs the prompt's expert matmuls on the GPU.
