# S01: CPU K-quant expert rows on AVX-512BW without VNNI

Patch: `0001-Engine-CPU-K-quant-expert-rows-on-AVX-512BW-without-.patch`. New files: `engine/src/kernels/cpu/kq_avx512bw.cpp`, its header, `kqbw_parity.cpp` (ctest) and `kqbw_realparity.cpp` (a tool). Changed: `native_expert.cpp` (the switch, the first-use check and two call sites), `portable.cpp` (stubs for builds without x86), `metal/src/engine/stubs.cpp` (the same two stubs for the Metal build, in its generator's format), `cpu.cmake`, `sycl/CMakeLists.txt`, `tools/check_isa_guard.py` (the new file is a wide-ISA file) and `terminal/data/settings-register.json` (the four new switches). Base: Strata 3c18849d1. Off by default; with `STRATA_KQBW` unset Strata computes what it did before. `STRATA_KQBW=1` turns it on.

## Why

With experts on the CPU, Strata computes each expert's rows for the tokens of a decode step: one token per stream, plus the drafts. On a CPU with AVX-512 VNNI its quant layer uses 512-bit dots. A CPU with AVX-512 but without VNNI, like our Xeon Gold 6138 (Skylake-SP), gets the 256-bit dots instead: the one-row dot for one token, and from 2 tokens the x4 dot, which takes 4 weight rows at a time but still one token per call. Every token decodes the same 4- to 6-bit weight block again.

## What it does

- `kq_avx512bw.cpp` has rows for Q4_K, Q5_K and Q6_K weights against Q8_K activations, for up to 8 tokens per call. Each 256-value block is decoded once, then the integer multiply-adds run for every token from the same registers. Weight rows are prefetched 4 KiB ahead, because each expert's rows are read once per step and never stay in cache.
- It follows the 256-bit dot step for step: the integer chain up to the same 8-lane `sumi`, then the same float steps at the same width and in the same order. Integer sums don't depend on grouping, and `vpmaddubsw` gets the same byte pairs, so each token's result is the same bits as the stock dot.
- One float step is plain C in the stock dot, Q5_K's `summs += dmin * total`, so the compiler decides whether it is one FMA. The new file is compiled with `-ffp-contract=off` and has both forms. The first-use check below picks the one that matches this build.
- `native_expert.cpp` checks each type on first use, the same way Strata checks its VNNI rows: random blocks, 1 to 13 tokens, n 256 to 2560, gate/up with the SwiGLU and plain rows, against this build's own dot, bit for bit. A type that differs keeps the stock dot, and the log says so.
- When it runs: `STRATA_KQBW=1`, a CPU with AVX-512 F/BW/DQ/VL and no AVX-512 VNNI (a CPU with VNNI keeps Strata's own 512-bit dots), Strata's ISA cap at AVX-512 (`STRATA_FORCE_ISA` and `STRATA_FORCE_AVX2` keep it off), and the default build with Strata's own quant layer (`STRATA_OWN_CPU_QUANT`; the older ggml-cpu pool build keeps its dots, by reading the code: we did not build it).
- Width: 512 by default (two 32-byte groups per zmm register). `STRATA_KQBW_WIDTH=256` keeps ymm registers with AVX-512VL forms, which avoids the AVX-512 frequency drop on Skylake-SP. Both give the same bits. We measured the engine only at 512. Our llama.cpp patch L02 on the same machine was faster at 256, so it is worth trying.
- Switches: `STRATA_KQBW=1` on, `STRATA_KQBW_WIDTH=256|512`, `STRATA_KQBW_PF=<bytes>` (default 4096, below 64 = off, at most 65536), `STRATA_KQBW_MIN=N` (from N tokens per call, default 1).
- Build: the file is compiled with `-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mfma -mf16c`, no VNNI, no VBMI, only on x86. Builds without x86 and the Metal build get stubs that are never called. We checked the stub lines and `portable.cpp` with `g++ -fsyntax-only` but could not build those targets.

How to see it is on: the engine log prints `CPU K-quant expert rows: AVX-512BW, 512-bit, prefetch 4096 B, from 1 token(s); Q4_K on, Q5_K on (mins fma), Q6_K on`.

## Strata's tests

All suite results, on 3c18849d1 and on Strata main 7db50583: [TEST-RESULTS.md](TEST-RESULTS.md).

| suite | stock | with S01 |
|---|---|---|
| ctest, `cpu-check-native`, 3c18849d1 | 232 passed, 1 failed, 9 skipped of 242 | 233 passed, 1 failed, 9 skipped of 243 |
| ctest, `cpu-check-native`, 7db50583 | 236 passed, 1 failed, 9 skipped of 246 | 237 passed, 1 failed, 9 skipped of 247 |
| `tools/check`, 7db50583 | see TEST-RESULTS | py-serve failed one timing test with S01 only; run 5 more times on each tree, it failed once on stock and once with S01 ([details](TEST-RESULTS.md#toolscheck)). Every other step fails the same way on both |

The extra test is the new `kqbw_parity`, and it passes. The one ctest failure is `home_cpus_test`, on every build; it fails on this machine with or without S01.

## Exactness

- The kernel file is the same in every revision of the patch, apart from a `static_assert` message. The checks below ran on the final patch unless they say otherwise; [TEST-RESULTS.md](TEST-RESULTS.md#which-revision-of-s01-ran) lists the revisions.
- `kqbw_parity` (new ctest): 20 seeds x Q4_K/Q5_K/Q6_K x widths 512 and 256 x prefetch 0 and 4096 bytes, against this build's dot: 0 differences. It runs the same check as the first-use check.
- `kqbw_realparity` (new tool) runs the engine's own entry points, `native_gu_rows` and `native_down_rows`, on real expert rows read from the model file and writes every float. We ran the S01 build with `STRATA_KQBW` unset and set and compared the files with `cmp`:
  - UD-Q4_K_XL: Q4_K and Q5_K gate/up, Q5_K and Q6_K down. UD-Q6_K_XL: Q6_K gate/up and down;
  - all 40 layers, experts 0, 37, 101, 200 and 255, 1, 2, 3, 4, 5 and 8 tokens, widths 512 and 256;
  - byte-identical in all 4 comparisons, 47,104,000 bytes each. Every call's output differs from every other's, so the files are not trivially equal.
- With `STRATA_KQBW` unset the S01 build runs the stock code: the one-row dot for 1 token and the x4 dot from 2 tokens. So S01's rows match what stock computes. We did not run the tool on a stock binary, since the tool is part of the patch.
- End to end, outputs are not expected to be byte-identical. Strata decides during decode which experts run on the CPU and which on the GPU from timing, and S01 changes the CPU's timing. KL with Q6 against llama.cpp's Q6 logits (ratio to llama.cpp's own CPU-vs-CUDA difference, gate 1.5), one session on 9 December with revision 1, built together with other candidate patches that were switched off: RTX 3090 1.038 with S01, 1.003 and 1.037 in two runs without; RTX 3060 0.988 with S01, 1.009 and 1.012 without. The kernel checks above carry the bit-identity claim.
- The 2-stream temperature-0 answer to our 4K quote request (1,536 tokens per stream) had the same text hash in every stock and S01 run.

## Speed

Machine and method as in the [README](README.md#where-the-numbers-come-from): Q6 (UD-Q6_K_XL) with our accuracy settings, one GPU per server, each arm a fresh server start, 3 runs per step. Every tok/s below is the median of one start. All on 3c18849d1, with revision 1 of the patch unless a table says otherwise (same kernel file as the final one).

The kernels alone, one thread, 1,024 experts (1.81 GiB) of Q4_K gate/up and Q5_K down read from memory, ms per expert (`kqbw_parity --bench`). The baseline is the one-row dot for every token, which stock uses for 1 token; from 2 tokens stock uses the x4 dot, so the 2 to 4 token rows compare against a slower baseline than stock's. The baseline's gate/up uses a plain product instead of the SwiGLU.

| tokens | one-row dot | S01 | |
|---|---|---|---|
| 1 | 0.270 | 0.166 | 1.63x |
| 2 | 0.387 | 0.303 | 1.28x |
| 3 | 0.602 | 0.348 | 1.73x |
| 4 | 0.725 | 0.404 | 1.80x |

At 1 token nothing is decoded twice, so there the gain comes from the prefetch and the wider registers. We did not measure the parts apart.

RTX 3060 12 GB at 100 W, stock build against S01 build, started stock / S01 / S01 / stock:

| | stock | S01 |
|---|---|---|
| 1 stream, temperature 0 | 82.7, 78.8 (mean 80.8) | 84.7, 83.3 (mean 84.0, +4.0%) |
| 1 stream, sampled | 76.9, 79.2 (mean 78.1) | 81.1, 80.1 (mean 80.6, +3.3%) |
| 2 streams, temperature 0, total | 63.2, 64.0 | 65.4, 62.8 |
| 2 streams, sampled, total | 66.3, 68.1 | 71.0, 68.1 |
| prompt reading, 34K tokens | 881, 878 | 878, 879 |

At 1 stream the per-start medians do not overlap, but single runs do, and the two stock starts differ by 3.9 tok/s, about the size of the gain. An earlier session, early on 10 December, gave +2.5% at 1 stream (85.3 and 85.6 against 83.7 and 83.0). It was part of a screen of 7 options, with another build of the same S01 sources. At 2 streams the difference is inside the spread. In the 2-stream steps the engine's CPU expert time per window fell by 11 to 13%: 7.30 and 7.35 ms on stock against 6.55 and 6.53 ms with S01 in the quote step (2 x 1,536 tokens), 8.5 to 10.6 ms against 7.1 to 9.0 ms in the mixed-text steps.

With Strata's batch switches on (`STRATA_BATCH_MTP`, `STRATA_BATCH_SIDE_MIXER`, `STRATA_BATCH_QSA_STREAM_OPT`, `STRATA_BATCH_SLOT_RUNS` and `--prefill auto`), in a session on 11 December with revision 2 of the patch (see [TEST-RESULTS.md](TEST-RESULTS.md#which-revision-of-s01-ran)), the RTX 3060 gave, stock against S01, two starts each:

| | stock | S01 |
|---|---|---|
| 1 stream, temperature 0 | 81.5, 80.8 | 84.3, 84.9 (+4.3%) |
| 1 stream, sampled | 80.5, 79.5 | 80.6, 78.9 |
| 2 streams, temperature 0, total | 74.8, 72.1 | 79.3, 77.5 (+6.7%) |
| 2 streams, sampled, total | 80.5, 78.1 | 84.0, 85.2 (+6.7%) |

So on this card S01 adds to Strata's batch switches. On the RTX 3090 it added nothing in the same session.

RTX 3090 24 GB at 280 W, the same builds, stock / S01 / S01 / stock: 1 stream 195.5, 188.4 against 195.1, 195.1; sampled 190.2, 191.3 against 190.2, 186.2; prompt reading 1,783 and 1,785 against 1,783 and 1,777. No difference: 97% of the expert work is on the GPU.

RTX 3090 with `--expert-cache 1 --pcie-frac 0`: one expert slot in VRAM and no expert read over PCIe, so 99.9% of the expert work is on the CPU. The S01 build with `STRATA_KQBW` unset and set, started off / on / off / on / on / off / on / off:

| | off | on |
|---|---|---|
| 1 stream, temperature 0 | 59.4, 63.2, 61.0, 61.5 (mean 61.3) | 66.5, 67.7, 67.4, 65.9 (mean 66.9, +9.1%) |
| 2 streams, temperature 0, total | 55.5, 56.0, 55.4, 55.6 (mean 55.6) | 58.9, 59.3, 59.2, 59.5 (mean 59.2, +6.5%) |
| 2 streams, sampled, total | 57.4, 55.9, 55.5, 56.2 (mean 56.3) | 58.6, 58.6, 59.1, 60.3 (mean 59.2, +5.2%) |
| engine, 2-stream quote step: ms per window (of it CPU experts) | 33.3 to 34.0 (25.9 to 26.3) | 31.6 to 32.0 (24.0 to 24.3) |
| engine, 2-stream mixed-text steps: ms per window (of it CPU experts) | 33.8 to 36.4 (27.2 to 29.2) | 32.1 to 34.8 (25.3 to 27.7) |

The per-start medians of tok/s do not overlap in any row. Prompt reading was not measured in this setup.

One result we can't explain. With the adaptive expert cache frozen (`--adapt-every 0 --pcie-frac 0`), the RTX 3090 cache kept its first set of experts and about 40% of the expert work at 1 stream ran on the CPU. There S01 showed no gain: 1 stream 114.5 and 108.7 tok/s off, 110.1 and 106.1 on (2 starts each), and CPU expert time per 2-stream window inside the same spread. The all-CPU run above had even more CPU work and did gain, so memory bandwidth alone doesn't explain it.

## When it helps

S01 can only shorten the CPU part of a step. The share of expert work on the CPU at 1 stream, from the engine's decode cache hit rate:

| | expert work on the CPU | S01, 1 stream |
|---|---|---|
| RTX 3090 | 3% | no change |
| RTX 3060 | about 35% | +2.5% and +4%; +4.3% with Strata's batch switches on (temperature 0; no change sampled) |
| RTX 3090, frozen cache | about 40% | none measured |
| RTX 3090, no expert in VRAM | 99.9% | +9% |

So on Qwen4-35B-A3B it matters only on a small GPU, and only a little. It should matter more for a model whose experts mostly don't fit in VRAM, where most of each step is CPU experts, as in the last row. We have not run such a model with Strata, so that part is our expectation.

## Not measured

- CPUs other than Skylake-SP. Skylake-X has the same instructions and should behave the same. Cascade Lake and newer have AVX-512 VNNI, so S01 stays off there.
- Builds other than Linux x86-64 (the CUDA engine and Strata's CPU test presets). The patch adds stubs for builds without x86 and for Metal, and avoids POSIX-only calls in the tool, but we did not build for arm64, macOS, Windows, HIP or SYCL, or the ggml-cpu pool build.
- Other models.
- Prompt reading with Strata's default CPU prompt share. All our runs set `STRATA_PREFILL_CPU_SHARE=0` and `--batch 2`, so the prompt's experts ran on the GPU, and S01 left prompt speed unchanged. Strata's default puts part of short prompts' expert work on the CPU, where S01 could matter; we did not measure it.
