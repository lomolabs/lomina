# Strata on our machine, and one patch for older Xeons

Lomina is built on [Strata](https://github.com/Niko1221/Strata), by Niko1221 and the Strata contributors. On 9 and 10 December 2026 we built current Strata ([3c18849d1](https://github.com/Niko1221/Strata/commit/3c18849d1ec6a9d737c05a691b0f339f502da6e5), 8 December 2026) for our machine and ran it through the same tests as our own Lomina Qwen4 builds. At one stream and in prompt reading it beat what we tuned ourselves, so Strata is our base now. This folder has the numbers, and the one patch from our tuning that still helps on top of it.

You don't need Lomina for any of it.

## What Strata does here

Qwen4-35B-A3B, UD-Q4_K_XL, one GPU per server. Strata ran with its own setup defaults, our Lomina builds with their production settings. Both engines read the same GGUF file. Both draft with Qwen's updated MTP weights: Strata packs them from Qwen's release, Lomina now reads them from the updated GGUF (see the update below). Strata's setup also rounds the 302 dense tensors to BF16 for its own pack, the same as for every user. Strata was measured on 9 December 2026, the Lomina columns on 12 December, with the same steps and clients. tok/s, each engine started twice, 3 runs per start, the mean of the two medians:

| | RTX 3090 Lomina | RTX 3090 Strata | RTX 3060 Lomina | RTX 3060 Strata |
|---|---|---|---|---|
| 1 stream, temperature 0 | 152 | **223** (+47%) | 70 | **91** (+30%) |
| 1 stream, sampled | 134 | **209** (+57%) | 65 | **89** (+37%) |
| prompt reading, 34K tokens | 2,900 | **3,424** (+18%) | 1,083 | **1,380** (+27%) |
| 2 streams, temperature 0, total | 172 | 181 | **88** | 75 |
| 2 streams, sampled, total | 163 | **189** (+16%) | **83** | 76 |

Update, 12 December. Our first version of this table was not fair to Lomina. Strata builds its MTP drafter from Qwen's updated MTP weights of 7 December. Our Lomina builds still used the MTP layer of the GGUF file from 4 December. Unsloth has since put the updated layer into the file, so we measured Lomina again with it, old and new file back to back (old, new, new, old). On the RTX 3090 the new layer gives Lomina +10% at one stream and +12% sampled, with more MTP drafts accepted (72% against 62%). At two streams it changes nothing beyond noise. On the RTX 3060 it is 3% slower at one stream and the same at two streams. The old file measured the same day was within 5% of our 9 December numbers, so the two sessions compare well. Greedy text is the same with both files. Strata still leads at one stream and in prompt reading.

Accuracy is in the same band as ours. We measure KL divergence against llama.cpp's own logits of the same file and divide it by llama.cpp's own CPU-vs-CUDA difference. Strata got 0.96 on the RTX 3090 and 1.06 on the RTX 3060. Our gate is 1.5.

The bigger quant is fast too. With UD-Q6_K_XL and our accuracy settings (listed below), Strata did 197 tok/s on the RTX 3090 and 83 tok/s on the RTX 3060 at one stream, in a session on 10 December. That is more than our Lomina builds do with the smaller Q4 file, also with the updated MTP layer. Different sessions, so compare roughly. Its KL to llama.cpp's Q6 logits was at llama.cpp's own CPU-vs-CUDA level, a ratio of 0.97 to 1.04 over our runs.

What made it easy to test and build on:

- The `q4_lite` build (`-DSTRATA_GEOMETRY=q4_lite`) compiles the kernels for Qwen4-35B-A3B's shape. On CUDA and HIP it adds Qwen4 decode and prompt kernels, which Strata ported from alesha-pro's qwen4-opt branch. We did not measure how much of the single-stream lead comes from them.
- Fast CPU kernels check themselves. The AVX-512 VNNI expert rows compare their output with the build's own dot on first use, and fall back to it if a single bit differs. The CPU test preset registers 24 parity tests and an ISA guard.
- Every `STRATA_*` switch is in `terminal/data/settings-register.json` with its status. The engine log names the speed switches it turns on and says they are exact ("19 exact speed switches on by default" on our RTX 3090, 18 on the RTX 3060). So we could test each option alone and know what it claims.
- Strata's own batch switches help at 2 streams. On top of `STRATA_BATCH_MTP=1`, adding `STRATA_BATCH_SIDE_MIXER=1`, `STRATA_BATCH_QSA_STREAM_OPT=1` and `STRATA_BATCH_SLOT_RUNS=1` gave +0.5% to +8.7% total on the RTX 3090 and +0.8% to +3.6% on the RTX 3060 (Q6, two sessions each, temperature 0 and sampled). Greedy text stayed the same as at one stream.
- `--prefill auto` read 34K-token prompts 54% faster on the RTX 3090 and 24% faster on the RTX 3060 than our fixed `--prefill 4096`, with KL unchanged.

With Strata's setup defaults, our Lomina build still wins at 2 streams on the RTX 3060, the smaller card, where most experts live in system RAM. With Strata's own batch MTP on (plus `STRATA_ROW_PF=4096` and `STRATA_DOT_X4=1`, which gave no gain alone), Strata did 87.3 tok/s there at temperature 0, and 87.9 and 91.5 sampled. That was a later session on the Q4 file, and a model download partly ran at the same time, so compare roughly: close at temperature 0, ahead when sampled.

## The patch

| | What it does | Default | Outputs | Measured on 3c18849d1, Q6, 1 stream |
|---|---|---|---|---|
| [S01](S01-avx512bw-kquant-expert-rows.md) | AVX-512BW CPU expert rows for Q4_K/Q5_K/Q6_K on CPUs with AVX-512 but without VNNI (Skylake-SP, Skylake-X) | off, `STRATA_KQBW=1` turns it on | rows bit-identical to the stock dot | RTX 3060: +2.5% and +4% (two sessions); with Strata's batch switches on, +4.3% at 1 stream (temperature 0; no change sampled) and +6.7% at 2 streams. RTX 3090: no change. RTX 3090 with 99.9% of expert work on the CPU: +9%, and +5% to +7% at 2 streams |

On a CPU with AVX-512 VNNI, Strata's quant layer runs its own 512-bit dots. Our Xeon Gold 6138 (Skylake-SP) has AVX-512 but no VNNI, so every K-quant expert row ran on the 256-bit dots, one token per call. S01 adds rows for AVX-512 F/BW/DQ/VL. They take up to 8 tokens per call, decode each weight block once and prefetch the weights, and each token gets the same bits as from the 256-bit dot. Like Strata's VNNI rows, they check themselves on first use. On a CPU with VNNI they stay off.

It likely matters only for larger models whose experts run mostly on the CPU. On Qwen4-35B-A3B most of the work stays on the GPU, and the gain grows with the share of expert work on the CPU:

| setup, 1 stream | expert work on the CPU | S01 |
|---|---|---|
| RTX 3090 | 3% | no change |
| RTX 3060 | about 35% | +2.5% and +4% |
| RTX 3090, frozen expert cache | about 40% | none measured |
| RTX 3090, no expert in VRAM | 99.9% | +9% |

A model too big for the GPU's memory spends most of each step on CPU experts, like the last row. That is where we expect S01 to help, but we have not run such a model yet. The frozen-cache case showed no gain and we don't know why. The [notes](S01-avx512bw-kquant-expert-rows.md#speed) have the details.

## Apply

```sh
git -C Strata checkout 3c18849d1ec6a9d737c05a691b0f339f502da6e5
git -C Strata am /path/to/lomina/patches/strata/0001-*.patch
cmake -S Strata/engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata
STRATA_KQBW=1 build/strata --serve ...   # the engine log says "CPU K-quant expert rows: AVX-512BW" when it is on
```

The patch also applies to [7db50583](https://github.com/Niko1221/Strata/commit/7db50583baa0), Strata main on 10 December 2026 (94 commits later), with `git am -3`. Plain `git am` stops there on moved context in `cpu.cmake`, and the 3-way merge sorts it out. Strata's CPU suites show no regression on that base either: [TEST-RESULTS.md](TEST-RESULTS.md). [TESTING.md](TESTING.md) has the commands for the main checks.

We built the patch for Linux x86-64: the CUDA engine and Strata's CPU test presets. Other builds get stubs: `portable.cpp` for builds without x86, and two stubs in the Metal build's `stubs.cpp`, written by hand in the format of its generator, `gen_stubs.py`. We checked the stub lines and `portable.cpp` with `g++ -fsyntax-only`, but we could not build for arm64, macOS, Windows, HIP or SYCL.

The speed, KL and bench numbers come from earlier revisions of the patch ([which ones](TEST-RESULTS.md#which-revision-of-s01-ran)). Their kernel file differs from the final one only in a `static_assert` message, so the rows they compute are the same. The later changes are the CPU gate, the stubs and the test tool.

## Where the numbers come from

- 2x Xeon Gold 6138 (Skylake-SP, AVX-512 without VNNI). The server runs on 16 cores, 0-7 and 20-27, with memory interleaved over both NUMA nodes.
- One GPU per server: RTX 3090 24 GB capped at 280 W, or RTX 3060 12 GB capped at 100 W.
- Debian 13, GCC 14, CUDA 13.3. Strata built as in Apply above, served by Strata's own `terminal/serve/server.py` with 2 slots.
- Qwen4-35B-A3B from `unsloth/Qwen4-35B-A3B-GGUF`: UD-Q4_K_XL at revision a1d33fca, UD-Q6_K_XL at revision 85a51187. Prepared the way Strata's `setup.py` does it, which also writes a uniform expert profile.
- Engine line for the Q6 runs: `--expert-profile <setup's profile> --expert-cache auto --prefill 4096 --vram-reserve-mib 512 --kv fp16 --max-context 262144 --kv-resident 32768` (16384 on the RTX 3060) `--batch 2 --conversation-cache-mib <setup's value> --mtp <the MTP head> --spec 3 --spec-min-p 0.5`.
- Our accuracy settings for the Q6 numbers: `--kv fp16`, `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_HC_Q8=1`, `STRATA_PREFILL_CPU_SHARE=0`, `STRATA_ADAPT_FETCH=0`. Strata's setup uses int8 K/V, which reads prompts faster.
- Requests: decode is a 40-token prompt and 512 tokens out, at temperature 0 and sampled. 2 streams send two such requests at once. Prompt reading is one 34K-token prompt.
- Each comparison ran in one session: arms in the order A B B A on each GPU, each arm a fresh server start, the GPU cooled to 63 C before each step, 3 runs per step. Runs at different times differ by several percent, so we compare only inside one session.
- KL: teacher-forced on 6 prompts, 2,492 scored positions, top 256 log-probabilities per position, against llama.cpp's CUDA logits of the same file. On one prompt we lost 12 of 209 positions to a defect in our input file. The same file fed both engines.

## Status

- Not sent to Strata yet. We want to ask the maintainers first if they want an x86 path for CPUs without VNNI.
- We keep S01 applying to current Strata while we use it. If we stop, this README will say so.
- Strata is under the MIT license, and so is S01.
