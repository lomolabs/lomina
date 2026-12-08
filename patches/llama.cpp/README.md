# llama.cpp patches and settings for Qwen4-35B-A3B

While we tuned Lomina for Qwen4-35B-A3B, we also tuned llama.cpp for the same model on the same machine, so the comparison in [docs/QWEN4.md](../../docs/QWEN4.md) is fair. This folder has what came out of that: three patches for llama.cpp, the server settings we use, and the tests and numbers behind them. The patches apply with `git am` to llama.cpp [5bc3f57a4](https://github.com/ggml-org/llama.cpp/commit/5bc3f57a4c96b5dc1e3537404643a969db190c2e) (7 December 2026).

You don't need Lomina for any of it. Take one patch, all three, or only the settings.

| | What it does | Default | Outputs | Measured on 5bc3f57a4 |
|---|---|---|---|---|
| [Settings](SETTINGS.md) | draft ubatch 512, dense weights in VRAM, experts in pinned memory | flags only | can change, KL-checked | 2.1x decode on an RTX 3060, 1.25x on an RTX 3090 (on 59b716523) |
| [L01](L01-server-kv-full-with-drafts.md) | when the KV cache is full with drafts, only the request that cannot fit gets the usual context size error, and the other requests go on | always on | same as stock | prompts that do not fit together: stock fails both, L01 ends one and serves the other; cache full during decode: stock ends one request with an internal "speculative batch index" error, L01 ends it with the usual context size error (cases and speed measured with the first L01 version, which differs only in the ended request's response); decode speed within noise (15.6 vs 15.6 tok/s at 1 stream, 19.5 vs 20.3 at 2, RTX 3060) |
| [L02](L02-avx512-kquant-expert-dots.md) | AVX-512BW dots for Q4_K/Q5_K/Q6_K experts with 1-7 tokens | on, `GGML_CPU_KQ512=0` off | bit-identical | decode +6.4% to +11.2% in `llama-server` (RTX 3060 and RTX 3090, 1 and 2 streams); `llama-bench` tg128 about +32% with every expert on the CPU (rough, large spread) |
| [L03](L03-avx512-q8_0-tiles.md) | AVX-512BW Q8_0 x Q8_0 tiles in llamafile sgemm | on, `GGML_CPU_Q8SG=0` off | bit-identical | +1.6% / +3.2% (1 / 2 streams), inside the run-to-run spread; we don't use it |

"Bit-identical" means the same output bits as stock llama.cpp. For the kernels we compared every output bit for bit against stock's own compiled code: on random and extreme blocks, on every row of the model's 412 Q8_0 tensors (L03), and on every row of 4 of the 256 experts in each of the 123 expert tensors (L02). The placement setting does change low bits, because layers move between the CPU and CUDA backends. There we measured KL divergence against llama.cpp's own all-GPU CUDA run, with llama.cpp's own CPU-vs-CUDA difference as the yardstick. The draft ubatch setting can change greedy output on long prompts, like MTP drafts themselves do. We compared it token by token on 59 prompts.

llama.cpp's own test suites, on CPU-only builds of 5bc3f57a4, each build against stock. The server tests check each build as a whole; the new kernels themselves are checked by `test-backend-ops` and our parity runs:

| suite | stock | + L01 | + L02 | + L02 + L03 |
|---|---|---|---|---|
| ctest | 77 / 77 | 77 / 77 | 77 / 77 | 77 / 77 |
| `test-backend-ops -b CPU`, all ops | 27,395 / 27,395 | not run (no ggml change) | 27,407 / 27,407 | 27,407 / 27,407 |
| server tests as in `tests.sh` (`-m "not slow"`) | 673 passed, 0 failed | 675 passed, 0 failed | 673 passed, 0 failed | 673 passed, 0 failed |
| L01's two new tests, 5 runs | fail 5 of 5 | pass 5 of 5 | | |

The same 10 server tests are skipped on every build, by the tests themselves: Windows-only, slow-marked, or needing docker or podman on the machine. The extra 12 backend cases and 2 server tests are the patches' own new tests. The suites found one real problem on the way, in our first L01 version; it is fixed, and the [L01 notes](L01-server-kv-full-with-drafts.md) explain it.

On llama.cpp master [aa16847d7](https://github.com/ggml-org/llama.cpp/commit/aa16847d7c49c1094d076dc8e1cdd2413b485a98) (master as of 8 December 2026) the three patches apply unchanged with `git am` and pass the same suites, and L01's new tests fail on stock master 5 of 5. All results, one section per patch to link to: [TEST-RESULTS.md](TEST-RESULTS.md) ([L01](TEST-RESULTS.md#l01), [L02](TEST-RESULTS.md#l02), [L03](TEST-RESULTS.md#l03)).

## Apply

```sh
git -C llama.cpp checkout 5bc3f57a4c96b5dc1e3537404643a969db190c2e
git -C llama.cpp am /path/to/lomina/patches/llama.cpp/0001-*.patch   # L01
git -C llama.cpp am /path/to/lomina/patches/llama.cpp/0002-*.patch   # L02
git -C llama.cpp am /path/to/lomina/patches/llama.cpp/0003-*.patch   # L03, needs L02
```

L01 and L02 each apply alone. Build as usual. [TESTING.md](TESTING.md) has the commands for every check in these notes.

## Where the numbers come from

- 2x Xeon Gold 6138 (Skylake-SP, AVX-512 without VNNI), 16 threads on cores 0-7 and 20-27, memory interleaved over both NUMA nodes.
- One GPU per server: RTX 3090 24 GB capped at 280 W, or RTX 3060 12 GB capped at 100 W.
- Debian, GCC 14, CUDA 13. Release builds with `GGML_NATIVE=ON`.
- Qwen4-35B-A3B from `unsloth/Qwen4-35B-A3B-GGUF` (revision a1d33fca), folder `UD-Q4_K_XL`, two shards.
- `llama-server` arguments for every speed run on 5bc3f57a4 (the patch notes say what changes):

```sh
GGML_CUDA_GRAPH_OPT=0 llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --no-mmproj \
  --numa numactl --threads 16 --threads-batch 16 --cpu-mask 0xff000ff --cpu-mask-batch 0xff000ff \
  --cpu-strict 1 --cpu-strict-batch 1 --device CUDA0 --split-mode layer \
  --parallel 2 --ctx-size 262144 --kv-unified --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on \
  --fit on --fit-target 1280 \
  --load-mode mmap --lazy-mode on --batch-size 8192 --ubatch-size 2048 \
  --cache-prompt --ctx-checkpoints 0 --checkpoint-min-step 8192 --cache-ram 0 --no-cache-idle-slots --cache-reuse 0 \
  --jinja --reasoning on --spec-type draft-mtp --spec-draft-n-max 2
# --fit-target 1280 on the RTX 3060, 1600 on the RTX 3090
```

  The systemd unit ran with `CPUAffinity=0-7 20-27` and `NUMAPolicy=interleave`. The client sent chat requests at temperature 0 with 512 output tokens per stream.
- Each speed comparison ran back to back in one session (except the RTX 3060 stock-vs-L02 table, two sessions half an hour apart): stock and patched builds of the same commit with the same options, or one binary with the patch's switch off and on, each arm a fresh server start, with the GPU cooled to 63 C before each arm. Runs at different times differed by up to about 7%, so we only compare inside one session.

The patches' numbers are on 5bc3f57a4 unless a note says 59b716523 (3 December 2026), where we first wrote and measured them. The settings were measured on 59b716523.

## Status

- Not submitted to llama.cpp yet. We want to ask the maintainers first. L01 is a server-side fix for [#24840](https://github.com/ggml-org/llama.cpp/issues/24840), where the assigned maintainer wrote that the best way is probably to handle sub-batching inside libllama. The issue is still open on 7 December 2026. L02 adds a new x86 path. If they want them, we will send them as separate PRs.
- We keep these patches applying to current llama.cpp while we run Qwen4 on llama.cpp. If we stop, this README will say so.
- llama.cpp is by Georgi Gerganov and the ggml-org contributors, under the MIT license. These patches are under the same license.
