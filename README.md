<img src="docs/images/lomo-dev-mark.png" alt="lomo.dev" width="64" height="64">

# Lomina

Built on the [Strata](https://github.com/Niko1221/Strata) inference engine, tuned for workstation and server loads: exact, full-context LLM
serving on a two-socket workstation, measured against llama.cpp.

[![Checks](https://github.com/lomolabs/lomina/actions/workflows/public-checks.yml/badge.svg?branch=main)](https://github.com/lomolabs/lomina/actions/workflows/public-checks.yml)
[![CodeQL](https://github.com/lomolabs/lomina/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/lomolabs/lomina/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**This branch, `qwen4`, adds Qwen4-35B-A3B:** hyper-connections, the n-gram embedding table, QSA sparse attention and
the model's own MTP drafts, measured against llama.cpp on an RTX 3090 and an RTX 3060. See [docs/QWEN4.md](docs/QWEN4.md).
Our llama.cpp patches and settings for the same model, with their tests and numbers, are in
[patches/llama.cpp](patches/llama.cpp/).

**Strata engine + Lamina fork + [67 engine patches](docs/PATCHES.md) + Linux performance tuning.** Each patch is one commit, and
[docs/PATCHES.md](docs/PATCHES.md) lists them all by area, with links; the report measures what they do.

[Patches](docs/PATCHES.md) · [Report](https://perf.lomo.dev/notes/system-performance-workbench/) · [PDF](https://perf.lomo.dev/downloads/system-performance-workbench.pdf) · [Dependencies](#dependencies) · [Build and run](#build-and-run) · [Security](SECURITY.md) · [lomo.dev](https://lomo.dev) · [Work with us](https://lomo.dev/contact/)

[Strata](https://github.com/Niko1221/Strata), by Niko1221 and the Strata contributors, is the engine all of this stands on.
[Lamina](https://github.com/eddoursul/Lamina) by Eddoursul is a fork of Strata, and Lomina is [lomo.dev](https://lomo.dev)'s
fork of Lamina, tuned for workstation and server loads. It serves
Qwen3.8-Flash-Next, a mixture-of-experts model with 125 billion parameters besides its per-layer embedding tables, as
two or four full-context streams on a ThinkStation P920 announced in 2017, with an RTX 3090 (24 GB) and an RTX 3060
(12 GB). Consumer cards, no NVLink between them. We measured it against llama.cpp on the same weights.

> **Built for workstation and server hardware, not desktop PCs.** Lomina is tuned for machines with two CPU sockets
> and NUMA nodes, many memory channels, well over 100 GiB of RAM and dedicated NVIDIA GPUs with fixed power limits. The
> tuning borrows practices from datacenter and telecom NFV (network functions virtualization) hosts: pinned
> cores, NUMA-local memory, huge-page backing, GPU interrupts kept off the engine's cores and capped GPU power. It
> cannot be expected to run optimally on a desktop PC. On a PC, start from [Strata](https://github.com/Niko1221/Strata), made for consumer
> hardware, or from upstream Lamina's defaults; check which defaults trade exactness for speed, and measure each
> switch before you keep it.

[![One stream against llama.cpp --fit: decode speed and energy per output token](docs/figures/t45-llamacpp-ratios-wide.svg)](https://perf.lomo.dev/notes/system-performance-workbench/#against-llama-cpp)

*One stream, the same box and weights, against llama.cpp --fit, the faster llama.cpp setup that loaded. MTP drafts on
our side only. The report calls this engine Lamina, its upstream's name; it is the build in this repository.*

Better hardware was not an option for this box, so we tuned the software and the Linux system instead. The hard part
is keeping two unequal GPUs and the CPU busy at the same time. The speed and memory changes sit behind environment
switches that are off by default.

## Results

| What | Result |
| --- | --- |
| Precision | routed experts from 4-bit to 6-bit (gate and up 4.5 to 6.56 bits per weight, down 6.0 to 8.5; Unsloth's UD-Q4_K_XL to UD-Q6_K_XL), on 16 cores where our Strata build ran 4-bit on 36 |
| Accuracy | Q6 minus Q4 is +0.1 points over 4,791 paired items in seven suites (95% CI -0.45 to +0.63): no measurable difference |
| Two streams | +85% throughput on 60% fewer cores: 102.5 and 103.6 tok/s on 16 cores, against 55.6 tok/s for our first 40-core configuration and +15% over our best 40-core result, 6-bit both times |
| Four streams | 126.8 tok/s together, 1.41x our Strata build's one stream, on 16 cores instead of 36; cached second turns of four 32K conversations, the first turns 18.2 tok/s (two different measuring setups) |
| Against llama.cpp | one stream decodes 3.87x to 4.73x faster than llama.cpp --fit, same file, cores and power caps; 4.70x and 4.73x on the like-for-like 4K prompt; MTP drafts on our side only |
| Energy | 2.17x to 7.38x less energy per output token than llama.cpp --fit, prompt read included; MTP drafts on our side only |
| Close to llama.cpp | the same top next token as llama.cpp --fit at 97.75% of positions; mean KL divergence 0.0038 nats (a lower bound), where llama.cpp's own two placements differ by 0.0020 |
| Same output | 0 skipped experts; 797 temperature-0 answers compared at different numbers of requests in flight, from 1 to 5: all byte-identical |

The conditions behind each line are in the report. "Exact" in this repository means: on the checked cases, at
temperature 0, the engine gives its reference output byte for byte. "Exact math" and `--expert-math exact` below mean
something narrower: an expert gives the same bits on either GPU and on the CPU. Some GPU files are built with fast math, to match
llama.cpp's CUDA arithmetic. The int8 KV cache and the BF16 read of the mixing matrices do round; the report measures
both.

[![What went up: bits per weight in the three weight groups that differ between the two files](docs/figures/p1-precision-up-wide.svg)](https://perf.lomo.dev/notes/system-performance-workbench/#results)

## The box

- Lenovo ThinkStation P920: 2x Xeon Gold 6138 (40 cores), six DDR4-2400 channels per socket
- RTX 3090 24 GB and RTX 3060 12 GB on PCIe 3.0, no NVLink
- 16 of the 40 cores for the engine, 8 per socket; the other 24 run other work
- GPU power capped about 12% below stock, 460 of 520 W
- Model: Qwen3.8-Flash-Next, Unsloth's UD-Q6_K_XL

## What we changed in the engine

67 commits on upstream Lamina commit
[26052602](https://github.com/eddoursul/Lamina/commit/26052602f00aa4339fd5b26076e6e3a73a852b28), the engine the report
measured, and three after the series: a format fix in a test tool that a CodeQL scan found, a log line, and docs
brought up to date. Each one is listed, with a link, in [docs/PATCHES.md](docs/PATCHES.md). Later commits add this
repository's checks and documents and change no engine code; one adds a missing `#include` to a test for GCC. From commit 17 on, most
commit messages explain the change and why the output stays exact; the first 16 carry a subject line only.

- **Exact math on both GPUs and the CPU.** Exact contracts for the Q6_K and Q8_0 expert layers of the 6-bit file, so an
  expert gives the same bits on either GPU and on the CPU. GPU expert dots from word loads and dp4a
  (`LAMINA_EXACT_DP4A`).
- **The CPU expert pool and memory placement.** The expert arena on 2 MiB huge pages (`LAMINA_ARENA_HUGEPAGES`), split
  per NUMA node with each node's experts drained locally (`LAMINA_ARENA_NUMA_SPLIT`), software prefetch in the CPU
  expert kernels with an exact Q6_K row kernel (`LAMINA_KQ_PREFETCH`), and the spare core running a pool worker
  (`LAMINA_POOL_NO_SPARE`).
- **Batch slots for two and four streams.** Isolated batch slots with fair prompt scheduling (`--batch`), MTP drafts
  per slot, and slots that share one copy of the draft weights (`LAMINA_BATCH_MTP_SHARE`).
- **Two GPU lanes.** A batch window split at the slot boundary (`LAMINA_BATCH_SPLIT`), its two halves run side by side
  on two GPU lanes (`LAMINA_BATCH_CONCURRENT`), and three- and four-slot windows split too
  (`LAMINA_BATCH_SPLIT_MULTI`).
- **Prompt reuse across chat turns.** A slot resumes what it already holds (`LAMINA_BATCH_SLOT_RESUME`) and restores a
  turn checkpoint when the next turn agrees with it (`LAMINA_BATCH_TURN_REUSE`).
- **Two-tier K/V.** Near cells in VRAM, far cells in pinned host memory, so four full-context streams fit on two
  consumer GPUs (`LAMINA_KV_NEAR_CELLS`, `LAMINA_KV_FAR_STAGE`, `LAMINA_KV_ZERO_BOUNDED`).
- **Admission and long prompts.** First come, first served slot admission (`LAMINA_QUEUE_FIFO`) and decode windows
  inside a long prompt read (`LAMINA_PREFILL_YIELD_MS`).
- **Non-finite windows.** A non-finite batch window is replayed, isolated and resumed, and never continued from a
  replay (`LAMINA_BATCH_NAN_RECOVER`).
- **Stop markers.** A stop marker's text waits for the next token, so a reply that would loop on the marker ends
  (`LAMINA_MARKER_HOLD`).
- **Counters.** Window, pool, selection and prompt-chunk counters, all diagnostics only.

Some fixes and server changes in the series apply without a switch.

[![Two streams, step by step, from the first configuration to the current profile](docs/figures/r2-two-stream-steps-wide.svg)](https://perf.lomo.dev/notes/system-performance-workbench/#the-method)

The report runs two profiles: q6-dual (two streams) and q6-quad (four streams).

| Change | Switch | q6-dual | q6-quad |
| --- | --- | --- | --- |
| Exact GPU expert dots from word loads and dp4a | `LAMINA_EXACT_DP4A` | 4 | 4 |
| Expert arena on 2 MiB transparent huge pages | `LAMINA_ARENA_HUGEPAGES` | 1 | 1 |
| Expert arena split per NUMA node, each node's experts drained locally | `LAMINA_ARENA_NUMA_SPLIT` | 1 | 1 |
| Software prefetch in the CPU expert kernels, exact Q6_K row kernel | `LAMINA_KQ_PREFETCH` | 1 | 1 |
| The spare core runs a pool worker | `LAMINA_POOL_NO_SPARE` | 1 | 1 |
| Batch slots share the MTP draft weights | `LAMINA_BATCH_MTP_SHARE` | 1 | 1 |
| Slot resume and multi-turn prompt reuse | `LAMINA_BATCH_SLOT_RESUME`, `LAMINA_BATCH_TURN_REUSE` | 1 | 1 |
| Split batch windows on two GPU lanes | `LAMINA_BATCH_SPLIT`, `LAMINA_BATCH_CONCURRENT` | 1 | 1 |
| Split three- and four-slot windows too | `LAMINA_BATCH_SPLIT_MULTI` | | 1 |
| First come, first served slot admission | `LAMINA_QUEUE_FIFO` | | 1 |
| Decode windows inside a long prompt read | `LAMINA_PREFILL_YIELD_MS` | | 500 |
| Two-tier K/V: near cells in VRAM, far cells in pinned host memory | `LAMINA_KV_NEAR_CELLS` | | 32768 |
| The far stage and bounded zeroing for the two-tier K/V | `LAMINA_KV_FAR_STAGE`, `LAMINA_KV_ZERO_BOUNDED` | | 1 |
| Recover from a non-finite batch window | `LAMINA_BATCH_NAN_RECOVER` | | 1 |
| A stop marker's text waits for the next token | `LAMINA_MARKER_HOLD` | 1 | 1 |

Both profiles also set upstream's `LAMINA_KQ256` and `LAMINA_POOL_FUSED`. In the series but not in these profiles,
among others: elastic K/V per slot (`LAMINA_BATCH_KV_GROW`), overlapped drafts (`LAMINA_BATCH_CYCLE`), finer pool parts
(`LAMINA_POOL_DOWN_SPLIT`), FP32 GDN correction (`LAMINA_GDN_FP32_CORRECTION`), the lane fallbacks
(`LAMINA_BATCH_CONCURRENT_MIN_ROWS`, `LAMINA_BATCH_NAN_FALLBACK`) and the counters (`LAMINA_BATCH_STATS`,
`LAMINA_BATCH_NANSCAN`, `LAMINA_KV_SEL_STATS`, `LAMINA_PREFILL_TIMING`).

Longer write-ups: [FLASH_BATCH](docs/FLASH_BATCH.md), [CONCURRENCY](docs/CONCURRENCY.md),
[KV_TIERS](docs/KV_TIERS.md), [MARKER_HOLD](docs/MARKER_HOLD.md),
[NUMERICAL_REFERENCE](docs/NUMERICAL_REFERENCE.md). Where a write-up has a status line, it says which profile turns
the switch on; the measured numbers are in the report.

## What we changed in Linux

The host settings are not in the repository; the NUMA split and the huge pages above also need their engine
switches. The report measures most of them with A/B runs interleaved in one session. Pinning ran once per server start
and is reported as a range, interrupt placement is a count, and the power caps are a setting without a measured
effect.

- Thread pinning: the engine on 16 of the 40 cores, 8 per socket.
- NUMA placement: each socket's threads read memory local to that socket, together with the engine's NUMA split.
- Huge pages: how the kernel backs the expert arena, and what page walks cost without them.
- Hardware prefetchers kept on: switching them off on the engine cores costs 12.2-17.3% of decode speed.
- Interrupts: GPU interrupt handlers run on cores other than the engine's.
- GPU power caps about 12% below stock.

## How we tested

**The exactness rule.**

- Temperature-0 output stays byte-identical by default. Every switch is off by default, except `LAMINA_ADMIT_LOG` (an
  admission log line under `--batch`, on by default), and with any other switch unset its new code does not run.
- Placement and memory switches (huge pages, the NUMA split, the spare core, shared draft weights) change no value.
  Each expert row is still computed whole, and the host adds the rows in a fixed order.
- Switches that compute the same values another way must give the same bits. `kq_parity` checks the prefetching CPU
  kernels bit for bit; for the dp4a GPU dots, `native_expert_parity --bench` prints output hashes to compare by hand.
- Every speed change is checked against temperature-0 output hashes of a reference set before it goes into a profile.
- Turn reuse and slot resume are a possible exception: on an earlier build, long follow-up turns resumed from
  saved state differed from a cold re-read of the same conversation in 7 of 8 conversations. The two sides also
  differed in build and settings, and the cause is not isolated.
- The marker hold ends a reply that would loop on a stop marker; every other reply stays byte-identical.
- Our profiles run upstream's `--expert-math exact`. Upstream's default is `fast`. `LAMINA_GDN_FP32_CORRECTION` changes
  rounding and stays out of our profiles.

**Tests in the tree.** Lomina adds 22 test files under [tests/](tests/) and extends `tests/server/test_http.py`:
CPU exactness tests (`exact_q6_test`, `rope_table_test`, `secondary_activation_test`), the K/V tiers and the elastic K/V
(`kv_tier_test`, `kv_far_stage_test`, `kv_elastic_subset_test`, which need a GPU and exit with 77 without one), the batch scheduler
with a recorded baseline (`flash_batch_test`, `flash_batch_combined_test`, `flash_batch_yield_test`), non-finite
handling (`nan_recovery_test`, `nan_scan_test`, `nonfinite_retry_test`), the counters (`batch_stats_test`,
`sel_stats_test`), the server's slot queue and admission order (`slot_queue_test`, `engine_queue_fifo_test`,
`engine_retiring_test`, `terminal_error_test`), the MTP adapter (`test_batch_mtp_adapter.py`) and the server's HTTP
behaviour (`test_marker_hold.py`, `test_nonfinite_retry.py`, `test_vision_cache.py`). The parity tools `kq_parity`
and `numa_test` are in `src/kernels/cpu`.

**On the box.** Temperature-0 output hashes of a reference set for every speed change; 797 answers compared at
different numbers of requests in flight; seven accuracy suites, Q4 against Q6 (GSM8K, IFEval, MMLU-Pro, HumanEval+,
MBPP+, BFCL, RULER); next-token agreement with llama.cpp on the same weights, teacher-forced; energy per output token
from RAPL (each socket's package and DRAM) plus both GPUs' board power. Method and results:
[the report](https://perf.lomo.dev/notes/system-performance-workbench/).

[![Q4 against Q6, suite by suite: every interval includes zero](docs/figures/a11-accuracy-q4-q6-wide.svg)](https://perf.lomo.dev/notes/system-performance-workbench/#same-output-measured-quality)

## Security checks

- **Public checks** on every push to `main` and every pull request: the Python tools' tests, the CPU batch scheduler
  test built with GCC, and a TruffleHog secret scan of the new commits, and of the whole history once a week
  ([public-checks.yml](.github/workflows/public-checks.yml)). The engine's build, the server tests and the GPU tests
  need CUDA, a GPU or a model file, so they are not run here (CONTRIBUTING.md says how to run them).
- **CodeQL** on every push to `main`, every pull request and once a week, with GitHub's security-extended queries over
  the C/C++ host code (scanned without a build, which leaves out the CUDA files), the Python, the web UI's JavaScript
  and the workflow files ([codeql.yml](.github/workflows/codeql.yml)).
- **Dependabot** alerts on known vulnerabilities in the Python packages of requirements.txt and requirements-build.txt
  and opens a fix when one is found (repository settings), and keeps the pinned GitHub Actions current. **Dependency review** checks pull requests for new vulnerable dependencies (GitHub runs it for public repositories).
- Before publication: CodeQL with the same queries over the final code, Gitleaks and TruffleHog over the whole history,
  and an independent review of the whole history for leaks. No real secrets: Gitleaks' 14 hits are a protocol field
  name and a test's fake values, and TruffleHog found none. Against upstream's code, CodeQL found two new results, both
  in Lomina's code: a format mismatch in a test tool, fixed in commit 68 ([docs/PATCHES.md](docs/PATCHES.md)), and a
  test that writes its transcript to a path from an environment variable, which is intended. About 40 results in
  upstream's code remain as upstream publishes them.
- Report a vulnerability: [SECURITY.md](SECURITY.md).

## Dependencies

[LAMINA.md](LAMINA.md#what-you-need) has upstream's full list, with the other models it runs.

**To build**

- Linux with GCC. That is what we build and run on; upstream Lamina also builds on Windows with Visual Studio 2022's
  C++ tools, but we have not tested Lomina there. The code is C++20.
- The CUDA toolkit 13.0 or newer, and an NVIDIA driver for CUDA 13.
- CMake 3.24 or newer and Ninja. Setup installs the versions `requirements-build.txt` pins (CMake 4.4.3, Ninja 1.13.2)
  into its own Python environment.
- Git to clone, and network access for the first build: setup fetches llama.cpp at the pinned commit `3cf03257`.
- Python 3.10 or newer for setup. The tools and their tests use the packages pinned in `requirements.txt` (numpy,
  PyYAML, tqdm), and `regex`.

**To run it as the report did**

- NVIDIA GPUs of compute capability 8.0 or newer. The report's box has an RTX 3090 and an RTX 3060 (compute 8.6).
- A 64-bit x86 CPU with AVX2 (AVX-512 is used when present). Lomina's CPU kernel changes, the prefetching expert
  kernels and the exact Q6_K row kernel, are in the AVX2 path; with `LAMINA_KQ_PREFETCH=1` the engine uses them on
  AVX-512 CPUs too, as on the report's Xeons.
- RAM for the expert arena, pinned while the model runs: 101.8 GiB for the 6-bit file, plus the system. The q6-quad
  profile's far K/V tier pins about 10.7 GiB more. The report's box has 754 GiB in 12 channels.
- Unsloth's UD-Q6_K_XL GGUF of Qwen3.8-Flash-Next, 169.2 GB in six files. Setup does not download it.
- An SSD: at every token the engine reads rows of the 6-bit file's 54.4 GB per-layer embedding table from the file.
- Linux for the NUMA split and the huge pages. `LAMINA_ARENA_NUMA_SPLIT` needs exactly two NUMA nodes and uses plain
  `mbind` system calls (no libnuma); `LAMINA_ARENA_HUGEPAGES` asks with `madvise`, so transparent huge pages must be
  set to `always` or `madvise`.

## Build and run

On Linux, from a clone:

```
git clone https://github.com/lomolabs/lomina
cd lomina
./setup.sh --check
./setup.sh --model ud-q4_k_xl
```

`--check` says what the machine has and what is missing, and changes nothing on the system (`setup.sh` first makes
its own Python environment, `.venv`). Setup then builds the engine for the machine's GPUs (`--cuda-archs 86` builds
for RTX 30 cards), downloads the 4-bit model (112 GB) and writes a config and a launcher; without `--model` it builds
the engine only. Setup installs no system software: the CUDA toolkit, GCC and Git
come from your distribution or from NVIDIA. [docs/SETUP.md](docs/SETUP.md) has every option, and
[LAMINA.md](LAMINA.md), upstream's README, the rest of the steps.

Setup does not fetch the 6-bit file. Download Unsloth's UD-Q6_K_XL GGUF of Qwen3.8-Flash-Next yourself, copy the
generated config, name the file after `--native` and give it a port of its own
([docs/SETUP.md](docs/SETUP.md)). Add `"--expert-math", "exact"` to the config's `args` and the switches to its `env`
block, for example:

```
"env": {
  "LAMINA_ARENA_HUGEPAGES": "1",
  "LAMINA_ARENA_NUMA_SPLIT": "1",
  "LAMINA_KQ_PREFETCH": "1",
  "LAMINA_POOL_NO_SPARE": "1"
}
```

Prepare the host the way the report did; it measures most of these steps:

- Transparent huge pages on `madvise` or `always`: `cat /sys/kernel/mm/transparent_hugepage/enabled`.
- Pin the server to a fixed set of cores, the same number on each socket, and keep other work off them, for example
  with `taskset -c` or systemd's `CPUAffinity=`.
- Keep the GPUs' interrupts off those cores, and set the GPUs' power limits with `nvidia-smi -pl`.
- Keep the hardware prefetchers on.

Batch slots for two or four streams: [docs/FLASH_BATCH.md](docs/FLASH_BATCH.md).

**Tests.** `-DLAMINA_BUILD_TESTS=ON` builds the test suite; `ctest -L cpu` runs the tests that need no GPU, and `ctest`
all of them on a machine with one. The tools' tests: `python -m unittest discover -s tools -p "test_*.py"`. The
server's tests, `python -m unittest discover -s tests/server`, need a built server and `LAMINA_TEST_GGUF` naming a
model file; without them most are skipped.

## Scope

Tuned and measured on one box: Linux, the P920, an RTX 3090 and an RTX 3060. The code builds and runs where Lamina
does, but our switch settings come from that box. Measure on yours before you copy them.

## Credits and license

Lomina is a fork of Lamina by Eddoursul, which is a fork of [Strata](https://github.com/Niko1221/Strata) by Niko1221
and its contributors. Both are MIT-licensed. Strata is the engine underneath Lamina and Lomina; we thank Niko1221 and
the Strata contributors for it, and Eddoursul for Lamina. This repository starts from Lamina's tree at commit
[26052602](https://github.com/eddoursul/Lamina/commit/26052602f00aa4339fd5b26076e6e3a73a852b28), imported as one
commit; Lamina's own history is in its repository, and [NOTICE](NOTICE) says what the import leaves out.
[LICENSE](LICENSE) is upstream's file, unchanged. NOTICE also lists what Lomina adds and under which terms.

## About lomo.dev

We do performance analysis and tuning of Linux systems and LLM inference, and we start from the hardware you have. We
also build [Lomo CodeSecurity](https://cs.lomo.dev), a local AppSec workbench. More at [lomo.dev](https://lomo.dev);
to work with us, use the [contact form](https://lomo.dev/contact/).
