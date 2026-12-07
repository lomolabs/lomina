# llama.cpp settings for Qwen4-35B-A3B on one GPU

No code here, only `llama-server` arguments. On the RTX 3060 they doubled decode speed, more than any of our patches. All flags exist in stock llama.cpp, so you can use this page without the patches.

These numbers were measured on llama.cpp 59b716523 (3 December 2026), not repeated on 5bc3f57a4. The flags are the same there. Each section says which build it used.

## Setup

- Model: Qwen4-35B-A3B, Unsloth UD-Q4_K_XL, two GGUF shards, 36.2 GB together (the per-layer n-gram embedding table is most of the second shard and is read lazily). Experts are Q4_K, Q5_K and Q6_K, dense weights Q8_0.
- Machine: 2x Xeon Gold 6138 (Skylake-SP, AVX-512 without VNNI), 6 memory channels per socket, Debian, GCC 14, CUDA 13. One GPU per server: RTX 3090 24 GB at 280 W, or RTX 3060 12 GB at 100 W.
- CPU and memory: the server ran in a systemd unit with `CPUAffinity=0-7 20-27` (8 cores on each socket) and `NUMAPolicy=interleave` over both nodes. `numactl --physcpubind=0-7,20-27 --interleave=all llama-server ...` does the same. Change 3 below depends on the interleave.
- Server shape: 2 slots sharing one 262,144-cell q8_0 K/V cache, flash attention, MTP drafts.

The baseline command line for both GPUs (the flags that matter here):

```sh
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 262144 --parallel 2 --kv-unified -ctk q8_0 -ctv q8_0 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  -t 16 -tb 16 --cpu-mask 0xff000ff --cpu-mask-batch 0xff000ff --numa numactl \
  --fit on --fit-target 1280      # RTX 3060; 1600 on the RTX 3090
```

The tuned command lines are below. The measured runs also had `--cpu-strict 1 --cpu-strict-batch 1` (no effect with `--numa numactl`, see below), `--lazy-mode on` (the per-layer embedding table stays a lazy read from the file, which keeps the pinned memory at the figures below), `--batch-size 8192 --ubatch-size 2048`, and the cache flags of the [README](README.md) command line.

```sh
# RTX 3060 12 GB
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 262144 --parallel 2 --kv-unified -ctk q8_0 -ctv q8_0 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512 \
  -t 16 -tb 16 --cpu-mask 0xff000ff --cpu-mask-batch 0xff000ff --numa numactl \
  --fit off -ngl 99 --cpu-moe --load-mode none

# RTX 3090 24 GB
llama-server -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -c 262144 --parallel 2 --kv-unified -ctk q8_0 -ctv q8_0 -fa on \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 512 \
  -t 16 -tb 16 --cpu-mask 0xff000ff --cpu-mask-batch 0xff000ff --numa numactl \
  --fit on --fit-target 1600 --load-mode none
```

## The three changes

1. `--spec-draft-n-ubatch 512`. The MTP draft context has its own compute buffer, sized by its own ubatch. That defaults to `--ubatch-size` (2048) and takes 2,842 MiB. At 512 it takes 765 MiB. The main context keeps its 2048-token ubatches, so prompt reading is not slowed down.
2. On the RTX 3060, `--fit off -ngl 99 --cpu-moe` in place of `--fit on --fit-target 1280`. With the 2 GiB freed by change 1, every dense weight and the whole 262K cache fit in VRAM, and only the experts stay on the CPU. With `--fit on`, the 3060 had kept blocks 0-19 completely on the CPU. `--fit` does not plan around tensor overrides, so this placement has to be written by hand. On the RTX 3090, `--fit on --fit-target 1600` already puts dense weights first; change 1 only lets it fit four more layers of experts in VRAM.
3. `--load-mode none`. The experts are read into pinned memory that the process allocates, not used from the page-cache mapping of the file. Here the cached file sat entirely on one NUMA node, so the threads on the other socket read every expert remotely. The pinned buffer follows the process's interleave policy, so both memory controllers serve it, and prompt reading copies experts to the GPU straight from pinned memory. Cost: 20.7 GiB of locked host memory on the RTX 3060 (9.0 GiB on the 3090), and 20-25 s to start instead of 4-12 s.

## Results

Build: 59b716523 with our patches L01, L02 and L03. All arms ran back to back in one session, in two rounds with the order reversed. Per arm and round: 3 runs at 2 streams and 2 runs at 1 stream, 512 tokens per stream at temperature 0 ("T0"), and one 34,352-token prompt. Median over both rounds, tok/s (total over the streams for 2 streams):

| GPU | arguments | 1 stream T0 | 2 streams T0 | prompt 34K |
|---|---|---:|---:|---:|
| RTX 3060 | baseline (`--fit on --fit-target 1280`) | 15.9 | 22.0 | 427 |
| RTX 3060 | + `--spec-draft-n-ubatch 512` | 26.0 | 33.5 | 461 |
| RTX 3060 | `--fit off -ngl 99 --cpu-moe --spec-draft-n-ubatch 512` | 28.2 | 37.8 | 467 |
| RTX 3060 | same + `--load-mode none` | **33.0** | **44.8** | **727** |
| RTX 3090 | baseline (`--fit on --fit-target 1600`) | 47.3 | 60.7 | 861 |
| RTX 3090 | + `--spec-draft-n-ubatch 512` | 53.4 | 67.8 | 891 |
| RTX 3090 | same + `--load-mode none` | **59.3** | **77.3** | **1,461** |

On the RTX 3060 that is 2.1x at 1 stream, 2.0x at 2 streams and 1.7x on the prompt. On the RTX 3090: 1.25x, 1.27x and 1.7x.

A later full run with the tuned arguments, median of 3, against the stock 59b716523 release with the baseline arguments. These ran at different times, and such runs differed by up to about 7%:

| GPU | | 1 stream T0 | 1 stream sampled | 2 streams T0 | 2 streams sampled | prompt 34K |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | stock release, baseline arguments | 15.2 | 14.5 | 19.5 | 18.3 | 422 |
| RTX 3060 | L01 + L02 + L03, tuned arguments | 33.0 | 31.5 | 44.7 | 44.5 | 740 |
| RTX 3090 | stock release, baseline arguments | 42.2 | 41.8 | 54.1 | 50.4 | 870 |
| RTX 3090 | L01 + L02 + L03, tuned arguments | 59.3 | 57.5 | 79.0 | 74.2 | 1,481 |

Most of the gain is the settings. L02 gave +6.6% to +11.2% on the RTX 3060 with the baseline placement (5bc3f57a4) ([L02 notes](L02-avx512-kquant-expert-dots.md)); it was not measured alone with the tuned placement. L03 does nothing with the tuned placement on the RTX 3060, because no Q8_0 weight is left on the CPU there.

## Quality checks

- Placement (change 2 on the RTX 3060; on the RTX 3090 it is change 1, which moves four more expert layers to VRAM) moves layers between the CPU and CUDA backends, so it changes low bits of the logits. We measured KL divergence against llama.cpp's own CUDA run with every layer on the GPU, teacher-forced on 8 items (4 short prompts with 513 steps each, and prompts of 1.6K, 2.3K, 6.9K and 13.3K tokens), with q8_0 K/V, on the stock 59b716523 build. The gate is 1.5x llama.cpp's own CPU-vs-CUDA KL on the same items. Pooled over the items, RTX 3060: the baseline placement is at 0.96x of that floor, the tuned placement at 0.91x, and tuned against baseline directly 0.91x. Per item the tuned placement ranges from 0.76x to 1.12x. RTX 3090: 0.75x, 0.73x and 0.09x pooled. All items pass.
- `--load-mode none` only moves the same bytes. Greedy token ids were identical with and without it on both GPUs (5 prompts, 384 tokens each).
- The draft ubatch only changes the MTP draft context, and that can change output. MTP drafts alone already change greedy output: the model checks tokens in batches of different shapes, and the GPU kernels' low bits depend on the batch shape. Without drafts, greedy output differed from greedy with drafts on all 5 test prompts. To see whether 512 makes this worse, we ran 59 fixed prompts (39 to 31,692 tokens), 256 tokens each, on an L01 + L02 build with a 196,608-cell cache, and compared each run against MTP off. The default draft ubatch and 512 leave the MTP-off answer on the same 56 of 59 prompts, with the same median first divergence. On the RTX 3090, 512 was token-identical to the default on all 59. On the RTX 3060 it differed from the default on 12 of the 15 prompts over 13K tokens, always at or after the point where at least one of the two had left the MTP-off answer. Agreement with the MTP-off answer was the same within noise: 512 minus default +0.007, 95% interval -0.010 to +0.029.

## What did not help

- Threads and NUMA flags on the RTX 3060, with the tuned placement: no `--numa` was 4-5% slower, 8 threads on one node 13-22% slower, and `--prio 2` gave 0 to +3.6% (one round only) but makes busy-waiting threads `SCHED_FIFO`, so we kept the flags above. `--numa distribute` and `--numa isolate` set whole-node CPU masks, which would move threads off the cores we gave the server, so we did not time them.
- With `--numa numactl` the worker threads are reset to the whole cpuset during each graph, so `--cpu-strict 1` has no effect, and between graphs the main thread's mask is set to every CPU. Keep that in mind if the server must stay on its cores.
- q8_0 draft K/V (`-ctkd q8_0 -ctvd q8_0`) used more VRAM, not less: the draft compute buffer grew from 765 to 1,285 MiB.
- A server sharing its 16 cores with another 16-thread run dropped to 4-8 tok/s. We saw this by accident and did not time it. Give each server its own cores.

## Limits

- With `--fit off` the server no longer adapts if something else takes VRAM: it fails to start instead. Measured headroom at peak on the RTX 3060 was 1,395 MiB, for 2-stream decode and one 34K prompt. Two long prompts at once were not tested.
- `--load-mode none` locks the experts in memory. We ran it as root with `LimitMEMLOCK=infinity`. A lower limit or a non-root user was not tested.
