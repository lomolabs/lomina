# Qwen4-35B-A3B on Lomina (branch `qwen4`)

This branch runs Qwen4-35B-A3B (GGUF architecture `qwen4exp` at 2048 wide) on the engine's Qwen3.6 path
(`src/qwen35`). Tested with Unsloth's UD-Q4_K_XL file (two shards). llama.cpp's Qwen4 implementation was the reference
for every part below.

## What the port adds

| Part | How it runs here |
| --- | --- |
| Hyper-connections | 4 residual streams on every layer, low rank 256; the mixers before attention / GDN and before the MoE, and the head's own mixer in place of the output norm (`src/qwen35/q4x_kernels.cuh`) |
| Per-layer n-gram embeddings (PLE) | the table (IQ4_NL, about 11.5 GB) stays in pinned host memory; the GPU hashes each token's n-grams and reads only those rows, in place |
| GDN | Qwen4's sigmoid output gate; the fused `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` tensors read as views |
| QSA sparse attention | indexer keys in FP16, pooled per block of 4 cells, the exact top 512 blocks plus the incomplete tail (2,048 cells), masked attention; contexts up to 262,144 cells |
| MTP drafts | the file's own draft block (`--mtp 1`), verify windows with GDN replay and PLE rollback; `--draft-vocab N` limits the draft head to the first N token ids |
| Tokenizer | the `qwen4` pre-tokenizer (Qwen3.5's split with `ignore_merges`) |

Decode speed work on top (each gives the same bits as the separate kernels, checked by byte-comparing full logits):
a larger grid for the Q8_0 row kernel on CUDA, the hyper-connection combine fused with the next norm, the mixes and
norms writing their q8_1 images, and the QSA block scores of a decode step spread over the GPU. Each fusion can be
turned off with `LAMINA_Q4X_FUSE_HC=0`, `LAMINA_Q4X_FUSE_MIXQ=0`, `LAMINA_Q4X_FUSE_Q=0`, `LAMINA_Q4X_SEL_MB=0`.

## Run

Point the server config's `--native` at the first shard; the second shard is found next to it. On an RTX 3060 + RTX
3090 pair, put the smaller card first so the head and most layers sit on the larger one:

```
"args": [
  "--native", "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
  "--main-gpu", "<RTX 3060 UUID>", "--second-gpu", "<RTX 3090 UUID>",
  "--layer-split", "6,34", "--mtp", "1", "--draft-vocab", "65536",
  "--max-context", "32768"
]
```

- Without drafts, `--layer-split 5,35` leaves more room on the RTX 3090.
- For the full 262,144-cell context with f16 K/V, both cards fit with `--layer-split 12,28 --chunk 1024`.
- One GPU: give only `--main-gpu`; the routed experts that do not fit in VRAM run on the CPU (`--cpu-threads N`) and
  the hottest ones move into VRAM as requests run.
- Batch slots (`"parallel": N` or `--batch N`, 2 to 8) run on one GPU only: the requests decode together, one window
  per token (see Pooled K/V cache and Batch MTP below). Without them one request runs at a time. With `max_queue`,
  waiting requests get the engine in arrival order; a client that leaves while waiting gives its place up.

## Accuracy

Teacher-forced: llama.cpp's CUDA backend generates the reference continuation, then llama.cpp CUDA, llama.cpp's CPU
backend and Lomina score the same token ids; the exact KL divergence of each next-token distribution is taken against
llama.cpp CUDA over all 248,320 tokens. llama.cpp's own CPU-against-CUDA value is the floor: on this model it is
0.009 to 0.017 nats, so an absolute threshold like 0.01 does not separate an engine from llama.cpp itself. The gate is
1.5x the floor.

| Prompt tokens | Steps | Lomina mean KL | llama.cpp floor | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 61 | 513 | 0.0151 | 0.0147 | 1.03 |
| 73 | 513 | 0.0112 | 0.0133 | 0.84 |
| 73 | 513 | 0.0112 | 0.0131 | 0.85 |
| 73 | 513 | 0.0143 | 0.0141 | 1.01 |
| 1,646 | 198 | 0.0076 | 0.0170 | 0.45 |
| 2,253 | 65 | 0.0112 | 0.0123 | 0.91 |
| 6,878 | 257 | 0.0103 | 0.0103 | 1.00 |
| 13,330 | 257 | 0.0080 | 0.0089 | 0.89 |
| 13,330 at 262,144 cells (12,28, 1,024-token chunks) | 257 | 0.0096 | 0.0089 | 1.07 |

Both GPUs, `--layer-split 5,35`. With MTP drafts the greedy output equals the output without them, token for token,
on the same layer split. A different split changes the bits (kernels tuned per card add in another order), so keep
the split fixed when comparing outputs. With experts on the CPU (one GPU), the hottest experts move into VRAM as
requests run and a near-tie can round differently on the CPU and the GPU, so a repeated temperature-0 request can get
another output there (with or without drafts); KL against llama.cpp stays near its floor
(0.51-1.15x at the port; worst item 1.40x with the options of "Expert placement", gate 1.5x). The placement
depends only on the requests before: two fresh processes given the same requests one at a time give the same bits, and
`LAMINA_Q36_FIXED_SLOTS=1 --expert-slots S` keeps it fixed (see "Expert placement" below; two requests at once depend
on timing). On both GPUs every expert is in VRAM and repeated temperature-0 answers are byte-identical.

## Speed

### Release numbers

Measured with every change in this branch up to and including "QSA decode selection on the whole GPU" below, against
llama.cpp 59b716523 with two small patches of ours (a server fix for a full K/V cache with MTP drafts, and AVX-512BW
dot kernels for Q4_K, Q5_K and Q6_K experts; not part of Lomina, see
[patches/llama.cpp](../patches/llama.cpp/)). Same host for both. One GPU per server; the experts
that do not fit in VRAM run on the CPU. Median of 3, tok/s. The first number is what the client sees, prompt reading
and latency included; the engine's own decode rate is in parentheses.

| Engine, GPU | First request, T0 | 1 stream, T0 | 1 stream, sampled | 34K prompt | Quote, T0 | 2 streams, T0 (total) | 2 streams, sampled (total) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lomina, RTX 3090 | 122.5 (131.0) | 143.2 (148.3) | 119.3 (122.7) | 2,908.8 | 180.4 (214.5) | 187.7 or 200.4 (see below) | 162.6 |
| Lomina, RTX 3060 | 62.3 (64.9) | 66.0 (67.8) | 58.9 (60.3) | 1,105.0 | 85.4 (100.7) | 82.5 | 74.9 |
| llama.cpp, RTX 3090 | 46.8 (59.0) | 58.7 (61.8) | 61.1 (64.3) | 1,481.3 | 60.9 (70.3) | 79.5 | 79.2 |
| llama.cpp, RTX 3060 | 29.1 (34.6) | 32.7 (34.8) | 33.5 (35.7) | 741.5 | 31.7 (37.3) | 44.3 | 43.3 |

On the RTX 3090, Lomina decodes one stream at T0 2.4x faster than llama.cpp and reads the 34K prompt 2.0x faster.
The gap is larger than in "First measurements of the port" below, where the RTX 3090 alone gave 153.8 against
102.4 tok/s (1.5x). The conditions differ: that table is one stream at a 32K context with the GPU at 320 W; this
one is a 2-slot server with a 262,144-cell pool and the GPU at 280 W. Most of the difference is llama.cpp's 1-stream T0 rate
in this setup (102.4 there, 58.7 here); the cause was not measured.

The first 2-stream rep is always the slowest, and how much depends on what ran before it. RTX 3090, 2 streams at T0:
in the order of the table (after the sampled, prompt and quote steps) the reps were 141.4, 187.7 and 199.0, median
187.7; a rerun 40 minutes later gave 143.8, 187.8 and 199.5. Right after the 1-stream steps, the order the per-change
tests used, the reps were 185.5, 200.4 and 203.9, median 200.4 (prompt reading in that run: 2,894.1).

Conditions:

- Model: Unsloth's Qwen4-35B-A3B UD-Q4_K_XL. RTX 3090 at 280 W, RTX 3060 at 100 W.
- CPU: 16 cores (0-7 and 20-27) of a two-socket Xeon Gold 6138, memory interleaved over both nodes.
- 2 streams, each up to 262,144 tokens, sharing one 262,144-cell q8_0 K/V pool.
- Lomina: `lamina-server` with `"parallel": 2` in its config and the arguments `--max-context 262144
  --kv-pool-cells 262144 --kv q8_0 --hybrid-rows 128 --cpu-threads 16 --draft-vocab 65536 --mtp-sampled --batch-mtp
  --prompt-group 8192 --spec-lookup 16`, the default prompt chunk of 2048, and the environment
  `LAMINA_Q36_IL=exact LAMINA_QUEUE_FIFO=1`. RTX 3090: `--mtp 2 --expert-profile
  data/qwen4-35b-a3b-ud-q4kxl-mixed19.strp`. RTX 3060: `--mtp 1`, `LAMINA_POOL_FUSED=1 LAMINA_ARENA_NUMA_SPLIT=1`.
- Each server ran alone, with no other GPU job and no compiler running. The GPU cooled to 63 C or below before each
  step; the peak was 72-76 C.
- Steps per server: one first request on a fresh server (512 tokens), then 3 reps each of 1 stream T0, 1 stream
  sampled, the 34K prompt (34,353 tokens, 1 output token), the quote, 2 streams T0 and 2 streams sampled.
- Quote: a code edit that returns a 4,012-token file, 1,536 output tokens, reasoning off. Every Lomina run gave the
  same answer. llama.cpp gave a different answer of the same length.
- This summary does not give the sampling parameters of the sampled columns or the output length of the stream steps.
- Exactness of this build: with the three QSA selection switches off it gives the same full logits as the build
  before them (a 6,878-token prompt with 256 steps and a 64K prompt with 64 steps, both GPUs, fixed expert slots), and
  with them on the same again. `--spec-lookup 16` gives the same served tokens as no lookup on both GPUs.

The numbers in each commit message are A/B runs on the build at that commit, unless the message says otherwise. They
show what each change does alone.
The table above is what they give together.

### RTX 3060: batch lookup, staging loan, duplicate arena, 16-bit projections

Measured later, in a window of its own, on the same host with the RTX 3060 at 100 W. The build with every change in
this branch against the build without the last four (batch lookup, staging loan, NUMA duplicate arena, 16-bit
indexer projections). Both builds run the RTX 3060 settings of "Release numbers". The full build adds
`LAMINA_ARENA_NUMA_DUP=1` and `LAMINA_Q36_STAGE_LOAN=1`, and in the last column `--spec-lookup-batch`. 3 reps, tok/s;
whether the summary is a median or a mean was not recorded.

| Measure | Without the last four | Loan and duplicate arena on | Batch lookup, loan and duplicate arena on |
| --- | ---: | ---: | ---: |
| 1 stream, T0 | 63.5 | 70.5 | 73.5 |
| 1 stream, sampled | 57.9 | 66.1 | 67.3 |
| 2 streams, T0 (total) | 82.0 | 94.3 | 93.9 |
| 2 streams, sampled (total) | 72.6 | 85.9 | 83.1 |
| 2 streams, quote | 68.1 | 74.4 | 84.7 |
| 34K prompt | 1,085 | not recorded | 1,096 |

- With the loan and the duplicate arena on: +11% for one stream at T0 (63.5 to 70.5) and +15% for 2 streams at T0
  (82.0 to 94.3). Prompt reading +1% with all three on.
- `--spec-lookup-batch` acts only on batch windows (two requests at once), so the one-stream difference between the
  last two columns is run-to-run spread. It gains 14% on the 2-stream quote and is flat or slightly lower on the other
  2-stream rows.
- The first column is lower than in "Release numbers" (63.5 against 66.0 at one stream): another window. Compare
  within this table.
- The quote's output hash was the same in each run checked (6 of 6).
- In the measured build the 16-bit indexer projections were on by default, and whether these runs turned them off
  was not recorded. In this branch they are off by default.
- The RTX 3090 was not measured with these four changes together.

### First measurements of the port

One stream, the same file, the same 16 CPU cores and GPU power caps (RTX 3090 at 320 W, RTX 3060 at 140 W), one
workstation, a 32K context. Temperature 0, two short prompts, up to 512 output tokens, median tok/s:

| Setup | Lomina, MTP drafts | Lomina, no drafts | llama.cpp, Unsloth's setup with MTP drafts | llama.cpp, no drafts (both GPUs: all layers on GPU, a 6:30 split; one GPU: `--fit`) |
| --- | ---: | ---: | ---: | ---: |
| Both GPUs | 158.3 | 110.0 | 101.9 | 99.1 |
| RTX 3090 alone | 153.8 | 104.6 | 102.4 | 84.3 |
| RTX 3060 alone | 64.3 | 49.8 | 36.1 | 28.0 |

- After a 32K-token prompt, both GPUs: 143.9 tok/s with drafts against 105.1 for llama.cpp in Unsloth's setup.
- On one GPU, Lomina reads 2K-32K prompts 2.8x to 6.7x faster than Unsloth's setup, which computes the prompt's
  experts on the CPU; llama.cpp `--fit` on the RTX 3090 alone reads them faster than Lomina (2,920 against 2,204 tok/s
  at 32K).
- On both GPUs, llama.cpp with all layers on GPU reads prompts faster from 4K up: 3,983 against 2,906 tok/s at 32K.
- Set up for the full 262,144-cell context (both GPUs, no drafts), Lomina decodes 99.8 tok/s, about even with llama.cpp.
- Sampled decode is about even in this table: the drafts ran at temperature 0 only. `--mtp-sampled` (see "Batch MTP")
  drafts for sampled requests too.
- The RTX 3060 alone reached 84 C in our case under long runs; two of its runs stopped at that limit.

## Pooled K/V cache

The batch slots of one GPU share one K/V cache pool, so each session can grow to `--max-context` cells while the card
reserves less than slots x context (the rest of VRAM goes to routed experts).

- **Flag:** `--kv-pool-cells N` (a server config passes it through its `args`): the pool's cells, rounded up to whole
  pages of 256 cells. Default: `--batch` x `--max-context`, the memory of before, so every session reaches the full
  context and nothing is ever evicted. The pool holds at least one session's full context and at most every session's;
  with one session (and on both GPUs, where `--batch` is not allowed) it is that session's context.
- **Layout:** every attention layer of a stage (and the MTP block) has one pool for K and one for V,
  `[KV head][pool cells][row]` in the `--kv` format, and Qwen4 QSA one pool of raw indexer keys and one of pooled keys
  (64 blocks a page). A session's page table (one per session, the same page in every pool) maps its logical page
  `cell / 256` to a physical page; the kernels address cell `c` at `table[c / 256] * 256 + c % 256`. A 32-cell prompt
  tile, a 256-cell decode chunk and a 4-cell QSA block never cross a page, so only addresses change: the logits are the
  same bits as before for any pool size (arithmetic and launch shapes unchanged). The tables have fixed device addresses
  per session, so the decode graphs stay valid. `LAMINA_Q36_KV_PAGES=reverse` or `shuffle` hands pages out in another
  order (a check that every kernel reads through the table).
- **Growth:** a session takes pages when it grows, before a forward writes its cells: a prompt all at once, a decode
  step or batch window at a page boundary, a speculative step its drafts' cells. A conversation handed to another slot
  (`copy_session`) is copied into pages of its own; a session that continues its live prefix keeps its pages.
- **Eviction:** pages come from the free list, then from idle sessions (a cached conversation that no slot decodes and
  no request is reading), least recently used first; the evicted session's held tokens are dropped and a later request
  reads them again. A decoding slot or the request being read is never evicted. A session gives its pages back when it
  is reset (a request that does not continue it).
- **Limits:** a prompt that does not fit in the session's own, free and idle pages is refused before anything changes
  (`ERR the K/V pool has no room for this prompt ...`). A decoding session that finds no page (the pool held by decoding
  slots and the request being read) ends as at the end of its context (`length`, with a `K/V pool is full` line on
  stderr); its pages become idle and the next slot that needs one may evict it. A request alone ends the same way; a
  speculative step without room for its drafts falls back to a plain step.

## Batch MTP

With batch slots and `--mtp 1`, the slots' decode windows can verify MTP proposals too. A slot that drafts adds one
proposal row (the token after its next one) to the window. When the window accepts the proposal, that slot moves two
tokens in one window.

- **Switch:** `--batch-mtp` (in a server config's `args`) or `LAMINA_BATCH_MTP=1` in the engine's environment, together
  with `--batch N` (2 to 8) and `--mtp 1` or more (the windows draft depth 1). Off by default: without it the batch
  windows run as before, byte for byte.
  `--draft-vocab N` limits the draft head as it does for one session. stderr says
  `batch windows verify MTP proposals` at start when it is on.
- **Who drafts:** greedy slots, and sampled slots with `--mtp-sampled`. Other slots decode one row a window. A window
  holds at most 8 rows: one per slot, then proposals while room is left, in turn (up to 4 slots: every slot, every
  window).
- **A window:** one verify window over every slot's rows (main model, all rows' logits), the commit (the GDN and PLE
  state take each slot's kept rows), then the MTP block over each slot's new rows for its next proposal: the same
  graph_mtp a single session runs (the 4 hyper-connection streams into `eh_proj`, the block in batch rows, its
  hyper-connection head, the draft head), seeded by the window's hyper-connection residual of the cell before.
- **Exact, greedy:** a proposal is kept only when it equals the pick of the slot's first row, the token a window
  without proposals decodes. Each row runs the same kernels on the same inputs as in a window without proposals, so a
  slot's greedy text is its text with `--batch N` alone. This holds as long as a decode kernel gives a row the same
  bits whatever the window's row count. On the GPU, served tokens were identical per greedy slot; with
  `--rows-items` one row of one session differed at 1.9e-6 (same argmax): tensor-core results depend on the row
  count. `LAMINA_Q36_IL=exact` keeps the interleaved products at native MMVQ's bits; with it every row was identical.
- **Exact, rejected rows:** a rejected proposal's K / V and QSA key cells lie past the slot's position. The next window
  writes that cell before anything reads it, and pools again the QSA block it ends. The GDN state, the PLE conv history
  and the PLE token history take the kept rows only. The residual a slot keeps for its next first proposal is its last
  kept row's. The MTP block's own caches only get kept tokens. With experts on the CPU, the routing counts that move
  experts into VRAM count kept rows only.
- **Sampled (`--mtp-sampled`):** each slot decides on its two rows with `spec_decide`, as one session's speculative
  step does: the proposal d is kept with probability p(d), else a token is drawn without d. Every token has the
  distribution it has without proposals, but the draws differ, so a seed gives another text.
- **Counters:** at a slot's end, stderr has `lamina batch: slot S: T tokens in M ms (R tok/s), MTP proposals accepted
  A of P (finish)`, and at the engine's end the total over every slot. `--rows-items` with `--batch-mtp` verifies the
  proposals against the forced tokens and prints the counts per session.
- **Qwen3.6:** its `--batch-mtp` (older than this section) runs as before, byte for byte, with one change: a slot
  drafts only when the proposal's cell is inside the context (`pos + 2 <= ctx`). Before, a slot at the context's last
  cell could write its proposal one cell past the context. That is the only Qwen3.6 change; everything else in this
  section is Qwen4's.
- **Limits:**
  - MTP depth 1 in the windows. `--mtp N` above 1 still drafts N when a request decodes alone; `--spec-min-p` does
    not apply in the windows.
  - One GPU (the batch slots). With experts on the CPU the expert placement moves with the traffic, so outputs of
    two runs only compare with the placement fixed: `LAMINA_Q36_FIXED_SLOTS=1 --expert-slots S`.
  - A proposal row takes its K / V page from the free list only: it never evicts an idle session's conversation. No
    free page, no proposal in that window.
  - The MTP block's K / V of cells a slot decoded without a proposal (a window without room, a slot that does not
    draft) stays unwritten. Later proposals of that slot can be worse; the text is the same.
  - `LAMINA_BATCH_MTP=1` in the environment turns it on for every Qwen4 engine started there (Qwen3.6 engines
    already read it).
  - Found while writing this, older than it and not fixed (both models): a slot whose row has no finite logit in a
    window without proposals (`window_plain`, greedy or sampled) prints `BT <slot> -1` and feeds -1 as its next token.
    A window with proposals ends such a slot as `nonfinite` instead.
  - Measured on the GPU: exactness (above) and speed on the RTX 3090 (2 streams, 262,144 cells, temperature 0: 145
    to 175 tok/s total). Proposal acceptance and the CUDA graphs of the new windows were not measured on their own. The
    graphs only run where no main layer has experts on the CPU, and the MTP rows' graph only with the whole MTP block
    in VRAM (on one RTX 3090 part of its experts stay on the CPU, so its rows run without a graph).

## CPU experts on AVX-512 without VBMI

With one GPU, the routed experts that are not in VRAM run in the CPU pool. On a CPU with AVX-512 but without VBMI
(Skylake-SP Xeons such as the Xeon Gold 6138 here, which lack VNNI too, and Cascade Lake Xeons, which have VNNI) every one of their rows ran on ggml-cpu's 256-bit
dot, one token at a time: the engine's AVX-512 expert kernel needs VNNI and VBMI.

- **What changed:** `src/kernels/cpu/kq_avx512.cpp` computes this model's expert rows (Q4_K and Q5_K gate/up, Q5_K and
  Q6_K down) with AVX-512 F/BW/DQ/VL, for 1 to 8 tokens at once. Each weight block is decoded once for all tokens of a
  group, and the rows are prefetched 4 KiB ahead.
- **Dispatch:** `native_gu_rows` and `native_down_rows` take it for Q4_K, Q5_K and Q6_K rows when `cpu_avx512bw_ok()`:
  AVX-512 F, DQ, BW and VL, and the OS saves the AVX-512 state. Only that file is compiled for AVX-512, so the binary
  still runs on AVX2-only CPUs. The i-quant AVX-512 kernel still needs VNNI and VBMI; nothing changed there.
- **Exact:** every token's row is ggml-cpu's `vec_dot` to the bit, at any group size. The integer sums run in 512-bit
  registers and fold back to ggml's eight lanes; every float step is ggml's, in ggml's order. For Q5_K, the kernel
  rounds `summs += dmin * total` the way the build's ggml does (one FMA or not, `ggml_q5_K_mins_rounding()`); if that
  cannot be told, Q5_K stays on ggml-cpu. `kq512_parity` checks it: random blocks (ggml-quantized and raw bytes), and
  three experts of each of the 41 layers of this model's file (1, 3 and 8 tokens, both widths): all bit-exact. So the
  output does not change and there is no quality switch.
- **Switches** (read at first use):
  - `LAMINA_NO_KQ512` set to any value, `0` included: ggml-cpu's dot, as before.
  - `LAMINA_KQ512_WIDTH=256`: the integer sums in 256-bit registers (AVX-512VL forms). Same bits; it avoids the lower
    AVX-512 clock of Skylake-SP. The default is 512.
  - `LAMINA_KQ_PREFETCH` set to anything but `1` (for example `0`): no prefetch; `LAMINA_KQ_PREFETCH_BYTES=N`: another distance (64 to 65536).
- **Kernel speed** (not the engine): Xeon Gold 6138, one token, the pool's row ranges (75 gate/up rows, 300 down rows)
  of random experts in a 2 GiB buffer interleaved over both sockets, best of three; weight GB/s read:

  | Rows | ggml-cpu, 1 core | AVX-512, 1 core | ggml-cpu, 4 cores | AVX-512, 4 cores |
  | --- | ---: | ---: | ---: | ---: |
  | Q4_K gate/up | 6.3 | 9.4 (1.47x) | 23.9 | 34.8 (1.46x) |
  | Q5_K gate/up | 6.0 | 9.0 (1.49x) | 23.5 | 34.6 (1.47x) |
  | Q6_K down | 5.2 | 8.9 (1.72x) | 19.5 | 33.1 (1.70x) |
  | Q5_K down | 4.7 | 8.5 (1.81x) | 17.7 | 31.4 (1.77x) |

  - Most of this is the prefetch: without it the kernel reads the rows only 1.00-1.07x faster than ggml-cpu. With two
    tokens per expert, 1.58-2.03x.
  - 256-bit registers with the same prefetch: 2-6% slower than 512-bit at one token, 7-19% at two. The 512-bit arms
    showed a lower clock in some runs (cycles over wall time, up to 0.5 GHz less) and were still faster.
  - On rows already in cache, one token: 0.98-1.32x ggml-cpu. The pool is bound by memory, not by the arithmetic.
- **Limits:**
  - In the engine (one GPU, experts on the CPU): full logits identical in 13 of 13 GPU checks; CPU pool time -26% with
    the RTX 3060 (72.3 to 53.2 s) and -18% with the RTX 3090; RTX 3060 one-stream decode 38.3 to 45.7 tok/s at
    temperature 0 and 35.9 to 42.6 sampled. Power caps and context of these runs were not recorded.
  - Four cores of one socket cannot show the clock of 16 busy cores on two sockets, so the width is a switch.
  - Only Q4_K, Q5_K and Q6_K rows (this model's). UD-Q6_K_XL's Q8_0 and Q5_1 rows keep their paths.
  - CPUs with VNNI (Cascade Lake, Ice Lake and newer, Zen 4 and 5) take the same kernel for these rows; not measured
    there.

## CPU pool: thread count, huge-page arena, NUMA split

With one GPU, the experts that are not in VRAM live in host memory (the arena): the CPU pool computes a decode step's
missed experts from there, and a prompt chunk's experts are copied from there to the GPU. This part changes where the
pool's threads run and how the arena's memory is laid out. No sum changes: every CPU expert row is one kernel call over
the whole row, whichever thread takes it, and the arena holds the same bytes at the same offsets within each layer.

- **Thread count (on by default for Qwen4):** the pool runs one worker per core the process may run on
  (`sched_getaffinity`, one per physical core), except the last core, which the host thread takes. Before, `--cpu-threads 16`
  on 16 allowed cores started 16 workers on the 15 cores left beside the host thread, so the 16th worker had no core and
  floated unpinned: 17 threads on 16 cores. Now `--cpu-threads` above the cores left is clamped to them, and stderr says
  so. `--cpu-threads 16` on cores 0-7 and 20-27 gives 15 workers on 0-7 and 20-26 and the host thread on 27: 16 threads on
  16 cores.
  - `LAMINA_Q36_POOL_CLAMP=0`: the asked count, as before. `=1` clamps on Qwen3.6 too (off there by default).
- **Huge-page arena (on by default for Qwen4 where the host has transparent huge pages):** the arena is one anonymous
  mapping instead of one `cudaHostAlloc` block. Each layer starts on a 2 MiB boundary. The mapping is advised to 2 MiB
  pages (`MADV_HUGEPAGE`), filled, then page-locked layer by layer (`cudaHostRegister`). The CPU pool's streams then cross
  fewer page boundaries, and the GPU's copies read physically contiguous 2 MiB pages. Child processes do not inherit
  the mapping (`MADV_DONTFORK`): otherwise the kernel copies page-locked anonymous memory at every fork, and
  lamina-server's start took 27 s longer.
  - "Where the host has them": `/sys/kernel/mm/transparent_hugepage/enabled` is `always` or `madvise`. With `never`, the
    default stays the `cudaHostAlloc` block. Reserved huge pages (`HugePages_Total`) are not used.
  - `LAMINA_ARENA_HUGEPAGES=0`: the `cudaHostAlloc` block, as before. `=1` on Qwen3.6 too.
  - stderr: `expert arena: N GiB anonymous, 2 MiB pages advised (THP madvise), M MiB on 2 MiB pages before
    page-locking`. The page-lock splits the kernel's 2 MiB mappings, so the count is taken before it.
- **NUMA split (opt-in, two-socket hosts):** `LAMINA_ARENA_NUMA_SPLIT=1` uses the same anonymous arena. Before the first
  touch, each layer's first half of experts prefers node 0 and the rest node 1, on whole 2 MiB pages (`mbind`,
  `MPOL_PREFERRED`), overriding the process's interleave policy for these pages only. The pool is told each layer
  half's node and each thread's node.
  - It pays only with the fused pool layer (`LAMINA_POOL_FUSED=1`): there each thread takes its own node's experts
    first, then the other node's. Without it the pages are split but the pool claims as before (stderr says so).
  - stderr: `NUMA split: 8 pool workers on node 0, 7 on node 1, the host thread on node 1; 246 of 246 sampled arena
    pages on their node`, and at the end how many parts threads took from the other node's queue.
- **Fused pool layer (opt-in):** `LAMINA_POOL_FUSED=1` runs a layer's CPU experts as one pool phase: every expert's
  gate/up row parts, then every expert's down row parts. The thread that finishes an expert's last gate/up part quantizes
  its activation, and that expert's down parts wait for it. There is no barrier and no serial quantization on the host
  between the halves. Same rows, same kernel, same quantization: the same bytes. Above 96 experts in a layer it runs the
  two phases.
- **Loading:** the arena is filled by up to 16 threads (the cores the process may run on; `LAMINA_LOAD_THREADS=N` sets
  the count), with or without the switches above. Same bytes in any order. Placing the experts took 26-28 s before
  (the `cudaHostAlloc` block, one thread), 15-17 s with the block and the threads, and 2-4 s with the huge-page arena.
  lamina-server on the RTX 3060 at 262K answers `/health` 15.5 s after its start (43 s before).
- **Phase times:** at the end, stderr has `CPU pool phases: gate/up X ms, h quantization Y ms, down Z ms` (the fused
  layer counts all of it as gate/up).
- **Memory:** both arenas count against the process's memory cgroup. A `lamina-q36` process at 262K on the RTX 3090
  peaked at 33.5 GiB with the `cudaHostAlloc` block and 33.7 GiB with the anonymous arena (the arena is about 20.5 GiB
  of it). The anonymous arena rounds each layer up to 2 MiB.
- **Fallbacks:** each step says on stderr when it falls back. If the kernel refuses the advice, the arena keeps 4 KiB
  pages. If it refuses the binding, the arena keeps the process policy. If there is no mapping or a page-lock fails, the
  arena is the `cudaHostAlloc` block. Windows: the `cudaHostAlloc` block.
- **Exact:** full logits byte-compared against the build before this part (`LAMINA_Q36_FIXED_SLOTS=1 --expert-slots S`,
  262,144 cells, q8_0 K/V), on the RTX 3090 and the RTX 3060: the 6,878-token prompt and 256 forced steps with the
  defaults and with each switch on and off; a 61-token prompt (the pool's multi-token groups, and on the RTX 3060 the
  fused layer's two-phase fallback); four sessions in batch rows. Greedy serve tokens with MTP drafts at chunk 2048 and
  4096 (chunk 4096 at 262K does not fit the RTX 3060's VRAM in the build before this part, and this part does not change
  VRAM use). All identical.
- **Speed** (one stream, 262,144 cells, q8_0 K/V, `--cpu-threads 16` on cores 0-7 and 20-27; median of 3; tok/s; the
  34K prompt read in tok/s):

  | Card | Build | Decode, temperature 0 | Decode, sampled | 34K prompt |
  | --- | --- | ---: | ---: | ---: |
  | RTX 3060, 100 W, `--mtp 1` | before | 46.7 | 43.6 | 779 |
  | | thread count only (`LAMINA_ARENA_HUGEPAGES=0`) | 63.7 | 57.8 | 779 |
  | | defaults (thread count, huge pages) | 61.1 | 55.7 | 1,001 |
  | | defaults, `LAMINA_POOL_FUSED=1` | 62.9 | 57.2 | 1,001 |
  | | defaults, `LAMINA_POOL_FUSED=1 LAMINA_ARENA_NUMA_SPLIT=1` | 65.9 | 59.7 | 999 |
  | RTX 3090, 280 W, `--mtp 2`, chunk 4096 | before | 116.3 | 113.8 | 2,018 |
  | | thread count only | 126.9 | 123.4 | 2,017 |
  | | defaults | 131.1 | 123.3 | 2,500 |
  | | defaults, fused | 129.1 | 123.9 | 2,491 |
  | | defaults, fused, NUMA split | 131.4 | 124.3 | 2,495 |

  - The thread count halves the pool's time (RTX 3060 52.0 to 28.9 s over the run, RTX 3090 12.9 to 7.0 s). Likely
    cause: the unpinned 16th worker made every pool phase wait for it.
  - Huge pages speed the prompt read (its experts are copied to the GPU) by 24-28%. The pool took 8% (RTX 3060) and 12%
    (RTX 3090) longer with them; RTX 3060 decode fell 4%, RTX 3090 decode did not. A possible cause, not measured: each
    2 MiB page lies on one node, so a layer's few CPU experts can load one socket more than the other.
  - The fused layer with the NUMA split was the fastest RTX 3060 arm (+8% decode over the defaults) and within noise of
    the defaults on the RTX 3090. Each arm is one server start. Threads took 13.7% (RTX 3060) and 28.8% (RTX 3090) of the
    split's parts from the other node's queue. The RTX 3090 likely steals more because it starts with experts 0-132 of
    each layer in VRAM, all from node 0's half.
  - The base build run again at the end: within 1-5% of its first run.

## Prompt groups (layer-major prompt reading, opt-in)

With one GPU and experts in host memory, a prompt chunk (2,048 tokens by default) streams every layer's experts that are
not in VRAM to the GPU, once per chunk. At 262,144 cells the RTX 3090 holds about 153 of 256 experts per layer at chunk
2048, so a chunk copies about 8.7 GB over PCIe; the RTX 3060 holds 7 and copies whole layers, about 22 GB a chunk.
A larger chunk copies less per token, but its buffers take about 0.9 MB of VRAM per token and so take expert slots
(chunk 4096: 133 slots on the RTX 3090; it does not load on the RTX 3060 at 262K).

`--prompt-group N` (or `LAMINA_Q36_PROMPT_GROUP=N`; tokens, default 0 = off) reads the prompt in groups of N / chunk
consecutive chunks, layer by layer: each layer runs over all of the group's chunks before the next layer, so its experts
are copied once per group instead of once per chunk, and the copy of a layer overlaps the group's work on the layers
before it. Every step is the chunk path's step: the same chunk size, positions and inputs, the K/V, QSA key, GDN and PLE
state of the chunks before it at that layer, and the same kernels. The only change is that the hyper-connection combine
at the end of a layer no longer writes the next layer's norm in the same launch (the group's next chunk runs the layer
first); the next layer runs its own norm, `LAMINA_Q4X_FUSE_HC=0`'s kernels, which give the same bits.

- Applies to Qwen4 on one GPU with experts in host memory (the streamed prompt path on MMQ). Elsewhere stderr says it is
  ignored and why. The chunk is the sub-chunk: `--chunk 2048 --prompt-group 8192` = groups of 4 chunks.
- Groups take the chunks that stream (2,048 tokens, and a last shorter one above `--hybrid-rows`), balanced, the larger
  first (17 chunks at 4: 4, 4, 3, 3, 3). A last chunk of `--hybrid-rows` tokens or fewer runs as before.
- Batch slots: while other slots decode, a prompt is read chunk by chunk as before, so their decode windows still run
  between chunks; groups resume once no other slot decodes.
- Cancel and the progress lines (`PP`) come at group boundaries.
- VRAM: the group's residual rows past its first chunk, (N / chunk - 1) x 64 MiB at chunk 2048, plus the ids. Expert
  slots get what is left.
- stderr: `prompt groups: 4 chunks of 2048 tokens (8192) a group, ...; 192 MiB of VRAM` at load, and one line per grouped
  prompt: `prompt groups: 35791 of 35791 tokens in 5 group(s) of 4,4,4,3,3 chunks, 0 chunk(s) alone`.
- `LAMINA_Q36_STATE_DIGEST=1` (tests): after each prompt read, 64-bit digests of the K/V and QSA key pools, the GDN and
  PLE state, hlast and the MTP block's K/V and QSA keys, so two runs' states compare byte for byte.

- Measured (262,144 cells, q8_0 K/V, one stream, 34K-token prompt, median of 3; caps
  not recorded): RTX 3090, chunk 2048: 1,897
  tok/s without groups, 2,655 with 4K groups, 2,897 with 8K, 2,919 with 16K (chunk 4096 without groups: 2,495 with 133
  slots); 154 slots without groups, 152 at 8K, 148 at 16K; decode at temperature 0 131 -> 135.5. RTX 3060: 998 ->
  1,064 (4K) and 1,075 (8K), decode unchanged within noise; it holds 4 slots at 8K and none at 16K, so 16K does not fit it.
- Exactness (against the build before groups, chunk 2048, fixed slots): full logits over 6,878 + 256 and 35,791 + 32
  tokens, serve tokens with `--mtp 1` and 2 (same drafts accepted and offered), tails of 5 and 100 tokens past the
  groups, 2 sessions in batch rows with `--batch-mtp`, and a cancelled then resumed read: identical on the RTX 3090 for
  4K, 8K and 16K groups and on the RTX 3060 for 4K and 8K; the state digests equal the read without groups.

## Expert placement: counters, ranked rebalance, starting profile

With one GPU, each layer keeps some of its 256 experts in VRAM slots, and the CPU pool computes the rest. A decode
step, a verify window and a prompt of 128 rows or fewer split each layer's routed entries: an expert with a slot runs on
the GPU, the others on the CPU. GPU and CPU expert arithmetic round differently (the GPU quantizes activations to
q8_1, the CPU uses ggml's `vec_dot` types), so **which experts hold slots changes the low bits of the logits**. Every
switch in this part that moves experts is opt-in for that reason, and each one passed the KL gate below. Prompt chunks
of more than 128 rows stream every expert of a layer through the staging buffers, so their arithmetic does not depend on
the slots.

The slots follow the routing: counts per expert, a rebalance after each prompt (up to 2,048 replacements) and one every
32 kept positions (8 replacements). Both run synchronously at fixed positions, so the placement is a function of the
kept-token history: two fresh processes given the same requests place the same experts and give the same bits.

- **Counters (`LAMINA_Q36_HY_STATS=1`; no output change):** per layer, the routed entries computed on the GPU and on the
  CPU (all of them, and those outside a prompt), slot replacements, and the rebalances that reached the layer. stderr
  gets one line per request (`hy-stats request: decode entries N, GPU hit X%, swaps S; hit% by layer [...]; swaps by
  layer [...]`; with 2 slots, `slot B request` covers every slot's rows since the last line) and a table per layer at
  exit.
- **Ranked rebalance (`LAMINA_Q36_REBALANCE=ranked`, opt-in):** the default rebalance walks the layers from layer 0 and
  stops when its budget is spent, halving only the layers it reached. With 8 replacements a call, layer 0 takes all 8 in
  decode, and layers 1-40 neither move nor decay until the next prompt. The ranked mode:
  - pairs each layer's candidates (not resident, count at least `LAMINA_Q36_RB_MIN`, default 2) with its residents,
    lowest count first, while the gain is at least `LAMINA_Q36_RB_GAIN` (default 1.5);
  - sorts every layer's moves into one list by gain (ties by layer, then expert) and applies the first
    `LAMINA_Q36_RB_SWAPS` (default 32) at a decode call, or 2,048 after a prompt;
  - decays every layer's counts each call (`LAMINA_Q36_RB_DECAY`, default 0.875: a memory of about 256 tokens);
  - scales each prompt's counts to `LAMINA_Q36_RB_PROMPT` a layer (default top_k x 32 / (1 - decay) = 2,048, a
    layer's settled decode counts), so a long prompt does not outweigh the answer's own routing for hundreds of tokens.
  It runs at the same fixed positions and breaks every tie by index, so it stays a function of the history. The
  defaults come from the counters: decay 0.5 forgot too fast (lower hit rates than the default rebalance once a prompt
  repeats), 0.97 adapted too slowly to new topics.
- **Starting profile (`--expert-profile FILE`, opt-in):** `FILE` is the STRP format of `tools/make_profile.py` and the
  main engine's `--expert-profile-save`, at 41 layers x 256 experts (the MTP block is layer 40). Each layer's slots start
  with its highest-ranked experts instead of experts 0 .. S-1. With `LAMINA_Q36_FIXED_SLOTS=1` the placement is static:
  the same experts for every request, whatever the history.
- **Profile save (`--expert-profile-save FILE`):** at exit (QUIT, or the server's stop), the run's undecayed routing
  counts (kept rows, and each prompt scaled to `LAMINA_Q36_RB_PROMPT`, 2,048 by default, in either rebalance mode) are
  blended with the starting profile, if any, and written atomically. Nothing is written when nothing was counted.
- **A Qwen4 profile:** `data/qwen4-35b-a3b-ud-q4kxl-mixed19.strp` (UD-Q4_K_XL, 41 x 256, 83,992 bytes, sha256
  `560d10a17410959e4fa39c410b2f35e2f227e9823163a01cdb0c9c44398a293f`). It was written by `--expert-profile-save` at the
  stop of lamina-server with this change's switches at their defaults (2 slots, 262,144 cells, q8_0 K/V, chunk 2048,
  `--mtp 1 --batch-mtp`, 16 CPU threads), on the RTX 3090 at 280 W, with no starting profile. Its counts come from 19
  mixed requests (16 short prompts of different kinds and three long technical documents, 384 tokens each, at
  temperature 0), with each prompt weighted 512 (the default before the ranked defaults were tuned). The held-out
  requests, the speed prompts and the KL items below were not among them.

Measured at 262,144 cells, q8_0 K/V, `--cpu-threads 16` on cores 0-7 and 20-27:

- **Default (no switch):** full logits byte-identical to the build before this part, with the rebalance live, on both
  GPUs (a 6,878-token prompt with 256 forced steps; a 61-token prompt with 512; on the RTX 3090 two sessions in batch
  rows with MTP proposals), with the counters on and off. Through lamina-server, nine requests in a row gave the same
  answers as the build before.
- **Determinism:** each switch (ranked, profile, profile with fixed slots, profile with ranked) gave byte-identical
  logits in two fresh processes, and lamina-server gave identical answers to the same nine-request sequence in two runs.
- **KL** (6 items, against llama.cpp CUDA, gate 1.5x llama.cpp's own CPU-vs-CUDA floor per item):
  RTX 3090 worst item: default 1.13x, ranked 1.15x, profile 1.08x, profile with fixed slots 1.32x, profile with ranked
  1.40x (1.01x with 2 sessions in batch rows). RTX 3060: default 1.22x, the switches 1.06-1.12x. All pass.
- **Hits** (decode entries on the GPU), RTX 3090: the default reaches 75% on a first answer and 97% once its prompt
  repeats. On nine held-out requests of mixed topics it reaches 86.6%; the profile 88.4%; ranked 91.9%; profile with
  ranked 93.0%; the profile with fixed slots (static) 88.6%. On the RTX 3060 (6 slots) ranked doubles the mixed-topic
  share (8.8% to 17.4%), but the GPU computes only 9-18% of the entries there.
- **Speed**, RTX 3090 280 W, 2 slots, `--mtp 1 --batch-mtp`, temperature 0, one stream:
  - First request: 104 tok/s by default, 118 with the profile, 125 with profile and ranked.
  - Later requests and the 2-stream total (198-203 tok/s): within run-to-run noise for every switch.
  - Mixed topics, one stream: 131.9 tok/s by default, 136.7 with ranked and 136.1 with profile and ranked (+3-4%, one
    run each).
  - RTX 3060 100 W: every switch within noise.
- **Recommended setting:**
  - RTX 3090: `--expert-profile data/qwen4-35b-a3b-ud-q4kxl-mixed19.strp`. Add `LAMINA_Q36_REBALANCE=ranked` once a
    run of the full serving setup with mixed topics confirms its gain.
  - RTX 3060: no switch.

## Prompt lookup drafts

A request that quotes its context (a code edit, a file returned with a change, a tool output repeated) can draft from
its own history instead of the MTP head. When the last N tokens of the prompt plus the answer so far occurred earlier,
the tokens that followed them there are the drafts, and one verify window checks up to 7 of them at once. The drafter
(`lamina::spec::SuffixDrafter`, the main engine's) needs no weights and costs microseconds.

- **Switches** (in a server config's `args`):
  - `--spec-lookup N`: on, with a match of at least N tokens (3 to 256; 16 is the tested value). 0, the default, is
    off: the engine runs byte for byte as before.
  - `--spec-lookup-min K`: a lookup window needs at least K drafts, else the step drafts with MTP as before (or decodes
    one row without MTP). Default `--mtp` + 1.
  - `--spec-lookup-max M`: at most M drafts a window (1 to 7, default 7: a window of 8 rows).
  - stderr says `prompt-lookup drafts (--spec-lookup N)` at start; each request adds
    `lookup windows W, their drafts accepted A of O`.
- **Who:** a request decoding alone, greedy, or sampled with `--mtp-sampled`. Batch windows (two streams at once) use
  them only with `--spec-lookup-batch` (see "Prompt lookup drafts in batch windows"). The drafter's history is the
  request's prompt and every token it emits, so the drafts depend on the history only.
- **The window:** the MTP block (with `--mtp N`) still takes the kept tokens and x, its draft head off, so it stays in
  step; the window is `[x, d1 .. dD]`, cut at the context, at `max_tokens`, after a drafted end of turn, and on one GPU
  before the next 32-position rebalance boundary.
- **Exact, greedy:** a draft is kept only while it equals its row's pick, so the text is the plain decode's text if
  each window row has the bits of a single step. `LAMINA_Q36_IL=exact` makes that true. Without it the multi-row
  products differ from single steps in the low bits (measured: at most 3.8e-6 in a logit, no argmax change in the
  tested steps), so the text can differ where two tokens are nearly tied.
- **Exact, rejected rows:** a rejected draft's K / V and QSA key cells lie past the position and are written again
  before anything reads them; the GDN state, PLE history and the routing counts that move experts take the kept rows
  only. A window takes its K / V pages from the session's own pages or the free list: it never evicts another
  session's conversation, and it gets shorter (or falls back to MTP) when the pool has no free page.
- **Sampled (`--mtp-sampled`):** the window's rows decide with `spec_decide`, as MTP drafts do: each token keeps its
  distribution; a seed gives another text than without drafts.
- **Tests** (262,144 cells, q8_0, both GPUs, placement live):
  - Off: full logits (6,878-token prompt + 256 forced; 61 + 512) and serve tokens byte-identical to the build before this change.
  - With IL=exact, full logits byte-identical to single steps: forced tokens through lookup windows of every size 2
    to 8, with every draft kept and with one wrong draft a window (also on shuffled K / V pages), and through the
    drafter's own windows.
  - Serve tokens (a chat prompt, a document question, an answer that quotes): identical with lookup on and off, at
    `--mtp 1` and `--mtp 0`, with `--spec-lookup 8 --spec-lookup-min 1`, with the ranked rebalance, with a pool that
    runs out mid-answer, and in these prompts also without IL=exact. Compare runs with the same `--mtp`: with and
    without the MTP block the automatic expert slots differ, so the bits do too.
  - Sampled (temperature 1.5, top_k 40, 1,600 seeds, 8 tokens, 1,523 lookup windows): every adjacent token pair's
    distribution matches plain sampling (p 0.32 to 0.98; total variation within the plain-vs-plain control's).
- **Speed** (lamina-server as served: 2 streams, 262,144 cells, `--mtp 1 --batch-mtp`, IL=exact; RTX 3090 280 W
  with the starting profile, RTX 3060 100 W; engine decode tok/s of one stream, median of 3 to 4 requests; the quote is a
  code edit that returns a 3K-token file with one function renamed, 1,536 tokens):

  | GPU | Request | Off | `--spec-lookup 16` | `--spec-lookup-max 4` |
  |---|---|---:|---:|---:|
  | RTX 3090 | chat, temperature 0 | 148.9 / 149.4 | 148.4 | |
  | RTX 3090 | chat, sampled | 128.3 / 127.3 | 129.2 | |
  | RTX 3090 | quote, temperature 0 | 128.7 / 129.1 | **220.8** | |
  | RTX 3090 | quote, sampled | 129.1 / 129.2 | **220.1** | |
  | RTX 3060 | chat, temperature 0 | 66.9 | 66.4 | 66.7 |
  | RTX 3060 | chat, sampled | 63.0 | 62.5 | 62.4 |
  | RTX 3060 | quote, temperature 0 | 62.0 | **101.6** | 85.2 |
  | RTX 3060 | quote, sampled | 62.5 | **98.9** | 86.9 |

  - Quote: +71% (RTX 3090), +64% (RTX 3060); 98-99% of the lookup drafts are kept. Chat: within noise (few matches).
  - Two streams (batch windows, no lookup): unchanged within noise (RTX 3090 189 to 193 tok/s at temperature 0).
- **Recommended setting:** `--spec-lookup 16` on both GPUs, with `LAMINA_Q36_IL=exact`. The RTX 3060 does better with
  the default 7 drafts than with `--spec-lookup-max 4`.
- **Limits:**
  - Batch windows (two requests at once) verify only their MTP proposal unless `--spec-lookup-batch` is set.
  - Sampled windows copy every row's logits to the host for `spec_decide` (as `--mtp-sampled` does).
  - Through lamina-server with the expert placement live, two-stream outputs depend on timing (batch windows rebalance
    by window count), with and without lookup; compare runs with `LAMINA_Q36_FIXED_SLOTS=1 --expert-slots S`.

## QSA decode selection on the whole GPU

At long context the decode step's cost grows with the position. The QSA indexer scores each 4-cell key block, picks the
512 best blocks plus the incomplete tail, and attention reads only the selected cells. Before this change, three parts of
a decode step still scaled with the context:

- the block scores of each row in its own launch, so a verify window read every pooled key once per row;
- the top-k (`k_idx_select`) on **one SM per row**: 4 radix passes over all scores (65,536 blocks at 262K);
- the decode attention launched a block for every 256-cell page up to the position, and `k_attn_merge` walked every
  page's partial, although at most 513 pages per row hold a selected cell.

This change ports the main engine's `qsa_select.cu` structure. Each part has its own switch, and each one gives the same
bits as the path it replaces:

- **Multi-row scores (`LAMINA_Q4X_SEL_MR`, on; `=0` off):** `k_idx_score_mr` scores every row of a step or window in one
  launch, on a fixed one-wave grid. A warp loads a pooled key block once and scores it for each row of the same session.
  Each score uses `k_idx_score`'s expression: the same FMA order (pinned with `__fmaf_rn`), the same xor tree and the
  same head order.
- **Multi-block top-k (`LAMINA_Q4X_SEL_TOPK`, on; `=0` off):** `k_idx_topk_mb` splits each row's blocks over up to 32
  thread blocks, with whole 64-block groups per thread block (one 256-cell page, 8 mask words). It runs
  `k_idx_select`'s 4 radix passes, and the thread blocks meet at barriers in device memory.
  - The rule is unchanged: the 512 largest scores, ties at the cut to the lower index, the tail always taken, dense rows
    (512 blocks or fewer) take every cell.
  - Every word of the row's mask is written, so the mask is the same word for word.
  - The barrier needs every thread block resident. The grid is sized from the kernel's occupancy (at most 32 blocks a
    row, at most what the GPU holds for the window's rows), and the barrier state belongs to the engine (one stream).
- **Page list (`LAMINA_Q4X_ATT_PLIST`, on; `=0` off):** `k_sel_pages` lists, from the masks, the pages where some row of
  the window selects a cell (batch rows: one list per row). `k_attn_dec` takes one listed page per block, and its grid
  is capped at rows x 513 pages. `k_attn_merge` sums only the listed pages, in the same ascending order.
  - A page off the list had m = -inf, l = 0 and acc = +0, so its terms in the merge are +0. The merge adds that +0 once
    for each gap. Without it, a sum that is exactly -0 would come out as +0 under the old code and -0 here.
  - A list longer than its cap stops the run (`__trap`) instead of dropping a page. A row selects at most 513 pages, so
    this cannot happen.

**Exactness:**

- **Parity tool:** `tools/qwen35/qsa_mb_parity.cu` passed on the RTX 3090 and the RTX 3060, 4,240 cases each.
  - L1 scores are identical byte for byte to `k_idx_score`'s, which nvcc already contracts to FFMA. Inputs: random FP16
    keys and queries with zeros, -0, negatives and denormals; T = 1-8, H = 1-4, nv up to 65,536; shuffled pages; batch
    rows.
  - L2 masks are identical word for word to `k_idx_select`'s. Inputs: all scores equal, all zero, ties across the cut,
    low-byte-only differences, denormals, +inf, nv = 513, nv around the 2,048-block chunk bounds, 262K, dense rows beside
    selected ones, and 1 to 32 blocks per row. The barrier state is zero again after every launch.
  - L3 lists equal a host walk of the masks.
- **End to end:** full logits are byte-identical to the build before prompt lookup drafts (which are off by default)
  with fixed slots on both GPUs, at 262K q8_0:
  - a 64K prompt and 321 steps, with `--mtp` 0, 1 and 2 (the RTX 3090 only for 2);
  - every switch off;
  - a 1,900-token prompt whose decode crosses from dense to selected;
  - 2 sessions in batch rows (`--batch-mtp`, `LAMINA_Q36_IL=exact`);
  - a 250K prompt on the RTX 3090 and a 200K prompt on the RTX 3060.
  The greedy server answers at 16K, 64K and 128K are identical too.

**Speed** (one stream, 262K q8_0, `--mtp 1`, fixed slots, T0 decode of 256 tokens right after one long prompt, mean of
2 reps; the build before is the mean of a run before and a run after the new build):

| Context | RTX 3090 before | RTX 3090 after | RTX 3060 before | RTX 3060 after |
|---|---:|---:|---:|---:|
| 16K | 94.4 | 93.6 (-0.8%) | 56.5 | 56.6 (+0.1%) |
| 64K | 89.2 | 89.5 (+0.4%) | 50.8 | 53.6 (+5.4%) |
| 128K | 83.0 | 87.0 (+4.8%) | 47.6 | 50.5 (+6.1%) |

The gain grows with the context. At 16K the change is within run-to-run spread. Prefill is unchanged.

## Prompt lookup drafts in batch windows (`--spec-lookup-batch`, opt-in)

With two requests at once, the batch windows of `--batch-mtp` verify one MTP proposal a slot, and lookup drafts (see
"Prompt lookup drafts") run only for a request decoding alone. `--spec-lookup-batch` lets the batch windows verify
lookup drafts too. Each session has its own drafter, over its prompt and every token it emits.

- **Switch:** `--spec-lookup-batch`, with `--batch-mtp` (`--batch N`, `--mtp N`) and `--spec-lookup N`, Qwen4 only.
  Without one of them the engine says `--spec-lookup-batch needs Qwen4, --batch-mtp (with --batch N and --mtp N) and
  --spec-lookup N: ignored`. Off by default: the batch windows run as before, byte for byte.
- **Rows:** a window has at most 8 rows. First each slot gets one extra row in turn, as a window without lookup gives
  them: a slot with lookup drafts takes it for its first draft, any other slot for its MTP proposal. The rows left go
  one at a time, in turn, to the slots with more drafts. `--spec-lookup-min` and `--spec-lookup-max` apply per slot;
  below the minimum the slot verifies its MTP proposal instead.
- **Pages:** a slot's drafts take K / V pages from the slot's own pages or the free list only, never by evicting
  another session. The slot drafts fewer tokens while they do not fit.
- **Greedy:** a draft is kept while it equals its row's pick. With `LAMINA_Q36_IL=exact` every row has the bits of a
  single step, so the text is the text without drafts.
- **Sampled (`--mtp-sampled`):** a slot's rows decide with `spec_decide`, as in the window of a request decoding alone.
- **stderr:** at start `batch windows verify lookup drafts too (--spec-lookup-batch: up to 8 rows a window, a slot's
  drafts on its own or free pages)`; at the end of each slot's request `lookup windows W, their drafts accepted A of O`.
- **Test hook:** `--rows-items` with `--batch-mtp --spec-lookup-batch` runs a drafter per session over its prompt and
  its forced tokens; `LAMINA_Q36_LOOKUP_ORACLE=1|2` as in "Prompt lookup drafts". The rows check prints the drafts cut
  for want of a free page.
- **Tests:**
  - Off, RTX 3090, `LAMINA_Q36_IL=exact`, 262,144 cells, q8_0 K/V: rows of 2 sessions (`--rows-items`), served tokens of
    2 requests in batch windows and of a request alone, and forced rows are identical to the build without this change.
  - On, forced rows through batch windows (`--rows-items`, `LAMINA_Q36_IL=exact`, 262,144 cells): every session's rows
    are identical to its plain rows on both GPUs (a quote of 257 steps, a chat of 513 and a 30K-token prompt of 257).
    This holds with every draft kept, with rejected drafts, with shuffled pages and a 40,960-cell pool, with
    `--spec-lookup-min 1` and with `--batch 2`. No draft was cut for want of a page.
  - On, served on the RTX 3060 (lamina-server, `LAMINA_Q36_IL=exact`, 2 requests at once): a quote beside a chat, two
    quotes, a greedy request beside a sampled quote, and `--spec-lookup 8 --spec-lookup-min 1` with rejected drafts. The
    greedy answers are identical to the answers without the switch.
  - Later serve runs, on against off, were identical too: the same kind of cases on the RTX 3090, and small pools
    (`--max-context 8192`, pools of 15,104, 14,848 and 14,336 cells) on both GPUs, including the runs where the pool
    evicts sessions, cuts drafts for want of a page and ends a request because the pool is full.
  - Sampled (RTX 3090, a 32K context, fixed expert slots, `LAMINA_Q36_IL=exact`; temperature 1.5, top_k 40, top_p 1.0;
    1,600 seeds of 8 tokens from a prompt that makes lookup drafts land in the windows): with `--batch 4 --batch-mtp
    --mtp-sampled --spec-lookup 8 --spec-lookup-min 1 --spec-lookup-batch`, every adjacent token pair from (t1, t2) to
    (t4, t5) matches plain sampling (p 0.45 to 0.95; total variation 0.73x to 0.98x of a plain-against-plain control
    pair, gate p > 0.01 and 1.5x). 3,870 lookup windows, 5,931 of 6,429 drafts accepted, none cut.
  - Not covered: the same sampled test at `--batch 2` with the default `--spec-lookup-min` (not finished), and the CUDA
    graphs of the windows (they run only when no layer has experts on the CPU, which these runs did not have).
- **Speed** (RTX 3060 at 100 W, lamina-server on a build with the later staging loan and NUMA duplicate arena applied
  and on, 2 slots, 262,144 cells, 3 reps, tok/s, off to on):
  - a quote on 2 streams: 74.4 to 84.7 (+14%);
  - 2 streams at temperature 0: 94.3 to 93.9; 2 streams sampled: 85.9 to 83.1 (-3%).
  - The RTX 3090 was not measured.

## Prompt staging loan (`LAMINA_Q36_STAGE_LOAN=1`, opt-in)

In hybrid mode (one GPU, experts on the CPU) the Qwen4 engine keeps a pair of staging buffers on the GPU, 1.10 GiB in
all for UD-Q4_K_XL. A prompt chunk longer than `--hybrid-rows` (128) streams each layer's 256 experts through them to
MMQ. Nothing else uses that VRAM: decode steps, verify and lookup windows, batch rows and prompts of 128 tokens or fewer
all run on the expert slots and the CPU pool.

This change lends that VRAM to the slots. With the switch on:

- The staging pair is built from CUDA VMM chunks (2 MiB). The same chunks also back the last slots of every hybrid layer.
  Each chunk is lent to one layer, and each layer's slot array is one address range: its first slots sit on its own
  chunks, the rest on staging chunks.
- Every layer gets the same number of extra slots: the most the staging chunks hold, and at most 255 slots a layer in
  all.
  The log says how many, for example
  `staging loan (LAMINA_Q36_STAGE_LOAN=1): 163 slots per layer, 149 on own VRAM and 14 on the staging pair's chunks`.
  The "hybrid experts: N of 256" line then shows the total.
- A streamed prompt chunk takes the loan. The lent slots then hold staging bytes, and the stream copies their experts
  from host memory instead of from the slot.
- The first batch that reads the slots afterwards (the prompt's short last chunk, the first decode step, another
  stream's window, a rebalance) waits for the stream. It then copies the same experts back from host memory: 13-14
  slot-rows, about 90 ms. The slot tables never change for the loan.
- Prompts of 128 tokens or fewer, decode and windows never take the loan.

**Outputs.** The loan changes how many experts are resident, so one-GPU logits change, as any change of the slot count
does (GPU and CPU expert arithmetic round differently, see "Expert placement"). That is why it is opt-in and KL-gated.
With the switch on, a run is deterministic: two fresh processes with the same requests give the same bytes. A run with
N slots in all is byte-identical to the same run without the loan at N slots, so the loan itself adds nothing but the
extra slots.

**`--expert-slots N` with the loan:** N slots in all, as many as possible on staging chunks.

**Where it applies:** one GPU (no layer split), main layers hybrid, the prompt path on MMQ, a GPU with VMM. Otherwise
the engine says `LAMINA_Q36_STAGE_LOAN ignored: <why>` and runs as without it.

**Logging:** `LAMINA_Q36_LOAN_LOG` set to any value prints each refill (`staging loan: 14 slot-rows back in 91.5 ms`).

**Interactions** (each tested byte-identical against the build without the loan at the same slot count, except where
noted):
- Prompt groups (`--prompt-group`): the group's stream takes the loan once a group.
- Pooled pages: no interaction (the K/V pool is not VMM-grown).
- Batch rows (`--batch-mtp`): a window refills before it runs. While one stream reads a long prompt and the other
  decodes, each chunk takes the loan and the next window gives it back: one refill a chunk. Not measured.
- Lookup windows: at most 8 rows, never streamed.
- Starting profile and rebalance: the profile fills all N slots; the rebalance refills first, then runs as before.

**Tests** (262,144 cells, q8_0 K/V, prompt groups 8192, automatic slots, placement live; RTX 3090 `--mtp 2` with the
starting profile from "Expert placement", RTX 3060 `--mtp 1`; a 6,878-token prompt and 256 forced steps):
- Off: full logits, prefill state digests and stdout identical to the build without this change (149 slots on the
  RTX 3090, 2 on the RTX 3060).
- On, against the build without it at the same total slot count (32K cells; RTX 3090 168 slots = 155 own + 13 lent,
  RTX 3060 20 = 7 + 13): identical with fixed slots, with the rebalance live, with 2 sessions in batch rows
  (`--batch-mtp`, `LAMINA_Q36_IL=exact`; 257 + 513 steps) and with `--spec-lookup 16`; prefill digests identical.
- On, deterministic: two fresh processes identical (RTX 3090 163 slots, RTX 3060 15).
- KL (6 items, against llama.cpp CUDA, as a multiple of llama.cpp's own CPU-vs-CUDA floor, worst / pooled; gate 1.5x
  per item): RTX 3090 without the loan (149 slots) 1.13 / 0.92, with it (163) 1.20 / 0.89; RTX 3060 without (2 slots)
  1.05 / 0.86, with (15) 1.07 / 0.87.

**Speed** (lamina-server, 2 slots, 262,144 cells, tok/s):
- RTX 3090 at 280 W, 151 -> 164 slots, one run each, mean of 3 reps: temperature 0 one stream 140.9 -> 139.5 (-1.0%),
  sampled 121.0 -> 123.3 (+1.9%), 2 streams 168.5 and 176.9 (no gain shown: the first 2-stream rep varies
  with what ran before), 34K prompt 2,894 -> 2,869 (-0.9%; a refill of 93 ms per streamed prompt).
- RTX 3060 at 100 W, on a build with the later NUMA duplicate arena on in both runs, 4 -> 17 experts per
  layer in VRAM, one rep each: temperature 0 one stream 68.9 -> 73.3, sampled 60.1 -> 66.4, 2 streams 83.9 -> 90.7, a
  quote request 88.3 -> 92.2 (its stream count was not recorded).
- The slot counts differ by context and tool: lamina-q36 at 262,144 cells (KL, tests), lamina-server (speed), and
  32K cells for the same-count checks, where more slots fit.

## NUMA duplicate expert arena (`LAMINA_ARENA_NUMA_DUP=1`, opt-in)

On a two-socket host the CPU pool's threads on one socket read part of the experts from the other socket's memory:
half of them with the interleaved arena, and with the NUMA split (see "CPU pool") whatever a thread takes from the
other node's queue once its own runs out. This change keeps a second copy of the arena, one on each node.

- **What changes:** the arena's mapping is twice as long. The first copy prefers node 0 and is the page-locked one: the
  GPU's copies and slot fills read it. The second copy, filled with the same bytes, prefers node 1, is not page-locked,
  and only the CPU pool reads it. Each pool thread reads every CPU expert from its own node's copy (a thread that is not
  pinned reads the node-0 copy), so no expert row crosses the socket link and no thread takes the other node's work.
- **Same bits:** the same bytes at the same offsets, the same row parts, the same kernels and the same order within a
  row. Only the address a part reads from changes.
- **Memory:** the arena's size again in host memory, not page-locked. RTX 3060 at 262,144 cells: memory cgroup peak
  52.5 GiB against 32.0 GiB without (+20.5 GiB, about one arena). The resident size reported for lamina-server grew
  more (86.0 against 46.7 GiB); that count includes mapped and page-locked memory, so use the cgroup figure.
- **Where it applies:** Linux, two NUMA nodes, the anonymous arena (see "CPU pool"). It replaces
  `LAMINA_ARENA_NUMA_SPLIT=1` where both are set, and stderr says so. With a node count other than two, without a
  mapping of twice the size, or when the kernel refuses the binding, the arena keeps one copy, and stderr says why.
  Known gap: when both switches are set and the duplicate falls back, the NUMA split is not restored either.
- **stderr:** at load, `NUMA duplicate arena: 2 x N GiB; copy 0: P of P 2 MiB pages on node 0 ...` (every 2 MiB page of
  each copy checked), then how many pool workers read each copy; at the end, how many parts each copy served. In the
  RTX 3060 run: all 10,505 pages of each copy on its node; 8 workers on node 0, 7 on node 1 and the host thread on
  node 1; 4,483,185 parts from copy 0 and 4,453,677 from copy 1.
- **Tests:** the build before batch lookup plus this change and the 16-bit indexer projections (without batch lookup
  and the staging loan, so not in branch order), with the duplicate and `LAMINA_POOL_FUSED=1`, gives full logits
  identical to the build before batch lookup on the RTX 3090 (fixed expert slots: a 6,878-token prompt and 256 forced
  steps, and a 61-token prompt and 96). On the RTX 3060 the served quote's output is unchanged (same hash) with the
  duplicate on.
- **Speed** (RTX 3060 at 100 W, lamina-server, 2 slots, 262,144 cells, `--mtp 1 --batch-mtp`, `LAMINA_POOL_FUSED=1`
  with `LAMINA_ARENA_NUMA_SPLIT=1` without the duplicate; mean of 3 reps, two pairs of runs, tok/s; without -> with):
  - temperature 0, one stream: 65.5 / 65.3 -> 68.7 / 67.8 (+4%);
  - temperature 0, 2 streams: 80.3 / 80.9 -> 86.7 / 85.1 (+7%);
  - the 34K prompt: -0.6%.
  - The RTX 3090 was not measured.

## 16-bit indexer projections (`LAMINA_Q4X_IDX16=1`, opt-in)

UD-Q4_K_XL stores the QSA indexer's q and k projections in BF16 (11 of each). The engine widens them to f32 at load,
and every indexer product reads the f32 matrices.

- **What changes:** with `LAMINA_Q4X_IDX16=1` the projections stay on the GPU in 16 bits as the file stores them (BF16,
  or F16): half the bytes. A step of 8 rows or fewer runs `k_gemv_h16`: each weight is widened to f32 in registers
  (exact: both formats are subsets of f32), then the same loads per lane, the same expression and the same reduction
  as `k_gemv_f32`. A longer prompt chunk widens the matrix into one f32 scratch buffer and runs the same SGEMM as
  before. Other tensor types keep the f32 path. Only the value `1` turns it on.
- **Same bits by construction:** in the compiled code, each 4-weight step of `k_gemv_h16<BF16>` is the same FMUL, FFMA,
  FFMA, FFMA, FADD sequence as `k_gemv_f32`, with the same warp reduction; the widening is a shift or a mask.
- **Tests:** full logits with fixed expert slots, on a build of the branch before batch lookup plus the NUMA duplicate
  arena and this change (not in branch order), against the build before batch lookup. Both GPUs: a 6,878-token prompt
  with 256 forced steps and a 61-token prompt with 96, with the switch on and off, and in combinations with the
  duplicate arena, the fused pool and the NUMA split. All 36 comparisons are identical. Not tested: the F16 branch (no
  tested file stores F16) and the instruction check of the F16 kernel.
- **Speed:** RTX 3060 at 100 W, lamina-server, the full build with the staging loan, the duplicate arena and batch
  lookup on, one stream at temperature 0, 2 reps: 74.4 tok/s without, 73.3 with.
  The VRAM it saves did not change the slot count there (17 experts per layer in both). The RTX 3090 was not measured.
- **Default:** off. The outputs are the same either way, and no speed gain was measured.
