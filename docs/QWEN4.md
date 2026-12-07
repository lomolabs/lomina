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
- One session per engine on this path: the batch slots (`parallel` > 1) are not ported to Qwen4. With `max_queue`,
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
requests run and a near-tie can round differently on the CPU and the GPU, so temperature-0 output is not reproducible
run to run there (with or without drafts); KL against llama.cpp stays near its floor (0.51-1.15x). On both GPUs every
expert is in VRAM and repeated temperature-0 answers are byte-identical.

## Speed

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
- Sampled decode is about even: the drafts run at temperature 0 only.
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
