# Lomina's patches

Lomina is upstream Lamina plus these 67 commits, the engine the report measured, and three after the series: a
format fix in a test tool that a CodeQL scan found, a log line, and docs brought up to date. Each environment switch is off by default except
`LAMINA_ADMIT_LOG`, an admission log line under `--batch`; with any other switch unset, its new code does not run. From commit 17 on, most commit messages explain the change and why the
output stays exact.

The measured effect of each change, and the conditions, are in the
[System Performance Workbench report](https://perf.lomo.dev/notes/system-performance-workbench/). Back to the
[README](../README.md).

## Exact math and GPU kernels

| # | Commit | Change |
| --- | --- | --- |
| 1 | [`e82ff224`](https://github.com/lomolabs/lomina/commit/e82ff22401fac2828b6a602fb52a8eb9c8a72884) | Add Exact Q6_K and Q8_0 gate-up expert contracts |
| 2 | [`f946bd5e`](https://github.com/lomolabs/lomina/commit/f946bd5e1cf4ccf86ed019feb11d6ccbb771beaf) | Expose precise RoPE tables to CPU tests and cover 262K positions |
| 3 | [`63a49ee1`](https://github.com/lomolabs/lomina/commit/63a49ee14e3b8af9aca5a8f99f254ad61c328709) | Add opt-in FP32 GDN QK correction accumulation |
| 14 | [`258ab46e`](https://github.com/lomolabs/lomina/commit/258ab46e7962abeb3a4083403b5b62d88b60b15b) | Preserve exact Q8_0 activation rows on secondary GPU transport |
| 32 | [`125eb4a2`](https://github.com/lomolabs/lomina/commit/125eb4a210009095c6d823e1218f0da5a9842a75) | Exact expert dots on the GPU from word loads and dp4a (LAMINA_EXACT_DP4A=1\|2) |
| 33 | [`e5a4b221`](https://github.com/lomolabs/lomina/commit/e5a4b221da204264e63103d36b71d99ebae7329c) | Exact expert dots: two blocks per SM (LAMINA_EXACT_DP4A=3) and two entries per weight load (=4) |
| 66 | [`a40c4aa7`](https://github.com/lomolabs/lomina/commit/a40c4aa73d39926e59236a2cf5b4865e0f667e18) | Give the second GPU lane its own exact-input buffer (LAMINA_BATCH_CONCURRENT) |

## CPU expert pool and memory placement

| # | Commit | Change |
| --- | --- | --- |
| 18 | [`cc5eee67`](https://github.com/lomolabs/lomina/commit/cc5eee675924011aeb6d318d29cd121af8f97d69) | Optionally back the expert arena with 2 MiB transparent huge pages |
| 20 | [`0ecb2263`](https://github.com/lomolabs/lomina/commit/0ecb2263000c08f64586247dd99136dcd6efa055) | Give the idle spare core to a pool worker when asked (LAMINA_POOL_NO_SPARE=1) |
| 21 | [`e69aa231`](https://github.com/lomolabs/lomina/commit/e69aa231b56502a8bc15576b69ffb08000cf5ad0) | Prefetch the CPU experts' weight rows ahead, with an exact Q6_K row kernel (LAMINA_KQ_PREFETCH=1) |
| 22 | [`1ca5e60f`](https://github.com/lomolabs/lomina/commit/1ca5e60ffd1e3a96d3f561872f56369bab4f6367) | Read LAMINA_KQ_PREFETCH on first use, not at program load |
| 23 | [`0a8d7661`](https://github.com/lomolabs/lomina/commit/0a8d7661b2403b94b3eaa1580a751b3d2580c0f1) | Split the expert arena over two NUMA nodes and drain each node's experts locally (LAMINA_ARENA_NUMA_SPLIT=1) |
| 49 | [`ff3d77e9`](https://github.com/lomolabs/lomina/commit/ff3d77e97d4adfac55b2cbbd7ea44191fa06b765) | The CPU pool's prefetch distance behind LAMINA_KQ_PREFETCH_BYTES (switch only) |
| 50 | [`b2641cd6`](https://github.com/lomolabs/lomina/commit/b2641cd6ba3779697abcee499841de5f3b03f690) | kq_parity --bench also at LAMINA_KQ_PREFETCH_BYTES's distance; cycle doc: the shared-scratch check and the estimate |
| 56 | [`8a3de5f6`](https://github.com/lomolabs/lomina/commit/8a3de5f611887dde27afc8d1ae870df3eac30082) | Add LAMINA_POOL_DOWN_SPLIT=K: finer down parts in the fused pool layer |

## Batch slots and MTP drafts

| # | Commit | Change |
| --- | --- | --- |
| 4 | [`b928834f`](https://github.com/lomolabs/lomina/commit/b928834f3813d985040a90a37b2626145cba6c4d) | Add isolated Flash-Next batch slots and fair prompt scheduling |
| 5 | [`6528b414`](https://github.com/lomolabs/lomina/commit/6528b414e9a1bbc921dcfe1a2a82dd2f39eb621d) | Expose correlated native slot state and scheduling metrics |
| 6 | [`2e041720`](https://github.com/lomolabs/lomina/commit/2e04172023e8416f74b17c8e2620a5f8b8ee12e5) | Preserve scheduling gap across batched and solo request legs |
| 7 | [`4dc47ae9`](https://github.com/lomolabs/lomina/commit/4dc47ae9c7b74e2bf409374a8d3fcb0001a0043a) | Preserve batch cancellation across queued admissions and Release checks |
| 8 | [`5adc4324`](https://github.com/lomolabs/lomina/commit/5adc43246eb39f5c2d9e4860ddf13a017851ab39) | Bind every batch draft head before splitting vocabulary rows |
| 9 | [`b5ab5e5e`](https://github.com/lomolabs/lomina/commit/b5ab5e5efdf6c3c690a4e30d8808748122384e46) | Preserve request correlation in collected OpenAI responses |
| 10 | [`bdb4eb13`](https://github.com/lomolabs/lomina/commit/bdb4eb1353b9b00e4c07d0d54c4a443b66d5859c) | Accept explicit xhigh shared reasoning defaults |
| 13 | [`e13a9c27`](https://github.com/lomolabs/lomina/commit/e13a9c27e1f784be4495efdf94627c03d703f08a) | Hold cached vision embeddings through request-owned combined copy |
| 15 | [`cc07df2a`](https://github.com/lomolabs/lomina/commit/cc07df2a16fd9c2253cbcf610bc97f83c4edba24) | Retire fail-closed batch engines before resource teardown |
| 16 | [`4e3cf833`](https://github.com/lomolabs/lomina/commit/4e3cf833d3e63a6c5fbebbfb03b5c15df3d431e9) | Bound batch MTP proposal output and complete slot row copies |
| 17 | [`768dcadc`](https://github.com/lomolabs/lomina/commit/768dcadcf89e9ddc01851f594ba2d5214517145a) | Draft up to --spec - 1 tokens per batch slot (multi-draft batch MTP) |
| 19 | [`b80093fa`](https://github.com/lomolabs/lomina/commit/b80093fab80e7e502ac43e5cbcb8cf2072cffba7) | Report per-request batch decode-stage figures on BDONE and in timings |
| 25 | [`72f55af1`](https://github.com/lomolabs/lomina/commit/72f55af10ccc201d1c3c8d05afa2003f5843c459) | Let batch slots share slot 0's draft weights and draft head (LAMINA_BATCH_MTP_SHARE=1) |
| 29 | [`f6ec8797`](https://github.com/lomolabs/lomina/commit/f6ec87978495da650a68d1f3e4b4ba2ecf8b50e8) | Bind the turn checkpoints before the batch MTP adapter block |

## Prompt reuse across turns

| # | Commit | Change |
| --- | --- | --- |
| 26 | [`ebf99df6`](https://github.com/lomolabs/lomina/commit/ebf99df62dbe2907ccf22670b3df3551c215a0ca) | Resume a batch slot's sessions when a prompt extends exactly what they hold (LAMINA_BATCH_SLOT_RESUME=1) |
| 27 | [`86c5af08`](https://github.com/lomolabs/lomina/commit/86c5af080b460b07761c0ccb68075cd49fbeecb4) | Restore a batch slot's turn checkpoint when the next chat turn agrees with it (LAMINA_BATCH_TURN_REUSE=1) |
| 28 | [`8b40ebd6`](https://github.com/lomolabs/lomina/commit/8b40ebd6eed01bde8e20f53628a36911cd361a73) | Route a lone request to the batch slot that holds its conversation (LAMINA_BATCH_TURN_REUSE) |
| 30 | [`c2eed378`](https://github.com/lomolabs/lomina/commit/c2eed378af891d83aa47b61671bf7f6dcbfae205) | Record slot 0's stream when a solo leg ends at a stop token (LAMINA_BATCH_TURN_REUSE) |

## Split windows on two GPU lanes

| # | Commit | Change |
| --- | --- | --- |
| 31 | [`781f3dfb`](https://github.com/lomolabs/lomina/commit/781f3dfb64f297813fdfe0477c41444fc9ca8385) | Pipeline a two-slot batch window at the slot boundary (LAMINA_BATCH_SPLIT=1) |
| 34 | [`182cb48f`](https://github.com/lomolabs/lomina/commit/182cb48feb4bb69dd268859c0978b128eadce31f) | Run a split batch window's two slots side by side on the GPU (LAMINA_BATCH_CONCURRENT=1) |
| 35 | [`58bef5fd`](https://github.com/lomolabs/lomina/commit/58bef5fd5a1e8ff0c86501ad944c4e6b2002f9ef) | Split three- and four-slot batch windows into two groups of whole slot runs (LAMINA_BATCH_SPLIT_MULTI=1) |
| 59 | [`d0c48b54`](https://github.com/lomolabs/lomina/commit/d0c48b54f9cf8bc9c283cdf1231da099006a4ba0) | Add LAMINA_BATCH_CONCURRENT_MIN_ROWS=R: concurrent lanes only for windows of R-row slot runs |
| 61 | [`0e41efdb`](https://github.com/lomolabs/lomina/commit/0e41efdbae762dda78e6e586c40106d8ca0ad1b7) | Add LAMINA_BATCH_NAN_FALLBACK: a non-finite window on two lanes turns the lanes off for good |

## Admission and scheduling

| # | Commit | Change |
| --- | --- | --- |
| 37 | [`9f311ff4`](https://github.com/lomolabs/lomina/commit/9f311ff410e7e60868225a2aaeabcdddb567c446) | First come, first served batch-slot admission behind LAMINA_QUEUE_FIFO=1 |
| 41 | [`2125e616`](https://github.com/lomolabs/lomina/commit/2125e616f0785341f37eaa69929cc845713b319e) | Decode windows inside a prompt chunk behind LAMINA_PREFILL_YIELD_MS |
| 44 | [`9c12fcf2`](https://github.com/lomolabs/lomina/commit/9c12fcf268a5a226d6964fd31b9bcd061005a82d) | The yield, the far stage and the batch counters together |
| 45 | [`8a966aaa`](https://github.com/lomolabs/lomina/commit/8a966aaab54ec1986d17895117ce1c2fb72f2dba) | LAMINA_QUEUE_FIFO: order batch slots by arrival at the engine, before the control lines; one admit line per admission |
| 46 | [`6f1c91d5`](https://github.com/lomolabs/lomina/commit/6f1c91d577c76bb15129e5d88b24f356fe74be14) | LAMINA_QUEUE_FIFO: a waiter off the control lines still notices a gone engine; tests for leaving at the lines and the engine's end |
| 47 | [`4261750c`](https://github.com/lomolabs/lomina/commit/4261750cab5980265e68d09b95ff627f32b0faf8) | FLASH_BATCH.md: the yield's windows with LAMINA_QUEUE_FIFO and LAMINA_ADMIT_SHORT_FIRST |
| 48 | [`29494b72`](https://github.com/lomolabs/lomina/commit/29494b722317ee2110c96508198a7b535b1e1230) | Overlap the slots' drafts and the commit between batch windows (LAMINA_BATCH_CYCLE=1) |
| 62 | [`cac584ae`](https://github.com/lomolabs/lomina/commit/cac584ae691097b7973f4f85d21696fdf32045e6) | More decode windows per prompt-chunk safe point: LAMINA_PREFILL_YIELD_WINDOWS=N, LAMINA_PREFILL_YIELD_SHARE=p (scheduling only) |
| 65 | [`265e814f`](https://github.com/lomolabs/lomina/commit/265e814fe61b4f28c0b9266599db27598492b7b7) | LAMINA_PREFILL_YIELD_COPY_FIRST=1: queue a layer's copies ahead before the window at its start (timing only) |

## K/V memory

| # | Commit | Change |
| --- | --- | --- |
| 24 | [`9df6392a`](https://github.com/lomolabs/lomina/commit/9df6392a2ff5325127059c415fec417163899143) | Give each batch slot an elastic K/V that grows and shrinks on its own (LAMINA_BATCH_KV_GROW=1) |
| 36 | [`f522f89b`](https://github.com/lomolabs/lomina/commit/f522f89bd586f89349af9ba297b5617eedd0b89b) | Fixed two-tier K/V behind LAMINA_KV_NEAR_CELLS |
| 38 | [`3863de0d`](https://github.com/lomolabs/lomina/commit/3863de0da10933f5a39f314345c8eeeacbfd314d) | kv_tier_test: size the selections like the engine (2,051 cells: top-k plus an incomplete block) |
| 39 | [`95a8745c`](https://github.com/lomolabs/lomina/commit/95a8745cc20073f03c14644020b08644c07dea32) | Prompt path: run a chunk's tiered QSA layers on a VRAM stage behind LAMINA_KV_FAR_STAGE=1 |
| 40 | [`8982e32d`](https://github.com/lomolabs/lomina/commit/8982e32dd251df1323e64a550dcbb56e06a47da7) | K/V far stage: only chunks the bulk copies pay for (kv_stage_pays), so a checkpoint's short tail stays in place |
| 52 | [`570c4730`](https://github.com/lomolabs/lomina/commit/570c473085b21c58e6766098c8d39162fcc8c431) | Bounded host-tier K/V zeroing at a batch slot reset behind LAMINA_KV_ZERO_BOUNDED=1 |

## Non-finite values

| # | Commit | Change |
| --- | --- | --- |
| 11 | [`607e423f`](https://github.com/lomolabs/lomina/commit/607e423f5b0c7fc611c58444fb1786308a5fe42a) | Expose nonfinite retry policy and retain every numerical failure count |
| 12 | [`e4f88209`](https://github.com/lomolabs/lomina/commit/e4f8820972dcac7168771dd179990f550699820e) | Classify batch numerical failures by terminal request scope |
| 51 | [`ded12ecf`](https://github.com/lomolabs/lomina/commit/ded12ecfa08393eec1a02a0113359446aba18883) | Find the first non-finite batch row: LAMINA_BATCH_NANSCAN=1 (diagnostics only) |
| 53 | [`6c57d4cc`](https://github.com/lomolabs/lomina/commit/6c57d4ccbe4f36a989bebcebbd521a4170dce82d) | Add LAMINA_BATCH_NAN_RECOVER: replay, isolate and resume non-finite batch windows |
| 54 | [`4d41eebc`](https://github.com/lomolabs/lomina/commit/4d41eebcd2a4dfcf7f08b39110fc0dd4bdba31fc) | NAN_RECOVER: the replay decisions in NanRecovery::after_nonfinite, tested; resume before the first token |
| 55 | [`d175f877`](https://github.com/lomolabs/lomina/commit/d175f877c7f42c360706f4d6c1fbde15ae9dc532) | NAN_RECOVER: the server seeds an unseeded sampled pass, so it can resume |
| 57 | [`c54d20f0`](https://github.com/lomolabs/lomina/commit/c54d20f0bd13060ce7ffd151a98f3a15ce230799) | NAN_RECOVER server tests: one pass per scripted request, back-to-back resumes |
| 58 | [`b54939d1`](https://github.com/lomolabs/lomina/commit/b54939d150f92bc61e19ce59adf2b51ab00d883b) | NAN_RECOVER: never continue a window from a replay; end every slot of it |
| 60 | [`833a4a19`](https://github.com/lomolabs/lomina/commit/833a4a19fefdf3169b57a0cbe22e1374c9891c64) | Add LAMINA_BATCH_NANSCAN=2: per-stage non-finite marks in the window graphs |

## Counters and diagnostics

| # | Commit | Change |
| --- | --- | --- |
| 42 | [`925fcef3`](https://github.com/lomolabs/lomina/commit/925fcef36899d19a53bc1b54e8f1b953f4bf2fa1) | Batch window counters behind LAMINA_BATCH_STATS=1 (counters only) |
| 43 | [`fe4d8aee`](https://github.com/lomolabs/lomina/commit/fe4d8aeecaa2adaacce63e07b855370f2a09d025) | LAMINA_BATCH_STATS: the pool's rate per busy thread too |
| 63 | [`d22dee44`](https://github.com/lomolabs/lomina/commit/d22dee44a540958ab32c1eef8efb8ce831b6d42f) | Selection counters behind LAMINA_KV_SEL_STATS=1 (diagnostics only) |
| 64 | [`0c2fc1d7`](https://github.com/lomolabs/lomina/commit/0c2fc1d7e1562d866351619d627fd5a69a4532e2) | LAMINA_PREFILL_TIMING=1: where a prompt chunk's time goes (counters only) |

## Output

| # | Commit | Change |
| --- | --- | --- |
| 67 | [`938402e2`](https://github.com/lomolabs/lomina/commit/938402e2e7d570ec3b0d486585ef893481632b92) | LAMINA_MARKER_HOLD=1: a named stop marker's text waits for the next token |

## After the series: a CodeQL fix, a log line, docs

| # | Commit | Change |
| --- | --- | --- |
| 68 | [`7f28453e`](https://github.com/lomolabs/lomina/commit/7f28453e3c20ebab9ddb273c2f46ed51d911b35d) | kq_parity: print the row count with a matching format (CodeQL) |
| 69 | [`80cf1ae0`](https://github.com/lomolabs/lomina/commit/80cf1ae0217ca5b1ea3afdad9a0895eec3f526bc) | Batch start line: drop a note meant for our own test runs |
| 70 | [`ac4424a0`](https://github.com/lomolabs/lomina/commit/ac4424a00509acdb39cd87bad24eb79397639151) | Docs: bring FLASH_BATCH, CONCURRENCY and KV_TIERS up to date with the series |
