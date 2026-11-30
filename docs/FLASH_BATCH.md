# Flash-Next batch serving

This opt-in path is on in the q6-dual and q6-quad profiles. CPU protocol controls and host syntax checks alone do not establish CUDA correctness, GPU capacity, model quality, vision parity or throughput; the GPU results are in the report.

Use `--serve --batch 4 --max-context 262144 --kv int8 --spec 1` with the normal native model, profiled expert-cache and prefill options for the target-only reference. `--spec N --mtp DIR` (N >= 2) lets each slot verify up to N - 1 MTP drafts per window. Active slots share the eight-row verifier fairly (8 / active rows each, its own token included); the drafter's chain stops at the slot's share, and a draft is committed only while it equals the target's own pick, so the committed tokens are the target-only tokens. Four slots draft one each, two slots up to three each, one slot up to seven. An explicit `--prefill CHUNK` sets the prompt scheduling quantum; if omitted in batch mode it defaults to 512. The prompt-buffer fitter can reduce a requested chunk when buffers do not fit; `INFO prefill_chunk=` reports the effective value.

Every slot owns its full-context KV/index state, GDN state, PLE history/token window, image position table, sampling seed/history, and MTP state. Immutable trunk weights, PLE table, RoPE angle table, expert pool/cache, verifier scratch and prompt scratch are shared. The dense/expert window processes all active rows together. Stateful operations process each contiguous slot group independently; commit keeps only that slot's accepted prefix. A layout-specific graph cache keeps the 24 most recently used slot/draft layouts.

MTP currently duplicates its immutable runtime weights per slot, alongside independent KV and scratch. This preserves state ownership through the existing drafter API but increases memory use. A later weight-sharing change needs separate parity and lifetime checks. No MTP, no tail-routing or approximation settings are required for the four-slot reference.

All requested full-context sessions are allocated and zeroed before `READY`; failures refuse startup rather than reduce the requested slot count or context. Allocation categories appear in `INFO` lines. At 262144 cells with INT8 KV, the four trunk session arenas with one shared RoPE angle table total 15450360832 bytes (14.3893 GiB), before model weights, expert caches, shared verifier/prefill buffers, MTP, CUDA context or graph overhead. This is a static source calculation; native allocation remains unqualified. MTP runtime weight bytes depend on the exact `DIR` files. `mtp_accounted_bytes` sums the drafter's existing byte counter; late full-head logits and residual staging are reported separately.

The existing `GEN`/`GENI`, `BGEN`/`BGENI`, `T`, `BT`, `PP`, `DONE`, `BADM`, `BDONE`, `STOP`, `BSTOP` and `QUIT` protocol is used. During a prompt read, every decoding slot gets one shared decode window between chunks. `BSTOP N` settles only slot N after its current window. Maximum intervals between scheduler turns appear as `scheduling_max_gap_ms` on `BDONE`; these are native scheduling intervals, not client delivery latency. The C++ server preserves the field in its request figures.

Batch slots currently start each admission fresh: `slot_cache=0`. Partial prompt admission yielding, prompt splitting, draft dumps and suffix lookup are unsupported together with this path. `batch_prompt_yield=0` prevents the server from issuing unsupported `BYIELD` requests. Use target-only solo mode for `score=` diagnostics. Public request correlation is a separate server concern.

CPU controls run with `ctest -L cpu` when configured with tests, or directly:

```sh
BATCH_TEST_OUTPUT=build/flash_batch_test
c++ -std=c++20 -O1 -g -Wall -Wextra -Werror -pthread -Iinclude \
  tests/program/flash_batch_test.cpp src/program/serve_io.cpp -o "$BATCH_TEST_OUTPUT"
"$BATCH_TEST_OUTPUT"
```

The test uses fake model operations. It checks four active slots, four/eight row layouts, accepted/rejected proposal groups, per-slot cancellation while peers complete, isolated token histories/seeds, bounded prefill scheduling, mock image admission and malformed/context-exceeding input. Checks remain active in Release builds. Cancellation uses per-request epoch snapshots: malformed slot IDs are ignored, later admissions cannot erase an active slot's cancellation, and requests queued after an earlier cancellation start fresh. It does not execute CUDA or an image encoder. Native CUDA build, four simultaneous full-context text/vision runs, target-only/MTP parity, request cancellation and 40 tok/s per stream were still open when this was written; the report has the GPU results.

A numerical batch failure emits a request-scoped terminal record for every affected live request before the engine exits. Only slots whose own verifier rows contain non-finite logits get `finish=nonfinite`; peers and an unrelated admission get `finish=error`. The optional hex-encoded terminal error field preserves the original numerical message without classifying messages by substring. The server maps numerical records to EngineNonFinite and peer aborts to EngineDied. The request counters therefore distinguish actual numerical failures from peers canceled by engine loss. Multiple bad verifier rows are collected, not just the first. This is fail-closed termination, not per-slot recovery.
