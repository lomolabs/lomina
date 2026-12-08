# L01: server, end only the slot that cannot fit when the KV cache is full with drafts

Patch: `0001-server-end-only-the-slot-that-cannot-fit-when-the-KV.patch`. One source file, `tools/server/server-context.cpp` (+96 / -14), and two new tests (+58) in `tools/server/tests/unit/test_speculative.py`. Base: llama.cpp 5bc3f57a4. Always on, no switch: it only changes what happens when the cache is full.

This patch is about reliability, not speed. It does two things when the KV cache is full. When prompts do not fit together, stock fails all of them; L01 ends one with the usual context size error and serves the others. When the cache fills during decode, stock ends one request with an internal error ("speculative batch index ... is not inside the current sub-batch"); L01 ends it with the usual context size error instead, and the other request is served in both.

## The problem

With speculative decoding, each generating slot puts its sampled token and its drafts next to each other in the batch: 3 entries with 2 MTP drafts, more with a draft model. When `llama_decode` finds no free KV cells, `update_slots()` retries the same batch in halves. A halved sub-batch can end inside such a group. `post_decode()` then throws at the first split group, and that client gets HTTP 500 "speculative batch index 4 is not inside the current sub-batch [0, 4)", or an error event in the middle of a stream. This is llama.cpp issue [#24840](https://github.com/ggml-org/llama.cpp/issues/24840), still open on 7 December 2026.

When even a sub-batch of one token does not fit, the server fails every processing slot with "Context size has been exceeded.", although freeing one slot's cells would let the other continue. The code has a TODO for this case:

https://github.com/ggml-org/llama.cpp/blob/5bc3f57a4c96b5dc1e3537404643a969db190c2e/tools/server/server-context.cpp#L4679-L4683

## The fix

- A sub-batch never ends inside a draft group. `sub_batch_size(off, n_tokens)` moves the end back to the group start, or, when the group starts the sub-batch, forward to the group end. So a sampled token and its drafts are always checked in one decode, and a group is the smallest sub-batch the retry can reach.
- `post_decode()` skips groups that are not in the current sub-batch (their own sub-batch handles them) and shifts each group's indices by the sub-batch offset before sampling.
- `decode()`: when the smallest sub-batch still does not fit, the server first tries to purge an idle slot's cache (as the halving steps already did). If there is none, `end_slot_no_memory(off)` ends only the slot that owns the entries at the failing offset. That request gets the usual HTTP 500 "Context size has been exceeded." (an error event if it streams), whether it was generating or reading its prompt. The ended slot's cache is cleared, which frees its cells.
- `server_batch::erase_slot_from(off, id_slot)` removes the ended slot's entries from the batch, and the other slots' batch indices (`i_batch` and the draft group indices) are moved down to match. Then the retry continues with the other slots.
- The TODO asked to end the largest slot. This patch ends the slot at the failing offset, chosen by position in the batch, which is simpler. Generating slots come before prompt chunks in the batch, so when a new prompt filled the cache in an earlier step, the next step can end a generating slot and not the newcomer.
- Why an error and not a truncated answer: our first version ended a generating slot with HTTP 200, finish `length` and `truncated`, so the client kept the tokens it had. llama.cpp's existing test `test_completion_unified` (in `test_completion.py`) states the server's contract: when the cache is full the request is dropped and the server "says so explicitly", and an HTTP 200 always carries the full `n_predict`. The truncated answer broke 2 of its 4 cases, so the patch keeps llama.cpp's contract and sends the error.
- A batch that fits is one sub-batch at offset 0. `sub_batch_size()` returns its size unchanged and the shift is 0, so it runs exactly the same decodes as before.

## llama.cpp tests

All suite results for this patch, on 5bc3f57a4 and on llama.cpp master aa16847d7 (master as of 8 December 2026): [TEST-RESULTS.md#l01](TEST-RESULTS.md#l01).

Two new tests in `test_speculative.py`. They use the existing draft-model setup (stories15M MoE with a q4_0 draft model, `draft-simple`), 2 slots and a 256-token unified cache (the model's training context, the largest the server allows here); each request fits alone, two do not fit together.

- `test_kv_full_with_drafts_ends_one_slot`: two prompts of about 60 tokens ask for 150 tokens each with drafts, so the cache fills during generation. Expected: one HTTP 200 with all 150 tokens and drafts used, one "Context size has been exceeded.", and a later request is served.
- `test_kv_full_with_drafts_prompts_do_not_fit_together`: two different prompts of about 150 tokens, 60 tokens each. Expected: one request gets all 60 tokens, the other gets "Context size has been exceeded.".

CPU-only builds of 5bc3f57a4 with and without L01, 5 runs each:

| | stock | with L01 |
|---|---|---|
| test 1 | failed 5 of 5: HTTP 500 "got exception: speculative batch index 16 is not inside the current sub-batch [0, 16)" | passed 5 of 5 |
| test 2 | failed 5 of 5: both requests get "Context size has been exceeded." | passed 5 of 5 |

How we got here: our first tests matched the first patch. Test 1 expected a truncated HTTP 200, and test 2 expected the context error, which with that patch depended on scheduling. The full server suite then showed that the truncated answer breaks llama.cpp's own `test_completion_unified`, so we changed the patch, and both tests now expect the context error.

Full suites, CPU-only builds of 5bc3f57a4 with L01:

- ctest: 77 of 77 passed.
- Server tests, as llama.cpp's `tests.sh` runs them (`pytest unit/ -m "not slow"`): 675 passed, 10 skipped, 0 failed. That includes `test_completion_unified` and the two new tests.
- The tests marked slow (real models up to 8B from Hugging Face, tool calls) need `SLOW_TESTS=1` and a model download step. We ran them once with the first version of L01; they failed the same way on stock and on L01, because the models were not pre-fetched. Not run with the current version.

## Results with a real model

These cases ran with our first version, which ended the generating slot with a truncated HTTP 200 (`length`) where the current version sends the context error. Everything else in the server path is the same code. We did not repeat them with the current version; the tests above check the new response.

Setup: 5bc3f57a4 against 5bc3f57a4 + L01, same build options (Linux, GCC 14, CUDA). One RTX 3060 12 GB at 100 W. Qwen4-35B-A3B (Unsloth UD-Q4_K_XL), `--spec-type draft-mtp --spec-draft-n-max 2`, `--parallel 2 --kv-unified --ctx-size 8192`, q8_0 K/V cache, `--fit on --fit-target 1280`, and the other flags of the command line in the [README](README.md) (including `--no-cache-idle-slots --cache-ram 0 --ctx-checkpoints 0`). Each case sends two chat requests at once, temperature 0 unless noted.

| Case | stock | with L01, first version (the current one sends the context error to the request that ended early) |
|---|---|---|
| two 5,101-token prompts, 32 tokens each (they do not fit together) | both HTTP 500, "Context size has been exceeded." | one HTTP 200 (32 tokens, its full length), one HTTP 500 with the context error |
| two 2,581-token prompts, up to 3,686 tokens each (the cache fills during decode) | one HTTP 500, "speculative batch index 4 is not inside the current sub-batch [0, 4)"; the other 3,686 tokens | both HTTP 200: one ends with `length` at 1,574 tokens, the other gets 3,686 |
| the same, sampled (temperature 1.0, 2,074 / 3,049-token prompts) | one HTTP 500, same error | both HTTP 200: 1,515 (ended early) and 3,686 |
| as row 2, one request streamed | the stream gets an error event after 1,376 chunks | the stream ends with finish `length` at 1,526 tokens |
| as row 2 with new prompts (2,503 / 2,659 tokens), right after the other cases | one HTTP 500, "speculative batch index 2 ..." | both HTTP 200: 1,499 (ended early) and 3,686 |

`/health` stayed 200 in both builds. After these cases, two short requests were served on the same slots in both.

On the older base 59b716523, on an RTX 3090, the same five cases with an 8K cache and two more cases with a 32K cache gave the same picture: stock failed a request in every case, L01 ended one request and served the other, and the ended slots were used again afterwards with normal draft acceptance.

Normal path: greedy token ids are identical to stock, with the same number of accepted drafts (5 prompts of 38 to 16,030 tokens, 384 tokens each, one stream, 262K cache).

Speed, when the cache does not fill (first version; the current one differs only in the response of the ended slot): L01 changes no compute, and the numbers show no change beyond the run-to-run spread. RTX 3060 at 100 W, the README command line (262K cache, so it never fills here), 2 slots, MTP 2, 512 tokens at temperature 0, started stock/L01/L01/stock, 2 runs per start, tok/s:

| | stock | L01 |
|---|---|---|
| 1 stream | 15.4, 15.5, 16.0, 15.3 (mean 15.6) | 15.8, 15.2, 15.9, 15.5 (mean 15.6) |
| 2 streams, total | 18.5, 19.5, 20.8, 19.2 (mean 19.5) | 20.1, 20.0, 20.4, 20.7 (mean 20.3) |

The ranges overlap.

## Limits

- Parent and child tasks (`n_cmpl`) keep the old behavior: every slot gets the context error.
- If the draft context's own decode fails after the target decode succeeded, every slot still ends (unchanged code). We never saw it.
- The ended request gets HTTP 500, not 400, whether it was reading its prompt or generating. A non-streaming client loses the tokens generated so far, and a client that retries on 500 will retry it.
- The ended slot's cache is cleared, so the next turn of that conversation reads its prompt again.
- Multimodal and embedding batches were not tested.
- In #24840 the assigned maintainer wrote that sub-batching is probably best handled inside libllama. This patch touches only the server and can be dropped when that lands.
