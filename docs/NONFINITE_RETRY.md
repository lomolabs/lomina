# Non-finite output retries

The top-level server configuration accepts `"nonfinite_retry": true` or `false`. Omission keeps the existing default: retry once if the engine reports non-finite logits before emitting its first token. Explicit non-boolean values, including null, fail configuration validation before tokenizer/model loading.

Use `"nonfinite_retry": false` for numerical testing. The first pre-token failure ends that request with the original engine error and does not consume another engine pass. Behavior after partial output is unchanged; a non-finite failure there ends the partial reply as length.

Request history, final timings and totals always expose integer `nonfinite_failures` and `nonfinite_retries` counters. Request timings also carry both counters, including a successful retry. They survive replacement of the failed pass's timing segment. Both counters are explicitly zero when no such failure occurred. A numerical test must treat any nonzero `nonfinite_failures` as a numerical failure, including partial replies and recovered requests.

CPU retry-state controls are registered as `nonfinite_retry_test`. The public mock-engine tests are `tests/server/test_nonfinite_retry.py`; they require a built server and `LAMINA_TEST_GGUF` for a tokenizer only. The mock-only script `[[LAMINA_MOCK_NONFINITE]]` raises the engine's original numerical error for that scripted pass. Tests cover omitted/true/false settings, one bounded retry, failure accounting, original error preservation, and invalid types before tokenizer loading. Their test output defaults to the checkout's build/test-artifacts directory; set `LAMINA_TEST_OUTPUT` to override it.

Batch terminal regressions use `[[LAMINA_MOCK_BATCH_NONFINITE]]` and `[[LAMINA_MOCK_BATCH_ABORT]]` in mock mode. Both are HTTP 503 server failures; only the former increments nonfinite_failures. `terminal_error_test` checks the actual typed server classification and error-field decoding; flash_batch_test exercises four live slots, multiple affected slots, admission failure and ordinary abnormal exit.
