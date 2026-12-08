# llama.cpp test results for the patches

llama.cpp's own test suites, run on the patches in this folder, each build against a stock build of the same commit with the same options. Each patch has its own section, so you can link it directly:

- [L01, server](#l01): `TEST-RESULTS.md#l01`
- [L02, K-quant expert dots](#l02): `TEST-RESULTS.md#l02`
- [L03, Q8_0 tiles](#l03): `TEST-RESULTS.md#l03`

What ran, on CPU-only builds (`-DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_BORINGSSL=ON`, Release, GCC 14.2, Xeon Gold 6138):

- `ctest`, every test, with llama.cpp's Python requirements and the `ggml-org-dev/vocabs` files present, so the 4 Python and vocab tests run too.
- `test-backend-ops -b CPU`, all ops. The CPU backend runs the new kernels and compares them with the CPU reference loop, which keeps the stock code.
- The server tests as llama.cpp's `tools/server/tests/tests.sh` runs them: `pytest unit/ -m "not slow"`. The slow tests download real models of up to 8B and were not run.

[TESTING.md](TESTING.md) has the commands. The kernel parity runs (bit-for-bit against stock's own compiled code) and the speed numbers are in each patch's notes.

Two bases:

- **aa16847d7**: llama.cpp master as of 8 December 2026. The patches applied with `git am` unchanged. The builds are cumulative, in the order of the patch files. L03's full suites ran with its previous version, which compiles to the same object code; see [L03](#l03).
- **5bc3f57a4**: the base the patches were made on (7 December 2026). Each patch was built alone, and L03 on top of L02.

## All patches on master aa16847d7

| suite | stock | + L01 | + L01 + L02 | + L01 + L02 + L03 |
|---|---|---|---|---|
| ctest | 77 / 77 | 77 / 77 | 77 / 77 | 77 / 77 |
| `test-backend-ops -b CPU`, all ops | 27,410 / 27,410 | 27,410 / 27,410 | 27,422 / 27,422 | 27,422 / 27,422 |
| server tests (`-m "not slow"`) | 675 passed, 10 skipped, 0 failed | 677 passed, 10 skipped, 0 failed | 677 passed, 10 skipped, 0 failed | 677 passed, 10 skipped, 0 failed |

The 2 extra server tests are L01's new tests, and the 12 extra backend cases are L02's. The same 10 server tests are skipped on every build, by the tests themselves: 5 need docker or podman, 2 are slow-marked, 1 is Windows-only, 1 needs a GPU, and 1 is skipped upstream on Linux.

## L01

Patch: [0001](0001-server-end-only-the-slot-that-cannot-fit-when-the-KV.patch). Notes: [L01](L01-server-kv-full-with-drafts.md).

L01's two new tests in `test_speculative.py`:

| base | stock | with L01 |
|---|---|---|
| master aa16847d7 | fail 5 of 5 runs | pass in all 3 patched builds (one run each, inside the full server suite above) |
| 5bc3f57a4 | fail 5 of 5 runs | pass 5 of 5 runs |

How they fail on stock, the same on both bases:

- `test_kv_full_with_drafts_ends_one_slot`: HTTP 500 "got exception: speculative batch index 16 is not inside the current sub-batch [0, 16)" (index 8 and [0, 8) in one master run).
- `test_kv_full_with_drafts_prompts_do_not_fit_together`: both requests get "Context size has been exceeded.", so neither is served.

Full suites:

| suite | stock 5bc3f57a4 | + L01 | stock aa16847d7 | + L01 |
|---|---|---|---|---|
| ctest | 77 / 77 | 77 / 77 | 77 / 77 | 77 / 77 |
| `test-backend-ops -b CPU` | 27,395 / 27,395 | not run (no ggml change) | 27,410 / 27,410 | 27,410 / 27,410 |
| server tests (`-m "not slow"`) | 673 passed, 0 failed | 675 passed, 0 failed | 675 passed, 0 failed | 677 passed, 0 failed |

The server tests include `test_completion_unified`, which checks how the server answers when the unified cache is full. Our first L01 version broke 2 of its cases; the current version passes them. The [L01 notes](L01-server-kv-full-with-drafts.md) explain why.

## L02

Patch: [0002](0002-ggml-cpu-AVX-512BW-vec_dot-for-Q4_K-Q5_K-Q6_K-in-MUL.patch). Notes: [L02](L02-avx512-kquant-expert-dots.md).

`test-backend-ops -o MUL_MAT_ID -b CPU`, the new kernels against the CPU reference loop (5bc3f57a4): stock 1514 / 1514, with L02 1526 / 1526. The 12 new cases cover Q4_K, Q5_K and Q6_K with 1, 3, 5 and 8 tokens.

Full suites:

| suite | stock 5bc3f57a4 | + L02 | stock aa16847d7 | + L01 + L02 |
|---|---|---|---|---|
| ctest | 77 / 77 | 77 / 77 | 77 / 77 | 77 / 77 |
| `test-backend-ops -b CPU`, all ops | 27,395 / 27,395 | 27,407 / 27,407 | 27,410 / 27,410 | 27,422 / 27,422 |
| server tests (`-m "not slow"`) | 673 passed, 0 failed | 673 passed, 0 failed | 675 passed, 0 failed | 677 passed, 0 failed |

At start `test-backend-ops` printed `ggml_cpu_kq512_init: MUL_MAT_ID K-quant experts on AVX-512: Q4_K on, Q5_K on, Q6_K on, width 256, prefetch 4096 bytes`, so the tests ran with the new kernels on. In our parity runs the kernels match stock's own compiled code bit for bit; see Exactness in the [L02 notes](L02-avx512-kquant-expert-dots.md#exactness).

## L03

Patch: [0003](0003-ggml-cpu-AVX-512BW-Q8_0-x-Q8_0-tiles-in-llamafile-sg.patch), on top of L02. Notes: [L03](L03-avx512-q8_0-tiles.md).

`test-backend-ops -o MUL_MAT -b CPU`: 3074 / 3074, the same as stock, on 5bc3f57a4 + L02 + L03 and on master aa16847d7 + L02 + L03. The CPU reference loop skips llamafile sgemm, so this compares L03's tiles with `vec_dot`, within the test's error tolerance. `test-backend-ops` printed `llamafile_q8sg_init: Q8_0 x Q8_0 tinyBLAS 4xN tiles on AVX-512: on, width 512, prefetch 4096 bytes`.

Full suites:

| suite | stock 5bc3f57a4 | + L02 + L03 | stock aa16847d7 | + L01 + L02 + L03 |
|---|---|---|---|---|
| ctest | 77 / 77 | 77 / 77 | 77 / 77 | 77 / 77 |
| `test-backend-ops -b CPU`, all ops | 27,395 / 27,395 | 27,407 / 27,407 | 27,410 / 27,410 | 27,422 / 27,422 |
| server tests (`-m "not slow"`) | 673 passed, 0 failed | 673 passed, 0 failed | 675 passed, 0 failed | 677 passed, 0 failed |

The full suites ran with the previous version of this patch. The current version only adds `!defined(__AVX512VNNI__) && !defined(__AVXVNNI__)` to the build guard, so VNNI builds keep the stock tiles, and changes one comment. On this CPU (no VNNI) both versions compile to the same `sgemm.cpp.o`, byte for byte (same sha256), so the suite results hold for the current version. The `MUL_MAT` run on master above used the current version.

The tiles match stock bit for bit on every row of the model's Q8_0 tensors; see the [L03 notes](L03-avx512-q8_0-tiles.md#exactness-on-5bc3f57a4).
