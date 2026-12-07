# How to check the llama.cpp patches yourself

Commands for the checks in the patch notes. Paths are placeholders: `$LLAMA` is a llama.cpp checkout, `$MODEL` the first shard of Qwen4-35B-A3B UD-Q4_K_XL.

## Apply and build

```sh
cd $LLAMA
git checkout 5bc3f57a4c96b5dc1e3537404643a969db190c2e
git am /path/to/lomina/patches/llama.cpp/0001-*.patch   # L01, server only
git am /path/to/lomina/patches/llama.cpp/0002-*.patch   # L02
git am /path/to/lomina/patches/llama.cpp/0003-*.patch   # L03, needs L02
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build -j
```

L01 applies alone. L02 applies alone. L03 needs L02 under it.

Keep a stock build of the same commit with the same options next to it. Every comparison in the notes is stock against patched, same commit, same options.

## The whole suites

What we ran for each patch, on CPU-only builds of stock and patched 5bc3f57a4:

```sh
(cd tools/server/tests && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt)
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_BORINGSSL=ON
cmake --build build-cpu -j
(cd build-cpu && ctest --output-on-failure -j 12)
build-cpu/bin/test-backend-ops -b CPU
cd tools/server/tests && LLAMA_SERVER_BIN_PATH=$LLAMA/build-cpu/bin/llama-server .venv/bin/python -m pytest unit/ -m "not slow" -v
```

`-m "not slow"` is what llama.cpp's `tests.sh` runs by default. The slow tests need `SLOW_TESTS=1` and download real models of up to 8B. Run the server tests in place (in `tools/server/tests`), because they reach `models/templates/` by relative path.

Four ctest tests (test-tokenizers-ggml-vocabs, test-jinja-py, test-conversion-fp8, test-kv-cache-scales) need a Python environment with llama.cpp's requirements (`requirements/requirements-convert_hf_to_gguf.txt` plus `jinja2`, `safetensors` and `gguf-py`) on the `PATH`, and the real vocab files of `ggml-org-dev/vocabs` from Hugging Face (they are git-lfs objects). Without them they fail the same way on every build, stock included.

Any test that fails on the patched build must also fail on stock, for the same reason.

## L01: server tests

The two new tests use llama.cpp's own test models (stories15M MoE with a q4_0 draft model), downloaded by the test suite from Hugging Face. They need a `llama-server` built with HTTPS (OpenSSL, or `-DLLAMA_BUILD_BORINGSSL=ON`). We ran them on a CPU-only build (`-DGGML_CUDA=OFF`).

```sh
cd $LLAMA/tools/server/tests
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
LLAMA_SERVER_BIN_PATH=$LLAMA/build-cpu/bin/llama-server .venv/bin/python -m pytest unit/test_speculative.py -k kv_full -v
LLAMA_SERVER_BIN_PATH=$LLAMA/build-cpu/bin/llama-server .venv/bin/python -m pytest unit/test_speculative.py -v
```

Run the first command against a stock server too: the new tests should fail there.

## L02: kernel and op checks

```sh
$LLAMA/build/bin/test-backend-ops -o MUL_MAT_ID -b CPU
```

This runs the CPU backend, with the new kernels, against the CPU reference loop, which keeps the stock code. With `-b CUDA0` the CPU side is only the reference loop, so the new kernels are not tested.

Perplexity, the same on both builds:

```sh
cd $LLAMA
cat README.md docs/build.md docs/function-calling.md tools/server/README.md > /tmp/ppl.txt   # at 5bc3f57a4
$LLAMA/build/bin/llama-perplexity -m $MODEL -f /tmp/ppl.txt -c 512 -b 512 -ub 16 --chunks 8 \
  -ngl 99 --cpu-moe --no-op-offload -t 16 -fa on
```

`-ub 16` keeps each expert's token count small, so the experts take the new path. `--no-op-offload` keeps the expert matmuls on the CPU.

The speed check is a `llama-server` with the experts that do not fit in VRAM on the CPU, measured stock against patched with the builds started in turn, and the same binary with `GGML_CPU_KQ512=0` against default. Decode at 1 and 2 streams, 512 tokens, temperature 0.

## L03

```sh
$LLAMA/build/bin/test-backend-ops -o MUL_MAT -b CPU
GGML_CPU_Q8SG=0 $LLAMA/build/bin/test-backend-ops -o MUL_MAT -b CPU
```

The reference loop skips llamafile sgemm, so the first command tests L03's tiles against `vec_dot` (within the test's error tolerance, not bit for bit). L03 only acts when Q8_0 weights run on the CPU with 2 or more tokens, for example `--fit on` on a small GPU with MTP drafts.

## Bit-for-bit kernel parity

For L02 and L03 we linked the patched library next to stock's own compiled object file (`quants.c.o` or `sgemm.cpp.o`, with its symbols renamed by `objcopy --redefine-sym`) and compared every output bit for bit, on random, raw and extreme blocks, on every row of the model's 412 Q8_0 tensors (L03), and on every row of 4 of the 256 experts in each expert tensor (L02). These parity programs are not in this folder. Ask in an issue if you want them.
