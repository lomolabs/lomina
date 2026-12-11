# How to check the Strata patch yourself

Commands for the checks in the [S01 notes](S01-avx512bw-kquant-expert-rows.md). `$STRATA` is a Strata checkout, `$PACK` a prepared model's pack folder (Strata's `setup.py` makes it), `$TRUNK` the GGUF file that pack's `native_experts.txt` points into.

## Apply and build

```sh
cd $STRATA
git checkout 3c18849d1ec6a9d737c05a691b0f339f502da6e5
git am /path/to/lomina/patches/strata/0001-*.patch
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --target strata
```

Keep a stock build of the same commit with the same options next to it. Every comparison in the notes is stock against patched, or the patched binary with `STRATA_KQBW` unset against `STRATA_KQBW=1`.

## Strata's suites

The CPU suite, on stock and on patched:

```sh
cd $STRATA/engine
cmake --preset cpu-check-native -B ../cpu-native
cmake --build ../cpu-native -j
ctest --test-dir ../cpu-native --output-on-failure -j 8 --timeout 300
```

The whole check, from the repository root, with Strata's terminal requirements and `pytest` installed:

```sh
cd $STRATA && STRATA_MTP_MAX_MIN=0 python3 tools/check --json check.json --jobs 12
```

Any step that fails on the patched tree must also fail on stock, for the same reason. `STRATA_MTP_MAX_MIN=0` keeps a download watchdog that `test_mtp_fetch.py` leaves running from ending py-tools early on a slow machine; [TEST-RESULTS.md](TEST-RESULTS.md#py-tools-and-strata_mtp_max_min0) explains it.

## Exactness

```sh
$STRATA/cpu-native/kqbw_parity          # the new ctest: random blocks, both widths, with and without prefetch
```

Real weights, S01 off against on. The tool reads the model's expert blobs with this build's geometry, so build it in the `q4_lite` engine build from Apply, not in `cpu-native` (that preset uses another geometry, and the tool stops with a message if they don't match):

```sh
cmake --build $STRATA/build --target kqbw_realparity
B=$STRATA/build/kqbw_realparity
$B --layers $PACK/native_experts.txt --gguf $TRUNK --out off.bin > off.txt
STRATA_KQBW=1 $B --layers $PACK/native_experts.txt --gguf $TRUNK --out on.bin > on.txt
STRATA_KQBW=1 STRATA_KQBW_WIDTH=256 $B --layers $PACK/native_experts.txt --gguf $TRUNK --out on256.bin > on256.txt
cmp off.bin on.bin && cmp off.bin on256.bin && echo identical
```

With `STRATA_KQBW=1` the tool's stderr has the `CPU K-quant expert rows: AVX-512BW` line, so you know the new rows ran. The `.txt` files hash every call, so `diff off.txt on.txt` shows where two runs differ, if they do.

## Speed

The kernels alone, one thread, weights streamed from memory:

```sh
$STRATA/cpu-native/kqbw_parity --bench
```

In the engine: start the server with `STRATA_KQBW` unset and with `STRATA_KQBW=1`, in turn (A B B A), each a fresh start, and compare decode at 1 and 2 streams. The `decode expert cache hit rate` line after each request shows how much of the expert work stayed on the GPU; the rest ran on the CPU. At 2 streams the engine's `strata batch:` lines show how much of each window is CPU experts. To see the CPU-bound case on a big GPU, add `--expert-cache 1 --pcie-frac 0` to the engine line: one expert slot in VRAM and no expert read over PCIe, so 99.9% of the expert work runs on the CPU. `--expert-cache 0` does not do this: with an expert profile, which setup writes, it means automatic.
