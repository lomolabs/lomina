#pragma once
// LAMINA_BATCH_NANSCAN=1 (diagnostics only, default off; docs/FLASH_BATCH.md "Finding a non-finite batch row"): the
// finiteness checks the CPU pool runs on a verify window's rows, so the first non-finite value is pinned to its side of
// the window - the FFN input the GPU's mixer and router produced, or a CPU expert's output - and to its layer and row.
// Pure functions over host memory (no CUDA, no engine types): tests/core/nan_scan_test.cpp runs them anywhere.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace lamina::core {

/// The first of `n_rows` rows of `width` floats (`stride` floats apart) holding a NaN or an infinity, or -1.
inline int first_nonfinite_rows(const float* rows, int n_rows, int64_t width, int64_t stride) {
    if (rows == nullptr) return -1;
    for (int r = 0; r < n_rows; ++r) {
        const float* x = rows + (size_t) r * (size_t) stride;
        for (int64_t i = 0; i < width; ++i)
            if (!std::isfinite(x[i])) return r;
    }
    return -1;
}

/// Q8_K rows (ggml's block_q8_K: a float scale `d` first, then 256 int8 and 16 int16 sums; `block_bytes` apart,
/// `blocks` a row, rows `row_stride` bytes apart): the first row whose scale is not finite (a non-finite input makes
/// its block's scale NaN or infinite), or -1.
inline int first_nonfinite_q8k(const uint8_t* rows, int n_rows, int64_t row_stride, int64_t blocks, int64_t block_bytes) {
    if (rows == nullptr) return -1;
    for (int r = 0; r < n_rows; ++r)
        for (int64_t b = 0; b < blocks; ++b) {
            float d;
            std::memcpy(&d, rows + (size_t) r * (size_t) row_stride + (size_t) b * (size_t) block_bytes, sizeof d);
            if (!std::isfinite(d)) return r;
        }
    return -1;
}

}  // namespace lamina::core
