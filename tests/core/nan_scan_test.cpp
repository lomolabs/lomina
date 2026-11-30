// tests/core/nan_scan_test.cpp - LAMINA_BATCH_NANSCAN's finiteness checks (core/nan_scan.hpp), CPU only: float rows with
// a stride, and Q8_K rows whose block scales carry a non-finite input.
#include "lamina/core/nan_scan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using lamina::core::first_nonfinite_q8k;
using lamina::core::first_nonfinite_rows;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    std::printf("nan_scan_test\n");
    const int64_t W = 2560, S = 2560 + 16;
    std::vector<float> rows((size_t) (4 * S), 1.0f);
    check(first_nonfinite_rows(rows.data(), 4, W, S) == -1, "finite rows: none");
    rows[(size_t) (2 * S + W - 1)] = std::numeric_limits<float>::quiet_NaN();
    check(first_nonfinite_rows(rows.data(), 4, W, S) == 2, "a NaN in the last element of row 2");
    rows[(size_t) (2 * S + W - 1)] = 1.0f;
    rows[(size_t) (1 * S + W)] = std::numeric_limits<float>::infinity();   // in the padding: not a row element
    check(first_nonfinite_rows(rows.data(), 4, W, S) == -1, "padding between rows is not read");
    rows[(size_t) (3 * S)] = -std::numeric_limits<float>::infinity();
    check(first_nonfinite_rows(rows.data(), 4, W, S) == 3, "an infinity in row 3");
    check(first_nonfinite_rows(nullptr, 4, W, S) == -1, "no rows");

    // Q8_K: 10 blocks of 292 bytes a row (2560 values), rows 2928 bytes apart (16-byte rounded)
    const int64_t blocks = 10, bb = 292, rs = (blocks * bb + 15) & ~15ll;
    std::vector<uint8_t> q((size_t) (3 * rs), 0);
    for (int r = 0; r < 3; ++r)
        for (int64_t b = 0; b < blocks; ++b) {
            const float d = 0.01f * (float) (b + 1);
            std::memcpy(q.data() + r * rs + b * bb, &d, sizeof d);
            std::memset(q.data() + r * rs + b * bb + 4, 0x7f, 256);   // int8 payload: never read as a float
        }
    check(first_nonfinite_q8k(q.data(), 3, rs, blocks, bb) == -1, "finite Q8_K scales: none");
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(q.data() + 1 * rs + 9 * bb, &nan, sizeof nan);
    check(first_nonfinite_q8k(q.data(), 3, rs, blocks, bb) == 1, "a NaN scale in row 1's last block");
    std::printf("nan_scan_test: %s\n", g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
