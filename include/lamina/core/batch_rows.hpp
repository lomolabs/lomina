#pragma once
#include <cstdint>
namespace lamina::core {
inline const char* batch_rows_error(const int* slots, int n, const int64_t* pos, int count, int capacity) {
    if (!slots || !pos || n < 1 || n > capacity) return "verify: batch rows out of range";
    for (int t = 0; t < n; ++t) {
        if (slots[t] < 0 || slots[t] >= count || pos[t] < 0) return "verify: invalid slot or position";
        for (int u = 0; u < t - 1; ++u)
            if (slots[u] == slots[t] && slots[t - 1] != slots[t]) return "verify: slot rows must be contiguous";
        if (t > 0 && slots[t] == slots[t - 1] && pos[t] != pos[t - 1] + 1)
            return "verify: slot positions must be consecutive";
    }
    return nullptr;
}
} // namespace lamina::core
