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
/// LAMINA_BATCH_SPLIT: a batch window whose rows are exactly two slots' contiguous runs splits into two token groups
/// at the slot boundary (`*cut`: the second run's first row); any other window stays one group.  The two slots share
/// no state, so the CPU can take one slot's experts while the GPU runs the other slot's mixer and router.
inline int batch_split_groups(const int* slots, int n, bool on, int* cut) {
    int runs = n > 0 ? 1 : 0, at = n;
    for (int t = 1; t < n; ++t)
        if (slots[t] != slots[t - 1]) { ++runs; at = t; }
    const int groups = on && runs == 2 ? 2 : 1;
    if (cut) *cut = groups == 2 ? at : n;
    return groups;
}
} // namespace lamina::core
