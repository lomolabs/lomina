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
/// LAMINA_BATCH_CONCURRENT: whether a window's two token groups run concurrently on the GPU, each on streams and
/// scratch of its own (docs/CONCURRENCY.md).  Only a batch window split at its slot boundary, with the switch on: the
/// halves of one sequence (--spec-split, not a batch window) depend on each other and stay on one stream.
inline bool batch_concurrent_groups(bool batch_mode, int groups, bool on) { return on && batch_mode && groups == 2; }
/// The doorbell word that ring k of a window of `groups` token groups is rung on.  Ring k is layer k / groups, token
/// group k % groups: that group's router writes k + 1 there, and the host, which serves the rings in order
/// k = 0, 1, ..., waits until the word holds at least that.  One word, unless the two groups run concurrently
/// (`concurrent`, batch_concurrent_groups): then each group's routers ring a word of their own (A 0, B 1).  B's router
/// of a layer can ring before A's, and A's of the next layer before B's of this one, so on a shared word the host could
/// take a group's ring from the other group's and serve rows that were never written.  Each word only grows.
inline int batch_ring_word(int64_t k, int groups, bool concurrent) {
    return concurrent && groups == 2 ? (int) (k % 2) : 0;
}
} // namespace lamina::core
