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
///
/// LAMINA_BATCH_SPLIT_MULTI (`multi`, with `on`): a window of three or four slots' runs also splits into two token
/// groups, cut at the run boundary that balances the two groups' rows (|rows A - rows B| smallest; a tie goes to the
/// earlier boundary).  Each group is then several whole slot runs: every stateful operation already walks a group run
/// by run (Verifier::run's `groups`), the slots still share no state, and the window keeps two groups, so the lanes,
/// doorbell words and scratch are the two-group ones.  With `multi` off the result is exactly the four-argument form's.
inline int batch_split_groups(const int* slots, int n, bool on, bool multi, int* cut) {
    int runs = n > 0 ? 1 : 0, at = n, best = n;
    for (int t = 1; t < n; ++t)
        if (slots[t] != slots[t - 1]) {
            ++runs;
            at = t;
            const int d = 2 * t - n < 0 ? n - 2 * t : 2 * t - n, db = 2 * best - n < 0 ? n - 2 * best : 2 * best - n;
            if (best == n || d < db) best = t;
        }
    int groups = on && runs == 2 ? 2 : 1;
    if (on && multi && runs >= 3) { groups = 2; at = best; }
    if (cut) *cut = groups == 2 ? at : n;
    return groups;
}
inline int batch_split_groups(const int* slots, int n, bool on, int* cut) {
    return batch_split_groups(slots, n, on, false, cut);
}
/// LAMINA_BATCH_CONCURRENT: whether a window's two token groups run concurrently on the GPU, each on streams and
/// scratch of its own (docs/CONCURRENCY.md).  Only a batch window split at its slot boundary, with the switch on: the
/// halves of one sequence (--spec-split, not a batch window) depend on each other and stay on one stream.
inline bool batch_concurrent_groups(bool batch_mode, int groups, bool on) { return on && batch_mode && groups == 2; }
/// LAMINA_BATCH_CONCURRENT_MIN_ROWS=R (opt-in, 2..8; unset or 1: every split window, as before): whether every slot run
/// of a window's `slots` holds at least `min_rows` rows.  A window with a shorter run records both groups on one lane,
/// as without LAMINA_BATCH_CONCURRENT: the non-finite fault in docs/CONCURRENCY.md came only from concurrent windows with
/// one-row slot runs.  Decided by the layout alone, which is the window graph's key, so it is the same every time.
inline bool batch_runs_at_least(const int* slots, int n, int min_rows) {
    if (min_rows <= 1) return true;
    for (int t = 0; t < n;) {
        const int a = t++;
        while (t < n && slots[t] == slots[a]) ++t;
        if (t - a < min_rows) return false;
    }
    return true;
}
/// The doorbell word that ring k of a window of `groups` token groups is rung on.  Ring k is layer k / groups, token
/// group k % groups: that group's router writes k + 1 there, and the host, which serves the rings in order
/// k = 0, 1, ..., waits until the word holds at least that.  One word, unless the two groups run concurrently
/// (`concurrent`, batch_concurrent_groups): then each group's routers ring a word of their own (A 0, B 1).  B's router
/// of a layer can ring before A's, and A's of the next layer before B's of this one, so on a shared word the host could
/// take a group's ring from the other group's and serve rows that were never written.  Each word only grows.
inline int batch_ring_word(int64_t k, int groups, bool concurrent) {
    return concurrent && groups == 2 ? (int) (k % 2) : 0;
}
/// --expert-math exact: where token group `grp` (rows [tb, tb + n)) puts the activation rows its GPU experts read,
/// `row` bytes a row in the layer's format (Q8_K: n_embd / 256 * 292, Q8_0: n_embd / 32 * 34): bytes [first, last) of
/// lane `lane`'s buffer.  One buffer (the window's, lane 0) while both groups run on one stream, in order.  With the
/// groups on two lanes (`concurrent`), group B's rows go to B's own buffer (lane 1): the lanes run different layers at
/// once (A's layer l + 1 beside B's layer l), and tb * row follows each layer's format, so in one buffer A's rows of a
/// Q8_K layer (to cut * 2920 bytes at n_embd 2560) would cover the head of B's first row of a Q8_0 layer (from
/// cut * 2720) while B's experts still read it.
struct BatchExactRows { int lane; int64_t first, last; };
inline BatchExactRows batch_exact_rows(int grp, int tb, int n, int64_t row, bool concurrent) {
    return {concurrent && grp == 1 ? 1 : 0, (int64_t) tb * row, (int64_t) (tb + n) * row};
}
} // namespace lamina::core
