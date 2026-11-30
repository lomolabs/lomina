#pragma once
// LAMINA_BATCH_NAN_RECOVER=1 (opt-in, default off; docs/FLASH_BATCH.md "Recovering from a non-finite batch window"):
// the bounded rule for how often the batch engine recovers from non-finite logits instead of failing closed.  Pure
// bookkeeping (no CUDA), shared by the engine adapter (generate.cpp: the window replays) and the scheduler's tests
// (FlashBatchServe isolates the slots a replay did not clear).
#include <cstdint>
#include <string>

namespace lamina::program {

struct NanRecovery {
    /// replays of one window before its non-finite slots are isolated
    static constexpr int kReplays = 2;
    /// windows between two recoveries: a non-finite window this soon after the last recovery fails closed, as without
    /// the switch (a fault that comes back is not transient)
    static constexpr int64_t kSpacing = 256;
    int64_t last = -1;   // the window of the last recovery (-1: none yet)
    int64_t replays = 0, replayed_ok = 0, isolations = 0, failed_closed = 0;
    /// whether the non-finite window `window` may be recovered
    bool allowed(int64_t window) const { return last < 0 || window - last >= kSpacing; }
    void recovered(int64_t window) { last = window; }
    std::string counts() const {
        return "replays " + std::to_string(replays) + " (" + std::to_string(replayed_ok) + " finite), isolations " +
               std::to_string(isolations) + ", failed closed " + std::to_string(failed_closed);
    }
};

}  // namespace lamina::program
