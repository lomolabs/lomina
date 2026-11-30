#pragma once
// LAMINA_BATCH_NAN_RECOVER=1 (opt-in, default off; docs/FLASH_BATCH.md "Recovering from a non-finite batch window"):
// what the batch engine does with a window whose logits are non-finite instead of failing closed, and the bounded rule
// for how often.  No CUDA: the engine adapter (generate.cpp, ops.decode) hands in the window's restore, run and check
// as callbacks, so the decisions are tested on the CPU (tests/program/nan_recovery_test.cpp); the scheduler
// (FlashBatchServe::isolate) ends the slots an isolation names.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina::program {

struct NanRecovery {
    /// replays of one window before its non-finite slots are isolated
    static constexpr int kReplays = 2;
    /// windows between two recoveries: a non-finite window this soon after the last recovery fails closed, as without
    /// the switch (a fault that comes back is not transient)
    static constexpr int64_t kSpacing = 256;
    int64_t last = -1;   // the window of the last recovery (-1: none yet)
    int64_t replays = 0, replayed_ok = 0, isolations = 0, failed_closed = 0;
    bool nested = false;            // the window again without the isolated slots is next: no recovery for it
    bool isolate_pending = false;   // the scheduler's one question (FlashBatchOps::nonfinite_recoverable), answered

    /// whether the non-finite window `window` may be recovered
    bool allowed(int64_t window) const { return last < 0 || window - last >= kSpacing; }
    void recovered(int64_t window) { last = window; }
    std::string counts() const {
        return "replays " + std::to_string(replays) + " (" + std::to_string(replayed_ok) + " finite), isolations " +
               std::to_string(isolations) + ", failed closed " + std::to_string(failed_closed);
    }

    enum class Outcome {
        finite,        // a replay was finite: the window goes on (commit as usual)
        isolate,       // still non-finite: `bad` end alone, the window runs again without them (state put back)
        fail_closed,   // as without the switch
        error,         // a restore or a replay failed for another reason (its own error): fail closed with it
    };
    /// A window (number `window`, `window_slots` distinct slots) whose first run left the slots `bad` non-finite.
    /// restore(): its slots' state back as before it; run(): the same window again (false: an ordinary error);
    /// check(): the slots non-finite after the last run.  `bad` ends as the last check left it; `line` is the one
    /// stderr line (empty for an error, whose own message the callbacks set).
    Outcome after_nonfinite(int64_t window, int window_slots, std::vector<int>& bad,
                            const std::function<bool()>& restore, const std::function<bool()>& run,
                            const std::function<std::vector<int>()>& check, std::string& line) {
        line.clear();
        const std::string head = "lamina batch recover: window " + std::to_string(window) + " slots [" + list(bad) + "]";
        // (the window after an isolation is the one without its slots; with none left it never ran)
        const bool again = nested && window == last + 1;
        nested = false;
        if (again || !allowed(window)) {
            ++failed_closed;
            line = head + " non-finite " +
                   (again ? "again in the window without the isolated slots" : "within the spacing of the last recovery") +
                   ": failing closed (" + counts() + ")";
            return Outcome::fail_closed;
        }
        recovered(window);
        for (int attempt = 1; attempt <= kReplays; ++attempt) {
            if (!restore() || !run()) return Outcome::error;
            ++replays;
            bad = check();
            if (bad.empty()) {
                ++replayed_ok;
                line = head + " non-finite; replay " + std::to_string(attempt) + " finite: the window goes on (" +
                       counts() + ")";
                return Outcome::finite;
            }
        }
        if (window_slots >= 2 && (int) bad.size() >= window_slots) {
            // every slot of the window: a fault common to the window, not one slot's
            ++failed_closed;
            line = "lamina batch recover: window " + std::to_string(window) + ": every slot [" + list(bad) +
                   "] still non-finite after " + std::to_string(kReplays) + " replays: failing closed (" + counts() + ")";
            return Outcome::fail_closed;
        }
        if (!restore()) return Outcome::error;   // the other slots as before the window
        ++isolations;
        nested = isolate_pending = true;
        line = "lamina batch recover: window " + std::to_string(window) + " slots [" + list(bad) + "] still non-finite after " +
               std::to_string(kReplays) + " replays: ending those slots alone (" + counts() + ")";
        return Outcome::isolate;
    }
    /// a finite window: an isolation, if one was pending, is over
    void finite_window() { nested = false; }
    /// FlashBatchOps::nonfinite_recoverable: true once after an isolation
    bool take_isolation() {
        const bool r = isolate_pending;
        isolate_pending = false;
        return r;
    }
    static std::string list(const std::vector<int>& v) {
        std::string t;
        for (size_t i = 0; i < v.size(); ++i) t += (i ? "," : "") + std::to_string(v[i]);
        return t;
    }
};

}  // namespace lamina::program
