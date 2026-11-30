#pragma once
// LAMINA_BATCH_NAN_RECOVER=1 (opt-in, default off; docs/FLASH_BATCH.md "Recovering from a non-finite batch window"):
// what the batch engine does with a window whose logits are non-finite instead of failing closed, and the bounded rule
// for how often.  No CUDA: the engine adapter (generate.cpp, ops.decode) hands in the window's restore, run and check
// as callbacks, so the decisions are tested on the CPU (tests/program/nan_recovery_test.cpp); the scheduler
// (FlashBatchServe::isolate) ends the window's slots.
//
// A window is never continued from a replay.  A test run showed a real fault whose second replay came out
// finite and whose stream then ended with another hash: a finite replay can be wrong.  So every slot of a non-finite
// window ends ("nonfinite", not engine_fatal) and the server runs each request again from its prompt, its delivered
// tokens checked one for one (the path that came out exact).  The replays remain as a diagnostic only (a transient or a
// persistent fault, in the log); nothing they compute is kept.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina::program {

struct NanRecovery {
    /// diagnostic replays of one non-finite window (their results are discarded)
    static constexpr int kReplays = 2;
    /// windows between two recoveries: a non-finite window this soon after the last recovery fails closed, as without
    /// the switch (a fault that comes back is not transient)
    static constexpr int64_t kSpacing = 256;
    int64_t last = -1;   // the window of the last recovery (-1: none yet)
    int64_t replays = 0, transient = 0, persistent = 0, ended = 0, failed_closed = 0;
    bool end_pending = false;   // the scheduler's one question (FlashBatchOps::nonfinite_recoverable), answered

    /// whether the non-finite window `window` may be recovered
    bool allowed(int64_t window) const { return last < 0 || window - last >= kSpacing; }
    void recovered(int64_t window) { last = window; }
    std::string counts() const {
        return "windows ended " + std::to_string(ended) + " (transient " + std::to_string(transient) + ", persistent " +
               std::to_string(persistent) + "), diagnostic replays " + std::to_string(replays) + ", failed closed " +
               std::to_string(failed_closed);
    }

    enum class Outcome {
        end_window,    // every slot of the window ends; the server runs each request again from its prompt
        fail_closed,   // as without the switch
        error,         // a restore or a diagnostic replay failed for another reason (its own error): fail closed with it
    };
    /// A window (number `window`, `window_slots` distinct slots) whose first run left the slots `bad` non-finite.
    /// restore(): its slots' in-place state back as before it; run(): the same window again (false: an ordinary
    /// error); check(): the slots non-finite after that run.  `bad` stays the first run's; `line` is the one stderr
    /// line (empty for an error, whose own message the callbacks set).
    Outcome after_nonfinite(int64_t window, int window_slots, std::vector<int>& bad,
                            const std::function<bool()>& restore, const std::function<bool()>& run,
                            const std::function<std::vector<int>()>& check, std::string& line) {
        line.clear();
        const std::string head = "lamina batch recover: window " + std::to_string(window) + " slots [" + list(bad) + "]";
        if (!allowed(window)) {
            ++failed_closed;
            line = head + " non-finite within the spacing of the last recovery: failing closed (" + counts() + ")";
            return Outcome::fail_closed;
        }
        recovered(window);
        if (window_slots >= 2 && (int) bad.size() >= window_slots) {
            // every slot of the window: a fault common to the window, not one slot's
            ++failed_closed;
            line = "lamina batch recover: window " + std::to_string(window) + ": every slot [" + list(bad) +
                   "] non-finite: failing closed (" + counts() + ")";
            return Outcome::fail_closed;
        }
        // diagnostic only: the window again from the state it started from, to tell a transient fault from a
        // persistent one; whatever a replay computes is dropped (its slots end below either way)
        int finite_at = 0;
        for (int attempt = 1; attempt <= kReplays && finite_at == 0; ++attempt) {
            if (!restore() || !run()) return Outcome::error;
            ++replays;
            if (check().empty()) finite_at = attempt;
        }
        if (!restore()) return Outcome::error;   // (the slots end; their state is put back all the same)
        ++(finite_at ? transient : persistent);
        ++ended;
        end_pending = true;
        line = head + " non-finite (" +
               (finite_at ? "transient: replay " + std::to_string(finite_at) + " finite"
                          : "persistent: non-finite in " + std::to_string(kReplays) + " replays") +
               "; replays discarded): every slot of the window ends, the server runs each request again (" + counts() +
               ")";
        return Outcome::end_window;
    }
    /// FlashBatchOps::nonfinite_recoverable: true once after an end_window
    bool take_end() {
        const bool r = end_pending;
        end_pending = false;
        return r;
    }
    static std::string list(const std::vector<int>& v) {
        std::string t;
        for (size_t i = 0; i < v.size(); ++i) t += (i ? "," : "") + std::to_string(v[i]);
        return t;
    }
};

}  // namespace lamina::program
