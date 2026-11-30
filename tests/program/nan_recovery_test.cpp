#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
// LAMINA_BATCH_NAN_RECOVER's decisions (include/lamina/program/nan_recovery.hpp), with a mock window in place of the
// engine adapter's restore / run / check (generate.cpp ops.decode hands in the real ones).  A non-finite window is
// never continued: a transient fault (a replay finite) and a persistent one (no replay finite) both end every slot of
// the window; one common to every slot, and a second fault within the spacing, fail closed; a replay or a restore
// that fails is an error; the scheduler is told once.
#include "lamina/program/nan_recovery.hpp"
#include <cassert>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

using lamina::program::NanRecovery;
using Outcome = NanRecovery::Outcome;

namespace {
struct Window {
    std::deque<std::vector<int>> checks;   // what each replay's check finds, in order
    int restores = 0, runs = 0;
    bool restore_fails = false;
    int run_fails_at = 0;   // the run (1-based) that fails with an ordinary error; 0: none
    Outcome go(NanRecovery& r, int64_t window, int slots, std::vector<int>& bad, std::string& line) {
        return r.after_nonfinite(window, slots, bad,
            [&] { ++restores; return !restore_fails; },
            [&] { ++runs; return runs != run_fails_at; },
            [&] { assert(!checks.empty()); auto c = checks.front(); checks.pop_front(); return c; },
            line);
    }
};
bool has(const std::string& line, const char* text) { return line.find(text) != std::string::npos; }
}  // namespace

int main() {
    static_assert(NanRecovery::kReplays == 2, "the documented replay count");
    std::string line;
    {   // the bounded rule alone
        NanRecovery r;
        assert(r.allowed(0) && r.allowed(1000000));
        r.recovered(500);
        assert(!r.allowed(501) && !r.allowed(500 + NanRecovery::kSpacing - 1) && r.allowed(500 + NanRecovery::kSpacing));
    }
    {   // transient: the first replay is finite - the window still ends (a test run showed a finite replay can be wrong)
        NanRecovery r; Window w; w.checks = {{}};
        std::vector<int> bad{1};
        assert(w.go(r, 100, 3, bad, line) == Outcome::end_window);
        assert(bad == std::vector<int>{1});   // the first run's slots, for the scheduler
        assert(w.runs == 1 && w.restores == 2 && r.replays == 1 && r.transient == 1 && r.persistent == 0 && r.ended == 1);
        assert(line == "lamina batch recover: window 100 slots [1] non-finite (transient: replay 1 finite; replays "
                       "discarded): every slot of the window ends, the server runs each request again (windows ended 1 "
                       "(transient 1, persistent 0), diagnostic replays 1, failed closed 0)");
        assert(r.take_end() && !r.take_end());   // one question, one answer
        // a second fault within the spacing fails closed, without a replay; one at the spacing ends its window again
        Window w2; std::vector<int> bad2{2};
        assert(w2.go(r, 100 + NanRecovery::kSpacing - 1, 3, bad2, line) == Outcome::fail_closed);
        assert(w2.runs == 0 && r.failed_closed == 1 && has(line, "within the spacing") && !r.take_end());
        Window w3; w3.checks = {{2}, {}};
        std::vector<int> bad3{2};
        assert(w3.go(r, 100 + NanRecovery::kSpacing, 3, bad3, line) == Outcome::end_window);
        assert(w3.runs == 2 && r.transient == 2 && has(line, "replay 2 finite") && r.take_end());
    }
    {   // persistent: no replay finite - the window ends the same way
        NanRecovery r; Window w; w.checks = {{1}, {1}};
        std::vector<int> bad{1};
        assert(w.go(r, 40, 4, bad, line) == Outcome::end_window);
        assert(w.runs == 2 && w.restores == 3 && r.persistent == 1 && r.transient == 0);
        assert(has(line, "persistent: non-finite in 2 replays") && r.take_end());
    }
    {   // a one-slot window ends its slot
        NanRecovery r; Window w; w.checks = {{0}, {0}};
        std::vector<int> bad{0};
        assert(w.go(r, 10, 1, bad, line) == Outcome::end_window && r.take_end());
    }
    {   // every slot of the window: common to the window, fail closed, no replay
        NanRecovery r; Window w;
        std::vector<int> bad{0, 1, 2};
        assert(w.go(r, 5, 3, bad, line) == Outcome::fail_closed);
        assert(w.runs == 0 && r.failed_closed == 1 && !r.take_end());
        assert(has(line, "every slot [0,1,2] non-finite: failing closed"));
    }
    {   // a replay that fails for another reason, and a restore that fails: an error (fail closed with it)
        NanRecovery r; Window w; w.checks = {{1}}; w.run_fails_at = 2;
        std::vector<int> bad{1};
        assert(w.go(r, 3, 2, bad, line) == Outcome::error && line.empty() && !r.take_end());
        NanRecovery r2; Window w2; w2.restore_fails = true;
        std::vector<int> bad2{1};
        assert(w2.go(r2, 3, 2, bad2, line) == Outcome::error && w2.runs == 0 && !r2.take_end());
    }
    std::printf("PASS non-finite recovery (LAMINA_BATCH_NAN_RECOVER): a transient or persistent fault ends every slot "
                "of its window (replays discarded), never continued; common to every slot, within %lld windows, or a "
                "failed replay or restore fail closed\n", (long long) NanRecovery::kSpacing);
}
