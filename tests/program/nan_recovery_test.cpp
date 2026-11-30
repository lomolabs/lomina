#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
// LAMINA_BATCH_NAN_RECOVER's decisions (include/lamina/program/nan_recovery.hpp), with a mock window in place of the
// engine adapter's restore / run / check (generate.cpp ops.decode hands in the real ones): a transient fault cleared
// by the first or the second replay, a persistent one isolated, one common to every slot, a second fault within the
// spacing, a fault in the window again without the isolated slots, a replay or a restore that fails, and the
// scheduler's one question.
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
    {   // transient: the first replay is finite
        NanRecovery r; Window w; w.checks = {{}};
        std::vector<int> bad{1};
        assert(w.go(r, 100, 4, bad, line) == Outcome::finite);
        assert(bad.empty() && w.restores == 1 && w.runs == 1 && r.replays == 1 && r.replayed_ok == 1);
        assert(line == "lamina batch recover: window 100 slots [1] non-finite; replay 1 finite: the window goes on "
                       "(replays 1 (1 finite), isolations 0, failed closed 0)");
        assert(!r.take_isolation());
        r.finite_window();
        // a second fault within the spacing fails closed; one at the spacing is recovered again
        Window w2; std::vector<int> bad2{2};
        assert(w2.go(r, 100 + NanRecovery::kSpacing - 1, 4, bad2, line) == Outcome::fail_closed);
        assert(w2.restores == 0 && w2.runs == 0 && r.failed_closed == 1 && has(line, "within the spacing"));
        Window w3; w3.checks = {{}}; std::vector<int> bad3{2};
        assert(w3.go(r, 100 + NanRecovery::kSpacing, 4, bad3, line) == Outcome::finite);
    }
    {   // transient: the second replay is finite
        NanRecovery r; Window w; w.checks = {{1}, {}};
        std::vector<int> bad{1};
        assert(w.go(r, 7, 3, bad, line) == Outcome::finite);
        assert(w.restores == 2 && w.runs == 2 && r.replays == 2 && r.replayed_ok == 1 && has(line, "replay 2 finite"));
    }
    {   // persistent in one slot: isolated, the other slots' state put back, asked once, then the window again
        NanRecovery r; Window w; w.checks = {{1}, {1}};
        std::vector<int> bad{1};
        assert(w.go(r, 40, 4, bad, line) == Outcome::isolate);
        assert(bad == std::vector<int>{1} && w.restores == 3 && w.runs == 2 && r.isolations == 1);
        assert(has(line, "still non-finite after 2 replays: ending those slots alone"));
        assert(r.take_isolation() && !r.take_isolation());   // one question, one answer
        // the window again (41) non-finite too: fail closed, no replay
        Window again; std::vector<int> bad2{2};
        assert(again.go(r, 41, 3, bad2, line) == Outcome::fail_closed);
        assert(again.runs == 0 && has(line, "again in the window without the isolated slots"));
    }
    {   // the window again finite: the next fault is judged by the spacing alone
        NanRecovery r; Window w; w.checks = {{0}, {0}};
        std::vector<int> bad{0};
        assert(w.go(r, 10, 1, bad, line) == Outcome::isolate);   // a one-slot window isolates its slot
        assert(r.take_isolation());
        r.finite_window();
        Window later; later.checks = {{}}; std::vector<int> bad2{3};
        assert(later.go(r, 10 + NanRecovery::kSpacing, 4, bad2, line) == Outcome::finite);
    }
    {   // an isolation whose window again never ran (no slot left): a later fault is not "again"
        NanRecovery r; Window w; w.checks = {{0}, {0}};
        std::vector<int> bad{0};
        assert(w.go(r, 10, 1, bad, line) == Outcome::isolate && r.take_isolation());
        Window next; std::vector<int> bad2{1};
        assert(next.go(r, 15, 2, bad2, line) == Outcome::fail_closed && has(line, "within the spacing"));
        assert(!r.nested);
    }
    {   // every slot of the window, through both replays: common to the window, fail closed
        NanRecovery r; Window w; w.checks = {{0, 1, 2, 3}, {0, 1, 2, 3}};
        std::vector<int> bad{0, 1, 2, 3};
        assert(w.go(r, 5, 4, bad, line) == Outcome::fail_closed);
        assert(w.restores == 2 && r.isolations == 0 && r.failed_closed == 1 && !r.take_isolation());
        assert(has(line, "every slot [0,1,2,3] still non-finite after 2 replays: failing closed"));
    }
    {   // a replay that fails for another reason, and a restore that fails: an error (fail closed with it)
        NanRecovery r; Window w; w.checks = {{1}}; w.run_fails_at = 2;
        std::vector<int> bad{1};
        assert(w.go(r, 3, 2, bad, line) == Outcome::error && line.empty() && !r.take_isolation());
        NanRecovery r2; Window w2; w2.restore_fails = true;
        std::vector<int> bad2{1};
        assert(w2.go(r2, 3, 2, bad2, line) == Outcome::error && w2.runs == 0);
    }
    std::printf("PASS non-finite recovery (LAMINA_BATCH_NAN_RECOVER): transient cleared by replay 1 or 2, persistent "
                "isolated once, common to every slot, within %lld windows, the window again and a failed replay or "
                "restore fail closed\n", (long long) NanRecovery::kSpacing);
}
