#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
// LAMINA_BATCH_NAN_RECOVER's bounded rule (include/lamina/program/nan_recovery.hpp): the first non-finite window may
// be recovered; another one within kSpacing windows of the last recovery fails closed; one kSpacing or more windows
// later is recovered again.  The engine adapter (generate.cpp) asks `allowed` before its replays and calls
// `recovered` after them (both a finite replay and an isolation count as the recovery).
#include "lamina/program/nan_recovery.hpp"
#include <cassert>
#include <cstdio>

int main() {
    using lamina::program::NanRecovery;
    static_assert(NanRecovery::kReplays == 2, "the documented replay count");
    NanRecovery r;
    assert(r.allowed(0) && r.allowed(1000000));   // nothing recovered yet
    r.recovered(500);
    assert(!r.allowed(500) && !r.allowed(501) && !r.allowed(500 + NanRecovery::kSpacing - 1));
    assert(r.allowed(500 + NanRecovery::kSpacing) && r.allowed(500 + 10 * NanRecovery::kSpacing));
    r.recovered(500 + NanRecovery::kSpacing);
    assert(!r.allowed(500 + NanRecovery::kSpacing + 1));
    r.replays = 3; r.replayed_ok = 1; r.isolations = 1; r.failed_closed = 0;
    assert(r.counts() == "replays 3 (1 finite), isolations 1, failed closed 0");
    std::printf("PASS non-finite recovery rule: %d replays, a second fault within %lld windows fails closed\n",
                NanRecovery::kReplays, (long long) NanRecovery::kSpacing);
}
