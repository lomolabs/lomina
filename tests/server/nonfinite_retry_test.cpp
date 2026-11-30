#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
#include "nonfinite_retry.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

int main() {
    lamina::NonfiniteRetryState legacy;
    legacy.failed();
    assert(legacy.retry_before_first(0));
    legacy.failed();
    assert(!legacy.retry_before_first(0));
    assert(legacy.failures == 2 && legacy.retries == 1);

    lamina::NonfiniteRetryState strict(false);
    strict.failed();
    assert(!strict.retry_before_first(0));
    assert(strict.failures == 1 && strict.retries == 0);

    lamina::NonfiniteRetryState partial;
    partial.failed();
    assert(!partial.retry_before_first(7));
    assert(partial.failures == 1 && partial.retries == 0);
    std::puts("PASS nonfinite retry control: default one retry, disabled zero retries, partial output no retry, failures retained");

    // LAMINA_BATCH_NAN_RECOVER=1: the pass run again after its slot's non-finite end (service_run.cpp)
    assert(lamina::nan_recover_switch("1"));
    assert(!lamina::nan_recover_switch(nullptr) && !lamina::nan_recover_switch("") && !lamina::nan_recover_switch("0") &&
           !lamina::nan_recover_switch("11") && !lamina::nan_recover_switch("true"));
    assert(lamina::NonfiniteResume::deterministic(0.0, 0));     // greedy
    assert(lamina::NonfiniteResume::deterministic(0.7, 42));    // seeded: Philox(seed, position)
    assert(!lamina::NonfiniteResume::deterministic(0.7, 0));    // the clock's seed
    const std::vector<int32_t> delivered{11, 12, 13};

    lamina::NonfiniteResume off;   // the switch unset: never runs a pass again
    assert(!off.begin(delivered, true) && off.resumes == 0 && !off.pending());

    // the run again gives back the delivered tokens: they are taken (not delivered again), then the stream goes on
    lamina::NonfiniteResume same(true);
    assert(same.begin(delivered, true) && same.resumes == 1 && same.pending());
    for (const int32_t t : delivered) assert(same.take(t));
    assert(!same.pending() && same.verified == 1 && same.mismatches == 0);
    assert(!same.begin(delivered, true) && same.resumes == 1);   // a second fault in the request: an error

    // a token that differs: the request ends with an error
    lamina::NonfiniteResume differs(true);
    assert(differs.begin(delivered, true));
    assert(differs.take(11) && !differs.take(99));
    assert(!differs.pending() && differs.verified == 0 && differs.mismatches == 1);

    // sampled without a seed: a pass that delivered tokens cannot come out the same; one that delivered none can
    lamina::NonfiniteResume sampled(true);
    assert(!sampled.begin(delivered, false) && sampled.resumes == 0);
    assert(sampled.begin({}, false) && !sampled.pending() && sampled.verified == 1);
    std::puts("PASS nonfinite resume: off by default, delivered prefix verified and skipped, mismatch and unseeded "
              "sampling end the request, one run again per request");
}
