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

    // the server's seed for a pass that samples without one (NonfiniteResume::pass_seed)
    int64_t tick = 1000;
    const auto clock = [&] { return tick++; };
    lamina::NonfiniteResume quiet;   // the switch off: never a seed, the request goes as it is
    assert(!quiet.pass_seed(0.7, 0, false, clock) && quiet.seeded == 0 && tick == 1000);
    lamina::NonfiniteResume seeds(true);
    assert(!seeds.pass_seed(0.0, 0, false, clock));      // greedy: none needed
    assert(!seeds.pass_seed(0.7, 42, false, clock));     // its own seed: sent as it is
    assert(!seeds.pass_seed(0.7, 42, true, clock) && tick == 1000);
    const auto first = seeds.pass_seed(0.7, 0, false, clock);   // sampled, unseeded: the clock's
    assert(first && *first == 1000 && seeds.seeded == 1);
    const auto again = seeds.pass_seed(0.7, 0, true, clock);    // the pass run again: the same seed
    assert(again && *again == 1000 && seeds.seeded == 1);
    const auto next = seeds.pass_seed(0.7, -1, false, clock);   // the next pass (a seed <= 0 is none): a new one
    assert(next && *next == 1001 && seeds.seeded == 2);
    assert(lamina::NonfiniteResume::deterministic(0.7, *next));   // so it can run again
    assert(!seeds.pass_seed(0.0, 0, true, clock));       // greedy again: none, and none kept
    const auto fresh = seeds.pass_seed(0.7, 0, true, clock);    // a run again with nothing kept takes a new one
    assert(fresh && *fresh == 1002);
    lamina::NonfiniteResume zero(true);   // the clock's 0 (no seed to the engine) becomes 1
    assert(*zero.pass_seed(1.0, 0, false, [] { return (int64_t) 0; }) == 1);
    assert(lamina::NonfiniteResume::clock_seed() > 0);
    // the budget is per request: each request's run_inner has its own NonfiniteResume
    for (int request = 0; request < 2; ++request) {
        lamina::NonfiniteResume per_request(true);
        assert(per_request.begin(delivered, true) && per_request.resumes == 1);
        for (const int32_t t : delivered) assert(per_request.take(t));
        assert(per_request.verified == 1 && !per_request.begin(delivered, true));
    }
    std::puts("PASS nonfinite resume seeds: none when off, greedy or seeded; the clock's for an unseeded sampled pass, "
              "kept for its run again, new for the next pass");
}
