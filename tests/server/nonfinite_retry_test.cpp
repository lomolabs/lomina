#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
#include "nonfinite_retry.hpp"
#include <cassert>
#include <cstdio>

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
}
