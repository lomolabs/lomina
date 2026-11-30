#pragma once
#include <cstdint>

namespace lamina {
// Request-level accounting survives replacement of a failed pass's timing segment by its retry.
struct NonfiniteRetryState {
    bool enabled = true;
    int failures = 0;
    int retries = 0;
    explicit NonfiniteRetryState(bool allow = true) : enabled(allow) {}
    void failed() { ++failures; }
    bool retry_before_first(int64_t generated) {
        if (!enabled || generated != 0 || retries != 0) return false;
        ++retries;
        return true;
    }
};
} // namespace lamina
