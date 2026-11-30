#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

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

// LAMINA_BATCH_NAN_RECOVER=1 (opt-in, default off; docs/FLASH_BATCH.md "Recovering from a non-finite batch window"):
// a request whose batch slot ended alone with non-finite logits after it delivered tokens (the engine's isolation:
// a "nonfinite" end that is not engine_fatal) has its pass run again from that pass's prompt, when the pass can come
// out the same: temperature 0, or an explicit seed (the sampler draws Philox(seed, position)).  The tokens the pass
// already delivered must come back first, one for one; they are not delivered again, and the stream goes on from
// the next one, so the client reads the bytes it would have read without the fault.  A token that differs ends the
// request with an error; so does a pass that cannot come out the same, and a second fault in the same request.
// Without the switch nothing here runs: such a request ends with an error, as before.
inline bool nan_recover_switch(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

struct NonfiniteResume {
    static constexpr int kMax = 1;   // passes run again per request
    bool enabled = false;
    int resumes = 0;      // passes run again
    int verified = 0;     // ... whose delivered tokens all came back
    int mismatches = 0;   // ... where one did not: the request ended with an error
    std::vector<int32_t> expect;   // the delivered tokens the pass run again must produce first (not delivered again)
    size_t matched = 0;
    explicit NonfiniteResume(bool on = false) : enabled(on) {}
    /// a pass whose sampling is the same run again: greedy (temperature 0 or none), or an explicit seed
    static bool deterministic(double temperature, int64_t seed) { return !(temperature > 0.0) || seed > 0; }
    /// whether the pass that delivered `delivered` (its own tokens, every one of them) runs again; `deterministic`
    /// matters only when it delivered any
    bool begin(std::vector<int32_t> delivered, bool is_deterministic) {
        if (!enabled || resumes >= kMax || (!delivered.empty() && !is_deterministic)) return false;
        ++resumes;
        expect = std::move(delivered);
        matched = 0;
        if (expect.empty()) ++verified;
        return true;
    }
    /// still checking the pass's tokens against the delivered ones
    bool pending() const { return matched < expect.size(); }
    /// a token of the pass run again while pending(): true, it is the delivered one (not delivered again); false,
    /// it differs (the request ends with an error)
    bool take(int32_t token) {
        if (expect[matched] != token) {
            ++mismatches;
            expect.clear();
            matched = 0;
            return false;
        }
        if (++matched == expect.size()) ++verified;
        return true;
    }
};
} // namespace lamina
