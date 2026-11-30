#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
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
// out the same: temperature 0, an explicit seed, or the server's seed for the pass (below; the sampler draws
// Philox(seed, position)).  The tokens the pass
// already delivered must come back first, one for one; they are not delivered again, and the stream goes on from
// the next one, so the client reads the bytes it would have read without the fault.  A token that differs ends the
// request with an error; so does a pass that cannot come out the same, and a second fault in the same request.
// Without the switch nothing here runs: such a request ends with an error, as before.
//
// A pass that samples without a seed of its own gets one from the server (pass_seed): the value the engine would
// otherwise take for it when it reads the request (flash_batch.hpp FlashBatchServe::request, and generate.cpp's
// --serve loop: steady_clock's count when the seed is 0), now taken by the server at the pass's start and sent in
// its keys.  The engine draws Philox(that seed, position) either way, so the sampling is the same; the server keeps
// the seed, and the pass run again draws the same numbers.  A new one for every pass, as the engine took a new one
// for every request line.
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
    int seeded = 0;       // passes the server gave a seed (sampled, no seed of their own)
    std::optional<int64_t> seed_;   // the last pass's server seed, for its run again
    /// a pass whose sampling is the same run again: greedy (temperature 0 or none), or an explicit seed
    static bool deterministic(double temperature, int64_t seed) { return !(temperature > 0.0) || seed > 0; }
    /// the engine's own source for an unseeded request's seed: steady_clock's count (never 0, which means "none")
    static int64_t clock_seed() {
        const int64_t s = (int64_t) std::chrono::steady_clock::now().time_since_epoch().count();
        return s > 0 ? s : 1;
    }
    /// The seed a pass sends: none when the switch is off, the pass is greedy, or the request has a seed of its own
    /// (`own` > 0, which the engine is sent as it is); else a new one from `clock`, or, for the pass run again
    /// (`rerun`), the one its failed run had.
    std::optional<int64_t> pass_seed(double temperature, int64_t own, bool rerun,
                                     const std::function<int64_t()>& clock = clock_seed) {
        if (!enabled || !(temperature > 0.0) || own > 0) {
            seed_.reset();
            return std::nullopt;
        }
        if (!rerun || !seed_) {
            const int64_t s = clock();
            seed_ = s > 0 ? s : 1;
            ++seeded;
        }
        return seed_;
    }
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
