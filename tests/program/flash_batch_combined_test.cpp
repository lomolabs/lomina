#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
// LAMINA_PREFILL_YIELD_MS together with LAMINA_BATCH_STATS.  The real scheduler (FlashBatchServe)
// with fake model operations that keep the batch adapter's statistics protocol (generate.cpp): ops.prefill marks prompt
// work (BatchGapClock::prompt), ops.decode files the gap before a window (gap_ms) and ends it (ended), and the yield
// adapter marks prompt work again after a window inside a chunk.  Checked: a counted decode gap never spans prompt work,
// with windows inside chunks; without the adapter's mark (the bug this integration fixes) such gaps would be counted;
// decode gaps outside prompt reads are still counted.  No CUDA: the GPU side is the build's and the GPU run's.
#include "lamina/core/batch_stats.hpp"
#include "lamina/program/flash_batch.hpp"
#include <cassert>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
using namespace lamina::program;

namespace {

struct Out {
    int rc = -1, counted = 0, wrong = 0, yields = 0;
    int64_t bucket_gaps = 0;
};

Out run(bool yield_on, bool mark_after_yield, int windows = 1) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended = false; size_t pushed = 0, reads = 0;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); ++pushed; cv.notify_all(); }
        void settle() { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return reads > pushed; }); }
    } c;
    Out out;
    ServeIo io; io.in_process = true;
    io.read_line = [&](std::string& s) {
        std::unique_lock<std::mutex> l(c.m); ++c.reads; c.cv.notify_all();
        c.cv.wait(l, [&] { return c.ended || !c.input.empty(); });
        if (c.input.empty()) return false;
        s = std::move(c.input.front()); c.input.pop_front(); return true;
    };
    io.end_input = [&] { std::lock_guard<std::mutex> l(c.m); c.ended = true; c.cv.notify_all(); };
    int dones = 0;
    io.write = [&](std::string_view s) {
        if (s.rfind("INFO batch_slots", 0) == 0) c.settle();
        if (s.rfind("BDONE ", 0) == 0 && ++dones == 4) c.push("QUIT");
    };
    set_serve_io(io);
    lamina::core::BatchStats stats;
    lamina::core::BatchGapClock gap;
    bool prompt_ran = false;   // prompt work since the last window ended (what the gap must not hold)
    auto work = [&] {          // a stretch of a prompt chunk's GPU work
        prompt_ran = true;
        std::this_thread::sleep_for(std::chrono::microseconds(300));
    };
    std::array<std::vector<int32_t>, 4> pending;
    FlashBatchOps ops;
    ops.prepare = [](int, const FlashRequest&, std::string&) { return true; };
    ops.prefill = [&](int, int64_t, int64_t, std::string&) { gap.prompt(); work(); return true; };
    ops.decode = [&](const int* rows, int n, const int32_t* tok, const int64_t*, const std::vector<FlashSlot>&,
                     int32_t* picks, std::string&) {
        const double g = gap.gap_ms(lamina::core::BatchGapClock::Clock::now());
        if (g >= 0) {
            ++out.counted;
            if (prompt_ran) ++out.wrong;
            stats.add_gap(gap.slots(), g);
        }
        int runs = 0;
        for (int i = 0; i < n; ++i) {
            picks[i] = tok[i] + 1;
            if (i == 0 || rows[i] != rows[i - 1]) ++runs;
        }
        gap.ended(lamina::core::BatchGapClock::Clock::now(), runs);
        prompt_ran = false;
        return true;
    };
    ops.commit = [&](const int*, std::string&) { return true; };
    ops.draft = [](int, int, int, int64_t, int, const int32_t*, int, int32_t*, int& n_out, std::string&) {
        n_out = 0;
        return true;
    };
    ops.prefill_yield.ms = yield_on ? 1e-9 : 0;
    ops.prefill_yield.windows = windows;   // LAMINA_PREFILL_YIELD_WINDOWS: the later windows' gaps are decode gaps
    ops.prefill_yield.prefill = [&](int, int64_t, int64_t, const std::function<bool()>& wanted,
                                    const std::function<bool(std::string&)>& yield, std::string& e) {
        gap.prompt();   // ops.prefill's own mark, at the chunk's start
        for (int k = 0; k < 3; ++k) {
            work();
            if (!wanted()) continue;
            if (!yield(e)) return false;
            if (mark_after_yield) gap.prompt();   // the adapter's mark after a window inside the chunk
        }
        work();
        return true;
    };
    c.push("BGEN 0 200 1,2,3,4,5");
    c.push("BGEN 1 200 101,102,103,104,105");
    c.push("BGEN 2 200 201,202,203,204,205");
    std::string long_prompt;
    for (int i = 0; i < 30; ++i) long_prompt += (i ? "," : "") + std::to_string(3001 + i);
    c.push("BGEN 3 40 " + long_prompt);
    FlashBatchServe serve(4, 4096, 100000, 8, false, {}, std::move(ops), serve_io(), 1);
    out.rc = serve.run();
    for (int s = 1; s <= 4; ++s) out.bucket_gaps += stats.bucket(s).gaps;
    return out;
}

}  // namespace

int main() {
    const Out fixed = run(true, true), unfixed = run(true, false), plain = run(false, true), multi = run(true, true, 3);
    assert(fixed.rc == 0 && unfixed.rc == 0 && plain.rc == 0 && multi.rc == 0);
    assert(fixed.wrong == 0 && plain.wrong == 0 && multi.wrong == 0);   // no counted gap holds prompt work
    assert(multi.counted > 0 && multi.bucket_gaps == multi.counted);   // a safe point's later windows: real decode gaps
    assert(fixed.counted > 0 && fixed.bucket_gaps == fixed.counted);   // decode gaps outside reads still count
    assert(unfixed.wrong > 0);   // without the mark after a window inside a chunk, prompt work would be filed as gaps
    std::printf("PASS yield + batch stats: %d decode gaps counted, none over prompt work (without the adapter's mark "
                "%d of %d would have been); without yields %d, with 3 windows a safe point %d, none over prompt work\n",
                fixed.counted, unfixed.wrong, unfixed.counted, plain.counted, multi.counted);
}
