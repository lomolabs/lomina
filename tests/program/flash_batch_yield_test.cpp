#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
// FlashBatchOps::prefill_yield (LAMINA_PREFILL_YIELD_MS): decode windows inside a prompt chunk.  CPU protocol controls
// with fake model operations, the same harness as flash_batch_test: three slots decode while a fourth reads a prompt of
// four chunks.  They check what the scheduler owns:
//   - the reading slot's chunks are the ones it reads without the switch (same positions, same order);
//   - every slot's committed tokens and protocol lines are the ones it gets without the switch;
//   - a window inside a chunk never holds a row of the reading slot, and the decoding slots get one at each safe
//     point the adapter offers once the interval has passed;
//   - a slot that ends inside such a window, a cancelled read and a failed window end as they do between chunks;
//   - with the interval 0 or without the adapter's op, the plain ops.prefill runs.
// The GPU side (Prefill::between, Drive::frozen, the lent slots' experts on the CPU) is not exercised here: it needs the
// CUDA build and a GPU run (docs/FLASH_BATCH.md, "Decode windows inside a prompt chunk").
#include "lamina/program/flash_batch.hpp"
#include <cassert>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
using namespace lamina::program;

namespace {

struct Cfg {
    bool yield_on = false;      // ops.prefill_yield.ms > 0
    double yield_ms = 1e-9;     // the interval with yield_on (tiny: a window at every safe point)
    bool bind_yield = true;     // ops.prefill_yield.prefill set
    int points = 3;             // safe points the fake adapter offers in each chunk
    int64_t peer_max_new = 120; // slots 0-2
    int64_t slot0_max_new = -1; // >= 0: slot 0's own (a slot that ends inside a window)
    int fail_window = -1;       // >= 0: that window fails (an engine error)
    bool cancel_long = false;   // BSTOP 3 while its second chunk is read
    int windows = 1;            // ops.prefill_yield.windows (LAMINA_PREFILL_YIELD_WINDOWS)
    double share = 0;           // ops.prefill_yield.share (LAMINA_PREFILL_YIELD_SHARE)
};

struct Res {
    int rc = -1;
    std::string out;
    std::array<std::vector<int32_t>, 4> fed;              // each slot's fed tokens, as its sessions would hold them
    std::array<std::vector<std::string>, 4> lines;        // each slot's own protocol lines (BT / BDONE), in order
    std::vector<std::pair<int64_t, int64_t>> long_chunks; // slot 3's prefill calls
    int windows = 0, windows_in_long = 0, max_points_without_window = 0, plain_calls = 0, yield_calls = 0;
    bool reader_in_window = false;
    bool empty_window = false;   // a window with no row (a safe point's later window after every slot ended)
};

std::vector<std::string> words(const std::string& line) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    return w;
}

Res run_case(const Cfg& cfg) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended = false; std::string output; size_t pushed = 0, reads = 0;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); ++pushed; cv.notify_all(); }
        void settle() { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return reads > pushed; }); }
    } c;
    Res res;
    const int want_dones = cfg.cancel_long ? 3 : 4;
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
        c.output += s;
        if (s.rfind("INFO batch_slots", 0) == 0) c.settle();   // every line pushed before run() is queued first
        if (s.rfind("BDONE ", 0) == 0 && ++dones == want_dones) c.push("QUIT");
    };
    set_serve_io(io);
    std::array<std::vector<int64_t>, 4> prompt;
    std::array<std::vector<int32_t>, 4> pending;
    int reading = -1, points_since = 0, long_chunk = 0;
    FlashBatchOps ops;
    ops.prepare = [&](int b, const FlashRequest& r, std::string&) { res.fed[b].clear(); prompt[b] = r.prompt; return true; };
    auto read = [&](int b, int64_t from, int64_t n) {
        assert(from == (int64_t) res.fed[b].size());
        if (b == 3) res.long_chunks.emplace_back(from, n);
        for (int64_t i = 0; i < n; ++i) res.fed[b].push_back((int32_t) prompt[b][(size_t) (from + i)]);
    };
    ops.prefill = [&](int b, int64_t from, int64_t n, std::string&) { ++res.plain_calls; read(b, from, n); return true; };
    ops.decode = [&](const int* rows, int n, const int32_t* tok, const int64_t* pos, const std::vector<FlashSlot>&,
                     int32_t* out, std::string& e) {
        if (n <= 0) res.empty_window = true;
        if (res.windows++ == cfg.fail_window) { e = "fixture engine error"; return false; }
        if (reading == 3) { ++res.windows_in_long; points_since = 0; }
        for (auto& p : pending) p.clear();
        for (int i = 0; i < n; ++i) {
            const int b = rows[i];
            if (b == reading) res.reader_in_window = true;
            assert(pos[i] == (int64_t) res.fed[b].size() + (int64_t) pending[b].size());
            pending[b].push_back(tok[i]);
            out[i] = tok[i] + 1;   // the target's pick depends on the row alone, as the engine's per-row arithmetic
        }
        return true;
    };
    ops.commit = [&](const int* keep, std::string&) {
        for (int b = 0; b < 4; ++b)
            if (!pending[b].empty()) {
                assert(keep[b] >= 1 && keep[b] <= (int) pending[b].size());
                for (int i = 0; i < keep[b]; ++i) res.fed[b].push_back(pending[b][(size_t) i]);
            }
        return true;
    };
    ops.draft = [&](int b, int, int, int64_t, int a, const int32_t* picks, int md, int32_t* out, int& n_out, std::string&) {
        n_out = std::min(md, 1);
        out[0] = picks[a] + (b == 1 ? 2 : 1);   // slot 1's drafts are rejected, the others' kept
        return true;
    };
    ops.prefill_yield.ms = cfg.yield_on ? cfg.yield_ms : 0;
    ops.prefill_yield.windows = cfg.windows;
    ops.prefill_yield.share = cfg.share;
    if (cfg.bind_yield)
        ops.prefill_yield.prefill = [&](int b, int64_t from, int64_t n, const std::function<bool()>& wanted,
                                        const std::function<bool(std::string&)>& yield, std::string& e) {
            ++res.yield_calls;
            reading = b;
            if (b == 3 && cfg.cancel_long && long_chunk++ == 1) { c.push("BSTOP 3"); c.settle(); }
            for (int k = 0; k < cfg.points; ++k) {   // the adapter's safe points inside the chunk
                if (!wanted()) continue;
                // the chunk's GPU work up to here, waited for (and the interval passes on any clock's resolution)
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                if (b == 3) res.max_points_without_window = std::max(res.max_points_without_window, ++points_since);
                if (!yield(e)) { reading = -1; return false; }
            }
            read(b, from, n);
            reading = -1;
            return true;
        };
    else if (cfg.cancel_long)
        ops.prefill = [&](int b, int64_t from, int64_t n, std::string&) {
            ++res.plain_calls;
            if (b == 3 && long_chunk++ == 1) { c.push("BSTOP 3"); c.settle(); }
            read(b, from, n);
            return true;
        };
    const int64_t m0 = cfg.slot0_max_new >= 0 ? cfg.slot0_max_new : cfg.peer_max_new;
    c.push("BGEN 0 " + std::to_string(m0) + " seed=1 1,2,3,4,5");
    c.push("BGEN 1 " + std::to_string(cfg.peer_max_new) + " seed=2 101,102,103,104,105");
    c.push("BGEN 2 " + std::to_string(cfg.peer_max_new) + " seed=3 201,202,203,204,205");
    std::string long_prompt;
    for (int i = 0; i < 30; ++i) long_prompt += (i ? "," : "") + std::to_string(3001 + i);
    c.push("BGEN 3 40 seed=4 " + long_prompt);   // 29 positions read in chunks of 8: 8, 8, 8, 5
    FlashBatchServe serve(4, 4096, 100000, 8, true, {}, std::move(ops), serve_io(), 1);
    res.rc = serve.run();
    res.out = c.output;
    size_t at = 0;
    while (at < res.out.size()) {
        const size_t nl = res.out.find('\n', at);
        const std::string line = res.out.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
        at = nl == std::string::npos ? res.out.size() : nl + 1;
        const auto w = words(line);
        if (w.size() >= 2 && (w[0] == "BT" || w[0] == "BDONE")) {
            // BDONE's timing fields (decode ms, scheduling gap) differ run to run: kept are slot, count and reason
            const std::string key = w[0] == "BT" ? line : w[0] + " " + w[1] + " " + w[2] + " " + w[3];
            res.lines[(size_t) std::stoi(w[1])].push_back(key);
        }
    }
    return res;
}

bool has(const std::string& out, const std::string& what) { return out.find(what) != std::string::npos; }

void same_streams_scenario() {
    Cfg off; off.yield_on = false;
    Cfg on; on.yield_on = true;
    const Res a = run_case(off), b = run_case(on);
    assert(a.rc == 0 && b.rc == 0);
    const std::vector<std::pair<int64_t, int64_t>> want = {{0, 8}, {8, 8}, {16, 8}, {24, 5}};
    assert(a.long_chunks == want && b.long_chunks == want);   // the read's chunks: the switch moves no boundary
    for (int s = 0; s < 4; ++s) {
        assert(a.fed[s] == b.fed[s]);                          // the same fed tokens per slot
        assert(a.lines[s] == b.lines[s]);                      // the same BT stream and BDONE count/reason per slot
        for (size_t i = 1; i < b.fed[s].size(); ++i) assert(b.fed[s][i] == b.fed[s][i - 1] + 1);
    }
    for (int s = 0; s < 3; ++s) assert(has(b.out, "BDONE " + std::to_string(s) + " 120 length"));
    assert(has(b.out, "BDONE 3 40 length") && has(b.out, "BADM 3 1"));
    assert(!a.reader_in_window && !b.reader_in_window);   // the reading slot is never in a window
    assert(a.plain_calls > 0 && a.yield_calls == 0);       // ms 0: the plain prefill
    assert(b.plain_calls == 0 && b.yield_calls > 0);
    // without the switch the long read gives the others one window per chunk; with it one at every safe point too
    assert(a.windows_in_long == 0);   // (windows between chunks run after the fixture's read: reading is -1 then)
    assert(b.windows_in_long == 4 * 3);
    assert(b.max_points_without_window <= 1);
    std::printf("PASS prefill yield: same chunks %zu, same per-slot streams; %d windows inside the long read's chunks "
                "(0 without), at most %d safe point without a window, the reading slot in none\n",
                b.long_chunks.size(), b.windows_in_long, b.max_points_without_window);
}

void slot_ends_inside_window_scenario() {
    // slot 0 commits 1 token at its admission, then 2 a window (its drafts are kept): with the switch its 24th lands in
    // the second window inside slot 3's first chunk, without it after slot 3's read
    Cfg off; off.slot0_max_new = 24;
    Cfg on = off; on.yield_on = true;
    const Res a = run_case(off), b = run_case(on);
    assert(a.rc == 0 && b.rc == 0);
    for (int s = 0; s < 4; ++s) assert(a.fed[s] == b.fed[s] && a.lines[s] == b.lines[s]);
    // with the switch slot 0's last token comes inside the long read: its BDONE before the long admission's BADM
    const size_t done0 = b.out.find("BDONE 0 24 length"), adm3 = b.out.find("BADM 3 1");
    assert(done0 != std::string::npos && adm3 != std::string::npos && done0 < adm3);
    const size_t off_done0 = a.out.find("BDONE 0 24 length"), off_adm3 = a.out.find("BADM 3 1");
    assert(off_done0 != std::string::npos && off_adm3 != std::string::npos && off_done0 > off_adm3);
    std::printf("PASS prefill yield: a slot that ends inside a chunk's window ends as between chunks (BDONE before the "
                "reading slot's BADM), the others' streams unchanged\n");
}

void cancel_scenario() {
    Cfg off; off.cancel_long = true; off.bind_yield = false;
    Cfg on; on.cancel_long = true; on.yield_on = true;
    const Res a = run_case(off), b = run_case(on);
    assert(a.rc == 0 && b.rc == 0);
    // the BSTOP lands while chunk 2 is read: the read stops at the next chunk boundary either way
    const std::vector<std::pair<int64_t, int64_t>> want = {{0, 8}, {8, 8}};
    assert(a.long_chunks == want && b.long_chunks == want);
    assert(has(a.out, "BADM 3 0") && has(b.out, "BADM 3 0") && !has(b.out, "BDONE 3 "));
    for (int s = 0; s < 3; ++s) assert(a.fed[s] == b.fed[s] && a.lines[s] == b.lines[s]);
    std::printf("PASS prefill yield: a read cancelled during a chunk stops at that chunk's end, as without it\n");
}

void failure_scenario() {
    // windows 0 (slot 0's admission), 1-5 (slot 1's read: 3 inside, 1 after it, its admission), 6-10 (slot 2's), then
    // 11-13 inside slot 3's first chunk: 12 fails there
    Cfg on; on.yield_on = true; on.fail_window = 12;
    const Res b = run_case(on);
    assert(b.rc == 1);
    for (int s = 0; s < 3; ++s) {
        assert(has(b.out, "BDONE " + std::to_string(s) + " "));
        assert(!b.lines[(size_t) s].empty() && b.lines[(size_t) s].back().find(" error") != std::string::npos);
    }
    assert(has(b.out, "BADM 3 0") && has(b.out, "engine_fatal=1"));
    assert(b.long_chunks.size() < 4);
    std::printf("PASS prefill yield: a window that fails inside a chunk ends every request with its terminal record\n");
}

void switch_gates_scenario() {
    Cfg unbound; unbound.yield_on = true; unbound.bind_yield = false;   // ms > 0 without the adapter's op
    const Res a = run_case(unbound);
    assert(a.rc == 0 && a.yield_calls == 0 && a.plain_calls > 0 && a.windows_in_long == 0);
    Cfg base;
    const Res b = run_case(base);
    for (int s = 0; s < 4; ++s) assert(a.fed[s] == b.fed[s] && a.lines[s] == b.lines[s]);
    Cfg slow; slow.yield_on = true; slow.yield_ms = 1e9;   // the interval never passes: the safe points run nothing
    const Res c = run_case(slow);
    assert(c.rc == 0 && c.yield_calls > 0 && c.plain_calls == 0 && c.windows_in_long == 0);
    for (int s = 0; s < 4; ++s) assert(c.fed[s] == b.fed[s] && c.lines[s] == b.lines[s]);
    std::printf("PASS prefill yield: interval 0 or no adapter op: the plain prefill; an interval not yet passed: no "
                "window; the same streams\n");
}

}  // namespace

// LAMINA_PREFILL_YIELD_WINDOWS / _SHARE: more windows at a due safe point, the same chunks and per-slot streams
void multi_window_scenario() {
    Cfg off; off.peer_max_new = 400;
    Cfg one = off; one.yield_on = true;
    Cfg three = one; three.windows = 3;
    Cfg capped = one; capped.windows = 8; capped.share = 1e-9;   // the share stops every later window at once
    Cfg wide = one; wide.windows = 3; wide.share = 0.999;        // the windows stay under the share: all three run
    const Res a = run_case(off), b1 = run_case(one), b3 = run_case(three), bc = run_case(capped), bw = run_case(wide);
    const std::vector<std::pair<int64_t, int64_t>> want = {{0, 8}, {8, 8}, {16, 8}, {24, 5}};
    for (const Res* r : {&a, &b1, &b3, &bc, &bw}) {
        assert(r->rc == 0 && r->long_chunks == want && !r->reader_in_window && !r->empty_window);
        for (int s = 0; s < 4; ++s) assert(r->fed[s] == a.fed[s] && r->lines[s] == a.lines[s]);
    }
    assert(b1.windows_in_long == 4 * 3 && b3.windows_in_long == 4 * 3 * 3);
    assert(bc.windows_in_long == 4 * 3 && bw.windows_in_long == 4 * 3 * 3);
    std::printf("PASS prefill yield windows: 1/3 windows a due safe point give %d/%d windows inside the long read; a "
                "share already reached stops the later ones (%d), one not reached lets them run (%d); the same chunks and "
                "per-slot streams in all five\n", b1.windows_in_long, b3.windows_in_long, bc.windows_in_long,
                bw.windows_in_long);
}

// A safe point's later windows stop once no slot decodes: no window without rows, the streams unchanged
void windows_end_with_slots_scenario() {
    Cfg off; off.peer_max_new = 30;
    Cfg many = off; many.yield_on = true; many.windows = 64;
    const Res a = run_case(off), b = run_case(many);
    assert(a.rc == 0 && b.rc == 0 && !b.empty_window && !b.reader_in_window);
    for (int s = 0; s < 4; ++s) assert(a.fed[s] == b.fed[s] && a.lines[s] == b.lines[s]);
    assert(b.yield_calls > 0 && b.windows < 4 * 4 * 3 * 64);
    std::printf("PASS prefill yield windows: 64 a safe point stop when the decoding slots end (%d windows in all, none "
                "empty), the same streams\n", b.windows);
}

int main() {
    same_streams_scenario();
    slot_ends_inside_window_scenario();
    cancel_scenario();
    failure_scenario();
    switch_gates_scenario();
    multi_window_scenario();
    windows_end_with_slots_scenario();
}
