// PUBLIC CPU-only scheduler scenarios for LAMINA_QUEUE_FIFO=1: the actual LaminaEngine admission code (engine.cpp,
// engine_batch.cpp) against a scripted program::run that speaks the batch line protocol. No CUDA, model, tokenizer
// file, subprocess or socket is used.
//
//   engine_queue_fifo_test          LAMINA_QUEUE_FIFO=1: every scenario's admission order is asserted
//   engine_queue_fifo_test --off    the switch unset: the same scenarios must finish (no order is asserted)
//
// S1 waiters arrive while an admission holds the control lines (the probe's miss); S2 slots full; S3 the front waiter's
// deadline and a cancel; S4 a solo leg promoted; S5 a deadline and a cancel at the control lines; S6 the engine ends.
//
// The scripted engine records the order of the BGEN / GEN lines it receives (the true admission order) and, for each
// request, the tag its prompt starts with. Holders keep their slot until the test ends them (BDONE); waiters end at
// once after their admission. The server's "[lamina] admit:" lines are read back from stdout and checked too.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "engine.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/serve_io.hpp"

#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace std::chrono_literals;
using lamina::program::serve_print;

constexpr int kSlots = 2;

// ---- what the scripted engine saw, and the gates the test holds it at
std::mutex mu;
std::condition_variable cv;
std::vector<int> admitted;              // tags in the order their BGEN / GEN arrived
std::map<int, int> slot_of;             // tag -> slot
std::map<int, bool> gate_open;          // tag -> its admission may finish (absent: at once)
bool solo_active = false, solo_stop = false;
int solo_tag = -1;

bool is_waiter(int tag) { return tag >= 1000; }

int tag_of(const std::string& ids) { return std::atoi(ids.c_str()); }   // the prompt's first id

void wait_admitted(size_t n) {
    std::unique_lock<std::mutex> lk(mu);
    const bool ok = cv.wait_for(lk, 20s, [&] { return admitted.size() >= n; });
    if (!ok) std::fprintf(stderr, "PUBLIC timeout waiting for %zu admissions (have %zu)\n", n, admitted.size());
    assert(ok);
}

void end_slot(int tag) {   // a holder's slot ends (its BDONE): the server frees it
    int b;
    {
        std::lock_guard<std::mutex> lk(mu);
        b = slot_of.at(tag);
    }
    serve_print("BDONE %d 1 length 1.000\n", b);
}

}  // namespace

namespace lamina::program {
int run(int, char**) {
    serve_print("INFO batch_slots=%d slot_cache=0 batch_prompt_yield=0\nREADY 4096 stop\n", kSlots);
    const auto io = serve_io();
    std::thread ticker;
    std::string line;
    while (io.read_line(line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "BGEN") {
            int b = -1;
            long long left = 0;
            in >> b >> left;
            std::string word, ids;
            while (in >> word) ids = word;   // the sampling keys, then the ids
            const int tag = tag_of(ids);
            {
                std::unique_lock<std::mutex> lk(mu);
                admitted.push_back(tag);
                slot_of[tag] = b;
                cv.notify_all();
                // a gated admission holds the server's control lines until the test opens its gate (a prompt read)
                if (gate_open.count(tag)) cv.wait(lk, [&] { return gate_open[tag]; });
            }
            serve_print("T %d\nDONE 1 2 0.000 0.000 length 0 0 0 0 0\nBADM %d 1\n", tag, b);
            if (is_waiter(tag)) serve_print("BDONE %d 1 length 1.000\n", b);   // a short request ends at once
        } else if (cmd == "GEN") {
            std::string word, ids;
            while (in >> word) ids = word;
            const int tag = tag_of(ids);
            {
                std::lock_guard<std::mutex> lk(mu);
                admitted.push_back(tag);
                solo_active = true;
                solo_stop = false;
                solo_tag = tag;
                cv.notify_all();
            }
            // the solo path sends STOP only after a token: one every 20 ms until then
            ticker = std::thread([] {
                for (;;) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (solo_stop) return;
                    }
                    serve_print("T 5\n");
                    std::this_thread::sleep_for(20ms);
                }
            });
        } else if (cmd == "STOP") {
            {
                std::lock_guard<std::mutex> lk(mu);
                solo_stop = true;
                solo_active = false;
            }
            if (ticker.joinable()) ticker.join();
            serve_print("DONE 3 2 0.000 0.000 cancel 0 0 0 0 0\n");
        } else if (cmd == "BSTOP") {
            int b = -1;
            in >> b;
            serve_print("BDONE %d 1 cancel 1.000\n", b);
        } else if (cmd == "QUIT") {
            break;
        }
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        solo_stop = true;
    }
    if (ticker.joinable()) ticker.join();
    return 0;
}
}  // namespace lamina::program

// The engine is in-process: no child process is ever started here.
namespace lamina {
std::optional<double> timeout_env(const char*, double seconds) { return seconds; }
struct Process::Impl {};
Process::Process(SpawnOptions) { throw std::runtime_error("PUBLIC test forbids child process execution"); }
Process::~Process() = default;
bool Process::write(std::string_view) { throw std::runtime_error("unexpected child write"); }
void Process::close_stdin() { throw std::runtime_error("unexpected child close"); }
int Process::read_line(std::string&, double) { throw std::runtime_error("unexpected child read"); }
std::string Process::stderr_tail() { return {}; }
bool Process::stderr_done() const { return true; }
std::optional<int> Process::poll() { return 1; }
std::optional<int> Process::wait(double) { return 1; }
void Process::kill() { throw std::runtime_error("unexpected child signal"); }
long Process::pid() const { return 0; }
}  // namespace lamina

namespace {

struct Request {
    lamina::Cancel cancel;
    std::thread t;
    std::string outcome;   // "ok", "expired", "cancel", "error: ..."
};

void start(lamina::LaminaEngine& engine, Request& r, int tag, int64_t max_new) {
    r.t = std::thread([&engine, &r, tag, max_new] {
        try {
            engine.generate({(int32_t) tag, 7}, max_new, lamina::json::object(), r.cancel, "",
                            [](int32_t) { return true; }, [] { return true; });
            r.outcome = r.cancel.is_set() ? "cancel" : "ok";
        } catch (const lamina::QueueWaitExpired&) {
            r.outcome = "expired";
        } catch (const std::exception& e) {
            r.outcome = std::string("error: ") + e.what();
        }
    });
}

void wait_until(const std::function<bool()>& ok, const char* what) {
    const auto end = std::chrono::steady_clock::now() + 20s;
    while (!ok()) {
        if (std::chrono::steady_clock::now() > end) {
            std::fprintf(stderr, "PUBLIC timeout: %s\n", what);
            assert(false);
        }
        std::this_thread::sleep_for(1ms);
    }
}

std::vector<int> admitted_since(size_t from) {
    std::lock_guard<std::mutex> lk(mu);
    return std::vector<int>(admitted.begin() + (ptrdiff_t) from, admitted.end());
}

std::string show(const std::vector<int>& v) {
    std::string s;
    for (const int x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
    return "[" + s + "]";
}

// S1, the probe's failing case: the waiters arrive while an admission holds the control lines (a holder still reads
// its prompt), so they all wait for the control lines; that wait is not first come, first served. Then every slot is
// busy and they queue for slots. The phase at which the control lines come free is swept over the rounds.
bool admission_in_flight(lamina::LaminaEngine& engine, bool fifo, int round) {
    const int h0 = 100 + 2 * round, h1 = h0 + 1, w0 = 1000 + 10 * round;
    const size_t from = admitted_since(0).size();
    Request holder0, holder1, w[4];
    start(engine, holder0, h0, 1);
    wait_admitted(from + 1);
    {
        std::lock_guard<std::mutex> lk(mu);
        gate_open[h1] = false;
    }
    start(engine, holder1, h1, 1);
    wait_admitted(from + 2);   // its BGEN is in: it holds the control lines until the gate opens
    for (int j = 0; j < 4; ++j) {   // each reaches the engine (and waits at the control lines) before the next starts
        start(engine, w[j], w0 + j, 1);
        wait_until([&] { return engine.admission().first == j + 1; }, "a waiter at the control lines");
        std::this_thread::sleep_for(120ms);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds((37 + 113 * round) % 500));
    {
        std::lock_guard<std::mutex> lk(mu);
        gate_open[h1] = true;
    }
    cv.notify_all();
    wait_until([&] { return engine.admission().second == 4; }, "four waiters for a slot");
    end_slot(h0);   // one slot frees: the waiters go through it one by one
    wait_admitted(from + 6);
    end_slot(h1);
    for (Request* r : {&holder0, &holder1, &w[0], &w[1], &w[2], &w[3]}) {
        r->t.join();
        assert(r->outcome == "ok");
    }
    const std::vector<int> got = admitted_since(from + 2), want = {w0, w0 + 1, w0 + 2, w0 + 3};
    std::printf("PUBLIC S1 round %d (control lines free after %d ms): admission %s%s\n", round, (37 + 113 * round) % 500,
                show(got).c_str(), got == want ? "" : "  <- out of arrival order");
    return !fifo || got == want;
}

// S2: every slot decodes and nobody reads: the waiters take the control lines at once and queue for slots.
bool slots_full(lamina::LaminaEngine& engine, bool fifo) {
    const size_t from = admitted_since(0).size();
    Request holder0, holder1, w[4];
    start(engine, holder0, 200, 1);
    wait_admitted(from + 1);
    start(engine, holder1, 201, 1);
    wait_admitted(from + 2);
    for (int j = 0; j < 4; ++j) {
        start(engine, w[j], 2000 + j, 1);
        wait_until([&] { return engine.admission().second == j + 1; }, "a waiter for a slot");
    }
    end_slot(200);
    wait_admitted(from + 6);
    end_slot(201);
    for (Request* r : {&holder0, &holder1, &w[0], &w[1], &w[2], &w[3]}) {
        r->t.join();
        assert(r->outcome == "ok");
    }
    const std::vector<int> got = admitted_since(from + 2), want = {2000, 2001, 2002, 2003};
    std::printf("PUBLIC S2 slots full: admission %s\n", show(got).c_str());
    return !fifo || got == want;
}

// S3: the first waiter's queue deadline passes and the second is cancelled while they wait for a slot: they give
// their places up, and the next ones take the slot in order.
bool front_leaves(lamina::LaminaEngine& engine, bool fifo) {
    const size_t from = admitted_since(0).size();
    Request holder0, holder1, w[4];
    start(engine, holder0, 300, 1);
    wait_admitted(from + 1);
    start(engine, holder1, 301, 1);
    wait_admitted(from + 2);
    w[0].cancel.queue_deadline = lamina::mono() + 1.5;
    for (int j = 0; j < 4; ++j) {
        start(engine, w[j], 3000 + j, 1);
        wait_until([&] { return engine.admission().second == j + 1; }, "a waiter for a slot");
    }
    w[1].cancel.set();
    w[0].t.join();
    w[1].t.join();
    assert(w[0].outcome == "expired");
    assert(w[1].outcome == "cancel");
    end_slot(300);
    wait_admitted(from + 4);
    end_slot(301);
    for (Request* r : {&holder0, &holder1, &w[2], &w[3]}) {
        r->t.join();
        assert(r->outcome == "ok");
    }
    const std::vector<int> got = admitted_since(from + 2), want = {3002, 3003};
    std::printf("PUBLIC S3 front leaves (deadline, cancel): admission %s\n", show(got).c_str());
    return !fifo || got == want;
}

// S4: a request decoding alone on the solo path is stopped when another arrives and continues in a slot: it keeps its
// place (it arrived first), so it is admitted before the newcomer.
bool solo_promotion(lamina::LaminaEngine& engine, bool fifo) {
    const size_t from = admitted_since(0).size();
    Request first, second;
    start(engine, first, 400, 100);
    wait_admitted(from + 1);   // its GEN: the solo path
    start(engine, second, 401, 1);
    wait_admitted(from + 3);   // the promoted continuation and the newcomer
    end_slot(400);
    end_slot(401);
    first.t.join();
    second.t.join();
    assert(first.outcome == "ok" && second.outcome == "ok");
    const std::vector<int> got = admitted_since(from), want = {400, 400, 401};
    std::printf("PUBLIC S4 solo promotion: admission %s\n", show(got).c_str());
    return !fifo || got == want;
}

// S5: requests that leave while they still wait for the control lines (a queue deadline, a cancel) give their places
// up there too: the ones that arrived after them are not held behind them.
bool leave_at_control_lines(lamina::LaminaEngine& engine, bool fifo) {
    const size_t from = admitted_since(0).size();
    Request holder0, holder1, w[4];
    start(engine, holder0, 500, 1);
    wait_admitted(from + 1);
    {
        std::lock_guard<std::mutex> lk(mu);
        gate_open[501] = false;
    }
    start(engine, holder1, 501, 1);
    wait_admitted(from + 2);   // it holds the control lines
    w[1].cancel.queue_deadline = lamina::mono() + 1.5;
    for (int j = 0; j < 4; ++j) {
        start(engine, w[j], 5000 + j, 1);
        wait_until([&] { return engine.admission().first == j + 1; }, "a waiter at the control lines");
    }
    w[2].cancel.set();
    w[1].t.join();
    w[2].t.join();
    assert(w[1].outcome == "expired");
    assert(w[2].outcome == "cancel");
    {
        std::lock_guard<std::mutex> lk(mu);
        gate_open[501] = true;
    }
    cv.notify_all();
    wait_until([&] { return engine.admission().second == 2; }, "two waiters for a slot");
    end_slot(500);
    wait_admitted(from + 4);
    end_slot(501);
    for (Request* r : {&holder0, &holder1, &w[0], &w[3]}) {
        r->t.join();
        assert(r->outcome == "ok");
    }
    const std::vector<int> got = admitted_since(from + 2), want = {5000, 5003};
    std::printf("PUBLIC S5 leave at the control lines (deadline, cancel): admission %s\n", show(got).c_str());
    return !fifo || got == want;
}

// S6 (last: the engine is gone after it): the engine ends while requests decode and wait for a slot; every request
// ends with an error within seconds and none is left waiting.
bool engine_ends(lamina::LaminaEngine& engine) {
    Request holder0, holder1, w[3];
    const size_t from = admitted_since(0).size();
    start(engine, holder0, 600, 1);
    wait_admitted(from + 1);
    start(engine, holder1, 601, 1);
    wait_admitted(from + 2);
    for (int j = 0; j < 3; ++j) {
        start(engine, w[j], 6000 + j, 1);
        wait_until([&] { return engine.admission().second == j + 1; }, "a waiter for a slot");
    }
    const auto t0 = std::chrono::steady_clock::now();
    lamina::program::serve_io().end_input();   // the engine's input ends: its loop returns, the engine has ended
    bool all_failed = true;
    for (Request* r : {&holder0, &holder1, &w[0], &w[1], &w[2]}) {
        r->t.join();
        all_failed = all_failed && r->outcome.rfind("error: ", 0) == 0;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("PUBLIC S6 engine ended: 5 requests ended with an error in %.1f s (all errors: %d)\n", s, all_failed);
    wait_until([&] { return engine.admission() == std::pair(0, 0); }, "nobody left waiting");
    return all_failed && s < 10.0;
}

struct AdmitLine {
    uint64_t claim = 0, arrival = 0, ticket = 0, ahead = 0;
    std::string slot, correlation;
    int leg = 0;
};

std::vector<AdmitLine> admit_lines(const std::string& text) {
    std::vector<AdmitLine> out;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("[lamina] admit:", 0) != 0) continue;
        AdmitLine a;
        std::istringstream f(line.substr(15));
        std::string kv;
        while (f >> kv) {
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) continue;
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            if (k == "claim") a.claim = std::stoull(v);
            else if (k == "arrival") a.arrival = std::stoull(v);
            else if (k == "ticket") a.ticket = std::stoull(v);
            else if (k == "ahead") a.ahead = std::stoull(v);
            else if (k == "leg") a.leg = std::stoi(v);
            else if (k == "slot") a.slot = v;
            else if (k == "correlation") a.correlation = v;
        }
        out.push_back(a);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const bool fifo = !(argc > 1 && std::string(argv[1]) == "--off");
    if (fifo) setenv("LAMINA_QUEUE_FIFO", "1", 1);   // before the engine reads it (once, cached)
    else unsetenv("LAMINA_QUEUE_FIFO");
    // the server's console lines (stdout) go to a file, read back below for the admit lines
    char path[] = "/tmp/engine_queue_fifo_test.XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    std::fflush(stdout);
    const int saved = dup(1);
    dup2(fd, 1);
    bool ok = true;
    int s1_out_of_order = 0;
    {
        lamina::LaminaEngine engine({}, "");
        assert(engine.batch() == kSlots);
        for (int round = 0; round < 6; ++round) {
            const bool r = admission_in_flight(engine, true, round);
            if (!r) ++s1_out_of_order;
            ok = ok && (!fifo || r);
        }
        ok = slots_full(engine, fifo) && ok;
        ok = front_leaves(engine, fifo) && ok;
        ok = solo_promotion(engine, fifo) && ok;
        ok = leave_at_control_lines(engine, fifo) && ok;
        assert(engine.admission() == std::pair(0, 0));
        for (const auto& slot : engine.slots_view()) assert(slot["busy"] == false);
        ok = engine_ends(engine) && ok;   // (both modes: nobody may hang)
        engine.close();
    }
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::string text;
    {
        std::FILE* f = std::fopen(path, "r");
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        std::fclose(f);
        std::remove(path);
    }
    std::istringstream all(text);
    for (std::string line; std::getline(all, line);)
        if (line.rfind("PUBLIC", 0) == 0 || line.rfind("[lamina] admit:", 0) == 0) std::printf("%s\n", line.c_str());
    // the admit lines: one per admission (BGEN or GEN), in claim order, numbered 1, 2, ...; with FIFO nobody is
    // admitted while an older request waits (ahead=0), and a promoted continuation keeps its arrival number
    const std::vector<AdmitLine> lines = admit_lines(text);
    const size_t engine_admissions = admitted_since(0).size();
    std::printf("PUBLIC admit lines: %zu for %zu admissions\n", lines.size(), engine_admissions);
    assert(lines.size() == engine_admissions);
    for (size_t k = 0; k < lines.size(); ++k) {
        assert(lines[k].claim == k + 1);
        assert(lines[k].leg >= 1);
        if (fifo) assert(lines[k].ahead == 0);
    }
    if (fifo) {
        // S4's promoted continuation (leg 2) carries the arrival number of its solo leg (leg 1)
        uint64_t solo_arrival = 0;
        for (const auto& a : lines)
            if (a.slot == "solo") solo_arrival = a.arrival;
        bool promoted = false;
        for (const auto& a : lines)
            if (a.leg == 2) promoted = promoted || a.arrival == solo_arrival;
        assert(solo_arrival != 0 && promoted);
    }
    std::printf("PUBLIC S1 rounds out of arrival order: %d of 6\n", s1_out_of_order);
    if (!ok) {
        std::puts("FAIL engine_queue_fifo_test: an admission left arrival order with LAMINA_QUEUE_FIFO=1");
        return 1;
    }
    std::puts(fifo ? "PASS engine_queue_fifo_test: LAMINA_QUEUE_FIFO=1 admits in arrival order (control lines busy, "
                     "slots full, the front leaving, a solo leg promoted, leaving at the control lines); the engine's "
                     "end ends every waiter; one admit line per admission"
                   : "PASS engine_queue_fifo_test --off: every scenario finished; one admit line per admission");
    return 0;
}
