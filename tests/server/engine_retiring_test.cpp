// PUBLIC CPU-only test of the actual engine/pump/control code with a scripted
// program::run. No CUDA, model, tokenizer file, subprocess or socket is used.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "engine.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/terminal_error.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <future>

namespace {
using namespace std::chrono_literals;
std::promise<void> entered, fail_now, release_teardown;
auto fail_gate = fail_now.get_future().share();
auto teardown_gate = release_teardown.get_future().share();
std::atomic<int> starts{0};
constexpr const char* original = "PUBLIC original non-finite batch logits";
}

namespace lamina::program {
int run(int, char**) {
    ++starts;
    serve_print("INFO batch_slots=4 slot_cache=0 batch_prompt_yield=0\nREADY 256 stop\n");
    std::string line;
    const auto io = serve_io();
    if (!io.read_line(line)) return 1;
    assert(line.rfind("GEN ", 0) == 0);
    entered.set_value();
    fail_gate.wait();
    serve_print("T 42\nDONE 1 2 0 1 nonfinite 0 0 0 0 0 engine_fatal=1 error_hex=%s\n",
                terminal_error_hex(original).c_str());
    io.end_input(); // ReaderEnd has ended; pretend resource destruction is still in flight.
    teardown_gate.wait_for(5s);
    return 1;
}
}

// The engine is in-process. Fail if this test ever tries the optional child
// process path, and keep this CPU test portable without Linux/Windows spawn APIs.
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
}

int main() {
    using namespace lamina;
    LineChannel channel;
    assert(channel.push("PUBLIC queued before close"));
    channel.close();
    assert(!channel.push("PUBLIC rejected after close"));
    std::string value;
    assert(channel.pop(value, 0) == 1 && value == "PUBLIC queued before close");
    assert(channel.pop(value, 0) == -1);

    LaminaEngine engine({}, "");
    std::atomic<int> numerical{0}, peers{0}, tokens{0}, errors{0};
    std::promise<void> all_done;
    auto done = all_done.get_future();
    std::atomic<int> completed{0};
    auto request = [&](bool original_request) {
        Cancel cancel;
        try {
            engine.generate({1, 2}, 10, json::object(), cancel, "",
                [&](int32_t token) { assert(token == 42); ++tokens; return true; }, [] { return true; });
            ++errors;
        } catch (const EngineNonFinite& e) {
            if (std::string(e.what()) != original || !engine.last_figures().value("engine_fatal", false)) ++errors;
            ++numerical;
        } catch (const EngineDied& e) {
            if (original_request) std::fprintf(stderr, "PUBLIC original request lost terminal: %s\n", e.what());
            ++peers;
        }
        catch (...) { ++errors; }
        if (++completed == 4) all_done.set_value();
    };
    std::vector<std::thread> workers;
    workers.emplace_back(request, true);
    assert(entered.get_future().wait_for(1s) == std::future_status::ready);
    for (int i = 0; i < 3; ++i) workers.emplace_back(request, false);
    const auto wait_end = std::chrono::steady_clock::now() + 1s;
    while (engine.admission().first != 3 && std::chrono::steady_clock::now() < wait_end)
        std::this_thread::sleep_for(1ms);
    const bool all_waiting = engine.admission().first == 3;
    fail_now.set_value();
    const bool prompt_failure = done.wait_for(1s) == std::future_status::ready;
    const bool retired = !engine.alive() && !engine.auto_load();
    // Fatal load must reject immediately, even though teardown is deliberately held.
    auto reload = std::async(std::launch::async, [&] {
        try { engine.load(); return false; } catch (const EngineDied&) { return true; }
    });
    const bool reload_prompt = reload.wait_for(100ms) == std::future_status::ready;
    auto next = std::async(std::launch::async, [&] {
        Cancel cancel;
        try {
            engine.generate({3}, 2, json::object(), cancel, "", [](int32_t) { return true; }, [] { return true; });
            return false;
        } catch (const EngineDied&) { return true; }
    });
    const bool next_prompt = next.wait_for(100ms) == std::future_status::ready;
    release_teardown.set_value();
    const bool refused_reload = reload.get();
    const bool refused_next = next.get();
    for (auto& worker : workers) worker.join();
    engine.close();
    std::printf("PUBLIC lifecycle: queued=%d prompt_failure=%d retired=%d reload_prompt=%d refused_reload=%d\n",
                all_waiting, prompt_failure, retired, reload_prompt, refused_reload);
    std::fflush(stdout);
    assert(all_waiting && prompt_failure && retired && reload_prompt && refused_reload && next_prompt && refused_next);
    std::printf("PUBLIC counts: numerical=%d peers=%d tokens=%d errors=%d starts=%d\n",
                numerical.load(), peers.load(), tokens.load(), errors.load(), starts.load());
    assert(numerical == 1 && peers == 3 && tokens == 1 && errors == 0 && starts == 1);
    assert(engine.admission() == std::pair(0, 0));
    for (const auto& slot : engine.slots_view()) assert(slot["busy"] == false && slot["releasing"] == false);
    std::puts("PASS actual CPU engine: fatal terminal retires before teardown, preserves original error, drains three waiters and refuses implicit reload");
}
