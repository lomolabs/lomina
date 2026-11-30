#ifdef NDEBUG
#undef NDEBUG
#endif
#include "engine.hpp"
#include "lamina/program/terminal_error.hpp"
#include <cassert>
#include <cstdio>

int main() {
    const std::string numerical = "original non-finite batch logits; poisoned state";
    const std::string peer = "ordinary peer I/O error mentioning non-finite; not a numerical failure";
    for (const auto& item : {std::pair{"nonfinite", numerical}, std::pair{"error", peer}}) {
        const std::vector<std::string> fields{"BDONE", "2", "0", item.first, "0", "error_hex=" +
            lamina::program::terminal_error_hex(item.second)};
        const auto message = lamina::program::terminal_error_message(fields);
        assert(message == item.second);
        lamina::json figures{{"finish", item.first}, {"error_message", message}};
        int numerical_count = 0, peer_count = 0;
        try { lamina::throw_terminal_error(figures); assert(false); }
        catch (const lamina::EngineNonFinite& e) { assert(e.what() == numerical); ++numerical_count; }
        catch (const lamina::EngineDied& e) { assert(e.what() == peer); ++peer_count; }
        assert(numerical_count == (std::string(item.first) == "nonfinite"));
        assert(peer_count == (std::string(item.first) == "error"));
    }
    assert(lamina::program::terminal_error_message({"error_hex=bad"}).empty());
    assert(lamina::program::terminal_error_message({"error_hex=zz"}).empty());
    assert(!lamina::program::terminal_engine_fatal({"engine_fatal=0"}));
    assert(lamina::program::terminal_engine_fatal({"DONE", "engine_fatal=1"}));
    try {
        lamina::throw_terminal_error(lamina::json{{"finish", "nonfinite"}, {"engine_fatal", true},
                                                 {"error_message", numerical}});
        assert(false);
    } catch (const lamina::EngineNonFinite& e) { assert(e.engine_fatal && e.what() == numerical); }
    lamina::throw_terminal_error(lamina::json{{"finish", "length"}});
    lamina::throw_terminal_error(lamina::json{{"finish", "cancel"}});
    std::puts("PASS terminal protocol: original numerical errors and generic peer aborts stay distinct; malformed fields refuse");
}
