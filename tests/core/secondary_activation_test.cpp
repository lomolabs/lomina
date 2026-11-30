#include "lamina/core/expert_activation.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace lamina::core;

namespace {
void need(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

template<class Function> void refuses(Function function) {
    try {
        function();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid activation transport was accepted");
}

void formats_and_selection() {
    need(expert_activation_row_bytes(8, 2560) == 2720, "Q8_0 row bytes");
    need(expert_activation_row_bytes(9, 2560) == 2880, "Q8_1 row bytes");
    need(expert_activation_row_bytes(15, 2560) == 2920, "Q8_K row bytes");
    std::array<uint8_t, 4096> native{}, q81{}, q8k{};
    for (int type : {8, 9, 15}) {
        const auto rows = secondary_activation_rows(type, 2560,
            {q8k.data(), 2928}, {native.data(), 4096}, {q81.data(), 2880});
        need(rows.data == (type == 8 ? native.data() : type == 9 ? q81.data() : q8k.data()),
             "selected a different activation contract");
        need(rows.stride == (type == 8 ? 4096 : type == 9 ? 2880 : 2928), "lost source stride");
    }
}

void q81_is_not_q80() {
    // Two valid finite Q8_1 blocks. The first has d=1, s=253 and
    // codes[30:32]={0,126}. A Q8_0 reader steps34 bytes, interpreting those
    // last two codes as its next fp16 scale0x7e00 (NaN), not the next d=1.
    std::array<uint8_t, 72> q81{};
    q81[1] = q81[37] = 0x3c;
    q81[2] = 0xe8;
    q81[3] = 0x5b;
    q81[4] = 127;
    q81[35] = 126;
    std::array<uint8_t, 68> q80{};
    q80[1] = q80[35] = 0x3c;
    q80[2] = 127;
    q80[33] = 126;
    const uint16_t wrong_scale = uint16_t(q81[34]) | uint16_t(uint16_t(q81[35]) << 8);
    need(wrong_scale == 0x7e00, "PUBLIC malformed-scale discriminator");
    const auto selected = secondary_activation_rows(8, 64, {}, {q80.data(), 68}, {q81.data(), 72});
    std::array<uint8_t, 68> copied{};
    copy_expert_activation_rows(copied.data(), 1, selected, 1, 8, 64);
    need(copied == q80, "Q8_0 transport copied Q8_1 bytes");
    need(copied[34] == 0 && copied[35] == 0x3c, "second Q8_0 scale was corrupted");
}

void padded_rows_and_lifetime() {
    for (int type : {8, 9, 15}) {
        const size_t bytes = size_t(expert_activation_row_bytes(type, 2560));
        for (int rows : {1, 2, 4, 8}) {
            std::vector<uint8_t> source(size_t(rows) * 4096, 0xef);
            for (int row = 0; row < rows; ++row)
                for (size_t column = 0; column < bytes; ++column)
                    source[size_t(row) * 4096 + column] = uint8_t((column + size_t(row) * 17) % 251);
            std::vector<uint8_t> target(size_t(rows) * bytes + 32, 0xcc);
            copy_expert_activation_rows(target.data(), rows, {source.data(), 4096}, rows, type, 2560);
            for (int row = 0; row < rows; ++row)
                need(std::equal(source.begin() + int64_t(row) * 4096,
                                source.begin() + int64_t(row) * 4096 + int64_t(bytes),
                                target.begin() + int64_t(row) * int64_t(bytes)), "row copy/stride changed");
            need(std::all_of(target.end() - 32, target.end(), [](uint8_t v) { return v == 0xcc; }),
                 "transport wrote beyond row capacity");
            const auto snapshot = target;
            std::fill(source.begin(), source.end(), 0);
            need(target == snapshot, "staging still aliases the producer's lifetime");
        }
    }
}

void malformed_rows_refuse() {
    std::array<uint8_t, 4096> source{}, target{};
    refuses([] { expert_activation_row_bytes(8, 33); });
    refuses([] { expert_activation_row_bytes(15, 32); });
    refuses([] { expert_activation_row_bytes(10, 2560); });
    refuses([] { secondary_activation_rows(8, 2560, {}, {}, {}); });
    refuses([&] { secondary_activation_rows(8, 2560, {}, {source.data(), 2719}, {}); });
    refuses([&] { copy_expert_activation_rows(nullptr, 1, {source.data(), 4096}, 1, 8, 2560); });
    refuses([&] { copy_expert_activation_rows(target.data(), 1, {nullptr, 4096}, 1, 8, 2560); });
    refuses([&] { copy_expert_activation_rows(target.data(), 1, {source.data(), 2719}, 1, 8, 2560); });
    refuses([&] { copy_expert_activation_rows(target.data(), 1, {source.data(), 4096}, 2, 8, 2560); });
    refuses([&] { copy_expert_activation_rows(target.data(), 1, {source.data(), 4096}, 0, 8, 2560); });
}
}

int main() {
    try {
        formats_and_selection();
        q81_is_not_q80();
        padded_rows_and_lifetime();
        malformed_rows_refuse();
        std::cout << "secondary activation transport: PASS (Q8_0/Q8_1/Q8_K,1/2/4/8 rows)\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
