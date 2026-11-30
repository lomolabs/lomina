#pragma once
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

namespace lamina::program {
inline bool terminal_engine_fatal(const std::vector<std::string>& fields) {
    return std::find(fields.begin(), fields.end(), "engine_fatal=1") != fields.end();
}
// One whitespace-free field on a request's own DONE/BDONE. Never infer failure kind from message text.
inline std::string terminal_error_hex(std::string_view message) {
    constexpr char digits[] = "0123456789abcdef";
    std::string out; out.reserve(message.size() * 2);
    for (const unsigned char c : message) { out += digits[c >> 4]; out += digits[c & 15]; }
    return out;
}
inline std::string terminal_error_message(const std::vector<std::string>& fields) {
    constexpr std::string_view key = "error_hex=";
    for (const auto& field : fields) {
        if (field.rfind(key, 0) != 0) continue;
        const auto hex = std::string_view(field).substr(key.size());
        if (hex.size() % 2 || hex.size() > 8192) return {};
        const auto value = [](char c) { return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1; };
        std::string result;
        for (size_t i = 0; i < hex.size(); i += 2) {
            const int a = value(hex[i]), b = value(hex[i + 1]);
            if (a < 0 || b < 0) return {};
            result += (char) (16 * a + b);
        }
        return result;
    }
    return {};
}
} // namespace lamina::program
