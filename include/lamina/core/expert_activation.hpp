#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace lamina::core {

// GGML activation types, not weight types. Q8_0 carries one fp16 scale and
// 32 signed codes; Q8_1 additionally carries a fp16 sum. They are not aliases.
inline int64_t expert_activation_row_bytes(int activation, int64_t width) {
    if (width <= 0 || width % 32 != 0)
        throw std::invalid_argument("expert activation width must contain whole blocks");
    if (activation == 15) {
        if (width % 256 != 0)
            throw std::invalid_argument("Q8_K activation width must contain whole blocks");
        return width / 256 * 292;
    }
    if (activation == 8) return width / 32 * 34;
    if (activation == 9) return width / 32 * 36;
    throw std::invalid_argument("unsupported expert activation contract");
}

struct ExpertActivationRows {
    const uint8_t* data = nullptr;
    int64_t stride = 0;
};

inline ExpertActivationRows secondary_activation_rows(int activation, int64_t width,
                                                      ExpertActivationRows q8k,
                                                      ExpertActivationRows q80,
                                                      ExpertActivationRows q81) {
    const int64_t bytes = expert_activation_row_bytes(activation, width);
    const ExpertActivationRows rows = activation == 15 ? q8k : activation == 8 ? q80 : q81;
    if (rows.data == nullptr || rows.stride < bytes)
        throw std::invalid_argument("expert activation rows do not match their contract");
    return rows;
}

// A synchronous snapshot into SecondGpu's own pinned staging. The producer's
// native CPU rows can be reused once this returns; the previous GPU submission
// must already have completed before that staging is reused.
inline void copy_expert_activation_rows(uint8_t* destination, int capacity_rows,
                                       ExpertActivationRows source, int rows,
                                       int activation, int64_t width) {
    const int64_t bytes = expert_activation_row_bytes(activation, width);
    if (destination == nullptr || source.data == nullptr || source.stride < bytes ||
        rows < 1 || rows > capacity_rows)
        throw std::invalid_argument("expert activation copy exceeds its row bounds");
    for (int row = 0; row < rows; ++row)
        std::memcpy(destination + int64_t(row) * bytes,
                    source.data + int64_t(row) * source.stride, size_t(bytes));
}

}  // namespace lamina::core
