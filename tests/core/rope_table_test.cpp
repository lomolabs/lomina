// CPU-only coverage of precise RoPE tables at short and 262K positions, including elastic chunks.
#include "lamina/kernels/rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
    using namespace lamina::kernels;
    constexpr int nr = 64, half = nr / 2, end = 262145;
    int bad = 0;
    for (RopeScalingType type : {RopeScalingType::None, RopeScalingType::Linear, RopeScalingType::YaRN}) {
        RopeScaling sc;
        sc.type = type;
        sc.factor = type == RopeScalingType::None ? 1 : 4;
        sc.ext_factor = type == RopeScalingType::YaRN ? 1 : 0;
        std::vector<float> c((size_t) end * half), s(c.size());
        build_rope_table(nr, sc, end, c.data(), s.data());
        double worst = 0;
        for (int p : {0, 1, 32767, 32768, 131071, 262143, 262144}) {
            for (int i = 0; i < half; ++i) {
                // Independent long-double formula; the configured YaRN ramp is intentionally FP32.
                const long double inv = std::pow((long double) sc.freq_base, -(long double) i / half);
                const long double extrap = p * inv;
                long double angle = extrap;
                long double mag = 1;
                if (type != RopeScalingType::None) {
                    const long double fs = sc.freq_scale();
                    angle = fs * extrap;
                    if (sc.ext_factor != 0) {
                        double cd[2];
                        sc.corr_dims(nr, cd);
                        const float lo = (float) cd[0], hi = (float) cd[1];
                        const float ratio = ((float) i - lo) / std::max(0.001f, hi - lo);
                        const double ramp = (1.0f - std::clamp(ratio, 0.0f, 1.0f)) * sc.ext_factor;
                        angle = fs * extrap * (1 - ramp) + extrap * ramp;
                        mag = sc.attn_factor * (1 + 0.1L * std::log(1 / fs));
                    } else mag = sc.attn_factor;
                }
                const float ec = (float) (std::cos(angle) * mag), es = (float) (std::sin(angle) * mag);
                const size_t at = (size_t) p * half + i;
                const double error = std::max(std::fabs((double) c[at] - ec), std::fabs((double) s[at] - es));
                worst = std::max(worst, error);
                if (!std::isfinite(c[at]) || !std::isfinite(s[at]) || error > 3e-7) ++bad;
            }
        }
        for (auto range : {std::pair{0, 255}, std::pair{32760, 32777}, std::pair{262128, end}}) {
            const size_t count = (size_t) (range.second - range.first) * half;
            std::vector<float> cc(count), ss(count);
            build_rope_table(nr, sc, range.second, cc.data(), ss.data(), range.first);
            bad += std::memcmp(cc.data(), c.data() + (size_t) range.first * half, count * sizeof(float)) != 0;
            bad += std::memcmp(ss.data(), s.data() + (size_t) range.first * half, count * sizeof(float)) != 0;
        }
        std::printf("RoPE %s: positions 0..262144, reference max abs %.3g; elastic chunks bitwise\n",
                    type == RopeScalingType::None ? "none" : type == RopeScalingType::Linear ? "linear" : "YaRN", worst);
    }
    std::printf("rope_table_test: %d failures\n", bad);
    return bad ? 1 : 0;
}
