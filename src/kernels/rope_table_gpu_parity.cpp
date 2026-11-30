// The opt-in precise table through decode and prompt kernels, including 262K and M-RoPE positions.
// This needs CUDA. The separate rope_table_test validates the host builder without CUDA.
#include "lamina/kernels/rope.hpp"
#include "lamina/kernels/native_rope.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/prefill/kernels.hpp"
#include "parity.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using namespace lamina::kernels;
    constexpr int nr = 64, half = 32, width = 256, heads = 2, end = 262145;
    int bad = 0;
    cudaStream_t stream;
    check(cudaStreamCreate(&stream), "stream");
    float *dc = nullptr, *ds = nullptr, *dx = nullptr, *dp = nullptr;
    int32_t *dpos = nullptr, *dmt = nullptr;
    check(cudaMalloc(&dc, (size_t) end * half * 4), "cos");
    check(cudaMalloc(&ds, (size_t) end * half * 4), "sin");
    check(cudaMalloc(&dx, heads * width * 4), "decode");
    check(cudaMalloc(&dp, heads * width * 4), "prompt");
    check(cudaMalloc(&dpos, heads * sizeof(int32_t)), "pos");
    check(cudaMalloc(&dmt, 3 * sizeof(int32_t)), "mrope");
    for (RopeScalingType type : {RopeScalingType::None, RopeScalingType::Linear, RopeScalingType::YaRN}) {
        RopeScaling sc;
        sc.type = type;
        sc.factor = type == RopeScalingType::None ? 1 : 4;
        sc.ext_factor = type == RopeScalingType::YaRN ? 1 : 0;
        std::vector<float> c((size_t) end * half), s(c.size());
        build_rope_table(nr, sc, end, c.data(), s.data());
        check(cudaMemcpy(dc, c.data(), c.size() * 4, cudaMemcpyHostToDevice), "cos up");
        check(cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice), "sin up");
        rope_table_set(dc, ds, end, sc);
        RopeTab rt;
        if (rope_mode(sc, rt) != 1) {
            std::fprintf(stderr, "precise table inactive: run with LAMINA_ROPE_TABLE=1\n");
            return 1;
        }
        for (int p : {0, 32767, 32768, 131071, 262143, 262144}) {
            for (bool image : {false, true}) {
                // The image cell has three different rotary positions, all within the registered table.
                const int32_t mt[3] = {p, std::max(0, p - 3), std::max(0, p - 7)};
                check(cudaMemcpy(dmt, mt, sizeof mt, cudaMemcpyHostToDevice), "mrope up");
                mrope_table_set(image ? dmt : nullptr);
                const int32_t pos[heads] = {image ? 0 : p, image ? 0 : p};
                check(cudaMemcpy(dpos, pos, sizeof pos, cudaMemcpyHostToDevice), "pos up");
                std::vector<float> x(heads * width), ref(x.size());
                for (size_t i = 0; i < x.size(); ++i) x[i] = (float) ((int) (i % 31) - 15) * 0.0625f;
                ref = x;
                for (int h = 0; h < heads; ++h)
                    for (int pair = 0; pair < half; ++pair) {
                        const size_t at = (size_t) (image ? mt[pair % 3] : p) * half + pair;
                        const float a = x[h * width + pair], b = x[h * width + half + pair];
                        ref[h * width + pair] = a * c[at] - b * s[at];
                        ref[h * width + half + pair] = a * s[at] + b * c[at];
                    }
                check(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "decode up");
                check(cudaMemcpy(dp, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "prompt up");
                native_rope_apply_tokens(dx, dx, heads, width, nr, sc, dpos, heads, heads, stream);
                lamina::prefill::rope(dp, 1, heads, width, heads * width, image ? 0 : p, sc, stream);
                check(cudaStreamSynchronize(stream), "rotate");
                for (float* output : {dx, dp}) {
                    std::vector<float> got(x.size());
                    check(cudaMemcpy(got.data(), output, got.size() * 4, cudaMemcpyDeviceToHost), "output");
                    for (size_t i = 0; i < got.size(); ++i) {
                        const float tolerance = i % width < nr ? 4e-7f : 0;
                        if (!std::isfinite(got[i]) || std::fabs(got[i] - ref[i]) > tolerance) ++bad;
                    }
                }
            }
        }
    }
    mrope_table_set(nullptr);
    rope_table_set(nullptr, nullptr, 0, RopeScaling{});
    for (float* p : {dc, ds, dx, dp}) cudaFree(p);
    cudaFree(dpos);
    cudaFree(dmt);
    cudaStreamDestroy(stream);
    std::printf("rope_table_gpu_parity: %d failures (decode/prompt; none/linear/YaRN; text/image; through 262144)\n", bad);
    return bad ? 1 : 0;
}
