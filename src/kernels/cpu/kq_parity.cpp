// src/kernels/cpu/kq_parity.cpp - kq_avx2.cpp's rows against ggml-cpu's own vec_dot, bit for bit: every format it
// computes (Q6_K, Q4_K and Q8_0 at UD-Q6_K_XL's gate/up width, Q8_0 and Q5_1 at its down width), 1-8 tokens, with
// the prefetch off and at LAMINA_KQ_PREFETCH's distance, and the gate/up rows' SwiGLU both ways (--expert-math exact
// and fast).  Random weights quantized by ggml, activations quantized by ggml-cpu's from_float.  No GPU, no model.
//
//     kq_parity
//     kq_parity --bench    one thread streaming 2 GiB of Q6_K gate/up rows from DRAM: ggml's dot, the kernel, and the
//                          kernel prefetching 2-8 KiB ahead (a P920, local / interleaved: ggml 6.5 / 5.5 GB/s, 4 KiB
//                          ahead 9.5 / 8.3)
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/kq_avx2.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = lamina::kernels::cpu;

namespace {

std::vector<float> gauss(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> d(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

int check(int type, int n, std::mt19937& rng) {
    const int R = 48, T = 8;
    const ggml_type_traits_cpu* tc = ggml_get_type_traits_cpu((ggml_type) type);
    const ggml_type at = tc->vec_dot_type;
    const size_t row = ggml_row_size((ggml_type) type, n), arow = ggml_row_size(at, n);
    // [gate R rows | up R rows]: the gate/up blob layout; the plain-rows check reads the first R
    std::vector<uint8_t> blob((size_t) 2 * R * row);
    {
        const std::vector<float> w = gauss(rng, (size_t) 2 * R * n, 0.05f);
        ggml_quantize_chunk((ggml_type) type, w.data(), blob.data(), 0, 2 * R, n, nullptr);
    }
    std::vector<std::vector<uint8_t>> acts((size_t) T, std::vector<uint8_t>(arow));
    std::vector<const void*> act((size_t) T);
    for (int t = 0; t < T; ++t) {
        const std::vector<float> x = gauss(rng, (size_t) n, 1.f + 0.5f * (float) t);
        ggml_get_type_traits_cpu(at)->from_float(x.data(), acts[(size_t) t].data(), n);
        act[(size_t) t] = acts[(size_t) t].data();
    }
    // ggml's answer, per row and token
    std::vector<float> ref((size_t) 2 * R * T);
    for (int r = 0; r < 2 * R; ++r)
        for (int t = 0; t < T; ++t)
            tc->vec_dot(n, &ref[(size_t) r * T + t], 0, blob.data() + (size_t) r * row, 0, act[(size_t) t], 0, 1);
    int bad = 0;
    for (const size_t pf : {(size_t) 0, (size_t) 4096, (size_t) 16384}) {   // (the distance never changes a bit)
        cpu::kq256_set_prefetch(pf);
        for (const int nt : {1, 2, 3, 5, 8}) {
            std::vector<std::vector<float>> out((size_t) nt, std::vector<float>((size_t) R, NAN));
            std::vector<float*> op((size_t) nt);
            for (int t = 0; t < nt; ++t) op[(size_t) t] = out[(size_t) t].data();
            cpu::kq256_rows(type, blob.data(), row, n, act.data(), nt, op.data(), 0, R);
            for (int r = 0; r < R; ++r)
                for (int t = 0; t < nt; ++t)
                    bad += std::memcmp(&out[(size_t) t][(size_t) r], &ref[(size_t) r * T + t], 4) != 0;
            for (const bool exact : {false, true}) {   // the gate/up rows: ggml's two dots, then native_gu_rows' SwiGLU
                cpu::set_native_exact_swiglu(exact);
                cpu::kq256_gu_rows(type, blob.data(), row, (size_t) R * row, n, act.data(), nt, op.data(), 0, R);
                for (int r = 0; r < R; ++r)
                    for (int t = 0; t < nt; ++t) {
                        const float g = ref[(size_t) r * T + t], u = ref[(size_t) (R + r) * T + t];
                        const float want = exact ? cpu::native_swiglu_exact(g, u) : (g / (1.f + std::exp(-g))) * u;
                        bad += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                    }
            }
        }
    }
    cpu::set_native_exact_swiglu(false);
    cpu::kq256_set_prefetch(0);
    std::printf("  %-8s n=%-5lld %s\n", ggml_type_name((ggml_type) type), (long long) n, bad ? "*** DIFFERS ***" : "bit-exact (1-8 tokens, prefetch 0/4096/16384)");
    return bad ? 1 : 0;
}

void bench() {
    const int n = 2560, R = 1000000 / 2 * 2;   // ~2.1 GB of Q6_K rows
    const size_t row = ggml_row_size(GGML_TYPE_Q6_K, n);
    std::mt19937 rng(3);
    std::vector<uint8_t> tile((size_t) 256 * row);
    {
        const std::vector<float> w = gauss(rng, (size_t) 256 * n, 0.05f);
        ggml_quantize_chunk(GGML_TYPE_Q6_K, w.data(), tile.data(), 0, 256, n, nullptr);
    }
    std::vector<uint8_t> blob((size_t) R * row);
    for (int r = 0; r < R; r += 256) std::memcpy(blob.data() + (size_t) r * row, tile.data(), (size_t) std::min(256, R - r) * row);
    std::vector<uint8_t> a(ggml_row_size(GGML_TYPE_Q8_K, n));
    const std::vector<float> x = gauss(rng, (size_t) n, 1.f);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data(), n);
    const void* act[1] = {a.data()};
    const ggml_vec_dot_t dot = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    std::vector<float> out((size_t) R / 2);
    float* op[1] = {out.data()};
    auto best = [&](auto&& f) {
        double b = 1e30;
        for (int rep = 0; rep < 3; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            f();
            b = std::min(b, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        return (double) R * row / b / 1e9;
    };
    const double g = best([&] { for (int r = 0; r < R; ++r) dot(n, &out[(size_t) r / 2], 0, blob.data() + (size_t) r * row, 0, a.data(), 0, 1); });
    cpu::kq256_set_prefetch(0);
    const double k0 = best([&] { cpu::kq256_gu_rows(GGML_TYPE_Q6_K, blob.data(), row, (size_t) R / 2 * row, n, act, 1, op, 0, R / 2); });
    std::printf("Q6_K gate/up rows streamed, one token, one thread: ggml %.2f GB/s, kernel %.2f;", g, k0);
    // the fixed list, and LAMINA_KQ_PREFETCH_BYTES's distance when it names another (one thread: the engine's own sweep
    // under the pool's load is an arm with LAMINA_BATCH_STATS's rate per busy thread)
    std::vector<size_t> distances = {2048, 4096, 6144, 8192};
    const size_t env_pf = cpu::kq256_prefetch_from("1", std::getenv("LAMINA_KQ_PREFETCH_BYTES"));
    if (std::find(distances.begin(), distances.end(), env_pf) == distances.end()) distances.push_back(env_pf);
    for (const size_t pf : distances) {
        cpu::kq256_set_prefetch(pf);
        const double k1 = best([&] { cpu::kq256_gu_rows(GGML_TYPE_Q6_K, blob.data(), row, (size_t) R / 2 * row, n, act, 1, op, 0, R / 2); });
        std::printf(" prefetch %zu: %.2f (%.2fx)", pf, k1, k1 / g);
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
#if !LAMINA_X86
    (void) argc;
    (void) argv;
    std::printf("kq_parity: x86-64 only, SKIPPED\n");
    return 0;
#else
    if (!cpu::cpu_avx2_ok()) {
        std::printf("kq_parity: no AVX2, SKIPPED\n");
        return 0;
    }
    // lamina-server sets its config's "env" after start (setenv) and runs the engine in-process: the switch must be read
    // on first use, so set here, after the program started, it has to take effect
    setenv("LAMINA_KQ_PREFETCH", "1", 1);
    const size_t want_pf = cpu::kq256_prefetch_from("1", std::getenv("LAMINA_KQ_PREFETCH_BYTES"));
    if (cpu::kq256_prefetch() != want_pf) {
        std::printf("kq_parity: LAMINA_KQ_PREFETCH=1 set after start was not seen (read at load?)\n");
        return 1;
    }
    {   // LAMINA_KQ_PREFETCH_BYTES's rule
        int rule_bad = 0;
        rule_bad += cpu::kq256_prefetch_from(nullptr, "8192") != 0;
        rule_bad += cpu::kq256_prefetch_from("0", "8192") != 0;
        rule_bad += cpu::kq256_prefetch_from("1", nullptr) != 4096;
        rule_bad += cpu::kq256_prefetch_from("1", "") != 4096;
        rule_bad += cpu::kq256_prefetch_from("1", "8192") != 8192;
        rule_bad += cpu::kq256_prefetch_from("1", "1000") != 960;
        rule_bad += cpu::kq256_prefetch_from("1", "64") != 64;
        rule_bad += cpu::kq256_prefetch_from("1", "65536") != 65536;
        rule_bad += cpu::kq256_prefetch_from("1", "32") != 4096;
        rule_bad += cpu::kq256_prefetch_from("1", "70000") != 4096;
        rule_bad += cpu::kq256_prefetch_from("1", "8k") != 4096;
        std::printf("  %-40s %s (in use: %zu bytes)\n", "LAMINA_KQ_PREFETCH_BYTES rule", rule_bad ? "*** NO ***" : "yes",
                    cpu::kq256_prefetch());
        if (rule_bad) return 1;
    }
    ggml_cpu_init();
    if (argc > 1 && std::string(argv[1]) == "--bench") { bench(); return 0; }
    std::mt19937 rng(7);
    int bad = 0;
    bad += check(GGML_TYPE_Q6_K, 2560, rng);
    bad += check(GGML_TYPE_Q4_K, 2560, rng);
    bad += check(GGML_TYPE_Q8_0, 2560, rng);
    bad += check(GGML_TYPE_Q8_0, 640, rng);
    bad += check(GGML_TYPE_Q5_1, 640, rng);
    std::printf("\nkq_parity: %d failures\n", bad);
    return bad ? 1 : 0;
#endif
}
