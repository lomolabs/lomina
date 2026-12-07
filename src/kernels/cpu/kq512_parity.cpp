// src/kernels/cpu/kq512_parity.cpp - kq_avx512.cpp's rows against ggml-cpu's own vec_dot, bit for bit, and their speed.
// No GPU.  Exit 77 (skip) on a CPU without AVX-512 F/BW/DQ/VL.
//
//     kq512_parity                 random blocks: Q4_K, Q5_K, Q6_K at n = 2048, 512 and 2560, weights quantized by ggml
//                                  and raw random bytes, activations from ggml's Q8_K quantizer and raw random bytes;
//                                  both widths, 1-8 tokens, prefetch 0 and 4096, the gate/up rows' SwiGLU both ways;
//                                  then native_gu_rows / native_down_rows (the engine's dispatch) against ggml's loop
//     kq512_parity --model GGUF [--experts N] [--layers a-b]
//                                  a model's own routed experts (read-only, pread; N per layer, default 3): the whole
//                                  expert (gate/up, SwiGLU, the Q8_K of h, down) both ways, bit for bit
//     kq512_parity --bench [--cpus 36,37,38,39] [--secs S] [--reps R] [--nt 1,2] [--mib M] [--pf 0,4096]
//                          [--widths 256,512] [--no-kq256]
//                                  the pool's work shape (75-row gate/up and 300-row down ranges of random experts in an
//                                  M MiB arena, default 2048: run it under `numactl --interleave=all` like the pool)
//                                  on one thread and on all the CPUs given, the arms interleaved R times; rows/s,
//                                  GB/s and the cores' effective GHz (perf cycles over wall time) per arm
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/cpu/kq_avx2.hpp"
#include "lamina/kernels/cpu/kq_avx512.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)   // --model (pread) and --bench (perf counters, affinity, mmap): Linux only
#include <fcntl.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace cpu = lamina::kernels::cpu;

namespace {

constexpr int T = 8;

std::vector<float> gauss(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> d(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
uint16_t f2h(float f) { return ggml_fp32_to_fp16(f); }
const ggml_type_traits_cpu* tr(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }
bool same(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

// raw random bytes for a K-quant row, with every fp16 scale a normal number (a NaN or a subnormal there tests nothing)
void raw_blocks(int type, uint8_t* p, int nrows, int n, std::mt19937& rng) {
    const size_t row = ggml_row_size((ggml_type) type, n), bs = ggml_type_size((ggml_type) type);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> sc(0.0005f, 0.05f);
    for (size_t i = 0; i < row * (size_t) nrows; ++i) p[i] = (uint8_t) byte(rng);
    for (size_t b = 0; b < row * (size_t) nrows / bs; ++b) {
        uint8_t* blk = p + b * bs;
        const uint16_t d = f2h(sc(rng)), m = f2h(sc(rng));
        if (type == GGML_TYPE_Q6_K) std::memcpy(blk + bs - 2, &d, 2);     // ql, qh, scales, d
        else { std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &m, 2); }    // d, dmin first
    }
}
// raw random Q8_K activations: any qs (-128 included) and bsums, a sane d
void raw_q8k(uint8_t* p, int n, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> d(0.001f, 0.1f);
    for (int b = 0; b < n / 256; ++b) {
        uint8_t* blk = p + (size_t) b * 292;
        for (int i = 4; i < 292; ++i) blk[i] = (uint8_t) byte(rng);
        const float v = d(rng);
        std::memcpy(blk, &v, 4);
    }
}

struct Case {
    int type, n;
    bool raw_w, raw_a;
};

// ggml's answers for R gate + R up rows and T tokens, then the kernel's for every mode, width, group size
int check(const Case& c, std::mt19937& rng, int q5k_fma) {
    const int R = 40;
    const size_t row = ggml_row_size((ggml_type) c.type, c.n), arow = ggml_row_size(GGML_TYPE_Q8_K, c.n);
    std::vector<uint8_t> blob((size_t) 2 * R * row);
    if (c.raw_w) raw_blocks(c.type, blob.data(), 2 * R, c.n, rng);
    else {
        const std::vector<float> w = gauss(rng, (size_t) 2 * R * c.n, 0.05f);
        ggml_quantize_chunk((ggml_type) c.type, w.data(), blob.data(), 0, 2 * R, c.n, nullptr);
    }
    std::vector<std::vector<uint8_t>> acts((size_t) T, std::vector<uint8_t>(arow));
    std::vector<const void*> act((size_t) T);
    for (int t = 0; t < T; ++t) {
        if (c.raw_a) raw_q8k(acts[(size_t) t].data(), c.n, rng);
        else {
            std::vector<float> x = gauss(rng, (size_t) c.n, 0.3f + 0.7f * (float) t);
            if (t % 3 == 2) x[(size_t) (t * 37) % (size_t) c.n] = 40.f;   // an outlier
            tr(GGML_TYPE_Q8_K)->from_float(x.data(), acts[(size_t) t].data(), c.n);
        }
        act[(size_t) t] = acts[(size_t) t].data();
    }
    std::vector<float> ref((size_t) 2 * R * T);
    for (int r = 0; r < 2 * R; ++r)
        for (int t = 0; t < T; ++t)
            tr(c.type)->vec_dot(c.n, &ref[(size_t) r * T + t], 0, blob.data() + (size_t) r * row, 0, act[(size_t) t], 0, 1);
    int bad = 0, checks = 0;
    for (const int width : {512, 256})
        for (const size_t pf : {(size_t) 0, (size_t) 4096})
            for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
                cpu::Kq512Mode m;
                m.width = width;
                m.q5k_fma = q5k_fma;
                m.prefetch = pf;
                std::vector<std::vector<float>> out((size_t) nt, std::vector<float>((size_t) R, NAN));
                std::vector<float*> op((size_t) nt);
                for (int t = 0; t < nt; ++t) op[(size_t) t] = out[(size_t) t].data();
                // a token offset, so groups other than the first T tokens are used too
                const int t0 = (T - nt) / 2;
                cpu::kq512_rows(c.type, m, blob.data(), row, c.n, act.data() + t0, nt, op.data(), 0, R);
                for (int r = 0; r < R; ++r)
                    for (int t = 0; t < nt; ++t, ++checks)
                        bad += !same(out[(size_t) t][(size_t) r], ref[(size_t) r * T + t0 + t]);
                for (const bool exact : {false, true}) {
                    cpu::set_native_exact_swiglu(exact);
                    cpu::kq512_gu_rows(c.type, m, blob.data(), row, (size_t) R * row, c.n, act.data() + t0, nt, op.data(), 3, R);
                    for (int r = 3; r < R; ++r)
                        for (int t = 0; t < nt; ++t, ++checks) {
                            const float g = ref[(size_t) r * T + t0 + t], u = ref[(size_t) (R + r) * T + t0 + t];
                            const float want = exact ? cpu::native_swiglu_exact(g, u) : (g / (1.f + std::exp(-g))) * u;
                            bad += !same(out[(size_t) t][(size_t) r], want);
                        }
                }
                cpu::set_native_exact_swiglu(false);
            }
    std::printf("  %-5s n=%-5d w:%-6s a:%-6s %s (%d values)\n", ggml_type_name((ggml_type) c.type), c.n,
                c.raw_w ? "raw" : "ggml", c.raw_a ? "raw" : "ggml", bad ? "*** DIFFERS ***" : "bit-exact", checks);
    if (bad) std::printf("    %d of %d differ\n", bad, checks);
    return bad ? 1 : 0;
}

// the engine's own entry points (whatever LAMINA_NO_KQ512 / LAMINA_KQ512_WIDTH select) against ggml's per-token loop
int check_dispatch(int gu_type, int d_type, std::mt19937& rng) {
    const int64_t ne = 2048, nf = 512;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu_type, d_type, ne, nf, f, err)) { std::printf("  native_fmt: %s\n", err.c_str()); return 1; }
    std::vector<uint8_t> blob(f.bytes);
    {
        const std::vector<float> w = gauss(rng, (size_t) (2 * nf * ne), 0.05f);
        ggml_quantize_chunk((ggml_type) gu_type, w.data(), blob.data(), 0, 2 * nf, ne, nullptr);
        const std::vector<float> wd = gauss(rng, (size_t) (ne * nf), 0.05f);
        ggml_quantize_chunk((ggml_type) d_type, wd.data(), blob.data() + f.down_off, 0, ne, nf, nullptr);
    }
    int bad = 0;
    for (const int nt : {1, 2, 5, 8}) {
        std::vector<std::vector<uint8_t>> a((size_t) nt, std::vector<uint8_t>(f.act_bytes)), hq((size_t) nt, std::vector<uint8_t>(f.h_bytes));
        std::vector<const void*> ap((size_t) nt), hp((size_t) nt);
        std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) nf)), out((size_t) nt, std::vector<float>((size_t) ne));
        std::vector<float*> ffp((size_t) nt), op((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            const std::vector<float> x = gauss(rng, (size_t) ne, 1.f);
            cpu::native_quant_act(f, x.data(), a[(size_t) t].data());
            ap[(size_t) t] = a[(size_t) t].data();
            ffp[(size_t) t] = ff[(size_t) t].data();
            op[(size_t) t] = out[(size_t) t].data();
        }
        cpu::native_gu_rows(f, blob.data(), ap.data(), nt, ffp.data(), 0, (int) nf);
        for (int t = 0; t < nt; ++t) {
            cpu::native_quant_h(f, ff[(size_t) t].data(), hq[(size_t) t].data());
            hp[(size_t) t] = hq[(size_t) t].data();
        }
        cpu::native_down_rows(f, blob.data(), hp.data(), nt, op.data(), 0, (int) ne);
        // ggml's loop (native_gu_rows' fallback), the same h quantizer
        for (int t = 0; t < nt; ++t) {
            std::vector<float> h((size_t) nf);
            for (int r = 0; r < nf; ++r) {
                float g = 0.f, u = 0.f;
                tr(gu_type)->vec_dot((int) ne, &g, 0, blob.data() + (size_t) r * f.gu_row, 0, ap[(size_t) t], 0, 1);
                tr(gu_type)->vec_dot((int) ne, &u, 0, blob.data() + f.up_off + (size_t) r * f.gu_row, 0, ap[(size_t) t], 0, 1);
                h[(size_t) r] = (g / (1.f + std::exp(-g))) * u;
                bad += !same(h[(size_t) r], ff[(size_t) t][(size_t) r]);
            }
            std::vector<uint8_t> q(f.h_bytes);
            cpu::native_quant_h(f, h.data(), q.data());
            for (int r = 0; r < ne; ++r) {
                float s = 0.f;
                tr(d_type)->vec_dot((int) nf, &s, 0, blob.data() + f.down_off + (size_t) r * f.d_row, 0, q.data(), 0, 1);
                bad += !same(s, out[(size_t) t][(size_t) r]);
            }
        }
    }
    std::printf("  native_gu_rows / native_down_rows %s/%s (1, 2, 5, 8 tokens): %s\n", ggml_type_name((ggml_type) gu_type),
                ggml_type_name((ggml_type) d_type), bad ? "*** DIFFERS ***" : "bit-exact against ggml's loop");
    return bad ? 1 : 0;
}

#if defined(__linux__)
// ---------------------------------------------------------------- --model: a GGUF's own expert rows (read-only)
int check_model(const char* path, int n_exp, int l0, int l1, int q5k_fma) {
    ggml_context* meta = nullptr;
    gguf_init_params gp;
    gp.no_alloc = true;
    gp.ctx = &meta;
    gguf_context* g = gguf_init_from_file(path, gp);
    if (g == nullptr) { std::printf("cannot read %s\n", path); return 1; }
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { std::printf("cannot open %s\n", path); return 1; }
    const size_t data0 = gguf_get_data_offset(g);
    std::mt19937 rng(11);
    int bad_total = 0, layers = 0, experts = 0;
    long long values = 0;
    for (int L = l0; L <= l1; ++L) {
        const std::string pre = "blk." + std::to_string(L) + ".ffn_";
        ggml_tensor* tg = ggml_get_tensor(meta, (pre + "gate_exps.weight").c_str());
        ggml_tensor* tu = ggml_get_tensor(meta, (pre + "up_exps.weight").c_str());
        ggml_tensor* td = ggml_get_tensor(meta, (pre + "down_exps.weight").c_str());
        if (tg == nullptr || tu == nullptr || td == nullptr) continue;
        const int gt = (int) tg->type, dt = (int) td->type;
        const int ne = (int) tg->ne[0], nf = (int) tg->ne[1], nx = (int) tg->ne[2];
        if (!cpu::kq512_supported(gt) || !cpu::kq512_supported(dt) || tu->type != tg->type) {
            std::printf("  layer %d: %s/%s not this kernel's, skipped\n", L, ggml_type_name(tg->type), ggml_type_name(td->type));
            continue;
        }
        const size_t gu_row = ggml_row_size(tg->type, ne), d_row = ggml_row_size(td->type, nf);
        const size_t gsz = gu_row * (size_t) nf, dsz = d_row * (size_t) ne;
        const size_t og = data0 + gguf_get_tensor_offset(g, gguf_find_tensor(g, (pre + "gate_exps.weight").c_str()));
        const size_t ou = data0 + gguf_get_tensor_offset(g, gguf_find_tensor(g, (pre + "up_exps.weight").c_str()));
        const size_t od = data0 + gguf_get_tensor_offset(g, gguf_find_tensor(g, (pre + "down_exps.weight").c_str()));
        std::vector<uint8_t> blob(2 * gsz + dsz);
        int bad = 0;
        for (int k = 0; k < n_exp; ++k) {
            const int e = (int) ((uint64_t) (k * 2654435761u + (unsigned) L * 97u) % (uint64_t) nx);
            if (pread(fd, blob.data(), gsz, (off_t) (og + (size_t) e * gsz)) != (ssize_t) gsz ||
                pread(fd, blob.data() + gsz, gsz, (off_t) (ou + (size_t) e * gsz)) != (ssize_t) gsz ||
                pread(fd, blob.data() + 2 * gsz, dsz, (off_t) (od + (size_t) e * dsz)) != (ssize_t) dsz) {
                std::printf("  layer %d expert %d: short read\n", L, e);
                return 1;
            }
            // T tokens: hidden-state-like activations (unit scale, a few large channels), quantized as the engine does
            std::vector<std::vector<uint8_t>> a((size_t) T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, ne)));
            std::vector<const void*> ap((size_t) T);
            for (int t = 0; t < T; ++t) {
                std::vector<float> x = gauss(rng, (size_t) ne, 1.f);
                for (int o = 0; o < 4; ++o) x[(size_t) ((t * 131 + o * 509) % ne)] *= 30.f;
                tr(GGML_TYPE_Q8_K)->from_float(x.data(), a[(size_t) t].data(), ne);
                ap[(size_t) t] = a[(size_t) t].data();
            }
            // ggml: gate, up, SwiGLU (fast), Q8_K of h, down
            std::vector<float> hr((size_t) T * nf), outr((size_t) T * ne);
            std::vector<std::vector<uint8_t>> hq((size_t) T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, nf)));
            std::vector<const void*> hp((size_t) T);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < nf; ++r) {
                    float gv = 0.f, uv = 0.f;
                    tr(gt)->vec_dot(ne, &gv, 0, blob.data() + (size_t) r * gu_row, 0, ap[(size_t) t], 0, 1);
                    tr(gt)->vec_dot(ne, &uv, 0, blob.data() + gsz + (size_t) r * gu_row, 0, ap[(size_t) t], 0, 1);
                    hr[(size_t) t * nf + r] = (gv / (1.f + std::exp(-gv))) * uv;
                }
                tr(GGML_TYPE_Q8_K)->from_float(hr.data() + (size_t) t * nf, hq[(size_t) t].data(), nf);
                hp[(size_t) t] = hq[(size_t) t].data();
                for (int r = 0; r < ne; ++r)
                    tr(dt)->vec_dot(nf, &outr[(size_t) t * ne + r], 0, blob.data() + 2 * gsz + (size_t) r * d_row, 0, hp[(size_t) t], 0, 1);
            }
            for (const int width : {512, 256})
                for (const int nt : {1, 3, 8}) {
                    cpu::Kq512Mode m;
                    m.width = width;
                    m.q5k_fma = q5k_fma;
                    std::vector<float> h((size_t) nt * nf, NAN), out((size_t) nt * ne, NAN);
                    std::vector<float*> hpp((size_t) nt), op((size_t) nt);
                    for (int t = 0; t < nt; ++t) { hpp[(size_t) t] = h.data() + (size_t) t * nf; op[(size_t) t] = out.data() + (size_t) t * ne; }
                    cpu::kq512_gu_rows(gt, m, blob.data(), gu_row, gsz, ne, ap.data(), nt, hpp.data(), 0, nf);
                    std::vector<std::vector<uint8_t>> q((size_t) nt, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, nf)));
                    std::vector<const void*> qp((size_t) nt);
                    for (int t = 0; t < nt; ++t) {
                        tr(GGML_TYPE_Q8_K)->from_float(hpp[(size_t) t], q[(size_t) t].data(), nf);
                        qp[(size_t) t] = q[(size_t) t].data();
                    }
                    cpu::kq512_rows(dt, m, blob.data() + 2 * gsz, d_row, nf, qp.data(), nt, op.data(), 0, ne);
                    for (int t = 0; t < nt; ++t) {
                        for (int r = 0; r < nf; ++r) bad += !same(h[(size_t) t * nf + r], hr[(size_t) t * nf + r]);
                        for (int r = 0; r < ne; ++r) bad += !same(out[(size_t) t * ne + r], outr[(size_t) t * ne + r]);
                        values += nf + ne;
                    }
                }
            ++experts;
        }
        ++layers;
        bad_total += bad;
        std::printf("  layer %2d %s/%s/%s, %d experts: %s\n", L, ggml_type_name(tg->type), ggml_type_name(tu->type),
                    ggml_type_name(td->type), n_exp, bad ? "*** DIFFERS ***" : "bit-exact");
    }
    close(fd);
    gguf_free(g);
    ggml_free(meta);
    std::printf("model rows: %d layers, %d experts, %lld values (gate/up SwiGLU and down; widths 512 and 256; 1, 3, 8 tokens): %s\n",
                layers, experts, values, bad_total ? "*** DIFFERS ***" : "all bit-exact");
    return bad_total ? 1 : 0;
}

// ---------------------------------------------------------------- --bench
struct Perf {
    int fd = -1;
    Perf() {
        perf_event_attr a;
        std::memset(&a, 0, sizeof a);
        a.size = sizeof a;
        a.type = PERF_TYPE_HARDWARE;
        a.config = PERF_COUNT_HW_CPU_CYCLES;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        fd = (int) syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    }
    ~Perf() { if (fd >= 0) close(fd); }
    long long read_now() const {
        long long v = -1;
        if (fd < 0 || ::read(fd, &v, sizeof v) != (ssize_t) sizeof v) return -1;
        return v;
    }
};

void pin(int c) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(c, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

struct Arm {
    std::string name;
    // rows [r0, r1) of the expert at `base`: gate/up (SwiGLU into ff) or down
    std::function<void(const uint8_t* base, const void* const* act, int nt, float* const* out, int r0, int r1)> run;
};

struct Phase {
    const char* name;
    int type, n, rows_per_expert, range;   // rows of n values; the pool's range per task
    bool gu;
    size_t row_bytes, expert_bytes;
};

struct Result {
    double rows_s = 0, ghz = 0;
};

// T threads on cpus[0..T): each runs random ranges of random experts for `secs`; rows per second over all threads
Result run_arm(const Arm& arm, const Phase& ph, const uint8_t* arena, size_t n_experts, const std::vector<int>& cpus,
               int nthreads, int nt, double secs, bool hot, const std::vector<std::vector<uint8_t>>& acts) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<long long> rows((size_t) nthreads, 0), cyc((size_t) nthreads, -1);
    std::vector<double> el((size_t) nthreads, 0);
    std::vector<std::thread> th;
    for (int k = 0; k < nthreads; ++k)
        th.emplace_back([&, k] {
            pin(cpus[(size_t) k]);
            std::mt19937_64 rng(1234 + (uint64_t) k * 7919);
            std::vector<const void*> ap((size_t) nt);
            for (int t = 0; t < nt; ++t) ap[(size_t) t] = acts[(size_t) t].data();
            std::vector<std::vector<float>> out((size_t) nt, std::vector<float>((size_t) ph.rows_per_expert));
            std::vector<float*> op((size_t) nt);
            for (int t = 0; t < nt; ++t) op[(size_t) t] = out[(size_t) t].data();
            Perf perf;
            ready.fetch_add(1);
            while (!go.load(std::memory_order_acquire)) {
            }
            const long long c0 = perf.read_now();
            const auto t0 = std::chrono::steady_clock::now();
            long long done = 0;
            double e = 0;
            for (int it = 0;; ++it) {
                const size_t ex = hot ? (size_t) k : (size_t) (rng() % n_experts);
                const int r0 = hot ? 0 : (int) (rng() % (uint64_t) (ph.rows_per_expert - ph.range + 1));
                arm.run(arena + ex * ph.expert_bytes, ap.data(), nt, op.data(), r0, r0 + ph.range);
                done += ph.range;
                if ((it & 7) == 7) {
                    e = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    if (e >= secs) break;
                }
            }
            const long long c1 = perf.read_now();
            rows[(size_t) k] = done;
            el[(size_t) k] = e;
            cyc[(size_t) k] = (c0 >= 0 && c1 >= 0) ? c1 - c0 : -1;
        });
    while (ready.load() < nthreads) {
    }
    go.store(true, std::memory_order_release);
    for (auto& t : th) t.join();
    Result r;
    double ghz = 0;
    int nghz = 0;
    for (int k = 0; k < nthreads; ++k) {
        r.rows_s += (double) rows[(size_t) k] / el[(size_t) k];
        if (cyc[(size_t) k] >= 0) { ghz += (double) cyc[(size_t) k] / el[(size_t) k] / 1e9; ++nghz; }
    }
    r.ghz = nghz ? ghz / nghz : -1;
    return r;
}

int bench(const std::vector<int>& cpus, double secs, int reps, const std::vector<int>& nts, size_t mib, int q5k_fma,
          const std::vector<int>& pfs, const std::vector<int>& widths, bool with_kq256) {
    // Qwen4-35B-A3B UD-Q4_K_XL: n_embd 2048, n_ff 512; gate/up Q4_K (layers 0-23) or Q5_K (24-40), down Q5_K or Q6_K
    const int NE = 2048, NF = 512;
    std::vector<Phase> phases = {
        {"gate/up Q4_K", GGML_TYPE_Q4_K, NE, NF, 75, true, 0, 0},
        {"gate/up Q5_K", GGML_TYPE_Q5_K, NE, NF, 75, true, 0, 0},
        {"down Q6_K", GGML_TYPE_Q6_K, NF, NE, 300, false, 0, 0},
        {"down Q5_K", GGML_TYPE_Q5_K, NF, NE, 300, false, 0, 0},
    };
    const size_t arena_bytes = mib << 20;
    uint8_t* arena = (uint8_t*) mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) { std::printf("mmap %zu MiB failed\n", mib); return 1; }
    std::mt19937 rng(5);
    std::printf("bench: arena %zu MiB, cpus", mib);
    for (int c : cpus) std::printf(" %d", c);
    std::printf(", %.2f s per arm, %d interleaved rounds (best shown; median in brackets)\n", secs, reps);
    for (Phase& ph : phases) {
        ph.row_bytes = ggml_row_size((ggml_type) ph.type, ph.n);
        ph.expert_bytes = ph.row_bytes * (size_t) ph.rows_per_expert * (ph.gu ? 2 : 1);
        const size_t n_experts = arena_bytes / ph.expert_bytes;
        // fill: a tile of 256 ggml-quantized rows, repeated (timing does not depend on the values)
        {
            std::vector<uint8_t> tile(256 * ph.row_bytes);
            const std::vector<float> w = gauss(rng, (size_t) 256 * ph.n, 0.05f);
            ggml_quantize_chunk((ggml_type) ph.type, w.data(), tile.data(), 0, 256, ph.n, nullptr);
            for (size_t o = 0; o < n_experts * ph.expert_bytes; o += tile.size())
                std::memcpy(arena + o, tile.data(), std::min(tile.size(), n_experts * ph.expert_bytes - o));
        }
        std::vector<std::vector<uint8_t>> acts((size_t) T, std::vector<uint8_t>(ggml_row_size(GGML_TYPE_Q8_K, ph.n)));
        for (int t = 0; t < T; ++t) {
            const std::vector<float> x = gauss(rng, (size_t) ph.n, 1.f);
            tr(GGML_TYPE_Q8_K)->from_float(x.data(), acts[(size_t) t].data(), ph.n);
        }
        const size_t up_off = ph.row_bytes * (size_t) ph.rows_per_expert;
        const int type = ph.type, n = ph.n;
        const size_t rb = ph.row_bytes;
        std::vector<Arm> arms;
        const ggml_vec_dot_t dot = tr(type)->vec_dot;
        if (ph.gu)
            arms.push_back({"ggml (today)", [=](const uint8_t* b, const void* const* a, int nt, float* const* o, int r0, int r1) {
                                for (int r = r0; r < r1; ++r)
                                    for (int t = 0; t < nt; ++t) {
                                        float g = 0.f, u = 0.f;
                                        dot(n, &g, 0, b + (size_t) r * rb, 0, a[t], 0, 1);
                                        dot(n, &u, 0, b + up_off + (size_t) r * rb, 0, a[t], 0, 1);
                                        o[t][r] = (g / (1.f + std::exp(-g))) * u;
                                    }
                            }});
        else
            arms.push_back({"ggml (today)", [=](const uint8_t* b, const void* const* a, int nt, float* const* o, int r0, int r1) {
                                for (int r = r0; r < r1; ++r)
                                    for (int t = 0; t < nt; ++t) dot(n, &o[t][r], 0, b + (size_t) r * rb, 0, a[t], 0, 1);
                            }});
        if (with_kq256 && cpu::kq256_supported(type))
            for (const int pfi : pfs) {
                const size_t pf = (size_t) pfi;
                arms.push_back({pf ? "kq256 AVX2 +pf " + std::to_string(pf) : "kq256 AVX2", [=](const uint8_t* b, const void* const* a, int nt, float* const* o, int r0, int r1) {
                                    cpu::kq256_set_prefetch(pf);
                                    if (ph.gu) cpu::kq256_gu_rows(type, b, rb, up_off, n, a, nt, o, r0, r1);
                                    else cpu::kq256_rows(type, b, rb, n, a, nt, o, r0, r1);
                                }});
            }
        for (const int width : widths)
            for (const int pfi : pfs) {
                const size_t pf = (size_t) pfi;
                cpu::Kq512Mode m;
                m.width = width;
                m.q5k_fma = q5k_fma;
                m.prefetch = pf;
                std::string nm = width == 512 ? "AVX-512 zmm" : "AVX-512 ymm";
                if (pf) nm += " +pf " + std::to_string(pf);
                arms.push_back({nm, [=](const uint8_t* b, const void* const* a, int nt, float* const* o, int r0, int r1) {
                                    if (ph.gu) cpu::kq512_gu_rows(type, m, b, rb, up_off, n, a, nt, o, r0, r1);
                                    else cpu::kq512_rows(type, m, b, rb, n, a, nt, o, r0, r1);
                                }});
            }
        struct Row {
            std::string what;
            std::vector<double> rs, gh;
        };
        auto report = [&](const char* label, std::vector<Row>& tab) {
            std::printf("  %s\n", label);
            double base = 0;
            for (size_t i = 0; i < tab.size(); ++i) {
                std::vector<double> s = tab[i].rs;
                std::sort(s.begin(), s.end());
                const double best = s.back(), med = s[s.size() / 2];
                std::vector<double> g = tab[i].gh;
                std::sort(g.begin(), g.end());
                if (i == 0) base = best;
                const double gbs = best * (double) ph.row_bytes * (ph.gu ? 2 : 1) / 1e9;
                std::printf("    %-34s %11.0f rows/s [%11.0f]  %6.2f GB/s  %5.2fx  %4.2f GHz\n", tab[i].what.c_str(), best,
                            med, gbs, best / base, g.empty() ? -1.0 : g[g.size() / 2]);
            }
        };
        std::printf("\n%s: %d-value rows, %zu B each, %d-row ranges, %zu experts of %.2f MB\n", ph.name, ph.n, ph.row_bytes,
                    ph.range, n_experts, (double) ph.expert_bytes / 1e6);
        for (const int nt : nts)
            for (const int threads : {1, (int) cpus.size()}) {
                std::vector<Row> tab(arms.size());
                for (size_t i = 0; i < arms.size(); ++i) tab[i].what = arms[i].name;
                for (int rep = 0; rep < reps; ++rep)
                    for (size_t i = 0; i < arms.size(); ++i) {
                        const Result r = run_arm(arms[i], ph, arena, n_experts, cpus, threads, nt, secs, false, acts);
                        tab[i].rs.push_back(r.rows_s);
                        tab[i].gh.push_back(r.ghz);
                    }
                char label[128];
                std::snprintf(label, sizeof label, "DRAM, %d token%s, %d thread%s:", nt, nt > 1 ? "s" : "", threads,
                              threads > 1 ? "s" : "");
                report(label, tab);
                if (cpus.size() == 1) break;
            }
        {   // the same ranges from L1/L2 (one expert's first rows, per thread): the kernels' own speed
            std::vector<Row> tab(arms.size());
            for (size_t i = 0; i < arms.size(); ++i) tab[i].what = arms[i].name;
            for (int rep = 0; rep < reps; ++rep)
                for (size_t i = 0; i < arms.size(); ++i) {
                    const Result r = run_arm(arms[i], ph, arena, n_experts, cpus, 1, 1, secs / 2, true, acts);
                    tab[i].rs.push_back(r.rows_s);
                    tab[i].gh.push_back(r.ghz);
                }
            report("cache-resident (one range again and again), 1 token, 1 thread:", tab);
        }
    }
    cpu::kq256_set_prefetch(0);
    munmap(arena, arena_bytes);
    return 0;
}

#endif  // __linux__

std::vector<int> int_list(const char* s) {
    std::vector<int> v;
    const std::string t(s);
    for (size_t i = 0; i < t.size();) {
        size_t j = t.find(',', i);
        if (j == std::string::npos) j = t.size();
        v.push_back(std::atoi(t.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::cpu_avx512bw_ok()) {
        std::printf("kq512_parity: this CPU has no AVX-512 F/BW/DQ/VL (or LAMINA_FORCE_AVX2 / LAMINA_FORCE_ISA): skipped\n");
        return 77;
    }
    const char* model = nullptr;
    bool do_bench = false;
    int n_exp = 3, l0 = 0, l1 = 1 << 20, reps = 3;
    double secs = 0.6;
    size_t mib = 2048;
    std::vector<int> cpus = {36, 37, 38, 39}, nts = {1, 2}, pfs = {0, 4096}, widths = {256, 512};
    bool with_kq256 = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--experts" && i + 1 < argc) n_exp = std::atoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) {   // a or a-b
            l0 = std::atoi(argv[++i]);
            const char* dash = std::strchr(argv[i], '-');
            l1 = dash ? std::atoi(dash + 1) : l0;
        } else if (a == "--bench") do_bench = true;
        else if (a == "--cpus" && i + 1 < argc) cpus = int_list(argv[++i]);
        else if (a == "--nt" && i + 1 < argc) nts = int_list(argv[++i]);
        else if (a == "--pf" && i + 1 < argc) pfs = int_list(argv[++i]);           // prefetch distances (bytes; 0 = none)
        else if (a == "--widths" && i + 1 < argc) widths = int_list(argv[++i]);
        else if (a == "--no-kq256") with_kq256 = false;
        else if (a == "--secs" && i + 1 < argc) secs = std::atof(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--mib" && i + 1 < argc) mib = (size_t) std::atoll(argv[++i]);
        else { std::printf("unknown argument %s\n", a.c_str()); return 2; }
    }
    const int q5 = cpu::ggml_q5_K_mins_rounding();
    std::printf("kq512_parity: AVX-512BW yes, AVX-512 VNNI+VBMI (cpu_avx512_ok) %s; ggml's Q5_K mins: %s\n",
                cpu::cpu_avx512_ok() ? "yes" : "no", q5 == 1 ? "one FMA" : q5 == 0 ? "a product, then a sum" : "UNKNOWN");
    if (q5 < 0) { std::printf("cannot tell how ggml rounds Q5_K's mins: the engine keeps Q5_K on ggml\n"); }
    const int q5k_fma = q5 > 0 ? 1 : 0;
#if defined(__linux__)
    if (do_bench) return bench(cpus, secs, reps, nts, mib, q5k_fma, pfs, widths, with_kq256);
    if (model != nullptr) return check_model(model, n_exp, l0, l1, q5k_fma);
#else
    if (do_bench || model != nullptr) { std::printf("--bench and --model: Linux only\n"); return 2; }
    (void) n_exp; (void) l0; (void) l1; (void) reps; (void) secs; (void) mib; (void) with_kq256;
#endif
    std::mt19937 rng(7);
    int bad = 0;
    for (const int type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K})
        for (const int n : {2048, 512, 2560})
            for (const bool rw : {false, true})
                for (const bool ra : {false, true}) bad += check({type, n, rw, ra}, rng, q5k_fma);
    {   // the other rounding of Q5_K's mins must differ somewhere: else the probe would be untested here
        cpu::Kq512Mode m;
        m.q5k_fma = !q5k_fma;
        const int n = 2048, R = 64;
        const size_t row = ggml_row_size(GGML_TYPE_Q5_K, n);
        std::vector<uint8_t> blob((size_t) R * row), a(ggml_row_size(GGML_TYPE_Q8_K, n));
        raw_blocks(GGML_TYPE_Q5_K, blob.data(), R, n, rng);
        const std::vector<float> x = gauss(rng, (size_t) n, 1.f);
        tr(GGML_TYPE_Q8_K)->from_float(x.data(), a.data(), n);
        const void* ap[1] = {a.data()};
        std::vector<float> o((size_t) R);
        float* op[1] = {o.data()};
        cpu::kq512_rows(GGML_TYPE_Q5_K, m, blob.data(), row, n, ap, 1, op, 0, R);
        int differ = 0;
        for (int r = 0; r < R; ++r) {
            float s = 0.f;
            tr(GGML_TYPE_Q5_K)->vec_dot(n, &s, 0, blob.data() + (size_t) r * row, 0, a.data(), 0, 1);
            differ += !same(s, o[(size_t) r]);
        }
        std::printf("  Q5_K with the other mins rounding: %d of %d rows differ from ggml (expected > 0)\n", differ, R);
    }
    for (const auto& p : {std::make_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K), std::make_pair(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K),
                          std::make_pair(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K), std::make_pair(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)})
        bad += check_dispatch(p.first, p.second, rng);
    std::printf("dispatch: LAMINA_NO_KQ512 %s, LAMINA_KQ512_WIDTH %s\n", std::getenv("LAMINA_NO_KQ512") ? "set" : "unset",
                std::getenv("LAMINA_KQ512_WIDTH") ? std::getenv("LAMINA_KQ512_WIDTH") : "unset (512)");
    std::printf(bad ? "kq512_parity: FAILED\n" : "kq512_parity: all bit-exact\n");
    return bad ? 1 : 0;
}
