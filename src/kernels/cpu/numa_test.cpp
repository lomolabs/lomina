// src/kernels/cpu/numa_test.cpp - LAMINA_ARENA_NUMA_SPLIT's pieces, no GPU, no model:
//   1. node_of over sorted ranges;
//   2. on a two-node Linux host: pages preferred to each node land there, and every processor has a node;
//   3. the pool's fused layer with the two node queues gives the same bytes as the single queue, layer after layer
//      (UD-Q6_K_XL's formats and widths: Q6_K gate/up, Q8_0 down, 2560 x 640; 1-3 tokens per expert), and the queues
//      drain (a down part waits only for gate/up parts already claimed in its own queue);
//   4. LAMINA_POOL_DOWN_SPLIT (set_down_split): down parts 2, 3 or 4 times finer give the same bytes, with the two
//      node queues and with one.
//
//     numa_test
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/native_expert.hpp"
#include "lamina/kernels/cpu/numa.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/platform/cpu_arch.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace cpu = lamina::kernels::cpu;

namespace {

int check_ranges() {
    static uint8_t buf[1000];
    const std::vector<cpu::BlobNodeRange> r = {{buf, buf + 100, 0}, {buf + 100, buf + 300, 1}, {buf + 500, buf + 600, 0}};
    int bad = 0;
    bad += cpu::node_of(r, buf) != 0;
    bad += cpu::node_of(r, buf + 99) != 0;
    bad += cpu::node_of(r, buf + 100) != 1;
    bad += cpu::node_of(r, buf + 299) != 1;
    bad += cpu::node_of(r, buf + 300) != -1;
    bad += cpu::node_of(r, buf + 550) != 0;
    bad += cpu::node_of(r, buf + 999) != -1;
    std::printf("  %-48s %s\n", "node_of over sorted ranges", bad ? "*** NO ***" : "yes");
    return bad ? 1 : 0;
}

int check_binding() {
#if defined(__linux__)
    const int nodes = cpu::numa_nodes();
    if (nodes != 2) {
        std::printf("  %-48s skipped (%d node%s)\n", "page binding and processor nodes", nodes, nodes == 1 ? "" : "s");
        return 0;
    }
    int bad = 0, unknown = 0;
    for (unsigned c = 0; c < std::thread::hardware_concurrency(); ++c) unknown += cpu::cpu_numa_node((int) c) < 0;
    const size_t half = 4u << 20;
    void* m = mmap(nullptr, 2 * half, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return 1;
    uint8_t* p = (uint8_t*) m;
    const bool bound = cpu::numa_prefer(p, half, 0) && cpu::numa_prefer(p + half, half, 1);
    std::memset(p, 1, 2 * half);
    for (size_t o = 0; o < 2 * half; o += 256u << 10) bad += cpu::numa_node_of(p + o) != (o < half ? 0 : 1);
    munmap(m, 2 * half);
    std::printf("  %-48s %s (%d processors without a node)\n", "pages preferred to each node land there",
                bound && bad == 0 && unknown == 0 ? "yes" : "*** NO ***", unknown);
    return bound && bad == 0 && unknown == 0 ? 0 : 1;
#else
    std::printf("  %-48s skipped (not Linux)\n", "page binding and processor nodes");
    return 0;
#endif
}

std::vector<float> gauss(std::mt19937& rng, size_t n, float sd) {
    std::normal_distribution<float> d(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

int check_fused_queues() {
#if !LAMINA_X86
    std::printf("  %-48s skipped (x86-64 only)\n", "fused layer: two node queues = one queue");
    return 0;
#else
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, cpu::H, cpu::FF, f, err)) {
        std::printf("  native_fmt: %s\n", err.c_str());
        return 1;
    }
    cpu::set_native_exact_swiglu(true);
    const int N = 12;
    std::mt19937 rng(5);
    // N experts back to back, [gate | up | down] each, the arena's layout
    std::vector<uint8_t> blobs((size_t) N * f.bytes);
    for (int e = 0; e < N; ++e) {
        uint8_t* b = blobs.data() + (size_t) e * f.bytes;
        const std::vector<float> gu = gauss(rng, (size_t) 2 * cpu::FF * cpu::H, 0.04f);
        ggml_quantize_chunk(GGML_TYPE_Q6_K, gu.data(), b, 0, 2 * cpu::FF, cpu::H, nullptr);
        const std::vector<float> dn = gauss(rng, (size_t) cpu::H * cpu::FF, 0.04f);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, dn.data(), b + f.down_off, 0, cpu::H, cpu::FF, nullptr);
    }
    std::vector<std::vector<uint8_t>> acts((size_t) cpu::MAXT, std::vector<uint8_t>(f.act_bytes));
    for (int t = 0; t < cpu::MAXT; ++t) {
        const std::vector<float> x = gauss(rng, (size_t) cpu::H, 1.f);
        cpu::native_quant_act(f, x.data(), acts[(size_t) t].data());
    }
    auto layer = [&](cpu::ExpertPool& pool, int round, std::vector<float>& out) {
        out.assign((size_t) N * cpu::MAXT * cpu::H, 0.f);
        std::vector<cpu::ExpertJobMulti> jobs((size_t) N);
        for (int e = 0; e < N; ++e) {
            jobs[(size_t) e].blob = blobs.data() + (size_t) e * f.bytes;
            jobs[(size_t) e].nt = 1 + (e + round) % 3;
            for (int t = 0; t < jobs[(size_t) e].nt; ++t) {
                jobs[(size_t) e].nact[t] = acts[(size_t) ((e + t + round) % cpu::MAXT)].data();
                jobs[(size_t) e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        pool.run_fused_native(f, jobs.data(), N);
    };
    auto layer_n = [&](cpu::ExpertPool& pool, int round, int count, std::vector<float>& out) {
        out.assign((size_t) count * cpu::MAXT * cpu::H, 0.f);
        std::vector<cpu::ExpertJobMulti> jobs((size_t) count);
        for (int e = 0; e < count; ++e) {
            // experts from both nodes' ranges: every other one from the end
            const int blob = e % 2 == 0 ? e / 2 : N - 1 - e / 2;
            jobs[(size_t) e].blob = blobs.data() + (size_t) blob * f.bytes;
            jobs[(size_t) e].nt = 1 + (e + round) % 3;
            for (int t = 0; t < jobs[(size_t) e].nt; ++t) {
                jobs[(size_t) e].nact[t] = acts[(size_t) ((e + t + round) % cpu::MAXT)].data();
                jobs[(size_t) e].out[t] = out.data() + ((size_t) e * cpu::MAXT + t) * cpu::H;
            }
        }
        pool.run_fused_native(f, jobs.data(), count);
    };
    const int workers = 7;
    cpu::ExpertPool single(workers, /*pin=*/false, /*host_works=*/true);
    cpu::ExpertPool split(workers, /*pin=*/false, /*host_works=*/true);
    // the first third of the experts on node 0, the rest on node 1 (an imbalance the stealing has to absorb);
    // workers alternate nodes, the host on node 0
    const uint8_t* cut = blobs.data() + (size_t) (N / 3) * f.bytes;
    std::vector<int> nodes;
    for (int i = 0; i < workers; ++i) nodes.push_back(i % 2);
    split.set_numa({{blobs.data(), cut, 0}, {cut, blobs.data() + blobs.size(), 1}}, nodes, 0);
    // LAMINA_BATCH_STATS's pool counters (set_stats): the same layer with its drains, waits and phases timed
    cpu::ExpertPool timed(workers, /*pin=*/false, /*host_works=*/true);
    timed.set_numa({{blobs.data(), cut, 0}, {cut, blobs.data() + blobs.size(), 1}}, nodes, 0);
    timed.set_stats(true);
    // LAMINA_POOL_DOWN_SPLIT: finer down parts, with the node queues (x2, x4) and without (x3)
    cpu::ExpertPool finer2(workers, /*pin=*/false, /*host_works=*/true), finer4(workers, false, true),
        finer3_single(workers, false, true);
    finer2.set_numa({{blobs.data(), cut, 0}, {cut, blobs.data() + blobs.size(), 1}}, nodes, 0);
    finer4.set_numa({{blobs.data(), cut, 0}, {cut, blobs.data() + blobs.size(), 1}}, nodes, 0);
    finer2.set_down_split(2);
    finer4.set_down_split(4);
    finer3_single.set_down_split(3);
    int bad = 0, bad_timed = 0, bad_finer = 0;
    std::vector<float> a, b, c, d;
    // N = 12 experts as before, then layers of 1, 2 and 5 experts (few experts: many parts per expert)
    for (int round = 0; round < 40; ++round) {
        layer(single, round, a);
        layer(split, round, b);
        layer(timed, round, c);
        bad += std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0;
        bad_timed += std::memcmp(b.data(), c.data(), b.size() * sizeof(float)) != 0;
        for (cpu::ExpertPool* p : {&finer2, &finer4, &finer3_single}) {
            layer(*p, round, d);
            bad_finer += std::memcmp(a.data(), d.data(), a.size() * sizeof(float)) != 0;
        }
    }
    for (const int few : {1, 2, 5})
        for (int round = 0; round < 6; ++round) {
            layer_n(single, round, few, a);
            for (cpu::ExpertPool* p : {&finer2, &finer4, &finer3_single}) {
                layer_n(*p, round, few, d);
                bad_finer += std::memcmp(a.data(), d.data(), a.size() * sizeof(float)) != 0;
            }
        }
    const bool counted = split.numa_parts() > 0 && single.numa_parts() == 0;
    std::printf("  %-48s %s (40 layers; %llu parts, %llu stolen)\n", "fused layer: two node queues = one queue",
                bad == 0 && counted ? "yes" : "*** NO ***", (unsigned long long) split.numa_parts(),
                (unsigned long long) split.numa_stolen());
    // timed: the same bytes; the clocks ran (busy within the threads' share of the phases); untimed pools read none
    const double busy = (double) timed.busy_ns(), phases = (double) timed.phase_ns() * timed.draining_threads();
    const bool timed_ok = bad_timed == 0 && timed.busy_ns() > 0 && timed.phase_ns() > 0 && busy <= 1.05 * phases &&
                          split.busy_ns() == 0 && split.phase_ns() == 0 && split.spin_ns() == 0;
    std::printf("  %-48s %s (busy %.0f%% of %d threads' phases, spin %.3f ms)\n",
                "fused layer timed (LAMINA_BATCH_STATS) = untimed", timed_ok ? "yes" : "*** NO ***",
                phases > 0 ? 100.0 * busy / phases : 0.0, timed.draining_threads(), (double) timed.spin_ns() / 1e6);
    std::printf("  %-48s %s (x2 and x4 with the node queues, x3 without; 40 layers of 12 experts, 18 of 1-5)\n",
                "fused layer, finer down parts = as before", bad_finer == 0 ? "yes" : "*** NO ***");
    cpu::set_native_exact_swiglu(false);
    return bad == 0 && counted && timed_ok && bad_finer == 0 ? 0 : 1;
#endif
}

}  // namespace

int main() {
    ggml_cpu_init();
    int bad = 0;
    bad += check_ranges();
    bad += check_binding();
    bad += check_fused_queues();
    std::printf("\nnuma_test: %d failures\n", bad);
    return bad ? 1 : 0;
}
