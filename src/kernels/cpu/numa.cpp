// src/kernels/cpu/numa.cpp - see include/lamina/kernels/cpu/numa.hpp.  Linux only (raw syscalls, no libnuma); elsewhere
// every query answers "unknown" and the bind refuses, so nothing changes.
#include "lamina/kernels/cpu/numa.hpp"

#include <algorithm>
#include <fstream>
#include <string>

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace lamina::kernels::cpu {

int numa_nodes() {
#if defined(__linux__)
    std::ifstream f("/sys/devices/system/node/online");
    std::string s;
    if (!(f && std::getline(f, s)) || s.empty()) return 1;
    // "0" or "0-1" or "0,2-3": the highest node number + 1 (a gap still counts its number)
    int hi = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = i;
        while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
        if (j > i) hi = std::max(hi, std::stoi(s.substr(i, j - i)));
        i = j + 1;
    }
    return hi + 1;
#else
    return 1;
#endif
}

int cpu_numa_node(int cpu) {
#if defined(__linux__)
    if (cpu < 0) return -1;
    for (int n = 0, nodes = numa_nodes(); n < nodes; ++n) {   // sysfs links cpuN/nodeM for the processor's node
        const std::string link = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/node" + std::to_string(n);
        if (access(link.c_str(), F_OK) == 0) return n;
    }
    // fall back to the node's cpulist
    for (int n = 0, nodes = numa_nodes(); n < nodes; ++n) {
        std::ifstream f("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        std::string s;
        if (!(f && std::getline(f, s))) continue;
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find(',', i);
            if (j == std::string::npos) j = s.size();
            const std::string r = s.substr(i, j - i);
            const size_t d = r.find('-');
            const int a = std::stoi(r.substr(0, d)), b = d == std::string::npos ? a : std::stoi(r.substr(d + 1));
            if (cpu >= a && cpu <= b) return n;
            i = j + 1;
        }
    }
    return -1;
#else
    (void) cpu;
    return -1;
#endif
}

bool numa_prefer(void* p, size_t bytes, int node) {
#if defined(__linux__) && defined(SYS_mbind)
    if (p == nullptr || bytes == 0 || node < 0 || node >= 64) return false;
    constexpr int kMpolPreferred = 1;
    const unsigned long mask = 1ul << node;
    return syscall(SYS_mbind, p, bytes, kMpolPreferred, &mask, 64ul, 0u) == 0;
#else
    (void) p;
    (void) bytes;
    (void) node;
    return false;
#endif
}

int numa_node_of(const void* p) {
#if defined(__linux__) && defined(SYS_get_mempolicy)
    constexpr unsigned long kNode = 1ul << 0, kAddr = 1ul << 1;   // MPOL_F_NODE | MPOL_F_ADDR
    int node = -1;
    if (syscall(SYS_get_mempolicy, &node, nullptr, 0ul, p, kNode | kAddr) != 0) return -1;
    return node;
#else
    (void) p;
    return -1;
#endif
}

int node_of(const std::vector<BlobNodeRange>& ranges, const void* p) {
    const uint8_t* a = (const uint8_t*) p;
    auto it = std::upper_bound(ranges.begin(), ranges.end(), a,
                               [](const uint8_t* x, const BlobNodeRange& r) { return x < r.lo; });
    if (it == ranges.begin()) return -1;
    --it;
    return a < it->hi ? it->node : -1;
}

}  // namespace lamina::kernels::cpu
