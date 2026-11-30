// include/lamina/kernels/cpu/numa.hpp - the expert arena split over the NUMA nodes, and where the pool's threads run.
//
// A two-socket host (a P920: 2x Xeon Gold 6138, six DDR4 channels per socket) interleaves the arena's pages over both
// nodes under the runtime's NUMAPolicy=interleave, so every pool thread reads half of each expert across the socket
// link.  Measured on that host, 14 cores (7 per socket) streaming the Q6_K rows with the 4 KiB prefetch: 107 GB/s
// interleaved, 144 GB/s with each core reading its own node's memory (sums of per-process
// best runs, which overstate the concurrent rate: a synchronized 15-thread measurement gives about 82 GB/s).
// LAMINA_ARENA_NUMA_SPLIT=1 binds each layer's
// expert range half to each node (preferred, before the first touch) and the pool's fused layer then gives each
// thread its own node's experts first.  Placement and claim order only: the arithmetic is unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamina::kernels::cpu {

/// An address range of the expert arena and the NUMA node its pages are bound to.
struct BlobNodeRange {
    const uint8_t* lo = nullptr;
    const uint8_t* hi = nullptr;   ///< one past the end
    int node = -1;
};

/// The number of online NUMA nodes (Linux: /sys/devices/system/node/online), 1 where unknown.
int numa_nodes();
/// The NUMA node of a logical processor, -1 where unknown.
int cpu_numa_node(int cpu);
/// Bind [p, p + bytes) to prefer `node` (mbind MPOL_PREFERRED, before the pages are touched).  `p` and `bytes`
/// must be page-aligned.  False where unsupported or refused (the pages then follow the process policy).
bool numa_prefer(void* p, size_t bytes, int node);
/// The node a resident page is on (get_mempolicy MPOL_F_NODE | MPOL_F_ADDR), -1 where unknown.
int numa_node_of(const void* p);
/// The node of `p` by the ranges (sorted by `lo`), -1 outside them.
int node_of(const std::vector<BlobNodeRange>& ranges, const void* p);

}  // namespace lamina::kernels::cpu
