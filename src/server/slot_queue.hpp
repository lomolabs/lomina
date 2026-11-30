// src/server/slot_queue.hpp - the order in which requests may claim a batch slot (LAMINA_QUEUE_FIFO=1).
//
// Every request takes an arrival number as it reaches the engine, before it waits for the control lines (a timed
// mutex polled in half-second slices, which is not first come, first served). From then until it holds a slot or the
// solo path it is a contender; only the oldest contender may claim a free slot. A request that needs a slot again
// later (a solo leg stopped because another request arrived, a slot the engine refused) contends again with the
// number it came with, so it stays ahead of every request that arrived after it. Plain bookkeeping: the caller
// serialises every call (LaminaEngine::slot_mu_). No dependencies, so slot_queue_test builds anywhere.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <set>

namespace lamina {

class SlotContenders {
public:
    /// a new request's arrival number (1, 2, ...)
    uint64_t arrive() { return ++last_; }
    /// `seq` contends for a slot (again); a second join is a no-op
    void join(uint64_t seq) { set_.insert(seq); }
    /// `seq` holds a slot or the solo path, or has left; true when it was contending
    bool leave(uint64_t seq) { return set_.erase(seq) > 0; }
    /// no older request contends: `seq` may claim a free slot (whether it contends itself or not)
    bool first(uint64_t seq) const { return set_.empty() || *set_.begin() >= seq; }
    /// nobody but `seq` contends (the solo path's "alone")
    bool only(uint64_t seq) const { return set_.empty() || (set_.size() == 1 && *set_.begin() == seq); }
    /// how many older requests contend (0 for the oldest): the admit line's ahead=, and the stall message's place
    size_t ahead(uint64_t seq) const { return (size_t) std::distance(set_.begin(), set_.lower_bound(seq)); }
    size_t size() const { return set_.size(); }

private:
    std::set<uint64_t> set_;
    uint64_t last_ = 0;
};

}  // namespace lamina
