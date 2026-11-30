// PUBLIC CPU-only test of LAMINA_QUEUE_FIFO's order (src/server/slot_queue.hpp): who may claim a free batch slot.
// No dependencies: builds with any C++17 compiler (c++ -std=c++17 -Isrc/server tests/server/slot_queue_test.cpp).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "slot_queue.hpp"

#include <cassert>
#include <cstdio>

int main() {
    using lamina::SlotContenders;
    {   // arrival numbers are 1, 2, 3 ...; only the oldest contender may claim, in arrival order
        SlotContenders q;
        const uint64_t a = q.arrive(), b = q.arrive(), c = q.arrive();
        assert(a == 1 && b == 2 && c == 3);
        q.join(c);   // joined in another order than they arrived (the control lines' order): arrival decides
        q.join(a);
        q.join(b);
        assert(q.first(a) && !q.first(b) && !q.first(c));
        assert(q.ahead(a) == 0 && q.ahead(b) == 1 && q.ahead(c) == 2);
        assert(q.leave(a));       // a claims a slot
        assert(q.first(b) && !q.first(c));
        assert(!q.leave(a));      // a second leave is a no-op
        assert(q.leave(b) && q.first(c) && q.only(c) && q.leave(c) && q.size() == 0);
    }
    {   // a request that leaves while waiting (cancel, deadline) lets the next one go
        SlotContenders q;
        const uint64_t a = q.arrive(), b = q.arrive(), c = q.arrive();
        q.join(a);
        q.join(b);
        q.join(c);
        assert(q.leave(b));       // the middle one is cancelled: order of the others unchanged
        assert(q.first(a) && !q.first(c) && q.ahead(c) == 1);
        assert(q.leave(a));       // the front's deadline passes
        assert(q.first(c) && q.ahead(c) == 0);
    }
    {   // a request that comes back for a slot (a stopped solo leg, a refused slot) keeps its number: it goes first
        SlotContenders q;
        const uint64_t solo = q.arrive();
        q.join(solo);
        assert(q.only(solo));     // alone: it may take the solo path
        q.leave(solo);
        const uint64_t late = q.arrive();
        q.join(late);
        assert(!q.only(solo));    // someone else waits now
        q.join(solo);             // stopped: it needs a slot again
        assert(q.first(solo) && !q.first(late) && q.ahead(late) == 1);
        q.join(solo);             // joining twice changes nothing
        assert(q.size() == 2);
    }
    {   // a request that does not contend (it holds a slot) is never blocked by newer ones, and blocks nobody
        SlotContenders q;
        const uint64_t a = q.arrive(), b = q.arrive();
        q.join(b);
        assert(q.first(a) && q.ahead(a) == 0);   // a is older than every contender
        assert(q.first(b));                       // a does not contend: b is the oldest contender
        assert(q.only(b) && !q.only(a));
    }
    std::puts("PASS slot_queue_test: arrival order decides, leaving lets the next go, a returning request keeps its place");
    return 0;
}
