#ifdef NDEBUG
#undef NDEBUG // test checks must remain active in Release builds
#endif
// CTest's default Release build defines NDEBUG. Keep the checks and serve.run()
// active there; the latter is the production scheduler invocation under test.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lamina/program/flash_batch.hpp"
#include "lamina/core/batch_rows.hpp"
#include "lamina/program/nan_recovery.hpp"
#include <cassert>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <fstream>
#include <regex>
#include <thread>
using namespace lamina::program;

// ---- off-switch transcripts.  Every scenario that runs without LAMINA_BATCH_TURN_REUSE records its whole protocol
// output (every INFO/READY/PP/T/BT/DONE/BDONE/BADM/ERR line), its wall-clock figures (the "%.3f" fields) replaced by
// '#'.  The checked-in baseline (flash_batch_baseline.inc) is what ebf99df6's flash_batch.hpp prints for the same
// scenario code: with the reuse switches off the scheduler must print exactly that.  Regenerate it only from that
// header (FLASH_BATCH_BASELINE leaves the turn-reuse scenarios out, which its header cannot compile):
//   mkdir -p /tmp/fb30 && git archive ebf99df6 include | tar -x -C /tmp/fb30
//   c++ -std=c++20 -O1 -DFLASH_BATCH_BASELINE -I/tmp/fb30/include -pthread tests/program/flash_batch_test.cpp
//       src/program/serve_io.cpp -o /tmp/fb30/fbt
//   FLASH_BATCH_TRANSCRIPTS=tests/program/flash_batch_baseline.inc /tmp/fb30/fbt
// The multi-slot scenarios' channels count the lines pushed and the reader's read_line calls: settle() waits until the
// scheduler's reader has taken every pushed line and waits for the next (each line is then queued or applied), so where
// a line lands among the windows does not depend on thread timing (a sleep did, under load: a BSTOP a window late).
std::vector<std::pair<std::string, std::string>> g_transcripts;
void record(const std::string& name, const std::string& output) {
    static const std::regex timing("-?[0-9]+\\.[0-9]+");
    g_transcripts.emplace_back(name, std::regex_replace(output, timing, "#"));
}
#ifndef FLASH_BATCH_BASELINE
// ---- LAMINA_BATCH_CYCLE's two-phase draft (FlashBatchOps::draft_begin/draft_end), built from a scenario's one-phase
// `draft`: the begin keeps the arguments, the end runs that same draft with them (after the commit) and returns at most
// its max_drafts.  Every window cycle's calls are logged ('|' a window, B<slot> a begin, C the commit, E<slot> an end,
// D<slot> a dropped end) and checked: the begins come before the commit, the ends after it in slot order, every begin
// is ended exactly once before the next window, and the one-phase `draft` is never reached.
struct TwoPhase {
    struct Pending { bool on = false; int first = 0, rows = 0, accepted = 0, chain = 0; int64_t old_pos = 0;
                     std::array<int32_t, 8> picks{}; };
    std::array<Pending, 4> pend;
    std::string log;
    int begins = 0, ends = 0, drops = 0, one_phase = 0;
    // optional failure points: (slot, window) of a failing begin / end
    int windows = 0, fail_begin_slot = -1, fail_begin_window = -1, fail_end_slot = -1, fail_end_window = -1;
    std::function<bool(int,int,int,int64_t,int,const int32_t*,int,int32_t*,int&,std::string&)> inner;
    bool idle() const { for (const auto& q : pend) if (q.on) return false; return true; }
    // the part of the log since the last window
    std::string cycle() const { const size_t at = log.rfind('|'); return at == std::string::npos ? log : log.substr(at + 1); }
};
void make_two_phase(FlashBatchOps& ops, const std::shared_ptr<TwoPhase>& tp) {
    tp->inner = std::move(ops.draft);
    ops.draft = [tp](int b,int f,int n,int64_t p,int a,const int32_t* picks,int md,int32_t* out,int& n_out,std::string& e) {
        ++tp->one_phase; return tp->inner(b,f,n,p,a,picks,md,out,n_out,e); };
    auto decode = std::move(ops.decode);
    ops.decode = [tp, decode](const int* rows,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>& slots,
                              int32_t* out,std::string& e) {
        assert(tp->idle());   // every begun draft was ended before this window
        ++tp->windows; tp->log += "|";
        return decode(rows,n,tok,pos,slots,out,e); };
    auto commit = std::move(ops.commit);
    ops.commit = [tp, commit](const int* keep,std::string& e) {
        const std::string c = tp->cycle();
        assert(c.find('C') == std::string::npos && c.find('E') == std::string::npos);   // one commit, before any end
        tp->log += "C";
        return commit(keep,e); };
    ops.draft_begin = [tp](int b,int first,int n,int64_t p,int a,const int32_t* picks,int md,std::string& e) {
        assert(b >= 0 && b < 4 && !tp->pend[(size_t) b].on && n >= 1 && n <= 8);
        assert(tp->cycle().find('C') == std::string::npos);   // before the commit
        if (b == tp->fail_begin_slot && tp->windows == tp->fail_begin_window) { e = "fixture draft failure"; return false; }
        auto& q = tp->pend[(size_t) b];
        q.on = true; q.first = first; q.rows = n; q.old_pos = p; q.accepted = a; q.chain = md;
        for (int i = 0; i < n; ++i) q.picks[(size_t) i] = picks[i];
        ++tp->begins; tp->log += "B" + std::to_string(b);
        return true; };
    ops.draft_end = [tp](int b,int md,int32_t* out,int& n_out,std::string& e) {
        n_out = 0;
        assert(b >= 0 && b < 4 && tp->pend[(size_t) b].on);
        assert(tp->cycle().find('C') != std::string::npos);   // after the commit
        auto q = tp->pend[(size_t) b];
        tp->pend[(size_t) b].on = false;
        const bool dropped = md == FlashSlot::kMaxDrafts && md != q.chain;
        ++(dropped ? tp->drops : tp->ends); tp->log += (dropped ? "D" : "E") + std::to_string(b);
        if (!dropped && b == tp->fail_end_slot && tp->windows == tp->fail_end_window) { e = "fixture draft failure"; return false; }
        std::array<int32_t, FlashSlot::kMaxDrafts + 1> full{};
        int n_full = 0;
        if (!tp->inner(b,q.first,q.rows,q.old_pos,q.accepted,q.picks.data(),q.chain,full.data(),n_full,e)) return false;
        n_out = std::min(n_full, md);   // (an out-of-range count above the chain still reaches the scheduler's check)
        if (n_full > q.chain) n_out = n_full;
        for (int j = 0; j < std::min(n_out, md); ++j) out[j] = full[(size_t) j];
        return true; };
}
// the one-phase run's transcript of the same scenario
const std::string& transcript(const std::string& name) {
    const auto it = std::find_if(g_transcripts.begin(), g_transcripts.end(), [&](const auto& t) { return t.first == name; });
    assert(it != g_transcripts.end());
    return it->second;
}
void check_two_phase(const std::string& name, const TwoPhase& tp, bool clean) {
    assert(transcript(name + " two-phase") == transcript(name));   // the same lines, in the same order
    assert(tp.one_phase == 0 && tp.idle());
    if (clean) assert(tp.begins == tp.ends + tp.drops);
    // each window cycle: begins (ascending slots), at most one commit, then ends/drops (ascending slots)
    static const std::regex cycle("(B[0-3])*(C([ED][0-3])*)?");
    size_t at = 0;
    while (at < tp.log.size()) {
        const size_t bar = tp.log.find('|', at);
        const std::string c = tp.log.substr(at, bar == std::string::npos ? std::string::npos : bar - at);
        assert(std::regex_match(c, cycle));
        for (char kind : {'B', 'E'}) {   // slots in order
            int last = -1;
            for (size_t i = 0; i + 1 < c.size(); ++i)
                if (c[i] == kind || (kind == 'E' && c[i] == 'D')) { assert(c[i + 1] - '0' > last); last = c[i + 1] - '0'; }
        }
        if (bar == std::string::npos) break;
        at = bar + 1;
    }
}
#endif
void scenario(bool mtp, bool two_phase = false) {
    {
        int slots[] = {0,0,1,1,2,2,3,3}; int64_t pos[] = {4,5,6,7,8,9,10,11};
        assert(!lamina::core::batch_rows_error(slots,8,pos,4,8));
        slots[7]=0; assert(lamina::core::batch_rows_error(slots,8,pos,4,8)); slots[7]=3;
        pos[7]=12; assert(lamina::core::batch_rows_error(slots,8,pos,4,8)); pos[7]=11;
        assert(lamina::core::batch_rows_error(slots,8,pos,4,4));
        pos[0]=-1; assert(lamina::core::batch_rows_error(slots,8,pos,4,8));
    }
    {   // LAMINA_BATCH_SPLIT: two slots' runs split at the boundary; off, one slot or three slots stay one group
        int cut = -1;
        const int two[] = {0,0,1,1}, uneven[] = {1,0,0}, one[] = {2,2}, three[] = {0,1,1,3};
        assert(lamina::core::batch_split_groups(two,4,true,&cut) == 2 && cut == 2);
        assert(lamina::core::batch_split_groups(uneven,3,true,&cut) == 2 && cut == 1);
        assert(lamina::core::batch_split_groups(two,4,false,&cut) == 1 && cut == 4);
        assert(lamina::core::batch_split_groups(one,2,true,&cut) == 1 && cut == 2);
        assert(lamina::core::batch_split_groups(three,4,true,&cut) == 1 && cut == 4);
        assert(lamina::core::batch_split_groups(two,1,true,&cut) == 1 && cut == 1);
    }
    {   // LAMINA_BATCH_SPLIT_MULTI: three or four slots' runs split into two groups of whole runs, cut where rows balance
        int cut = -1;
        const int four[] = {0,0,1,1,2,2,3,3}, three2[] = {0,0,1,1,2,2}, single4[] = {0,1,2,3}, three[] = {0,1,1,3};
        const int uneven[] = {0,1,1,1,2}, mixed[] = {0,0,1,2,2,3}, two[] = {0,0,1,1}, one[] = {2,2};
        assert(lamina::core::batch_split_groups(four,8,true,true,&cut) == 2 && cut == 4);
        assert(lamina::core::batch_split_groups(three2,6,true,true,&cut) == 2 && cut == 2);   // |2-4| ties |4-2|: earlier
        assert(lamina::core::batch_split_groups(single4,4,true,true,&cut) == 2 && cut == 2);
        assert(lamina::core::batch_split_groups(three,4,true,true,&cut) == 2 && cut == 1);    // boundaries 1 and 3 tie
        assert(lamina::core::batch_split_groups(uneven,5,true,true,&cut) == 2 && cut == 1);   // 1|4 against 4|1: earlier
        assert(lamina::core::batch_split_groups(mixed,6,true,true,&cut) == 2 && cut == 3);    // 3|3 balances best
        assert(lamina::core::batch_split_groups(two,4,true,true,&cut) == 2 && cut == 2);      // two runs: as before
        assert(lamina::core::batch_split_groups(one,2,true,true,&cut) == 1 && cut == 2);
        assert(lamina::core::batch_split_groups(four,8,true,false,&cut) == 1 && cut == 8);    // multi off: as before
        assert(lamina::core::batch_split_groups(four,8,false,true,&cut) == 1 && cut == 8);    // split off: one group
        for (int n = 1; n <= 8; ++n)                                                          // the old form never differs
            for (int mask = 0; mask < 256; ++mask) {
                int s[8], c1 = -1, c2 = -1, k = 0;
                for (int t = 0; t < n; ++t) { if (t > 0 && (mask >> t) & 1) ++k; s[t] = k; }
                assert(lamina::core::batch_split_groups(s,n,true,&c1) == lamina::core::batch_split_groups(s,n,true,false,&c2) && c1 == c2);
            }
    }
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended=false; std::string output; size_t pushed=0, reads=0;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); ++pushed; cv.notify_all(); }
        void settle() { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{return reads>pushed;}); }
    } c;
    ServeIo io;
    io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); ++c.reads; c.cv.notify_all();
        c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;s=std::move(c.input.front());c.input.pop_front();return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s;
        if(s.rfind("INFO batch_slots",0)==0)c.settle();   // every line pushed before run() is queued first
        if(s.rfind("BDONE ",0)==0 && ++dones==4)c.push("QUIT"); };
    set_serve_io(io);
    std::array<std::vector<int32_t>,4> state;
    std::array<std::vector<int32_t>,4> pending;
    int windows=0, max_rows=0, four_windows=0, prefills=0, accepted=0,rejected=0;
    bool cancel_sent=false;
    FlashBatchOps ops;
    ops.prepare=[&](int b,const FlashRequest& r,std::string&) {
        state[b].clear();assert(r.sampling.seed==(uint64_t)(100+b));
        if(b==3)assert(r.image_file=="fixture.sve"); return true; };
    ops.prefill=[&](int b,int64_t from,int64_t n,std::string&) {
        assert(n<=4);assert(from==(int64_t)state[b].size()); ++prefills;
        for(int64_t i=0;i<n;++i)state[b].push_back(10*b+1+(int32_t)from+(int32_t)i);
        return true; };
    ops.decode=[&](const int* rows,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>& slots,int32_t* out,std::string&) {
        ++windows;max_rows=std::max(max_rows,n);std::set<int> active;
        for(auto& p:pending)p.clear();
        for(int i=0;i<n;++i) { int b=rows[i];active.insert(b);
            assert(pos[i]==(int64_t)state[b].size()+(int64_t)pending[b].size());
            pending[b].push_back(tok[i]);out[i]=tok[i]+1;
            assert(slots[b].request.sampling.seed==(uint64_t)(100+b));
        }
        if(active.size()==4) { ++four_windows;
            if(four_windows==3&&!cancel_sent) {
                // Malformed cancellation must not turn into slot zero via atoi.
                c.push("BSTOP not-a-slot");
                c.push("BSTOP 2");
                // A rejected admission cannot clear the cancellation of its busy slot.
                c.push("BGEN 2 1 seed=102 21");cancel_sent=true;
                c.settle();   // all three are taken: the BSTOP applies at this window's commit
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));return true; };
    ops.commit=[&](const int* keep,std::string&) {
        for(int b=0;b<4;++b)if(!pending[b].empty()) {
            assert(keep[b]>=1&&keep[b]<=(int)pending[b].size());
            if(pending[b].size()==2) {if(keep[b]==2)++accepted;else ++rejected;}
            for(int i=0;i<keep[b];++i)state[b].push_back(pending[b][i]);
        }
        return true; };
    ops.draft=[&](int b,int,int,int64_t,int a,const int32_t* picks,int max_drafts,int32_t* out,int& n_out,std::string&) {
        assert(max_drafts==1); out[0]=picks[a]+(b==1?2:1);n_out=1;return true; };
    c.push("BGEN 9 1 1");
    c.push("BGEN 0 300 1");
    c.push("BGEN 0 1 temperature=nan 1");
    c.push("BGEN 0 80 seed=100 1,2,3,4,5,6,7,8,9");
    c.push("BGEN 1 80 seed=101 temperature=0.7 11,12,13,14,15,16,17,18,19");
    c.push("BGEN 2 80 seed=102 21,22,23,24,25,26,27,28,29");
    c.push("BGENI 3 80 seed=103 fixture.sve 31,32,33,34,35,36,37,38,39");
#ifndef FLASH_BATCH_BASELINE
    const auto tp = std::make_shared<TwoPhase>();
    if (two_phase) make_two_phase(ops, tp);
#else
    (void) two_phase;
#endif
    FlashBatchServe serve(4,256,1000,4,mtp,{},std::move(ops),serve_io());
    assert(serve.run()==0);
    record("scenario(mtp=" + std::to_string(mtp) + ")" + (two_phase ? " two-phase" : ""), c.output);
#ifndef FLASH_BATCH_BASELINE
    if (two_phase) {
        check_two_phase("scenario(mtp=" + std::to_string(mtp) + ")", *tp, true);
        assert(!mtp || tp->begins > 0);
        std::printf("PASS two-phase drafts (LAMINA_BATCH_CYCLE): scenario(mtp=%d) prints what the one-phase draft prints; "
                    "%d drafts begun before their commit, ended after it in slot order, %d dropped\n",
                    mtp ? 1 : 0, tp->begins, tp->drops);
    }
#endif
    assert(max_rows==(mtp?8:4)&&four_windows>=3&&prefills==8);
    assert(mtp ? accepted>0&&rejected>0 : accepted==0&&rejected==0);
    assert(c.output.find("INFO batch_slots=4 slot_cache=0 context=256 batch_window=8 batch_mtp=" + std::to_string(mtp?1:0))!=std::string::npos);
    assert(c.output.find("BDONE 0 80 length")!=std::string::npos);
    assert(c.output.find("BDONE 1 80 length")!=std::string::npos);
    assert(c.output.find("BDONE 3 80 length")!=std::string::npos);
    assert(c.output.find("BDONE 2 ")!=std::string::npos&&c.output.find(" cancel ")!=std::string::npos);
    assert(c.output.find("scheduling_max_gap_ms=")!=std::string::npos);
    assert(c.output.find("ERR BGEN: invalid or busy slot")!=std::string::npos);
    assert(c.output.find("ERR invalid prompt, vocabulary id, or per-slot context limit")!=std::string::npos);
    assert(c.output.find("ERR invalid sampling parameters")!=std::string::npos);
    for(int b=0;b<4;++b)for(size_t i=1;i<state[b].size();++i)assert(state[b][i]==state[b][i-1]+1);
    std::printf("PASS: CPU protocol scheduler: MTP=%d, %d windows, %d row capacity, four-slot fairness, isolated seeds/history, %d accepted/%d rejected proposal groups, per-slot cancel, mock image admission, row validation\n",mtp?1:0,windows,max_rows,accepted,rejected);
}

void terminal_failure_scenario(bool numerical, bool solo, bool during_admission, bool affect_admission = false) {
    struct Channel {
        std::mutex mu; std::condition_variable cv; std::deque<std::string> input;
        bool ended = false; std::string output; size_t reads = 0;
    } c;
    ServeIo io; io.in_process = true;
    size_t pushed = 0;
    io.read_line = [&](std::string& line) {
        std::unique_lock<std::mutex> lock(c.mu);
        ++c.reads; c.cv.notify_all();
        c.cv.wait(lock, [&] { return c.ended || !c.input.empty(); });
        if (c.input.empty()) return false;
        line = std::move(c.input.front()); c.input.pop_front(); return true;
    };
    io.end_input = [&] { std::lock_guard<std::mutex> lock(c.mu); c.ended = true; c.cv.notify_all(); };
    io.write = [&](std::string_view line) {
        c.output += line;
        if (line.rfind("INFO batch_slots", 0) == 0) {   // every line pushed before run() is queued first
            std::unique_lock<std::mutex> lock(c.mu);
            c.cv.wait(lock, [&] { return c.reads > pushed; });
        }
    };
    set_serve_io(io);
    if (solo) c.input.push_back("GEN 100 1");
    else for (int b = 0; b < 4; ++b) c.input.push_back("BGEN " + std::to_string(b) + " 100 1");
    pushed = c.input.size();
    FlashBatchOps ops; int four = 0; std::vector<int> affected;
    const std::string error = numerical ? "original non-finite batch logits; poisoned state" :
                                         "ordinary I/O error mentioning non-finite; not a numerical failure";
    ops.prepare = [](int, const FlashRequest&, std::string&) { return true; };
    ops.prefill = [](int, int64_t, int64_t, std::string&) { return true; };
    ops.commit = [](const int*, std::string&) { return true; };
    ops.nonfinite_slots = [&] { return affected; };
    ops.decode = [&](const int*, int n, const int32_t* tokens, const int64_t*,
                     const std::vector<FlashSlot>&, int32_t* picks, std::string& e) {
        if (n == 4) ++four;
        if (solo || (n == 4 && four == (during_admission ? 1 : 2))) {
            if (numerical) affected = solo ? std::vector<int>{0} : std::vector<int>{1, affect_admission ? 3 : 2};
            e = error; return false;
        }
        for (int i = 0; i < n; ++i) picks[i] = tokens[i] + 1;
        return true;
    };
    FlashBatchServe serve(4, 256, 1000, 4, false, {}, std::move(ops), serve_io());
    assert(serve.run() == 1);
    record("terminal_failure(" + std::to_string(numerical) + "," + std::to_string(solo) + "," +
           std::to_string(during_admission) + "," + std::to_string(affect_admission) + ")", c.output);
    std::istringstream lines(c.output); std::string line; int errors = 0, nonfinite = 0, admissions = 0;
    while (std::getline(lines, line)) {
        std::istringstream split(line); std::vector<std::string> fields; std::string word;
        while (split >> word) fields.push_back(word);
        if (fields.empty()) continue;
        if (fields[0] == "BADM" && fields.size() > 2 && fields[1] == "3" && fields[2] == "0") ++admissions;
        if (fields[0] != "DONE" && fields[0] != "BDONE") continue;
        const std::string finish = fields[fields[0] == "DONE" ? 5 : 3];
        if (finish != "error" && finish != "nonfinite") continue;
        assert(lamina::program::terminal_engine_fatal(fields));
        const auto message = lamina::program::terminal_error_message(fields);
        assert(!message.empty());
        if (finish == "nonfinite") { ++nonfinite; assert(message == error); }
        else ++errors;
        if (!solo && fields[0] == "BDONE" && finish == "nonfinite") assert(fields[1] == "1" || fields[1] == "2");
        if (!solo && fields[0] == "DONE") assert(finish == (numerical && affect_admission ? "nonfinite" : "error"));
    }
    assert(nonfinite == (numerical ? solo ? 1 : 2 : 0));
    assert(errors == (solo ? numerical ? 0 : 1 : numerical ? 2 : 4));
    assert(!during_admission || solo || admissions == 1);
    assert(c.output.find("ERR ") == std::string::npos); // tracked requests receive their own terminal record
    std::printf("PASS scoped terminal failure: numerical=%d solo=%d admission=%d; correct original error and peer scope\n",
                numerical, solo, during_admission);
}


// Multi-draft batch MTP: the committed sequence is exactly the target's own (each pick is token + 1), whatever the
// drafts; each slot gets its fair share of the eight-row window; max_new, context and EOS bound every chain.
void multi_draft_scenario(int nslots, int max_drafts, int64_t max_new, int64_t eos_token, bool bad_count,
                          bool two_phase = false) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended=false; std::string output; size_t pushed=0, reads=0;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); ++pushed; cv.notify_all(); }
        void settle() { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{return reads>pushed;}); }
    } c;
    ServeIo io; io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); ++c.reads; c.cv.notify_all();
        c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;s=std::move(c.input.front());c.input.pop_front();return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s;
        if(s.rfind("INFO batch_slots",0)==0)c.settle();   // every line pushed before run() is queued first
        if(s.rfind("BDONE ",0)==0 && ++dones==nslots)c.push("QUIT"); };
    set_serve_io(io);
    std::array<std::vector<int32_t>,4> state, pending;
    std::array<int,4> max_slot_rows{}, offered{}, accepted{};
    int max_window=0, windows=0, last_active=0, max_chain_when_shared=0;
    FlashBatchOps ops;
    ops.prepare=[&](int b,const FlashRequest&,std::string&) { state[b].clear(); return true; };
    ops.prefill=[&](int b,int64_t from,int64_t n,std::string&) {
        for(int64_t i=0;i<n;++i)state[b].push_back(100*b+1+(int32_t)from+(int32_t)i); return true; };
    ops.decode=[&](const int* rows,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>&,int32_t* out,std::string&) {
        ++windows; max_window=std::max(max_window,n); assert(n<=8);
        for(auto& p:pending)p.clear();
        std::array<int,4> per{};
        for(int i=0;i<n;++i) { int b=rows[i]; ++per[b];
            assert(pos[i]==(int64_t)state[b].size()+(int64_t)pending[b].size());
            pending[b].push_back(tok[i]); out[i]=tok[i]+1; }
        int active=0; for(int b=0;b<4;++b) if(per[b]) { ++active; max_slot_rows[b]=std::max(max_slot_rows[b],per[b]); }
        last_active=active;
        for(int b=0;b<4;++b) assert(per[b]<=std::min(1+max_drafts, std::max(1,8/std::max(1,active))));   // fair share in this window
        return true; };
    ops.commit=[&](const int* keep,std::string&) {
        for(int b=0;b<4;++b)if(!pending[b].empty()) {
            assert(keep[b]>=1&&keep[b]<=(int)pending[b].size());
            offered[b]+=(int)pending[b].size()-1; accepted[b]+=keep[b]-1;
            for(int i=0;i<keep[b];++i)state[b].push_back(pending[b][i]);
        }
        return true; };
    ops.draft=[&](int b,int,int,int64_t,int a,const int32_t* picks,int md,int32_t* out,int& n_out,std::string&) {
        // The chain limit is this slot's share of the window, never above the configured width.
        assert(md>=1 && md<=std::min(max_drafts,7));
        if(last_active>=2) max_chain_when_shared=std::max(max_chain_when_shared,md);
        if(bad_count) { n_out=md+1; return true; }
        // slot b drafts b%3 correct continuations, then wrong ones: full, partial and zero acceptance
        const int good=b%3; n_out=md;
        for(int j=0;j<md;++j) out[j]= j<good+1 ? picks[a]+1+j : picks[a]+1000+j;
        if(b==3) n_out=0; // a slot whose drafter keeps nothing still decodes one row
        return true; };
    ops.report=[&](int b){ return "fixture_report="+std::to_string(b); };
    for(int b=0;b<nslots;++b) c.push("BGEN "+std::to_string(b)+" "+std::to_string(max_new)+" "+std::to_string(100*b+1)+","+std::to_string(100*b+2)+","+std::to_string(100*b+3));
    std::vector<int64_t> eos; if(eos_token>=0) eos.push_back(eos_token);
#ifndef FLASH_BATCH_BASELINE
    const auto tp = std::make_shared<TwoPhase>();
    if (two_phase) make_two_phase(ops, tp);
#else
    (void) two_phase;
#endif
    FlashBatchServe serve(4,256,100000,4,true,eos,std::move(ops),serve_io(),max_drafts);
    const int rc=serve.run();
    const std::string name = "multi_draft(" + std::to_string(nslots) + "," + std::to_string(max_drafts) + "," +
                             std::to_string(max_new) + "," + std::to_string(eos_token) + "," + std::to_string(bad_count) + ")";
    record(name + (two_phase ? " two-phase" : ""), c.output);
#ifndef FLASH_BATCH_BASELINE
    if (two_phase) {
        check_two_phase(name, *tp, !bad_count);
        std::printf("PASS two-phase drafts (LAMINA_BATCH_CYCLE): %s prints what the one-phase draft prints (%d begun, "
                    "%d dropped)\n", name.c_str(), tp->begins, tp->drops);
    }
#endif
    if(bad_count) {
        assert(rc==1);
        assert(c.output.find("error_hex="+lamina::program::terminal_error_hex("batch drafter returned an out-of-range proposal count"))!=std::string::npos);
        assert(c.output.find(" error ")!=std::string::npos && c.output.find("engine_fatal=1")!=std::string::npos);
        std::printf("PASS multi-draft: out-of-range drafter count fails closed\n"); return;
    }
    assert(rc==0);
    assert(c.output.find("batch_drafts="+std::to_string(max_drafts))!=std::string::npos);
    for(int b=0;b<nslots;++b) {
        for(size_t i=1;i<state[b].size();++i) assert(state[b][i]==state[b][i-1]+1);   // exact target sequence
        const int64_t produced=(int64_t)state[b].size()-2;                           // prompt-1 prefilled + produced
        if(eos_token>=0 && eos_token/100==b) {
            assert(state[b].back()+1==eos_token || state[b].back()==eos_token-1);
            assert(c.output.find("BDONE "+std::to_string(b)+" ")!=std::string::npos);
        } else {
            assert(produced==max_new);
            assert(c.output.find("BDONE "+std::to_string(b)+" "+std::to_string(max_new)+" length")!=std::string::npos);
        }
        assert(max_slot_rows[b]<=1+max_drafts);
        if(b%3>=1 && max_drafts>=2 && b!=3) assert(accepted[b]>0);
        if(b==3) assert(offered[b]==0);
        // The slot's BDONE carries its own verified/kept draft counts and the adapter's report fields.
        const std::string head="BDONE "+std::to_string(b)+" ";
        const size_t at=c.output.find(head); assert(at!=std::string::npos);
        const std::string line=c.output.substr(at,c.output.find('\n',at)-at);
        assert(line.find(" drafts_offered="+std::to_string(offered[b])+" ")!=std::string::npos);
        assert(line.find(" drafts_accepted="+std::to_string(accepted[b]))!=std::string::npos);
        assert(line.find(" fixture_report="+std::to_string(b))!=std::string::npos);
    }
    assert(max_window<=8);
    if(nslots>=2) assert(max_chain_when_shared<=std::max(1,8/2-1));   // never drafts past a shared window's room
    std::printf("PASS multi-draft: slots=%d max_drafts=%d max_new=%lld eos=%lld, %d windows, max window %d, per-slot caps held, target-exact commits\n",
                nslots,max_drafts,(long long)max_new,(long long)eos_token,windows,max_window);
}


// LAMINA_BATCH_SLOT_RESUME: a prompt that extends exactly what a slot's sessions hold resumes them (no reset) and only
// the rest is read; anything else is prepared and read from the start, as without the option.
void resume_scenario(bool with_resume) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input; bool ended=false; std::string output;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); cv.notify_all(); }
    } c;
    ServeIo io; io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;
        s=std::move(c.input.front());
        c.input.pop_front();
        return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s; if(s.rfind("DONE ",0)==0 && ++dones==4)c.push("QUIT"); };
    set_serve_io(io);
    std::vector<int32_t> state;                       // slot 0's fed tokens, as its sessions would hold them
    std::vector<int32_t> pending;
    std::vector<std::string> calls;                    // prepare / resume, in order
    std::vector<int64_t> prompt_now;                   // the request being read
    std::vector<int64_t> first_prefill;                // per request: where its prompt read started (-1: none)
    FlashBatchOps ops;
    ops.prepare=[&](int b,const FlashRequest& r,std::string&) { assert(b==0); state.clear(); prompt_now=r.prompt; calls.push_back("prepare");
        first_prefill.push_back(-1); return true; };
    if(with_resume) ops.resume=[&](int b,const FlashRequest& r,std::string&) { assert(b==0);
        assert(state.size()<r.prompt.size());
        for(size_t i=0;i<state.size();++i)assert((int64_t)state[i]==r.prompt[i]);   // the held tokens are the prompt's start
        prompt_now=r.prompt; calls.push_back("resume"); first_prefill.push_back(-1); return true; };
    ops.prefill=[&](int b,int64_t from,int64_t n,std::string&) { assert(b==0&&from==(int64_t)state.size());
        if(first_prefill.back()<0)first_prefill.back()=from;
        for(int64_t i=0;i<n;++i)state.push_back((int32_t)prompt_now[(size_t)(from+i)]);
        return true; };
    ops.decode=[&](const int* rows,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>&,int32_t* out,std::string&) {
        pending.clear();
        for(int i=0;i<n;++i) { assert(rows[i]==0); assert(pos[i]==(int64_t)state.size()+(int64_t)pending.size());
            pending.push_back(tok[i]); out[i]=tok[i]+1; }
        return true; };
    ops.commit=[&](const int* keep,std::string&) { for(int i=0;i<keep[0];++i)state.push_back(pending[(size_t)i]); return true; };
    ops.draft=[&](int,int,int,int64_t,int,const int32_t*,int,int32_t*,int& n_out,std::string&) { n_out=0; return true; };
    // 1: a first request; it generates 6,7,8 and holds 1..7 (the last pick, 8, is not fed)
    c.push("GEN 3 1,2,3,4,5");
    // 2: the server's promotion of a lone request: its prompt and what it generated -> resume, nothing to read
    c.push("GEN 2 1,2,3,4,5,6,7,8");
    // 3: a prompt that extends what slot 0 holds (1..9 fed after request 2) -> resume, read only from 9
    c.push("GEN 1 1,2,3,4,5,6,7,8,9,10,11,12");
    // 4: a different conversation -> prepared and read from the start
    c.push("GEN 1 7,7,7,7");
    FlashBatchServe serve(1,4096,1000,4,false,{},std::move(ops),serve_io());
    assert(serve.run()==0);
    record("resume_scenario(" + std::to_string(with_resume) + ")", c.output);
    if(with_resume) {
        assert((calls==std::vector<std::string>{"prepare","resume","resume","prepare"}));
        assert(first_prefill[0]==0 && first_prefill[1]==-1 && first_prefill[2]==9 && first_prefill[3]==0);
    } else {
        assert((calls==std::vector<std::string>{"prepare","prepare","prepare","prepare"}));
        assert(first_prefill[0]==0 && first_prefill[1]==0 && first_prefill[2]==0 && first_prefill[3]==0);
    }
    assert(c.output.find("T 6\nT 7\nT 8\n")!=std::string::npos);
    std::printf("PASS slot resume=%d: %s\n", with_resume?1:0, with_resume?"held prefix resumed, only the rest read":"unchanged");
}

// Without LAMINA_BATCH_TURN_REUSE (with and without LAMINA_BATCH_SLOT_RESUME): prompts with <|im_start|> (900 here),
// a read that ends without decoding (max_new=0) and its extension. The scheduler's calls, chunks and lines must be
// ebf99df6's: no chunk cut at a turn boundary, nothing kept after the max_new=0 read, DONE field 8 always 0. Its
// transcript (lines and the fixture's call log) is part of the baseline, so this runs against that header too.
void off_switch_scenario(bool with_resume) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input; bool ended=false; std::string output;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); cv.notify_all(); }
    } c;
    ServeIo io; io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;
        s=std::move(c.input.front()); c.input.pop_front(); return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s; if(s.rfind("DONE ",0)==0 && ++dones==4)c.push("QUIT"); };
    set_serve_io(io);
    std::vector<int32_t> state, pending;
    std::vector<int64_t> prompt_now;
    std::string calls;
    FlashBatchOps ops;
    ops.prepare=[&](int,const FlashRequest& r,std::string&) { state.clear(); prompt_now=r.prompt; calls+="#prepare\n"; return true; };
    if(with_resume) ops.resume=[&](int,const FlashRequest& r,std::string&) { prompt_now=r.prompt; calls+="#resume "+std::to_string(state.size())+"\n"; return true; };
    ops.prefill=[&](int,int64_t from,int64_t n,std::string&) { assert(from==(int64_t)state.size());
        calls+="#prefill "+std::to_string(from)+" "+std::to_string(n)+"\n";
        for(int64_t i=0;i<n;++i)state.push_back((int32_t)prompt_now[(size_t)(from+i)]);
        return true; };
    ops.decode=[&](const int*,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>&,int32_t* out,std::string&) {
        pending.clear();
        for(int i=0;i<n;++i) { assert(pos[i]==(int64_t)state.size()+(int64_t)pending.size()); pending.push_back(tok[i]); out[i]=tok[i]+1; }
        return true; };
    ops.commit=[&](const int* keep,std::string&) { for(int i=0;i<keep[0];++i)state.push_back(pending[(size_t)i]); return true; };
    ops.draft=[&](int,int,int,int64_t,int,const int32_t*,int,int32_t*,int& n_out,std::string&) { n_out=0; return true; };
#ifndef FLASH_BATCH_BASELINE
    ops.turn.turn_token=900;   // configured tokens, but no depth and no checkpoint/restore: turn reuse stays off
#endif
    c.push("GEN 2 1,2,900,4,5,900,7");            // holds 1,2,900,4,5,900,7,8 (its picks 8, 9)
    c.push("GEN 0 1,2,900,4,5,900,7,8,9,10");     // extends that: resumed at 8 (with resume), no decode
    c.push("GEN 1 1,2,900,4,5,900,7,8,9,10,11");  // extends what the max_new=0 read read: prepared, as before
    c.push("GEN 1 1,2,900,4,99");                 // agrees to the first 900's turn: prepared
    FlashBatchServe serve(1,4096,1000,4,false,{},std::move(ops),serve_io());
    assert(serve.run()==0);
    record("off_switch_scenario(" + std::to_string(with_resume) + ")", c.output + calls);
    const std::string want = with_resume
        ? "#prepare\n#prefill 0 4\n#prefill 4 2\n#resume 8\n#prefill 8 1\n#prepare\n#prefill 0 4\n#prefill 4 4\n#prefill 8 2\n#prepare\n#prefill 0 4\n"
        : "#prepare\n#prefill 0 4\n#prefill 4 2\n#prepare\n#prefill 0 4\n#prefill 4 4\n#prefill 8 1\n#prepare\n#prefill 0 4\n"
          "#prefill 4 4\n#prefill 8 2\n#prepare\n#prefill 0 4\n";
    if(calls!=want) std::fprintf(stderr,"%s",calls.c_str());
    assert(calls==want);
    assert(c.output.find(" turn_reuse=")==std::string::npos && c.output.find("reused=")==std::string::npos);
    std::istringstream lines(c.output); std::string line;
    while(std::getline(lines,line)) if(line.rfind("DONE ",0)==0) assert(line.find(" 0 0 0 0 0")!=std::string::npos);
    std::printf("PASS off switches, resume=%d: no turn cut, nothing kept after a max_new=0 read, DONE field 8 0\n", with_resume?1:0);
}

#ifndef FLASH_BATCH_BASELINE
// LAMINA_BATCH_TURN_REUSE: the pure rules - where a prompt's turn checkpoint goes, and what a slot serves of a prompt.
void turn_rules() {
    using V = std::vector<int64_t>;
    constexpr int64_t T = 900, R = 901;   // <|im_start|>, a tail role
    // the last turn token in (from, total): never the last prompt token, never at or before `from`
    assert(flash_turn_checkpoint(V{5,6,900,7,900,8}, 0, T, -1) == 4);
    assert(flash_turn_checkpoint(V{5,6,900,7,8,900}, 0, T, -1) == 2);   // (the last token is not a cut)
    assert(flash_turn_checkpoint(V{5,6,900,7,900,8}, 4, T, -1) == 0);
    assert(flash_turn_checkpoint(V{5,6,900,7,900,8}, 3, T, -1) == 4);
    assert(flash_turn_checkpoint(V{5,6,7,8}, 0, T, -1) == 0);
    assert(flash_turn_checkpoint(V{5,6,900,7,900,8}, 0, -1, -1) == 0);
    // a short trailing turn of the tail role stays out: the cut moves in front of it
    assert(flash_turn_checkpoint(V{5,900,6,900,901,7,900,8}, 0, T, R) == 3);
    assert(flash_turn_checkpoint(V{5,900,6,900,902,7,900,8}, 0, T, R) == 6);
    assert(flash_turn_checkpoint(V{5,900,6,900,901,7,900,8}, 3, T, R) == 6);   // (that turn starts at `from`)
    const std::vector<FlashTurnCkpt> ck{{2, 0, 900}, {4, 1, 900}};
    const std::vector<int32_t> held{5,6,900,7,900,8,9};
    auto reuse = [&](const V& p, bool ok, bool resume, bool restore) { return flash_reuse(held, ok, ck, p, resume, restore); };
    FlashReuse r = reuse(V{5,6,900,7,900,8,9,10}, true, true, true);   // extends held exactly: resume all of it
    assert(r.from == 7 && r.ckpt == -1);
    r = reuse(V{5,6,900,7,900,8,9,10}, true, false, true);             // without resume: the deepest checkpoint
    assert(r.from == 4 && r.ckpt == 1);
    r = reuse(V{5,6,900,7,900,1,2}, true, true, true);                 // a new turn after the last boundary
    assert(r.from == 4 && r.ckpt == 1);
    r = reuse(V{5,6,900,7,1,2}, true, true, true);                     // the boundary token differs: the one before
    assert(r.from == 2 && r.ckpt == 0);
    r = reuse(V{5,6,900,3,900,1}, true, true, true);                   // diverges at 3
    assert(r.from == 2 && r.ckpt == 0);
    r = reuse(V{5,6,901,7,900,1}, true, true, true);                   // diverges below every checkpoint
    assert(r.from == 0 && r.ckpt == -1);
    r = reuse(V{5,6,900,7,900,1}, false, true, true);                  // the slot holds nothing it can vouch for
    assert(r.from == 0);
    r = reuse(V{5,6,900,7,900,1}, true, true, false);                  // restore off
    assert(r.from == 0);
    r = reuse(V{5,6,900,7,900}, true, true, true);                     // a checkpoint at the prompt's last token
    assert(r.from == 4 && r.ckpt == 1);
    r = reuse(V{5,6,900,7}, true, true, true);                         // a prompt shorter than a checkpoint
    assert(r.from == 2 && r.ckpt == 0);
    std::printf("PASS turn rules: checkpoint placement (tail role, bounds) and reuse choice (resume, deepest checkpoint)\n");
}

// LAMINA_BATCH_TURN_REUSE: a fake model whose fixed-size state cannot be rolled back (a running hash of every token
// read, like the GDN state), whose K/V cells and drafter cells are overwritten per position, and whose checkpoints
// copy the fixed-size state.  Every read checks that the state below its start is exactly a fresh read's, and every
// request's first decode window that the whole prompt's is: a restore at the wrong place, a stale cell below the read
// or a drafter cell paired with another token fails there.
namespace turn_fixture {
uint64_t mix(uint64_t h, int64_t t) { return (h ^ (uint64_t) (t + 1)) * 1099511628211ull; }
uint64_t fresh(const std::vector<int64_t>& p, int64_t n) {
    uint64_t h = 14695981039346656037ull;
    for (int64_t i = 0; i < n; ++i) h = mix(h, p[(size_t) i]);
    return h;
}
struct Slot {
    std::vector<int64_t> kv, dk;   // per position: the token read there; the drafter's cell: the token after it
    uint64_t rec = 0;              // the fixed-size state
    int64_t len = 0;               // positions [0, len) read
    std::vector<int64_t> prompt;
    bool first_window = true, read_noted = false;
    std::array<std::pair<uint64_t, int64_t>, 4> saved{};   // the checkpoint buffers: (state, position)
    std::vector<int32_t> pend, picks;
    int64_t pend_at = 0;
    void check_below(int64_t n) const {   // positions [0, n) exactly as a fresh read of the prompt leaves them
        assert(len == n && rec == fresh(prompt, n));
        for (int64_t i = 0; i < n; ++i) {
            assert(kv[(size_t) i] == prompt[(size_t) i]);
            assert(dk[(size_t) i] == prompt[(size_t) i + 1]);
        }
    }
};
std::string ids(const std::vector<int64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}
std::vector<int64_t> cat(std::vector<int64_t> a, const std::vector<int64_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
std::vector<int64_t> head(const std::vector<int64_t>& a, size_t n) { return std::vector<int64_t>(a.begin(), a.begin() + (ptrdiff_t) n); }
struct Harness {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input; bool ended=false; std::string output;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); cv.notify_all(); }
    } c;
    ServeIo io;
    std::array<Slot, 2> slot;
    std::vector<std::string> events;
    int dones = 0, quit_after = 0, depth_ = 0;
    FlashBatchOps ops;
    std::string at(const char* what, int b, int64_t p) { return std::string(what) + " " + std::to_string(b) + "@" + std::to_string(p); }
    void note_read(int b, int64_t from) { Slot& s=slot[(size_t)b]; if(!s.read_noted) { s.read_noted=true; events.push_back(at("read",b,from)); } }
    Harness(int depth, bool resume, int quit) : quit_after(quit), depth_(depth) {
        io.in_process=true;
        io.read_line=[this](std::string& s) { std::unique_lock<std::mutex> l(c.m); c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
            if(c.input.empty())return false;
            s=std::move(c.input.front()); c.input.pop_front(); return true; };
        io.end_input=[this] { std::lock_guard<std::mutex> l(c.m); c.ended=true; c.cv.notify_all(); };
        io.write=[this](std::string_view s) { c.output+=s; if(s.rfind("DONE ",0)==0 && ++dones==quit_after) c.push("QUIT"); };
        set_serve_io(io);
        for (auto& s : slot) { s.kv.assign(64, -7); s.dk.assign(64, -7); s.rec=fresh({},0); }
        ops.prepare=[this](int b,const FlashRequest& r,std::string&) { Slot& s=slot[(size_t)b];
            s.len=0; s.rec=fresh(r.prompt,0); s.prompt=r.prompt; s.first_window=true; s.read_noted=false;
            std::fill(s.kv.begin(), s.kv.end(), -3);   // (the session is zeroed; the drafter's cells are not)
            events.push_back(at("prepare",b,0)); return true; };
        if(resume) ops.resume=[this](int b,const FlashRequest& r,std::string&) { Slot& s=slot[(size_t)b];
            s.prompt=r.prompt; s.first_window=true; s.read_noted=false; events.push_back(at("resume",b,s.len)); return true; };
        ops.prefill=[this](int b,int64_t from,int64_t n,std::string&) { Slot& s=slot[(size_t)b];
            assert(n>=1 && n<=4);
            note_read(b,from);
            s.check_below(from);
            for(int64_t i=from;i<from+n;++i) {   // (the drafter's cell reads the token after the chunk's last)
                s.kv[(size_t)i]=s.prompt[(size_t)i]; s.dk[(size_t)i]=s.prompt[(size_t)i+1]; s.rec=mix(s.rec,s.prompt[(size_t)i]); }
            s.len=from+n; return true; };
        ops.decode=[this](const int* rows,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>&,int32_t* out,std::string&) {
            for(auto& s:slot) { s.pend.clear(); s.picks.clear(); }
            for(int i=0;i<n;++i) { Slot& s=slot[(size_t)rows[i]];
                if(s.first_window) { s.check_below((int64_t)s.prompt.size()-1); s.first_window=false; }
                if(s.pend.empty()) s.pend_at=pos[i];
                assert(pos[i]==s.len+(int64_t)s.pend.size());
                s.pend.push_back(tok[i]); out[i]=tok[i]+1; s.picks.push_back(out[i]); }
            return true; };
        ops.commit=[this](const int* keep,std::string&) {
            for(int b=0;b<2;++b) { Slot& s=slot[(size_t)b]; if(s.pend.empty()) continue;
                for(int j=0;j<keep[b];++j) { const int64_t p=s.pend_at+j;
                    s.kv[(size_t)p]=s.pend[(size_t)j]; s.dk[(size_t)p]=s.picks[(size_t)j]; s.rec=mix(s.rec,s.pend[(size_t)j]); ++s.len; } }
            return true; };
        ops.draft=[](int,int,int,int64_t,int,const int32_t*,int,int32_t*,int& n_out,std::string&) { n_out=0; return true; };
        ops.turn.depth=depth; ops.turn.turn_token=900; ops.turn.tail_role_token=901;
        ops.turn.checkpoint=[this](int b,int buf,int64_t pos) { Slot& s=slot[(size_t)b];
            assert(buf>=0 && buf<depth_ && pos==s.len);   // saved right after the chunk that ends at it
            assert(s.prompt[(size_t)pos]==900);
            s.saved[(size_t)buf]={s.rec,pos}; events.push_back(at("ckpt",b,pos)); return true; };
        ops.turn.restore=[this](int b,int buf,int64_t pos,const FlashRequest& r,std::string& why) { Slot& s=slot[(size_t)b];
            assert(buf>=0 && buf<depth_ && r.image_file.empty());
            if(r.sampling.seed==777) { why="declined by the fixture"; events.push_back(at("decline",b,pos)); return false; }
            assert(s.saved[(size_t)buf].second==pos);
            s.rec=s.saved[(size_t)buf].first; s.len=pos; s.prompt=r.prompt; s.first_window=true; s.read_noted=false;
            events.push_back(at("restore",b,pos)); return true; };
    }
    std::vector<int64_t> reused() const {   // field 8 of every DONE line, in order
        std::vector<int64_t> out; std::istringstream lines(c.output); std::string line;
        while(std::getline(lines,line)) if(line.rfind("DONE ",0)==0) {
            std::istringstream f(line); std::string w; for(int k=0;k<=8;++k) f>>w; out.push_back(std::stoll(w)); }
        return out;
    }
};
}  // namespace turn_fixture

// A chat in one slot (solo requests), 900 standing for <|im_start|> and 901 for a tail role: the next turn, a
// regenerate, an exact continuation, an edited last message, another conversation, a tail-role turn, an image request,
// a declined restore and a read that ends without decoding.  depth: checkpoints per slot; resume: SLOT_RESUME too.
void turn_scenario(int depth, bool resume) {
    using namespace turn_fixture;
    Harness h(depth, resume, 12);
    const std::vector<int64_t> P1{5,6,7,900,11,12,900,21};
    const std::vector<int64_t> P2{5,6,7,900,11,12,900,31,32,33,900,40,41,900,50};   // P1's answer re-rendered
    const std::vector<int64_t> P4=cat(P2,{51,52});      // what the slot holds after P2 again, and its last pick
    const std::vector<int64_t> P5=cat(head(P2,11),{77,78,900,50});                  // the last user message edited
    const std::vector<int64_t> P6{7,7,7,900,8};
    const std::vector<int64_t> P7{7,7,7,900,6,900,901,60,900,70};                   // a tail-role turn before the last
    const std::vector<int64_t> Q{7,7,7,900,6,900,901,61,900,71};
    const std::vector<int64_t> Q2=cat(Q,{73});
    h.c.push("GEN 3 "+ids(P1));                 // 1: read from 0, checkpoint before the last <|im_start|> (6)
    h.c.push("GEN 2 "+ids(P2));                 // 2: the next turn: restore 6, read from there, checkpoint 13
    h.c.push("GEN 2 "+ids(P2));                 // 3: a regenerate: restore 13
    h.c.push("GEN 2 "+ids(P4));                 // 4: extends exactly what the slot holds: resume (else restore 13)
    h.c.push("GEN 1 "+ids(P5));                 // 5: an edited last message: only a deeper chain has a checkpoint (6)
    h.c.push("GEN 1 "+ids(P6));                 // 6: another conversation: read from 0, checkpoint 3
    h.c.push("GEN 1 "+ids(P7));                 // 7: restore 3; the checkpoint goes before the tail-role turn (5)
    h.c.push("GENI 1 fixture.sve "+ids(P7));    // 8: an image: read from 0, no checkpoint, nothing kept
    h.c.push("GEN 1 "+ids(P7));                 // 9: read from 0 again
    h.c.push("GEN 1 seed=777 "+ids(P7));        // 10: the adapter declines the restore: read from 0
    h.c.push("GEN 0 "+ids(Q));                  // 11: restore 5, checkpoint 8, no decode: the slot keeps what it read
    h.c.push("GEN 1 "+ids(Q2));                 // 12: extends that read: resume at 9 (else restore 8)
    FlashBatchServe serve(2,4096,1000,4,false,{},h.ops,serve_io());
    assert(serve.run()==0);
    std::vector<std::string> want{"prepare 0@0","read 0@0","ckpt 0@6",
                                  "restore 0@6","read 0@6","ckpt 0@13",
                                  "restore 0@13","read 0@13"};
    if(resume) want.push_back("resume 0@16"); else { want.push_back("restore 0@13"); want.push_back("read 0@13"); }
    if(depth>=2) { want.push_back("restore 0@6"); want.push_back("read 0@6"); }
    else { want.push_back("prepare 0@0"); want.push_back("read 0@0"); }
    for(const char* e : {"ckpt 0@13", "prepare 0@0","read 0@0","ckpt 0@3", "restore 0@3","read 0@3","ckpt 0@5",
                         "prepare 0@0","read 0@0", "prepare 0@0","read 0@0","ckpt 0@5",
                         "decline 0@5","prepare 0@0","read 0@0","ckpt 0@5", "restore 0@5","read 0@5","ckpt 0@8"})
        want.push_back(e);
    if(resume) { want.push_back("resume 0@9"); want.push_back("read 0@9"); }
    else { want.push_back("restore 0@8"); want.push_back("read 0@8"); }
    if(h.events!=want) { for(const auto& e:h.events) std::fprintf(stderr,"  event %s\n",e.c_str()); }
    assert(h.events==want);
    const std::vector<int64_t> reused{0, 6, 13, resume ? 16 : 13, depth>=2 ? 6 : 0, 0, 3, 0, 0, 0, 5, resume ? 9 : 8};
    assert(h.reused()==reused);
    assert(h.c.output.find("T 22\nT 23\nT 24\n")!=std::string::npos);
    assert(h.c.output.find(" turn_reuse="+std::to_string(depth)+"\n")!=std::string::npos);
    std::printf("PASS turn reuse depth=%d resume=%d: next turn, regenerate, %s, edited message %s, tail role, image, "
                "declined restore, kept read; every read starts on a fresh read's exact state\n", depth, resume?1:0,
                resume?"exact continuation resumed":"exact continuation restored", depth>=2?"restored":"read anew");
}

// A restore at a shallower checkpoint drops the deeper ones: the read from there overwrites the cells they name, so a
// later prompt that matches the new stream to a deeper position must not restore the old stream's state there.
void turn_truncate_scenario() {
    using namespace turn_fixture;
    Harness h(2, true, 4);
    const std::vector<int64_t> P1{5,6,7,900,11,12,900,21};
    const std::vector<int64_t> P2{5,6,7,900,11,12,900,31,32,33,900,40,41,900,50};
    const std::vector<int64_t> R=cat(head(P2,7),{1,2,3,4,5,6,898});   // no turn boundary after 6; it decodes 899, 900
    const std::vector<int64_t> N=cat(head(R,13),{900,1});              // agrees with that stream to 13, a 900 there
    h.c.push("GEN 3 "+ids(P1));
    h.c.push("GEN 2 "+ids(P2));
    h.c.push("GEN 2 "+ids(R));
    h.c.push("GEN 1 "+ids(N));
    FlashBatchServe serve(2,4096,1000,4,false,{},h.ops,serve_io());
    assert(serve.run()==0);
    const std::vector<std::string> want{"prepare 0@0","read 0@0","ckpt 0@6", "restore 0@6","read 0@6","ckpt 0@13",
                                        "restore 0@6","read 0@6", "restore 0@6","read 0@6","ckpt 0@13"};
    if(h.events!=want) { for(const auto& e:h.events) std::fprintf(stderr,"  event %s\n",e.c_str()); }
    assert(h.events==want);
    std::printf("PASS turn reuse: a restore drops the deeper checkpoints of the stream it leaves\n");
}

// Two slots (admissions): a conversation's next turn admitted into another slot is read anew there (and replaces that
// slot's conversation); into its own slot it restores the turn checkpoint.
void turn_slots_scenario() {
    using namespace turn_fixture;
    Harness h(1, true, 4);
    const std::vector<int64_t> A1{5,6,7,900,11,900,21}, B1{8,8,900,12,900,22}, A2{5,6,7,900,11,900,31,900,41};
    h.c.push("BGEN 0 1 "+ids(A1));
    h.c.push("BGEN 1 1 "+ids(B1));
    h.c.push("BGEN 1 1 "+ids(A2));
    h.c.push("BGEN 0 1 "+ids(A2));
    FlashBatchServe serve(2,4096,1000,4,false,{},h.ops,serve_io());
    assert(serve.run()==0);
    const std::vector<std::string> want{"prepare 0@0","read 0@0","ckpt 0@5", "prepare 1@0","read 1@0","ckpt 1@4",
                                        "prepare 1@0","read 1@0","ckpt 1@7", "restore 0@5","read 0@5","ckpt 0@7"};
    if(h.events!=want) { for(const auto& e:h.events) std::fprintf(stderr,"  event %s\n",e.c_str()); }
    assert(h.events==want);
    assert((h.reused()==std::vector<int64_t>{0,0,0,5}));
    std::printf("PASS turn reuse, two slots: each slot restores only its own conversation's checkpoint\n");
}

// LAMINA_BATCH_CONCURRENT: the doorbell protocol of a concurrent split window, through batch_ring_word, which the
// verifier's routers (record_window) and its host loop (run) both use.  The two token groups' routers ring in either
// order; the host serves the rings in order k = 0, 1, ... (layer k / 2, group k % 2) and must never serve a group's ring
// before that group's own router rang it: its mapped rows would not be written yet.
void concurrent_ring_scenario() {
    using lamina::core::batch_concurrent_groups;
    using lamina::core::batch_ring_word;
    // a batch window of two groups with the switch on; never --spec-split's halves of one sequence, never one group
    assert(batch_concurrent_groups(true, 2, true));
    assert(!batch_concurrent_groups(false, 2, true));
    assert(!batch_concurrent_groups(true, 1, true));
    assert(!batch_concurrent_groups(true, 2, false));
    {   // LAMINA_BATCH_CONCURRENT_MIN_ROWS: every slot run at least that long
        using lamina::core::batch_runs_at_least;
        const int one_row[3] = {0, 1, 3}, two_rows[6] = {0, 0, 1, 1, 3, 3}, mixed[5] = {0, 0, 1, 2, 2};
        assert(batch_runs_at_least(one_row, 3, 1) && batch_runs_at_least(one_row, 3, 0));   // off: every window
        assert(!batch_runs_at_least(one_row, 3, 2));                                         // the fault run's layout
        assert(batch_runs_at_least(two_rows, 6, 2) && !batch_runs_at_least(two_rows, 6, 3));
        assert(!batch_runs_at_least(mixed, 5, 2));                                           // one one-row run
    }
    {   // --expert-math exact: the two groups' expert input rows share no byte while the lanes run side by side, A at
        // one layer and B at another, of either format (UD-Q6_K_XL: Q6_K or Q8_0 gate/up, Q8_K or Q8_0 rows)
        using lamina::core::batch_exact_rows;
        const int64_t q8k = 2560 / 256 * 292, q80 = 2560 / 32 * 34, fmt_rows[2] = {q8k, q80}, cap = 8 * q8k;
        bool one_buffer_overlaps = false;
        for (int T = 2; T <= 8; ++T)
            for (int cut = 1; cut < T; ++cut)
                for (int64_t ra : fmt_rows)
                    for (int64_t rb : fmt_rows) {
                        const auto a = batch_exact_rows(0, 0, cut, ra, true), b = batch_exact_rows(1, cut, T - cut, rb, true);
                        assert(a.lane == 0 && b.lane == 1 && a.last <= cap && b.last <= cap);
                        assert(a.lane != b.lane || a.last <= b.first || b.last <= a.first);
                        // one lane: both groups in stream order in the one buffer, at the offsets they always had
                        const auto a1 = batch_exact_rows(0, 0, cut, ra, false), b1 = batch_exact_rows(1, cut, T - cut, rb, false);
                        assert(a1.lane == 0 && b1.lane == 0 && b1.first == (int64_t) cut * rb && b1.last <= cap);
                        one_buffer_overlaps = one_buffer_overlaps || (a1.last > b1.first && b1.last > a1.first);
                    }
        // what B's own buffer removes (a layer-2 fault seen in testing): A's Q8_K rows over the head of B's first Q8_0 row
        assert(one_buffer_overlaps);
        assert(batch_exact_rows(0, 0, 1, q8k, false).last > batch_exact_rows(1, 1, 1, q80, false).first);
    }
    for (int64_t k = 0; k < 16; ++k) {
        assert(batch_ring_word(k, 2, false) == 0);   // off: the one word, as before the switch
        assert(batch_ring_word(k, 1, false) == 0 && batch_ring_word(k, 1, true) == 0);
        assert(batch_ring_word(k, 2, true) == (int) (k % 2));
    }
    // a router rings by storing its ring's value, k + 1, into its word; the host takes ring k once its word holds that
    auto ring = [](uint32_t* words, int64_t k, bool conc) { words[batch_ring_word(k, 2, conc)] = (uint32_t) (k + 1); };
    auto rang = [](const uint32_t* words, int64_t k, bool conc) {
        return words[batch_ring_word(k, 2, conc)] >= (uint32_t) (k + 1);
    };
    {   // B's router of layer 0 rings before A's: on one word the host would take it for A's ring
        uint32_t one[2] = {0, 0}, own[2] = {0, 0};
        ring(one, 1, false);
        ring(own, 1, true);
        assert(rang(one, 0, false));                  // the hazard
        assert(!rang(own, 0, true) && rang(own, 1, true));
    }
    {   // A's router of layer 1 rings (A's layer 0 served) before B's of layer 0: on one word it passes for B's
        uint32_t one[2] = {0, 0}, own[2] = {0, 0};
        ring(one, 0, false); ring(one, 2, false);
        ring(own, 0, true); ring(own, 2, true);
        assert(rang(one, 1, false));                  // the hazard
        assert(!rang(own, 1, true) && rang(own, 2, true));
    }
    // two threads as the two lanes: group g's router of layer l runs once the host has served g's layer l - 1 (the
    // group's post of that layer waits for its CPU rows), writes the group's rows, then rings; A falls behind B every
    // other layer.  The host serves the rings in order and counts any it took before the group's own rows were in.
    constexpr int L = 4000;
    std::atomic<uint32_t> words[2];
    std::atomic<int> served[2];
    for (int g = 0; g < 2; ++g) { words[g].store(0); served[g].store(-1); }
    std::vector<std::atomic<int>> rows_in(2 * L);
    for (auto& r : rows_in) r.store(0);
    std::atomic<int> b_first{0}, a_ahead{0};
    auto lane = [&](int g) {
        for (int l = 0; l < L; ++l) {
            while (served[g].load() < l - 1) std::this_thread::yield();
            if (g == 0 && (l & 1))
                for (int i = 0; i < 64; ++i) std::this_thread::yield();
            const int64_t k = 2 * (int64_t) l + g;
            if (g == 1 && words[0].load() < (uint32_t) k) b_first.fetch_add(1);   // before A's ring of layer l
            if (g == 0 && served[1].load() < l - 1) a_ahead.fetch_add(1);         // before B's layer l - 1 was served
            rows_in[(size_t) k].store(1);
            words[batch_ring_word(k, 2, true)].store((uint32_t) (k + 1));
        }
    };
    int early = 0;
    std::thread ta(lane, 0), tb(lane, 1);
    for (int64_t k = 0; k < 2 * (int64_t) L; ++k) {
        while (words[batch_ring_word(k, 2, true)].load() < (uint32_t) (k + 1)) std::this_thread::yield();
        if (rows_in[(size_t) k].load() == 0) ++early;
        served[k % 2].store((int) (k / 2));
    }
    ta.join();
    tb.join();
    assert(early == 0);
    std::printf("PASS concurrent split window doorbells: %d rings served in order, none before its own group's router "
                "(B rang first %d times, A's next layer rang before B's last was served %d times)\n", 2 * L,
                b_first.load(), a_ahead.load());
}

#endif  // FLASH_BATCH_BASELINE

#ifndef FLASH_BATCH_BASELINE
// LAMINA_BATCH_CYCLE's edge cases, each run with the one-phase draft and with the two-phase one, whose transcripts must
// be equal: mode 1 cancels slot 1 during window W's commit (after its draft began: the draft is dropped), mode 2 fails
// slot 1's draft in window W (two-phase: at its begin), mode 3 the same (two-phase: at its end), mode 4 fails window W's
// commit (two-phase: with every slot's draft begun).  Mode 0 is the plain run.
std::shared_ptr<TwoPhase> cycle_scenario(int mode, bool two_phase) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended=false; std::string output; size_t pushed=0, reads=0;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); ++pushed; cv.notify_all(); }
        void settle() { std::unique_lock<std::mutex> l(m); cv.wait(l,[&]{return reads>pushed;}); }
    } c;
    ServeIo io; io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); ++c.reads; c.cv.notify_all();
        c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;s=std::move(c.input.front());c.input.pop_front();return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s;
        if(s.rfind("INFO batch_slots",0)==0)c.settle();
        if(s.rfind("BDONE ",0)==0 && ++dones==4)c.push("QUIT"); };
    set_serve_io(io);
    constexpr int W = 8;
    std::array<std::vector<int32_t>,4> state, pending;
    int windows=0;
    FlashBatchOps ops;
    ops.prepare=[&](int b,const FlashRequest&,std::string&) { state[b].clear(); return true; };
    ops.prefill=[&](int b,int64_t from,int64_t n,std::string&) {
        for(int64_t i=0;i<n;++i)state[b].push_back(100*b+1+(int32_t)from+(int32_t)i); return true; };
    ops.decode=[&](const int* rows,int n,const int32_t* tok,const int64_t* pos,const std::vector<FlashSlot>&,int32_t* out,std::string&) {
        ++windows;
        for(auto& p:pending)p.clear();
        for(int i=0;i<n;++i) { int b=rows[i];
            assert(pos[i]==(int64_t)state[b].size()+(int64_t)pending[b].size());
            pending[b].push_back(tok[i]); out[i]=tok[i]+1; }
        return true; };
    ops.commit=[&](const int* keep,std::string& e) {
        if(mode==4 && windows==W) { e="fixture commit failure"; return false; }
        for(int b=0;b<4;++b)if(!pending[b].empty())for(int i=0;i<keep[b];++i)state[b].push_back(pending[b][i]);
        if(mode==1 && windows==W) { c.push("BSTOP 1"); c.settle(); }   // applies before the loop's cancel test
        return true; };
    ops.draft=[&](int b,int,int,int64_t,int a,const int32_t* picks,int md,int32_t* out,int& n_out,std::string& e) {
        n_out=0;
        if((mode==2||mode==3) && b==1 && windows==W) { e="fixture draft failure"; return false; }
        assert(md==1);
        out[0]= b==2 ? picks[a]+7 : picks[a]+1;   // slot 2's drafts are always rejected, the others accepted
        n_out=1; return true; };
    const auto tp = std::make_shared<TwoPhase>();
    if (two_phase) {
        make_two_phase(ops, tp);
        if (mode==2) { tp->fail_begin_slot=1; tp->fail_begin_window=W; }
        if (mode==3) { tp->fail_end_slot=1; tp->fail_end_window=W; }
    }
    for(int b=0;b<4;++b) c.push("BGEN "+std::to_string(b)+" 24 "+std::to_string(100*b+1)+","+std::to_string(100*b+2)+","+std::to_string(100*b+3));
    FlashBatchServe serve(4,256,100000,4,true,{},std::move(ops),serve_io(),1);
    const int rc=serve.run();
    assert(rc==(mode>=2?1:0));
    if (mode<=1) for(int b=0;b<4;++b) for(size_t i=1;i<state[b].size();++i) assert(state[b][i]==state[b][i-1]+1);
    record("cycle(" + std::to_string(mode) + ")" + (two_phase ? " two-phase" : ""), c.output);
    return tp;
}
// LAMINA_BATCH_NAN_RECOVER (FlashBatchOps::nonfinite_recoverable; the adapter's diagnostic replays are generate.cpp's
// and are not here).  The second full window (slots 0-3) fails with non-finite logits:
//   mode 0: slot 1 is non-finite and the adapter answers true: EVERY slot of the window ends ("nonfinite", not
//           engine_fatal; slot 1 with the adapter's error, the others saying why), no window of theirs runs again,
//           and four new requests are then served to their length (the engine stays up);
//   mode 1: the adapter answers true but names no slot of the window: fail closed;
//   mode 2: the adapter answers false (common to every slot, within its spacing, a replay error): fail closed;
//   mode 3: a one-slot window (GEN): the slot ends and the next request is served.
void recover_scenario(int mode) {
    struct Channel {
        std::mutex mu; std::condition_variable cv; std::deque<std::string> input;
        bool ended = false; std::string output; size_t reads = 0;
    } c;
    ServeIo io; io.in_process = true;
    size_t pushed = 0;
    io.read_line = [&](std::string& line) {
        std::unique_lock<std::mutex> lock(c.mu);
        ++c.reads; c.cv.notify_all();
        c.cv.wait(lock, [&] { return c.ended || !c.input.empty(); });
        if (c.input.empty()) return false;
        line = std::move(c.input.front()); c.input.pop_front(); return true;
    };
    io.end_input = [&] { std::lock_guard<std::mutex> lock(c.mu); c.ended = true; c.cv.notify_all(); };
    const bool solo = mode == 3;
    int ends = 0;   // terminal lines: mode 0 sends four new requests after the window's four, then QUIT
    auto push = [&](const std::string& l) {
        std::lock_guard<std::mutex> lock(c.mu);
        c.input.push_back(l);
        c.cv.notify_all();
    };
    io.write = [&](std::string_view line) {
        c.output += line;
        if (line.rfind("INFO batch_slots", 0) == 0) {   // every line pushed before run() is queued first
            std::unique_lock<std::mutex> lock(c.mu);
            c.cv.wait(lock, [&] { return c.reads > pushed; });
        }
        if (line.rfind(solo ? "DONE " : "BDONE ", 0) != 0) return;   // (an admission prints DONE)
        ++ends;
        if (solo ? ends == 2 : ends == 8) push("QUIT");
        else if (!solo && ends == 4)
            for (int b = 0; b < 4; ++b) push("BGEN " + std::to_string(b) + " 100 1");
    };
    set_serve_io(io);
    if (solo) { c.input.push_back("GEN 100 1"); c.input.push_back("GEN 100 1"); }
    else for (int b = 0; b < 4; ++b) c.input.push_back("BGEN " + std::to_string(b) + " 100 1");
    pushed = c.input.size();
    FlashBatchOps ops; int calls = 0, full = 0, fail_at = -1, asked = 0; std::vector<int> affected;
    std::vector<std::vector<int>> windows;   // each decode call's slots
    const std::string error = "non-finite batch logits; refusing to continue poisoned state";
    const std::string other = "the batch window had another slot's non-finite logits; this request runs again from "
                              "its prompt (LAMINA_BATCH_NAN_RECOVER)";
    ops.prepare = [](int, const FlashRequest&, std::string&) { return true; };
    ops.prefill = [](int, int64_t, int64_t, std::string&) { return true; };
    ops.commit = [](const int*, std::string&) { return true; };
    ops.nonfinite_slots = [&] { return affected; };
    ops.nonfinite_recoverable = [&] {
        ++asked;
        if (mode == 1) affected.clear();
        return mode != 2;
    };
    ops.decode = [&](const int* rows, int n, const int32_t* tokens, const int64_t*,
                     const std::vector<FlashSlot>&, int32_t* picks, std::string& e) {
        affected.clear();   // (the adapter's own first step)
        ++calls;
        std::vector<int> w;
        for (int t = 0; t < n; ++t) if (w.empty() || w.back() != rows[t]) w.push_back(rows[t]);
        windows.push_back(w);
        if (fail_at < 0 && (solo || (n == 4 && ++full == 2))) {
            fail_at = calls;
            affected = solo ? std::vector<int>{0} : std::vector<int>{1};
            e = error; return false;
        }
        for (int i = 0; i < n; ++i) picks[i] = tokens[i] + 1;
        return true;
    };
    FlashBatchServe serve(4, 256, 1000, 4, false, {}, std::move(ops), serve_io());
    const bool closed = mode == 1 || mode == 2;
    assert(serve.run() == (closed ? 1 : 0));
    assert(asked == 1);   // asked once, after the failure
    assert(c.output.find("ERR ") == std::string::npos);
    std::vector<std::vector<std::string>> bdone;   // every BDONE's fields, in order
    std::vector<std::string> dones;
    std::istringstream lines(c.output); std::string line;
    while (std::getline(lines, line)) {
        std::istringstream split(line); std::vector<std::string> fields; std::string word;
        while (split >> word) fields.push_back(word);
        if (fields.size() >= 6 && fields[0] == "DONE") {
            dones.push_back(fields[5]);
            if (fields[5] == "nonfinite") {
                assert(!lamina::program::terminal_engine_fatal(fields) == solo);
                assert(lamina::program::terminal_error_message(fields) == error);
            }
        }
        if (fields.size() >= 4 && fields[0] == "BDONE") bdone.push_back(fields);
    }
    if (solo) {
        assert(dones.size() == 2 && dones[0] == "nonfinite" && dones[1] == "length");
        assert(calls > fail_at);   // the second request decoded
    } else if (mode == 0) {
        assert(bdone.size() == 8);
        for (int i = 0; i < 4; ++i) {   // the window's four slots, all ended, none fatal
            const auto& f = bdone[(size_t) i];
            assert(f[3] == "nonfinite" && !lamina::program::terminal_engine_fatal(f));
            assert(lamina::program::terminal_error_message(f) == (f[1] == "1" ? error : other));
        }
        for (int i = 4; i < 8; ++i) assert(bdone[(size_t) i][3] == "length" && bdone[(size_t) i][2] == "100");
        // no window after the failed one held one of the ended requests: the next window is the new requests'
        assert(windows.size() > (size_t) fail_at);
    } else {
        for (const auto& f : bdone) assert(lamina::program::terminal_engine_fatal(f));   // fail closed, as before
        assert(calls == fail_at);
    }
    std::printf("PASS non-finite recovery (LAMINA_BATCH_NAN_RECOVER) mode %d: %s\n", mode,
                mode == 0 ? "every slot of the window ends (not fatal), new requests are served to their length" :
                mode == 1 ? "no non-finite slot named fails closed" :
                mode == 2 ? "no recovery from the adapter fails closed as before" :
                            "a one-slot window ends its request and the next one is served");
}

// LAMINA_BATCH_NAN_FALLBACK (generate.cpp's decode, played here with the real NanRecovery): the "lane path" has a
// persistent fault in three-slot windows from window 40 on; the "one-lane path" has none.  Three requests run, the
// harness plays the server: a slot ended "nonfinite" is sent again from its prompt, its delivered tokens checked one
// for one and not delivered again.  Every request must end with exactly the tokens a clean run gives it, with one
// fallback and no fatal line, and a fourth request is then served by the same scheduler.
void fallback_scenario(bool faulty) {
    struct Channel {
        std::mutex mu; std::condition_variable cv; std::deque<std::string> input;
        bool ended = false; std::string output; size_t reads = 0;
    } c;
    ServeIo io; io.in_process = true;
    size_t pushed = 0;
    io.read_line = [&](std::string& line) {
        std::unique_lock<std::mutex> lock(c.mu);
        ++c.reads; c.cv.notify_all();
        c.cv.wait(lock, [&] { return c.ended || !c.input.empty(); });
        if (c.input.empty()) return false;
        line = std::move(c.input.front()); c.input.pop_front(); return true;
    };
    io.end_input = [&] { std::lock_guard<std::mutex> lock(c.mu); c.ended = true; c.cv.notify_all(); };
    auto push = [&](const std::string& l) {
        std::lock_guard<std::mutex> lock(c.mu);
        c.input.push_back(l);
        c.cv.notify_all();
    };
    auto request = [](int b) { return "BGEN " + std::to_string(b) + " 100 " + std::to_string(10 * (b + 1)); };
    // the harness's "server": each request's delivered tokens, what a run again must give back first, and its end
    std::map<int, std::vector<int64_t>> delivered, expect;
    std::map<int, size_t> matched;
    std::map<int, int> resumes;
    std::vector<int64_t> admission;   // an admission's T tokens until its BADM names the slot
    int verified = 0, mismatches = 0, lengths = 0, fatal = 0, fourth_done = 0;
    bool fourth_sent = false;
    auto take = [&](int b, int64_t t) {
        if (expect.count(b) && matched[b] < expect[b].size()) {   // the run again: delivered already, not again
            if (expect[b][matched[b]++] != t) ++mismatches; else ++verified;
            return;
        }
        delivered[b].push_back(t);
    };
    io.write = [&](std::string_view line) {
        c.output += line;
        if (line.rfind("INFO batch_slots", 0) == 0) {   // every line pushed before run() is queued first
            std::unique_lock<std::mutex> lock(c.mu);
            c.cv.wait(lock, [&] { return c.reads > pushed; });
        }
        std::istringstream split{std::string(line)};
        std::vector<std::string> f; std::string w;
        while (split >> w) f.push_back(w);
        if (f.empty()) return;
        if (f[0] == "T" && f.size() >= 2) admission.push_back(std::stoll(f[1]));
        if (f[0] == "BADM" && f.size() >= 3) {
            for (const int64_t t : admission) take(std::stoi(f[1]), t);
            admission.clear();
        }
        if (f[0] == "BT" && f.size() >= 3) take(std::stoi(f[1]), std::stoll(f[2]));
        if (f[0] != "BDONE" || f.size() < 4) return;
        const int b = std::stoi(f[1]);
        if (lamina::program::terminal_engine_fatal(f)) ++fatal;
        if (f[3] == "nonfinite" && !lamina::program::terminal_engine_fatal(f)) {
            // run again from the prompt: its delivered tokens first, checked
            ++resumes[b];
            expect[b] = delivered[b];
            matched[b] = 0;
            push(request(b));
            return;
        }
        if (f[3] != "length") return;
        if (b == 3) { ++fourth_done; push("QUIT"); return; }
        if (++lengths == 3 && !fourth_sent) { fourth_sent = true; push(request(3)); }   // the next request, same process
    };
    set_serve_io(io);
    for (int b = 0; b < 3; ++b) c.input.push_back(request(b));
    pushed = c.input.size();
    FlashBatchOps ops;
    NanRecovery recov;
    bool lanes = true;       // the lane path until the fallback
    int fallbacks = 0, faults = 0, replays = 0;
    int64_t window = 0;
    std::vector<int> affected;
    ops.prepare = [](int, const FlashRequest&, std::string&) { return true; };
    ops.prefill = [](int, int64_t, int64_t, std::string&) { return true; };
    ops.commit = [](const int*, std::string&) { return true; };
    ops.nonfinite_slots = [&] { return affected; };
    ops.nonfinite_recoverable = [&] { return recov.take_end(); };
    ops.decode = [&](const int* rows, int n, const int32_t* tokens, const int64_t*,
                     const std::vector<FlashSlot>&, int32_t* picks, std::string& e) {
        affected.clear();
        const int64_t w = window++;
        int slots = 0;
        for (int t = 0; t < n; ++t) slots += t == 0 || rows[t] != rows[t - 1] ? 1 : 0;
        // the lane path's fault: persistent, in the second slot's row of three-slot windows from window 40 on
        auto fault = [&] { return faulty && lanes && slots == 3 && w >= 40; };
        if (!fault()) {
            for (int i = 0; i < n; ++i) picks[i] = tokens[i] + 1;
            return true;
        }
        ++faults;
        std::vector<int> bad{rows[1]};
        std::string line;
        const auto out = recov.after_nonfinite(w, slots, bad, [] { return true; },
            [&] { ++replays; return true; },
            [&] { return fault() ? std::vector<int>{rows[1]} : std::vector<int>{}; }, line);
        if (out == NanRecovery::Outcome::end_window && lanes) {   // LAMINA_BATCH_NAN_FALLBACK: the lanes off for good
            lanes = false;
            ++fallbacks;
        }
        affected = bad;
        e = "non-finite batch logits; refusing to continue poisoned state";
        return false;
    };
    FlashBatchServe serve(4, 256, 1000, 4, false, {}, std::move(ops), serve_io());
    assert(serve.run() == 0);   // the scheduler (the process) stays up throughout
    assert(fatal == 0 && mismatches == 0 && fourth_done == 1);
    assert(c.output.find("ERR ") == std::string::npos);
    // what a clean run gives each request: its prompt's token chain (the mock's pick is token + 1)
    for (int b = 0; b < 4; ++b) {
        std::vector<int64_t> want;
        for (int64_t k = 1; k <= 100; ++k) want.push_back(10 * (b + 1) + k);
        assert(delivered[b] == want);   // every request ends with exactly the clean run's tokens
    }
    if (faulty) {
        assert(faults == 1 && fallbacks == 1 && replays == NanRecovery::kReplays && recov.persistent == 1);
        int ended = 0;
        for (int b = 0; b < 3; ++b) ended += resumes[b];
        assert(ended == 3 && resumes[3] == 0 && verified > 0);   // every slot of the window ran again, checked
    } else {
        assert(faults == 0 && fallbacks == 0 && resumes.empty());
    }
    std::printf("PASS non-finite fallback (LAMINA_BATCH_NAN_FALLBACK) %s: %s\n", faulty ? "with a fault" : "clean",
                faulty ? "a persistent lane fault ends its window, the lanes go off, the 3 requests run again with "
                         "their delivered tokens checked and end with the clean run's tokens; a 4th is then served"
                       : "4 requests end with their tokens, no fallback");
}

void cycle_scenarios() {
    for (int mode = 0; mode <= 4; ++mode) {
        cycle_scenario(mode, false);
        const auto tp = cycle_scenario(mode, true);
        check_two_phase("cycle(" + std::to_string(mode) + ")", *tp, mode <= 1);
        const std::string& out = transcript("cycle(" + std::to_string(mode) + ")");
        if (mode == 1) assert(tp->drops == 1 && out.find("BDONE 1 ") != std::string::npos && out.find(" cancel ") != std::string::npos);
        if (mode == 2 || mode == 3) assert(out.find("error_hex=" + terminal_error_hex("fixture draft failure")) != std::string::npos);
        if (mode == 4) assert(out.find("error_hex=" + terminal_error_hex("fixture commit failure")) != std::string::npos &&
                              tp->drops >= 1);   // every begun draft was ended before the failure returned
        std::printf("PASS two-phase drafts (LAMINA_BATCH_CYCLE) edge case %d: %s; the transcript equals the one-phase "
                    "draft's (%d begun, %d ended, %d dropped)\n", mode,
                    mode == 0 ? "plain" : mode == 1 ? "cancel during the commit drops the begun draft" :
                    mode == 2 ? "a failed begin fails where the draft would" : mode == 3 ? "a failed end fails where the draft would" :
                    "a failed commit drops every begun draft", tp->begins, tp->ends, tp->drops);
    }
}
#endif
// The transcripts against the baseline (above), or written out as a new baseline (FLASH_BATCH_TRANSCRIPTS=path).
#ifndef FLASH_BATCH_BASELINE
#include "flash_batch_baseline.inc"
#endif
void check_transcripts() {
    if (const char* path = std::getenv("FLASH_BATCH_TRANSCRIPTS")) {
        std::ofstream f(path);
        f << "// generated by flash_batch_test with FLASH_BATCH_TRANSCRIPTS from ebf99df6's flash_batch.hpp (see the test)\n"
             "static const std::pair<const char*, const char*> kBaseline[] = {\n";
        for (const auto& [name, text] : g_transcripts) f << "{\"" << name << "\", R\"t(" << text << ")t\"},\n";
        f << "};\n";
        std::printf("WROTE %zu transcripts to %s\n", g_transcripts.size(), path);
        return;
    }
#ifndef FLASH_BATCH_BASELINE
    size_t compared = 0;
    for (const auto& [name, want] : kBaseline) {
        const auto it = std::find_if(g_transcripts.begin(), g_transcripts.end(), [&](const auto& t) { return t.first == name; });
        assert(it != g_transcripts.end());   // every baseline scenario still runs
        if (it->second != want) {
            std::fprintf(stderr, "transcript %s differs from ebf99df6's:\n--- ebf99df6\n%s--- now\n%s", name, want, it->second.c_str());
            assert(false);
        }
        ++compared;
    }
    std::printf("PASS off-switch transcripts: %zu scenarios print exactly what ebf99df6 prints (timing figures aside)\n", compared);
#endif
}

int main() {
    scenario(false); scenario(true);
    resume_scenario(false); resume_scenario(true);
    off_switch_scenario(false); off_switch_scenario(true);
#ifndef FLASH_BATCH_BASELINE
    turn_rules();
    turn_scenario(1, false); turn_scenario(1, true); turn_scenario(2, true); turn_scenario(2, false);
    turn_truncate_scenario();
    turn_slots_scenario();
    concurrent_ring_scenario();
#endif
    multi_draft_scenario(1, 3, 61, -1, false);
    multi_draft_scenario(1, 7, 61, -1, false);
    multi_draft_scenario(2, 3, 61, -1, false);
    multi_draft_scenario(2, 7, 61, -1, false);
    multi_draft_scenario(4, 3, 61, -1, false);
    multi_draft_scenario(3, 3, 7, -1, false);
    multi_draft_scenario(2, 3, 61, 140, false);
    multi_draft_scenario(1, 3, 61, -1, true);
    terminal_failure_scenario(true, false, true);
    terminal_failure_scenario(true, false, false);
    terminal_failure_scenario(true, false, true, true);
    terminal_failure_scenario(false, false, true);
    terminal_failure_scenario(true, true, false);
    terminal_failure_scenario(false, true, false);
#ifndef FLASH_BATCH_BASELINE
    // LAMINA_BATCH_CYCLE: the two-phase draft prints what the one-phase draft prints
    scenario(true, true);
    multi_draft_scenario(4, 3, 61, -1, false, true);
    multi_draft_scenario(3, 3, 7, -1, false, true);
    multi_draft_scenario(2, 7, 61, -1, false, true);
    multi_draft_scenario(2, 3, 61, 140, false, true);
    multi_draft_scenario(1, 3, 61, -1, true, true);
    cycle_scenarios();
    for (int mode = 0; mode <= 3; ++mode) recover_scenario(mode);
    fallback_scenario(false);
    fallback_scenario(true);
#endif
    check_transcripts();
}
