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
#include <cassert>
#include <cstdio>
#include <map>
#include <set>
using namespace lamina::program;
void scenario(bool mtp) {
    {
        int slots[] = {0,0,1,1,2,2,3,3}; int64_t pos[] = {4,5,6,7,8,9,10,11};
        assert(!lamina::core::batch_rows_error(slots,8,pos,4,8));
        slots[7]=0; assert(lamina::core::batch_rows_error(slots,8,pos,4,8)); slots[7]=3;
        pos[7]=12; assert(lamina::core::batch_rows_error(slots,8,pos,4,8)); pos[7]=11;
        assert(lamina::core::batch_rows_error(slots,8,pos,4,4));
        pos[0]=-1; assert(lamina::core::batch_rows_error(slots,8,pos,4,8));
    }
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended=false; std::string output;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); cv.notify_all(); }
    } c;
    ServeIo io;
    io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;s=std::move(c.input.front());c.input.pop_front();return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s;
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
    ops.draft=[&](int b,int,int,int64_t,int a,const int32_t* picks,int32_t& proposal,bool& kept,std::string&) {
        proposal=picks[a]+(b==1?2:1);kept=true;return true; };
    c.push("BGEN 9 1 1");
    c.push("BGEN 0 300 1");
    c.push("BGEN 0 1 temperature=nan 1");
    c.push("BGEN 0 80 seed=100 1,2,3,4,5,6,7,8,9");
    c.push("BGEN 1 80 seed=101 temperature=0.7 11,12,13,14,15,16,17,18,19");
    c.push("BGEN 2 80 seed=102 21,22,23,24,25,26,27,28,29");
    c.push("BGENI 3 80 seed=103 fixture.sve 31,32,33,34,35,36,37,38,39");
    FlashBatchServe serve(4,256,1000,4,mtp,{},std::move(ops),serve_io());
    assert(serve.run()==0);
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
        bool ended = false; std::string output;
    } c;
    ServeIo io; io.in_process = true;
    io.read_line = [&](std::string& line) {
        std::unique_lock<std::mutex> lock(c.mu);
        c.cv.wait(lock, [&] { return c.ended || !c.input.empty(); });
        if (c.input.empty()) return false;
        line = std::move(c.input.front()); c.input.pop_front(); return true;
    };
    io.end_input = [&] { std::lock_guard<std::mutex> lock(c.mu); c.ended = true; c.cv.notify_all(); };
    io.write = [&](std::string_view line) { c.output += line; };
    set_serve_io(io);
    if (solo) c.input.push_back("GEN 100 1");
    else for (int b = 0; b < 4; ++b) c.input.push_back("BGEN " + std::to_string(b) + " 100 1");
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

int main() {
    scenario(false); scenario(true);
    terminal_failure_scenario(true, false, true);
    terminal_failure_scenario(true, false, false);
    terminal_failure_scenario(true, false, true, true);
    terminal_failure_scenario(false, false, true);
    terminal_failure_scenario(true, true, false);
    terminal_failure_scenario(false, true, false);
}
