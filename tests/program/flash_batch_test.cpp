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
    ops.draft=[&](int b,int,int,int64_t,int a,const int32_t* picks,int max_drafts,int32_t* out,int& n_out,std::string&) {
        assert(max_drafts==1); out[0]=picks[a]+(b==1?2:1);n_out=1;return true; };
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


// Multi-draft batch MTP: the committed sequence is exactly the target's own (each pick is token + 1), whatever the
// drafts; each slot gets its fair share of the eight-row window; max_new, context and EOS bound every chain.
void multi_draft_scenario(int nslots, int max_drafts, int64_t max_new, int64_t eos_token, bool bad_count) {
    struct Channel {
        std::mutex m; std::condition_variable cv; std::deque<std::string> input;
        bool ended=false; std::string output;
        void push(std::string s) { std::lock_guard<std::mutex> l(m); input.push_back(std::move(s)); cv.notify_all(); }
    } c;
    ServeIo io; io.in_process=true;
    io.read_line=[&](std::string& s) { std::unique_lock<std::mutex> l(c.m); c.cv.wait(l,[&]{return c.ended||!c.input.empty();});
        if(c.input.empty())return false;s=std::move(c.input.front());c.input.pop_front();return true; };
    io.end_input=[&] { std::lock_guard<std::mutex> l(c.m);c.ended=true;c.cv.notify_all(); };
    int dones=0;
    io.write=[&](std::string_view s) { c.output+=s; if(s.rfind("BDONE ",0)==0 && ++dones==nslots)c.push("QUIT"); };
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
    FlashBatchServe serve(4,256,100000,4,true,eos,std::move(ops),serve_io(),max_drafts);
    const int rc=serve.run();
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

int main() {
    scenario(false); scenario(true);
    resume_scenario(false); resume_scenario(true);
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
}
