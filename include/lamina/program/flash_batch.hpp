#pragma once
// Flash-Next's opt-in scheduler. GPU operations are adapters; the protocol/state machine is CPU-testable.
#include "lamina/kernels/sampler.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/terminal_error.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace lamina::program {
struct FlashRequest {
    std::vector<int64_t> prompt;
    int64_t max_new = 0;
    std::string image_file;
    kernels::SamplerParams sampling;
};
struct FlashSlot {
    /// One verify window holds at most eight rows; a slot's own token takes one of them.
    static constexpr int kMaxDrafts = 7;
    FlashRequest request;
    std::vector<int32_t> history;
    int64_t pos = 0, produced = 0;
    int32_t token = 0;
    /// The drafter's kept proposals for this slot's next window, in chain order (n_proposals of them).
    std::array<int32_t, kMaxDrafts> proposals{};
    int n_proposals = 0;
    int64_t drafts_offered = 0, drafts_accepted = 0;   // this request's verified drafts and the kept ones
    bool active = false, solo = false, admitting = false, reading = false;
    uint64_t stop_epoch = 0, cancel_epoch = 0;
    double prompt_ms = 0, max_gap_ms = 0;
    std::chrono::steady_clock::time_point started, decoded, scheduled;
    /// Prompt tokens the slot's sessions already held (a resume or a turn restore): the request read from there.
    int64_t reused = 0;
};
/// LAMINA_BATCH_TURN_REUSE: one of a slot's turn checkpoints - its sessions' fixed-size state (GDN, indexer tail,
/// spare key, open pooled row and block position, PLE history and token window) after positions [0, pos), in the
/// adapter's buffer `buf`, and `token` the prompt's token at pos (its <|im_start|>: the drafter's cell pos - 1 pairs
/// R(pos - 1) with it).  The K/V cells below pos are the ones the slot's sessions hold, so only a prompt that agrees
/// with the slot's held tokens on [0, pos) and has `token` at pos may continue from it.
struct FlashTurnCkpt {
    int64_t pos = 0;
    int buf = 0;
    int64_t token = -1;
};
/// Where a request starts reading in a slot: `from` prompt positions are already in its sessions; `ckpt` >= 0: by
/// restoring that turn checkpoint (an index into the slot's list), -1 with from > 0: by resuming what they hold.
struct FlashReuse {
    int64_t from = 0;
    int ckpt = -1;
};
/// The turn checkpoint of a prompt read from `from` (pure; the --serve path's rule): the position of its last
/// `turn_token` (<|im_start|>) in (from, total), total = prompt.size() - 1, so the state then holds the conversation
/// before the turn the next request re-renders; moved in front of the turn before it when that one opens with
/// `tail_role_token` (#458: a short trailing turn, e.g. a reasoning-effort system turn, the next prompt drops).
/// 0: none (no such token, or turn_token < 0).
inline int64_t flash_turn_checkpoint(const std::vector<int64_t>& prompt, int64_t from, int64_t turn_token,
                                     int64_t tail_role_token) {
    if (turn_token < 0) return 0;
    const int64_t n = (int64_t) prompt.size();
    int64_t q = 0;
    for (int64_t i = n - 2; i > from; --i)
        if (prompt[(size_t) i] == turn_token) { q = i; break; }
    if (q > 0 && tail_role_token >= 0)
        for (int64_t i = q - 1; i > from; --i)
            if (prompt[(size_t) i] == turn_token) {
                if (prompt[(size_t) i + 1] == tail_role_token) q = i;
                break;
            }
    return q;
}
/// What a slot's sessions serve of `prompt` (pure): all of `held` (the fed tokens they hold; held_ok: they hold
/// exactly those) when the prompt extends it (`resume`), else the deepest of `ckpts` (ascending) the prompt agrees
/// with on [0, pos) and at pos (`restore`), else nothing.
inline FlashReuse flash_reuse(const std::vector<int32_t>& held, bool held_ok, const std::vector<FlashTurnCkpt>& ckpts,
                              const std::vector<int64_t>& prompt, bool resume, bool restore) {
    FlashReuse r;
    if (!held_ok || held.empty()) return r;
    const size_t m = std::min(held.size(), prompt.size());
    size_t lcp = 0;
    while (lcp < m && (int64_t) held[lcp] == prompt[lcp]) ++lcp;
    if (resume && lcp == held.size() && held.size() < prompt.size()) { r.from = (int64_t) held.size(); return r; }
    if (!restore) return r;
    for (int k = (int) ckpts.size() - 1; k >= 0; --k) {
        const FlashTurnCkpt& c = ckpts[(size_t) k];
        if (c.pos > 0 && (size_t) c.pos <= lcp && (size_t) c.pos < prompt.size() && prompt[(size_t) c.pos] == c.token) {
            r.from = c.pos;
            r.ckpt = k;
            return r;
        }
    }
    return r;
}
struct FlashBatchOps {
    std::function<bool(int, const FlashRequest&, std::string&)> prepare;
    std::function<bool(int, int64_t, int64_t, std::string&)> prefill;
    std::function<bool(const int*, int, const int32_t*, const int64_t*, const std::vector<FlashSlot>&,
                       int32_t*, std::string&)> decode;
    std::function<bool(const int*, std::string&)> commit;
    /// Slots whose own completed window rows were non-finite; an ordinary engine error leaves this empty.
    std::function<std::vector<int>()> nonfinite_slots;
    /// Optional (LAMINA_BATCH_NAN_RECOVER=1; docs/FLASH_BATCH.md "Recovering from a non-finite batch window"): asked
    /// once after a failed decode.  True: the window committed nothing and some of its slots (`nonfinite_slots`) were
    /// non-finite.  The scheduler then ends EVERY slot of the window (finish "nonfinite", not engine_fatal), so the
    /// server runs each request again from its prompt; a slot of the window is never continued, since the fault may
    /// have reached a slot whose own rows stayed finite.  Unset or false: fail closed, as before.
    std::function<bool()> nonfinite_recoverable;
    /// draft(slot, first_row, rows, old_pos, accepted_row, picks, max_drafts, proposals, n_proposals, error):
    /// at most max_drafts kept proposals in chain order; proposals holds FlashSlot::kMaxDrafts entries.
    std::function<bool(int, int, int, int64_t, int, const int32_t*, int, int32_t*, int&, std::string&)> draft;
    /// Optional pair (LAMINA_BATCH_CYCLE=1; docs/FLASH_BATCH.md "Overlapped commit and drafts"): `draft` in two halves.
    /// draft_begin(slot, first_row, rows, old_pos, accepted_row, picks, max_drafts, error) starts the slot's draft
    /// with draft's arguments and returns without waiting; draft_end(slot, max_drafts, proposals, n_proposals, error)
    /// waits for it and returns what `draft` would.  With both set (and MTP on), a window's step starts every
    /// continuing slot's draft before the commit and takes them after it, in slot order: the drafts of the slots and
    /// the commit then run side by side.  Every decision, printed line and committed token is the one `draft` gives;
    /// a draft begun for a slot that turns out cancelled is ended and dropped.  Unset: `draft`, as before.
    std::function<bool(int, int, int, int64_t, int, const int32_t*, int, std::string&)> draft_begin;
    std::function<bool(int, int, int32_t*, int&, std::string&)> draft_end;
    /// Optional: the slot's own decode-stage figures as space-separated key=value fields for its BDONE line.
    std::function<std::string(int)> report;
    /// Optional (LAMINA_BATCH_SLOT_RESUME=1): prepare a request whose prompt extends exactly what the slot's sessions
    /// already hold (the fed tokens of its last text-only request) WITHOUT resetting them; only the rest is prefilled.
    /// The server promotes a lone (solo) request into a slot with its prompt and what it generated: slot 0 holds that.
    std::function<bool(int, const FlashRequest&, std::string&)> resume;
    /// Optional (LAMINA_BATCH_TURN_REUSE=1; LAMINA_BATCH_TURN_REUSE_DEPTH, default 1): up to `depth` turn checkpoints
    /// per slot (FlashTurnCkpt), each in a buffer of its own the adapter allocated at start-up.  A text request whose
    /// prompt reaches a turn boundary saves one there (the prompt read stops a chunk at it); a later text request that
    /// agrees with the slot's held tokens up to a checkpoint restores it and reads only from there.  Kept only while
    /// the slot's held tokens are (a request that ended normally, text only); a prepare drops them all.  Unset (on()
    /// false), nothing of this runs and every line prints as without it.
    struct Turn {
        int depth = 0;
        int64_t turn_token = -1;        ///< <|im_start|>
        int64_t tail_role_token = -1;   ///< --tail-role-token (-1: off)
        /// checkpoint(slot, buf, pos): the slot's state after [0, pos) into buffer buf.  false: none taken there.
        std::function<bool(int, int, int64_t)> checkpoint;
        /// restore(slot, buf, pos, request, why): the slot continues at pos from buffer buf, the request bound as a
        /// resume binds it.  false: declined or failed (why says which); the slot is then prepared from 0.
        std::function<bool(int, int, int64_t, const FlashRequest&, std::string&)> restore;
        bool on() const { return depth > 0 && turn_token >= 0 && checkpoint && restore; }
    } turn;
    /// Optional (LAMINA_PREFILL_YIELD_MS=Q, docs/FLASH_BATCH.md): decode windows inside a prompt chunk.  `prefill`
    /// reads the chunk exactly as `FlashBatchOps::prefill` does (the same positions, launches and order) and, at its
    /// safe points, asks `wanted()` (any slot decoding); when true it waits for its own GPU work and calls
    /// `yield(error)`, which runs one window of the decoding slots once their last window is `ms` old or older.
    /// false from `yield`: that window failed, and the read fails as after a failed window between chunks.  The chunk
    /// boundaries stay where the scheduler cuts them.  Unset or ms <= 0 (default): `prefill` alone, as before it.
    /// LAMINA_PREFILL_YIELD_WINDOWS=N (default 1): at a safe point where a window is due, up to N windows back to back,
    /// the later ones only while a slot still decodes; LAMINA_PREFILL_YIELD_SHARE=p (0 < p < 1, default 0: off): the
    /// later ones also only while this chunk's windows took less than p of its time so far.  The first due window
    /// always runs (the gap bound); the others are the same windows run sooner.  Scheduling only.
    struct Yield {
        double ms = 0;
        int windows = 1;
        double share = 0;
        std::function<bool(int, int64_t, int64_t, const std::function<bool()>&, const std::function<bool(std::string&)>&,
                           std::string&)> prefill;
        bool on() const { return ms > 0 && (bool) prefill; }
    } prefill_yield;
};

class FlashBatchServe {
    using Clock = std::chrono::steady_clock;
    std::vector<FlashSlot> slots_;
    std::vector<std::vector<int32_t>> held_;   // per slot: the fed tokens its sessions hold (keep_held)
    std::vector<bool> held_ok_;
    std::vector<std::vector<FlashTurnCkpt>> ckpts_;   // per slot: its turn checkpoints, positions ascending
    FlashBatchOps ops_;
    const ServeIo& io_;
    int64_t context_, vocab_, chunk_;
    std::vector<int64_t> eos_;
    bool mtp_;
    int max_drafts_;
    std::array<std::atomic<uint64_t>, 4> stop_epochs_{};
    std::atomic<uint64_t> stop_epoch_{0};
    std::atomic<bool> quit_{false};
    std::mutex mutex_;
    std::condition_variable cv_;
    struct InputLine {
        std::string text;
        uint64_t stop_epoch = 0;
        std::array<uint64_t, 4> cancel_epochs{};
    };
    std::deque<InputLine> lines_;
    bool eof_ = false;
    Clock::time_point windowed_{};   // when step()'s last window of decoding slots ended (FlashBatchOps::prefill_yield)
    static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }
    bool eos(int32_t t) const { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); }
    bool cancelled(int b, const FlashSlot& s, bool admission = false) const {
        return quit_ || stop_epochs_[(size_t) b] != s.cancel_epoch ||
            ((admission || s.solo || s.admitting) && stop_epoch_ != s.stop_epoch);
    }
    // The fed tokens a slot's sessions hold after its last request (exactly positions [0, history.size())), kept only
    // for a text-only request that ended normally: a later prompt that extends them resumes instead of re-reading.
    void keep_held(int b, const char* why, bool fatal) {
        const FlashSlot& s = slots_[(size_t) b];
        const std::string w = why ? why : "";
        held_ok_[(size_t) b] = !fatal && s.request.image_file.empty() && (w == "stop" || w == "length" || w == "cancel");
        if (held_ok_[(size_t) b]) held_[(size_t) b] = s.history; else { held_[(size_t) b].clear(); ckpts_[(size_t) b].clear(); }
    }
    // With turn reuse, a request that ended before its decode (a read cancelled at a chunk boundary, or max_new = 0):
    // its sessions hold the prompt's positions [0, read), and the turn checkpoints it carried or took below them.
    void keep_read(int b, int64_t read) {
        const FlashSlot& s = slots_[(size_t) b];
        held_ok_[(size_t) b] = s.request.image_file.empty() && read > 0;
        held_[(size_t) b].clear();
        if (!held_ok_[(size_t) b]) { ckpts_[(size_t) b].clear(); return; }
        for (int64_t i = 0; i < read; ++i) held_[(size_t) b].push_back((int32_t) s.request.prompt[(size_t) i]);
    }
    // DONE field 8 and BDONE reused=: the prompt tokens the read skipped, with turn reuse only (without it the lines
    // stay as before it: 0 and absent, also after a LAMINA_BATCH_SLOT_RESUME resume)
    int64_t shown_reused(const FlashSlot& s) const { return ops_.turn.on() ? s.reused : 0; }
    // the slot's state at the turn boundary `pos` into a buffer: a free one, else the shallowest checkpoint's
    void save_turn(int b, int64_t pos) {
        auto& cks = ckpts_[(size_t) b];
        int buf = -1;
        for (int k = 0; k < ops_.turn.depth && buf < 0; ++k)
            if (std::none_of(cks.begin(), cks.end(), [k](const FlashTurnCkpt& c) { return c.buf == k; })) buf = k;
        if (buf < 0) { buf = cks.front().buf; cks.erase(cks.begin()); }
        const auto t0 = Clock::now();
        if (!ops_.turn.checkpoint(b, buf, pos)) {
            std::fprintf(stderr, "lamina batch: slot %d: no turn checkpoint at %lld (the copy failed)\n", b, (long long) pos);
            return;
        }
        cks.push_back({pos, buf, slots_[(size_t) b].request.prompt[(size_t) pos]});
        std::fprintf(stderr, "lamina batch: slot %d turn checkpoint at %lld (%.1f ms; %zu held)\n", b, (long long) pos,
                     ms(t0), cks.size());
    }
    void finish(int b, const char* why, const std::string& error = {}, bool fatal = false) {
        FlashSlot& s = slots_[(size_t) b];
        keep_held(b, why, fatal);
        const std::string note = std::string(fatal ? " engine_fatal=1" : "") +
            (error.empty() ? "" : " error_hex=" + terminal_error_hex(error));
        // (field 8: the prompt tokens the slot already held, which the read skipped: shown_reused)
        if (s.solo || s.admitting) serve_print("DONE %lld %zu %.3f %.3f %s 0 0 %lld 0 0%s\n", (long long) s.produced,
            s.request.prompt.size(), s.prompt_ms, ms(s.decoded), why, (long long) shown_reused(s), note.c_str());
        else {
            // Diagnostics only (no effect on decoding): this request's drafts and the adapter's stage figures.
            std::string figures = " drafts_offered=" + std::to_string(s.drafts_offered) +
                                  " drafts_accepted=" + std::to_string(s.drafts_accepted);
            if (ops_.report) { const std::string extra = ops_.report(b); if (!extra.empty()) figures += " " + extra; }
            if (shown_reused(s) > 0) figures += " reused=" + std::to_string(s.reused);
            serve_print("BDONE %d %lld %s %.3f scheduling_max_gap_ms=%.3f%s%s\n", b,
                (long long) s.produced, why, ms(s.decoded), s.max_gap_ms, figures.c_str(), note.c_str());
        }
        if (s.admitting) { serve_print("BADM %d 0\n", b); s.admitting = false; }
        s.active = s.reading = false;
    }
    void fail(const std::string& error) {
        const auto bad = ops_.nonfinite_slots ? ops_.nonfinite_slots() : std::vector<int>{};
        bool terminal = false;
        for (int b = 0; b < (int) slots_.size(); ++b) {
            const auto& s = slots_[(size_t) b];
            if (!s.active && !s.reading) continue;
            const bool numerical = std::find(bad.begin(), bad.end(), b) != bad.end();
            finish(b, numerical ? "nonfinite" : "error", numerical || bad.empty() ? error :
                   "batch engine aborted after another slot's non-finite logits", true);
            terminal = true;
        }
        if (!terminal) serve_print("ERR %s engine_fatal=1\n", error.c_str());
    }
    bool isolating_ = false;   // LAMINA_BATCH_NAN_RECOVER: the step after a window's slots ended (no second time)
    // Every slot of the failed window ends ("nonfinite", not engine_fatal: the server runs each request again from its
    // prompt, and requests outside the window go on); the slots the adapter found non-finite carry its error, the
    // others say why they ended.  Then the scheduler steps on with whatever is left.  No non-finite slot in the window:
    // fail closed.
    bool isolate(const int* count, std::string& err) {
        const std::vector<int> bad = ops_.nonfinite_slots ? ops_.nonfinite_slots() : std::vector<int>{};
        bool any = false;
        for (int b = 0; b < (int) slots_.size(); ++b)
            any = any || (count[b] && std::find(bad.begin(), bad.end(), b) != bad.end());
        if (!any) return false;
        const std::string why = err;
        for (int b = 0; b < (int) slots_.size(); ++b)
            if (count[b] && slots_[(size_t) b].active) {
                const bool own = std::find(bad.begin(), bad.end(), b) != bad.end();
                finish(b, "nonfinite", own ? why : "the batch window had another slot's non-finite logits; this request "
                                                   "runs again from its prompt (LAMINA_BATCH_NAN_RECOVER)", false);
                std::fprintf(stderr, "lamina batch: slot %d ended (%s) after the window's non-finite logits; the server "
                                     "runs it again\n", b, own ? "non-finite" : "finite, same window");
            }
        err.clear();
        isolating_ = true;
        const bool ok = step(err);
        isolating_ = false;
        return ok;
    }
    bool step(std::string& err) {
        int rows[8], first[4]{}, count[4]{}, keep[4]{};
        int32_t tokens[8], picks[8]; int64_t positions[8]; int n = 0;
        // Fair share of the eight-row window: each active slot gets 8/active rows (its token and drafts).
        int active = 0;
        for (const FlashSlot& s : slots_) active += s.active ? 1 : 0;
        const int share = active > 0 ? std::max(1, 8 / active) : 1;
        for (int b = 0; b < (int) slots_.size(); ++b) {
            FlashSlot& s = slots_[(size_t) b];
            if (!s.active) continue;
            if (cancelled(b, s)) { finish(b, "cancel"); continue; }
            if (s.pos >= context_) { finish(b, "length"); continue; }
            const auto now = Clock::now();
            s.max_gap_ms = std::max(s.max_gap_ms, std::chrono::duration<double, std::milli>(now - s.scheduled).count());
            s.scheduled = now;
            first[b] = n;
            rows[n] = b; tokens[n] = s.token; positions[n++] = s.pos;
            // Drafts only where every one of them could still be a produced token inside the context.
            const int64_t room = std::min<int64_t>({(int64_t) share - 1, (int64_t) s.n_proposals, (int64_t) max_drafts_,
                s.request.max_new - s.produced - 1, context_ - s.pos - 1, (int64_t) (8 - n)});
            for (int64_t j = 0; j < room; ++j) {
                rows[n] = b; tokens[n] = s.proposals[(size_t) j]; positions[n++] = s.pos + 1 + j;
            }
            count[b] = n - first[b];
        }
        if (!n) return true;
        if (!ops_.decode(rows, n, tokens, positions, slots_, picks, err)) {
            // LAMINA_BATCH_NAN_RECOVER: every slot of the window ends, for the server to run it again
            if (!isolating_ && ops_.nonfinite_recoverable && ops_.nonfinite_recoverable()) return isolate(count, err);
            return false;
        }
        for (int b = 0; b < (int) slots_.size(); ++b) if (count[b]) {
            // The exact target's own pick after each kept row decides the next draft: a draft stays only while it
            // equals that pick, so the committed tokens are the ones target-only decoding produces.
            const int a = first[b];
            int k = 1;
            while (k < count[b] && !eos(picks[a + k - 1]) && picks[a + k - 1] == tokens[a + k]) ++k;
            keep[b] = k;
            slots_[(size_t) b].drafts_offered += count[b] - 1;
            slots_[(size_t) b].drafts_accepted += k - 1;
        }
        // LAMINA_BATCH_CYCLE (ops_.draft_begin/draft_end): each slot that goes on gets its draft started now, with the
        // arguments the loop below would pass `draft`.  A slot goes on unless its new token is a stop, it reached its
        // length, or it is cancelled: the loop's own test, made here first (a cancel only ever turns on, so a slot the
        // loop finds cancelled after its draft started is the only difference: that draft is ended and dropped).
        const bool cycle = mtp_ && ops_.draft_begin && ops_.draft_end;
        bool begun[4]{};
        int begin_failed = -1;   // the slot whose draft could not start: the loop fails there, as `draft` would have
        std::string begin_err;
        if (cycle) {
            const int chain = std::max(1, std::min(max_drafts_, share - 1));
            for (int b = 0; b < (int) slots_.size() && begin_failed < 0; ++b) if (count[b]) {
                const FlashSlot& s = slots_[(size_t) b]; const int a = first[b], k = keep[b];
                const int32_t token = picks[a + k - 1];
                const bool ends = eos(token) || s.produced + k >= s.request.max_new || s.pos + k >= context_ ||
                                  cancelled(b, s);
                if (ends) continue;
                if (!ops_.draft_begin(b, a, count[b], s.pos, k - 1, picks + a, chain, begin_err)) begin_failed = b;
                else begun[b] = true;
            }
        }
        // a draft that was begun and is not needed (an error path, a cancel since): ended, its proposals dropped
        auto drop = [&](int b) {
            if (!begun[b]) return;
            begun[b] = false;
            std::array<int32_t, FlashSlot::kMaxDrafts> unused{};
            int n_unused = 0;
            std::string unused_err;
            (void) ops_.draft_end(b, FlashSlot::kMaxDrafts, unused.data(), n_unused, unused_err);
        };
        auto drop_all = [&] { for (int b = 0; b < (int) slots_.size(); ++b) drop(b); };
        if (!ops_.commit(keep, err)) { drop_all(); return false; }
        for (int b = 0; b < (int) slots_.size(); ++b) if (count[b]) {
            FlashSlot& s = slots_[(size_t) b]; const int a = first[b], k = keep[b];
            for (int j = 0; j < k; ++j) {
                s.history.push_back(tokens[a + j]);
                s.token = picks[a + j]; ++s.produced;
                if (s.solo || s.admitting) serve_print("T %d\n", s.token);
                else serve_print("BT %d %d\n", b, s.token);
            }
            const int64_t old_pos = s.pos; s.pos += k; s.n_proposals = 0;
            const char* why = eos(s.token) ? "stop" : s.produced >= s.request.max_new || s.pos >= context_ ? "length" : nullptr;
            if (!why && cancelled(b, s)) why = "cancel";
            if (why) drop(b);   // (LAMINA_BATCH_CYCLE: cancelled after its draft started)
            if (!why && mtp_) {
                // Draft no longer a chain than this slot's share of the next window can verify.
                const int chain = std::max(1, std::min(max_drafts_, share - 1));
                bool drafted;
                if (b == begin_failed) {
                    err = begin_err;
                    drafted = false;
                } else if (begun[b]) {
                    begun[b] = false;
                    drafted = ops_.draft_end(b, chain, s.proposals.data(), s.n_proposals, err);
                } else {
                    drafted = ops_.draft(b, a, count[b], old_pos, k - 1, picks + a, chain,
                                         s.proposals.data(), s.n_proposals, err);
                }
                if (!drafted) { drop_all(); return false; }
                if (s.n_proposals < 0 || s.n_proposals > chain) {
                    s.n_proposals = 0; err = "batch drafter returned an out-of-range proposal count"; drop_all(); return false;
                }
            }
            if (s.admitting) {
                serve_print("DONE %lld %zu %.3f %.3f %s 0 0 %lld 0 0\n", (long long) s.produced,
                    s.request.prompt.size(), s.prompt_ms, ms(s.decoded), why ? why : "length", (long long) shown_reused(s));
                serve_print("BADM %d %d\n", b, why ? 0 : 1);
                s.admitting = false;
                if (why) { keep_held(b, why, false); s.active = false; }
            } else if (why) finish(b, why);
        }
        windowed_ = Clock::now();
        return true;
    }
    // One prompt chunk of slot b, [p0, p0 + n): with FlashBatchOps::prefill_yield, decode windows inside it (counted
    // in `yields`, their wall time added to `yield_ms`), else the plain prefill.  Either way the chunk is the one the
    // caller cut.
    bool read_chunk(int b, int64_t p0, int64_t n, int& yields, double& yield_ms, std::string& err) {
        if (!ops_.prefill_yield.on()) return ops_.prefill(b, p0, n, err);
        const std::function<bool()> wanted = [this] {
            return std::any_of(slots_.begin(), slots_.end(), [](const FlashSlot& o) { return o.active; });
        };
        const Clock::time_point chunk_t0 = Clock::now();
        double chunk_ms = 0;   // this chunk's windows so far
        const std::function<bool(std::string&)> yield = [&](std::string& e) {
            const FlashBatchOps::Yield& y = ops_.prefill_yield;
            if (ms(windowed_) < y.ms) return true;
            for (int k = 0; k < std::max(1, y.windows); ++k) {
                // the later windows of a safe point: while a slot decodes, and under the share when one is set
                if (k > 0 && (!wanted() || (y.share > 0 && chunk_ms >= y.share * ms(chunk_t0)))) break;
                const Clock::time_point w0 = Clock::now();
                ++yields;
                if (!step(e)) return false;   // the reading slot is not active: only the decoding slots' rows
                chunk_ms += ms(w0);
            }
            return true;
        };
        const bool ok = ops_.prefill_yield.prefill(b, p0, n, wanted, yield, err);
        yield_ms += chunk_ms;
        return ok;
    }
    bool request(const InputLine& queued, std::string& err) {
        const std::string& line = queued.text;
        std::istringstream in(line); std::string cmd, word; in >> cmd;
        const bool adm = cmd == "BGEN" || cmd == "BGENI", image = cmd == "GENI" || cmd == "BGENI";
        if (!adm && cmd != "GEN" && cmd != "GENI") { serve_print("ERR expected GEN/GENI or BGEN/BGENI\n"); return true; }
        int b = 0; FlashRequest r; r.sampling.greedy = true; r.sampling.temperature = 0; r.sampling.top_p = 1;
        if (adm) in >> b;
        if (!in || b < 0 || b >= (int) slots_.size() || slots_[(size_t) b].active || !(in >> r.max_new) || r.max_new < 0) {
            serve_print("ERR BGEN: invalid or busy slot, or bad max_new\n"); return true;
        }
        if (!adm) for (const FlashSlot& s : slots_) if (s.active) { serve_print("ERR GEN while batch slots are active\n"); return true; }
        while (in >> word) {
            const auto eq = word.find('='); if (eq == std::string::npos) break;
            const auto key = word.substr(0, eq); const char* v = word.c_str() + eq + 1;
            if (key == "temperature") r.sampling.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") r.sampling.top_p = std::strtof(v, nullptr);
            else if (key == "min_p") r.sampling.min_p = std::strtof(v, nullptr);
            else if (key == "top_k") r.sampling.top_k = std::atoi(v);
            else if (key == "seed") r.sampling.seed = std::strtoull(v, nullptr, 10);
            else if (key == "penalty_last_n") r.sampling.penalty_last_n = std::clamp(std::atoi(v), 0, 4096);
            else if (key == "penalty_repeat") r.sampling.penalty_repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") r.sampling.penalty_freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") r.sampling.penalty_present = std::strtof(v, nullptr);
            else if (key == "score") { serve_print("ERR score is not supported in batch mode; use --spec 1 without --batch\n"); return true; }
        }
        const auto& sp = r.sampling;
        if (!std::isfinite(sp.temperature) || !std::isfinite(sp.top_p) || !std::isfinite(sp.min_p) ||
            !std::isfinite(sp.penalty_repeat) || !std::isfinite(sp.penalty_freq) || !std::isfinite(sp.penalty_present) ||
            sp.top_p < 0 || sp.top_p > 1 || sp.min_p < 0 || sp.min_p > 1 || sp.penalty_repeat <= 0) {
            serve_print("ERR invalid sampling parameters\n"); return true;
        }
        r.sampling.greedy = r.sampling.temperature <= 0;
        if (!r.sampling.seed) r.sampling.seed = (uint64_t) Clock::now().time_since_epoch().count();
        if (image) { r.image_file = word; if (!(in >> word)) word.clear(); }
        const char* p = word.c_str();
        while (*p) { char* end = nullptr; const auto t = std::strtoll(p, &end, 10);
            if (end == p || (*end && *end != ',') || t < 0 || t >= vocab_) { r.prompt.clear(); break; }
            r.prompt.push_back(t); p = *end ? end + 1 : end;
        }
        if (r.prompt.empty() || r.prompt.size() > (size_t) context_ || r.max_new > context_ - (int64_t) r.prompt.size()) {
            serve_print("ERR invalid prompt, vocabulary id, or per-slot context limit\n"); return true;
        }
        // What the slot's sessions already hold of this prompt (opt-in): all of what they hold when the prompt extends
        // it exactly (resume), else the deepest turn checkpoint it agrees with (restore), else nothing (prepare).
        auto& cks = ckpts_[(size_t) b];
        const FlashReuse plan = image ? FlashReuse{} : flash_reuse(held_[(size_t) b], held_ok_[(size_t) b], cks, r.prompt,
                                                                   (bool) ops_.resume, ops_.turn.on());
        held_ok_[(size_t) b] = false; held_[(size_t) b].clear();   // from here on the slot belongs to this request
        FlashSlot& s = slots_[(size_t) b]; s = FlashSlot{}; s.request = std::move(r);
        s.stop_epoch = queued.stop_epoch; s.cancel_epoch = queued.cancel_epochs[(size_t) b];
        s.started = Clock::now(); s.solo = !adm; s.admitting = adm; s.reading = true;
        int64_t reuse = 0;
        bool ready = false;
        if (plan.from > 0 && plan.ckpt < 0) {
            // every checkpoint lies below what the slot holds and stays valid: this read starts above them
            ready = ops_.resume(b, s.request, err);
            if (ready) reuse = plan.from;
        } else if (plan.ckpt >= 0) {
            // the checkpoints past the restored one name cells this read overwrites
            cks.resize((size_t) plan.ckpt + 1);
            const FlashTurnCkpt c = cks.back();
            std::string why;
            const auto t0 = Clock::now();
            if (ops_.turn.restore(b, c.buf, c.pos, s.request, why)) {
                ready = true;
                reuse = c.pos;
                std::fprintf(stderr, "lamina batch: slot %d restores its turn checkpoint at %lld of a %zu-token prompt "
                                     "(%.1f ms)\n", b, (long long) c.pos, s.request.prompt.size(), ms(t0));
            } else {
                std::fprintf(stderr, "lamina batch: slot %d does not restore its turn checkpoint at %lld: %s; the prompt "
                                     "is read from the start\n", b, (long long) c.pos, why.c_str());
            }
        }
        if (!ready && plan.ckpt < 0 && plan.from > 0) {
            cks.clear(); s.reading = s.admitting = false; serve_print("ERR %s\n", err.c_str()); err.clear(); return true;
        }
        if (!ready) {
            cks.clear();
            if (!ops_.prepare(b, s.request, err)) {
                s.reading = s.admitting = false; serve_print("ERR %s\n", err.c_str()); err.clear(); return true;
            }
        }
        s.reused = reuse;
        if (reuse && plan.ckpt < 0)
            std::fprintf(stderr, "lamina batch: slot %d resumes %lld held tokens of a %zu-token prompt\n", b,
                         (long long) reuse, s.request.prompt.size());
        const int64_t total = (int64_t) s.request.prompt.size() - 1;
        // this prompt's turn checkpoint: a chunk ends there and the slot's state is saved before anything else runs
        const int64_t cut = ops_.turn.on() && !image ? flash_turn_checkpoint(s.request.prompt, reuse, ops_.turn.turn_token,
                                                                            ops_.turn.tail_role_token) : 0;
        int64_t p0 = reuse;
        int yields = 0;
        double yield_ms = 0;
        while (p0 < total) {
            if (cancelled(b, s, true)) break;
            int64_t n = std::min(chunk_, total - p0);
            if (cut > p0 && cut < p0 + n) n = cut - p0;
            if (!read_chunk(b, p0, n, yields, yield_ms, err)) return false;
            p0 += n;
            if (p0 == cut) save_turn(b, cut);
            const double elapsed = ms(s.started);
            serve_print("PP %lld %lld %.3f %.3f\n", (long long) p0, (long long) total, elapsed,
                elapsed > 0 ? p0 * 1000.0 / elapsed : 0.0);
            if (!step(err)) return false; // every decoding slot runs between bounded prompt chunks
        }
        if (yields > 0)
            std::fprintf(stderr, "lamina batch: slot %d read %lld prompt tokens with %d decode windows inside its chunks "
                                 "(%.0f ms of them)\n", b, (long long) (p0 - reuse), yields, yield_ms);
        s.prompt_ms = ms(s.started); s.decoded = s.scheduled = Clock::now();
        if (cancelled(b, s, true) || s.request.max_new == 0) {
            serve_print("DONE 0 %zu %.3f 0 %s 0 0 %lld 0 0\n", s.request.prompt.size(), s.prompt_ms,
                cancelled(b, s, true) ? "cancel" : "length", (long long) shown_reused(s));
            if (adm) serve_print("BADM %d 0\n", b);
            s.reading = s.admitting = false;
            if (ops_.turn.on()) keep_read(b, p0);   // (without turn reuse the slot keeps nothing here, as before it)
            return true;
        }
        s.history.assign(s.request.prompt.begin(), s.request.prompt.end() - 1);
        s.pos = total; s.token = (int32_t) s.request.prompt.back(); s.active = true; s.reading = false;
        if (adm) return step(err); // control lines return after the admission's first token
        while (s.active && !quit_) if (!step(err)) return false;
        return true;
    }
public:
    FlashBatchServe(int slots, int64_t context, int64_t vocab, int64_t chunk, bool mtp,
                    std::vector<int64_t> eos, FlashBatchOps ops, const ServeIo& io, int max_drafts = 1)
        : slots_((size_t) slots), held_((size_t) slots), held_ok_((size_t) slots, false), ckpts_((size_t) slots),
          ops_(std::move(ops)), io_(io),
          context_(context), vocab_(vocab),
          chunk_(std::max<int64_t>(1, chunk)), eos_(std::move(eos)), mtp_(mtp),
          max_drafts_(std::clamp(max_drafts, 1, FlashSlot::kMaxDrafts)) {}
    int run() {
        std::thread reader([&] {
            std::string line;
            while (io_.read_line(line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                // Cancellation is a monotonic epoch. A later (even rejected) admission cannot
                // erase an active request's STOP, while a request queued after it starts fresh.
                if (line == "STOP") { ++stop_epoch_; continue; }
                if (line.rfind("BSTOP ", 0) == 0) {
                    int b = -1;
                    const auto parsed = std::from_chars(line.data() + 6, line.data() + line.size(), b);
                    if (parsed.ec == std::errc{} && parsed.ptr == line.data() + line.size() &&
                        b >= 0 && b < (int) slots_.size()) ++stop_epochs_[(size_t) b];
                    continue;
                }
                if (line == "QUIT") { quit_ = true; cv_.notify_one(); break; }
                InputLine queued; queued.text = line; queued.stop_epoch = stop_epoch_;
                for (size_t b = 0; b < stop_epochs_.size(); ++b) queued.cancel_epochs[b] = stop_epochs_[b];
                std::lock_guard<std::mutex> lock(mutex_); lines_.push_back(std::move(queued)); cv_.notify_one();
            }
            std::lock_guard<std::mutex> lock(mutex_); eof_ = true; cv_.notify_one();
        });
        ReaderEnd end{reader, io_};
        serve_print("INFO batch_slots=%zu slot_cache=0 context=%lld batch_window=8 batch_mtp=%d batch_drafts=%d prefill_chunk=%lld%s\n", slots_.size(), (long long) context_, mtp_ ? 1 : 0, mtp_ ? max_drafts_ : 0, (long long) chunk_,
                    ops_.turn.on() ? (" turn_reuse=" + std::to_string(ops_.turn.depth)).c_str() : "");
        serve_print("READY %lld stop\n", (long long) context_);
        while (!quit_) {
            InputLine line; std::string err; bool busy = false;
            for (const auto& s : slots_) busy = busy || s.active;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (!busy && lines_.empty() && !eof_) cv_.wait(lock, [&] { return quit_ || eof_ || !lines_.empty(); });
                if (!lines_.empty()) { line = std::move(lines_.front()); lines_.pop_front(); }
                else if (eof_) break;
            }
            if (!line.text.empty() ? !request(line, err) : !step(err)) { fail(err); return 1; }
        }
        for (int b = 0; b < (int) slots_.size(); ++b) if (slots_[(size_t) b].active) finish(b, "cancel");
        return 0;
    }
};
} // namespace lamina::program
