// include/lamina/prefill/prefill.hpp - plan v0.3 P5: batched prompt processing.
//
// The prompt's positions [pos0, pos0 + n) are processed in chunks through all 48 layers, leaving the session state
// (GDN recurrence and conv state, QSA KV pools and indexer, PLE history) where the token path would have left it; the
// decode loop then continues with the next token.  Per layer: the projections are tensor-core GEMMs (quantized
// weights dequantized to FP16 on the fly, BF16 weights as they are) and the recurrences walk the tokens inside one
// kernel, in sub-chunks of up to 2048 tokens whose buffers are reused; the routed experts then run over the whole
// chunk (lamina/prefill/experts.hpp), so an expert the cache does not hold is streamed once per chunk.  Long chunks
// cost little VRAM besides the residual stream (~55 KB a token).
//
// Requires the native weights (`--native`): every quantized projection must carry its GGUF blocks.
#pragma once

#include "lamina/core/expert_cache.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/prefill/experts.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace lamina::prefill {

/// --hc-q8: the hyper-connection matrices have no BF16 copy, and a chunk's buffers hold a layer's in BF16 (26 MiB).
/// Before any sizing.
void set_hc_q8(bool on);
/// LAMINA_KV_FAR_STAGE=1 (docs/KV_TIERS.md): a session whose QSA states are tiered
/// (LAMINA_KV_NEAR_CELLS) gets one more chunk-long buffer, a VRAM copy of one layer's K/V arrays (core::qsa_kv_array_bytes
/// of the session's first QSA state; 264 MiB at 262,144 INT8 cells).  A chunk with cells past the near tier then runs
/// each QSA layer on it: the layer's cells before the chunk are copied in, the chunk's K/V appended and attended there,
/// and the chunk's cells copied back.  The same kernels over the same bytes.  Before any sizing.
void set_kv_far_stage(bool on);
bool kv_far_stage();
/// LAMINA_KV_FAR_STAGE: whether the chunk [p0, p0 + T) runs on the stage: the switch is on, the chunk reaches past the
/// near tier, and its two bulk copies per layer (cells [N, p0) in, its own cells out) move fewer cells than its queries'
/// in-place reads would: (p0 - N)+ < 1024 T, i.e. as if only half of each query's 2,051 selected cells were far.  So a
/// turn checkpoint's few-token tail chunk on a long history stays in place.  Position-only; both paths are exact.
bool kv_stage_pays(int64_t p0, int64_t T);

/// The sections `Prefill::profile` times, in the order a layer runs them.
enum PrefillSection {
    kPsPle, kPsHcRead, kPsGdn, kPsGdnConv, kPsGdnScan, kPsGdnNorm, kPsGdnOut, kPsQsaProj, kPsQsaIndexer, kPsQsaScores, kPsQsaAttn, kPsQsaOut, kPsHcFfn, kPsRouter,
    kPsExperts, kPsCombine, kPsDraft, kPsCount
};
const char* prefill_section_name(int section);

struct PrefillStats {
    int64_t tokens = 0;
    int64_t chunks = 0;
    double ms_total = 0;
    double ms_experts_host = 0;     ///< host time queuing this GPU's experts
    int64_t experts_streamed = 0;   ///< expert blobs copied host -> this GPU
    int64_t experts_prefetched = 0; ///< ...of which ahead of the routing
    int64_t experts_resident = 0;   ///< expert-layer groups served from its VRAM tier
    double ms_ple = 0;
    double ms_section[kPsCount] = {};   ///< GPU ms per section, with `Prefill::profile`
};

/// LAMINA_PREFILL_TIMING=1 (counters only; Prefill::timing): where a chunk's time goes, summed over run() calls until
/// the caller clears it (ms).  Host clocks around the waits, and CUDA events (timing on) recorded on the prompt stream
/// at each layer's start, routing, routed experts' start and end, at the wanted safe points, and on the copy stream
/// after a layer's copies ahead; read back once run() has waited for its stream.  Off: nothing recorded or timed.
struct PrefillTiming {
    bool on = false;
    int64_t layers = 0;
    double run_ms = 0;            ///< run()'s wall time
    // host
    int64_t points = 0;           ///< safe points that were wanted (a slot decoded): each waits for the stream
    double point_wait_ms = 0;     ///< ... that wait (the prompt's own queued GPU work finishing)
    double between_ms = 0;        ///< ... the time in between.run (the windows when due, their set-up and after)
    double route_wait_ms = 0;     ///< waiting for a layer's routing in host memory (the dense steps on the GPU)
    // GPU (the prompt stream's spans; a stall on a copy counts in the span it holds up)
    double mixer_ms = 0;          ///< each layer's start to its routing: the dense steps (sub-chunk points' idle in it)
    double gap_ms = 0;            ///< routing to the experts' start, and experts' end to the next layer's start
    double experts_ms = 0;        ///< the routed experts (grouped, streamed, multiplied)
    double tail_ms = 0;           ///< after the last layer's experts: the last write, the drafter's K/V
    double idle_sub_ms = 0;       ///< the stream idle across wanted sub-chunk points (inside mixer_ms)
    double idle_edge_ms = 0;      ///< ... across wanted layer and expert points (inside gap_ms)
    double copy_late_ms = 0;      ///< per layer: how long its copies ahead landed after its experts began (0: before)
    void clear() { *this = PrefillTiming{on}; }
};

/// The first stage's side of a split prompt path (Prefill::set_layers, lamina/prefill/split.hpp): where a chunk's
/// residual after the stage's last layer goes.
struct SplitOut {
    virtual ~SplitOut() = default;
    /// Before a chunk's residual goes out: pinned host memory for it ([T, hc * n_embd] floats), once the second
    /// stage has read the previous chunk's out of it (waited for on the host; null: an error).
    virtual float* out_begin(std::string& err) = 0;
    /// The chunk's residual is on its way: piece k (the sub-chunk of `piece` tokens) lands at `landed[k]`.  `tokens`:
    /// the chunk's and the one after it (the draft layer's), alive until the second stage is done; `run_end`: the
    /// chunk ends the run() call (the prompt cache may checkpoint after it).
    virtual bool out_end(const int64_t* tokens, int64_t T, int64_t pos0, const cudaEvent_t* landed, int64_t piece,
                         bool run_end, std::string& err) = 0;
};

class Prefill {
public:
    Prefill();
    ~Prefill();
    Prefill(const Prefill&) = delete;
    Prefill& operator=(const Prefill&) = delete;

    /// For chunks of up to `max_chunk` tokens.  `host_res`: the static residency table (n_layers x n_expert, slot
    /// or -1) or null; `cache` its slots.  `offload`: a runner on a second GPU (initialized, bound by the caller)
    /// that computes the experts this GPU's cache does not hold; null: they stream here.
    bool init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
              core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t max_chunk,
              void* stream, ExpertRunner* offload, std::string& err);

    /// Device bytes of the buffers for chunks of `chunk` tokens (`helpers`: with that many of set_helpers' runners).
    /// Reuse idle prompt buffers with another identically carved session; all prior work must be complete.
    bool set_session(core::SessionState& ss, std::string& err);
    static uint64_t bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool offload, int helpers = 0);
    /// Runners on other GPUs that take the experts their caches hold (initialized, bound by the caller; nothing
    /// streams to them): an expert this GPU's cache lacks goes to the `offload` runner when that GPU holds it, else to
    /// the first of these that holds it, and only the rest stream.  Each takes its share in two passes as `offload`
    /// does, from one host copy of the input (ExpertRunner::set_host_input), and its sums come back to this GPU
    /// beside the others', added to the MoE output before the FFN write.  Between prompts (it changes the buffers'
    /// size: bytes_for); empty: none.
    static constexpr int kMaxHelpers = 2;
    void set_helpers(const std::vector<ExpertRunner*>& helpers);
    /// The same with the area its experts are prefetched into (without a second GPU), for the residency as it is now.
    uint64_t bytes_for(int64_t chunk) const;
    /// LAMINA_KV_FAR_STAGE: whether the next bytes_for and bind carve the K/V stage (default: yes, when it is on and
    /// the session is tiered).  A prompt chunk with no cell past the near tier never uses it, so a caller that knows that
    /// leaves it out and lends fewer cache slots; bytes_needed always counts it (the worst case).
    void set_kv_stage(bool on);
    /// The buffers for chunks of up to `chunk` tokens, carved from `region` (`bytes` long: lent expert-cache
    /// slots; what is left over takes prefetched experts), or with a null region from its own allocation (made once,
    /// for the longest chunk).  Before the first chunk of every prompt that uses a region, and of the next one.
    bool bind(void* region, uint64_t bytes, int64_t chunk, std::string& err);

    /// The order the experts a layer streams are copied ahead in: per layer (n_layers x n_expert) its experts, the
    /// likeliest to be routed first (the expert profile's ranking).  Empty: by id.
    void set_order(std::vector<int32_t> order);
    /// --prompt-shift: with the second GPU's share, `fraction` of the experts this GPU holds (per layer, the likeliest
    /// in set_order's order that the expert source has in RAM) go to the second GPU too, copied ahead with the ones it
    /// streams (0: none).
    void set_shift(double fraction);

    /// Positions [pos0, pos0 + n) holding `tokens`, in chunks of the bound length; `ss.ple_prev` must be the two
    /// tokens before pos0 (oldest first, -1 for none) and is advanced to the last two of these.  With a `draft`
    /// layer tokens[n], the token after the last position, is read too.
    bool run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);
    /// Positions the last `run` completed: n, or fewer after `should_stop` (the session state holds them).
    int64_t processed() const { return processed_; }
    /// The last `run` returned false because `should_stop` ended it between chunks (not on an error).
    bool stopped() const { return stopped_; }

    const PrefillStats& stats() const { return stats_; }
    /// The prompt's routing: per layer (n_layers x n_expert) how often the tokens run since `clear_routed` chose each
    /// expert.
    const std::vector<uint32_t>& routed() const;
    void clear_routed();
    /// Adds another instance's counts (the second stage's layers).
    void add_routed(const std::vector<uint32_t>& counts);

    /// Item bf, the prompt path in two stages on two GPUs (lamina/prefill/split.hpp): this instance runs layers
    /// [first, last) only.  first > 0: no embedding and no PLE block; a chunk's residual reaches the buffers' R
    /// (`residual()`) a sub-chunk at a time, each piece before the event `set_in_events` names for it; the session
    /// state holds the layers from `first` on (its QSA states and GDN states indexed from there).  last < n_layers:
    /// the residual after layer last - 1 goes to `out`, and the draft layer's K/V are the last stage's.
    void set_layers(int64_t first, int64_t last, SplitOut* out);
    /// Its own GPU's link to the arena is x16 (the second stage): ExpertRunner::set_fast_link.  Before init.
    void set_fast_link(bool on);
    /// A stage on a GPU that runs another stage's work too: at each section of a layer (and each batch of its experts)
    /// the host waits until the GPU has reached the section `sections` back, so that a GPU queue of this stage's
    /// work never holds the other's up for long (0: off).  Before init.
    void set_pacing(int sections);
    float* residual() const;
    /// A later stage, before each run() of one chunk: piece k of its residual is in `residual()` at ev[k].
    void set_in_events(const cudaEvent_t* ev, int64_t n);
    /// A later stage that hands its residual on, before each run() of one chunk: whether that chunk ends the first
    /// stage's run() call, which the stage after it is told in turn (SplitOut::out_end's run_end).
    void set_run_end(bool run_end);
    /// A stage that hands its residual on: the event at which piece k of its last chunk's rows had gone out (null
    /// before its first chunk); the next chunk's rows may take their place in `residual()` then.
    cudaEvent_t out_done(int64_t k) const;
    /// The draft layer's weights and cells in place of `draft->prompt_kv()` (the second stage's copies), or null.
    const core::MtpPromptKv* draft_kv = nullptr;
    /// Called after each chunk's last layer (with every layer here) with its final residual rows on the device
    /// ([T, hc * n_embd] floats from position pos0), queued on `stream` and read before the draft layer's K/V pass
    /// overwrites them (--dump-draft-data).  Null: none.
    std::function<void(const float* R, int64_t T, int64_t pos0, void* stream)> on_final;

    /// The MTP draft layer (or null): after every chunk, its K/V over the chunk's cells in the chunk's batched
    /// arithmetic (cell t pairs the chunk's final residual at t with the token at t + 1).
    core::MtpDrafter* draft = nullptr;

    /// Checked before every chunk: true stops the prompt there (`run` returns false with err "cancelled", and the
    /// state and `ss.ple_prev` hold the chunks before it, `processed()` positions).
    std::function<bool()> should_stop;
    /// Called before each layer of each chunk with the share of this `run`'s layer-tokens already queued (0..1): how
    /// near its end is (the clock locks of --second-gpu-clocks-lead), or null.
    std::function<void(double done)> on_progress;
    /// LAMINA_PREFILL_YIELD_MS (FlashBatchOps::prefill_yield): other work between a chunk's steps.  At the chunk's safe
    /// points - before each layer after its first, before each of a layer's sub-chunks after the first, and before a
    /// layer's routed experts; none while the chunk's PLE rows are still being read - `wanted()` is asked, and when
    /// it is true the stream's queued work is waited for and `run(err)` is called (false: the run fails, err set).
    /// The chunk's launches, their order and their inputs are the same with or without it.  `run` must leave alone
    /// this instance, its session, the expert-cache slots its buffers were carved from and the residency table it read
    /// (no tier moves).  Empty (default): never called, nothing waited for.
    struct Between {
        std::function<bool()> wanted;
        std::function<bool(std::string& err)> run;
        /// LAMINA_PREFILL_YIELD_COPY_FIRST=1: the point before a layer comes after the layer's copies ahead are queued
        /// (prefetch_begin), so they land during the window instead of after it.  The same copies, earlier.
        bool after_copies = false;
    } between;

    /// The vision path: HOST rows (n_embd floats) indexed by absolute position, read in place of the token
    /// embedding where non-null (an image's <|image_pad|> cells).  Null (default): every position embeds its token.
    const float* const* embd_rows = nullptr;

    /// GPU time per section into `stats().ms_section` (events between the sections; the host waits for the last
    /// one after every chunk).
    bool profile = false;
    /// LAMINA_PREFILL_TIMING=1: PrefillTiming counters (timing.on), cleared by the caller.  Counters only.
    PrefillTiming timing;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    PrefillStats stats_;
    int64_t processed_ = 0;
    bool stopped_ = false;
};

}  // namespace lamina::prefill
