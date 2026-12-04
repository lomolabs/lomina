// src/program/generate.cpp - the engine (`lamina`): a model's prompt through the batched prompt path and its
// decoding in verify windows of the last token and the draft layer's drafts, the experts in the GPUs' VRAM tiers and
// the CPU pool.  Generate mode reads pretokenized ids (--tokens) and prints the tokens it decodes; --serve keeps
// the model loaded and takes requests on stdin (serve/server.py speaks to it).

#include "lamina/artifact/gguf_split.hpp"
#if defined(LAMINA_HAVE_QWEN35)
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/core/family_layout.hpp"
#include "lamina/qwen35/engine.hpp"
#endif
#include "lamina/program/engine.hpp"
#include "lamina/program/serve_io.hpp"
#include "lamina/program/flash_batch.hpp"
#include "lamina/program/nan_recovery.hpp"
#include "lamina/core/adaptive_tier.hpp"
#include "lamina/core/batch_stats.hpp"
#include "lamina/core/expert_cache.hpp"
#include "lamina/core/gpu_select.hpp"
#include "lamina/core/second_gpu.hpp"
#include "lamina/core/split_head.hpp"
#include "lamina/core/expert_source.hpp"
#include "lamina/core/layer.hpp"
#include "lamina/core/layout.hpp"
#include "lamina/core/session.hpp"
#include "lamina/core/weights.hpp"
#include "lamina/kernels/cpu/expert.hpp"
#include "lamina/kernels/cpu/pool.hpp"
#include "lamina/kernels/cpu/expert_layout.hpp"
#include "lamina/kernels/ngram.hpp"
#include "lamina/kernels/rope_scaling.hpp"
#include "lamina/kernels/s2_expert_grouped.hpp"
#include "lamina/kernels/sampler.hpp"
#include "lamina/kernels/shared_expert.hpp"
#include "lamina/kernels/iq_kernels.hpp"
#include "lamina/kernels/native_mmvq.hpp"
#include "lamina/kernels/mrope.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/kernels/verify_kernels.hpp"
#include "lamina/core/native_head.hpp"
#include "lamina/core/verify.hpp"
#include "lamina/core/mtp.hpp"
#include "lamina/core/prompt_cache.hpp"
#include "lamina/prefill/experts.hpp"
#include "lamina/prefill/prefill.hpp"
#include "lamina/prefill/split.hpp"
#include "lamina/kernels/f16_bits.hpp"
#include "lamina/spec/suffix_drafter.hpp"
#include "lamina/core/control_vector.hpp"
#include "lamina/core/native_dense.hpp"
#include "lamina/core/pack_image.hpp"
#include "lamina/platform/cpu_arch.hpp"
#include "lamina/kernels/cpu/hadamard.hpp"
#include "lamina/platform/console_quit.hpp"
#include "lamina/platform/memory.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <algorithm>
#include <iostream>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <set>
#include <vector>
#include <array>

using lamina::program::serve_print;   // the --serve protocol's replies (serve_io.hpp)

namespace {

/// The chunk size a batched prompt of `len` tokens reads in: as few chunks of at most `cap` tokens as it takes, of one
/// size (a multiple of 256, the last one shorter), not whole `cap` chunks and the rest.  Every chunk streams each
/// expert its tokens use, so a short last one costs nearly a whole one's copies, and under --prompt-split it leaves the
/// pipeline's last stage alone (UD-Q4_K_XL at 20K tokens: 4.33 -> 4.01 s).
int64_t even_chunk(int64_t len, int64_t cap) {
    if (len <= cap) return len;
    const int64_t k = (len + cap - 1) / cap;
    return std::min(cap, ((len + k - 1) / k + 255) / 256 * 256);
}
/// --prompt-split-from: the chunk that reads a part of `len` tokens in two of one size (a multiple of 256).
int64_t half_chunk(int64_t len) { return even_chunk(len, ((len + 1) / 2 + 255) / 256 * 256); }
// A prompt's chunk: of one size where a second GPU takes the experts the first lacks (a short last chunk streams
// nearly every expert of every layer, and under --prompt-split runs its second stage alone after the first's); whole
// chunks on one GPU, whose copy-ahead area grows with a chunk's tokens (UD-Q4_K_XL's 64K prompt on the 3090 alone
// 45.6 s in whole chunks, 52.4 in chunks of one size)
int64_t prompt_chunk(int64_t len, int64_t cap, bool second_gpu) {
    return second_gpu ? even_chunk(len, cap) : std::min(len, cap);
}

using Clock = std::chrono::steady_clock;

struct Options {
    std::vector<int64_t> tokens;      // the prompt, PRE-TOKENIZED
    int64_t max_new = 16;
    int64_t max_context = 4096;
    std::string ple_gguf;              // the GGUF holding the PLE table (default: found among --native's)
    /// rope scaling past the trained 262K (upstream main's knobs, through the CLI: the model files carry no
    /// rope.scaling keys).  A process constant, resolved before session_init and any graph capture.
    std::string rope_scaling;         ///< --rope-scaling none|linear|yarn
    double rope_scale = 0;            ///< --rope-scale F (0 = absent; >= 1 when given)
    double rope_freq_base = 0;        ///< --rope-freq-base N (0 = 1e7)
    double rope_freq_scale = 0;       ///< --rope-freq-scale F (0 = 1/factor)
    double yarn_orig_ctx = 0;         ///< --yarn-orig-ctx N (0 = 262144)
    double yarn_ext_factor = -1.0;    ///< --yarn-ext-factor F (< 0 = auto: 1 for yarn, else 0)
    double yarn_attn_factor = 1.0;    ///< --yarn-attn-factor F
    double yarn_beta_fast = 32.0;     ///< --yarn-beta-fast F
    double yarn_beta_slow = 1.0;      ///< --yarn-beta-slow F
    bool disable_hit = false;          // every routed expert on the CPU (exact's reference)
    std::string expert_math = "fast";  // the GPU's native expert arithmetic: fast (llama.cpp q8_1) or exact (CPU ggml)
    /// the model's GGUF (its first shard: a split model's others are found by name): the quantized tensors,
    /// the head, the token embedding and the PLE table come from it, the float tensors from the pack computed
    /// from it at load
    std::string native_preset;
    /// Plan v0.3 P2: how the n-gram table is read. Direct (default) = unbuffered SSD reads, table never in RAM.
    std::string ple_io = "direct";
    std::string kv = "fp16";           ///< plan v0.3 P7: KV storage, fp16 (default) or int8 (half the VRAM)
    /// P0.S8's routing trace, and a prerequisite the Phase 3 plan names explicitly.  One record per layer per
    /// position: `int32 layer, int32 k, k int32 ids, k float weights`.  It is what a hit-rate curve for a
    /// candidate VRAM expert cache is computed from, and it needs no new kernels - the doorbell already
    /// publishes exactly this much to pinned memory.
    std::string dump_routing;
    int pool_workers = 0;         ///< R2.2: 0 = "all physical cores minus the host's"; >0 overrides
    /// the VRAM tier's slots (--expert-cache: 0 = the profile's count, -1 = auto, sized from the free VRAM)
    int expert_cache = 0;
    /// R4.2e: a `profile.bin` from `tools/make_profile.py`.  **When given, it decides residency instead of the
    /// compulsory-miss policy**, which is the whole point: a profile ranked by routing frequency over a whole
    /// trace is what the plan's `h = 0.6447` refers to, and compulsory-miss measured 0.4864 because it fills
    /// with whatever the prompt touched FIRST.  Empty means no profile.
    std::string expert_profile;
    /// #477 (--serve): where to save what the run learned, as a profile `--expert-profile` reads (the routing counted
    /// since the start blended with the profile it started from: blend_learned_profile); at QUIT and, once
    /// `expert_profile_save_min` minutes have passed since the last save, between requests (0: at QUIT only).
    /// Empty (the default): nothing is counted or written.
    std::string expert_profile_save;
    double expert_profile_save_min = 10.0;
    bool stats = false;
    /// Plan v0.3 P4: `--expert-cache auto` sizes the VRAM tier from what is free after the weights, the session
    /// and the KV state, minus this reserve for the graphs, the hit scratch and the head.
    int vram_reserve_mib = 700;
    /// Plan v0.3 P5: batched prompt processing in chunks of this many tokens (0 = the token path).
    int64_t prefill_chunk = 0;
    bool prefill_given = false;
    /// Plan v0.3 P5: the prompt path borrows the last expert-cache slots of each GPU for its buffers and refills
    /// them after the prompt (default); `--no-prefill-borrow` reserves the buffers' VRAM for the whole session.
    bool no_prefill_borrow = false;
    /// With --second-gpu, the prompt path's experts the main GPU's cache does not hold run on the second GPU
    /// (default); `--no-prompt-offload` streams them to the main GPU instead.
    bool no_prompt_offload = false;
    /// verify windows of up to this many tokens: the last emitted one and spec - 1 drafts
    int spec = 0;
    int batch = 0; // opt-in Flash-Next sessions, each with max_context cells
    /// Benchmarks: the run emits this continuation (token ids) instead of the window's pick, and a draft is
    /// accepted when it matches it, so runs with different speculation settings process the same text.
    std::string spec_follow;
    /// Generate mode's sampling, as a --serve request's keys (temperature 0: greedy; seed 0: from the clock).
    double temperature = 0.0, top_p = 1.0, min_p = 0.0;
    int top_k = 20;
    unsigned long long seed = 0;
    /// Plan v0.3 P6: the MTP draft layer's runtime directory (tools/mtp_rt.py); drafts come from it.
    std::string mtp;
    int64_t mtp_window = 32768;   ///< the draft layer attends to the last N cells (0 = every cell)
    /// the CUDA device (of the visible ones) the engine runs on: --main-gpu names it as find_gpu (gpu_select.hpp) reads
    /// it, an ordinal, a UUID, a PCI bus id or a name
    std::string main_gpu_name = "0";
    int main_gpu = 0;
    /// GPUs as further expert tiers, in order (--second-gpu A[,B,C], each named as --main-gpu is, or "auto": every
    /// other visible GPU, the fastest link first): `second_gpu` is the first, which also takes the prompt path's
    /// share, the head's rows and --prompt-split's second stage (-1: none).  Per tier, its VRAM for experts (0 = all
    /// but its reserve), its reserve and its prefetch budget: a list's last value stands for the tiers past it
    /// (tier_value).
    std::vector<std::string> tier_names;
    std::vector<int> tier_gpus;
    int second_gpu = -1;
    std::vector<double> second_gpu_gib{0.0};
    /// default (empty): 2048 MiB on a GPU the desktop or another graphics program uses, 512 on a headless one
    /// (gpu_select.hpp's probe)
    std::vector<double> second_gpu_reserve_mib;
    double second_gpu_min_mb = 4.0;   ///< a layer's misses from which the tiers take their shares (smaller: the CPU is quicker)
    /// per layer, the likeliest experts no GPU holds copied ahead in the RAM's idle time (0 = off).  Default (empty):
    /// 12 MiB to a GPU whose link the probe measured at 20 GB/s or more (the 5070 Ti's x16, 46-55 GB/s), none to a
    /// slower one: 4 MiB into the 5060 Ti's x4 (~7 GB/s) made UD-Q4_K_XL's code and after-16K text 6% slower
    std::vector<double> second_gpu_prefetch_mb;
    /// per tier, its clocks' lock while the engine generates, "<graphics min>-<graphics max>/<memory>" in MHz
    /// (core::GpuClocks), or "0": the driver's clocks
    std::vector<std::string> second_gpu_clocks;
    /// Those locks' timing (--serve): kept this long after a request (--second-gpu-clocks-hold), and asked for this
    /// long before a batched prompt part's end, by its progress (--second-gpu-clocks-lead; < 0: from the part's last
    /// chunk on).
    double clocks_hold = 5.0, clocks_lead = -1.0;
    /// Per tier after the first: the CPU pool's time a layer (us) without the tier, averaged over a few seconds of
    /// generation, below which it sleeps, its experts the CPU's, its clocks' lock released and its moves stopped until
    /// the pool needs longer (--second-gpu-sleep-us; 0: it never sleeps).  Such a tier is also left out while a lock of
    /// its own is on its way (tier_power).
    std::vector<double> second_gpu_sleep_us;
    /// Keep the GPU tiers resident and executing, but do not adapt their residency while the main tier adapts.
    /// The default remains coupled adaptation of every tier.
    bool no_second_gpu_adapt = false;
    /// Fixed epoch-boundary adaptive copies and total tie ordering; opt-in, preserving async adaptation by default.
    bool deterministic_adapt = false;
    /// The profile's hottest experts, up to this many GiB, live only in the main GPU's VRAM (its lowest slots, never
    /// evicted, lent to the prompt path or given to the K/V) and the RAM arena leaves them out; `second_gpu_pin_gib`
    /// the next ones in the second GPU's.  A model whose experts outgrow the RAM then fits (a 119.5 GiB Q8_0 on a
    /// 125.7 GiB machine).
    double vram_pin_gib = 0.0;
    double second_gpu_pin_gib = 0.0;
    /// The arena's blobs placed by the RAM's measured read rate once the GPUs' experts are known
    /// (ArenaExpertSource::place): for RAM with slower regions, off by default.
    bool arena_place = false;
    bool no_file_cache = false;
    /// The prompt path's share of the experts the main GPU holds that the second GPU computes (Prefill::set_shift).
    double prompt_shift = 0.0;
    /// The prompt path in stages (prefill/split.hpp): the second GPU runs each chunk's layers from this one on
    /// while the main GPU runs the next chunk (0: off).  Prompts of more than one chunk.  With `prompt_split2` (a
    /// later layer; 0: none) three stages: the tier after the first runs the layers from prompt_split up to it, the
    /// second GPU those from it on (without such a tier: two stages, split halfway between the two layers).
    double prompt_split = 0.0, prompt_split2 = 0.0;
    /// With the split: a batched part of this many tokens or more that fits one chunk is read in two chunks of one
    /// size, through the stages (0: a part of one chunk runs on the main GPU's stage alone).
    double prompt_split_from = 0.0;
    /// The GPU tiers that compute their experts in prompts, counted from the first (1: the second GPU alone, which
    /// streams the later tiers' experts; 2: the tier after it computes the ones its cache holds).
    double prompt_tiers = 1.0;
    /// The elastic K/V (--kv-grow, LAMINA_KV_GROW=1): the K/V takes VRAM as the context grows, the expert cache the rest.
    bool kv_grow = false;
    bool no_kv_grow = false;   ///< --no-kv-grow: off whatever LAMINA_KV_GROW says
    bool hc_q8 = false;   ///< the hyper-connection matrices only in 8 bits (core::HcQ8)
    /// --control-vector*, --cvec-mode, --cvec-dir: a control vector on the residual stream (core::ControlVector)
    lamina::core::ControlVectorSpec cvec;
    double head_split = 0.45;                ///< the second GPU's share of the head's rows (0: all on the main GPU)
    /// Plan v0.3 P6: the share (0..1) of each layer's distinct missed experts the GPU reads over PCIe from the
    /// pinned arena while the CPU computes the rest (verify windows).
    double pcie_frac = -1.0;   ///< < 0: the model's default (0.2 direct for the Q2_0 pack, 0.55 DMA for native packs)
    std::string pcie_mode = "auto";   ///< auto | dma | kernel | direct
    /// Plan v0.3 P6: every `adapt_every` rounds, swap up to `adapt_swaps` of the most-routed missing experts into
    /// the VRAM tier in place of the least-routed resident ones (decayed counts).  0 = static residency.
    int adapt_every = 4;
    /// Plan v0.3 P6: a draft enters the verify window only while every draft before it (and itself) has at least
    /// this probability under the draft layer; 0 = always --spec-1 drafts.  A sampled request judges each draft by
    /// its chance to pass under the number its position draws with, against the chance a draft of this probability
    /// has under an average number (core/draft_pass.hpp).
    double spec_min_p = 0.0;
    /// Prompt lookup: when the text's last N+ tokens occurred before and the tokens after that occurrence are more
    /// drafts than --spec gives the draft layer, the next window verifies up to kVerifyMaxT - 1 of them instead;
    /// 0 = off.
    int spec_lookup = 0;
    /// The verify windows' capacity: --spec, or the kernels' maximum with prompt lookup.
    int max_window() const { return batch > 0 || spec_lookup > 0 ? std::max(spec, lamina::kernels::kVerifyMaxT) : spec; }
    /// Stop when the model emits an end-of-turn token (<|endoftext|> 248044, <|im_end|> 248046, or --eos-ids).
    bool stop_eos = false;
    std::vector<int64_t> eos_ids = {248044, 248046};
    bool spec_split = false;   ///< opt-in split verify window (the overlap study: exact, ~7% slower)
    bool window_profile = false;   ///< GPU timestamps between the verify window's stages, printed by --stats
    std::string window_hashes;     ///< per verify window: a hash of its final residual rows and its argmaxes
    std::string window_logits;     ///< per emitted position: the 64 likeliest tokens and their log-probabilities
    std::string dump_draft_data;   ///< --serve: each request's positions for the draft layer's training (DraftDump)
    bool prefill_profile = false;  ///< GPU time per section of the batched prompt path
    /// Plan v0.3 P8: stay resident and take requests on stdin (see the --serve block in main).
    bool serve = false;
    /// The vision path: keep a per-cell (t, h, w) rotary position table so --serve can take GENI requests.
    bool vision = false;
    /// --serve prompt cache: checkpoints of the sequence state each conversation keeps in host memory (0 = every
    /// request starts from an empty sequence).  A request continues from the longest prefix the session, one of
    /// the live conversation's checkpoints or a parked conversation holds.
    int prompt_cache = 16;
    /// --conversation-cache-mib: host memory for parked conversations (their K/V cells and their checkpoints), in
    /// MiB (0 = none parked).  A parked conversation leaves only whole, the least recently used first.
    int64_t conversation_cache_mib = 16384;
    /// --conversation-cache-slots: at most this many parked conversations (0 = as many as the memory holds).
    int conversation_cache_slots = 0;
    /// --conversation-cache-min-tokens: park only conversations of at least this many tokens.
    int64_t conversation_cache_min_tokens = 1024;
    /// --ram-reserve-mib: the parked conversations take no RAM below this much available to the system, and give it
    /// back between requests when it runs below (0 = only --conversation-cache-mib limits them).
    int64_t ram_reserve_mib = 6144;
    /// Checkpoint interval inside long prompts, in whole prompt chunks (counted from the request's first new cell).
    int64_t prompt_cache_every = 16384;
    /// Prompt parts of up to this many tokens go through verify windows instead of the batched prompt path: a new
    /// part that short, and a last prompt chunk that short.  A batched call has a fixed cost (it lends and refills
    /// expert-cache slots and reads every expert its tokens use): ~0.55 s with a second GPU, ~1.6 s with IQ3_XXS on
    /// the 3090 alone; verify windows of 8 tokens (--spec-lookup) cost 5-8 ms per token.  They break even at ~73
    /// (UD-Q4_K_XL) and ~113 (IQ3_XXS) tokens with a second GPU, ~400 without (bench/feed_test.py).
    int64_t feed_max = 128;
    /// --serve (upstream #458): the role token of a short turn the server puts right before the new assistant turn
    /// (the "system" of a trailing reasoning-effort turn, with the config's "effort_position": "end").  When the turn
    /// before the last <|im_start|> opens with it, the turn checkpoint goes in front of that turn, so it holds the
    /// conversation and not the effort.  -1: off.
    int64_t tail_role_token = -1;
    int adapt_swaps = 96;
    float adapt_decay = 0.7f;   ///< --adapt-decay: the routing counts kept after each update (upstream's option)
};

/// A per-tier option's value for tier `t` (--second-gpu's order): its list's t-th, the last one for the tiers past it.
double tier_value(const std::vector<double>& v, size_t t) { return v.empty() ? 0.0 : v[std::min(t, v.size() - 1)]; }

/// "A,B,C" as numbers; false on anything else.
bool number_list(const char* s, std::vector<double>& out) {
    out.clear();
    for (;;) {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s) return false;
        out.push_back(v);
        if (*end == '\0') return true;
        if (*end != ',') return false;
        s = end + 1;
    }
}

void usage() {
    std::fprintf(stderr,
                 "lamina --native MODEL.gguf --spec T --prefill N --tokens \"1,2,3\" [options]\n"
                 "\n"
                 "  --tokens LIST       the prompt as comma-separated token IDS (required)\n"
                 "  --tokens-file PATH   pretokenized prompt, commas or whitespace (alternative to --tokens)\n"
                 "  --ple-gguf PATH      the PLE table: a GGUF holding per_layer_token_embd, such as one of unsloth's\n"
                 "                       engram tables (default: the --native model's shard that holds it)\n"
                 "  --ple-io direct|mmap|ram  n-gram table reads. direct (default): unbuffered SSD\n"
                 "                       reads, the table never enters RAM or the file cache; mmap: A/B arm; ram:\n"
                 "                       read into RAM once the experts are loaded (the table's size: 28.8 GB as\n"
                 "                       IQ4_NL), direct reads until then\n"
                 "  --kv fp16|int8|k8v4|q4_0  KV storage: int8 codes + fp16 scale per 64 values (half FP16's VRAM);\n"
                 "                       k8v4: int8 K, 4-bit V of rotated rows (23%% less than int8); q4_0: 4-bit K\n"
                 "                       and V (45%% less; native packs only for both); default fp16. Qwen3.6-35B-A3B\n"
                 "                       and Qwen3.8-27B: fp16 or q8_0 (int8 codes + fp16 scale per 32, about half)\n"
                 "  --rope-scaling T      rotate for a context past the trained one: none, linear (position\n"
                 "                        interpolation) or yarn, as llama.cpp does. Fixed at startup: K in the\n"
                 "                        cache is post-RoPE.\n"
                 "  --rope-scale F        the extension factor (>= 1), e.g. 2 for 524288 over a 262144 training run\n"
                 "  --rope-freq-base N    the rotation base (0 = 1e7)   --rope-freq-scale F  the raw shrink (0 = 1/F)\n"
                 "  --yarn-orig-ctx N     trained context (0 = 262144)  --yarn-ext-factor F  < 0 = auto (1 for yarn)\n"
                 "  --yarn-attn-factor F  --yarn-beta-fast F  --yarn-beta-slow F  the remaining YaRN knobs\n"
                 "  --native MODEL.gguf  the model's GGUF (its first shard; a split model's others are found by\n"
                 "                       name): the quantized tensors, the head, the embedding and the PLE table\n"
                 "                       come from it, and the pack the engine computes from it at load (required)\n"
                 "  --expert-math M      native packs: how the GPU computes the experts it holds. fast (default):\n"
                 "                       llama.cpp's CUDA q8_1 arithmetic. exact (K-quant files): the CPU pool's ggml\n"
                 "                       arithmetic (Q8_K/Q8_0 activations, ggml's x86 summation order, one expf on\n"
                 "                       both sides), so a GPU hit is bit-identical to the CPU's and the output does\n"
                 "                       not depend on which experts are resident (a prompt's experts stay on the\n"
                 "                       main GPU); slower, for regression tests\n"
                 "  --disable-hit        every routed expert on the CPU (the cache stays allocated): exact's reference\n"
                 "  --max-new N          tokens to generate (default 16)\n"
                 "  --stop-eos           stop at an end-of-turn token (<|endoftext|>, <|im_end|>; --serve always does)\n"
                 "  --eos-ids LIST       the end-of-turn tokens instead of 248044,248046 (implies --stop-eos)\n"
                 "  --max-context N      KV/state capacity (default 4096; at most the QSA selection's capacity, set\n"
                 "                       by the GPU's shared memory: 1,466,368 cells on 99 KiB, 630,784 on 48 KiB)\n"
                 "  --dump-routing PATH  write the routed expert ids and weights per layer per position\n"
                 "  --serve              stay resident and take requests on stdin, as serve/server.py sends them\n"
                 "  --vision             --serve takes images too (GENI requests; embeddings from lamina-vision)\n"
                 "  --prompt-cache N     --serve: keep up to N checkpoints of the sequence state per conversation in\n"
                 "                       host memory and continue each request from the longest cached prefix\n"
                 "                       (default 16; 0 = every request starts from an empty sequence)\n"
                 "  --prompt-cache-every N  checkpoint interval inside long prompts, rounded down to whole --prefill\n"
                 "                       chunks (default 16384)\n"
                 "  --conversation-cache-mib MIB  --serve: host memory for conversations a request replaced (their\n"
                 "                       K/V cells and checkpoints), so switching back to one continues where it\n"
                 "                       was; the least recently used leaves whole first (default 16384; 0 = none)\n"
                 "  --conversation-cache-slots N  --serve: at most N such conversations (default 0: no limit)\n"
                 "  --conversation-cache-min-tokens N  --serve: keep only conversations of at least N tokens\n"
                 "                       (default 1024)\n"
                 "  --ram-reserve-mib MIB  --serve: such conversations take no RAM below MIB available to the\n"
                 "                       system, and leave between requests when it runs below (default 6144;\n"
                 "                       0 = only --conversation-cache-mib limits them)\n"
                 "  --feed-max N         --serve: new prompt parts and last prompt chunks of up to N tokens run\n"
                 "                       through verify windows instead of the batched prompt path (default 128)\n"
                 "  --tail-role-token ID --serve: a turn of this role right before the last turn stays out of the\n"
                 "                       turn checkpoint (a trailing reasoning-effort turn; default -1 = off)\n"
                 "  --spec T             verify windows of up to T tokens: the last one and T-1 MTP drafts (2..8)\n"
                 "  --spec-min-p P       a draft enters the window only while it and the drafts before it have at\n"
                 "                       least probability P under the draft layer (default 0: always T-1 drafts);\n"
                 "                       a sampled request's draft, by the number its position draws with, at least\n"
                 "                       the chance to pass that a draft of probability P has on average\n"
                 "  --temperature F      generate mode: sample at this temperature (default 0: greedy), with\n"
                 "                       --top-p F (1), --top-k N (20), --min-p F (0) and --seed N (0: the clock);\n"
                 "                       --serve takes each request's\n"
                 "  --spec-lookup N      when the text's last N+ tokens occurred before, the next window verifies\n"
                 "                       up to 7 of the tokens that followed there instead, if they are more than\n"
                 "                       --spec allows the draft layer (windows of up to 8 tokens; 0 = off)\n"
                 "  --spec-split         a window's tokens in two groups, the GPU's work on one beside the CPU's on\n"
                 "                       the other (exact, ~7%% slower: a measurement arm)\n"
                 "  --mtp DIR            the MTP draft layer's runtime files (tools/mtp_rt.py). Qwen3.6-35B-A3B and\n"
                 "                       Qwen3.8-27B: --mtp N, at most N drafts of the file's own MTP block a step\n"
                 "                       (--spec-min-p as above), --draft-vocab N its head over the first N ids\n"
                 "  --mtp-window N       the draft layer attends to the last N cells (default 32768; 0 = every cell)\n"
                 "  --main-gpu GPU       the GPU to run on (default 0): a CUDA device number of the visible ones (in\n"
                 "                       nvidia-smi's order unless CUDA_DEVICE_ORDER says otherwise), a UUID or its\n"
                 "                       start (GPU-f26e9ba6), a PCI bus id (10:00.0) or a name or a part of one\n"
                 "                       (\"RTX 3090\") that only one GPU has: a number moves when a card is added\n"
                 "  --second-gpu G[,G,G] GPUs, named as --main-gpu, as further expert tiers, up to three, in order:\n"
                 "                       each holds the profile's next experts, then the conversation's, and\n"
                 "                       computes them beside the CPU pool (native packs, verify windows); the first\n"
                 "                       also takes the prompt path's share, the head's rows and --prompt-split's\n"
                 "                       stage. One no visible GPU answers to is left out. auto: every other GPU,\n"
                 "                       the fastest link first (a short probe at startup: host-to-device rate x\n"
                 "                       multiprocessors) (--tier-gpus: the same; -1: none). Qwen3.6-35B-A3B and\n"
                 "                       Qwen3.8-27B: the GPUs a layer split may add, in order (auto: CUDA's), the\n"
                 "                       fewest that hold the model (Qwen3.6 where none do: the main GPU alone, the\n"
                 "                       CPU computing the experts it lacks); --layer-split N,N,.. sets the counts\n"
                 "  --second-gpu-gib G[,..]  each tier's VRAM for experts (default: all but its reserve; a list's\n"
                 "                       last value stands for the tiers past it, as in the two below)\n"
                 "  --second-gpu-reserve-mib R[,..]  the VRAM each tier leaves free (default 2048 on a GPU the\n"
                 "                       desktop or another graphics program uses, 512 on a headless one)\n"
                 "  --second-gpu-min-mb M  a layer's missed experts from which the tiers take their shares (default 4;\n"
                 "                       below it the CPU is quicker than their ~100 us round trip)\n"
                 "  --second-gpu-prefetch-mb M[,..]  per layer, copy its likeliest experts that no GPU holds (the next\n"
                 "                       layer's router on this layer's input), up to M MiB, to a tier while the RAM is\n"
                 "                       idle, the first tier's budget filled first (default 12 to a GPU whose link\n"
                 "                       the probe measured at 20 GB/s or more, ~0.28 ms at the 5070 Ti's ~48 GB/s;\n"
                 "                       none to a slower one; 0 = off)\n"
                 "  --second-gpu-clocks C[,..]  per tier, lock its clocks through NVML while the engine generates:\n"
                 "                       <graphics min>-<graphics max>/<memory> in MHz, the card's own (1395-2100/9751\n"
                 "                       for an RTX 3090; nvidia-smi --query-gpu=name,clocks.max.graphics,\n"
                 "                       clocks.max.memory --format=csv reads each card's highest; a memory clock of\n"
                 "                       0: the driver's), 0 = none (the default). For a tier the driver slows\n"
                 "                       between its short shares; from a prompt's last chunk until a few seconds\n"
                 "                       after the request. Needs administrator rights (root on Linux)\n"
                 "  --second-gpu-clocks-hold S  --serve: those locks stay S seconds after a request (default 5)\n"
                 "  --second-gpu-clocks-lead S  --serve: they are asked for S seconds before a batched prompt part\n"
                 "                       ends, by its progress, instead of from its last chunk on (a lock is at\n"
                 "                       speed ~0.6 s after it is asked for)\n"
                 "  --second-gpu-sleep-us T[,..]  per tier after the first: it sleeps (its experts to the CPU, its\n"
                 "                       lock released, its moves stopped) while the CPU pool would need less than\n"
                 "                       T us a layer without it, averaged over a few seconds of generation, and\n"
                 "                       wakes when that average passes 1.15 T or text turns heavy (twice T);\n"
                 "                       such a tier is also left out until a lock of its own is at speed (0 =\n"
                 "                       never, the default; not with --adapt-every 0 or --deterministic-adapt).\n"
                 "                       Trades speed for the card's awake power: measure T per model file\n"
                 "  --no-second-gpu-adapt  with --second-gpu: keep the tiers\' resident expert assignment static while\n"
                 "                       the main GPU\'s adaptive tier continues to replace experts\n"
                 "  --deterministic-adapt  fixed-epoch adaptive copies and stable equal-gain ordering; default async\n"
                 "                       adaptation remains unchanged (with --second-gpu, applies to every tier)\n"
                 "  --adapt-every N      every N verify rounds the adaptive tiers move the conversation's most-routed\n"
                 "                       experts they lack in, in place of their least-routed ones (default 4;\n"
                 "                       0 = the start's placement stays)\n"
                 "  --adapt-swaps N      an update's moves at most (default 96)\n"
                 "  --adapt-decay F      the share of the routing counts the adaptive tiers keep after each update\n"
                 "                       (default 0.7; between 0 and 1)\n"
                 "  --vram-pin-gib G     the profile's hottest experts, up to G GiB, live only in the main GPU's\n"
                 "                       VRAM: its lowest slots keep them for good and the RAM arena leaves them out\n"
                 "                       (experts that outgrow the RAM then fit)\n"
                 "  --second-gpu-pin-gib G  the next ones, up to G GiB, only in the second GPU's VRAM\n"
                 "  --prompt-shift F     with --second-gpu: in prompt chunks of 8K tokens and more the second GPU also\n"
                 "                       computes the likeliest F (0..1) of each layer's experts the main GPU holds, copied\n"
                 "                       ahead with the ones it streams (when the main GPU's share is the longer; default 0)\n"
                 "  --prompt-split L[,M] with --second-gpu: a prompt of more than one chunk runs in two stages, the\n"
                 "                       second GPU running each chunk's layers L.. whole (their weights and state\n"
                 "                       copied into its lent cache slots) while the main GPU runs the next chunk\n"
                 "                       through the first ones (0: off, the default).  L,M with two or more GPU\n"
                 "                       tiers: three stages, the tier after the first running the layers L..M-1 (the\n"
                 "                       experts its cache lacks on the second GPU), the second GPU the layers M..;\n"
                 "                       with one tier, two stages split halfway between L and M\n"
                 "  --prompt-split-from N  with --prompt-split: a prompt part of N tokens or more that fits one chunk\n"
                 "                       (--prefill) is read in two chunks of one size through the stages too (the\n"
                 "                       stages' own costs set N: by default, 0, such a part is read in one chunk)\n"
                 "  --prompt-tiers N     with two or more GPU tiers: the first N of them compute their experts in\n"
                 "                       prompts (default 1: the first tier alone, the experts of the later ones\n"
                 "                       streaming to it; 2: the tier after it computes the ones its cache holds,\n"
                 "                       their input and sums over its own link)\n"
                 "  --arena-place        at the start, time each expert's place in the RAM arena and move the experts\n"
                 "                       no GPU holds out of the slow places, into the GPU-resident ones' (RAM with\n"
                 "                       slower regions, as unpaired DIMMs make; ~2-4 s).  Off by default\n"
                 "  --no-file-cache      the experts read from the model's GGUF past the OS file cache, which then\n"
                 "                       keeps no second copy of them on RAM the next starts' arenas would have had\n"
                 "                       (where the arena and the cached file fill the faster RAM); each start reads\n"
                 "                       them from the drive.  Off by default\n"
                 "  --kv-grow            with --serve: the K/V takes VRAM only for the cells the requests\n"
                 "                       reach and the expert cache holds the rest, giving slots up as a conversation\n"
                 "                       grows and taking them back after (LAMINA_KV_GROW=1/0 too).  Default: the\n"
                 "                       whole --max-context allocated at start\n"
                 "  --no-kv-grow         the whole --max-context allocated at start, whatever LAMINA_KV_GROW says\n"
                 "  --hc-q8              with --native: the hyper-connection projections only in 8 bits (int8, an\n"
                 "                       f16 scale a 32: the GGUF's Q8_0 as stored, BF16 ones rounded so); the verify\n"
                 "                       windows read them, the prompt path takes them in BF16 a layer at a time\n"
                 "  --head-split F       with --second-gpu: its share of the output head's rows (default 0.45;\n"
                 "                       each GPU streams its part after the last layer; 0 = all on the main GPU)\n"
                 "  --control-vector F[,F]  a control vector in llama.cpp's GGUF format (direction.<layer> tensors),\n"
                 "                       applied to every hyper-connection stream after each layer's FFN write\n"
                 "  --control-vector-scaled F:S[,F:S]  the same at scale S (the vectors of several files add up)\n"
                 "  --control-vector-layer-range A B  the layers it follows, inclusive (default 1 .. the last)\n"
                 "  --cvec-mode add|project  add: h += S d (llama.cpp's, the default); project: h -= |S d| (h . v) v,\n"
                 "                       v = d / |d| (the cvec-hooks fork's: a unit direction at S 1 is removed)\n"
                 "  --cvec-dir per-layer|single:L  project: each layer's own direction (default) or layer L's in every\n"
                 "                       layer\n"
                 "  --no-prompt-offload  with --second-gpu: the prompt path streams the experts the main GPU's cache\n"
                 "                       lacks to the main GPU instead of computing them on the second\n"
                 "  --spec-follow PATH   benchmarks: emit this continuation (token ids) instead of the argmax and\n"
                 "                       accept the drafts that match it, so speculation settings compare on the\n"
                 "                       same text (not --serve)\n"
                 "  --batch N           --serve: 1..4 independent Flash-Next streams, max-context cells each\n"
                 "                       --spec 1: target only; --spec >=2 with --mtp: up to spec-1 drafts per slot\n"
                 "                       --prefill sets scheduler chunk size (batch default: 512)\n"
                 "  --prefill CHUNK      batched prompt processing in chunks of CHUNK tokens (needs --native; auto: 16384)\n"
                 "  --no-prefill-borrow  the prompt path's buffers keep VRAM of their own for the whole session\n"
                 "                       instead of borrowing the expert caches' last slots while a prompt runs\n"
                 "  --stats              print the per-stage breakdown\n"
                 "  --window-hashes PATH per verify window, a line with its round, first position and size, a 64-bit hash\n"
                 "                       of its final residual rows and its argmaxes: two builds that do the same\n"
                 "                       arithmetic write the same file (fixed text through --spec-follow,\n"
                 "                       --adapt-every 0; not --serve)\n"
                 "  --window-logits PATH per token the verify windows emit, a line with its index among the generated\n"
                 "                       tokens, the token and the 64 likeliest as id:log-probability, from the\n"
                 "                       head's logits (comparisons with llama.cpp, bench/parity.py; not --serve)\n"
                 "  --dump-draft-data DIR  with --serve: each request's positions for the draft layer's training: the\n"
                 "                       final residual rows, and the verify windows' 64 likeliest next tokens and\n"
                 "                       drafts (scratch/bg; the prompt read in batches whatever --feed-max)\n"
                 "  --window-profile     with --stats: the GPU time of each stage of the verify window (timestamps\n"
                 "                       inside the graph; each costs ~2 us)\n"
                 "  --prefill-profile    the GPU time of each section of the batched prompt path (not --serve)\n"
                 "  --expert-profile P   fill the VRAM tiers from this profile (data/expert-profile.bin, or what\n"
                 "                       --expert-profile-save wrote) instead of admitting experts on first use\n"
                 "  --expert-profile-save P  --serve: save what the run learned (the routing counted since\n"
                 "                       the start, blended with the profile it started from) as a profile at P,\n"
                 "                       at QUIT (or Ctrl+C) and between requests once --expert-profile-save-every\n"
                 "                       MIN minutes have passed since the last save (default 10; 0 = at QUIT\n"
                 "                       only); start from it with --expert-profile P\n"
                 "  --expert-cache N|auto  the main GPU's VRAM tier, in expert slots (auto: sized from the free\n"
                 "                       VRAM, leaving --vram-reserve-mib; 0: the profile's count)\n"
                 "  --vram-reserve-mib M the main GPU's VRAM --expert-cache auto leaves free (default 700)\n"
                 "  --pcie-frac F        in verify windows, the share of each layer's missed experts that the main\n"
                 "                       GPU reads from RAM over its link instead of the CPU computing them\n"
                 "                       (default 0.55; the GPU tiers take theirs first)\n"
                 "  --pcie-mode M        how that share reaches the main GPU: dma (default: the copy engine stages\n"
                 "                       it), kernel (a copy kernel stages it inside the window's graph) or direct\n"
                 "                       (the expert kernels read the mapped RAM)\n"
                 "  --pool-workers N     the CPU expert pool's workers (default 0: every physical core but the\n"
                 "                       host loop's)\n");
}

bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    std::string text(s);
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream input(text);
    std::string token;
    while (input >> token) {
        int32_t id = 0;
        const auto parsed = std::from_chars(token.data(), token.data() + token.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size() || id < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

/// A serve request that failed on a CUDA fault (an illegal address) leaves at once (#224): the fault poisons the
/// context for the whole process, and the destructors run on it can hang until the server's watchdog.  An
/// out-of-memory (a window's graph that did not fit) poisons nothing: it is taken off the thread and the engine ends
/// the ordinary way, so the request's ERR reaches the client and the next request starts the engine again (#37).
/// cudaGetLastError() clears a sticky fault from the thread too, and one of work queued before the out-of-memory can
/// land unseen: cudaMemGetInfo asks the context, without waiting for its queued work, and a fault still leaves at once.
void exit_on_cuda_fault() {
    const cudaError_t e = cudaPeekAtLastError();
    if (e == cudaSuccess) return;
    if (e == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) return;
    }
    std::fflush(stderr);
    lamina::core::GpuClocks::release_now();   // --second-gpu-clocks: no destructor runs
    std::_Exit(1);
}

/// The pool's adapter plus the wall-clock it spent, so the report can say how much of the token was the CPU.
struct Drive {
    lamina::core::ExpertDispatch d;
    double cpu_ms = 0;
    int64_t calls = 0;
    int64_t nan_call = -1;   // LAMINA_BATCH_NANSCAN: the pool call (`calls` then) that found d.nan_kind first
    int64_t records = 0;   // --dump-routing's
    /// THE ROUTING TRACE, which is P0.S8 and a stated prerequisite of Phase 3.  `drive_pool` is called once
    /// per layer from the main loop - the workers live inside `expert_pool_dispatch` - so a single FILE* here
    /// needs no locking.  `d.layers` is the CURRENT layer on entry (the adapter increments it as it walks the
    /// blob), which is why the layer index comes from there rather than from a counter of our own.
    std::FILE* routing = nullptr;
    /// The first GPU's adaptive tier: its copies cross that GPU's link, and while they ran they slowed the window's
    /// own transfers there (the router's rows and doorbell to the host, the CPU's rows to the combine) by 20-60 us a
    /// layer.  So they go out in pieces while the link has nothing else to carry: once a layer's CPU rows are in, as
    /// much as lands before the next layer's router writes to the host (that layer's running average of the time from
    /// the previous layer's CPU rows to its ring, by window size, less the time since and `kLinkReserveUs`).  A
    /// window's moves are staged before it (`drive_window`).  Without a second GPU the pieces cannot carry what the
    /// tier moves (the CPU takes every miss; pieces during the pool too slowed its RAM reads): `burst`, a window's
    /// start sends all the queued moves, and an update waits for the previous one's.
    lamina::core::AdaptiveTier* tier1 = nullptr;
    /// Where the host and the pool's workers run: checked before each window, once a second (CorePlacement::tick).
    lamina::kernels::cpu::CorePlacement* placement = nullptr;
    bool burst = false;
    std::vector<double> ring_us;   // by window size and layer
    Clock::time_point rows_at{};   // this window's last CPU rows (none yet: the epoch)
    int win_t = 0;                 // this window's tokens
    bool win_prompt = false;       // ... are a prompt's (the serve loop's feed)
    int64_t n_layers = 0;
    /// The GPU tiers' adaptive tiers, paced: their copies go between windows, where the RAM is idle (the head, the
    /// commit, the drafts); through the layers they slowed the CPU pool's RAM reads, and on the 5070 Ti's one copy engine
    /// they held up the prefetch copies.  An update is ranked at a window's tail, and each tier's copies go out as far
    /// as they end before the next window's first pool (`gap_ms`, a running average of that gap, at that tier's
    /// measured copy rate), the rest at the last tail before the next update.
    std::vector<lamina::core::AdaptiveTier*> paced;
    double gap_ms = 0;
    Clock::time_point tail_at{};                   // the last window's CPU rows done
    std::vector<Clock::time_point> copies_end;     // per paced tier: the gap's queued copies end
    bool gap_open = false;                       // no pool since the tail
    bool adapt_next = false;                     // an update is ranked at this window's tail
    bool flush_next = false;                     // the next window's tail ranks one: this gap takes the rest
    /// LAMINA_PREFILL_YIELD_MS: a window inside a prompt chunk, while the prompt path holds expert-cache slots and
    /// reads the residency it found at its layer's start.  The tiers stage, pump, admit and rank nothing then (no copy
    /// may land in a lent slot, no resident the chunk reads in place may move); what such a window routes counts as
    /// any window's.  The window's arithmetic is unchanged (--expert-math exact: a lent expert on the CPU is the same).
    bool frozen = false;
    std::string tier_err;
    /// --second-gpu-sleep-us: a tier after the first that sleeps while the CPU pool would not need it (tier_power,
    /// before each window).  `avg` and `fast`: the pool's us a layer without the tier over ~kLong and ~kFast rounds,
    /// measured while it sleeps and predicted while it works.
    struct TierPower {
        double sleep_us = 0;          // the threshold (0: the tier never sleeps)
        int device = -1;
        lamina::core::AdaptiveTier* adapt = nullptr;
        bool asleep = false;
        double avg = 0, fast = 0;
        int64_t in_state = 0;         // rounds since the last change of state
        int64_t rounds = 0, rounds_asleep = 0, sleeps = 0, groups0 = 0;
        double us_awake = 0, us_asleep = 0;   // that time summed over the rounds awake (predicted) and asleep (measured)
    } power[lamina::core::kMaxGpuTiers];
    lamina::core::GpuClocks* clocks = nullptr;
    bool power_on = false;            // a tier has a threshold
    // the pool's marginal cost of an expert (ms a (layer, expert) pair): a regression over the rounds that forgets,
    // and no less than an expert's bytes at the pool's rate (`expert_ms`: few experts a layer hide in its threads)
    double reg_n = 0, reg_x = 0, reg_y = 0, reg_xx = 0, reg_xy = 0;
    double expert_ms = 0.05;
    double cpu_ms0 = 0;
    int64_t misses0 = 0, calls0 = 0;
    int64_t pos = 0;                  // the window's position (LAMINA_TIER_POWER_LOG)
    /// The adaptive tiers' update (ranking, the second tier's first copies) on a thread of its own, started at the
    /// window's tail and joined before the next window.
    std::function<bool()> adapt;
    std::thread adapt_thr;
    bool adapt_ok = true;
    void start_adapt() {
        adapt_ok = true;
        adapt_thr = std::thread([this] { adapt_ok = adapt(); });
    }
    bool join_adapt() {
        if (adapt_thr.joinable()) adapt_thr.join();
        return adapt_ok;
    }
    ~Drive() { join_adapt(); }
};

/// The second GPU's prefetch from a layer's predicted routing (Verifier::set_predict).
void drive_predict(void* user, int64_t layer, const int32_t* ids, const float* w, int64_t n_tok, int64_t k) {
    Drive* t = (Drive*) user;
    lamina::core::expert_prefetch_multi(t->d, layer, ids, w, n_tok, k);
}

// The first tier's piece ends this long before the next ring: the router (20-30 us), the doorbell, and the copy's
// start ~20 us after the call under WDDM (50 and 30 us were slower; pieces between windows too, slower again).
constexpr double kLinkReserveUs = 80;

/// The first tier's copy rate in bytes per ms (a first guess until measured).
double tier1_rate(const Drive* t) {
    const double r = t->tier1->copy_rate();
    return r > 0 ? r : 5e6;
}

/// --second-gpu-sleep-us, before a window: the round before it into each such tier's averages, then its state.
/// Without a tier at work the pool would need the round's own time plus kAbsorb of the tier's experts at the pool's
/// marginal cost: the first tier's prefetch takes the others at once (0.34 of IQ3_S's reached the CPU on thinking
/// text; 0.5-0.76 on code, past the prefetch's budget, where the time is far over any threshold either way).
/// The card's way down and back up takes ~2 s (1.3 s to its idle watts, 0.6 s to its locked clocks), and an agent's
/// text crosses a threshold many times a second: an average over 64 rounds of a recorded session stayed under 55
/// us for 0.5 s at a time, one over 256-512 rounds for 7-8 s.  So one long average decides both ways: a tier
/// sleeps when it is under the threshold after kDwell rounds awake, and wakes when it passes kWake of it, or at
/// once when the quick average passes kGuard of it (code and edits: three to ten times a thinking text's load).
/// Asleep or with its clocks' lock still on its way, the tier is left out of the windows (ExpertDispatch::GpuTier).
/// LAMINA_TIER_POWER_LOG=<file>: a line a round with the policy's inputs (scratch/power's sleep_trace.py and
/// load_stretches.py read it): the window's tokens, the round's ms, the pool's ms, its experts, the second tier's
/// (the third GPU's), the policy's state and the dispatch's, both averages, the marginal cost, the first tier's
/// experts, the position.
void tier_power(Drive* t) {
    if (!t->power_on) return;
    constexpr double kAbsorb = 0.35, kWake = 1.15, kGuard = 2.0, kForget = 0.98;
    constexpr double kLong = 384, kFast = 16;   // rounds: ~6 s and ~0.25 s of IQ3_S's
    constexpr int64_t kDwell = 128;             // rounds awake before a sleep, ~2 s
    // a window of generated text ran since the last call (a prompt's tokens come in windows as wide as the verifier
    // takes, whatever the text's drafts would be: they move neither the averages nor a tier's state)
    const bool round = t->calls > t->calls0 && !t->win_prompt;
    const double pool_ms = t->cpu_ms - t->cpu_ms0, cpu_exp = (double) (t->d.multi_misses - t->misses0);
    t->cpu_ms0 = t->cpu_ms;
    t->misses0 = t->d.multi_misses;
    t->calls0 = t->calls;
    if (round) {
        t->reg_n = kForget * t->reg_n + 1.0;
        t->reg_x = kForget * t->reg_x + cpu_exp;
        t->reg_y = kForget * t->reg_y + pool_ms;
        t->reg_xx = kForget * t->reg_xx + cpu_exp * cpu_exp;
        t->reg_xy = kForget * t->reg_xy + cpu_exp * pool_ms;
    }
    const double den = t->reg_n * t->reg_xx - t->reg_x * t->reg_x;
    const double cost = std::clamp(t->reg_n > 30.0 && den > 1e-6 ? (t->reg_n * t->reg_xy - t->reg_x * t->reg_y) / den : 0.0,
                                   t->expert_ms, 6.0 * t->expert_ms);
    static std::FILE* const plog = [] {
        const char* f = std::getenv("LAMINA_TIER_POWER_LOG");
        return f != nullptr ? std::fopen(f, "w") : nullptr;
    }();
    static Clock::time_point plast{};
    if (plog != nullptr) {
        const Clock::time_point now = Clock::now();
        if (round)
            std::fprintf(plog, "%d %.3f %.3f %.0f %lld %d %d %.1f %.1f %.4f %lld %lld\n", t->win_t,
                         plast == Clock::time_point{} ? 0.0 : std::chrono::duration<double, std::milli>(now - plast).count(),
                         pool_ms, cpu_exp, (long long) (t->d.tiers[1].groups - t->power[1].groups0),
                         t->power[1].asleep ? 1 : 0, t->d.tiers[1].asleep ? 1 : 0, t->power[1].avg, t->power[1].fast, cost,
                         (long long) (t->d.tiers[0].groups - t->power[0].groups0), (long long) t->pos);
        t->power[0].groups0 = t->d.tiers[0].groups;
        plast = now;
    }
    for (int i = 1; i < t->d.n_tiers; ++i) {
        Drive::TierPower& p = t->power[i];
        if (p.sleep_us <= 0) continue;
        const double groups = (double) (t->d.tiers[i].groups - p.groups0);
        p.groups0 = t->d.tiers[i].groups;
        if (round) {
            ++p.rounds;
            ++p.in_state;
            p.rounds_asleep += p.asleep ? 1 : 0;
            const double us = 1e3 * (pool_ms + kAbsorb * groups * cost) / (double) t->n_layers;
            (p.asleep ? p.us_asleep : p.us_awake) += us;
            // (a mean until an average has its length of rounds: one seeded by a first round would keep it that long)
            p.avg += (us - p.avg) / std::min((double) p.rounds, kLong);
            p.fast += (us - p.fast) / std::min((double) p.rounds, kFast);
            if (!p.asleep && p.in_state >= kDwell && p.avg < p.sleep_us && p.fast < kWake * p.sleep_us) {
                p.asleep = true;
                p.in_state = 0;
                ++p.sleeps;
            } else if (p.asleep && p.in_state >= 4 && (p.avg > kWake * p.sleep_us || p.fast > kGuard * p.sleep_us)) {
                p.asleep = false;
                p.in_state = 0;
            }
        }
        if (p.adapt != nullptr) p.adapt->set_asleep(p.asleep);
        if (t->clocks != nullptr) t->clocks->sleep(p.device, p.asleep);
        t->d.tiers[i].asleep = p.asleep || (t->clocks != nullptr && !t->clocks->at_speed(p.device));
    }
}

/// Before a window of `T` tokens: the tiers' landed moves admitted, and the first tier's next moves staged for what
/// this window's layers take (their residents leave before the window's residency snapshot).
void drive_window(Drive* t, int T, bool prompt = false) {
    tier_power(t);   // (the round before this window)
    t->win_prompt = prompt;
    t->win_t = T;
    t->rows_at = Clock::time_point{};
    if (t->placement != nullptr && t->d.pool != nullptr) {
        const std::string moved = t->placement->tick(*t->d.pool);
        if (!moved.empty()) std::fprintf(stderr, "lamina: %s\n", moved.c_str());
    }
    if (t->frozen) return;   // inside a prompt chunk: no tier admits or stages a move (Drive::frozen)
    for (lamina::core::AdaptiveTier* p : t->paced) p->apply_pending(false);
    if (t->tier1 == nullptr) return;
    t->tier1->apply_pending(false);
    if (t->burst) {   // all of them, at once
        t->tier1->stage(UINT64_MAX);
        if (!t->tier1->pump_bytes(UINT64_MAX, t->tier_err)) {
            t->d.failed = true;
            t->d.fail = t->tier_err.c_str();
        }
        return;
    }
    double us = 0;
    for (int64_t l = 1; l < t->n_layers; ++l)
        us += std::max(0.0, t->ring_us[(size_t) (T * t->n_layers + l)] - kLinkReserveUs);
    t->tier1->stage((uint64_t) (1.25 * tier1_rate(t) * us / 1e3));
}

/// A layer's CPU rows are in (Verifier::set_rows_in): the first tier's piece that lands before the next router.
void drive_rows_in(void* user, int64_t layer) {
    Drive* t = (Drive*) user;
    if (t->frozen || t->tier1 == nullptr || t->burst || t->d.failed || layer + 1 >= t->n_layers) return;
    const double us = t->ring_us[(size_t) (t->win_t * t->n_layers + layer + 1)] - kLinkReserveUs -
                      std::chrono::duration<double, std::micro>(Clock::now() - t->rows_at).count();
    if (us > 0 && !t->tier1->pump_bytes((uint64_t) (tier1_rate(t) * us / 1e3), t->tier_err)) {
        t->d.failed = true;
        t->d.fail = t->tier_err.c_str();
    }
}

/// The GPU tiers' queued moves that end before the next window's first pool, or all of them; each tier on its own GPU,
/// link and copy engine, at its own rate.
bool pump_gap(Drive* t, std::string& err, bool all = false) {
    for (size_t i = 0; i < t->paced.size(); ++i) {
        lamina::core::AdaptiveTier* p = t->paced[i];
        Clock::time_point& end = t->copies_end[i];
        const Clock::time_point start = std::max(Clock::now(), end);
        // 1.3 of the gap: the moves may reach into the next window's first pool, as many as the gap's own length is
        // worth (at 1.0 the GDN commit's state-only replay, 0.37 ms shorter, cost UD-Q4_K_XL edit text 4.5% in moves
        // left out)
        constexpr double kGapScale = 1.3;
        const double left = kGapScale * t->gap_ms - std::chrono::duration<double, std::milli>(start - t->tail_at).count();
        const double rate = p->copy_rate();
        const bool paced = !all && rate > 0 && t->gap_ms > 0;
        if (paced && left <= 0) continue;
        uint64_t sent = 0;
        if (!p->pump(paced ? (uint64_t) (left * rate) : UINT64_MAX, sent, err)) return false;
        if (rate > 0)
            end = start + std::chrono::duration_cast<Clock::duration>(
                              std::chrono::duration<double, std::milli>((double) sent / rate));
    }
    return true;
}

/// Whether the GPU tiers' work so far succeeded (Verifier::set_watch).
bool drive_watch(void* user, std::string& err) {
    Drive* t = (Drive*) user;
    for (int i = 0; i < t->d.n_tiers; ++i)
        if (!t->d.tiers[i].gpu->healthy(err)) return false;
    return true;
}

/// A window's last CPU rows are in (Verifier::set_tail).
void drive_tail(void* user) {
    Drive* t = (Drive*) user;
    t->tail_at = Clock::now();
    for (Clock::time_point& e : t->copies_end) e = t->tail_at;
    t->gap_open = true;
    if (t->d.failed || t->frozen) return;   // (frozen: no update ranked, no copy pumped)
    if (t->adapt_next) {
        t->start_adapt();
    } else if (!pump_gap(t, t->tier_err, t->flush_next)) {
        t->d.failed = true;
        t->d.fail = t->tier_err.c_str();
    }
}

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_tok, int64_t k,
                      float* out, int64_t layer) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    const size_t at = (size_t) (t->win_t * t->n_layers + std::min(layer, t->n_layers - 1));
    if (t->rows_at != Clock::time_point{}) {   // the last CPU rows to this ring
        const double us = std::chrono::duration<double, std::micro>(a - t->rows_at).count();
        t->ring_us[at] = t->ring_us[at] > 0 ? 0.8 * t->ring_us[at] + 0.2 * us : us;
    }
    if (t->gap_open) {   // the first pool after a window: the RAM's idle time between them
        t->gap_open = false;
        const double gap = std::chrono::duration<double, std::milli>(a - t->tail_at).count();
        if (gap < 20.0) t->gap_ms = t->gap_ms > 0 ? 0.8 * t->gap_ms + 0.2 * gap : gap;
    }
    lamina::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out);
    if (t->d.nan_kind != 0 && t->nan_call < 0) t->nan_call = t->calls;   // (LAMINA_BATCH_NANSCAN)
    t->rows_at = Clock::now();
    t->cpu_ms += std::chrono::duration<double, std::milli>(t->rows_at - a).count();
    ++t->calls;
    // the routing trace (--dump-routing): per row of the window, drafts too, int32 layer, int32 k, k int32 ids and k
    // float weights
    if (t->routing != nullptr)
        for (int64_t i = 0; i < n_tok; ++i) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + i * k, sizeof(int32_t), (size_t) k, t->routing);
            std::fwrite(weights + i * k, sizeof(float), (size_t) k, t->routing);
            ++t->records;
        }
}

/// LAMINA_TRACE=1: the VRAM left at a step of the startup (finds what fills the card after the cache is sized).
/// LAMINA_TRACE=2 also waits for the device at each mark and names the first step after which it reports an error:
/// a sticky failure that surfaces in a later, unrelated call is pinned to the step that ran the faulting work.
void mem_mark(const char* where) {
    static const char* const env = std::getenv("LAMINA_TRACE");
    if (env == nullptr) return;
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "lamina trace: %lld MiB free after %s\n", (long long) (free_b >> 20), where);
    if (env[0] == '2') {
        const cudaError_t sync_e = cudaDeviceSynchronize();
        const cudaError_t last_e = cudaGetLastError();
        std::fprintf(stderr, "lamina trace: device %s after %s (sync: %s, last error: %s)\n",
                     sync_e == cudaSuccess && last_e == cudaSuccess ? "ok" : "ERROR", where, cudaGetErrorString(sync_e),
                     cudaGetErrorString(last_e));
    }
}

// The CUDA stack reservation: a context keeps cudaLimitStackSize bytes (1 KiB by default) for every thread its SMs
// can hold, 122 MiB on the 3090 and 104 MiB on the 5070 Ti.  The engine's kernels need at most kStackBytes (cuobjdump
// -res-usage of the build: llama.cpp's MMQ tiles, 104 bytes on sm_120 and 88 on sm_86, past a tuning-only instance;
// from a limit of 0, requests of both models raised it to 64 on either GPU, cuBLAS's GEMMs included), so each GPU gets
// that before the caches size themselves from the free VRAM.  Not 0: a kernel with a larger frame than the limit makes
// the driver grow the reservation at its first launch, mid-request (a resize can wait for the device's queued work).
constexpr size_t kStackBytes = 104;
static size_t g_stack_set[64] = {};   // the limit each GPU took (the driver rounds it up to 16 bytes)
static bool set_stack_limit(int dev, int main_dev) {
    cudaSetDevice(dev);
    const bool ok = cudaDeviceSetLimit(cudaLimitStackSize, kStackBytes) == cudaSuccess &&
                    (dev < 0 || dev >= 64 || cudaDeviceGetLimit(&g_stack_set[dev], cudaLimitStackSize) == cudaSuccess);
    cudaSetDevice(main_dev);
    return ok;
}
// Says once a GPU's limit was grown by a kernel's frame: raise kStackBytes past that kernel's (cuobjdump -res-usage).
static void check_stack_limit(int dev, int main_dev) {
    static bool warned[64] = {};
    cudaSetDevice(dev);
    size_t now = 0;
    if (dev >= 0 && dev < 64 && cudaDeviceGetLimit(&now, cudaLimitStackSize) == cudaSuccess && now > g_stack_set[dev] &&
        !warned[dev]) {
        warned[dev] = true;
        std::fprintf(stderr, "lamina: warning: a kernel grew GPU %d's CUDA stack limit from %zu to %zu "
                             "bytes a thread (the driver resizes it at that kernel's first launch)\n", dev,
                     g_stack_set[dev], now);
    }
    cudaSetDevice(main_dev);
}

// Uploads the expert residency table. Kernels on non-blocking streams read it, which do not wait for the legacy
// stream this copy runs on, and a copy from pageable memory can return before its DMA has landed: so it waits for it.
static cudaError_t res_put(int32_t* dst, const std::vector<int32_t>& res) {
    const cudaError_t e = cudaMemcpy(dst, res.data(), res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    return e != cudaSuccess ? e : cudaStreamSynchronize(cudaStreamLegacy);
}

/// Expert-cache slots lent to the batched prompt path for its buffers: the cache's last slots, as many as hold the
/// buffers, while at least 128 stay.  `lend` takes their experts out of the residency table (the prompt path
/// streams them instead), `give_back` copies them in again from the arena once the prompt is done.
struct SlotLoan {
    lamina::core::ExpertCache* cache = nullptr;
    std::vector<int32_t>* res = nullptr;
    int32_t* d_res = nullptr;   // the table's device copy, or null
    int device = 0;             // the cache's GPU; `main_device` is current again after `give_back`
    int main_device = 0;
    int32_t first = -1;         // the first lent slot, -1 when the cache cannot spare the bytes
    int64_t keep = 0;           // the slots [0, keep) are never lent (experts only in VRAM, --vram-pin-gib)
    std::vector<std::pair<int32_t, int32_t>> lent;   // (residency index, slot) while lent

    uint64_t offset(int64_t slot) const {
        return cache->slot_offsets() ? cache->slot_offsets()[slot]
                                     : (uint64_t) slot * (uint64_t) (cache->bytes() / cache->slots());
    }
    /// The last slots that hold `need` bytes; false when the cache cannot spare them.
    bool plan(uint64_t need) {
        int64_t k = 0;
        while (k < cache->slots() && (uint64_t) cache->bytes() - offset(cache->slots() - k) < need) ++k;
        first = k + 128 <= cache->slots() && cache->slots() - k >= keep ? (int32_t) (cache->slots() - k) : -1;
        return first >= 0;
    }
    void* base() const { return first >= 0 ? (void*) cache->device_slot(first) : nullptr; }
    uint64_t bytes() const { return first >= 0 ? (uint64_t) cache->bytes() - offset(first) : 0; }
    int64_t slots() const { return first >= 0 ? cache->slots() - first : 0; }
    void lend() {
        if (first < 0) return;
        std::vector<int32_t>& r = *res;
        for (size_t i = 0; i < r.size(); ++i)
            if (r[i] >= first) {
                lent.emplace_back((int32_t) i, r[i]);
                r[i] = lamina::core::kNotResident;
            }
        if (d_res != nullptr) res_put(d_res, r);
    }
    /// After the borrower's last use: its GPU work is waited for first.
    bool give_back(lamina::core::ExpertSource& src, int64_t n_expert, std::string& err) {
        if (lent.empty()) return true;
        cudaSetDevice(device);
        cudaDeviceSynchronize();
        bool ok = true;
        const auto& lay = lamina::kernels::cpu::expert_layout();
        for (const auto& [i, slot] : lent) {
            const int64_t l = i / n_expert;
            const uint8_t* b = src.blob(l, i % n_expert);
            if (b == nullptr || !cache->fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(l))) {
                if (b == nullptr) err = "no arena blob for a lent slot";
                ok = false;
                break;
            }
            (*res)[(size_t) i] = slot;
        }
        cudaSetDevice(main_device);
        if (ok && d_res != nullptr) res_put(d_res, *res);
        lent.clear();
        return ok;
    }
};

/// The prompt's counts into the tiers' usage, each layer's scaled to kPromptUsage: about a conversation's settled
/// counts a layer (~30 routed entries a round kept at 0.7 an update), so the answer's own rounds soon outweigh
/// them, while the prompt's most-routed experts pass the tiers' threshold (2) for their first updates.  (400 a
/// layer: the first answer on new content as fast on average, IQ3_S's slower.)
constexpr float kPromptUsage = 120.0f;
template <class T>
static void add_prompt_usage(std::vector<T>& usage, const std::vector<uint32_t>& routed, int64_t n_expert) {
    const float total = kPromptUsage;
    if (usage.size() != routed.size()) return;
    for (size_t l0 = 0; l0 < routed.size(); l0 += (size_t) n_expert) {
        double sum = 0;
        for (size_t e = 0; e < (size_t) n_expert; ++e) sum += routed[l0 + e];
        if (sum > 0)
            for (size_t e = 0; e < (size_t) n_expert; ++e) usage[l0 + e] += (T) (total * routed[l0 + e] / sum);
    }
}

/// What a loan's slots take back after a prompt, (layer, expert, slot) each: per layer the lent slots' own experts,
/// except that with `routed` (the prompt's counts) a missing expert routed clearly more often (twice as often and
/// twice more) takes the place of the least-routed of them.  `taken` (n_layers x n_expert): the experts another GPU
/// holds or takes back; this loan's are added to it.
static std::vector<std::array<int32_t, 3>> refill_plan(const SlotLoan& loan, const std::vector<uint32_t>* routed,
                                                       std::vector<uint8_t>& taken, int64_t n_expert,
                                                       lamina::core::ExpertSource& src) {
    std::vector<std::array<int32_t, 3>> out;
    std::vector<std::pair<int32_t, int32_t>> lent = loan.lent;   // (residency index, slot), by layer
    std::sort(lent.begin(), lent.end());
    std::vector<std::pair<uint32_t, int32_t>> vict, cand;
    for (size_t a = 0; a < lent.size();) {
        const int64_t l = lent[a].first / n_expert;
        size_t b = a;
        while (b < lent.size() && lent[b].first / n_expert == l) ++b;
        const uint32_t* r = routed ? routed->data() + l * n_expert : nullptr;
        vict.clear();
        cand.clear();
        for (size_t i = a; i < b; ++i) {
            const int32_t e = (int32_t) (lent[i].first % n_expert);
            vict.emplace_back(r ? r[e] : 0u, e);
        }
        if (r != nullptr) {
            for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
                const size_t i = (size_t) (l * n_expert + e);
                bool own = false;
                for (size_t k = a; k < b && !own; ++k) own = lent[k].first == (int32_t) i;
                if (!own && !taken[i] && (*loan.res)[i] < 0 && r[e] > 0 && src.in_ram(l, e))
                    cand.emplace_back(r[e], e);
            }
            std::sort(vict.begin(), vict.end());
            std::sort(cand.begin(), cand.end(), std::greater<>());   // the most routed first
            for (size_t k = 0; k < vict.size() && k < cand.size() && cand[k].first >= 2 * vict[k].first + 2; ++k)
                vict[k] = cand[k];
        }
        for (size_t k = 0; k < vict.size(); ++k) {
            out.push_back({(int32_t) l, vict[k].second, lent[a + k].second});
            taken[(size_t) (l * n_expert + vict[k].second)] = 1;
        }
        a = b;
    }
    return out;
}

/// --dump-draft-data DIR: a request's positions for the draft layer's training (scratch/bg), in three files, req<k>.*:
/// .r16 every position's final residual row (hc * n_embd FP16, the prompt's from the batched path), in order; .meta a
/// record a position (position, token, the next token or -1 for the prompt's, and from a verify window the 64
/// likeliest next tokens: ids, then log-probabilities); .rounds a record a window (its first position, T, the drafts
/// accepted, the next window's first three drafts, their probabilities under the draft layer, what they were kept by,
/// which in a sampled request is their chance to pass, and how many were kept).
struct DraftDump {
    static constexpr int TOP = 64;
    std::string dir;
    int k = 0;
    std::FILE *r16 = nullptr, *meta = nullptr, *rounds = nullptr;
    std::vector<float> rows, logits;
    std::vector<uint16_t> h16;
    std::vector<int32_t> idx;
    int64_t positions = 0, overflow = 0;
    bool on() const { return r16 != nullptr; }
    bool open(std::string& err) {
        close();
        const std::string base = dir + "/req" + std::to_string(k++);
        r16 = std::fopen((base + ".r16").c_str(), "wb");
        meta = std::fopen((base + ".meta").c_str(), "wb");
        rounds = std::fopen((base + ".rounds").c_str(), "wb");
        if (!r16 || !meta || !rounds) { err = "--dump-draft-data: cannot write " + base + ".*"; close(); return false; }
        return true;
    }
    void close() {
        for (std::FILE** f : {&r16, &meta, &rounds}) if (*f) { std::fclose(*f); *f = nullptr; }
    }
    /// `n` rows of `D` floats from the device.
    void put_rows(const float* dev, int64_t n, int64_t D) {
        rows.resize((size_t) (n * D));
        h16.resize(rows.size());
        cudaMemcpy(rows.data(), dev, rows.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < rows.size(); ++i) {
            if (std::fabs(rows[i]) > 65000.0f) ++overflow;
            h16[i] = lamina::kernels::f16_from_f32(rows[i]);
        }
        std::fwrite(h16.data(), 2, h16.size(), r16);
        positions += n;
    }
    /// A position's record; `row` (n_vocab logits) or null for none.
    void put_meta(int32_t pos, int32_t tok, int32_t next, const float* row, int64_t n_vocab) {
        int32_t head[4] = {pos, tok, next, row ? TOP : 0};
        int32_t ids[TOP] = {};
        float lp[TOP] = {};
        if (row != nullptr) {
            idx.resize((size_t) n_vocab);
            for (int64_t i = 0; i < n_vocab; ++i) idx[(size_t) i] = (int32_t) i;
            std::partial_sort(idx.begin(), idx.begin() + TOP, idx.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            double mx = row[idx[0]], s = 0;
            for (int64_t i = 0; i < n_vocab; ++i) s += std::exp((double) row[i] - mx);
            const double lse = mx + std::log(s);
            for (int j = 0; j < TOP; ++j) {
                ids[j] = idx[(size_t) j];
                lp[j] = (float) ((double) row[idx[(size_t) j]] - lse);
            }
        }
        std::fwrite(head, 4, 4, meta);
        std::fwrite(ids, 4, TOP, meta);
        std::fwrite(lp, 4, TOP, meta);
    }
    /// A round: its window, and the three drafts made after it with their probabilities under the draft layer, what
    /// they were kept by (a sampled request's chances to pass, else the probabilities again) and how many were kept.
    void put_round(int32_t p, int32_t T, int32_t a, const int32_t* d, const float* dp, const float* chance,
                   int32_t kept) {
        const int32_t h[3] = {p, T, a};
        std::fwrite(h, 4, 3, rounds);
        std::fwrite(d, 4, 3, rounds);
        std::fwrite(dp, 4, 3, rounds);
        std::fwrite(chance, 4, 3, rounds);
        std::fwrite(&kept, 4, 1, rounds);
    }
};

/// The batched prompt path's device buffers on each GPU: expert-cache slots lent for every prompt, as many as its
/// chunk needs, else allocated once for the longest chunk.
struct PromptBuffers {
    lamina::prefill::Prefill* prefill = nullptr;
    lamina::prefill::ExpertRunner* offload = nullptr;   // the second GPU's share, or null
    lamina::prefill::PromptSplit* split = nullptr;      // --prompt-split, or null
    const lamina::core::ModelGeometry* g = nullptr;
    const lamina::core::SessionState* ss = nullptr;
    SlotLoan loan, loan2;   // each GPU's cache (a null cache lends nothing)
    bool lend = false, lend2 = false;
    // --prompt-split: take's region for each stage of the split, in its order (empty: no split this prompt)
    std::vector<lamina::prefill::PromptSplit::Region> split_regions;
    // --prompt-split L,M: the middle stage, on the tier after the first (`mid`), has the second GPU compute the
    // experts its cache lacks, on this runner; its region comes from that tier's cache (loan3, where it may lend)
    lamina::prefill::ExpertRunner offload_mid;
    bool mid = false, borrow3 = false;
    // --prompt-tiers 2: the later tier's runner for the main GPU's stage, set up or not (`help`); its buffers in its
    // cache's last slots (loan3) unless the card has the room beside its cache (own3: allocated once, nothing to
    // refill after a prompt).  `helping`: this prompt has it (use_helper: not while that tier runs a middle stage)
    lamina::prefill::ExpertRunner helper;
    bool help = false, helping = false;
    SlotLoan loan3;
    bool lend3 = false, own3 = false;

    uint64_t helper_bytes(int64_t chunk) const {
        return (lamina::prefill::ExpertRunner::bytes_needed(chunk, g->n_expert, true, false) + 255) & ~255ull;
    }
    /// After the prompt path and its second GPU's runner have been initialized.
    bool init(int64_t max_chunk, bool borrow, std::string& err) {
        if (help) {   // (a card with neither the room nor the slots: the prompts run without its share)
            lend3 = !own3 && borrow && loan3.cache != nullptr && loan3.res != nullptr && !loan3.res->empty() &&
                    loan3.plan(helper_bytes(max_chunk));
            std::string he;
            if (!lend3 && !helper.bind(nullptr, 0, max_chunk, he)) {
                std::fprintf(stderr, "lamina: --prompt-tiers off: %s\n", he.c_str());
                help = false;
                prefill->set_helpers({});
            }
        }
        helping = help;
        borrow3 = borrow && loan3.cache != nullptr && loan3.res != nullptr && !loan3.res->empty();
        lend = borrow && loan.cache != nullptr && loan.res != nullptr && !loan.res->empty() &&
               loan.plan(lamina::prefill::Prefill::bytes_needed(*g, *ss, max_chunk, offload != nullptr, help ? 1 : 0));
        lend2 = offload != nullptr && borrow && loan2.cache != nullptr && loan2.res != nullptr && !loan2.res->empty() &&
                loan2.plan(lamina::prefill::ExpertRunner::bytes_needed(max_chunk, g->n_expert, true, true));
        return (lend || prefill->bind(nullptr, 0, max_chunk, err)) &&
               (offload == nullptr || lend2 || offload->bind(nullptr, 0, max_chunk, err));
    }
    /// Before take: whether this prompt's main stage has the later tier's runner (--prompt-tiers 2).
    void use_helper(bool on) {
        on = on && help;
        if (on == helping) return;
        helping = on;
        prefill->set_helpers(on ? std::vector<lamina::prefill::ExpertRunner*>{&helper}
                                : std::vector<lamina::prefill::ExpertRunner*>{});
    }
    /// Before a prompt whose chunks hold up to `chunk` tokens; `split_need`: with a split, each stage's bytes
    /// (PromptSplit::bytes_for, in its order), which `split_regions` then hold when the stages' caches could lend
    /// them (else they stay empty: no split this prompt).
    bool take(int64_t chunk, std::string& err, const std::vector<uint64_t>& split_need = {}) {
        auto up = [](uint64_t n) { return (n + 255) & ~255ull; };
        // sized before either loan, from the residency both GPUs' prefetch areas are sized for
        const uint64_t need = lend ? prefill->bytes_for(chunk) : 0;
        const uint64_t need2 = lend2 ? offload->bytes_for(chunk, loan.res ? loan.res->data() : nullptr) : 0;
        split_regions.clear();
        if (lend) {
            loan.plan(need);
            loan.lend();
        }
        // no loan (none, or not this prompt's bytes): the runner's own buffers, carved for this chunk as a loan is,
        // so neither the last loan's slots, refilled since, nor another chunk size stays bound
        if (!prefill->bind(loan.base(), loan.bytes(), chunk, err)) return false;
        if (offload == nullptr) return true;
        // the later tier's cache lends its --prompt-tiers runner's buffers (unless they are its own) and a middle
        // stage's region; the second GPU's its runner for the main GPU's stage, then with a split the middle stage's
        // runner and its own stage's region
        const uint64_t one3 = helping ? helper_bytes(chunk) : 0;
        const uint64_t h3 = lend3 ? one3 : 0;
        const bool want = !split_need.empty() && split_need.size() == (mid ? 2u : 1u);
        const uint64_t r2 = up(need2);
        const uint64_t r2m = want && mid ? up(offload_mid.bytes_for(chunk, loan3.res ? loan3.res->data() : nullptr)) : 0;
        bool with_split = want && lend2 && loan2.plan(r2 + r2m + up(split_need.back()));
        if (with_split && mid) with_split = borrow3 && loan3.plan(h3 + up(split_need.front()));
        if (lend2) {
            if (!with_split) loan2.plan(need2);
            loan2.lend();
        }
        if (!(with_split && mid)) {
            if (h3 > 0) loan3.plan(h3);
            else loan3.first = -1;
        }
        loan3.lend();
        if (!offload->bind(loan2.base(), with_split ? r2 : loan2.bytes(), chunk, err)) return false;
        uint8_t* const base2 = (uint8_t*) loan2.base();
        uint8_t* const base3 = (uint8_t*) loan3.base();
        const bool in3 = lend3 && base3 != nullptr;   // the later tier's runner in its cache's last slots, else its own
        if (helping && !helper.bind(in3 ? base3 : nullptr, in3 ? one3 : 0, chunk, err)) return false;
        if (with_split) {
            if (mid) {
                if (!offload_mid.bind(base2 + r2, r2m, chunk, err)) return false;
                split_regions.push_back({base3 + h3, loan3.bytes() - h3});
            }
            split_regions.push_back({base2 + r2 + r2m, loan2.bytes() - r2 - r2m});
        }
        return true;
    }
    /// After it: the lent slots refilled.
    bool give_back(lamina::core::ExpertSource& src, std::string& err) {
        return loan.give_back(src, g->n_expert, err) && loan2.give_back(src, g->n_expert, err) &&
               loan3.give_back(src, g->n_expert, err);
    }
    /// After it, through the tiers of the loans' GPUs (null or off: that loan's blocking give_back): what the lent
    /// slots take back (refill_plan, `routed` the prompt's counts) goes out as their moves at once, each admitted as
    /// it lands while the first windows run (the blocking refill held a prompt up 0.12 s after 2K tokens, 0.31 s
    /// after 16K: the 3090's share over its x4 link).
    bool give_back_tiers(lamina::core::AdaptiveTier* t1, lamina::core::AdaptiveTier* t2, lamina::core::AdaptiveTier* t3,
                         const std::vector<uint32_t>* routed, lamina::core::ExpertSource& src, std::string& err) {
        std::vector<uint8_t> taken(loan.res ? loan.res->size() : loan2.res ? loan2.res->size() : 0, 0);
        for (const SlotLoan* l : {&loan, &loan2, &loan3})
            if (l->res != nullptr)
                for (size_t i = 0; i < taken.size() && i < l->res->size(); ++i) taken[i] |= (*l->res)[i] >= 0 ? 1 : 0;
        const std::pair<SlotLoan*, lamina::core::AdaptiveTier*> loans[3] = {{&loan, t1}, {&loan2, t2}, {&loan3, t3}};
        for (const auto& [l, t] : loans) {
            if (l->lent.empty()) continue;
            if (t == nullptr || !t->on()) {
                if (!l->give_back(src, g->n_expert, err)) return false;
                continue;
            }
            cudaSetDevice(l->device);
            cudaDeviceSynchronize();   // the prompt path's last use of the slots
            cudaSetDevice(l->main_device);
            const auto moves = refill_plan(*l, routed, taken, g->n_expert, src);
            l->lent.clear();
            if (!t->refill(moves, l == &loan2 ? (256ull << 20) : (64ull << 20), err)) return false;
        }
        return true;
    }
};

#if defined(LAMINA_HAVE_QWEN35)
constexpr int kNotQwen35 = -1;
/// The family switch: kNotQwen35 for a file this engine runs, else the exit code of the engine path of Qwen3.6-35B-A3B
/// and Qwen3.8-27B (src/qwen35), which qwen35moe and qwen35 files (--native's header) run on.  That path runs on
/// --main-gpu (named as for this engine), made current before its first CUDA call, and splits the layers over it and
/// --second-gpu's GPUs where one does not hold them; it gets the command line without either, the GPUs as --stage-gpus.
int qwen35_switch(int argc, char** argv) {
    std::string model, main_gpu = "0", second;
    lamina::ModelFamily family = lamina::ModelFamily::Unknown;
    const char* title = nullptr;   // the model's name for the message (Qwen4: not its family's Flash-Next)
    std::vector<char*> rest{argv[0]};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--main-gpu") == 0 && i + 1 < argc) {
            main_gpu = argv[++i];
            continue;
        }
        if (std::strcmp(argv[i], "--second-gpu") == 0 && i + 1 < argc) {
            second = argv[++i];
            continue;
        }
        if ((std::strcmp(argv[i], "--native") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc)
            model = argv[i + 1];
        rest.push_back(argv[i]);
    }
    if (model.empty()) return kNotQwen35;
    try {
        const lamina::GgufFile meta(lamina::gguf_split_paths(model).front());
        family = lamina::model_family(meta);
        // Qwen4-35B-A3B (qwen4exp of another shape than Flash-Next's compiled one) runs on this path too
        bool q4x = false;
        if (family == lamina::ModelFamily::Qwen4Exp) {
            lamina::core::ModelGeometry g;
            int64_t top_k = 0;
            std::string gerr;
            q4x = lamina::core::geometry_from_gguf(meta, g, top_k, gerr) && !lamina::core::compiled_geometry_mismatch(g).empty();
        }
        if (family != lamina::ModelFamily::Qwen35Moe && family != lamina::ModelFamily::Qwen35 && !q4x) return kNotQwen35;
        if (q4x) title = "Qwen4-35B-A3B";
    } catch (const std::exception&) {
        return kNotQwen35;   // not readable here: the engine below says why
    }
    const std::vector<lamina::core::GpuInfo> gpus = lamina::core::list_gpus();
    std::string why;
    const int dev = lamina::core::find_gpu(gpus, main_gpu, why);
    if (dev < 0 || cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "lamina: --main-gpu %s: %s\n", main_gpu.c_str(), dev < 0 ? why.c_str() : "cannot use it");
        return 2;
    }
    if (const std::string no = lamina::core::gpu_unusable(dev); !no.empty()) {
        std::fprintf(stderr, "lamina: --main-gpu %s: GPU %d, %s: %s\n", main_gpu.c_str(), dev,
                     gpus[(size_t) dev].name.c_str(), no.c_str());
        return 2;
    }
    // --second-gpu: the GPUs a layer split may add, in order (names or numbers, comma-separated, a name no visible GPU
    // answers to left out; auto: every other GPU in CUDA's order; -1: none), each one this build's kernels do not run
    // on left out; the engine takes the fewest that hold the model
    std::vector<int> stages{dev};
    auto usable = [&](int d) {   // (the split's GPUs have their contexts made here, as its sizing would)
        const std::string no = lamina::core::gpu_unusable(d);
        if (!no.empty())
            std::fprintf(stderr, "lamina: GPU %d, %s, left out: %s\n", d, gpus[(size_t) d].name.c_str(), no.c_str());
        return no.empty();
    };
    if (second == "auto") {
        for (const lamina::core::GpuInfo& gi : gpus)
            if (gi.ordinal != dev && usable(gi.ordinal)) stages.push_back(gi.ordinal);
    } else if (!second.empty() && second != "-1") {
        for (size_t at = 0; at <= second.size();) {
            const size_t comma = std::min(second.find(',', at), second.size());
            const std::string name = second.substr(at, comma - at);
            at = comma + 1;
            const int d = lamina::core::find_gpu(gpus, name, why);
            const bool twice = d >= 0 && std::find(stages.begin(), stages.end(), d) != stages.end();
            if (d < 0 || twice) {
                std::fprintf(stderr, "lamina: --second-gpu %s left out: %s\n", name.c_str(),
                             d < 0 ? why.c_str() : "the split has that GPU already");
                continue;
            }
            if (usable(d)) stages.push_back(d);
        }
    }
    cudaSetDevice(dev);   // current again for the path's first CUDA call
    std::string list, more, flag = "--stage-gpus";
    for (const int d : stages) {
        list += (list.empty() ? "" : ",") + std::to_string(d);
        if (d != dev) more += (more.empty() ? "" : ", ") + std::string("GPU ") + std::to_string(d) + ", " + gpus[(size_t) d].name;
    }
    if (stages.size() > 1) {
        rest.push_back(flag.data());
        rest.push_back(list.data());
    }
    std::fprintf(stderr, "lamina: %s (%s) on GPU %d, %s%s%s\n", title ? title : lamina::model_family_title(family),
                 lamina::model_family_arch(family), dev, gpus[(size_t) dev].name.c_str(),
                 more.empty() ? "" : "; a layer split may add ", more.c_str());
    return lamina::qwen35::run((int) rest.size(), rest.data());
}
#endif

}  // namespace

int lamina::program::run(int argc, char** argv) {
    // device ordinals in nvidia-smi's order, not CUDA's fastest-first guess (before the first CUDA call)
    if (std::getenv("CUDA_DEVICE_ORDER") == nullptr) {
#if defined(_WIN32)
        _putenv_s("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
#else
        setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
#endif
    }
#if defined(LAMINA_HAVE_QWEN35)
    if (const int rc = qwen35_switch(argc, argv); rc != kNotQwen35) return rc;
#endif
    // The engine may run in the server's process (lamina-server), which starts it again after an unload: what it holds
    // outside the objects below (device buffers, the main stream, the image position tables) goes back at every
    // return, after those objects.
    struct AtExit {
        std::vector<std::function<void()>> undo;
        ~AtExit() {
            for (auto f = undo.rbegin(); f != undo.rend(); ++f) (*f)();
        }
    } at_exit;
    Options o;
    bool have_tokens = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
            return argv[++i];
        };
        {   // switches outside the chain below: MSVC refuses one this long (C1061)
            bool* on = a == "--hc-q8" ? &o.hc_q8 : a == "--arena-place" ? &o.arena_place
                     : a == "--no-file-cache" ? &o.no_file_cache : nullptr;
            if (on != nullptr) {
                *on = true;
                continue;
            }
        }
        if (a.rfind("--control-vector", 0) == 0 || a.rfind("--cvec-", 0) == 0) {   // core/control_vector.hpp
            std::string e;
            bool ok = true;
            if (a == "--control-vector" || a == "--control-vector-scaled") {
                ok = lamina::core::parse_control_vectors(next(a.c_str()), a == "--control-vector-scaled",
                                                         o.cvec.files, e);
            } else if (a == "--control-vector-layer-range") {
                o.cvec.first = std::atoi(next(a.c_str()));
                o.cvec.last = std::atoi(next(a.c_str()));
            } else if (a == "--cvec-mode") {
                const std::string m = next(a.c_str());
                ok = m == "add" || m == "project";
                o.cvec.project = m == "project";
                if (!ok) e = "--cvec-mode: add or project, not '" + m + "'";
            } else if (a == "--cvec-dir") {
                const std::string d = next(a.c_str());
                char* end = nullptr;
                const long l = d.rfind("single:", 0) == 0 ? std::strtol(d.c_str() + 7, &end, 10) : -1;
                ok = d == "per-layer" || (l >= 1 && end != d.c_str() + 7 && *end == '\0');
                o.cvec.single = d == "per-layer" ? -1 : (int) l;
                if (!ok) e = "--cvec-dir: per-layer or single:L (L >= 1), not '" + d + "'";
            } else {
                ok = false;
                e = "unknown argument: " + a;
            }
            if (!ok) {
                std::fprintf(stderr, "%s\n", e.c_str());
                return 2;
            }
            continue;
        }
        {   // the knobs, the texts and the lists below outside the chain as well
            std::string* text = a == "--expert-profile-save" ? &o.expert_profile_save
                              : a == "--dump-draft-data" ? &o.dump_draft_data
                              : a == "--rope-scaling" ? &o.rope_scaling : nullptr;
            if (text != nullptr) {
                *text = next(a.c_str());
                continue;
            }
            if (a == "--prompt-split") {   // a layer, or two
                const std::string v = next(a.c_str());
                const size_t comma = v.find(',');
                o.prompt_split = std::atof(v.c_str());
                o.prompt_split2 = comma == std::string::npos ? 0.0 : std::atof(v.c_str() + comma + 1);
                continue;
            }
            double* knob = a == "--prompt-shift" ? &o.prompt_shift : a == "--prompt-tiers" ? &o.prompt_tiers
                         : a == "--prompt-split-from" ? &o.prompt_split_from
                         : a == "--second-gpu-clocks-hold" ? &o.clocks_hold
                         : a == "--second-gpu-clocks-lead" ? &o.clocks_lead
                         : a == "--expert-profile-save-every" ? &o.expert_profile_save_min
                         : a == "--rope-scale" ? &o.rope_scale : a == "--rope-freq-base" ? &o.rope_freq_base
                         : a == "--rope-freq-scale" ? &o.rope_freq_scale : a == "--yarn-orig-ctx" ? &o.yarn_orig_ctx
                         : a == "--yarn-ext-factor" ? &o.yarn_ext_factor : a == "--yarn-attn-factor" ? &o.yarn_attn_factor
                         : a == "--yarn-beta-fast" ? &o.yarn_beta_fast : a == "--yarn-beta-slow" ? &o.yarn_beta_slow
                         : nullptr;
            if (knob != nullptr) {
                *knob = std::atof(next(a.c_str()));
                continue;
            }
            if (a == "--second-gpu" || a == "--tier-gpus") {   // names, as --main-gpu's (a negative number: none)
                o.tier_names.clear();
                std::stringstream names(next(a.c_str()));
                for (std::string s; std::getline(names, s, ',');) {
                    s.erase(0, s.find_first_not_of(" \t"));
                    s.erase(s.find_last_not_of(" \t") + 1);
                    if (!s.empty() && s[0] != '-') o.tier_names.push_back(s);
                }
                continue;
            }
            if (a == "--second-gpu-clocks") {
                o.second_gpu_clocks.clear();
                std::stringstream specs(next(a.c_str()));
                for (std::string s; std::getline(specs, s, ',');) {
                    s.erase(0, s.find_first_not_of(" \t"));
                    s.erase(s.find_last_not_of(" \t") + 1);
                    o.second_gpu_clocks.push_back(s);
                }
                continue;
            }
            std::vector<double>* list = a == "--second-gpu-gib" ? &o.second_gpu_gib
                                      : a == "--second-gpu-reserve-mib" ? &o.second_gpu_reserve_mib
                                      : a == "--second-gpu-prefetch-mb" ? &o.second_gpu_prefetch_mb
                                      : a == "--second-gpu-sleep-us" ? &o.second_gpu_sleep_us : nullptr;
            if (list != nullptr) {
                if (!number_list(next(a.c_str()), *list)) {
                    std::fprintf(stderr, "lamina: %s takes a number or a comma-separated list\n", a.c_str());
                    return 2;
                }
                continue;
            }
        }
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--tokens") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { std::fprintf(stderr, "%s\n", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { std::fprintf(stderr, "supply one token input only\n"); return 2; }
            std::ifstream input(next("--tokens-file"));
            if (!input) { std::fprintf(stderr, "cannot open token file\n"); return 2; }
            std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
            if (input.bad()) { std::fprintf(stderr, "cannot read token file\n"); return 2; }
            std::string error;
            if (text.find('\0') != std::string::npos || !parse_i64_list(text.c_str(), o.tokens, error)) {
                std::fprintf(stderr, "malformed token file: %s\n", error.c_str()); return 2;
            }
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
        else if (a == "--max-context") o.max_context = std::atoll(next("--max-context"));
        else if (a == "--dump-routing") o.dump_routing = next("--dump-routing");
        else if (a == "--ple-gguf") o.ple_gguf = next("--ple-gguf");
        else if (a == "--ple-io") o.ple_io = next("--ple-io");
        else if (a == "--kv") o.kv = next("--kv");
        else if (a == "--disable-hit") o.disable_hit = true;
        else if (a == "--expert-math") o.expert_math = next("--expert-math");
        else if (a == "--native") o.native_preset = next("--native");
        else if (a == "--pool-workers") o.pool_workers = std::atoi(next("--pool-workers"));
        else if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--vram-reserve-mib") o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib"));
        else if (a == "--batch" || a == "--slots") {
            o.batch = std::atoi(next("--batch"));
            if (o.batch < 1 || o.batch > 4) { std::fprintf(stderr, "lamina: --batch must be in 1..4\n"); return 2; }
        }
        else if (a == "--prefill") {   // auto: 16K-token chunks, halved until their buffers fit the lendable slots
            o.prefill_given = true;
            const std::string v = next("--prefill");
            o.prefill_chunk = v == "auto" ? 16384 : std::atoll(v.c_str());
        }
        else if (a == "--batch-mtp") {} // compatibility: --spec >=2 and --mtp enable up to spec-1 drafts per slot
        else if (a == "--no-prefill-borrow") o.no_prefill_borrow = true;
        else if (a == "--no-prompt-offload") o.no_prompt_offload = true;
        else if (a == "--spec") o.spec = std::atoi(next("--spec"));
        else if (a == "--spec-follow") o.spec_follow = next("--spec-follow");
        else if (a == "--temperature") o.temperature = std::atof(next("--temperature"));
        else if (a == "--top-p") o.top_p = std::atof(next("--top-p"));
        else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
        else if (a == "--min-p") o.min_p = std::atof(next("--min-p"));
        else if (a == "--seed") o.seed = std::strtoull(next("--seed"), nullptr, 10);
        else if (a == "--mtp") o.mtp = next("--mtp");
        else if (a == "--mtp-window") o.mtp_window = std::atoll(next("--mtp-window"));
        else if (a == "--main-gpu") o.main_gpu_name = next("--main-gpu");
        else if (a == "--second-gpu-min-mb") o.second_gpu_min_mb = std::atof(next("--second-gpu-min-mb"));
        else if (a == "--no-second-gpu-adapt") o.no_second_gpu_adapt = true;
        else if (a == "--deterministic-adapt") o.deterministic_adapt = true;
        else if (a == "--vram-pin-gib") o.vram_pin_gib = std::atof(next("--vram-pin-gib"));
        else if (a == "--second-gpu-pin-gib") o.second_gpu_pin_gib = std::atof(next("--second-gpu-pin-gib"));
        else if (a == "--kv-grow") { o.kv_grow = true; o.no_kv_grow = false; }
        else if (a == "--no-kv-grow") { o.kv_grow = false; o.no_kv_grow = true; }
        else if (a == "--head-split") o.head_split = std::atof(next("--head-split"));
        else if (a == "--pcie-frac") o.pcie_frac = std::atof(next("--pcie-frac"));
        else if (a == "--adapt-every") o.adapt_every = std::atoi(next("--adapt-every"));
        else if (a == "--spec-min-p") o.spec_min_p = std::atof(next("--spec-min-p"));
        else if (a == "--spec-lookup") o.spec_lookup = std::max(0, std::atoi(next("--spec-lookup")));
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--spec-split") o.spec_split = true;
        else if (a == "--window-profile") o.window_profile = true;
        else if (a == "--prefill-profile") o.prefill_profile = true;
        else if (a == "--window-hashes") o.window_hashes = next("--window-hashes");
        else if (a == "--window-logits") o.window_logits = next("--window-logits");
        else if (a == "--pcie-mode") o.pcie_mode = next("--pcie-mode");
        else if (a == "--serve") o.serve = true;
        else if (a == "--vision") o.vision = true;
        else if (a == "--prompt-cache") o.prompt_cache = std::max(0, std::atoi(next("--prompt-cache")));
        else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max<int64_t>(1, std::atoll(next("--prompt-cache-every")));
        else if (a == "--conversation-cache-mib") o.conversation_cache_mib = std::max<int64_t>(0, std::atoll(next("--conversation-cache-mib")));
        else if (a == "--conversation-cache-slots") o.conversation_cache_slots = std::max(0, std::atoi(next("--conversation-cache-slots")));
        else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = std::max<int64_t>(0, std::atoll(next("--conversation-cache-min-tokens")));
        else if (a == "--ram-reserve-mib") o.ram_reserve_mib = std::max<int64_t>(0, std::atoll(next("--ram-reserve-mib")));
        else if (a == "--feed-max") o.feed_max = std::max<int64_t>(0, std::atoll(next("--feed-max")));
        else if (a == "--tail-role-token") o.tail_role_token = std::atoll(next("--tail-role-token"));
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { std::fprintf(stderr, "--eos-ids: %s\n", e.c_str()); return 2; }
            o.stop_eos = true;
        }
        else if (a == "--adapt-swaps") o.adapt_swaps = std::atoi(next("--adapt-swaps"));
        else if (a == "--adapt-decay") {
            o.adapt_decay = (float) std::atof(next("--adapt-decay"));
            // at 1 or more the usage counts grow without end and the swap gains turn NaN (upstream PR #591)
            if (!(o.adapt_decay > 0.0f && o.adapt_decay < 1.0f)) {
                std::fprintf(stderr, "--adapt-decay must be between 0 and 1 (exclusive)\n");
                return 2;
            }
        }
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--stats") o.stats = true;
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (!have_tokens && o.serve) {   // plan v0.3 P8: requests bring their own tokens
        o.tokens = {248045};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        std::fprintf(stderr, "lamina: --tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)\n");
        usage();
        return 2;
    }

    if (o.ple_io != "direct" && o.ple_io != "mmap" && o.ple_io != "ram") {
        std::fprintf(stderr, "lamina: --ple-io must be direct, mmap or ram\n");
        return 2;
    }
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "k8v4" && o.kv != "q4_0") {
        std::fprintf(stderr, "lamina: --kv must be fp16, int8, k8v4 or q4_0\n");
        return 2;
    }
    if (o.expert_math != "fast" && o.expert_math != "exact") {
        std::fprintf(stderr, "lamina: --expert-math must be fast or exact\n");
        return 2;
    }
    // exact: a prompt's experts on the main GPU, whatever it holds (llama.cpp's MMQ kernels round them differently on
    // the second GPU, so a residency would show in the output)
    if (o.expert_math == "exact") o.no_prompt_offload = true;
    // every routed expert on the CPU: no tier may bring one back to a GPU
    if (o.disable_hit && (!o.tier_names.empty() || o.adapt_every > 0)) {
        std::fprintf(stderr, "lamina: --disable-hit: no second GPU, no adaptive tier\n");
        o.tier_names.clear();
        o.adapt_every = 0;
    }
    // before anything builds an expert layout or runs an expert: the GPU's kernels and the CPU pool's SwiGLU
    lamina::kernels::set_expert_math(o.expert_math == "exact" ? lamina::kernels::ExpertMath::Exact
                                                              : lamina::kernels::ExpertMath::Fast);
    lamina::kernels::cpu::set_native_exact_swiglu(o.expert_math == "exact");
    const int q5k_mins = lamina::kernels::cpu::ggml_q5_K_mins_rounding();
    lamina::kernels::set_exact_q5_K_fma(q5k_mins == 1);
    // every CUDA call from here on uses this device; the adaptive tier sets it on its own thread too
    const std::vector<lamina::core::GpuInfo> gpus = lamina::core::list_gpus();
    std::string gpu_why;
    o.main_gpu = lamina::core::find_gpu(gpus, o.main_gpu_name, gpu_why);
    if (o.main_gpu < 0 || cudaSetDevice(o.main_gpu) != cudaSuccess) {
        std::fprintf(stderr, "lamina: --main-gpu %s: %s\n", o.main_gpu_name.c_str(),
                     o.main_gpu < 0 ? gpu_why.c_str() : "cannot use it");
        return 2;
    }
    if (const std::string no = lamina::core::gpu_unusable(o.main_gpu); !no.empty()) {
        std::fprintf(stderr, "lamina: --main-gpu %s: GPU %d, %s: %s\n", o.main_gpu_name.c_str(), o.main_gpu,
                     gpus[(size_t) o.main_gpu].name.c_str(), no.c_str());
        return 2;
    }
    {
        const lamina::core::GpuInfo& gi = gpus[(size_t) o.main_gpu];
        std::fprintf(stderr, "lamina: main GPU %d, %s (%s, %s)\n", o.main_gpu, gi.name.c_str(),
                     gi.bus_id.c_str(), gi.uuid.c_str());
    }
    // the GPU tiers: the ones named, a name no visible GPU answers to (a card taken out, a failed driver) left out, or
    // with "auto" every other GPU, ordered by the probe below (and one this build's kernels do not run on left out
    // once its context is made)
    const bool tier_auto = o.tier_names.size() == 1 && o.tier_names[0] == "auto";
    for (const lamina::core::GpuInfo& gi : gpus)
        if (tier_auto && gi.ordinal != o.main_gpu) o.tier_gpus.push_back(gi.ordinal);
    if (tier_auto && o.tier_gpus.empty()) std::fprintf(stderr, "lamina: --second-gpu auto: no other GPU\n");
    for (size_t i = 0; i < o.tier_names.size() && !tier_auto; ++i) {
        const int d = lamina::core::find_gpu(gpus, o.tier_names[i], gpu_why);
        const bool twice = std::find(o.tier_gpus.begin(), o.tier_gpus.end(), d) != o.tier_gpus.end();
        const bool full = (int) o.tier_gpus.size() == lamina::core::kMaxGpuTiers;
        if (d < 0 || d == o.main_gpu || twice || full) {
            const std::string why = d < 0 ? gpu_why
                                    : d == o.main_gpu ? "it is the main GPU"
                                    : twice ? "it is named twice"
                                    : "the tiers are at most " + std::to_string(lamina::core::kMaxGpuTiers);
            std::fprintf(stderr, "lamina: --second-gpu %s left out: %s\n", o.tier_names[i].c_str(),
                         why.c_str());
            continue;
        }
        o.tier_gpus.push_back(d);
    }
    o.second_gpu = o.tier_gpus.empty() ? -1 : o.tier_gpus[0];
    if (!set_stack_limit(o.main_gpu, o.main_gpu)) {   // the second GPU's before its tier sizes itself
        std::fprintf(stderr, "lamina: cannot set the CUDA stack limit\n");
        return 2;
    }
    // the GPU tiers' contexts, each made on a thread of its own beside the loads: a first CUDA call took ~2 s here (the
    // head split's or the tier's, whichever came first), there asked whether this build's kernels run on each.  Joined
    // before either, and on any return.
    std::vector<std::string> tier_unusable(o.tier_gpus.size());
    struct JoinOnExit {
        std::vector<std::thread> t;
        void join() {
            for (std::thread& th : t)
                if (th.joinable()) th.join();
        }
        ~JoinOnExit() { join(); }
    } second_ctx;
    for (size_t i = 0; i < o.tier_gpus.size(); ++i)
        second_ctx.t.emplace_back([dev = o.tier_gpus[i], &no = tier_unusable[i]] {
            no = lamina::core::gpu_unusable(dev);
        });
    lamina::core::qsa_set_kv_format(o.kv == "int8"   ? lamina::core::KvFormat::Int8
                                    : o.kv == "k8v4" ? lamina::core::KvFormat::K8V4
                                    : o.kv == "q4_0" ? lamina::core::KvFormat::Q4
                                                     : lamina::core::KvFormat::F16);
    std::vector<std::string> native_shards;   // the --native model's GGUF shards
    if (o.native_preset.empty()) {
        std::fprintf(stderr, "lamina: --native MODEL.gguf is required\n");
        return 2;
    }
    {
        try {
            native_shards = lamina::gguf_split_paths(o.native_preset);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "lamina: --native: %s\n", e.what());
            return 2;
        }
        if (o.ple_gguf.empty()) o.ple_gguf = lamina::kernels::ple_table_shard(native_shards);
        if (o.ple_gguf.empty()) {
            std::fprintf(stderr, "lamina: no shard of the --native model holds per_layer_token_embd; "
                                 "name the file with --ple-gguf\n");
            return 2;
        }
    }
    // P7 audit: positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        std::fprintf(stderr, "lamina: --max-context must be below 2^31\n");
        return 2;
    }
    if (const int64_t cells = lamina::kernels::qsa_select_max_cells(lamina::kernels::qsa_real_shapes());
        o.max_context > cells) {
        std::fprintf(stderr, "lamina: --max-context %lld is past the QSA selection's %lld cells on this GPU\n",
                     (long long) o.max_context, (long long) cells);
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        std::fprintf(stderr, "lamina: positive --max-new and --max-context must fit the prompt and generation\n");
        return 2;
    }
    if (o.expert_cache < -1 || o.pool_workers < 0) {
        std::fprintf(stderr, "lamina: invalid --expert-cache or --pool-workers\n");
        return 2;
    }

    std::string err;
    // The pack, computed from --native's GGUF here (core::PackImage: the index and the expert table, dense.bin's bytes
    // made as the loader reads them; nothing on disk).
    lamina::core::PackImage pack_image;
    {
        const Clock::time_point t0 = Clock::now();
        if (!lamina::core::PackImage::build(o.native_preset, pack_image, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // the dequantized ones are rounded to the engine's form (UD-Q4_K_XL's Q8_0 projections; GSQ-RCO files have none)
        size_t converted = 0, dequantized = 0;
        for (const lamina::core::PackImage::Piece& p : pack_image.pieces()) {
            converted += p.conv != lamina::core::PackImage::Conv::Copy;
            dequantized += p.dequantized();
        }
        std::fprintf(stderr, "lamina: %s in %.0f ms: %zu float tensors (dense.bin %.0f MiB; %zu converted to the "
                             "engine's form, %zu of them dequantized), %zu served from the GGUF\n",
                     pack_image.where().c_str(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                     pack_image.pieces().size(), (double) pack_image.dense_bytes() / 1048576.0, converted, dequantized,
                     pack_image.served());
    }
    const std::string pack_name = pack_image.where();
    // Plan v0.3 P6: where the experts live.  The pack keeps every quantized tensor in its GGUF form (the dense
    // projections, head and embedding come from the model file), and its experts run in verify windows only (--spec).
    {
        const lamina::core::ModelGeometry g0;
        lamina::kernels::cpu::hadamard_set(pack_image.hadamard());
        if (pack_image.hadamard().any())
            std::fprintf(stderr, "lamina: Hadamard-folded experts, their inputs rotated per %d values\n", pack_image.hadamard().block);
        if (!lamina::kernels::cpu::expert_layout_load_text(pack_image.native_experts_text(), g0.n_layers, g0.n_expert,
                                                           err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
    }
    for (int64_t l = 0; l < lamina::kernels::cpu::expert_layout().n_layers; ++l) {
        const auto& f = lamina::kernels::cpu::expert_layout().fmt[(size_t) l];
        if (!lamina::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
            std::fprintf(stderr, "lamina: layer %lld's experts (GGML types %d / %d) have no GPU kernels\n",
                         (long long) l, f.gu_type, f.d_type);
            return 1;
        }
        // exact's kernels cover the K-quant files' formats: refuse others here rather than at the first hit
        if (lamina::kernels::expert_math() == lamina::kernels::ExpertMath::Exact &&
            (!lamina::kernels::native_expert_exact_supported(f.gu_type, f.d_type, f.gu_act, f.d_act) ||
             ((f.gu_type == 13 || f.d_type == 13) && q5k_mins < 0))) {
            std::fprintf(stderr, "lamina: --expert-math exact has no bit-exact GPU kernels for layer "
                                 "%lld's experts (GGML types %d / %d, activations %d / %d; Q5_K needs this build's "
                                 "ggml rounding known); use --expert-math fast\n",
                         (long long) l, f.gu_type, f.d_type, f.gu_act, f.d_act);
            return 2;
        }
    }
    if (o.batch > 0 && (!o.serve || o.prompt_split > 0 || !o.dump_draft_data.empty() || o.spec_lookup > 0)) {
        std::fprintf(stderr, "lamina: --batch needs --serve and does not combine with --prompt-split, --spec-lookup or draft dumps\n");
        return 2;
    }
    if (o.batch > 0 && !o.prefill_given) o.prefill_chunk = 512;
    // the PCIe share of the missed experts (the paper, finding on PCIe)
    if (o.pcie_frac < 0.0) o.pcie_frac = 0.55;
#if LAMINA_X86
    if (!lamina::kernels::cpu::cpu_avx512_ok())
        std::fprintf(stderr, "lamina: this CPU has no AVX-512: the expert kernels run on AVX2\n");
#endif
    lamina::core::NativeEmbed native_embed;
    {
        if (o.spec < 1 || (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            std::fprintf(stderr, "lamina: the engine needs --spec T (T >= 1) and --prefill CHUNK\n");
            return 2;
        }
        const lamina::core::ModelGeometry g0;
        if (!native_embed.load(native_shards, g0.n_embd, 248320, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        lamina::core::set_native_embed(&native_embed);
        std::fprintf(stderr, "lamina: %s: the experts' largest blob %.2f MB, token embedding type %d in mapped "
                             "host memory (%.0f MiB)\n",
                     pack_name.c_str(), (double) lamina::kernels::cpu::expert_layout().max_blob / 1e6,
                     native_embed.type(), (double) native_embed.bytes() / 1048576.0);
    }
    // the tensors served in their GGUF form are not loaded from the pack
    std::set<std::string> skip;
    {
        if (!lamina::core::NativeDense::served_names(native_shards, true, skip, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        skip.insert("output.weight");
        lamina::prefill::set_hc_q8(o.hc_q8);
        if (o.hc_q8 && !lamina::core::HcQ8::names(native_shards, skip, err)) {   // their 8-bit planes instead
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        skip.insert("token_embd.weight");
    }
    uint64_t pool_bytes = 0;
    const std::set<std::string>* skipped = skip.empty() ? nullptr : &skip;
    if (!lamina::core::WeightTable::pool_bytes(pack_image, pool_bytes, err, skipped)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    void* arena = nullptr;
    if (cudaMalloc(&arena, pool_bytes) != cudaSuccess) {
        std::fprintf(stderr, "lamina: cudaMalloc(%llu) for the weight arena failed\n",
                     (unsigned long long) pool_bytes);
        return 1;
    }
    at_exit.undo.push_back([arena] { cudaFree(arena); });
    lamina::core::WeightTable wt;
    if (!wt.load(pack_image, arena, pool_bytes, err, skipped)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "lamina: %llu MiB of weights loaded from %s (%zu canonical tensors skipped: "
                         "served natively)\n",
                 (unsigned long long) (pool_bytes >> 20), pack_name.c_str(), skip.size());

    lamina::core::NativeDense native_dense;
    {
        if (!native_dense.load(native_shards, wt, err, true)) {
            std::fprintf(stderr, "lamina: native dense projections: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "lamina: %zu native projection matrices, %.2f MiB of weights\n",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0));
    }

    lamina::core::HcQ8 hc_q8;
    if (o.hc_q8) {
        if (!hc_q8.load(native_shards, wt, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "lamina: %zu hyper-connection matrices in 8 bits (%zu as the GGUF stores them), "
                             "%.2f MiB\n", hc_q8.matrices(), hc_q8.stored_q8_0(), (double) hc_q8.bytes() / 1048576.0);
    }

    // a control vector: layer weights the verify windows and the prompt path apply (and a prompt split copies)
    lamina::core::ControlVector cvec;
    if (!o.cvec.files.empty()) {
        if (!cvec.load(o.cvec, lamina::core::ModelGeometry{}, wt, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 2;
        }
        const lamina::core::ControlVectorTables& t = cvec.tables();
        for (const std::string& w : t.warnings) std::fprintf(stderr, "lamina: control vector: %s\n", w.c_str());
        std::string files;
        for (const auto& f : o.cvec.files) files += (files.empty() ? "" : ", ") + f.path + " x " + std::to_string(f.scale);
        std::fprintf(stderr, "lamina: control vector (%s%s), layers %lld..%lld (%zu steered): %s\n",
                     o.cvec.project ? "project" : "add",
                     o.cvec.single >= 0 ? (", the direction of layer " + std::to_string(o.cvec.single)).c_str() : "",
                     (long long) t.first, (long long) t.last, t.layers.size(), files.c_str());
    }

    // the native GR write and shared expert (the parity tests switch them off to compare)
    lamina::kernels::gr_set_native_mmvf(true);
    lamina::kernels::shared_expert_set_native_bf16(true);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (lamina/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    // --prompt-split's later stages run rope kernels on their GPUs: a copy of the table on each (setup_prompt_path)
    std::vector<std::pair<int32_t*, int>> mrope_copies;   // (the copy, its GPU)
    // the host table to each GPU's copy, landed when it returns: a pageable copy may return before its DMA lands, and
    // the rope kernels read the table from non-blocking streams
    auto mrope_upload = [&]() -> bool {
        const size_t bytes = mrope_host.size() * sizeof(int32_t);
        bool ok = cudaMemcpy(d_mrope, mrope_host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaDeviceSynchronize() == cudaSuccess;
        int cur = 0;
        cudaGetDevice(&cur);
        for (const auto& [t, dev] : mrope_copies) {
            if (!ok) break;
            cudaSetDevice(dev);
            ok = cudaMemcpy(t, mrope_host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaDeviceSynchronize() == cudaSuccess;
        }
        cudaSetDevice(cur);
        return ok;
    };
    if (o.vision) {
        const int64_t cells = o.max_context + 64;
        mrope_host.resize((size_t) cells * 3);
        for (int64_t c = 0; c < cells; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) c;
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "lamina: cannot allocate the image position table\n");
            return 1;
        }
        at_exit.undo.push_back([d_mrope, dev = o.main_gpu] {
            cudaSetDevice(dev);
            lamina::kernels::mrope_table_set(nullptr);
            cudaFree(d_mrope);
        });
        if (cudaMemcpy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            std::fprintf(stderr, "lamina: cannot allocate the image position table\n");
            return 1;
        }
        lamina::kernels::mrope_table_set(d_mrope);
    }
    const lamina::core::ModelGeometry g;
    const int64_t K = 10;
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        std::fprintf(stderr, "lamina: --max-context %lld cannot hold %zu prompt + %lld new tokens\n",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    // ---- the elastic K/V (--kv-grow): set before the session and the drafter are sized.  With --serve (the CLI path
    // does not grow), a profiled cache that can give slots up, and every expert in RAM for the CPU to compute the ones
    // it gives up.  The ranges are the main GPU's alone: nothing here reads another card's memory directly (the
    // second GPU's tier gets its rows through the host), so --second-gpu keeps it.  --batch only with
    // LAMINA_BATCH_KV_GROW=1: each slot's pools then grow and shrink on their own (the batch block below).
    {
        const char* ev = std::getenv("LAMINA_KV_GROW");
        const bool asked = !o.no_kv_grow && (ev != nullptr && ev[0] != '\0' ? ev[0] != '0' : o.kv_grow);
        const char* bv = std::getenv("LAMINA_BATCH_KV_GROW");
        const bool batch_ok = o.batch == 0 || (bv != nullptr && bv[0] != '\0' && bv[0] != '0');
        const bool on = asked && batch_ok && o.serve && !o.expert_profile.empty() && o.expert_cache != 0 && !o.disable_hit &&
                        lamina::core::vmm_available();
        if (asked && !on)
            std::fprintf(stderr, "lamina: --kv-grow is off here: it needs --serve, --expert-profile, an expert "
                                 "cache with GPU hits (not --disable-hit), CUDA virtual memory and, with --batch, "
                                 "LAMINA_BATCH_KV_GROW=1\n");
        const char* iv = std::getenv("LAMINA_KV_GROW_INIT");
        lamina::core::qsa_set_kv_elastic(on, iv != nullptr && std::atoll(iv) > 0 ? std::atoll(iv) : 16384);
        lamina::core::ExpertCache::set_vmm(on);
    }
    // ---- the K/V tiers (LAMINA_KV_NEAR_CELLS=N; docs/KV_TIERS.md): every state longer than N cells keeps
    // its K/V pages [0, N) in VRAM and the rest in pinned host memory (NUMA node LAMINA_KV_FAR_NODE, default 0, the
    // main GPU's), mapped once before READY.  Fixed memory, the same values; cells past N cost PCIe reads.  Not with
    // the elastic K/V.  Unset: off, nothing changes.
    if (const char* nv = std::getenv("LAMINA_KV_NEAR_CELLS"); nv != nullptr && nv[0] != '\0' && std::atoll(nv) > 0) {
        const char* fv = std::getenv("LAMINA_KV_FAR_NODE");
        const int node = fv != nullptr && fv[0] != '\0' ? std::atoi(fv) : 0;
        if (lamina::core::qsa_kv_elastic()) {
            std::fprintf(stderr, "lamina: LAMINA_KV_NEAR_CELLS refused: not with the elastic K/V (--kv-grow)\n");
            return 2;
        }
        if (!lamina::core::vmm_available()) {
            std::fprintf(stderr, "lamina: LAMINA_KV_NEAR_CELLS refused: CUDA virtual memory is not available\n");
            return 2;
        }
        const char* dv = std::getenv("LAMINA_KV_TIER_DRAFT");
        const bool draft = dv != nullptr && std::string(dv) == "1";
        lamina::core::qsa_set_kv_tiers(std::atoll(nv), node, draft);
        std::fprintf(stderr, "lamina: K/V tiers on: cells below %lld in VRAM, the rest in host memory on node %d; "
                     "the drafter's K/V %s\n", (long long) std::atoll(nv), node, draft ? "tiered too" : "in VRAM");
    }
    // ---- the K/V far stage (LAMINA_KV_FAR_STAGE=1; docs/KV_TIERS.md): with the K/V tiers, the
    // prompt path runs each QSA layer of a chunk that reaches past the near tier on a VRAM copy of that layer's K/V (one
    // layer's arrays, a chunk-long prompt buffer: lent by the expert cache with the others while a prompt runs), so the
    // host tier crosses PCIe in two bulk copies a layer and chunk instead of once per query that selects a cell.  The same
    // kernels over the same bytes.  Only with the tiers; not with --prompt-split.  Unset: off, nothing changes.
    if (const char* fs = std::getenv("LAMINA_KV_FAR_STAGE"); fs != nullptr && fs[0] != '\0' && std::string(fs) != "0") {
        if (std::string(fs) != "1") {
            std::fprintf(stderr, "lamina: LAMINA_KV_FAR_STAGE=%s refused: 1 or unset\n", fs);
            return 2;
        }
        if (lamina::core::qsa_kv_tier_near() <= 0) {
            std::fprintf(stderr, "lamina: LAMINA_KV_FAR_STAGE refused: it stages the host tier of LAMINA_KV_NEAR_CELLS, "
                                 "which is off\n");
            return 2;
        }
        if (o.prompt_split > 0) {
            std::fprintf(stderr, "lamina: LAMINA_KV_FAR_STAGE refused: not with --prompt-split\n");
            return 2;
        }
        lamina::prefill::set_kv_far_stage(true);
        std::fprintf(stderr, "lamina: K/V far stage on: a prompt chunk past cell %lld reads and writes each QSA layer's "
                     "K/V in a %.1f MiB VRAM copy of that layer\n", (long long) lamina::core::qsa_kv_tier_near(),
                     (double) lamina::core::qsa_kv_cell_bytes(g, lamina::core::qsa_kv_format()) *
                         (double) ((o.max_context + 3) / 4 * 4) / 1048576.0);
    }
    // ---- bounded K/V zeroing (LAMINA_KV_ZERO_BOUNDED=1; docs/KV_TIERS.md): a batch slot's reset
    // zeroes each tiered QSA state's host-tier K/V only below the cells written since the last reset (the session's
    // kv_dirty, raised by the prompt path and the verify windows before they write); the VRAM tier, the indexer and the
    // rest of the session whole, as before.  The same bytes.  Only with the tiers; the --batch slot reset only.
    bool kv_zero_bounded = false;
    if (const char* zb = std::getenv("LAMINA_KV_ZERO_BOUNDED"); zb != nullptr && zb[0] != '\0' && std::string(zb) != "0") {
        if (std::string(zb) != "1") {
            std::fprintf(stderr, "lamina: LAMINA_KV_ZERO_BOUNDED=%s refused: 1 or unset\n", zb);
            return 2;
        }
        if (lamina::core::qsa_kv_tier_near() <= 0) {
            std::fprintf(stderr, "lamina: LAMINA_KV_ZERO_BOUNDED refused: it bounds the host tier of "
                                 "LAMINA_KV_NEAR_CELLS, which is off\n");
            return 2;
        }
        kv_zero_bounded = o.batch > 0;
        std::fprintf(stderr, "lamina: bounded K/V zeroing %s: a slot reset zeroes the host tier only below the cells "
                     "written since the last one\n", kv_zero_bounded ? "on" : "ignored (only the --batch slot reset uses it)");
    }

    void* sbuf = nullptr;
    if (cudaMalloc(&sbuf, lamina::core::session_bytes(g, o.max_context)) != cudaSuccess) {
        std::fprintf(stderr, "lamina: session state allocation failed\n");
        return 1;
    }
    at_exit.undo.push_back([sbuf] { cudaFree(sbuf); });
    at_exit.undo.push_back([] { lamina::core::qsa_kv_elastic_release(); });   // the session's and the drafter's
    // ---- the rope scaling, validated as a whole, then the process constant: session_init builds the rope table from
    // it and the captured graphs bake the rotation kernels' arguments
    {
        using RST = lamina::kernels::RopeScalingType;
        lamina::kernels::RopeScaling rope_cfg;
        if (o.rope_scaling == "none") rope_cfg.type = RST::None;
        else if (o.rope_scaling == "linear") rope_cfg.type = RST::Linear;
        else if (o.rope_scaling == "yarn") rope_cfg.type = RST::YaRN;
        else if (!o.rope_scaling.empty()) {
            std::fprintf(stderr, "lamina: --rope-scaling must be none, linear or yarn (got '%s')\n",
                         o.rope_scaling.c_str());
            return 2;
        }
        for (const double v : {o.rope_scale, o.rope_freq_base, o.rope_freq_scale, o.yarn_orig_ctx, o.yarn_ext_factor,
                               o.yarn_attn_factor, o.yarn_beta_fast, o.yarn_beta_slow})
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "lamina: a rope scaling knob is not a finite number (%g)\n", v);
                return 2;
            }
        if (o.rope_scale != 0 && o.rope_scale < 1.0) {
            std::fprintf(stderr, "lamina: --rope-scale %g must be >= 1 (it extends the context)\n",
                         o.rope_scale);
            return 2;
        }
        if (o.rope_freq_base != 0 && o.rope_freq_base <= 1.0) {
            std::fprintf(stderr, "lamina: --rope-freq-base must be a base above 1 (0 = 1e7)\n");
            return 2;
        }
        if (o.rope_freq_scale < 0 || o.yarn_orig_ctx < 0 || o.yarn_ext_factor < -1.0 || o.yarn_attn_factor <= 0 ||
            o.yarn_beta_fast <= 0 || o.yarn_beta_slow <= 0) {
            std::fprintf(stderr, "lamina: invalid rope scaling knob (see usage)\n");
            return 2;
        }
        if (o.rope_scale > 0) rope_cfg.factor = o.rope_scale;
        if (o.rope_freq_base > 0) rope_cfg.freq_base = o.rope_freq_base;
        if (o.yarn_orig_ctx > 0) rope_cfg.orig_ctx = o.yarn_orig_ctx;
        rope_cfg.freq_scale_in = o.rope_freq_scale;
        rope_cfg.ext_factor = o.yarn_ext_factor >= 0 ? o.yarn_ext_factor : (rope_cfg.type == RST::YaRN ? 1.0 : 0.0);
        rope_cfg.attn_factor = o.yarn_attn_factor;
        rope_cfg.beta_fast = o.yarn_beta_fast;
        rope_cfg.beta_slow = o.yarn_beta_slow;
        if (const char* why = lamina::kernels::rope_scaling_invalid(rope_cfg)) {
            std::fprintf(stderr, "lamina: invalid rope scaling configuration: %s (factor %g, base %g, "
                                 "original context %g)\n", why, rope_cfg.factor, rope_cfg.freq_base, rope_cfg.orig_ctx);
            return 2;
        }
        if (rope_cfg.type != RST::None) {
            const char* tn = rope_cfg.type == RST::YaRN ? "yarn" : "linear";
            std::fprintf(stderr, "lamina: rope scaling %s, factor %.6g (freq_scale %.6g, mscale %.6f), "
                                 "--max-context %lld against a trained context of %.0f\n", tn, rope_cfg.factor,
                         rope_cfg.freq_scale(), rope_cfg.mscale(), (long long) o.max_context, rope_cfg.orig_ctx);
        } else if (o.rope_scale > 1.0 || o.rope_freq_scale > 0 || o.yarn_ext_factor > 0) {
            std::fprintf(stderr, "lamina: note: --rope-scaling none, so the scaling knobs have no effect\n");
        }
        lamina::kernels::rope_scaling_set(rope_cfg);
    }
    lamina::core::SessionState ss;
    struct SessionFree {   // what session_init takes outside sbuf, after everything below that uses it
        lamina::core::SessionState& s;
        const lamina::core::ModelGeometry& g;
        ~SessionFree() { lamina::core::session_free(s, g); }
    } ss_free{ss, g};
    // the engine's own non-blocking stream: on WDDM the legacy default stream costs ~8x a launch
    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "lamina: cannot create the main stream\n");
        return 1;
    }
    at_exit.undo.push_back([main_stream] { cudaStreamDestroy(main_stream); });
    void* const main_cs = (void*) main_stream;
    if (lamina::core::session_init(g, o.max_context, K, sbuf, ss) == 0) {
        std::fprintf(stderr, "lamina: session_init failed\n");
        return 1;
    }
    // a run starts from a zeroed state (#167): a native pack's prompt goes through the batched path and verify
    // windows, which zero nothing, and the cudaMalloc'd state holds whatever the allocator last held
    lamina::core::session_zero(ss, g, nullptr, main_cs);
    if (cudaStreamSynchronize(main_stream) != cudaSuccess) {
        std::fprintf(stderr, "lamina: zeroing the session state failed\n");
        return 1;
    }



    // ================================ THE PLE ================================
    //
    // **ITS ABSENCE IS WHY GATE C1 FAILED** (LEDGER L123): layer 1 carries six `blk.1.ple_*` tensors, the whole
    // module was built and parity-tested, and nothing called it.  Everything below is construction - the table
    // is a mapping of the ORIGINAL second GGUF shard, the six weights are already loaded in the arena, and the
    // history is the session's.
    lamina::kernels::PleTable ple_table;
    {
        lamina::kernels::PleIoOptions pio;
        pio.mode = o.ple_io == "mmap" ? lamina::kernels::PleIo::Mmap
                 : o.ple_io == "ram"  ? lamina::kernels::PleIo::Ram
                                      : lamina::kernels::PleIo::Direct;
        if (!ple_table.open(o.ple_gguf, err, pio)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        const lamina::core::WeightRef* wk = wt.find("blk.1.ple_key.weight");
        const lamina::core::WeightRef* wv = wt.find("blk.1.ple_value.weight");
        const lamina::core::WeightRef* wnk = wt.find("blk.1.ple_norm_key.weight");
        const lamina::core::WeightRef* wnq = wt.find("blk.1.ple_norm_query.weight");
        const lamina::core::WeightRef* wnc = wt.find("blk.1.ple_norm_conv.weight");
        const lamina::core::WeightRef* wc = wt.find("blk.1.ple_conv1d.weight");
        if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
            std::fprintf(stderr, "lamina: the pack has no blk.1.ple_* tensors, so the PLE cannot be "
                                 "wired - and running without it is a DIFFERENT MODEL (LEDGER L123)\n");
            return 1;
        }
        if (!wk->quantized()) {
            // plan v0.3 P6: the IQ model files' BF16 key (the pack's extra.bin, raw BF16)
            ss.ple.w.key_bf16 = (const uint16_t*) wk->data;
        } else {
            // Q2_0 in the Q2_0 file, Q8_0 in UD-Q4_K_XL
            if (!wk->native_data || !lamina::kernels::native_mmvq_supported(wk->native_type) || !wk->native_q8_1) {
                std::fprintf(stderr, "lamina: native PLE key is absent or incompatible\n");
                return 1;
            }
            ss.ple.w.key_native_data = wk->native_data;
            ss.ple.w.key_native_type = wk->native_type;
            ss.ple.w.key_native_q8_1 = wk->native_q8_1;
        }
        ss.ple.w.value_bf16 = (const uint16_t*) wv->data;
        ss.ple.w.norm_key = (const float*) wnk->data;
        ss.ple.w.norm_query = (const float*) wnq->data;
        ss.ple.w.norm_conv = (const float*) wnc->data;
        ss.ple.w.conv1d_f16 = (const uint16_t*) wc->data;
        ss.ple.consts = lamina::kernels::ple_artifact_consts();
        ss.ple.table = &ple_table;
        ss.ple.hist = ss.ple_hist;
        if (!ss.ple.ready()) {
            std::fprintf(stderr, "lamina: the PLE run is not ready after construction\n");
            return 1;
        }
        std::fprintf(stderr, "lamina: PLE on, table %llu rows of %s\n",
                     (unsigned long long) ple_table.rows(), o.ple_gguf.c_str());
    }

    ss.mrope = d_mrope;
    struct BatchSession {
        lamina::core::SessionState s;
        const lamina::core::ModelGeometry& g;
        void* arena = nullptr;
        int32_t* positions = nullptr;
        explicit BatchSession(const lamina::core::ModelGeometry& g0) : g(g0) {}
        ~BatchSession() { lamina::core::session_free(s, g); if (arena) cudaFree(arena); if (positions) cudaFree(positions); }
    };
    std::vector<std::unique_ptr<BatchSession>> batch_owned;
    std::vector<lamina::core::SessionState*> batch_sessions{&ss};
    for (int b = 1; b < o.batch; ++b) {
        auto slot = std::make_unique<BatchSession>(g);
        if (cudaMalloc(&slot->arena, lamina::core::session_bytes(g, o.max_context, false)) != cudaSuccess ||
            lamina::core::session_init(g, o.max_context, K, slot->arena, slot->s, &ss) == 0) {
            std::fprintf(stderr, "lamina: cannot allocate all %d batch sessions at %lld cells; refusing before READY\n",
                         o.batch, (long long) o.max_context); return 1;
        }
        slot->s.ple = ss.ple; slot->s.ple.hist = slot->s.ple_hist;
        if (o.vision) {
            if (cudaMalloc((void**) &slot->positions, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                cudaMemcpy(slot->positions, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                std::fprintf(stderr, "lamina: cannot allocate every batch slot's vision positions\n"); return 1;
            }
            slot->s.mrope = slot->positions;
        }
        lamina::core::session_zero(slot->s, g, nullptr, main_cs);
        batch_sessions.push_back(&slot->s);
        batch_owned.push_back(std::move(slot));
    }
    if (cudaStreamSynchronize(main_stream) != cudaSuccess) { std::fprintf(stderr, "lamina: batch state initialization failed\n"); return 1; }

    // ---- the CPU expert pool
    //
    // R2.1: the experts are read from the model's GGUF into a resident arena (ArenaExpertSource): memory the engine
    // owns, which the OS has no cheaper reason to evict.  A mapping of the experts' file ran the pool 1.8x slower warm
    // and 3.7x cold: mapped file pages are the first the OS reclaims.
    // ---- --vram-pin-gib / --second-gpu-pin-gib: the profile's hottest experts live only in VRAM.  The main GPU's
    // go into its lowest slots, the second's into the second GPU's lowest, where nothing evicts them, lends them to
    // the prompt path or gives them to the K/V; a GPU computes them whenever they are routed, and the arena leaves
    // them out (each GiB pinned is a GiB of RAM).  The main GPU's are the profile's first, the second GPU's the ones
    // right after the main GPU's cache: each card holds the experts it holds without pins (the main one, the faster,
    // the hottest).  So with pins the arena loads once the main GPU's cache is sized, just before its fill.
    std::vector<std::pair<int32_t, int32_t>> pin1, pin2;
    std::vector<uint8_t> vram_only;   // per (layer, expert): 1 only in the main GPU's VRAM, 2 only in the second's
    const bool pinning = o.vram_pin_gib > 0 || o.second_gpu_pin_gib > 0;
    if (pinning) {
        const char* why = o.expert_profile.empty() ? "it needs --expert-profile (its first experts are the ones pinned)"
                        : o.disable_hit ? "--disable-hit computes every expert on the CPU, which has no copy of them"
                        : o.second_gpu_pin_gib > 0 && o.second_gpu < 0 ? "--second-gpu-pin-gib needs --second-gpu"
                        : o.second_gpu_pin_gib > 0 && o.no_prompt_offload
                            ? "--second-gpu-pin-gib needs the prompt path's share on the second GPU (no --no-prompt-offload)"
                        : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "lamina: --vram-pin-gib: %s\n", why);
            return 2;
        }
    }
    lamina::core::ArenaExpertSource arena_src;
    lamina::core::ExpertSource* srcp = nullptr;
    // The RAM the model takes against this PC's, before the arena takes it: the experts in it and, with --ple-io ram,
    // the PLE table (read in after them).  False when they cannot fit, said; a warning when they leave little.
    auto ram_fits = [&](uint64_t arena_bytes) {
        uint64_t need = arena_bytes;
        std::string what = "the model's experts";
        if (o.ple_io == "ram") {
            try {
                const lamina::GgufFile f(o.ple_gguf);
                if (const lamina::TensorInfo* t = f.find("per_layer_token_embd.weight")) {
                    need += lamina::tensor_payload_bytes(*t);
                    what += " and its PLE table";
                }
            } catch (const std::exception&) {   // the table's open has said what is wrong with the file
            }
        }
        const lamina::platform::RamFit ram = lamina::platform::ram_fit(need);
        if (ram.total > 0)
            std::fprintf(stderr, "lamina: RAM: %s take %.1f GiB, %.1f of this PC's %.1f GiB available\n", what.c_str(),
                         (double) need / 1073741824.0, (double) ram.available / 1073741824.0,
                         (double) ram.total / 1073741824.0);
        if (ram.too_much()) {
            std::fprintf(stderr, "lamina: %s\n",
                         ram.say(what, "a smaller quant of the model takes less, and --vram-pin-gib keeps experts in "
                                       "VRAM instead").c_str());
            return false;
        }
        if (ram.tight())
            lamina::program::serve_warn(o.serve, ram.say(what, "close other programs, or use a smaller quant of the "
                                                               "model"));
        return true;
    };
    auto load_experts = [&]() -> bool {
        arena_src.set_gguf(native_shards);
        const lamina::kernels::cpu::ExpertLayout& lay = lamina::kernels::cpu::expert_layout();
        uint64_t arena_bytes = lay.total;
        if (!vram_only.empty()) {
            // --prompt-split: the second stage streams the experts of its layers that its GPU lacks from this arena,
            // and the main GPU's pinned ones of those layers live nowhere else, so they stay here too (the first
            // stage's experts the main GPU lacks are the second GPU's, pinned there or streamed: as without the
            // split).  Before, a prompt of two chunks or more stopped at "the expert source has no blob".
            std::vector<uint8_t> left_out = vram_only;
            if (o.prompt_split > 0)
                for (int64_t l = (int64_t) o.prompt_split; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (uint8_t& v = left_out[(size_t) (l * g.n_expert + e)]; v == 1) v = 0;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (left_out[(size_t) (l * g.n_expert + e)] != 0) arena_bytes -= lay.blob_bytes(l);
            arena_src.set_vram_only(std::move(left_out));
        }
        if (!ram_fits(arena_bytes)) return false;
        arena_src.set_uncached(o.no_file_cache);
        if (!arena_src.open(g.n_layers, g.n_expert, /*threads=*/6, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return false;
        }
        std::fprintf(stderr, "lamina: expert arena: %s\n", arena_src.note().c_str());
        std::fprintf(stderr, "lamina: loaded %.2f GiB at %.2f GiB/s\n",
                     (double) (lamina::kernels::cpu::expert_layout().total - arena_src.vram_only_bytes()) /
                         (1024.0 * 1024 * 1024),
                     arena_src.load_gib_per_second());
        srcp = &arena_src;
        return true;
    };
    if (!pinning && !load_experts()) return 1;
    // The experts only in VRAM go from the model's files straight into their slots: (slot, layer, expert) each,
    // read by a few threads at once, each through a pinned block of its own.
    auto is_vram_only = [&](int64_t layer, int64_t expert) {
        return !vram_only.empty() && vram_only[(size_t) layer * (size_t) g.n_expert + (size_t) expert] != 0;
    };
    auto fill_from_model = [&](lamina::core::ExpertCache& cache, int device,
                               const std::vector<std::array<int32_t, 3>>& list, std::string& e) -> bool {
        if (list.empty()) return true;
        const auto& lay = lamina::kernels::cpu::expert_layout();
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        std::mutex mu;
        auto worker = [&]() {
            std::string we;
            uint8_t* buf = nullptr;
            if (cudaSetDevice(device) != cudaSuccess || cudaHostAlloc((void**) &buf, lay.max_blob, cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                we = "no pinned block to read the VRAM-only experts through";
            }
            for (size_t k; we.empty() && !bad && (k = next++) < list.size();) {
                const auto [slot, l, ex] = list[k];
                if (!arena_src.read_file_blob(l, ex, buf, we)) break;
                if (cudaMemcpy(cache.device_slot(slot), buf, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice) != cudaSuccess)
                    we = std::string("copying a VRAM-only expert: ") + cudaGetErrorString(cudaGetLastError());
            }
            if (buf != nullptr) cudaFreeHost(buf);
            if (!we.empty()) {
                std::lock_guard<std::mutex> lk(mu);
                if (!bad.exchange(true)) e = we;
            }
        };
        std::vector<std::thread> ts;
        for (int t = 0; t < 8; ++t) ts.emplace_back(worker);
        for (auto& t : ts) t.join();
        return !bad;
    };
    // a slot holding an expert only in VRAM read back and compared with the model's bytes
    auto verify_from_model = [&](lamina::core::ExpertCache& cache, int32_t slot, int64_t layer, int64_t expert,
                                 std::string& e) -> bool {
        std::vector<uint8_t> want(lamina::kernels::cpu::expert_layout().max_blob);
        const int64_t bytes = (int64_t) lamina::kernels::cpu::expert_layout().blob_bytes(layer);
        return arena_src.read_file_blob(layer, expert, want.data(), e) && cache.verify_slot(slot, want.data(), e, bytes);
    };
    // Plan v0.3 P6: the MTP draft layer, loaded before the VRAM expert tier is sized from what is left.
    lamina::core::MtpDrafter mtp;
    if (!o.mtp.empty()) {
        if (o.spec < 2) {
            std::fprintf(stderr, "lamina: --mtp is ignored without --spec T (T >= 2)\n");
            o.mtp.clear();
        }
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        if (!o.mtp.empty() && !mtp.load(o.mtp, g, ss, o.max_window(), err, o.mtp_window)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        mtp.set_max_drafts(o.spec - 1);
    }
    std::vector<std::unique_ptr<lamina::core::MtpDrafter>> batch_mtp_owned;
    std::vector<lamina::core::MtpDrafter*> batch_mtp{&mtp};
    // LAMINA_BATCH_MTP_SHARE=1: the other slots' drafters read slot 0's draft weights (dense and experts, read-only
    // once loaded) instead of a copy each: ~0.8 GB of VRAM per slot for the expert cache.  Each keeps its own K/V,
    // buffers, head copy and graphs; slot 0's drafter (`mtp`) outlives them.
    const char* share_env = std::getenv("LAMINA_BATCH_MTP_SHARE");
    const bool share_mtp = share_env != nullptr && share_env[0] != '\0' && share_env[0] != '0';
    for (int b = 1; b < o.batch; ++b) {
        auto draft = std::make_unique<lamina::core::MtpDrafter>();
        if (!o.mtp.empty() && !draft->load(o.mtp, g, *batch_sessions[(size_t) b], o.max_window(), err, o.mtp_window,
                                           share_mtp ? &mtp : nullptr)) {
            std::fprintf(stderr, "lamina: cannot allocate slot %d MTP state: %s\n", b, err.c_str()); return 1;
        }
        draft->set_max_drafts(1);
        batch_mtp.push_back(draft.get()); batch_mtp_owned.push_back(std::move(draft));
    }
    // the batch slots' elastic K/V grows per slot (their pools only); the rotary tables every slot shares are mapped
    // whole here, before the expert cache is sized (64 MiB at 262,144 cells)
    if (o.batch > 0 && lamina::core::qsa_kv_elastic() &&
        !lamina::core::qsa_kv_elastic_grow(o.max_context + 64, [] { return (lamina::core::VmmChunk) 0; },
                                          lamina::core::qsa_kv_elastic_rope_pools())) {
        std::fprintf(stderr, "lamina batch: the elastic rotary tables could not be mapped whole\n");
        return 1;
    }
    // a GPU tier this build's kernels do not run on is left out
    if (!o.tier_gpus.empty()) {
        second_ctx.join();
        std::vector<int> usable;
        for (size_t i = 0; i < o.tier_gpus.size(); ++i) {
            const int d = o.tier_gpus[i];
            if (tier_unusable[i].empty()) usable.push_back(d);
            else std::fprintf(stderr, "lamina: GPU %d, %s, left out: %s\n", d, gpus[(size_t) d].name.c_str(),
                              tier_unusable[i].c_str());
        }
        o.tier_gpus = usable;
        o.second_gpu = usable.empty() ? -1 : usable[0];
        if (o.second_gpu < 0 && o.second_gpu_pin_gib > 0) {
            std::fprintf(stderr, "lamina: --second-gpu-pin-gib needs a GPU tier, and none is left\n");
            return 2;
        }
    }
    // The GPU tiers' links measured, and whether the desktop uses each, while no load reads the RAM: "auto" puts the
    // fastest first (host-to-device rate x multiprocessors) and keeps the first kMaxGpuTiers; a reserve or a prefetch
    // budget not given comes from them.
    if (!o.tier_gpus.empty()) {
        second_ctx.join();
        const auto p0 = std::chrono::steady_clock::now();
        const std::vector<lamina::core::GpuProbe> probe = lamina::core::probe_gpus(o.tier_gpus, o.main_gpu);
        std::fprintf(stderr, "lamina: the GPU tiers' links probed in %.2f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count());
        std::vector<size_t> order;
        for (size_t i = 0; i < probe.size(); ++i) order.push_back(i);
        auto score = [&](size_t i) { return probe[i].h2d_gbps * gpus[(size_t) o.tier_gpus[i]].sms; };
        if (tier_auto)
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return score(a) > score(b); });
        std::vector<int> devs;
        std::vector<double> reserve, prefetch;
        for (const size_t i : order) {
            const int d = o.tier_gpus[i];
            if ((int) devs.size() == lamina::core::kMaxGpuTiers) {   // "auto" past the third: its context goes
                std::fprintf(stderr, "lamina: GPU %d, %s, left out: the tiers are at most %d\n", d,
                             gpus[(size_t) d].name.c_str(), lamina::core::kMaxGpuTiers);
                cudaSetDevice(d);
                cudaDeviceReset();
                continue;
            }
            devs.push_back(d);
            reserve.push_back(probe[i].display ? 2048.0 : 512.0);
            prefetch.push_back(probe[i].h2d_gbps >= 20.0 ? 12.0 : 0.0);
        }
        cudaSetDevice(o.main_gpu);
        o.tier_gpus = devs;
        o.second_gpu = devs[0];
        if (o.second_gpu_reserve_mib.empty()) o.second_gpu_reserve_mib = reserve;
        if (o.second_gpu_prefetch_mb.empty()) o.second_gpu_prefetch_mb = prefetch;
        for (size_t t = 0; t < devs.size(); ++t) {
            const lamina::core::GpuInfo& gi = gpus[(size_t) devs[t]];
            const lamina::core::GpuProbe& pr = probe[order[t]];
            std::fprintf(stderr, "lamina: GPU tier %zu: GPU %d, %s (%s, %s): %.1f GB/s from the host, %d "
                                 "multiprocessors, %s; reserve %.0f MiB, prefetch %.0f MiB\n", t + 1, gi.ordinal,
                         gi.name.c_str(), gi.bus_id.c_str(), gi.uuid.c_str(), pr.h2d_gbps, gi.sms,
                         !pr.display_known ? "its use unknown" : pr.display ? "a desktop" : "headless",
                         tier_value(o.second_gpu_reserve_mib, t), tier_value(o.second_gpu_prefetch_mb, t));
        }
    }
    // --ple-io ram: the table goes into RAM once the SSD has delivered the experts and the draft layer (with pinned
    // experts the arena loads later, before the cache's fill: the table follows it there)
    auto start_ple_ram = [&]() {
        if (ple_table.is_open() && !ple_table.start_ram_load(err))
            std::fprintf(stderr, "lamina: %s; its rows stay on the SSD\n", err.c_str());
    };
    if (!pinning) start_ple_ram();
    // where the host loop and the pool's workers run, moved off the processors that take interrupts as generation
    // goes (drive_window); with a second GPU, whose work raises most of them, the first core starts free.
    // LAMINA_POOL_NO_SPARE=1 gives that core to a worker: the moves (CorePlacement::tick) exist on Windows only, so
    // elsewhere the spare core never takes a thread, and where the GPUs' interrupts are steered off the process's
    // processors it idles through every layer.  The pool's outputs are the same bytes on any number of workers.
    const char* no_spare_env = std::getenv("LAMINA_POOL_NO_SPARE");
    const bool no_spare = no_spare_env != nullptr && std::strcmp(no_spare_env, "1") == 0;
    lamina::kernels::cpu::CorePlacement placement(/*spare_first=*/o.second_gpu >= 0 && !no_spare);
    lamina::kernels::cpu::ExpertPool pool(o.pool_workers, /*pin=*/true, /*host_works=*/true,
                                          placement.workers());
    const lamina::kernels::cpu::HostPin host_pin(placement.host());   // the core the workers leave it
    // LAMINA_ARENA_NUMA_SPLIT=1: the arena's node ranges (ArenaExpertSource::open bound them before loading) and each
    // thread's node go to the pool, whose fused layer then gives each thread its own node's experts first.  The pages'
    // actual nodes are sampled once: a refused or overflowed preference shows here rather than as a slow decode.
    if (srcp == &arena_src && !arena_src.numa_ranges().empty()) {
        namespace kc = lamina::kernels::cpu;
        std::vector<int> nodes;
        int per[2] = {0, 0};
        for (int i = 0; i < pool.workers(); ++i) {
            const int cpu = i < (int) placement.workers().size() ? placement.workers()[(size_t) i] : -1;
            nodes.push_back(kc::cpu_numa_node(cpu));
            if (nodes.back() == 0 || nodes.back() == 1) ++per[nodes.back()];
        }
        const int host_node = kc::cpu_numa_node(placement.host());
        int64_t sampled = 0, on_node = 0;
        for (const kc::BlobNodeRange& r : arena_src.numa_ranges())
            for (const uint8_t* p : {r.lo, r.lo + (r.hi - r.lo) / 2, r.hi - 4096}) {
                ++sampled;
                on_node += kc::numa_node_of(p) == r.node;
            }
        pool.set_numa(arena_src.numa_ranges(), std::move(nodes), host_node);
        std::fprintf(stderr, "lamina: NUMA split: %d pool workers on node 0, %d on node 1, the host thread on node %d; "
                             "%lld of %lld sampled arena pages on their node\n",
                     per[0], per[1], host_node, (long long) on_node, (long long) sampled);
    }
    std::fprintf(stderr, "lamina: session is up; locating the head\n");
    const lamina::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { std::fprintf(stderr, "lamina: output.weight is missing\n"); return 1; }
    const int64_t n_vocab = wo->ne1;
    lamina::core::NativeHead native_head;
    std::unique_ptr<lamina::core::SplitHead> split_head;
    {
        const std::vector<std::string>& head_shards = native_shards;
        if (!native_head.load(head_shards, g.n_embd, n_vocab, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "lamina: native head, type %d, %llu bytes\n", native_head.type(),
                     (unsigned long long) native_head.weight_bytes());
        // the head's last rows on the second GPU (split_head.hpp): each GPU streams its part after the last layer.
        // The drafter gathers its draft head's rows first; without one it needs the whole head here.
        if (o.second_gpu >= 0 && o.head_split > 0.0 && o.head_split < 1.0 && o.spec >= 2) {
            second_ctx.join();
            const int64_t split = (int64_t) ((1.0 - o.head_split) * (double) n_vocab) / 256 * 256;
            auto sh = std::make_unique<lamina::core::SplitHead>();
            std::string e2;
            // Every slot must gather its subset while the full native head is still resident.
            // Binding a later slot after keep_rows would reject IDs in the other GPU's half.
            const auto draft_heads_ready = [&] {
                if (o.mtp.empty()) return true;
                for (auto* draft : batch_mtp)
                    if (!draft->bind_head(&native_head, e2) || !draft->has_draft_head()) return false;
                return true;
            };
            const bool ok = draft_heads_ready() &&
                            sh->init(o.second_gpu, o.main_gpu, head_shards, g.n_embd, n_vocab, split, o.max_window(),
                                     e2) &&
                            native_head.keep_rows(split, e2);
            if (ok) {
                std::fprintf(stderr, "lamina: the head's rows %lld-%lld on the second GPU (%.0f MiB), the "
                                     "first %lld here\n", (long long) split, (long long) n_vocab,
                             (double) sh->bytes() / 1048576.0, (long long) split);
                split_head = std::move(sh);
            } else {
                std::fprintf(stderr, "lamina: the head stays on the main GPU: %s\n",
                             e2.empty() ? "the draft layer has no draft head of its own" : e2.c_str());
            }
        }
    }
    // ---- R4's slot storage.  Allocated AFTER the weights, the session and the head, so `cudaMemGetInfo` inside
    // `open` sees the memory this process actually has left rather than the card's idle figure - and refuses with
    // both numbers if the slots do not fit, instead of handing back a cache smaller than it was asked for.
    mem_mark("the weights, the session, the drafter and the head");
    lamina::core::ExpertCache xcache;
    std::vector<std::pair<int32_t, int32_t>> profile;
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!lamina::core::read_expert_profile(o.expert_profile, g.n_layers, g.n_expert, profile, pslots, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // The profile knows how many slots it was built for.  `--expert-cache 0` means "take the profile's";
        // an explicit smaller number is allowed and simply truncates the ranked list, which is the right
        // behaviour for asking "what would 2,000 slots give" without rebuilding the file.
        if (o.expert_cache == 0) o.expert_cache = (int) pslots;
        std::fprintf(stderr, "lamina: profile %s: %zu ranked pairs, built for %lld slots\n",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    const bool auto_cache = o.expert_cache < 0;
    if (o.expert_cache < 0) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        // Plan v0.3 P5: the batched prompt path's chunk buffers are allocated later, so they are reserved here -
        // under WDDM an over-subscribed allocation does not fail, it pages to system memory and crawls.
        // (with borrowing - the default with a profile - the prompt path lends cache slots instead)
        const bool borrow = !o.no_prefill_borrow && !o.expert_profile.empty();
        const int64_t prefill_mib = (o.prefill_chunk > 0 && !borrow)
            ? (int64_t) (lamina::prefill::Prefill::bytes_needed(g, ss, o.prefill_chunk,
                                                                o.second_gpu >= 0 && !o.no_prompt_offload) >> 20)
            : 0;
        const int64_t reserve = ((int64_t) o.vram_reserve_mib + prefill_mib) << 20;
        int64_t slots = ((int64_t) free_b - reserve) / (int64_t) lamina::kernels::cpu::expert_layout().max_blob;
        if (!profile.empty()) slots = std::min<int64_t>(slots, (int64_t) profile.size());
        o.expert_cache = (int) std::max<int64_t>(slots, 0);
        std::fprintf(stderr, "lamina: expert cache auto: %.2f GiB free, %d MiB reserved -> %d slots\n",
                     (double) free_b / 1073741824.0, o.vram_reserve_mib, o.expert_cache);
        if (o.expert_cache == 0)   // the verify window cannot run without it (#174)
            std::fprintf(stderr, "lamina: no VRAM is left for the expert cache: lower --max-context or close "
                                 "other programs that use the GPU\n");
    }
    // plan v0.3 P6: a native pack's blobs differ per layer, so with a profile its slots are sized per pair: the
    // same VRAM holds ~30% more IQ3_XXS experts than slots of the largest blob would
    std::vector<int64_t> sized_slots;
    if (o.expert_cache > 0 && !profile.empty()) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const auto& lay = lamina::kernels::cpu::expert_layout();
        const uint64_t budget = (uint64_t) o.expert_cache * lay.max_blob;   // what the uniform sizing granted
        uint64_t used = 0;
        size_t free_room = free_b > ((size_t) o.vram_reserve_mib << 20) ? free_b - ((size_t) o.vram_reserve_mib << 20) : 0;
        const uint64_t cap = std::min<uint64_t>(budget, (uint64_t) free_room);
        for (const auto& pr : profile) {
            const uint64_t b = (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first));
            if (used + b > cap) break;
            used += b;
            sized_slots.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        o.expert_cache = (int) sized_slots.size();
    }
    if (o.expert_cache > 0) {
        // With `--expert-cache auto` the reserve must still be free once the slots are WRITTEN: under WDDM an
        // allocation is not resident until it is touched, and the free figure read before it can be ~1 GB too
        // high.  A cache sized from it filled the card to 0 MiB, the driver then paged, and a request that needed a
        // page back while the verify graph spun on a host flag never finished.  So the slots are zeroed and the
        // free figure read again; while it is short of the reserve the cache is reopened smaller.
        int zero_reads = 0;
        for (int attempt = 0;; ++attempt) {
            const bool ok = sized_slots.empty()
                ? xcache.open(o.expert_cache, g.n_layers, g.n_expert, (int64_t) lamina::kernels::cpu::expert_layout().max_blob, err)
                : xcache.open_sized(sized_slots, g.n_layers, g.n_expert, err);
            if (!ok) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            if (!auto_cache || attempt >= 6) break;
            cudaMemset(xcache.device_slot(0), 0, (size_t) xcache.bytes());
            cudaDeviceSynchronize();
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const int64_t want = (int64_t) o.vram_reserve_mib << 20;
            if ((int64_t) free_b >= want - (64ll << 20)) break;
            // short by (want - free); a figure of 0 only says "at least": the first two such reads give back 1 GiB
            // each (under WDDM the free figure read before the allocation runs ~0.7 GiB high), later ones a quarter
            int64_t give = want - (int64_t) free_b + (64ll << 20);
            if (free_b < ((size_t) 16 << 20))
                give = std::max<int64_t>(give, ++zero_reads <= 2 ? 1ll << 30 : xcache.bytes() / 4);
            const int64_t keep_bytes = xcache.bytes() - give;
            std::fprintf(stderr, "lamina: only %lld MiB free once the slots are written (reserve %d MiB); "
                                 "shrinking the expert cache\n", (long long) (free_b >> 20), o.vram_reserve_mib);
            xcache.close();
            if (keep_bytes <= 0) { o.expert_cache = 0; sized_slots.clear(); break; }
            if (!sized_slots.empty()) {
                int64_t used = 0;
                size_t keep = 0;
                while (keep < sized_slots.size() &&
                       used + lamina::core::ExpertCache::slot_stride(sized_slots[keep]) <= keep_bytes)
                    used += lamina::core::ExpertCache::slot_stride(sized_slots[keep++]);
                sized_slots.resize(keep);
                o.expert_cache = (int) keep;
            } else {
                o.expert_cache = (int) (keep_bytes / (int64_t) lamina::kernels::cpu::expert_layout().max_blob);
            }
            if (o.expert_cache <= 0) { o.expert_cache = 0; sized_slots.clear(); break; }
        }
    }
    // the elastic K/V's VMM arena is the main GPU's cache alone: the second GPU's tier opens its own cache on its own
    // card (vmm.cpp's chunks belong to the device current at its first call, the main one)
    lamina::core::ExpertCache::set_vmm(false);
    if (o.expert_cache > 0) {
        std::fprintf(stderr, "lamina: expert cache %lld slots, %.2f GiB of VRAM; policy is\n",
                     (long long) xcache.slots(), xcache.gib());
        mem_mark("opening the expert cache");
        // fast: the GPU computes its experts from q8_1 activations, the CPU pool from ggml's, so a run with the cache
        // can part from a cache-off run at a near tie (rounding; the next-token distributions agree with llama.cpp's).
        // exact: the CPU's activation formats and operations, so it cannot (--disable-hit is the cache-off run).
        std::fprintf(stderr, "lamina: GPU expert math %s%s\n", o.expert_math.c_str(),
                     o.expert_math != "exact" ? " (llama.cpp q8_1; agrees with the CPU pool to rounding)"
                     : q5k_mins == 1          ? " (bit-identical to the CPU pool; ggml's Q5_K mins summed by FMA)"
                                              : " (bit-identical to the CPU pool; ggml's Q5_K mins: a product, then a sum)");
        if (profile.empty()) {
            std::fprintf(stderr, "                 compulsory-miss (fills with whatever the run routes first).\n");
        } else {
            std::fprintf(stderr, "                 PROFILE, ranked by routing frequency, no eviction.\n");
        }
    }
    // ---- R4.2e: fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    if (pinning) {
        const auto& lay = lamina::kernels::cpu::expert_layout();
        const size_t n_main = (size_t) std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        auto take = [&](size_t from, size_t to, double gib, std::vector<std::pair<int32_t, int32_t>>& out) {
            const uint64_t budget = (uint64_t) (gib * 1073741824.0);
            uint64_t used = 0;
            for (size_t i = from; i < to; ++i) {
                const uint64_t b = (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(profile[i].first));
                if (used + b > budget) break;
                used += b;
                out.push_back(profile[i]);
            }
            return used;
        };
        const uint64_t b1 = take(0, n_main, o.vram_pin_gib, pin1);
        const uint64_t b2 = take(n_main, profile.size(), o.second_gpu_pin_gib, pin2);
        vram_only.assign((size_t) (g.n_layers * g.n_expert), 0);
        for (const auto& pr : pin1) vram_only[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 1;
        for (const auto& pr : pin2) vram_only[(size_t) pr.first * (size_t) g.n_expert + (size_t) pr.second] = 2;
        std::fprintf(stderr, "lamina: %zu experts (%.2f GiB) live only in the main GPU's VRAM (its cache's "
                             "hottest, of %zu), %zu (%.2f GiB) only in the second GPU's; the RAM holds the others\n",
                     pin1.size(), (double) b1 / 1073741824.0, n_main, pin2.size(), (double) b2 / 1073741824.0);
        if (!load_experts()) return 1;
        start_ple_ram();
    }
    int64_t prefilled = 0;
    if (!profile.empty() && srcp != nullptr) {
        const int64_t want = std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        std::vector<std::array<int32_t, 3>> from_model;   // (slot, layer, expert): only in VRAM, read from the model
        for (int64_t i = 0; i < want; ++i) {
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == lamina::core::kNotResident) break;
            if (is_vram_only(profile[(size_t) i].first, profile[(size_t) i].second)) {
                from_model.push_back({slot, profile[(size_t) i].first, profile[(size_t) i].second});
                ++prefilled;
                continue;
            }
            const uint8_t* b = srcp->blob(profile[(size_t) i].first, profile[(size_t) i].second);
            if (b == nullptr || !xcache.fill_slot_blocking(slot, b, err,
                    (int64_t) lamina::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first))) {
                std::fprintf(stderr, "lamina: the profile fill failed at pair %lld: %s\n",
                             (long long) i, err.c_str());
                return 1;
            }
            ++prefilled;
        }
        if (!fill_from_model(xcache, o.main_gpu, from_model, err)) {
            std::fprintf(stderr, "lamina: the VRAM-only experts: %s\n", err.c_str());
            return 1;
        }
        cudaSetDevice(o.main_gpu);
        // the pinned experts are the cache's lowest slots, in order (the rest of the engine keeps away from them)
        for (size_t k = 0; k < pin1.size(); ++k)
            if (xcache.slot_of(pin1[k].first, pin1[k].second) != (int32_t) k) {
                std::fprintf(stderr, "lamina: the main GPU's cache holds %lld slots, fewer than the %zu experts "
                                     "--vram-pin-gib pins there: lower it\n", (long long) xcache.slots(), pin1.size());
                return 1;
            }
        // **AND ONE SLOT IS READ BACK AND COMPARED.**  A residency table that is right about indices and wrong
        // about bytes produces a plausible token, which is this project's most expensive failure mode; the
        // cache's own `verify_slot` is the check and it costs one 1.38 MB D2H at startup.
        const int32_t slot0 = xcache.slot_of(profile[0].first, profile[0].second);
        if (prefilled > 0 &&
            !(is_vram_only(profile[0].first, profile[0].second)
                  ? verify_from_model(xcache, slot0, profile[0].first, profile[0].second, err)
                  : xcache.verify_slot(slot0, srcp->blob(profile[0].first, profile[0].second), err,
                                       (int64_t) lamina::kernels::cpu::expert_layout().blob_bytes(profile[0].first)))) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        // and the last pinned one, the far end of the parallel reads
        if (pin1.size() > 1 && !verify_from_model(xcache, (int32_t) pin1.size() - 1, pin1.back().first,
                                                  pin1.back().second, err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        mem_mark("the profile fill");
        std::fprintf(stderr, "lamina: pre-filled %lld of %lld slots from the profile; slot 0 verified\n",
                     (long long) prefilled, (long long) want);
    }

    Drive drive;
    drive.d.pool = &pool;
    drive.placement = &placement;
    drive.d.src = srcp;
    drive.d.n_expert = g.n_expert;
    // ---- the routing trace (--dump-routing): every verify window row's routed experts (drive_pool_multi)
    std::FILE* routing = nullptr;
    if (!o.dump_routing.empty()) {
        routing = std::fopen(o.dump_routing.c_str(), "wb");
        if (routing == nullptr) {
            std::fprintf(stderr, "lamina: cannot write %s\n", o.dump_routing.c_str());
            return 1;
        }
        drive.routing = routing;
    }
    std::string on;
    for (int i = 0; i < pool.workers() && i < (int) placement.workers().size(); ++i)
        on += (i > 0 ? "," : "") + std::to_string(placement.workers()[(size_t) i]);
    std::fprintf(stderr, "lamina: %d pool workers on logical processors %s%s, the host thread on %d%s\n",
                 pool.workers(), on.c_str(), pool.waits_in_mwaitx() ? " (parked in MWAITX)" : "", placement.host(),
                 pool.host_works() ? " (draining too)" : "");
    if (pool.down_split() > 1)   // LAMINA_POOL_DOWN_SPLIT (pool.hpp set_down_split)
        std::fprintf(stderr, "lamina: LAMINA_POOL_DOWN_SPLIT=%d: the fused layer's down parts %d times finer than its "
                     "gate/up parts (the same rows and bytes)\n", pool.down_split(), pool.down_split());

    mem_mark("the expert cache");
    std::vector<int64_t> produced;
    double total_ms = 0;
    double prefill_ms = 0;   // positions 0 .. n_prompt-2: prompt tokens that only condition
    const Clock::time_point t_start = Clock::now();
    double ttft_ms = 0;
    const int64_t n_prompt = (int64_t) o.tokens.size();
    int64_t tok = o.tokens[0];   // the first verify window's token: the prompt's last, once the batched path read the rest

    // with a profile-filled cache the residency is static: the verify windows decide the hits on the device from
    // this table
    std::vector<int32_t> host_res;
    int32_t* d_res = nullptr;
    lamina::core::TokenHits thits;
    const bool graph_hits = o.expert_cache > 0 && !profile.empty();
    if (pinning && !graph_hits) {   // the residency table is their only path (checked with the options above)
        std::fprintf(stderr, "lamina: --vram-pin-gib: the experts only in VRAM need the GPU hit path\n");
        return 2;
    }
    if (graph_hits) {
        host_res.assign((size_t) (g.n_layers * g.n_expert), lamina::core::kNotResident);
        int64_t resident = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                // --disable-hit: the cache stays filled, the table holds none of it, so every expert goes to the CPU
                const int32_t slot = o.disable_hit ? lamina::core::kNotResident : xcache.slot_of(l, e);
                host_res[(size_t) (l * g.n_expert + e)] = slot;
                if (slot != lamina::core::kNotResident) ++resident;
            }
        if (cudaMalloc((void**) &d_res, host_res.size() * sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "lamina: the device residency table could not be staged\n");
            return 1;
        }
        at_exit.undo.push_back([d_res] { cudaFree(d_res); });
        if (res_put(d_res, host_res) != cudaSuccess) {
            std::fprintf(stderr, "lamina: the device residency table could not be staged\n");
            return 1;
        }
        thits.d_res = d_res;
        thits.n_expert = g.n_expert;
        thits.cache_base = (const uint8_t*) xcache.device_slot(0);
        thits.blob = (int64_t) lamina::kernels::cpu::expert_layout().max_blob;
        drive.d.host_res = host_res.data();
        std::fprintf(stderr, "lamina: the residency table: %lld resident experts, decided on the device%s\n",
                     (long long) resident, o.disable_hit ? " (--disable-hit)" : "");
    }
    // plan v0.3 P6: the VRAM tier follows the conversation in both decode loops (--serve and the speculative loop):
    // moves every --adapt-every rounds on the adapt thread, admitted once their copies have landed
    lamina::core::AdaptiveTier tier;
    const bool adaptive = !host_res.empty() && o.adapt_every > 0 && o.adapt_swaps > 0;
    if (adaptive && !tier.init(xcache, *srcp, host_res, g.n_layers, g.n_expert, o.adapt_swaps, err,
                               o.main_gpu, o.main_gpu, o.deterministic_adapt)) {
        std::fprintf(stderr, "lamina: %s\n", err.c_str());
        return 1;
    }
    tier.set_frozen((int64_t) pin1.size());
    // ---- GPUs as further expert tiers (--second-gpu A[,B,C]): each holds the profile's pairs no GPU before it holds,
    // then empty slots for every layer, which its own adaptive tier fills with the conversation's experts the tiers
    // before it have not.  A GPU without free VRAM (another process holds it) stays out; without any the engine runs on
    // the main GPU alone.
    struct TierSlot {
        lamina::core::SecondGpu gpu;
        std::vector<int32_t> res;   // its residency (n_layers x n_expert, slot or kNotResident)
        lamina::core::AdaptiveTier adapt;
    };
    std::array<TierSlot, lamina::core::kMaxGpuTiers> tiers;
    lamina::core::GpuClocks clocks;   // --second-gpu-clocks: the tiers' clocks held while the engine generates
    int n_tiers = 0;
    // the first (the "second GPU"): the prompt path's share, the head's rows, --prompt-split's second stage
    lamina::core::SecondGpu& gpu2 = tiers[0].gpu;
    std::vector<int32_t>& host_res2 = tiers[0].res;
    lamina::core::AdaptiveTier& tier2 = tiers[0].adapt;
    static const char* const kTierName[lamina::core::kMaxGpuTiers] = {"second", "third", "fourth"};
    second_ctx.join();
    if (!o.tier_gpus.empty() && (host_res.empty() || o.spec < 1)) {
        std::fprintf(stderr, "lamina: --second-gpu needs --expert-profile and --spec\n");
        return 2;
    }
    {
        const auto& lay = lamina::kernels::cpu::expert_layout();
        uint64_t min_blob = lay.max_blob;   // prefetch slots for the most of the smallest experts a budget holds
        for (int64_t l = 0; l < g.n_layers; ++l) min_blob = std::min<uint64_t>(min_blob, lay.blob_bytes(l));
        const int main_dev = o.main_gpu;
        for (size_t ti = 0; ti < o.tier_gpus.size(); ++ti) {
            const int dev = o.tier_gpus[ti];
            const int t = n_tiers;        // its place among the tiers that work
            const bool first = t == 0;    // the --second-gpu-pin-gib pins and the prompt path's own buffers are the first's
            TierSlot& ts = tiers[(size_t) t];
            lamina::core::SecondGpu& gp = ts.gpu;
            cudaDeviceProp prop{};
            cudaGetDeviceProperties(&prop, dev);
            const uint64_t pf_bytes = (uint64_t) (std::max(0.0, tier_value(o.second_gpu_prefetch_mb, ti)) * 1048576.0);
            const double gib = tier_value(o.second_gpu_gib, ti);
            const int reserve_mib = (int) tier_value(o.second_gpu_reserve_mib, ti);
            // its context made here (or by the head's rows): one made at startup took the RAM the pinned arena gets,
            // and the CPU pool read IQ3_S's experts 5-10% slower
            if (!set_stack_limit(dev, main_dev)) {
                std::fprintf(stderr, "lamina: cannot set GPU %d's CUDA stack limit\n", dev);
                return 2;
            }
            bool ok = gp.init(dev, main_dev, g.n_embd, g.n_ff, o.max_window(), ss.k, err) &&
                      gp.init_prefetch((int) std::min<uint64_t>(pf_bytes / min_blob, 64), lay.max_blob, err);
            std::vector<int64_t> sizes;
            std::vector<std::pair<int32_t, int32_t>> pre;
            std::vector<int32_t> empty;
            if (ok) {
                cudaSetDevice(dev);
                size_t free_b = 0, total_b = 0;
                cudaMemGetInfo(&free_b, &total_b);
                // the prompt path's buffers there borrow cache slots, else they are reserved here
                const bool offload_own = first && o.prefill_chunk > 0 && !o.no_prompt_offload && o.no_prefill_borrow;
                const uint64_t reserve = ((uint64_t) reserve_mib << 20) +
                    (offload_own ? lamina::prefill::ExpertRunner::bytes_needed(o.prefill_chunk, g.n_expert, true, true) : 0);
                const uint64_t budget = gib > 0 ? (uint64_t) (gib * 1073741824.0)
                                                : (free_b > reserve ? (uint64_t) free_b - reserve : 0);
                uint64_t used = 0;
                for (size_t i = (size_t) prefilled; i < profile.size(); ++i) {
                    const auto& pr = profile[i];
                    const size_t at = (size_t) (pr.first * g.n_expert + pr.second);
                    bool held = host_res[at] >= 0;   // the main GPU or a tier before it holds it
                    for (int j = 0; j < t && !held; ++j) held = tiers[(size_t) j].res[at] >= 0;
                    if (held) continue;
                    const uint64_t b = (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(pr.first));
                    if (used + b > budget) break;
                    used += b;
                    sizes.push_back((int64_t) lay.blob_bytes(pr.first));
                    pre.push_back(pr);
                }
                {   // the rest in empty slots (without the adaptive tier only the prompt path's loans use them)
                    uint64_t round = 0;
                    for (int64_t l = 0; l < g.n_layers; ++l)
                        round += (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l));
                    for (uint64_t q = (budget - used) / round; q > 0; --q)
                        for (int64_t l = 0; l < g.n_layers; ++l) {
                            sizes.push_back((int64_t) lay.blob_bytes(l));
                            empty.push_back((int32_t) l);
                        }
                }
                if (sizes.empty()) err = "no VRAM for experts (" + std::to_string(free_b >> 20) + " MiB free)";
                ok = !sizes.empty() && gp.cache().open_sized(sizes, g.n_layers, g.n_expert, err);
                // as on the main GPU, the reserve must still be free once the slots are written (WDDM makes memory
                // resident when it is first touched): short of it, the cache reopens without its last (empty) slots
                for (int attempt = 0; ok && gib <= 0 && attempt < 6; ++attempt) {
                    cudaMemset(gp.cache().device_slot(0), 0, (size_t) gp.cache().bytes());
                    cudaDeviceSynchronize();
                    cudaMemGetInfo(&free_b, &total_b);
                    if ((uint64_t) free_b + (64ull << 20) >= reserve) break;
                    std::fprintf(stderr, "lamina: %s GPU: only %lld MiB free once its slots are written "
                                         "(reserve %d MiB); shrinking its cache\n", kTierName[t],
                                 (long long) (free_b >> 20), reserve_mib);
                    gp.cache().close();
                    bool pins_short = false;
                    for (uint64_t cut = 0; !sizes.empty() && cut < reserve - free_b + (64ull << 20);) {
                        if (empty.empty() && pre.size() <= (first ? pin2.size() : 0)) { pins_short = true; break; }
                        cut += (uint64_t) lamina::core::ExpertCache::slot_stride(sizes.back());
                        sizes.pop_back();
                        if (!empty.empty()) empty.pop_back();
                        else pre.pop_back();
                    }
                    if (pins_short && first && !pin2.empty()) {   // pins stay
                        ok = false;
                        err = "too little VRAM for the experts --second-gpu-pin-gib pins there once its slots are "
                              "written: lower it";
                        break;
                    }
                    if (sizes.empty()) err = "no VRAM for experts once the slots are written";
                    ok = !sizes.empty() && gp.cache().open_sized(sizes, g.n_layers, g.n_expert, err);
                }
                std::vector<std::array<int32_t, 3>> from_model;   // (slot, layer, expert): only in this GPU's VRAM
                for (size_t i = 0; ok && i < pre.size(); ++i) {
                    const int32_t slot = gp.cache().admit(pre[i].first, pre[i].second);
                    if (slot != lamina::core::kNotResident && is_vram_only(pre[i].first, pre[i].second)) {
                        from_model.push_back({slot, pre[i].first, pre[i].second});
                        continue;
                    }
                    const uint8_t* b = srcp->blob(pre[i].first, pre[i].second);
                    ok = slot != lamina::core::kNotResident && b != nullptr &&
                         gp.cache().fill_slot_blocking(slot, b, err, (int64_t) lay.blob_bytes(pre[i].first));
                }
                ok = ok && fill_from_model(gp.cache(), dev, from_model, err);
                cudaSetDevice(dev);
                for (size_t k = 0; ok && first && k < pin2.size(); ++k)
                    if (gp.cache().slot_of(pin2[k].first, pin2[k].second) != (int32_t) k) {
                        ok = false;
                        err = "its cache holds " + std::to_string(gp.cache().slots()) + " slots, fewer than the " +
                              std::to_string(pin2.size()) + " experts --second-gpu-pin-gib pins there: lower it";
                    }
                if (ok && first && !pin2.empty())
                    ok = verify_from_model(gp.cache(), 0, pin2[0].first, pin2[0].second, err) &&
                         verify_from_model(gp.cache(), (int32_t) pin2.size() - 1, pin2.back().first, pin2.back().second,
                                           err);
                cudaSetDevice(main_dev);
            }
            if (ok) {
                ts.res.assign((size_t) (g.n_layers * g.n_expert), lamina::core::kNotResident);
                for (int64_t l = 0; l < g.n_layers; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e) ts.res[(size_t) (l * g.n_expert + e)] = gp.cache().slot_of(l, e);
            }
            if (ok && adaptive) {
                ok = ts.adapt.init(gp.cache(), *srcp, ts.res, g.n_layers, g.n_expert, o.adapt_swaps, err, dev, main_dev,
                                   o.deterministic_adapt);
                if (ok) {
                    if (first) ts.adapt.set_frozen((int64_t) pin2.size());
                    // lowest slots first: the last ones, which the prompt path borrows, stay empty longest
                    for (size_t i = empty.size(); i-- > 0;) ts.adapt.add_free(empty[i], (int32_t) (pre.size() + i));
                    // behind the main GPU's tier and the tiers before it
                    ts.adapt.add_upper(&tier);
                    tier.add_lower(&ts.adapt);
                    for (int j = 0; j < t; ++j) {
                        ts.adapt.add_upper(&tiers[(size_t) j].adapt);
                        tiers[(size_t) j].adapt.add_lower(&ts.adapt);
                    }
                    ts.adapt.set_paced(gp.done_event());   // between windows; a window's last share may still read its slots
                    drive.paced.push_back(&ts.adapt);
                    drive.copies_end.emplace_back();
                }
            }
            if (const std::string cs = o.second_gpu_clocks.empty()
                                           ? std::string()
                                           : o.second_gpu_clocks[std::min(ti, o.second_gpu_clocks.size() - 1)];
                ok && !cs.empty() && cs != "0") {
                std::string why;
                if (!clocks.add(dev, cs, why)) {
                    std::fprintf(stderr, "lamina: --second-gpu-clocks: %s\n", why.c_str());
                    return 2;
                }
                std::fprintf(stderr, "lamina: %s GPU %d: its clocks locked at %s MHz while the engine generates\n",
                             kTierName[t], dev, cs.c_str());
            }
            if (ok) {
                drive.d.tiers[t].gpu = &gp;
                drive.d.tiers[t].res = ts.res.data();
                drive.d.tiers[t].prefetch_bytes = pf_bytes;
                // --second-gpu-sleep-us: a tier after the first may sleep, in a run whose experts move
                drive.power[t].device = dev;
                drive.power[t].adapt = &ts.adapt;
                if (const double us = tier_value(o.second_gpu_sleep_us, ti); us > 0) {
                    if (t == 0 || o.adapt_every <= 0 || o.deterministic_adapt) {
                        std::fprintf(stderr, "lamina: --second-gpu-sleep-us: the %s GPU does not sleep (%s)\n", kTierName[t],
                                     t == 0 ? "the first tier carries the prompts' share, the head's rows and the prefetch"
                                            : "--adapt-every 0 and --deterministic-adapt keep the experts in place");
                    } else {
                        drive.power[t].sleep_us = us;
                        drive.power_on = true;
                        std::fprintf(stderr, "lamina: %s GPU %d sleeps while the CPU pool would need less than %.0f us a "
                                             "layer without it\n", kTierName[t], dev, us);
                    }
                }
                drive.d.n_tiers = ++n_tiers;
                std::fprintf(stderr, "lamina: %s GPU %d (%s): %zu experts from the profile and %zu empty "
                                     "slots, %.2f GiB\n", kTierName[t], dev, prop.name, pre.size(), empty.size(),
                             gp.cache().gib());
            } else {
                // another process may hold its VRAM (a model, a desktop app): the engine runs without it
                std::fprintf(stderr, "lamina: %s GPU %d unused: %s\n", kTierName[t], dev, err.c_str());
                if (first && !pin2.empty()) {   // its pinned experts are in no RAM: nothing else can compute them
                    std::fprintf(stderr, "lamina: the experts --second-gpu-pin-gib pins have no other home\n");
                    return 1;
                }
                // a fresh slot for the next GPU (the adaptive tier before the cache it points to)
                ts.adapt.~AdaptiveTier();
                new (&ts.adapt) lamina::core::AdaptiveTier();
                ts.res.clear();
                gp.~SecondGpu();
                new (&gp) lamina::core::SecondGpu();
            }
        }
        drive.d.tier_min_bytes = (uint64_t) (o.second_gpu_min_mb * 1048576.0);
        drive.clocks = &clocks;
        // an expert's time in the CPU pool, by its bytes at ~50 GB/s (IQ3_S's 2 MB: 0.04 ms; measured 0.04-0.06)
        drive.expert_ms = (double) lay.total / (double) (g.n_layers * g.n_expert) / 50e9 * 1e3;
        // the tiers that work, in order: the first takes the prompt path's share and the split
        o.tier_gpus.clear();
        for (int t = 0; t < n_tiers; ++t) o.tier_gpus.push_back(tiers[(size_t) t].gpu.device());
        o.second_gpu = n_tiers > 0 ? o.tier_gpus[0] : -1;
    }
    // --prompt-tiers 2: the main GPU's prompt buffers hold a later tier's sums too
    const int prompt_helpers = o.prompt_tiers >= 2 && n_tiers >= 2 && !o.no_prompt_offload ? 1 : 0;
    // The largest loan the main GPU's prompt path can take: its buffers for the longest chunk with a whole layer
    // streamed (the prefetch area grows with the experts the cache does not hold).  The elastic K/V stays below it.
    auto worst_loan = [&](bool off) {
        const auto& lay = lamina::kernels::cpu::expert_layout();
        uint64_t stride = 0;
        for (int64_t l = 0; l < lay.n_layers; ++l)
            stride = std::max<uint64_t>(stride, (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)));
        // (with pinned experts and the second GPU's share of the prompt path, no layer streams here: the loan is its
        // buffers alone, Prefill::bytes_for)
        const uint64_t worst_pre = !pin1.empty() && off ? 0 : stride * (uint64_t) g.n_expert;
        return lamina::prefill::Prefill::bytes_needed(g, ss, o.prefill_chunk, off, prompt_helpers) + worst_pre + worst_pre / 10;
    };
    // --arena-place: the RAM's slow places go to the experts that stay on a GPU: below the slots each GPU's prompt
    // path borrows at every batched prompt (its cache's last ones) and, with the elastic K/V, below the slots the whole
    // context's K/V takes under the main GPU's loan (after the PLE table's load, whose reads would slow the timing)
    int64_t stay1 = 0, stay2 = 0;   // the slots below which the GPUs' experts stay there
    std::vector<int32_t> profile_rank;
    // per (layer, expert): whether it stays on a GPU, from the residency as it is now
    auto arena_on_gpu = [&] {
        std::vector<uint8_t> on((size_t) (g.n_layers * g.n_expert), 0);
        for (size_t i = 0; i < on.size(); ++i)
            on[i] = (!host_res.empty() && host_res[i] >= 0 && host_res[i] < stay1) ||
                    (!host_res2.empty() && host_res2[i] >= 0 && host_res2[i] < stay2);
        return on;
    };
    if (o.arena_place && srcp == &arena_src) {
        if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready())
            ple_table.wait_ram_load();
        const bool off = o.second_gpu >= 0 && !o.no_prompt_offload;
        auto below_loan = [&](lamina::core::ExpertCache& c, size_t pinned, uint64_t need) -> int64_t {
            SlotLoan l;
            l.cache = &c;
            l.keep = (int64_t) pinned;
            return l.plan(need) ? (int64_t) l.first : c.slots();
        };
        // each GPU's loan for the longest chunk (Prefill::bytes_for, ExpertRunner::bytes_for)
        using lamina::prefill::ExpertRunner;
        const int64_t chunk = o.prefill_chunk;
        const int32_t* res1 = host_res.empty() ? nullptr : host_res.data();
        const int32_t* res2 = host_res2.empty() ? nullptr : host_res2.data();
        const uint64_t need1 = lamina::prefill::Prefill::bytes_needed(g, ss, chunk, off, prompt_helpers) +
                               (off ? 0 : std::min(ExpertRunner::prefetch_need(res1, nullptr, g.n_expert, true),
                                                   ExpertRunner::area_cap(chunk, false)));
        const uint64_t need2 = ExpertRunner::bytes_needed(chunk, g.n_expert, true, true) +
                               std::min(ExpertRunner::prefetch_need(res2, res1, g.n_expert, true,
                                                                    chunk >= ExpertRunner::kShiftMinTokens ? o.prompt_shift : 0.0),
                                        ExpertRunner::area_cap(chunk, true));
        const bool borrow = !o.no_prefill_borrow && d_res != nullptr;
        stay1 = host_res.empty() ? 0 : !borrow ? xcache.slots() : below_loan(xcache, pin1.size(), need1);
        if (lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && stay1 > 0) {
            if (borrow) stay1 = std::min(stay1, below_loan(xcache, 0, worst_loan(off)));
            const uint64_t G = lamina::core::vmm_granularity();
            const uint64_t kv = (uint64_t) lamina::core::qsa_kv_elastic_need(o.max_context + 64) * G + G;
            const uint64_t top = xcache.slot_offset(stay1);
            while (stay1 > (int64_t) pin1.size() && top - xcache.slot_offset(stay1) < kv) --stay1;
        }
        stay2 = host_res2.empty() ? 0 : !(off && borrow) ? gpu2.cache().slots()
                                      : below_loan(gpu2.cache(), pin2.size(), need2);
        profile_rank.assign((size_t) (g.n_layers * g.n_expert), -1);
        for (size_t k = 0; k < profile.size(); ++k) {
            int32_t& r = profile_rank[(size_t) profile[k].first * (size_t) g.n_expert + (size_t) profile[k].second];
            if (r < 0) r = (int32_t) k;
        }
        std::fprintf(stderr, "lamina: --arena-place: the experts in the main GPU's slots below %lld and the "
                             "second's below %lld stay there\n", (long long) stay1, (long long) stay2);
        std::string line;
        const bool ok = arena_src.place(profile_rank, arena_on_gpu(), line);
        std::fprintf(stderr, "lamina: %s\n", line.c_str());
        if (!ok) return 1;
    }
    // the GPU tiers rank after the main GPU's on the same counts, each after the ones before it; the last decays them
    std::string adapt_err;
    auto adapt = [&]() -> bool {
        const bool tiers_adapt = tier2.on() && !o.no_second_gpu_adapt;
        if (!tier.adapt(drive.d.usage, adapt_err, !tiers_adapt)) return false;
        if (!tiers_adapt) return true;
        for (int t = 0; t < n_tiers; ++t)
            if (!tiers[(size_t) t].adapt.adapt(drive.d.usage, adapt_err, t + 1 == n_tiers)) return false;
        return pump_gap(&drive, adapt_err);
    };
    drive.adapt = adapt;
    if (tier.on()) drive.tier1 = &tier;   // its copies in pieces, or at once without a GPU tier (Drive::tier1)
    drive.burst = !tier2.on();
    tier.set_wait(drive.burst);
    tier.set_decay(o.adapt_decay);
    for (TierSlot& ts : tiers) ts.adapt.set_decay(o.adapt_decay);
    drive.n_layers = g.n_layers;
    drive.ring_us.assign((size_t) ((lamina::kernels::kVerifyMaxT + 1) * g.n_layers), 0.0);

    // ---- the batched prompt path, and the second GPU's share of its experts (not --no-prompt-offload)
    auto setup_prompt_path = [&](lamina::prefill::Prefill& prefill, lamina::prefill::ExpertRunner& offload,
                                 PromptBuffers& pbuf, lamina::prefill::PromptSplit& split, std::string& e) -> bool {
        const bool off = o.second_gpu >= 0 && !o.no_prompt_offload;
        // a cache too small to lend the buffers would make them allocate on top of a card the cache filled to its
        // reserve, which then pages: the chunk halves until they fit in the lendable slots (it only reads slower)
        if (!o.no_prefill_borrow && d_res != nullptr && o.expert_cache > 0) {
            SlotLoan probe;
            probe.cache = &xcache;
            probe.keep = (int64_t) pin1.size();   // the pinned slots are never lent
            int64_t chunk = o.prefill_chunk;
            while (chunk > 256 && !probe.plan(lamina::prefill::Prefill::bytes_needed(g, ss, chunk, off, prompt_helpers))) chunk /= 2;
            if (chunk != o.prefill_chunk && probe.plan(lamina::prefill::Prefill::bytes_needed(g, ss, chunk, off, prompt_helpers))) {
                std::fprintf(stderr, "lamina: prompt chunk %lld -> %lld tokens so its buffers fit in the expert "
                                     "cache\n", (long long) o.prefill_chunk, (long long) chunk);
                o.prefill_chunk = chunk;
            }
        }
        if (off && !offload.init(o.second_gpu, o.main_gpu, nullptr, srcp, &gpu2.cache(),
                                 host_res2.empty() ? nullptr : host_res2.data(), g.n_expert, o.prefill_chunk, true, e))
            return false;
        if (!prefill.init(wt, g, ss, srcp, o.expert_cache > 0 ? &xcache : nullptr,
                          host_res.empty() ? nullptr : host_res.data(), o.prefill_chunk, main_cs, off ? &offload : nullptr, e))
            return false;
        if (!profile.empty()) {   // the experts a layer streams are copied ahead in the profile's order
            const size_t ne = (size_t) g.n_expert;
            std::vector<int32_t> order((size_t) g.n_layers * ne);
            std::vector<size_t> at((size_t) g.n_layers, 0);
            std::vector<uint8_t> seen(order.size(), 0);
            for (const auto& [l, x] : profile)
                if (!seen[(size_t) l * ne + (size_t) x]) {
                    seen[(size_t) l * ne + (size_t) x] = 1;
                    order[(size_t) l * ne + at[(size_t) l]++] = x;
                }
            for (size_t l = 0; l < (size_t) g.n_layers; ++l)
                for (size_t x = 0; x < ne; ++x)
                    if (!seen[l * ne + x]) order[l * ne + at[l]++] = (int32_t) x;
            split.set_order(order);   // (kept for its stages, which init makes)
            prefill.set_order(std::move(order));
        }
        if (off) {   // --prompt-shift (without a profile the order is by id)
            prefill.set_shift(o.prompt_shift);
            offload.set_shift(o.prompt_shift);
        }
        pbuf.prefill = &prefill;
        pbuf.offload = off ? &offload : nullptr;
        // --prompt-tiers 2: the tier after the first computes the experts its cache holds, for the main GPU's stage
        if (off && o.prompt_tiers >= 2 && n_tiers >= 2) {
            std::string he;
            if (pbuf.helper.init(o.tier_gpus[1], o.main_gpu, nullptr, srcp, &tiers[1].gpu.cache(), tiers[1].res.data(),
                                 g.n_expert, o.prefill_chunk, false, he)) {
                pbuf.help = true;
                prefill.set_helpers({&pbuf.helper});
            } else {
                std::fprintf(stderr, "lamina: --prompt-tiers: the %s GPU's share of prompts is off: %s\n", kTierName[1],
                             he.c_str());
                pbuf.helper.~ExpertRunner();
                new (&pbuf.helper) lamina::prefill::ExpertRunner();
                cudaSetDevice(o.main_gpu);
            }
        }
        if (off && o.prompt_split > 0) {
            const auto ts = Clock::now();
            std::string se;
            // three stages with a later layer and a tier after the first: that tier's GPU runs the middle layers.
            // Without that tier (a card left out at the start), two stages split halfway between the two layers: the
            // middle stage's layers go to its neighbours
            const bool ordered = o.prompt_split2 > o.prompt_split;
            const bool three = ordered && n_tiers >= 2;
            const int64_t split_at = ordered && !three ? ((int64_t) o.prompt_split + (int64_t) o.prompt_split2) / 2
                                                       : (int64_t) o.prompt_split;
            if (o.prompt_split2 > 0 && !three)
                std::fprintf(stderr, "lamina: --prompt-split %lld,%lld: %s: two stages, split at %lld\n",
                             (long long) o.prompt_split, (long long) o.prompt_split2,
                             ordered ? "no GPU tier after the first" : "the second layer is not after the first",
                             (long long) split_at);
            // the vision path: a later stage's rope kernels read the image positions from their GPU's copy of the
            // table, set before any graph there captures one
            std::vector<int> stage_devs;
            if (three) stage_devs.push_back(o.tier_gpus[1]);
            stage_devs.push_back(o.second_gpu);
            for (const int dev : stage_devs) {
                bool have = d_mrope == nullptr;
                for (const auto& c : mrope_copies) have = have || c.second == dev;
                if (have || !se.empty()) continue;
                const size_t bytes = mrope_host.size() * sizeof(int32_t);
                cudaSetDevice(dev);
                int32_t* t = nullptr;
                const bool got = cudaMalloc(&t, bytes) == cudaSuccess;
                if (got && cudaMemcpy(t, mrope_host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                    lamina::kernels::mrope_table_set(t);
                    mrope_copies.emplace_back(t, dev);
                    at_exit.undo.push_back([t, dev] {
                        cudaSetDevice(dev);
                        lamina::kernels::mrope_table_set(nullptr);
                        cudaFree(t);
                    });
                } else {
                    if (got) cudaFree(t);
                    (void) cudaGetLastError();
                    se = "no VRAM for the image position table on a stage's GPU";
                }
                cudaSetDevice(o.main_gpu);
            }
            std::vector<lamina::prefill::PromptSplit::Stage> stages;
            const int32_t* const res2 = host_res2.empty() ? nullptr : host_res2.data();
            if (three && se.empty()) {
                // the middle stage's missing experts: a runner of the second GPU's, driven from that stage's thread
                if (pbuf.offload_mid.init(o.second_gpu, o.tier_gpus[1], nullptr, srcp, &gpu2.cache(), res2, g.n_expert,
                                          o.prefill_chunk, true, se)) {
                    stages.push_back({(int64_t) o.prompt_split, o.tier_gpus[1], &tiers[1].gpu.cache(), tiers[1].res.data(),
                                      &pbuf.offload_mid});
                    stages.push_back({(int64_t) o.prompt_split2, o.second_gpu, &gpu2.cache(), res2, nullptr});
                }
                cudaSetDevice(o.main_gpu);
            } else if (se.empty()) {
                stages.push_back({split_at, o.second_gpu, &gpu2.cache(), res2, nullptr});
            }
            if (se.empty() && split.init(prefill, wt, g, ss, o.mtp.empty() ? nullptr : &mtp, stages, o.main_gpu, srcp,
                                         o.prefill_chunk, se)) {
                pbuf.split = &split;
                pbuf.mid = three;
                if (three)
                    std::fprintf(stderr, "lamina: --prompt-split: the %s GPU runs layers %lld-%lld of a prompt's chunks "
                                         "and the second GPU layers %lld-%lld, their %.0f MiB of weights copied from this "
                                         "GPU at each prompt (%.0f ms)\n", kTierName[1], (long long) split.at(0),
                                 (long long) split.at(1) - 1, (long long) split.at(1), (long long) g.n_layers - 1,
                                 (double) split.weight_bytes / 1048576.0,
                                 std::chrono::duration<double, std::milli>(Clock::now() - ts).count());
                else
                    std::fprintf(stderr, "lamina: --prompt-split: the second GPU runs layers %lld-%lld of a prompt's "
                                         "chunks, their %.0f MiB of weights copied from this GPU at each prompt (%.0f ms)\n",
                                 (long long) split.at(), (long long) g.n_layers - 1, (double) split.weight_bytes / 1048576.0,
                                 std::chrono::duration<double, std::milli>(Clock::now() - ts).count());
            } else {
                std::fprintf(stderr, "lamina: --prompt-split off: %s\n", se.c_str());
            }
        }
        pbuf.g = &g;
        pbuf.ss = &ss;
        if (d_res != nullptr) {
            pbuf.loan.cache = &xcache;
            pbuf.loan.res = &host_res;
            pbuf.loan.d_res = d_res;
            pbuf.loan.device = pbuf.loan.main_device = o.main_gpu;
            pbuf.loan.keep = (int64_t) pin1.size();
        }
        if (off) {
            pbuf.loan2.cache = &gpu2.cache();
            pbuf.loan2.res = &host_res2;
            pbuf.loan2.device = o.second_gpu;
            pbuf.loan2.main_device = o.main_gpu;
            pbuf.loan2.keep = (int64_t) pin2.size();
        }
        if (pbuf.help || pbuf.mid) {
            pbuf.loan3.cache = &tiers[1].gpu.cache();
            pbuf.loan3.res = &tiers[1].res;
            pbuf.loan3.device = o.tier_gpus[1];
            pbuf.loan3.main_device = o.main_gpu;
        }
        if (pbuf.help) {
            // its own buffers where the card has the room beside its cache and its reserve: nothing to refill
            size_t free3 = 0, total3 = 0;
            cudaSetDevice(o.tier_gpus[1]);
            cudaMemGetInfo(&free3, &total3);
            cudaSetDevice(o.main_gpu);
            const uint64_t need3 = pbuf.helper_bytes(o.prefill_chunk);
            pbuf.own3 = free3 >= need3 + ((uint64_t) 512 << 20);
            std::fprintf(stderr, "lamina: --prompt-tiers: the %s GPU computes the experts it holds for the main GPU's "
                                 "layers of a prompt%s, %.2f GiB of buffers %s\n", kTierName[1],
                         pbuf.mid ? " that runs unsplit" : "", (double) need3 / 1073741824.0,
                         pbuf.own3 ? "of its own" : "in its cache's last slots");
        }
        if (!pbuf.init(o.prefill_chunk, !o.no_prefill_borrow, e)) return false;
        if (pin1.empty() && pin2.empty()) return true;
        if (!pin2.empty() && !off) {   // the main GPU's share would stream them from RAM
            e = "--second-gpu-pin-gib needs the prompt path's share on the second GPU";
            return false;
        }
        // With experts pinned in the lowest slots, the largest loan each GPU's prompt path can take must fit above
        // them (one that did not would allocate its buffers on a card the cache fills).  Its prefetch area holds a
        // layer's experts that neither GPU holds: at most those the pins leave.
        const auto& lay = lamina::kernels::cpu::expert_layout();
        uint64_t stride = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            stride = std::max<uint64_t>(stride, (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)));
        std::vector<int64_t> held1((size_t) g.n_layers, 0), held12((size_t) g.n_layers, 0);
        for (const auto& pr : pin1) { ++held1[(size_t) pr.first]; ++held12[(size_t) pr.first]; }
        for (const auto& pr : pin2) ++held12[(size_t) pr.first];
        int64_t miss1 = 0, miss12 = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            miss1 = std::max<int64_t>(miss1, g.n_expert - held1[(size_t) l]);
            miss12 = std::max<int64_t>(miss12, g.n_expert - held12[(size_t) l]);
        }
        auto pre_area = [&](int64_t miss, bool remote) {
            const uint64_t b = (uint64_t) miss * stride;
            return std::min(b + b / 10, lamina::prefill::ExpertRunner::area_cap(o.prefill_chunk, remote));
        };
        auto check = [&](bool lent, lamina::core::ExpertCache& cache, int64_t keep, uint64_t worst, const char* gpu,
                         const char* flag) {
            SlotLoan probe;
            probe.cache = &cache;
            probe.keep = keep;
            if (lent && probe.plan(worst)) return true;
            const double left = (double) (cache.bytes() - (int64_t) probe.offset(keep)) / 1073741824.0;
            char buf[400];
            std::snprintf(buf, sizeof buf, "the prompt path needs %.2f GiB of the %s cache above its pinned experts, "
                          "which leave %.2f GiB: lower %s by %.2f", (double) worst / 1073741824.0, gpu, left, flag,
                          (double) worst / 1073741824.0 - left + 0.05);
            e = buf;
            return false;
        };
        if (!o.no_prefill_borrow && !pin1.empty() &&
            !check(pbuf.lend, xcache, (int64_t) pin1.size(),
                   lamina::prefill::Prefill::bytes_needed(g, ss, o.prefill_chunk, off) +
                       (off ? 0 : pre_area(miss1, false)),
                   "main GPU's", "--vram-pin-gib"))
            return false;
        if (!o.no_prefill_borrow && !pin2.empty() &&
            !check(pbuf.lend2, gpu2.cache(), (int64_t) pin2.size(),
                   lamina::prefill::ExpertRunner::bytes_needed(o.prefill_chunk, g.n_expert, true, true) +
                       pre_area(miss12, true), "second GPU's", "--second-gpu-pin-gib"))
            return false;
        return true;
    };


    // the verifier's options and the tiers' hooks into it (prefetch, the watch, the updates at the tail), set after
    // init by the serve loop and the one-shot run alike
    auto hook_verifier = [&](lamina::core::Verifier& ver) {
        // --deterministic-adapt sends the main tier's moves at the window's tail: after the window's last layer read
        if (o.deterministic_adapt && tier.on()) tier.set_after(ver.window_done());
        ver.set_split(o.spec_split);
        ver.set_profile(o.window_profile);
        ver.set_pcie_mode(o.pcie_mode == "dma" ? 0 : o.pcie_mode == "direct" ? 1 : o.pcie_mode == "kernel" ? 2
                          : 0);   // auto: DMA
        bool prefetching = false;
        for (int t = 0; t < n_tiers; ++t)
            prefetching = prefetching || (tiers[(size_t) t].gpu.prefetch_slots() > 0 && drive.d.tiers[t].prefetch_bytes > 0);
        if (prefetching) ver.set_predict(&drive_predict, &drive, o.adapt_every > 0 && o.adapt_swaps > 0);
        if (n_tiers > 0) {
            ver.set_tiers(n_tiers);
            ver.set_watch(&drive_watch, &drive);
        }
        if (drive.tier1 != nullptr || !drive.paced.empty()) {   // the tiers' updates start at the tail
            ver.set_tail(&drive_tail, &drive);
            ver.set_rows_in(&drive_rows_in, &drive, tier.guarded());
        }
    };

    // ---- THE ELASTIC K/V (--kv-grow; vmm.hpp; after Niko1221/Strata 0.1.40, 2fbe321 + 4da8a57).  Allocated for
    // the whole --max-context up front, the K/V takes VRAM the expert cache could hold more experts in (at 200K,
    // int8: 7,222 -> 6,142 slots on a 3090, -14% decode).  Now the K/V pools hold physical memory only for the
    // cells the requests reach.  When a request needs more, the slots just below the prompt path's loan give up
    // their experts (the CPU computes those from RAM, like any miss) and their whole chunks are mapped into the
    // K/V; a later short request hands them back and the slots refill with the profile's hottest experts.
    // Neither side's addresses move, so every captured graph stays valid.  The K/V's precision is unchanged.
    struct KvGrow {
        bool on = false;
        int64_t top = 0, lo = 0;     // slots [lo, top) hold no expert; their whole chunks may be with the K/V
        int64_t floor = 128;         // the cache keeps at least these slots
        int64_t step = 8192;         // the K/V grows in whole steps of cells
        int64_t cells = 0;           // what every K/V pool holds now
        std::vector<lamina::core::VmmChunk> spare;   // out of the cache, not (yet) in the K/V
        // --batch (LAMINA_BATCH_KV_GROW): each slot's session and drafter pools grow and shrink on their own; the
        // slots share the cache's given-up region [lo, top) and the spare chunks
        std::vector<std::vector<int32_t>> slot_pools;
        std::vector<int64_t> slot_cells;
        std::vector<int> slot_short;
        int64_t grows = 0, trims = 0, fresh = 0, evicted = 0, refilled = 0;
        ~KvGrow() {   // the engine's end: they belong to no range (the in-process engine starts again in this process)
            for (const lamina::core::VmmChunk h : spare) lamina::core::vmm_chunk_free(h);
        }
    } kvg;
    // The cache region the K/V may take, and the check that the whole context fits (every batch slot's at its
    // full context).  False: the engine stops.
    auto kvg_setup = [&](PromptBuffers& pbuf) -> bool {
        // The slots given up must stay below every loan the prompt path can take.  Its buffers grow with the
        // experts the cache does NOT hold (the prefetch area holds a layer's streamed experts, Prefill::bytes_for),
        // and every slot given up adds one: so the bound is the loan for the longest chunk with a whole layer
        // streamed, not the loan at start (that one let a later, larger loan reach the given-up slots).
        int64_t top = xcache.slots();
        if (pbuf.lend) {
            SlotLoan probe;
            probe.cache = &xcache;
            top = probe.plan(worst_loan(pbuf.offload != nullptr))
                      ? std::min<int64_t>(probe.first, pbuf.loan.first >= 0 ? pbuf.loan.first : top)
                      : 0;   // no room for the worst loan: nothing can be given up
        }
        if (const char* v = std::getenv("LAMINA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) kvg.step = std::atoll(v);
        // tests: the cache keeps this many slots (at or above the bound: the K/V grows into new VRAM only)
        if (const char* v = std::getenv("LAMINA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0)
            kvg.floor = std::min<int64_t>(std::atoll(v), top);
        kvg.floor = std::max<int64_t>(kvg.floor, (int64_t) pin1.size());   // the pinned slots stay with their experts
        kvg.on = lamina::core::qsa_kv_elastic() && xcache.vmm_range() != nullptr && d_res != nullptr &&
                 !host_res.empty() && srcp != nullptr && top >= kvg.floor;
        if (kvg.on) {
            // The whole context's K/V must fit: in the cache's slots between its floor (the pinned ones, if any)
            // and the loan's, then in new VRAM once the cache is at its floor, as far as the VRAM free past
            // --vram-reserve-mib goes (`--expert-cache auto` leaves the reserve alone; a smaller cache leaves
            // more).  A context past that would stop the engine at its first request that long: "ERR the K/V
            // cannot grow to this prompt" (917,504 cells on a 3090: 13.40 GiB needed, ~12.2 GiB of slots).
            const uint64_t G = lamina::core::vmm_granularity();
            const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.floor) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(top) / G);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const int64_t spare = std::max<int64_t>((int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20), 0);
            const int64_t room = std::max<int64_t>(c1 - c0, 0) + spare / (int64_t) G;
            auto need = [](int64_t cells) { return lamina::core::qsa_kv_elastic_need(cells + 64); };
            if (need(o.max_context) > room) {
                int64_t fit = 0;   // the longest context, in whole K/V steps, whose K/V fits
                for (int64_t lo = 1, hi = o.max_context / kvg.step; lo <= hi;) {
                    const int64_t mid = lo + (hi - lo) / 2;
                    if (need(mid * kvg.step) <= room) { fit = mid * kvg.step; lo = mid + 1; } else hi = mid - 1;
                }
                const double gib = (double) G / 1073741824.0;
                char pins[64] = "";
                if (!pin1.empty())
                    std::snprintf(pins, sizeof pins, ", or --vram-pin-gib %.2f lower",
                                  (double) (need(o.max_context) - room) * gib + 0.05);
                std::fprintf(stderr, "lamina serve: the elastic K/V needs %.2f GiB for the whole context and the main "
                                     "GPU has %.2f for it (its cache's slots%s, the VRAM free past "
                                     "--vram-reserve-mib): --max-context %lld at most here%s\n",
                             (double) need(o.max_context) * gib, (double) room * gib,
                             pin1.empty() ? "" : " past the pinned ones", (long long) fit, pins);
                return false;
            }
        }
        if (kvg.on) {
            kvg.top = kvg.lo = top;
            kvg.cells = lamina::core::qsa_kv_elastic_cells();
            std::fprintf(stderr, "lamina serve: elastic K/V: %lld of %lld cells in VRAM (%.2f of %.2f GiB); the expert "
                                 "cache (%lld slots) gives the K/V room below slot %lld as the context grows\n",
                         (long long) kvg.cells, (long long) o.max_context,
                         (double) lamina::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                         (double) lamina::core::qsa_kv_elastic_full_bytes() / 1073741824.0,
                         (long long) xcache.slots(), (long long) top);
        } else if (lamina::core::qsa_kv_elastic()) {
            // nothing can grow it later: the whole context now, in new VRAM
            if (!lamina::core::qsa_kv_elastic_grow(o.max_context + 64, [] { return (lamina::core::VmmChunk) 0; })) {
                std::fprintf(stderr, "lamina serve: elastic K/V: the cache cannot give slots up here and the whole "
                                     "K/V does not fit; start without --kv-grow\n");
                return false;
            }
            std::fprintf(stderr, "lamina serve: elastic K/V: the cache cannot give slots up here; the whole K/V is "
                                 "mapped (%lld cells)\n", (long long) lamina::core::qsa_kv_elastic_cells());
        }
        return true;
    };
    // nothing running on the device, the adaptive tiers' copies landed (a swap in flight could still be writing a
    // slot given up here), and no adaptation round in progress
    auto kv_quiesce = [&] {
        drive.join_adapt();
        cudaDeviceSynchronize();
        tier.apply_pending(true);
        for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
        cudaDeviceSynchronize();
    };
    // what the pools of batch slot b (b >= 0), or every pool (b < 0), hold now
    auto kv_cells = [&](int b) {
        return b < 0 ? lamina::core::qsa_kv_elastic_cells() : lamina::core::qsa_kv_elastic_cells(kvg.slot_pools[(size_t) b]);
    };
    // Room for `cells` cells (rounded up to a step) in batch slot b's pools, or every pool; false: no VRAM is left.
    auto kvg_ensure = [&](int64_t cells, int b = -1) -> bool {
        if (!kvg.on) return true;
        int64_t& have = b < 0 ? kvg.cells : kvg.slot_cells[(size_t) b];
        if (cells <= have) return true;
        const int64_t target = std::min<int64_t>(o.max_context + 64, (cells + kvg.step - 1) / kvg.step * kvg.step);
        const int64_t need = b < 0 ? lamina::core::qsa_kv_elastic_need(target)
                                   : lamina::core::qsa_kv_elastic_need(target, kvg.slot_pools[(size_t) b]);
        if (need == 0) { have = kv_cells(b); return true; }
        kv_quiesce();
        lamina::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = lamina::core::vmm_granularity();
        std::vector<int32_t> owner;   // slot -> residency index
        // The slots given up are the ones just below the prompt path's loan, and the loan is most of the cache:
        // they hold experts of middling heat.  So an expert there that is hotter than the coldest one in the loan
        // region moves into that one's slot (a device copy), and the coldest is given up instead - the cache then
        // holds what a smaller cache would.  Heat: the adaptive tier's routing counts, then the profile's rank.
        std::vector<int32_t> rank;
        std::vector<std::pair<float, int32_t>> cold;   // the loan region's residents, hottest first
        auto heat = [&](int32_t i) -> float {
            const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[(size_t) i];
            return u * 1048576.0f - (float) rank[(size_t) i];
        };
        const auto& lay = lamina::kernels::cpu::expert_layout();
        int64_t gave = 0, moved = 0;
        auto freeable = [&]() -> int64_t {   // mapped chunks wholly inside [lo, top): a chunk a live slot shares stays
            const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
            int64_t k = 0;
            for (int64_t c = c0; c < c1; ++c) k += r.mapped(c) ? 1 : 0;
            return k;
        };
        while ((int64_t) kvg.spare.size() + freeable() < need && kvg.lo > kvg.floor) {
            if (owner.empty()) {
                owner.assign((size_t) xcache.slots(), -1);
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= 0 && host_res[i] < xcache.slots()) owner[(size_t) host_res[i]] = (int32_t) i;
                rank.assign(host_res.size(), (int32_t) profile.size());
                for (size_t k = 0; k < profile.size(); ++k)
                    rank[(size_t) profile[k].first * (size_t) g.n_expert + (size_t) profile[k].second] = (int32_t) k;
                for (size_t i = 0; i < host_res.size(); ++i)
                    if (host_res[i] >= kvg.top) cold.emplace_back(heat((int32_t) i), (int32_t) i);
                std::sort(cold.begin(), cold.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            }
            --kvg.lo;
            ++gave;
            if (const int32_t oi = owner[(size_t) kvg.lo]; oi >= 0) {
                const int64_t layer = oi / g.n_expert;
                int32_t vi = -1;
                if (!cold.empty() && cold.back().first < heat(oi)) {
                    vi = cold.back().second;
                    const int32_t vs = host_res[(size_t) vi];
                    if (xcache.slot_offset(vs + 1) - xcache.slot_offset(vs) <
                            (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(layer)) ||
                        cudaMemcpy(xcache.device_slot(vs), xcache.device_slot((int32_t) kvg.lo),
                                   (size_t) lay.blob_bytes(layer), cudaMemcpyDeviceToDevice) != cudaSuccess)
                        vi = -1;
                    else {
                        cold.pop_back();
                        host_res[(size_t) oi] = vs;
                        host_res[(size_t) vi] = lamina::core::kNotResident;
                        ++moved;
                    }
                }
                if (vi < 0) host_res[(size_t) oi] = lamina::core::kNotResident;
                ++kvg.evicted;
            }
        }
        // a device-to-device cudaMemcpy does not wait for the copy: the moves still read the slots given up, and
        // a chunk unmapped under a copy faults it
        if (gave > 0 && cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "lamina serve: moving experts for the K/V failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        tier.drop_free_slots(kvg.lo, kvg.top);   // no adaptive move may target a slot given up
        {
            const int64_t c0 = (int64_t) ((xcache.slot_offset(kvg.lo) + G - 1) / G);
            const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
            for (int64_t c = c0; c < c1; ++c)
                if (r.mapped(c))
                    if (const lamina::core::VmmChunk h = r.unmap(c)) kvg.spare.push_back(h);
        }
        if (gave > 0 && res_put(d_res, host_res) != cudaSuccess) return false;
        int64_t fresh = 0;
        const auto take = [&]() -> lamina::core::VmmChunk {
            if (kvg.spare.empty()) { ++fresh; return 0; }   // the cache is at its floor: new memory
            const lamina::core::VmmChunk h = kvg.spare.back();
            kvg.spare.pop_back();
            return h;
        };
        const bool ok = b < 0 ? lamina::core::qsa_kv_elastic_grow(target, take)
                              : lamina::core::qsa_kv_elastic_grow(target, take, kvg.slot_pools[(size_t) b]);
        kvg.fresh += fresh;
        have = kv_cells(b);
        ++kvg.grows;
        char who[32] = "";
        if (b >= 0) std::snprintf(who, sizeof who, "slot %d's ", b);
        std::fprintf(stderr, "lamina serve: %sK/V grown to %lld cells (%.2f GiB in all); the expert cache gave %lld slots "
                             "for it, %lld hotter experts moved to colder ones' slots (%lld of %lld slots hold experts)%s\n",
                     who, (long long) have, (double) lamina::core::qsa_kv_elastic_mapped_bytes() / 1073741824.0,
                     (long long) gave, (long long) moved, (long long) (kvg.lo + (xcache.slots() - kvg.top)),
                     (long long) xcache.slots(), fresh > 0 ? " - and new VRAM, the cache being at its floor" : "");
        if (!ok)
            std::fprintf(stderr, "lamina serve: the K/V could not grow to %lld cells (%s)\n", (long long) target,
                         cudaGetErrorString(cudaGetLastError()));
        return ok;
    };
    // A request that needs far fewer cells than the K/V holds gives the rest back: the slots refill with the
    // profile's hottest experts the GPU does not hold.  False: a CUDA failure left the tier half-changed.
    // (batch slot b's pools, b >= 0: only while the slot holds no request)
    auto kvg_trim = [&](int64_t cells, int b = -1) -> bool {
        if (!kvg.on) return true;
        int64_t& have = b < 0 ? kvg.cells : kvg.slot_cells[(size_t) b];
        const int64_t target = std::max<int64_t>(kvg.step, (cells + kvg.step - 1) / kvg.step * kvg.step);
        if (have < target + 2 * kvg.step || kvg.lo >= kvg.top) return true;
        kv_quiesce();
        const auto give = [&](lamina::core::VmmChunk h) { kvg.spare.push_back(h); };
        if (b < 0) lamina::core::qsa_kv_elastic_shrink(target, give);
        else lamina::core::qsa_kv_elastic_shrink(target, give, kvg.slot_pools[(size_t) b]);
        have = kv_cells(b);
        lamina::core::VmmRange& r = *xcache.vmm_range();
        const uint64_t G = lamina::core::vmm_granularity();
        const int64_t c1 = (int64_t) (xcache.slot_offset(kvg.top) / G);
        {   // one run from the lowest unmapped chunk, as long as the chunks handed back last (one access call)
            const int64_t c0 = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            int64_t cend = c0, need = (int64_t) kvg.spare.size();
            while (cend < c1 && need > 0) need -= r.mapped(cend++) ? 0 : 1;
            if (!r.map_range(c0, cend, [&]() -> lamina::core::VmmChunk {
                    if (kvg.spare.empty()) return 0;
                    const lamina::core::VmmChunk h = kvg.spare.back();
                    kvg.spare.pop_back();
                    return h;
                }))
                std::fprintf(stderr, "lamina serve: the expert cache could not take its VRAM back from the K/V\n");
        }
        const int64_t lo0 = kvg.lo;
        while (kvg.lo < kvg.top) {   // a slot whose chunks are all mapped again holds an expert again
            const int64_t a = (int64_t) (xcache.slot_offset(kvg.lo) / G);
            const int64_t b = (int64_t) ((xcache.slot_offset(kvg.lo + 1) + G - 1) / G);
            bool all = true;
            for (int64_t c = a; c < b && all; ++c) all = r.mapped(c);
            if (!all) break;
            ++kvg.lo;
        }
        // the refills on one stream and one sync (a blocking copy each is a driver round trip per expert)
        const auto& lay = lamina::kernels::cpu::expert_layout();
        std::vector<std::pair<size_t, int32_t>> filled;   // (residency index, slot), resident once landed
        size_t pi = 0;
        for (int64_t s = lo0; s < kvg.lo; ++s) {
            const uint64_t room = xcache.slot_offset(s + 1) - xcache.slot_offset(s);
            for (; pi < profile.size(); ++pi) {
                const int32_t l = profile[pi].first, e = profile[pi].second;
                const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) e;
                if (host_res[i] >= 0 ||
                    (uint64_t) lamina::core::ExpertCache::slot_stride((int64_t) lay.blob_bytes(l)) > room)
                    continue;
                const uint8_t* b = srcp->blob(l, e);
                if (b == nullptr) continue;
                cudaMemcpyAsync(xcache.device_slot((int32_t) s), b, (size_t) lay.blob_bytes(l),
                                cudaMemcpyHostToDevice, nullptr);
                filled.emplace_back(i, (int32_t) s);
                ++pi;
                break;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::fprintf(stderr, "lamina serve: refilling the expert cache failed: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        for (const auto& [i, s] : filled) host_res[i] = s;
        kvg.refilled += (int64_t) filled.size();
        if (res_put(d_res, host_res) != cudaSuccess) return false;
        for (const lamina::core::VmmChunk h : kvg.spare) lamina::core::vmm_chunk_free(h);   // new ones, if any
        kvg.spare.clear();
        ++kvg.trims;
        char who[32] = "";
        if (b >= 0) std::snprintf(who, sizeof who, "slot %d's ", b);
        std::fprintf(stderr, "lamina serve: %sK/V trimmed to %lld cells; %lld slots back to the expert cache, refilled "
                             "from the profile\n", who, (long long) have, (long long) (kvg.lo - lo0));
        return true;
    };

    if (o.batch > 0) {
        if (o.spec < 1 || (o.spec > 1 && o.mtp.empty()) || thits.d_res == nullptr || host_res.empty()) {
            std::fprintf(stderr, "lamina batch: needs --spec 1 (target only), or --spec >=2 with --mtp, and a profiled expert cache\n");
            return 2;
        }
        lamina::prefill::Prefill prefill;
        lamina::prefill::ExpertRunner offload;
        lamina::prefill::PromptSplit unused_split;
        PromptBuffers pbuf;
        if (!setup_prompt_path(prefill, offload, pbuf, unused_split, err)) {
            std::fprintf(stderr, "lamina batch: %s\n", err.c_str()); return 1;
        }
        // the elastic K/V per slot (LAMINA_BATCH_KV_GROW): the start-up check holds every slot at its full context, so
        // a slot's growth never fails for room; each slot's session and drafter pools grow and shrink on their own
        if (!kvg_setup(pbuf)) return 1;
        bool kvg_failed = false;   // a grow or trim failed: the expert tier may be half-changed, the engine stops
        if (kvg.on) {
            kvg.slot_pools.assign((size_t) o.batch, {});
            kvg.slot_cells.assign((size_t) o.batch, 0);
            kvg.slot_short.assign((size_t) o.batch, 0);
            for (int b = 0; b < o.batch; ++b) {
                auto& pools = kvg.slot_pools[(size_t) b];
                for (int64_t i = 0; i < g.n_qsa_layers(); ++i) pools.push_back(batch_sessions[(size_t) b]->qsa_states[i].kv_elastic);
                if (!o.mtp.empty()) pools.push_back(batch_mtp[(size_t) b]->kv_state().kv_elastic);
                if (pools.empty() || std::find(pools.begin(), pools.end(), -1) != pools.end()) {
                    std::fprintf(stderr, "lamina batch: slot %d's K/V is not elastic\n", b); return 1;
                }
                kvg.slot_cells[(size_t) b] = lamina::core::qsa_kv_elastic_cells(pools);
            }
        }
        lamina::core::Verifier ver;
        lamina::core::VerifyHits vh;
        vh.res = host_res.data(); vh.cache_base = thits.cache_base; vh.slot_off = xcache.slot_offsets();
        vh.slots = xcache.slots(); vh.blob = thits.blob;
        ver.set_split_head(split_head.get());
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.max_window(), err) ||
            !ver.init_slots(batch_sessions, err)) { std::fprintf(stderr, "lamina batch: %s\n", err.c_str()); return 1; }
        hook_verifier(ver);
        // LAMINA_KV_SEL_STATS=1 (diagnostics only; docs/KV_TIERS.md "Selection counters"): the window graphs also copy
        // each QSA layer's selections to the host, counted per slot and layer and printed when a request ends (two
        // stderr lines beside BDONE, which is unchanged).  No kernel, input or output changes.  Unset: nothing.
        if (const char* sv = std::getenv("LAMINA_KV_SEL_STATS"); sv != nullptr && sv[0] != '\0' && std::string(sv) != "0") {
            if (std::string(sv) != "1") {
                std::fprintf(stderr, "lamina batch: LAMINA_KV_SEL_STATS=%s refused: 1 or unset\n", sv);
                return 2;
            }
            if (!ver.set_sel_stats(lamina::core::qsa_kv_tier_near(), err)) {
                std::fprintf(stderr, "lamina batch: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "lamina batch: selection counters on (far: ids at or past cell %lld)\n",
                         (long long) lamina::core::qsa_kv_tier_near());
        }
        ver.set_split(false); // slot groups are state boundaries, never speculative split groups
        // LAMINA_BATCH_SPLIT=1 (opt-in): a window of exactly two slots runs as two token groups cut at the slot
        // boundary, so the CPU takes one slot's experts while the GPU runs the other slot's mixer and router (the
        // slots share no state; every token's arithmetic is unchanged)
        bool batch_split = false;
        if (const char* bs = std::getenv("LAMINA_BATCH_SPLIT"); bs != nullptr && bs[0] == '1' && bs[1] == '\0') {
            batch_split = true;
            ver.set_batch_split(true);
            std::fprintf(stderr, "lamina batch: split windows on: a two-slot window pipelines one slot's CPU experts "
                                 "with the other slot's GPU mixer\n");
        }
        // LAMINA_BATCH_SPLIT_MULTI=1 (opt-in, with LAMINA_BATCH_SPLIT=1): a window of three or four slots also splits
        // into two token groups of whole slot runs, cut where the rows balance (batch_split_groups); every token's
        // arithmetic is unchanged.  Unset: windows of three or four slots stay one group, as before.
        if (const char* bm = std::getenv("LAMINA_BATCH_SPLIT_MULTI"); bm != nullptr && bm[0] == '1' && bm[1] == '\0') {
            if (!batch_split) {
                std::fprintf(stderr, "lamina batch: LAMINA_BATCH_SPLIT_MULTI=1 ignored: it extends LAMINA_BATCH_SPLIT=1\n");
            } else {
                ver.set_batch_split_multi(true);
                std::fprintf(stderr, "lamina batch: multi-slot split windows on: three or four slots split into two "
                                     "groups of whole slot runs\n");
            }
        }
        // LAMINA_BATCH_CONCURRENT=1 (opt-in, with LAMINA_BATCH_SPLIT=1): the two slots' token groups of a split window
        // run side by side on the GPU, the second on streams and scratch of its own (docs/CONCURRENCY.md); every
        // token's arithmetic is unchanged.  The single-stream path (--spec-split) never reads it.
        if (lamina::core::Verifier::batch_concurrent_switch()) {
            if (!batch_split) {
                std::fprintf(stderr, "lamina batch: LAMINA_BATCH_CONCURRENT=1 ignored: it runs the token groups of "
                                     "LAMINA_BATCH_SPLIT=1 windows side by side\n");
            } else if (!ver.set_batch_concurrent(err)) {
                std::fprintf(stderr, "lamina batch: %s\n", err.c_str());
                return 1;
            } else {
                std::fprintf(stderr, "lamina batch: concurrent split windows on: the two slots' GPU work runs side by "
                                     "side, the second slot's on a lane of its own\n");
            }
        }
        // LAMINA_BATCH_STATS=1 (diagnostics only, default off; docs/FLASH_BATCH.md "Batch window counters"): per
        // active-slot count, the windows' split of time (pool, GPU wait, the rest), the host time between windows
        // (commit, drafts), the rows each CPU / VRAM / tier expert served, the pool's busy and steal shares and rate,
        // the window layouts, and the graph cache's misses, re-captures and evictions - stderr lines at each request's
        // end (core/batch_stats.hpp).  Nothing here changes scheduling, routing, residency, the graph cache or any
        // arithmetic.  Unset (anything but "1"): nothing is created, counted or printed.
        std::unique_ptr<lamina::core::BatchStats> bstats;
        std::unique_ptr<lamina::core::GraphLog> bgraphs;
        if (const char* sv = std::getenv("LAMINA_BATCH_STATS"); sv != nullptr && sv[0] == '1' && sv[1] == '\0') {
            bstats = std::make_unique<lamina::core::BatchStats>();
            bgraphs = std::make_unique<lamina::core::GraphLog>();
            drive.d.stats = true;
            pool.set_stats(true);
            ver.set_batch_stats(bgraphs.get());
            std::fprintf(stderr, "lamina batch: window counters on (LAMINA_BATCH_STATS=1): \"lamina batch stats\" lines "
                                 "at each request's end\n");
        }
        // LAMINA_BATCH_CYCLE=1 (opt-in; docs/FLASH_BATCH.md "Overlapped commit and drafts"): between two windows the
        // slots' drafts start first, each on its drafter's own stream, then the commit stages every slot from a block of
        // its own and waits once, and the drafts are taken after it (FlashBatchOps::draft_begin/draft_end below).  The
        // same kernels with the same inputs: every committed token, draft and printed line is unchanged.  Unset
        // (anything but "1"): nothing here runs, the commit waits per slot and the slots draft one after another.
        bool batch_cycle = false;
        if (const char* cv = std::getenv("LAMINA_BATCH_CYCLE"); cv != nullptr && cv[0] == '1' && cv[1] == '\0') {
            if (o.mtp.empty()) {
                std::fprintf(stderr, "lamina batch: LAMINA_BATCH_CYCLE=1 ignored: it overlaps the MTP drafts\n");
            } else if (!ver.set_batch_cycle(err)) {
                std::fprintf(stderr, "lamina batch: %s\n", err.c_str());
                return 1;
            } else {
                batch_cycle = true;
                std::fprintf(stderr, "lamina batch: overlapped cycle on: the slots' drafts run side by side and beside "
                                     "the commit, which waits once for all slots\n");
            }
        }
        // LAMINA_BATCH_NANSCAN=1 (diagnostics only, default off; docs/FLASH_BATCH.md "Finding a non-finite batch row"):
        // every pool call checks its FFN input rows and its CPU experts' rows for a non-finite value
        // (core/nan_scan.hpp), and a window whose logits or rows are non-finite prints one line: its layout, cut,
        // positions, the bad logit rows and the first non-finite pool row (layer, group, row, slot, and which side made
        // it).  Unset: nothing is read or printed.
        // (=2: also every window graph's stage checks, Verifier::set_stage_scan)
        const char* const nanscan_v = std::getenv("LAMINA_BATCH_NANSCAN");
        const bool stage_scan = nanscan_v != nullptr && nanscan_v[0] == '2' && nanscan_v[1] == '\0';
        const bool batch_nanscan = stage_scan || (nanscan_v != nullptr && nanscan_v[0] == '1' && nanscan_v[1] == '\0');
        // LAMINA_BATCH_NAN_RECOVER=1 (opt-in, default off; docs/FLASH_BATCH.md "Recovering from a non-finite batch
        // window"): a window whose logits are non-finite commits nothing, and every slot of it ends ("nonfinite", not
        // engine_fatal: FlashBatchOps::nonfinite_recoverable) for the server to run each request again from its
        // prompt.  It is never continued from a replay: the replays (NanRecovery::kReplays, from the state put back by
        // Verifier::restore_batch_state) only tell a transient fault from a persistent one in the log.  Bounded: a
        // second non-finite window within NanRecovery::kSpacing windows, or one where every slot of two or more is
        // non-finite, fails closed as without the switch.  Unset (anything but "1"): every non-finite window fails
        // closed.
        const bool nan_recover = [] {
            const char* v = std::getenv("LAMINA_BATCH_NAN_RECOVER");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        lamina::program::NanRecovery recov;
        // LAMINA_BATCH_NAN_FALLBACK=1 (opt-in, with LAMINA_BATCH_NAN_RECOVER=1; docs/CONCURRENCY.md "Falling back to
        // one lane"): a non-finite window that ran on two lanes also turns the lanes off for the rest of the process
        // (Verifier::batch_one_lane): every later split window runs both groups on one lane, the path whose output
        // the fault run's arms with LAMINA_BATCH_CONCURRENT off matched.  Counted in each BDONE (nan_fallbacks=) for the
        // server's /v1/status.  Unset: no fallback.
        const bool nan_fallback = [&] {
            const char* v = std::getenv("LAMINA_BATCH_NAN_FALLBACK");
            const bool on = v != nullptr && v[0] == '1' && v[1] == '\0';
            if (on && !nan_recover)
                std::fprintf(stderr, "lamina batch: LAMINA_BATCH_NAN_FALLBACK=1 ignored: it needs LAMINA_BATCH_NAN_RECOVER=1\n");
            return on && nan_recover;
        }();
        int64_t nan_fallbacks = 0;
        if (nan_fallback)
            std::fprintf(stderr, "lamina batch: non-finite fallback on (LAMINA_BATCH_NAN_FALLBACK=1): a non-finite window "
                                 "on two lanes turns the lanes off for the rest of the process%s\n",
                         ver.batch_concurrent() ? "" : " (the lanes are off already: LAMINA_BATCH_CONCURRENT is not on)");
        if (nan_recover) {
            if (!ver.set_batch_recover(err)) {
                std::fprintf(stderr, "lamina batch: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "lamina batch: non-finite recovery on (LAMINA_BATCH_NAN_RECOVER=1): a non-finite window "
                                 "ends every slot of it for the server to run again (%d diagnostic replays, discarded); "
                                 "again within %lld windows fails closed\n",
                         lamina::program::NanRecovery::kReplays, (long long) lamina::program::NanRecovery::kSpacing);
        }
        if (batch_nanscan) {
            drive.d.nanscan = true;
            std::fprintf(stderr, "lamina batch: non-finite scan on (LAMINA_BATCH_NANSCAN=%s): FFN input and CPU expert "
                                 "rows checked in every pool call%s\n", stage_scan ? "2" : "1",
                         stage_scan ? ", and every layer's stages in the window graphs" : "");
        }
        if (stage_scan && !ver.set_stage_scan(err)) {
            std::fprintf(stderr, "lamina batch: %s\n", err.c_str());
            return 1;
        }
        drive.d.plan = ver.plan_sink(); drive.d.host_res = ver.residency();
        drive.d.pcie_num = std::clamp((int) (o.pcie_frac * 256.0 + 0.5), 0, 256);
        ver.set_pcie_share(drive.d.pcie_num > 0);
        if (o.adapt_every > 0 && o.adapt_swaps > 0)
            drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        std::vector<std::vector<float>> images((size_t) o.batch);
        std::vector<std::vector<const float*>> image_rows((size_t) o.batch);
        std::vector<const lamina::program::FlashRequest*> requests((size_t) o.batch, nullptr);
        std::vector<float*> draft_rows((size_t) o.batch, nullptr);
        int32_t* histories = nullptr;
        if (cudaMalloc((void**) &histories, (size_t) o.batch * 8 * 4096 * sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "lamina batch: every slot's penalty rows must fit before READY\n"); return 1;
        }
        at_exit.undo.push_back([histories] { cudaFree(histories); });
        // Batch MTP drafts up to --spec - 1 tokens per slot; the scheduler shares the eight-row window fairly.
        static_assert(lamina::program::FlashSlot::kMaxDrafts == lamina::kernels::kVerifyMaxT - 1,
                      "a slot's token and its drafts must fit one verify window");
        const int batch_drafts = std::clamp(o.spec - 1, 1, lamina::program::FlashSlot::kMaxDrafts);
        if (!o.mtp.empty()) for (int b = 0; b < o.batch; ++b) {
            if (cudaMalloc((void**) &draft_rows[(size_t) b], (size_t) o.max_window() * g.hc * g.n_embd * sizeof(float)) != cudaSuccess) {
                std::fprintf(stderr, "lamina batch: every slot's MTP row staging must fit before READY\n"); return 1;
            }
            const auto p = draft_rows[(size_t) b]; at_exit.undo.push_back([p] { cudaFree(p); });
            if (!batch_mtp[(size_t) b]->bind(wt, &native_head, p, err)) {
                std::fprintf(stderr, "lamina batch: slot %d drafter: %s\n", b, err.c_str()); return 1;
            }
            batch_mtp[(size_t) b]->set_max_drafts(batch_drafts);
        }
        int64_t batch_round = 0;
        std::vector<int> nonfinite_slots;
        lamina::program::FlashBatchOps ops;
        ops.nonfinite_slots = [&] { return nonfinite_slots; };
        // Per-request decode-stage figures (diagnostics only): each verify window's wall time, CPU expert pool time,
        // host wait for the GPU ring, CPU-computed vs routed expert entries and expert-cache hits/lookups. A window
        // shared by two slots counts for both. Reported on the slot's BDONE line.
        struct SlotStage { int64_t windows = 0, cpu_experts = 0, routed = 0, hits = 0, lookups = 0;
                           double window_ms = 0, pool_ms = 0, wait_ms = 0; };
        std::vector<SlotStage> slot_stage((size_t) o.batch);
        ops.report = [&](int b) {
            const SlotStage& x = slot_stage[(size_t) b];
            char line[384];
            std::snprintf(line, sizeof line, "batch_windows=%lld window_ms=%.3f pool_ms=%.3f verify_wait_ms=%.3f "
                          "cpu_experts=%lld routed_experts=%lld expert_hits=%lld expert_lookups=%lld",
                          (long long) x.windows, x.window_ms, x.pool_ms, x.wait_ms, (long long) x.cpu_experts,
                          (long long) x.routed, (long long) x.hits, (long long) x.lookups);
            std::string out(line);
            if (nan_fallback) out += " nan_fallbacks=" + std::to_string(nan_fallbacks);   // (LAMINA_BATCH_NAN_FALLBACK)
            if (lamina::core::SelStats* sst = ver.sel_stats())   // LAMINA_KV_SEL_STATS=1: this request's selections
                std::fputs(lamina::core::SelStats::lines(b, sst->take(b), sst->near()).c_str(), stderr);
            if (bstats) {   // LAMINA_BATCH_STATS=1: the windows since the last request's end (the BDONE line is unchanged)
                const std::string s = bstats->take_lines();
                if (!s.empty()) {
                    std::fputs(s.c_str(), stderr);
                    std::fputs(bgraphs->line(bstats->seq(), ver.slot_graphs()).c_str(), stderr);
                }
            }
            return out;
        };
        // LAMINA_BATCH_STATS=1: when the last window ended, its active slots, and whether a prompt chunk ran since
        // (then the next window's gap is a prompt read's, not counted): core::BatchGapClock
        lamina::core::BatchGapClock stats_gap;
        double stats_drafted = 0;   // the slot drafters' summed draft ms when the last window started
        // LAMINA_BATCH_TURN_REUSE=1 (opt-in; text only; not with the elastic K/V): every slot keeps up to
        // LAMINA_BATCH_TURN_REUSE_DEPTH (1 to 4, default 1) turn checkpoints - its sessions' fixed-size state (session_ckpt_*: every GDN layer's recurrence and conv history,
        // each QSA indexer's raw tail, spare key, open block's pooled row and block position, the PLE history and token
        // window: 112.6 MiB on Flash-Next) at the last <|im_start|> of a prompt it read - in host buffers allocated
        // here, before READY.  A later request that agrees with the slot's held tokens up to one (and has the
        // <|im_start|> there) restores it and reads only from there: a chat's next turn re-reads its own turn, not the
        // conversation.  The K/V cells below it (the model's, the indexer's closed blocks, the drafter's) are the ones
        // the slot holds; nothing else of a sequence survives a token.  FlashBatchServe decides where (flash_batch.hpp).
        // A depth of 2 keeps the previous turn's checkpoint too (an edited last message, a retry), at twice the RAM.
        // Unset (anything but "1"): nothing here is allocated or printed and the scheduler runs as without the patch.
        struct TurnReuse {
            int depth = 0;
            uint64_t bytes = 0;
            std::vector<std::array<void*, 4>> host;      // [slot][buffer]: a session checkpoint
            std::vector<std::array<int64_t, 4>> pos;     // the position each holds (0: none)
            std::vector<int64_t> draft_from;             // per slot: the lowest drafter cell its stream wrote
            std::vector<bool> reading;                   // per slot: a resumed or restored read, its first chunk to come
        } turn;
        // the drafter's first cell for the request bound to slot b (set_prompt_len): below it no position it reaches looks
        auto draft_first = [&](int b) -> int64_t {
            return o.mtp.empty() ? 0 : std::max<int64_t>(0, batch_mtp[(size_t) b]->prompt_first_cell());
        };
        if (const char* tv = std::getenv("LAMINA_BATCH_TURN_REUSE"); tv != nullptr && tv[0] == '1' && tv[1] == '\0') {
            int depth = 1;
            if (const char* dv = std::getenv("LAMINA_BATCH_TURN_REUSE_DEPTH"); dv != nullptr && dv[0] != '\0') {
                depth = std::atoi(dv);
                if (depth < 1 || depth > 4) {
                    std::fprintf(stderr, "lamina batch: LAMINA_BATCH_TURN_REUSE_DEPTH takes 1 to 4; 1\n");
                    depth = 1;
                }
            }
            if (kvg.on) {
                std::fprintf(stderr, "lamina batch: LAMINA_BATCH_TURN_REUSE is off with the elastic K/V (LAMINA_BATCH_KV_GROW)\n");
            } else {
                turn.bytes = lamina::core::session_ckpt_bytes(g);
                turn.host.assign((size_t) o.batch, {});
                turn.pos.assign((size_t) o.batch, {});
                turn.draft_from.assign((size_t) o.batch, 0);
                turn.reading.assign((size_t) o.batch, false);
                // pinned where the driver allows (a restore is one H2D copy), else pageable: slower copies, same bytes
                int pinned = 0, pageable = 0;
                for (int b = 0; b < o.batch; ++b)
                    for (int k = 0; k < depth; ++k) {
                        void* p = nullptr;
                        if (cudaMallocHost(&p, (size_t) turn.bytes) == cudaSuccess) {
                            ++pinned;
                            at_exit.undo.push_back([p] { cudaFreeHost(p); });
                        } else {
                            (void) cudaGetLastError();
                            p = std::malloc((size_t) turn.bytes);
                            if (p == nullptr) {
                                std::fprintf(stderr, "lamina batch: every slot's turn checkpoints must fit before READY\n");
                                return 1;
                            }
                            ++pageable;
                            at_exit.undo.push_back([p] { std::free(p); });
                        }
                        turn.host[(size_t) b][(size_t) k] = p;
                    }
                turn.depth = depth;
                std::fprintf(stderr, "lamina batch: turn reuse on: %d checkpoint(s) of %.1f MiB per slot, %.1f MiB for %d "
                                     "slots (%d pinned, %d pageable)\n", depth, (double) turn.bytes / 1048576.0,
                             (double) turn.bytes * depth * o.batch / 1048576.0, o.batch, pinned, pageable);
            }
        }
        ops.prepare = [&](int b, const lamina::program::FlashRequest& r, std::string& e) {
            slot_stage[(size_t) b] = SlotStage{};
            if (!r.image_file.empty() && !o.vision) { e = "vision was not enabled"; return false; }
            auto& session = *batch_sessions[(size_t) b];
            requests[(size_t) b] = &r;
            auto& rows = image_rows[(size_t) b]; rows.assign(r.prompt.size(), nullptr);
            auto& img = images[(size_t) b]; img.clear();
            if (o.vision) {
                std::vector<int32_t> positions(mrope_host.size());
                auto put = [&](int64_t cell, int64_t t, int64_t h, int64_t w) {
                    positions[(size_t) cell * 3] = (int32_t) t;
                    positions[(size_t) cell * 3 + 1] = (int32_t) h;
                    positions[(size_t) cell * 3 + 2] = (int32_t) w;
                };
                std::vector<lamina::program::VisionImage> records;
                if (!r.image_file.empty()) {
                    e = lamina::program::read_vision_records(r.image_file, g.n_embd, img, records);
                    if (!e.empty()) return false;
                }
                int64_t i = 0, p = 0; size_t k = 0;
                while (i < (int64_t) r.prompt.size()) {
                    if (r.prompt[(size_t) i] != 248056 || r.image_file.empty()) { put(i++, p, p, p); ++p; continue; }
                    if (k >= records.size()) { e = "more image tokens than image records"; return false; }
                    const auto& im = records[k++];
                    if (im.n > (int64_t) r.prompt.size() - i) { e = "image rows exceed prompt"; return false; }
                    for (int64_t j = 0; j < im.n; ++j) {
                        if (r.prompt[(size_t) (i + j)] != 248056) { e = "image grid does not match image tokens"; return false; }
                        put(i + j, p, p + j / im.nx, p + j % im.nx);
                        rows[(size_t) (i + j)] = img.data() + im.off + (size_t) j * g.n_embd;
                    }
                    i += im.n; p += std::max(im.nx, im.ny);
                }
                if (k != records.size() || (!r.image_file.empty() && r.prompt.back() == 248056)) {
                    e = "image records mismatch, or prompt ends with image"; return false;
                }
                for (int64_t c = i; c < (int64_t) positions.size() / 3; ++c) put(c, p + c - i, p + c - i, p + c - i);
                if (cudaMemcpy((void*) session.mrope, positions.data(), positions.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    e = "slot vision position upload failed"; return false;
                }
            }
            // LAMINA_KV_ZERO_BOUNDED: the host tier below the cells written since the last reset, the rest whole
            const int64_t dirty = session.kv_dirty;
            const auto z0 = std::chrono::steady_clock::now();
            if (kv_zero_bounded) lamina::core::session_zero_bounded(session, g, nullptr, main_cs);
            else lamina::core::session_zero(session, g, nullptr, main_cs);
            if (cudaStreamSynchronize(main_stream) != cudaSuccess) { e = "slot reset failed"; return false; }
            if (kv_zero_bounded)
                std::fprintf(stderr, "lamina batch: slot %d reset, its host-tier K/V zeroed below cell %lld (%.1f ms)\n", b,
                             dirty == INT64_MAX ? (long long) o.max_context : (long long) dirty,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - z0).count());
            if (!o.mtp.empty()) { batch_mtp[(size_t) b]->set_prompt_len((int64_t) r.prompt.size()); batch_mtp[(size_t) b]->set_sampling(r.sampling); }
            if (turn.depth > 0) {   // the read from 0 writes the drafter's cells from its first on
                turn.draft_from[(size_t) b] = draft_first(b);
                turn.reading[(size_t) b] = false;
            }
            return true;
        };
        // LAMINA_BATCH_SLOT_RESUME=1: a request whose prompt extends exactly what the slot's sessions hold (the fed
        // tokens of its last text-only request, FlashBatchServe keeps them) continues those sessions: no reset, only
        // the rest of the prompt is read. The server promotes a lone request into a slot with its prompt and what it
        // generated; without this the slot read all of it again (253,947 tokens in one test). The K/V, the GDN state, the
        // indexer and the drafter's K/V are the ones the stream was decoding with. Text only: identity positions.
        if (const char* rv = std::getenv("LAMINA_BATCH_SLOT_RESUME"); rv != nullptr && rv[0] == '1' && rv[1] == '\0' && !kvg.on)
            ops.resume = [&](int b, const lamina::program::FlashRequest& r, std::string& e) {
                slot_stage[(size_t) b] = SlotStage{};
                if (!r.image_file.empty()) { e = "a resumed slot takes text only"; return false; }
                requests[(size_t) b] = &r;
                image_rows[(size_t) b].assign(r.prompt.size(), nullptr);
                images[(size_t) b].clear();
                if (!o.mtp.empty()) {
                    batch_mtp[(size_t) b]->set_prompt_len((int64_t) r.prompt.size());
                    batch_mtp[(size_t) b]->set_sampling(r.sampling);
                }
                if (turn.depth > 0) turn.reading[(size_t) b] = true;
                return true;
            };
        // LAMINA_PREFILL_TIMING=1 (counters only; prefill::PrefillTiming): after each prompt chunk, a stderr line with
        // where its time went (take, run, refill; the GPU's dense steps, experts, gaps and idle at the safe points; the
        // host's waits and windows; copies ahead landing late).  Nothing scheduled, read or computed changes.  Unset
        // (anything but "1"): no event, no clock, no line.
        static const bool prompt_timing = [] {
            const char* v = std::getenv("LAMINA_PREFILL_TIMING");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        prefill.timing.on = prompt_timing;
        if (prompt_timing)
            std::fprintf(stderr, "lamina batch: prompt chunk timing on (LAMINA_PREFILL_TIMING=1): a \"timing\" line after "
                                 "each chunk\n");
        ops.prefill = [&](int b, int64_t from, int64_t n, std::string& e) {
            stats_gap.prompt();   // LAMINA_BATCH_STATS: the next window's gap holds this chunk (not counted)
            const auto pt0 = Clock::now();   // LAMINA_PREFILL_TIMING (read only when it is on)
            if (kvg_failed) { e = "the elastic K/V failed earlier; the expert tier may be half-changed"; return false; }
            if (turn.depth > 0 && turn.reading[(size_t) b]) {
                // a resumed or restored read's first chunk: the drafter writes its cells from max(from, its first); one
                // whose first is past `from` leaves [from, first) as the stream before had them, so its own start counts
                turn.reading[(size_t) b] = false;
                if (const int64_t first = draft_first(b); first > from) turn.draft_from[(size_t) b] = first;
            }
            if (kvg.on && from == 0) {
                // room for this slot's prompt before its first cell is written (the decode grows it further); a K/V far
                // longer than the request is given back after two such requests in a row on this slot - an agent's
                // short side requests between the turns of a long conversation would otherwise shrink and regrow it
                const int64_t want = (int64_t) requests[(size_t) b]->prompt.size() + 256;
                int& short_run = kvg.slot_short[(size_t) b];
                const int64_t have = kvg.slot_cells[(size_t) b];
                bool ok = true;
                if (want > have) {
                    short_run = 0;
                    ok = kvg_ensure(want, b);
                    if (!ok) e = "the K/V cannot grow to this prompt: no VRAM is left";
                } else if (have >= std::max<int64_t>(kvg.step, (want + kvg.step - 1) / kvg.step * kvg.step) + 2 * kvg.step) {
                    ok = ++short_run < 2 || kvg_trim(want, b);
                    if (!ok) e = "the K/V could not give its VRAM back to the expert cache";
                } else {
                    short_run = 0;
                }
                if (!ok) { kvg_failed = true; return false; }
            }
            auto& session = *batch_sessions[(size_t) b];
            lamina::kernels::mrope_table_set(session.mrope);
            if (!prefill.set_session(session, e)) return false;
            prefill.draft = o.mtp.empty() ? nullptr : batch_mtp[(size_t) b];
            prefill.embd_rows = requests[(size_t) b]->image_file.empty() ? nullptr : image_rows[(size_t) b].data();
            if (!drive.join_adapt()) { e = "batch adaptive refill failed"; return false; }
            tier.apply_pending(true); for (TierSlot& t : tiers) t.adapt.apply_pending(true);
            // LAMINA_KV_FAR_STAGE: a chunk the stage does not pay for (within the near tier, or a few tokens on a long
            // history) runs in place, so its loan leaves the stage out
            prefill.set_kv_stage(lamina::prefill::kv_stage_pays(from, n));
            if (!pbuf.take(n, e)) return false;
            if (kvg.on && pbuf.lend && pbuf.loan.first >= 0 && pbuf.loan.first < kvg.top && kvg.lo < kvg.top) {
                e = "the prompt path's loan reached the slots the elastic K/V took (a bug: unset LAMINA_BATCH_KV_GROW)";
                return false;
            }
            prefill.clear_routed();
            const auto pt1 = Clock::now();
            const bool ok = prefill.run(requests[(size_t) b]->prompt.data() + from, n, from, e);
            const auto pt2 = Clock::now();
            const bool refilled = pbuf.give_back(*srcp, e);
            add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
            if (prompt_timing) {
                const lamina::prefill::PrefillTiming& t = prefill.timing;
                auto msd = [](Clock::time_point a, Clock::time_point z) {
                    return std::chrono::duration<double, std::milli>(z - a).count();
                };
                const auto pt3 = Clock::now();
                const double idle = t.idle_sub_ms + t.idle_edge_ms;
                std::fprintf(stderr, "lamina batch: slot %d prompt chunk %lld+%lld timing: %.1f ms = take %.1f + run %.1f + "
                             "refill %.1f | GPU: dense %.1f experts %.1f gaps %.1f tail %.1f, idle at %lld wanted points "
                             "%.1f (sub-chunk %.1f, layer and expert %.1f) | host: point waits %.1f, windows %.1f, "
                             "bubbles %.1f, routing waits %.1f | copies ahead late %.1f over %lld layers\n",
                             b, (long long) from, (long long) n, msd(pt0, pt3), msd(pt0, pt1), msd(pt1, pt2), msd(pt2, pt3),
                             t.mixer_ms, t.experts_ms, t.gap_ms, t.tail_ms, (long long) t.points, idle, t.idle_sub_ms,
                             t.idle_edge_ms, t.point_wait_ms, t.between_ms, std::max(0.0, idle - t.between_ms),
                             t.route_wait_ms, t.copy_late_ms, (long long) t.layers);
                prefill.timing.clear();
            }
            return ok && refilled;
        };
        ops.decode = [&](const int* rows, int n, const int32_t* tokens, const int64_t* positions,
                         const std::vector<lamina::program::FlashSlot>& slots, int32_t* out, std::string& e) {
            nonfinite_slots.clear();
            if (kvg_failed) { e = "the elastic K/V failed earlier; the expert tier may be half-changed"; return false; }
            if (kvg.on) for (int t = 0; t < n;) {   // (a slot's rows are contiguous)
                const int a = t++, b = rows[a];
                int64_t last = positions[a];
                while (t < n && rows[t] == b) last = std::max<int64_t>(last, positions[t++]);
                if (!kvg_ensure(last + 1 + 64, b)) {
                    kvg_failed = true;
                    e = "the K/V cannot grow for this slot's next window: no VRAM is left";
                    return false;
                }
            }
            for (int t = 0; t < n;) {
                const int a = t++, b = rows[a]; while (t < n && rows[t] == b) ++t;
                const auto& s = slots[(size_t) b]; const int h = s.request.sampling.penalty_last_n;
                int32_t* dh = histories + (size_t) b * 8 * 4096;
                if (h > 0) {
                    std::vector<int32_t> host((size_t) (t - a) * h);
                    lamina::kernels::penalty_rows(s.history.data(), (int64_t) s.history.size(), tokens + a, t - a, h, host.data());
                    if (cudaMemcpy(dh, host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                        e = "slot penalty history upload failed"; return false;
                    }
                }
                ver.set_slot_sampling(b, s.request.sampling, h > 0 ? dh : nullptr, h);
            }
            drive.d.layers = drive.d.experts = 0; drive.d.failed = false;
            drive.pos = positions[0];
            drive_window(&drive, n);
            drive.adapt_next = !drive.frozen && !drive.d.usage.empty() && ((batch_round + 1) % o.adapt_every) == 0;
            drive.flush_next = !drive.frozen && !drive.d.usage.empty() && ((batch_round + 2) % o.adapt_every) == 0;
            const auto stage_t0 = std::chrono::steady_clock::now();
            const double pool0 = drive.cpu_ms, wait0 = ver.ms_wait;
            const int64_t miss0 = drive.d.multi_misses, entry0 = drive.d.multi_entries,
                          hit0 = drive.d.cache_hits + drive.d.tier_entries, look0 = hit0 + drive.d.cache_refused;
            // LAMINA_BATCH_STATS=1: the host time since the last window ended (its commit, the drafts, the scheduler,
            // this window's set-up), when no prompt chunk ran in between and the engine was not idle (a gap of more
            // than BatchGapClock::kIdleMs is a pause between requests, not counted); then the pool's counters before
            // the window
            lamina::core::BatchWindow sw;
            int64_t calls0 = 0, parts0 = 0, stolen0 = 0, bytes0 = 0;
            uint64_t busy0 = 0, spin0 = 0, phase0 = 0;
            int64_t nt0[4][9] = {};
            if (bstats) {
                double drafted = 0;   // every slot drafter's draft time so far (MtpDrafter::draft)
                if (!o.mtp.empty())
                    for (int b = 0; b < o.batch; ++b) drafted += batch_mtp[(size_t) b]->ms_draft;
                const double gap = stats_gap.gap_ms(stage_t0);
                if (gap >= 0) {
                    bstats->add_gap(stats_gap.slots(), gap);
                    bstats->add_draft(stats_gap.slots(), drafted - stats_drafted);
                }
                stats_drafted = drafted;
                calls0 = drive.calls;
                parts0 = (int64_t) pool.numa_parts();
                stolen0 = (int64_t) pool.numa_stolen();
                bytes0 = pool.multi_bytes;
                busy0 = pool.busy_ns();
                spin0 = pool.spin_ns();
                phase0 = pool.phase_ns();
                std::memcpy(nt0, drive.d.stat_nt, sizeof nt0);
            }
            int64_t nan_calls0 = drive.calls;   // LAMINA_BATCH_NANSCAN: this window's first pool call
            if (batch_nanscan) { drive.d.nan_kind = 0; drive.nan_call = -1; }
            if (nan_recover && !ver.save_batch_state(rows, n, e)) return false;   // (what the window writes in place)
            const bool ok = ver.run_slot_rows(rows, n, tokens, positions, &drive_pool_multi, &drive, out, e);
            if (ok) {
                const auto stage_t1 = std::chrono::steady_clock::now();
                const double window_ms = std::chrono::duration<double, std::milli>(stage_t1 - stage_t0).count();
                const int64_t hit1 = drive.d.cache_hits + drive.d.tier_entries, look1 = hit1 + drive.d.cache_refused;
                int runs = 0;
                for (int t = 0; t < n;) {
                    const int a = t++, b = rows[a]; while (t < n && rows[t] == b) ++t;
                    ++runs;
                    SlotStage& x = slot_stage[(size_t) b];
                    ++x.windows; x.window_ms += window_ms; x.pool_ms += drive.cpu_ms - pool0; x.wait_ms += ver.ms_wait - wait0;
                    x.cpu_experts += drive.d.multi_misses - miss0; x.routed += drive.d.multi_entries - entry0;
                    x.hits += hit1 - hit0; x.lookups += look1 - look0;
                }
                if (bstats) {
                    sw.slots = runs;
                    sw.rows = n;
                    sw.groups = ver.last_batch_groups();
                    sw.cut = ver.last_batch_cut();
                    sw.window_ms = window_ms;
                    sw.pool_ms = drive.cpu_ms - pool0;
                    sw.wait_ms = ver.ms_wait - wait0;
                    sw.rings = drive.calls - calls0;
                    sw.cpu_experts = drive.d.multi_misses - miss0;
                    for (int dv = 0; dv < 4; ++dv)
                        for (int c = 0; c < 9; ++c) sw.hist.n[dv][c] = drive.d.stat_nt[dv][c] - nt0[dv][c];
                    sw.busy_ms = (double) (pool.busy_ns() - busy0) / 1e6;
                    sw.spin_ms = (double) (pool.spin_ns() - spin0) / 1e6;
                    sw.phase_ms = (double) (pool.phase_ns() - phase0) / 1e6;
                    sw.threads = pool.draining_threads();
                    sw.parts = (int64_t) pool.numa_parts() - parts0;
                    sw.stolen = (int64_t) pool.numa_stolen() - stolen0;
                    sw.bytes = pool.multi_bytes - bytes0;
                    bstats->add_window(sw);
                    stats_gap.ended(stage_t1, runs);
                }
            }
            ++batch_round;
            if (!drive.join_adapt()) { e = "batch adaptive refill failed"; return false; }
            if (!ok || drive.d.failed) { if (drive.d.failed && drive.d.fail) e = drive.d.fail; return false; }
            std::vector<int> bad_rows = ver.nonfinite_rows(n);
            for (const int row : bad_rows) {
                const int slot = rows[row];
                if (std::find(nonfinite_slots.begin(), nonfinite_slots.end(), slot) == nonfinite_slots.end())
                    nonfinite_slots.push_back(slot);
            }
            auto print_scan = [&] {
            if (batch_nanscan && (!bad_rows.empty() || drive.d.nan_kind != 0)) {
                // the window (rows, cut, positions), its non-finite logit rows, and the first non-finite pool row:
                // ring k of a window of G groups is layer k / G, group k % G, whose rows start at 0 or the cut
                const int G = ver.last_batch_groups(), cut = ver.last_batch_cut();
                std::string line = "lamina batch nanscan: window " + std::to_string(batch_round - 1) + " rows [";
                for (int t = 0; t < n; ++t) line += (t ? "," : "") + std::to_string(rows[t]);
                line += "] positions [";
                for (int t = 0; t < n; ++t) line += (t ? "," : "") + std::to_string(positions[t]);
                line += "] groups " + std::to_string(G) + " cut " + std::to_string(cut) + "; non-finite logit rows [";
                for (size_t i = 0; i < bad_rows.size(); ++i) line += (i ? "," : "") + std::to_string(bad_rows[i]);
                line += "]; ";
                if (drive.d.nan_kind == 0) {
                    line += "no non-finite FFN input or CPU expert row in the pool (look after it: the GPU tier's rows, "
                            "the main GPU's experts and combine, the head)";
                } else {
                    const int64_t ring = drive.nan_call - nan_calls0;
                    const int grp = G == 2 ? (int) (ring % 2) : 0;
                    const int row = (grp == 1 ? cut : 0) + drive.d.nan_token;
                    line += "first non-finite pool row: layer " + std::to_string(drive.d.nan_layer) + " group " +
                            std::to_string(grp) + " row " + std::to_string(row);
                    if (row >= 0 && row < n)
                        line += " (slot " + std::to_string(rows[row]) + ", position " + std::to_string(positions[row]) + ")";
                    line += drive.d.nan_kind == 1 ? ": its FFN input, as the GPU's mixer and router made it"
                                                  : ": CPU expert " + std::to_string(drive.d.nan_expert) + "'s output";
                }
                if (stage_scan) line += " | " + ver.stage_report(n);   // (LAMINA_BATCH_NANSCAN=2)
                std::fprintf(stderr, "%s\n", line.c_str());
            }
            };
            print_scan();   // (LAMINA_BATCH_NANSCAN: the first non-finite window's evidence, before any replay)
            if (!nonfinite_slots.empty() && nan_recover) {
                // LAMINA_BATCH_NAN_RECOVER: the window again, from the state it started from (NanRecovery's rule)
                int window_slots = 0;
                for (int t = 0; t < n; ++t) window_slots += t == 0 || rows[t] != rows[t - 1] ? 1 : 0;
                std::string line;
                const auto outcome = recov.after_nonfinite(batch_round - 1, window_slots, nonfinite_slots,
                    [&] { return ver.restore_batch_state(e); },
                    [&] {
                        drive.d.layers = drive.d.experts = 0; drive.d.failed = false;
                        drive_window(&drive, n);
                        drive.adapt_next = drive.flush_next = false;   // (the first run's tail ranked already)
                        nan_calls0 = drive.calls;
                        if (batch_nanscan) { drive.d.nan_kind = 0; drive.nan_call = -1; }
                        const bool rok = ver.run_slot_rows(rows, n, tokens, positions, &drive_pool_multi, &drive, out, e);
                        if (!drive.join_adapt()) { e = "batch adaptive refill failed"; return false; }
                        if (!rok || drive.d.failed) { if (drive.d.failed && drive.d.fail) e = drive.d.fail; return false; }
                        return true;
                    },
                    [&] {
                        bad_rows = ver.nonfinite_rows(n);
                        std::vector<int> slots;
                        for (const int row : bad_rows)
                            if (std::find(slots.begin(), slots.end(), rows[row]) == slots.end()) slots.push_back(rows[row]);
                        print_scan();   // (each non-finite replay's evidence too)
                        return slots;
                    },
                    line);
                if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
                if (outcome == lamina::program::NanRecovery::Outcome::error) {
                    nonfinite_slots.clear();   // an ordinary error now, not a numerical one
                    return false;
                }
                // end_window or fail_closed: the window fails with its first run's non-finite slots; on end_window the
                // scheduler (nonfinite_recoverable) ends every slot of it, nothing of the window is committed
                if (outcome == lamina::program::NanRecovery::Outcome::end_window && nan_fallback) {
                    if (ver.last_window_concurrent() && !ver.batch_one_lane_on()) {
                        // LAMINA_BATCH_NAN_FALLBACK: the lanes off for good; the ended slots' requests run again there
                        const int dropped = ver.batch_one_lane();
                        ++nan_fallbacks;
                        std::fprintf(stderr, "lamina batch fallback: window %lld was non-finite on two lanes: every "
                                             "split window runs on one lane from now on (LAMINA_BATCH_NAN_FALLBACK; %d "
                                             "layout graphs dropped, captured again on one lane); its slots run again "
                                             "from their prompts\n", (long long) (batch_round - 1), dropped);
                    } else {
                        std::fprintf(stderr, "lamina batch fallback: window %lld was non-finite on %s: no fallback left "
                                             "(LAMINA_BATCH_NAN_FALLBACK); its slots run again from their prompts\n",
                                     (long long) (batch_round - 1),
                                     ver.batch_one_lane_on() ? "one lane, after the fallback" : "one lane");
                    }
                }
            }
            if (!nonfinite_slots.empty()) { e = "non-finite batch logits; refusing to continue poisoned state"; return false; }
            return true;
        };
        if (nan_recover) ops.nonfinite_recoverable = [&] { return recov.take_end(); };
        ops.commit = [&](const int* keep, std::string& e) {
            if (!bstats) return ver.commit_slot_prefixes(keep, e);
            const Clock::time_point c0 = Clock::now();   // LAMINA_BATCH_STATS=1: the window's commit, timed
            const bool ok = ver.commit_slot_prefixes(keep, e);
            bstats->add_commit(stats_gap.slots(), std::chrono::duration<double, std::milli>(Clock::now() - c0).count());
            return ok;
        };
        // LAMINA_PREFILL_YIELD_MS=Q (opt-in; docs/FLASH_BATCH.md): while slots decode, a prompt chunk gives them a window
        // at its safe points (Prefill::between: layer, sub-chunk and expert-phase boundaries) once their last one is Q ms
        // old.  The chunk is the one the scheduler cut, read by the same ops.prefill: same launches, order and inputs.
        // The window runs while the prompt path holds its loan of expert-cache slots (marked not resident by
        // SlotLoan::lend), so it computes those experts on the CPU, which --expert-math exact makes bit-identical; the
        // tiers move nothing meanwhile (Drive::frozen).  Refused (off) without exact expert math, with the elastic K/V,
        // and with the prompt path's second-GPU share, helpers or split, whose other GPUs this does not wait for.
        // Unset: ops.prefill_yield stays empty and FlashBatchServe calls ops.prefill as before.
        if (const char* yv = std::getenv("LAMINA_PREFILL_YIELD_MS"); yv != nullptr && yv[0] != '\0') {
            char* end = nullptr;
            const double q = std::strtod(yv, &end);
            const char* why = !(end != yv && *end == '\0' && std::isfinite(q) && q > 0) ? "takes a positive number of ms"
                              : o.expert_math != "exact" ? "needs --expert-math exact"
                              : kvg.on ? "is off with the elastic K/V (LAMINA_BATCH_KV_GROW)"
                              : pbuf.offload != nullptr || pbuf.help || pbuf.split != nullptr
                                  ? "is off with the prompt path's second-GPU share, helpers or --prompt-split"
                                  : nullptr;
            if (why != nullptr) {
                std::fprintf(stderr, "lamina batch: LAMINA_PREFILL_YIELD_MS %s; prompt chunks run whole\n", why);
            } else {
                ops.prefill_yield.ms = q;
                // LAMINA_PREFILL_YIELD_WINDOWS=N (1 to 64, default 1): up to N windows at a safe point where one is due;
                // LAMINA_PREFILL_YIELD_SHARE=p (0 < p < 1): the second and later only while the chunk's windows took
                // less than p of its time so far.  Scheduling only: the same windows, run sooner (FlashBatchOps::Yield).
                if (const char* wv = std::getenv("LAMINA_PREFILL_YIELD_WINDOWS"); wv != nullptr && wv[0] != '\0') {
                    char* wend = nullptr;
                    const long w = std::strtol(wv, &wend, 10);
                    if (wend != wv && *wend == '\0' && w >= 1 && w <= 64) ops.prefill_yield.windows = (int) w;
                    else std::fprintf(stderr, "lamina batch: LAMINA_PREFILL_YIELD_WINDOWS takes 1 to 64; 1\n");
                }
                if (const char* pv = std::getenv("LAMINA_PREFILL_YIELD_SHARE"); pv != nullptr && pv[0] != '\0') {
                    char* pend = nullptr;
                    const double p = std::strtod(pv, &pend);
                    if (pend != pv && *pend == '\0' && std::isfinite(p) && p > 0 && p < 1) ops.prefill_yield.share = p;
                    else std::fprintf(stderr, "lamina batch: LAMINA_PREFILL_YIELD_SHARE takes 0 < p < 1; off\n");
                }
                // LAMINA_PREFILL_YIELD_COPY_FIRST=1: a layer's copies ahead are queued before the window at its start, so
                // they land during it (Prefill::Between::after_copies).  Timing only: the same copies, earlier.
                static const bool yield_copies_first = [] {
                    const char* v = std::getenv("LAMINA_PREFILL_YIELD_COPY_FIRST");
                    return v != nullptr && v[0] == '1' && v[1] == '\0';
                }();
                if (yield_copies_first)
                    std::fprintf(stderr, "lamina batch: prefill yield: a layer's copies ahead go out before the window at "
                                         "its start (LAMINA_PREFILL_YIELD_COPY_FIRST=1)\n");
                ops.prefill_yield.prefill = [&, plain = ops.prefill](int b, int64_t from, int64_t n,
                                                                    const std::function<bool()>& wanted,
                                                                    const std::function<bool(std::string&)>& yield,
                                                                    std::string& e) {
                    prefill.between.wanted = wanted;
                    prefill.between.after_copies = yield_copies_first;
                    prefill.between.run = [&, b](std::string& ye) {
                        drive.frozen = true;
                        const bool ok = yield(ye);
                        drive.frozen = false;
                        stats_gap.prompt();   // LAMINA_BATCH_STATS: the chunk goes on, so the next window's gap is not a gap
                        // the window's drafts set each decoding slot's M-RoPE table: the chunk's next rotations read this one
                        lamina::kernels::mrope_table_set(batch_sessions[(size_t) b]->mrope);
                        return ok;
                    };
                    const bool ok = plain(b, from, n, e);
                    prefill.between = {};
                    return ok;
                };
                std::fprintf(stderr, "lamina batch: prefill yield on: while slots decode, a prompt chunk gives them a window "
                                     "every %.0f ms at its layer and sub-chunk boundaries (LAMINA_PREFILL_YIELD_MS)\n", q);
                if (ops.prefill_yield.share > 0 && ops.prefill_yield.windows == 1)
                    std::fprintf(stderr, "lamina batch: LAMINA_PREFILL_YIELD_SHARE bounds the later windows of a safe point: "
                                         "none with LAMINA_PREFILL_YIELD_WINDOWS=1\n");
                if (ops.prefill_yield.windows > 1)
                    std::fprintf(stderr, "lamina batch: prefill yield: up to %d windows each time%s (LAMINA_PREFILL_YIELD_WINDOWS%s)\n",
                                 ops.prefill_yield.windows,
                                 ops.prefill_yield.share > 0
                                     ? (", while they take under " + std::to_string((int) std::lround(100 * ops.prefill_yield.share)) +
                                        "% of the chunk").c_str() : "",
                                 ops.prefill_yield.share > 0 ? ", LAMINA_PREFILL_YIELD_SHARE" : "");
            }
        }
        // LAMINA_BATCH_CYCLE=1: the batch MTP adapter in two halves (FlashBatchOps::draft_begin/draft_end), the second
        // block tests/program/test_batch_mtp_adapter.py compiles (from "ops.draft_begin" to the end marker).  The begin
        // copies the slot's window rows and launches its round on the slot drafter's own stream
        // (MtpDrafter::draft_launch): no wait on the main stream, so the rounds and the commit run side by side.  The
        // end waits for that drafter alone and keeps what ops.draft keeps.  The mrope table is the slot's at the begin
        // (the round's capture) and again at the end (a chain step's capture), as ops.draft sets it once for both.
        if (batch_cycle) {
            ops.draft_begin = [&](int b, int first, int n, int64_t p, int a, const int32_t* picks, int max_drafts,
                                  std::string& e) {
                lamina::kernels::mrope_table_set(batch_sessions[(size_t) b]->mrope);
                // The chain stops at the scheduler's limit for this slot: no draft steps the window cannot verify.
                batch_mtp[(size_t) b]->set_max_drafts(std::clamp(max_drafts, 1, lamina::program::FlashSlot::kMaxDrafts));
                return batch_mtp[(size_t) b]->draft_launch(n, picks, p, a, e,
                    ver.final_R_all() + (size_t) first * g.hc * g.n_embd, draft_rows[(size_t) b],
                    (size_t) n * g.hc * g.n_embd * sizeof(float));
            };
            ops.draft_end = [&](int b, int max_drafts, int32_t* out, int& n_out, std::string& e) {
                n_out = 0;   // no stale proposals on any failure path
                lamina::kernels::mrope_table_set(batch_sessions[(size_t) b]->mrope);
                // the drafter's full output (it clears through max_t - 2) apart from the bounded proposals
                std::array<int32_t, lamina::kernels::kVerifyMaxT> proposals{};
                int drafts_kept = 0;
                if (!batch_mtp[(size_t) b]->draft_collect(proposals.data(), e, nullptr, (float) o.spec_min_p, nullptr,
                                                          &drafts_kept)) return false;
                const int kept = std::clamp(drafts_kept, 0, std::min(max_drafts, lamina::program::FlashSlot::kMaxDrafts));
                for (int j = 0; j < kept; ++j) out[j] = proposals[(size_t) j];
                n_out = kept;
                return true;
            };
        }   // LAMINA_BATCH_CYCLE adapter end
        // Turn checkpoints (0027) are bound before ops.draft so that the batch MTP adapter, ops.draft up to the
        // FlashBatchServe construction, stays the exact block tests/program/test_batch_mtp_adapter.py compiles.
        if (turn.depth > 0) {
            ops.turn.depth = turn.depth;
            ops.turn.turn_token = 248045;                 // <|im_start|> (the --serve path's kImStart)
            ops.turn.tail_role_token = o.tail_role_token;
            // FlashBatchServe calls it right after the prompt chunk that ends at `pos` (positions [0, pos) read), before
            // any other slot's window; the prompt path has synchronized its stream, and the drafter's cells of that
            // chunk (the last one paired with the token at pos) are written by it
            ops.turn.checkpoint = [&](int b, int k, int64_t pos) {
                auto& at = turn.pos[(size_t) b][(size_t) k];
                at = 0;   // (a failed copy leaves the buffer half-written)
                cudaDeviceSynchronize();   // as the prompt cache's save: nothing may still write the slot's state
                if (!lamina::core::session_ckpt_save(*batch_sessions[(size_t) b], g, pos,
                                                     turn.host[(size_t) b][(size_t) k], main_cs))
                    return false;
                at = pos;
                return true;
            };
            // The slot's sessions continue at `pos`: the checkpoint's fixed-size state over the one they hold, the K/V
            // cells below pos as they are (FlashBatchServe checked that the prompt agrees with the slot's tokens there),
            // the request bound as ops.resume binds it.  Declined when the drafter would attend cells this stream never
            // wrote (a prompt much shorter than the one that wrote them: its window starts lower); then, as after a
            // failed copy, FlashBatchServe prepares the slot and reads the prompt from 0.
            ops.turn.restore = [&](int b, int k, int64_t pos, const lamina::program::FlashRequest& r, std::string& e) {
                if (!r.image_file.empty()) { e = "a restored slot takes text only"; return false; }
                if (pos <= 0 || turn.pos[(size_t) b][(size_t) k] != pos) { e = "the slot's buffer holds another position"; return false; }
                if (!o.mtp.empty()) {
                    batch_mtp[(size_t) b]->set_prompt_len((int64_t) r.prompt.size());
                    const int64_t first = draft_first(b);
                    if (first < turn.draft_from[(size_t) b] && first < pos) {
                        e = "the drafter's window reaches below the cells this slot's stream wrote";
                        return false;
                    }
                }
                if (!lamina::core::session_ckpt_load(*batch_sessions[(size_t) b], g, pos, turn.host[(size_t) b][(size_t) k],
                                                     main_cs)) {
                    e = "the checkpoint copy failed";
                    return false;
                }
                slot_stage[(size_t) b] = SlotStage{};
                requests[(size_t) b] = &r;
                image_rows[(size_t) b].assign(r.prompt.size(), nullptr);
                images[(size_t) b].clear();
                if (!o.mtp.empty()) batch_mtp[(size_t) b]->set_sampling(r.sampling);
                turn.reading[(size_t) b] = true;
                return true;
            };
        }
        ops.draft = [&](int b, int first, int n, int64_t p, int a, const int32_t* picks,
                        int max_drafts, int32_t* out, int& n_out, std::string& e) {
            n_out = 0;   // no stale proposals on any failure path
            lamina::kernels::mrope_table_set(batch_sessions[(size_t) b]->mrope);
            // The drafter uses its own non-blocking stream. Complete this copy
            // before that stream reads the slot's private row staging.
            if (cudaMemcpyAsync(draft_rows[(size_t) b], ver.final_R_all() + (size_t) first * g.hc * g.n_embd,
                                (size_t) n * g.hc * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice,
                                main_stream) != cudaSuccess || cudaStreamSynchronize(main_stream) != cudaSuccess) {
                e = "slot MTP row copy failed"; return false;
            }
            // draft() clears every unused output through max_t - 2, even when the
            // chain is limited. Keep its full output separate from FlashSlot's
            // bounded proposal array and copy only the kept prefix.
            std::array<int32_t, lamina::kernels::kVerifyMaxT> proposals{};
            int drafts_kept = 0;
            // The chain stops at the scheduler's limit for this slot: no draft steps the window cannot verify.
            batch_mtp[(size_t) b]->set_max_drafts(std::clamp(max_drafts, 1, lamina::program::FlashSlot::kMaxDrafts));
            if (!batch_mtp[(size_t) b]->draft(n, picks, p, a, proposals.data(), e, nullptr, (float) o.spec_min_p,
                                             nullptr, &drafts_kept)) return false;
            const int kept = std::clamp(drafts_kept, 0, std::min(max_drafts, lamina::program::FlashSlot::kMaxDrafts));
            for (int j = 0; j < kept; ++j) out[j] = proposals[(size_t) j];
            n_out = kept;
            return true;
        };
        lamina::program::FlashBatchServe serving(o.batch, o.max_context, n_vocab, o.prefill_chunk,
            !o.mtp.empty(), o.eos_ids, std::move(ops), lamina::program::serve_io(), batch_drafts);
        std::fprintf(stderr, "lamina batch: allocated %d independent sessions of %lld cells, vision=%d, MTP=%d\n",
                     o.batch, (long long) o.max_context, o.vision ? 1 : 0, o.mtp.empty() ? 0 : 1);
        uint64_t mtp_accounted = 0;
        if (!o.mtp.empty()) for (auto* d : batch_mtp) mtp_accounted += d->vram_bytes();
        const uint64_t session_arenas = lamina::core::session_bytes(g, o.max_context) +
            (uint64_t) (o.batch - 1) * lamina::core::session_bytes(g, o.max_context, false);
        const uint64_t vision_bytes = o.vision ? (uint64_t) o.batch * mrope_host.size() * sizeof(int32_t) : 0;
        const uint64_t history_bytes = (uint64_t) o.batch * 8 * 4096 * sizeof(int32_t);
        const uint64_t draft_staging = o.mtp.empty() ? 0 : (uint64_t) o.batch * o.max_window() * g.hc * g.n_embd * sizeof(float);
        const uint64_t draft_logits = o.mtp.empty() ? 0 : (uint64_t) o.batch * o.max_window() * n_vocab * sizeof(float);
        serve_print("INFO kv=%s spec=%d expert_slots=%lld expert_cache_mib=%lld engine=%s fork=lamina batch_prompt_yield=0\n",
                    o.kv.c_str(), o.spec, (long long) xcache.slots(), (long long) (xcache.bytes() >> 20), LAMINA_VERSION);
        if (lamina::core::qsa_kv_tier_near() > 0)   // the K/V tiers (sessions and drafters): only when they are on
            serve_print("INFO kv_tier_near_cells=%lld kv_tier_device_bytes=%llu kv_tier_host_bytes=%llu\n",
                        (long long) lamina::core::qsa_kv_tier_near(),
                        (unsigned long long) lamina::core::qsa_kv_tier_device_bytes(),
                        (unsigned long long) lamina::core::qsa_kv_tier_host_bytes());
        serve_print("INFO session_arena_bytes=%llu vision_position_bytes=%llu penalty_row_bytes=%llu "
                    "mtp_accounted_bytes=%llu mtp_logits_bytes=%llu mtp_row_staging_bytes=%llu rope_shared=1 mtp_weights_duplicated=%d\n",
                    (unsigned long long) session_arenas, (unsigned long long) vision_bytes,
                    (unsigned long long) history_bytes, (unsigned long long) mtp_accounted,
                    (unsigned long long) draft_logits, (unsigned long long) draft_staging,
                    o.mtp.empty() || (o.batch > 1 && batch_mtp[1]->shares_weights()) ? 0 : 1);
        if (turn.depth > 0)
            serve_print("INFO turn_ckpt_bytes=%llu turn_ckpt_buffers=%d\n", (unsigned long long) turn.bytes,
                        turn.depth * o.batch);
        return serving.run();
    }

    // ================================ plan v0.3 P8: THE PERSISTENT ENGINE (--serve) ================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length>
    //
    // (`ERR <message>` instead when a request cannot run; `QUIT` ends the process).  Every request starts from an
    // empty sequence (`session_zero`): the prompt goes through the batched prompt path and its last token through
    // the first verify window - the path all three model files share.  Decoding is greedy.
    if (o.serve) {
        if (o.spec < 1 || (o.spec > 1 && o.mtp.empty()) || o.prefill_chunk <= 0 || thits.d_res == nullptr || host_res.empty()) {
            std::fprintf(stderr, "lamina serve: needs --spec T (1: target only; >1: --mtp DIR), --prefill CHUNK, --expert-profile P and "
                                 "--expert-cache\n");
            return 2;
        }
        lamina::prefill::Prefill prefill;
        lamina::prefill::ExpertRunner offload;
        lamina::prefill::PromptSplit psplit;   // (its second stage refers to the first: destroyed before it)
        PromptBuffers pbuf;
        DraftDump ddump;   // --dump-draft-data: every prompt position from the batched path, its final rows there
        ddump.dir = o.dump_draft_data;
        if (!ddump.dir.empty()) {
            o.feed_max = 0;
            o.prompt_split = 0;
        }
        if (!setup_prompt_path(prefill, offload, pbuf, psplit, err)) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        if (pbuf.lend || pbuf.lend2)
            std::fprintf(stderr, "lamina serve: the prompt path borrows up to %lld cache slots (%.2f GiB), %lld (%.2f GiB) "
                                 "on the second GPU\n", (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / 1073741824.0,
                         (long long) pbuf.loan2.slots(), (double) pbuf.loan2.bytes() / 1073741824.0);
        else
            std::fprintf(stderr, "lamina serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
        mem_mark("the head and the prompt path");
        int kv_short = 0;   // requests in a row far shorter than the K/V holds (kvg_trim after two)
        if (!kvg_setup(pbuf)) return 1;
        lamina::core::Verifier ver;
        lamina::core::VerifyHits vh;
        vh.res = host_res.data();
        vh.cache_base = thits.cache_base;
        vh.slot_off = xcache.slot_offsets();
        vh.slots = xcache.slots();
        vh.blob = thits.blob;
        ver.set_split_head(split_head.get());
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.max_window(), err) ||
            (!o.mtp.empty() && !mtp.bind(wt, &native_head, ver.final_R_all(), err))) {
            std::fprintf(stderr, "lamina serve: %s\n", err.c_str());
            return 1;
        }
        mem_mark("the verifier and the drafter's binding");
        hook_verifier(ver);
        prefill.draft = o.mtp.empty() ? nullptr : &mtp;
        drive.d.plan = ver.plan_sink();
        drive.d.host_res = ver.residency();   // the snapshot the windows decide their GPU hits by
        drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
        ver.set_pcie_share(drive.d.pcie_num > 0);
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        // ---- #477 --expert-profile-save: the routing counted since the start (the verify windows' entries, and each
        // prompt's as the tiers take it: kPromptUsage a layer), saved as a profile.  Off: nothing is counted or written.
        std::vector<double> prompt_heat;
        if (!o.expert_profile_save.empty()) {
            if (drive.d.usage.empty())
                std::fprintf(stderr, "lamina serve: --expert-profile-save needs the adaptive tiers (--adapt-every and "
                                     "--adapt-swaps above 0): nothing will be saved\n");
            else {
                drive.d.routed.assign(drive.d.usage.size(), 0);
                prompt_heat.assign(drive.d.usage.size(), 0.0);
            }
        }
        Clock::time_point profile_saved_at = Clock::now();
        bool profile_dirty = false;   // a request ran since the last save
        // the counted routing blended with the profile the engine started from (blend_learned_profile); through <P>.tmp
        auto save_profile = [&](const char* why) {
            if (prompt_heat.empty()) return;
            const auto t0 = Clock::now();
            std::vector<double> heat(prompt_heat.size());
            for (size_t i = 0; i < heat.size(); ++i) heat[i] = (double) drive.d.routed[i] + prompt_heat[i];
            const auto ranked = lamina::core::blend_learned_profile(g.n_layers, g.n_expert, heat, profile);
            std::string e;
            if (lamina::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
                std::fprintf(stderr, "lamina serve: expert profile saved to %s (%s, %.0f ms)\n",
                             o.expert_profile_save.c_str(), why,
                             std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            else
                std::fprintf(stderr, "lamina serve: the expert profile was not saved: %s\n", e.c_str());
            profile_saved_at = Clock::now();
            profile_dirty = false;
        };
        // ---- the prompt cache (lamina/core/prompt_cache.hpp)
        std::vector<lamina::core::QsaState*> kv_states;
        for (int64_t i = 0; i < g.n_qsa_layers(); ++i) kv_states.push_back(&ss.qsa_states[i]);
        if (!o.mtp.empty()) kv_states.push_back(&mtp.kv_state());
        lamina::core::PromptCache pcache(g, ss, kv_states, main_cs, o.prompt_cache,
                                         (uint64_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots,
                                         o.conversation_cache_min_tokens);
        // the elastic K/V: a parked conversation's restore (or the live one's park) copies all its cells
        if (kvg.on) pcache.ensure_kv = [&](int64_t cells) { return kvg_ensure(cells + 256); };
        // --ram-reserve-mib: the expert arena is pinned, so the parked conversations are what the RAM gives way to.
        // A 16 GiB park beside a 101 GiB arena on a 125 GiB PC swapped the rest of the system to a halt for hours.
        uint64_t ram_now = 0;
        const bool ram_known = o.ram_reserve_mib > 0 && lamina::platform::available_ram(ram_now);
        if (ram_known)
            pcache.ram_spare = [reserve = o.ram_reserve_mib << 20]() -> int64_t {
                uint64_t avail = 0;
                if (!lamina::platform::available_ram(avail)) return lamina::core::ConversationCache::kNoRamLimit;
                return (int64_t) avail - reserve;
            };
        if (pcache.enabled())
            std::fprintf(stderr, "lamina serve: prompt cache on: up to %d checkpoints of %.1f MiB per conversation, "
                                 "%lld MiB for the conversations requests replace%s%s\n", o.prompt_cache,
                         (double) pcache.ckpt_bytes() / 1048576.0, (long long) o.conversation_cache_mib,
                         o.conversation_cache_slots > 0
                             ? (", at most " + std::to_string(o.conversation_cache_slots) + " of them").c_str() : "",
                         ram_known ? (", above a RAM reserve of " + std::to_string(o.ram_reserve_mib) + " MiB (" +
                                      std::to_string(ram_now >> 20) + " MiB available now)").c_str() : "");
        // the CACHE line (the server's Conversation cache card): at READY, then after each request before its DONE
        auto print_cache = [&] {
            if (!pcache.enabled()) return;
            const auto cs = pcache.state();
            serve_print("CACHE live=%lld checkpoints=%zu parked=%zu parked_bytes=%llu parked_budget=%llu slots=%zu "
                        "evictions=%zu\n", (long long) cs.live_cells, cs.checkpoints, cs.parked,
                        (unsigned long long) cs.parked_bytes, (unsigned long long) cs.parked_budget, cs.slots,
                        cs.evictions);
        };
        // stdin is read on its own thread, so a STOP line reaches a request that is still running (the client went
        // away, or pressed Esc): the flag is checked between prompt chunks and between verify windows.
        std::atomic<bool> stop_req{false};
        std::mutex in_mu;
        std::condition_variable in_cv;
        std::deque<std::string> in_lines;
        bool in_eof = false;
        const lamina::program::ServeIo& io = lamina::program::serve_io();
        std::thread in_reader([&] {
            std::string l;
            while (io.read_line(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop_req.store(true); continue; }
                std::lock_guard<std::mutex> lk(in_mu);
                in_lines.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_mu);
            in_eof = true;
            in_cv.notify_one();
        });
        lamina::program::ReaderEnd reader_end{in_reader, io};
        // Ctrl+C in the console ends the engine as QUIT does, before any request queued: the running one stops at its
        // next chunk or window, then the exit work runs (the learned profile).  In-process the host handles it.
        std::optional<lamina::platform::ConsoleQuit> console_quit;
        if (!io.in_process)
            console_quit.emplace([&] {
                stop_req.store(true);
                std::lock_guard<std::mutex> lk(in_mu);
                in_lines.push_front("QUIT");
                in_cv.notify_one();
            });
        // --arena-place: after a request, the arena's swaps for the residency the tiers left, a slice at a time while
        // no request waits (the GPUs' copies from the arena are done first: nothing reads it meanwhile)
        const char* replace_env = std::getenv("LAMINA_ARENA_REPLACE");   // =0: the A/B arm without it
        const bool replace = o.arena_place && srcp == &arena_src && !profile_rank.empty() &&
                             !(replace_env != nullptr && std::atoi(replace_env) == 0);
        size_t replace_left = 0, replace_planned = 0;
        Clock::time_point replace_t0{};
        auto replan = [&] {
            cudaSetDevice(o.main_gpu);
            cudaDeviceSynchronize();
            for (const int d : o.tier_gpus) {
                cudaSetDevice(d);
                cudaDeviceSynchronize();
            }
            cudaSetDevice(o.main_gpu);
            // the CPU's experts the most routed lately first (the tiers' counts), the profile's order between equals
            const size_t n = profile_rank.size();
            std::vector<int32_t> order(n), rank(n);
            for (size_t i = 0; i < n; ++i) order[i] = (int32_t) i;
            const std::vector<float>& u = drive.d.usage;
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                const float ua = u.empty() ? 0.0f : u[(size_t) a], ub = u.empty() ? 0.0f : u[(size_t) b];
                return ua != ub ? ua > ub : profile_rank[(size_t) a] < profile_rank[(size_t) b];
            });
            for (size_t k = 0; k < n; ++k) rank[(size_t) order[k]] = (int32_t) k;
            replace_planned = replace_left = arena_src.replan(rank, arena_on_gpu());
            replace_t0 = Clock::now();
        };
        auto next_line = [&](std::string& out) -> bool {
            std::unique_lock<std::mutex> lk(in_mu);
            while (replace_left > 0 && in_lines.empty() && !in_eof) {
                lk.unlock();
                replace_left = arena_src.replace_some(16);
                if (replace_left == 0)
                    std::fprintf(stderr, "lamina serve: --arena-place: %zu swaps between requests in %.0f ms\n",
                                 replace_planned, std::chrono::duration<double, std::milli>(Clock::now() - replace_t0).count());
                lk.lock();
            }
            if (replace_left > 0)
                std::fprintf(stderr, "lamina serve: --arena-place: %zu of %zu swaps made before the request\n",
                             replace_planned - replace_left, replace_planned);
            // the learned profile, while no request waits, once its interval has passed since the last save
            const bool periodic = !prompt_heat.empty() && o.expert_profile_save_min > 0;
            const auto every = std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(o.expert_profile_save_min * 60.0));
            while (in_lines.empty() && !in_eof) {
                if (!periodic || !profile_dirty) {
                    in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
                    break;
                }
                if (Clock::now() >= profile_saved_at + every) {
                    lk.unlock();
                    save_profile("between requests");
                    lk.lock();
                } else {
                    in_cv.wait_until(lk, profile_saved_at + every, [&] { return !in_lines.empty() || in_eof; });
                }
            }
            if (in_lines.empty()) return false;
            out = std::move(in_lines.front());
            in_lines.pop_front();
            return true;
        };
        // PP <done> <total> <ms> <tok/s>: the prompt's progress, one line per chunk (the server's progress and
        // keep-alives); `pp_at` is where the running segment starts, `pp_total` 0 outside a prompt
        int64_t pp_from = 0, pp_at = 0, pp_total = 0;
        Clock::time_point pp_t0 = Clock::now();
        auto pp_line = [&](int64_t done) {
            if (pp_total <= 0) return;
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - pp_t0).count();
            serve_print("PP %lld %lld %.0f %.1f\n", (long long) (done - pp_from), (long long) pp_total, ms,
                        ms > 0 ? 1000.0 * (double) (done - pp_from) / ms : 0.0);
        };
        // LAMINA_TRACE=1: one stderr line per step of a request (the log shows where a request stops)
        const bool trace = std::getenv("LAMINA_TRACE") != nullptr;
        const Clock::time_point trace_t0 = Clock::now();
        auto tr = [&](const char* what, long long a = -1, long long b = -1) {
            if (!trace) return;
            std::fprintf(stderr, "lamina trace: %s %lld %lld (%.1f ms)\n", what, a, b,
                         std::chrono::duration<double, std::milli>(Clock::now() - trace_t0).count());
            std::fflush(stderr);
        };
        // --second-gpu-clocks: held from the batched part's last chunk on (a chunk takes seconds, a lock half of one);
        // `hold_from` is where that chunk starts, `pp_chunks` the chunks begun since `pp_at`.  With
        // --second-gpu-clocks-lead they are asked for that long before the part's end instead: the time since the
        // part's first layer over the share of its layer-tokens queued tells how far the end is, on the path that
        // ends the part (the main GPU's, or with --prompt-split the last stage's, on its thread).  And until
        // --second-gpu-clocks-hold after a request.
        int64_t hold_from = 0, pp_chunk = 1, pp_chunks = 0;
        std::atomic<bool> lead_on{false};
        bool lead_split = false;
        int64_t lead_from = 0, lead_seg = 0, lead_total = 1;
        Clock::time_point lead_t0{};
        const auto lead_tick = [&](double all) {   // `all`: the share of the part read
            if (!lead_on.load(std::memory_order_relaxed)) return;
            const Clock::time_point now = Clock::now();
            if (lead_t0 == Clock::time_point{}) lead_t0 = now;
            if (all < 0.02 || std::chrono::duration<double>(now - lead_t0).count() * (1.0 - all) / all > o.clocks_lead)
                return;
            lead_on.store(false);
            clocks.hold();
            tr("clocks asked for, at this 1/1000 of the part", (long long) (1000.0 * all));
        };
        prefill.on_progress = [&](double done) {
            if (!lead_split) lead_tick(((double) (pp_at - lead_from) + done * (double) lead_seg) / (double) lead_total);
        };
        psplit.on_progress = [&](int64_t p0, int64_t T, double done) {
            if (lead_split) lead_tick(((double) (p0 - lead_from) + done * (double) T) / (double) lead_total);
        };
        prefill.should_stop = [&] {
            pp_line(pp_at + prefill.processed());
            if (pp_at + pp_chunks++ * pp_chunk >= hold_from) clocks.hold();
            return stop_req.load();
        };
        {
            // what is left once everything is allocated: under WDDM a GPU filled to the brim does not fail, it pages -
            // and a page-in while the verify graph spins on a host flag stalls the request for good
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            std::string others;
            for (int t = 0; t < n_tiers; ++t) {
                size_t free_t = 0;
                cudaSetDevice(o.tier_gpus[(size_t) t]);
                cudaMemGetInfo(&free_t, &total_b);
                others += ", " + std::to_string(free_t >> 20) + " MiB on the " + kTierName[t] + " GPU";
            }
            cudaSetDevice(o.main_gpu);
            std::fprintf(stderr, "lamina serve: %lld MiB of VRAM free with everything loaded%s%s\n",
                         (long long) (free_b >> 20), others.c_str(),
                         free_b < ((size_t) 128 << 20)
                             ? " - LOW: requests may stall; lower --max-context or raise --vram-reserve-mib" : "");
        }
        // the penalty-history buffer: one row per window row (`penalty_rows`), allocated once for the widest window
        constexpr int kPenaltyWindowCap = 4096;
        constexpr size_t kHistSlots = (size_t) kPenaltyWindowCap * (size_t) lamina::kernels::kVerifyMaxT;
        int32_t* d_hist = nullptr;
        std::vector<int32_t> hist_stage(kHistSlots, -1);
        if (cudaMalloc(&d_hist, kHistSlots * sizeof(int32_t)) != cudaSuccess) {
            std::fprintf(stderr, "lamina serve: the penalty-history allocation failed\n");
            return 1;
        }
        at_exit.undo.push_back([d_hist] { cudaFree(d_hist); });
        {
            // what the server's Monitor tab shows; the experts in VRAM are every GPU's, as its VRAM figures
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            int64_t vram_slots = xcache.slots(), vram_bytes = xcache.bytes();
            for (int t = 0; t < n_tiers; ++t) {
                vram_slots += tiers[(size_t) t].gpu.cache().slots();
                vram_bytes += tiers[(size_t) t].gpu.cache().bytes();
            }
            serve_print("INFO context=%lld kv=%s kv_resident=0 expert_slots=%lld expert_cache_mib=%lld spec=%d "
                        "mtp_max=%d lookup=%d vram_free_mib=%lld arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                        "spec_min_p=%.2f second_gpu=%d tail_role_token=%lld engine=" LAMINA_VERSION " fork=lamina\n",
                        (long long) o.max_context, o.kv.c_str(), (long long) vram_slots,
                        (long long) (vram_bytes >> 20), o.spec, o.spec, o.spec_lookup, (long long) (free_b >> 20),
                        (long long) (lamina::kernels::cpu::expert_layout().total >> 20), pool.workers(), o.pcie_frac,
                        o.spec_min_p, o.second_gpu, (long long) o.tail_role_token);
        }
        print_cache();
        // --ple-io ram: READY only once the table is in RAM.  While it loads, its 28.8 GB of reads compete with the
        // requests and the rows still come from the SSD: a first chat right after READY decoded at ~21 tok/s instead
        // of ~95 and a 32K prompt read 13% slower.  LAMINA_PLE_RAM_NOWAIT=1: before.
        if (ple_table.is_open() && ple_table.mode() == lamina::kernels::PleIo::Ram && !ple_table.ram_ready() &&
            !std::getenv("LAMINA_PLE_RAM_NOWAIT")) {
            const auto w0 = std::chrono::steady_clock::now();
            ple_table.wait_ram_load();
            std::fprintf(stderr, "lamina serve: waited %.1f s for the PLE table before READY (%s)\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(),
                         ple_table.ram_ready() ? "in RAM" : "its rows stay on the SSD");
        }
        serve_print("READY %lld stop\n", (long long) o.max_context);   // "stop": this engine honours STOP
        std::string line;
        int64_t rounds = 0;
        const int S = o.spec, W = o.max_window();   // the draft layer's windows; with prompt lookup's
        // prompt lookup: the text so far, kept across requests (a conversation's next request shares its prefix)
        lamina::spec::SuffixDrafter lookup(o.spec_lookup, 32, o.spec_lookup > 0 ? (size_t) o.max_context + 16 : 16);
        std::vector<int32_t> ids32, ldrafts((size_t) W, 0);
        constexpr int64_t kImStart = 248045;   // <|im_start|>: a new turn begins here
        // The previous request's prompt: where a new one leaves it, it gets a checkpoint (see `fork` below).
        std::vector<int64_t> prev_prompt;
        // The vision path (--vision): GENI <max_new> <embeddings file> <id,id,...> carries images.  The file is one
        // or more lamina-vision records (int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats) in prompt order;
        // each image's rows go to its run of <|image_pad|> tokens, whose M-RoPE positions are mtmd's: t = p,
        // h = p + y, w = p + x, and the text after the image continues at p + max(nx, ny).
        constexpr int64_t kImagePad = 248056;   // qwen4exp.ple.image_token_id: the PLE hash reads it for image cells
        bool mrope_identity = true;
        std::vector<float> img_rows;
        std::vector<const float*> row_ptr;
        std::vector<lamina::core::ImgKey> req_imgs;
        bool poisoned = false;   // the last request ended on non-finite logits: the next one reads its prompt anew
        // The expert tiers' counters over a request, as a TIERS line before its DONE (whose positional fields are
        // upstream's protocol): the moves of every GPU's adaptive tier, the GPU tiers' work and prefetch (the first
        // tier's fields are named second_*, the next ones' third_* and fourth_*; second_cpu_layers counts the layers
        // the CPU took all the tiers' shares of).
        struct TierCounters {
            int64_t main_swaps, main_fills, main_dropped, cpu_layers;
            struct Gpu {
                int64_t entries, experts, layers, swaps, fills, dropped, prefetched, prefetch_used;
                int64_t rounds, rounds_asleep, sleeps;   // --second-gpu-sleep-us
            } gpu[lamina::core::kMaxGpuTiers];
        };
        const auto tier_counters = [&]() {
            TierCounters c{tier.swaps, tier.fills, tier.dropped, drive.d.tier_skipped, {}};
            for (int t = 0; t < n_tiers; ++t) {
                const lamina::core::SecondGpu& gp = tiers[(size_t) t].gpu;
                const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
                c.gpu[t] = {gp.entries_done, gp.experts, gp.layers, ad.swaps, ad.fills, ad.dropped,
                            gp.prefetch_copied, gp.prefetch_used, drive.power[t].rounds, drive.power[t].rounds_asleep,
                            drive.power[t].sleeps};
            }
            return c;
        };
        TierCounters req_tiers{};
        while (next_line(line)) {
            if (line == "QUIT") break;
            stop_req.store(false);   // a STOP that arrived between requests is stale
            err.clear();             // and so is a stopped request's "cancelled"
            const bool geni = line.rfind("GENI ", 0) == 0;
            if (!geni && line.rfind("GEN ", 0) != 0) {
                serve_print("ERR expected: GEN <max_new> <id,id,...> or GENI <max_new> <file> <id,id,...>\n");
                continue;
            }
            char* endp = nullptr;
            const long long max_new = std::strtoll(line.c_str() + (geni ? 5 : 4), &endp, 10);
            // optional keys between max_new and the ids: temperature=F, top_p=F, top_k=N, min_p=F, penalty_last_n=N,
            // penalty_repeat=F, penalty_freq=F, penalty_present=F, seed=N, spec_min_p=F (this request's draft floor),
            // score=ID:ID:... (an `LP` line with those ids' log-probabilities after the prompt, before the first `T`);
            // unknown keys are skipped.  Absent keys: greedy, no penalties.
            float req_temperature = 0.0f, req_top_p = 1.0f, req_min_p = 0.0f;
            int req_top_k = 20;   // the sampled path keeps 1..64 candidates
            unsigned long long req_seed = 0;
            float req_penalty_repeat = 1.0f, req_penalty_freq = 0.0f, req_penalty_present = 0.0f;
            int req_penalty_last_n = 0;
            double req_spec_min_p = o.spec_min_p;
            std::vector<int32_t> req_score;   // score=ID:ID:...: see the first window
            // img_keys=<hex>,<hex>,...: each picture's key from the server (its normalized bytes' hash), in prompt
            // order; the conversation cache then matches a picture by key and grid, not by its embedding floats
            std::vector<uint64_t> req_img_keys;
            if (endp != nullptr) {
                for (;;) {
                    while (*endp == ' ') ++endp;
                    const char* start = endp;
                    while (*endp != '\0' && *endp != ' ') ++endp;
                    if (endp == start) break;
                    const std::string kv(start, (size_t) (endp - start));
                    const size_t eq = kv.find('=');
                    if (eq == std::string::npos) { endp = const_cast<char*>(start); break; }
                    const std::string key = kv.substr(0, eq);
                    const char* v = kv.c_str() + eq + 1;
                    const float fv = std::strtof(v, nullptr);
                    if (key == "temperature") req_temperature = fv;
                    else if (key == "top_p") req_top_p = fv;
                    else if (key == "top_k") req_top_k = std::atoi(v);
                    else if (key == "min_p") req_min_p = fv;
                    else if (key == "penalty_last_n") req_penalty_last_n = std::atoi(v);
                    else if (key == "penalty_repeat") req_penalty_repeat = fv;
                    else if (key == "penalty_freq") req_penalty_freq = fv;
                    else if (key == "penalty_present") req_penalty_present = fv;
                    else if (key == "seed") req_seed = std::strtoull(v, nullptr, 10);
                    else if (key == "spec_min_p") req_spec_min_p = std::clamp((double) fv, 0.0, 1.0);
                    else if (key == "img_keys") {
                        req_img_keys.clear();
                        for (const char* q = v; *q != '\0';) {
                            char* qe = nullptr;
                            const unsigned long long hk = std::strtoull(q, &qe, 16);
                            if (qe == q || (*qe != ',' && *qe != '\0')) { req_img_keys.clear(); break; }
                            req_img_keys.push_back((uint64_t) hk);
                            q = *qe == ',' ? qe + 1 : qe;
                        }
                    }
                    else if (key == "score") {
                        for (const char* q = v; *q != '\0';) {
                            char* qe = nullptr;
                            const long id = std::strtol(q, &qe, 10);
                            if (qe == q) break;
                            req_score.push_back((int32_t) id);
                            q = (*qe == ':') ? qe + 1 : qe;
                        }
                    }
                }
            }
            std::string emb_path;
            if (geni && endp != nullptr) {
                while (*endp == ' ') ++endp;
                char* gap = std::strchr(endp, ' ');
                if (gap != nullptr) { emb_path.assign(endp, (size_t) (gap - endp)); endp = gap; }
            }
            std::vector<int64_t> ids;
            std::string pe;
            if (max_new < 1 || endp == nullptr || (geni && emb_path.empty()) || !parse_i64_list(endp, ids, pe)) {
                serve_print("ERR bad request: %s\n", pe.empty() ? "max_new" : pe.c_str());
                continue;
            }
            const int64_t n = (int64_t) ids.size();
            // before a cell's position is written (the image path's table holds max_context + 64 of them), and as a
            // difference: n + max_new overflows for a huge max_new
            if (n > o.max_context - 8 || max_new > o.max_context - 8 - n) {
                serve_print("ERR prompt (%lld tokens) + max_new (%lld) exceeds the context (%lld)\n", (long long) n,
                            (long long) max_new, (long long) o.max_context);
                continue;
            }
            req_imgs.clear();
            if (geni && !o.vision) { serve_print("ERR this engine was started without --vision\n"); continue; }
            if (geni || !mrope_identity) {
                // positions for every cell this request can reach; the identity again for a text request
                std::string ve;
                row_ptr.assign((size_t) n, nullptr);
                const int64_t cells = (int64_t) mrope_host.size() / 3;
                auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
                    mrope_host[(size_t) c * 3] = (int32_t) t;
                    mrope_host[(size_t) c * 3 + 1] = (int32_t) h;
                    mrope_host[(size_t) c * 3 + 2] = (int32_t) w;
                };
                if (!geni) {
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                } else {
                    std::vector<lamina::program::VisionImage> imgs;
                    img_rows.clear();
                    ve = lamina::program::read_vision_records(emb_path, g.n_embd, img_rows, imgs);
                    int64_t p = 0, i = 0;
                    size_t k = 0;
                    while (ve.empty() && i < n) {
                        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
                        if (k >= imgs.size()) { ve = "the prompt has more images than the embeddings file"; break; }
                        const lamina::program::VisionImage& im = imgs[k++];
                        req_imgs.push_back({i, lamina::program::vision_image_key(
                                                   im, req_img_keys.size() == imgs.size() ? &req_img_keys[k - 1] : nullptr,
                                                   img_rows.data(), g.n_embd)});
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j)
                            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                                ve = "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                                     " rows but fewer <|image_pad|> tokens";
                        for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
                            const int64_t y = j / im.nx, x = j % im.nx;
                            put(i + j, p, p + y, p + x);
                            row_ptr[(size_t) (i + j)] = img_rows.data() + im.off + (size_t) j * (size_t) g.n_embd;
                        }
                        i += im.n;
                        p += std::max(im.nx, im.ny);
                    }
                    if (ve.empty() && k != imgs.size()) ve = "the embeddings file has more images than the prompt";
                    if (ve.empty() && n > 0 && ids[(size_t) (n - 1)] == kImagePad) ve = "the prompt cannot end in an image";
                    for (int64_t c = n; ve.empty() && c < cells; ++c) put(c, p + (c - n), p + (c - n), p + (c - n));
                }
                tr("positions built", (long long) img_rows.size());
                cudaDeviceSynchronize();
                tr("device idle");
                if (ve.empty() && !mrope_upload()) ve = "the image position upload failed";
                if (!ve.empty()) {
                    // leave the table as the identity so the next text request is untouched
                    for (int64_t c = 0; c < cells; ++c) put(c, c, c, c);
                    mrope_upload();
                    mrope_identity = true;
                    serve_print("ERR %s\n", ve.c_str());
                    continue;
                }
                mrope_identity = !geni;
            }
            prefill.embd_rows = geni ? row_ptr.data() : nullptr;
            bool bad = false;
            for (int64_t t : ids) bad = bad || t < 0 || t >= n_vocab;
            if (bad) { serve_print("ERR a token id is outside the vocabulary\n"); continue; }
            // the elastic K/V: room for this prompt before the prompt cache restores or the prompt path writes a cell
            // (the decode grows it further).  A K/V far longer than the request is given back only after two such
            // requests in a row: an agent's short side requests (a title, a summary) between the turns of a long
            // conversation would otherwise shrink it and grow it again every turn.
            if (kvg.on) {
                if (n + 256 > kvg.cells) {
                    kv_short = 0;
                    if (!kvg_ensure(n + 256)) {   // the tier may be half-changed: stop, as for a CUDA failure
                        serve_print("ERR the K/V cannot grow to this prompt: no VRAM is left\n");
                        return 1;
                    }
                } else if (kvg.cells >= std::max<int64_t>(kvg.step, (n + 256 + kvg.step - 1) / kvg.step * kvg.step) +
                                           2 * kvg.step) {
                    // never below the live sequence: the prompt cache may stash all of its cells next
                    if (++kv_short >= 2 && !kvg_trim(std::max<int64_t>(n, pcache.live_cells()) + 256)) {
                        serve_print("ERR the K/V could not give its VRAM back to the expert cache\n");
                        return 1;
                    }
                } else {
                    kv_short = 0;
                }
            }
            lamina::kernels::SamplerParams req_sp;
            req_sp.greedy = req_temperature <= 0.0f;
            req_sp.temperature = req_temperature;
            req_sp.top_p = req_top_p;
            req_sp.top_k = req_top_k;
            req_sp.seed = req_seed ? req_seed
                                   : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
            req_sp.min_p = std::clamp(req_min_p, 0.0f, 1.0f);
            req_sp.penalty_last_n = std::max(req_penalty_last_n, 0);
            req_sp.penalty_repeat = req_penalty_repeat;
            req_sp.penalty_freq = req_penalty_freq;
            req_sp.penalty_present = req_penalty_present;
            ver.set_sampling(req_sp);
            mtp.set_sampling(req_sp);   // a sampled request's drafts are kept by their chance to pass
            const int hist_n = std::min(req_sp.penalty_last_n, kPenaltyWindowCap);
            ver.set_history(hist_n > 0 ? d_hist : nullptr, hist_n);
            req_tiers = tier_counters();
            const Clock::time_point r0 = Clock::now();
            auto report = [&](const std::string& e) {   // a failed request: the engine exits after it
                std::fprintf(stderr, "lamina serve: %s\n", e.c_str());
                serve_print("ERR %s\n", e.c_str());
                exit_on_cuda_fault();
            };
            // ---- the prompt cache: continue from the longest prefix it holds (or start from an empty sequence).
            // GENI requests are cacheable too, but only after the parser has supplied embedding/grid identities.
            const bool track = pcache.enabled();
            if (poisoned) {
                pcache.clear();
                poisoned = false;
            }
            const int64_t reuse = pcache.begin(ids, req_imgs);
            tr("request", n, reuse);
            if (!ddump.dir.empty()) {
                if (!ddump.open(err)) { report(err); return 1; }
                const int64_t HCN = g.hc * g.n_embd;
                prefill.on_final = [&ddump, &ids, HCN](const float* R, int64_t T, int64_t p0, void* s) {
                    cudaStreamSynchronize((cudaStream_t) s);
                    ddump.put_rows(R, T, HCN);
                    for (int64_t t = 0; t < T; ++t) ddump.put_meta((int32_t) (p0 + t), (int32_t) ids[(size_t) (p0 + t)], -1, nullptr, 0);
                };
            }
            mtp.set_prompt_len(n);
            std::vector<int32_t> drafts((size_t) W, 0), window((size_t) W), outv((size_t) W);
            std::vector<float> dprob((size_t) W, 0.0f);
            int kept = 0;   // the drafts the last round kept: the next window's
            // ---- the rest of the prompt, [reuse, n - 1).  A turn usually shares everything before its prompt's
            // last <|im_start|> with the next one (chat templates re-render the answer, e.g. without its
            // reasoning), so that position gets a checkpoint, and so do the prompt's end (a regenerated answer)
            // and the end of every `step` cells of a long prompt.  Short parts go through verify windows.
            int64_t q = 0;
            if (track)
                for (int64_t i = n - 2; i > reuse; --i)
                    if (ids[(size_t) i] == kImStart) { q = i; break; }
            if (q > 0 && o.tail_role_token >= 0)   // a trailing effort turn stays out of the checkpoint
                for (int64_t i = q - 1; i > reuse; --i)
                    if (ids[(size_t) i] == kImStart) {
                        if (ids[(size_t) i + 1] == o.tail_role_token) q = i;
                        break;
                    }
            // An agent sends one long prefix again and again with a different tail (a classifier's, a coder's, a
            // critic's question after the same context; a transcript that grows inside one user message): none of
            // the cuts above falls where those prompts part.  Two more checkpoints for them: where this prompt leaves
            // the previous one (the next request sharing that prefix resumes there), and, when the last message grows
            // (the previous prompt held its start already), a few cells before its <|im_end|> (the next request parts
            // there; the margin covers a seam that tokenizes differently once text follows it).  An agent's turn
            // adds a message instead, and takes neither.
            constexpr int64_t kImEnd = 248046;
            int64_t fork = 0, msg_end = 0;
            if (track) {
                const int64_t lim = std::min<int64_t>((int64_t) prev_prompt.size(), n - 1);
                int64_t d = 0;
                while (d < lim && prev_prompt[(size_t) d] == ids[(size_t) d]) ++d;
                if (d > reuse + 256 && d < n - 1 && d != q) fork = d;
                for (int64_t i = (q > 0 ? q : n - 1) - 1; i > reuse; --i)
                    if (ids[(size_t) i] == kImEnd) {
                        int64_t start = i;   // the message's <|im_start|>; then its role and a newline
                        while (start > 0 && ids[(size_t) start] != kImStart) --start;
                        if (d > start + 3 && i - 4 > reuse + 256 && i - 4 != fork) msg_end = i - 4;
                        break;
                    }
            }
            if (!geni) prev_prompt.assign(ids.begin(), ids.end());
            const int64_t cut1 = std::min(fork > 0 ? fork : INT64_MAX, msg_end > 0 ? msg_end : INT64_MAX);
            const int64_t cut2 = std::max(fork, msg_end) > cut1 ? std::max(fork, msg_end) : 0;
            const int64_t cuts[2] = {cut1 == INT64_MAX ? 0 : cut1, cut2};   // ascending, 0 = none
            int64_t batched_end = reuse;   // [reuse, batched_end) through the batched prompt path
            if (geni) {   // image rows reach the batched path only; a short text tail after the last <|im_start|> need
                          // not, and ends there as a text prompt does, with the turn's checkpoint
                batched_end = n - 1;
                if (q > reuse && n - 1 - q <= o.feed_max &&
                    std::find(ids.begin() + q, ids.begin() + (n - 1), kImagePad) == ids.begin() + (n - 1))
                    batched_end = q;
            } else if (n - 1 - reuse > o.feed_max) {
                batched_end = (q > reuse && n - 1 - q <= o.feed_max) ? q : n - 1;
            }
            // Every batched chunk streams each expert its tokens use, however few tokens it holds, so a short last
            // chunk goes through verify windows too.  Chunks and checkpoint segments start at `reuse`.
            if (!geni && batched_end > reuse) {
                const int64_t last = reuse + (batched_end - 1 - reuse) / o.prefill_chunk * o.prefill_chunk;
                if (last > reuse && batched_end - last <= o.feed_max) batched_end = last;
                for (int64_t c : cuts)   // a short piece after a cut goes through verify windows, as a short last chunk
                    if (c > reuse && c < batched_end && batched_end - c <= o.feed_max) { batched_end = c; break; }
            }
            if (batched_end > reuse) {
                tr("prompt tiers", batched_end - reuse);
                tier.apply_pending(true);   // no copy may still land in a lent slot
                for (TierSlot& ts : tiers) ts.adapt.apply_pending(true);
                tr("prompt tiers landed");
                // --prompt-split: a prompt of more than one chunk, when the stages' caches can lend the split's bytes.
                // The checkpoints every --prompt-cache-every cells fall at the chunks' ends.
                // --prompt-split-from: a part of one chunk in two, where it is long enough for the stages to pay.
                const int64_t part = batched_end - reuse;
                const bool halves = pbuf.split != nullptr && o.prompt_split_from > 0 && part <= o.prefill_chunk &&
                                    part >= (int64_t) o.prompt_split_from;
                int64_t chunk = halves ? half_chunk(part) : prompt_chunk(part, o.prefill_chunk, pbuf.offload != nullptr);
                const bool split_try = pbuf.split != nullptr && (part > o.prefill_chunk || halves);
                pbuf.use_helper(!(split_try && pbuf.mid));   // (that tier runs a stage of its own then)
                std::vector<uint64_t> split_need;
                for (int st = 0; split_try && st < psplit.stages(); ++st)
                    split_need.push_back(psplit.bytes_for(st, chunk, batched_end));
                if (!pbuf.take(chunk, err, split_need)) { report(err); return 1; }
                const bool split_on = !pbuf.split_regions.empty();
                if (split_try && !split_on) tr("prompt split: the stages' caches cannot lend its bytes");
                if (halves && !split_on) {   // one chunk then, as without the switch (the loans grow to its size)
                    chunk = part;
                    if (!pbuf.take(chunk, err)) { report(err); return 1; }
                }
                // (a part in two halves keeps its one checkpoint, at its end)
                const int64_t step = halves && split_on
                                         ? part : std::max<int64_t>(1, o.prompt_cache_every / o.prefill_chunk) * chunk;
                pp_chunk = chunk;
                tr("prompt slots lent", chunk);
                // (a later tier that computes its experts in the prompt, or runs a stage of it, works from its first
                // chunk on; a part in two halves is held from its start, as in one chunk)
                const bool tier_in_prompt = pbuf.helping || (split_on && pbuf.mid);
                hold_from = tier_in_prompt || halves ? reuse : batched_end - chunk;
                lead_on.store(false);
                if (tier_in_prompt) {
                    clocks.sleep(o.tier_gpus[1], false);   // (a tier that sleeps wakes for a prompt it computes in)
                } else if (o.clocks_lead >= 0) {
                    hold_from = INT64_MAX;
                    lead_split = split_on;
                    lead_from = reuse;
                    lead_total = part;
                    lead_t0 = Clock::time_point{};
                    lead_on.store(true);
                }
                // a return on an error below lets the second stage end first: its worker writes checkpoints into
                // pcache's buffers, which go before psplit (finish after a finish does nothing)
                struct SplitEnd {
                    lamina::prefill::PromptSplit* s = nullptr;
                    ~SplitEnd() {
                        std::string e;
                        if (s != nullptr) s->finish(e);
                    }
                } split_end;
                if (split_on) {
                    if (!psplit.begin(pbuf.split_regions, chunk, reuse, batched_end, track, err)) {
                        report(err);
                        return 1;
                    }
                    split_end.s = &psplit;
                    pcache.split_from = psplit.at();
                    pcache.split_save = [&psplit](int64_t pos, void* host) { psplit.checkpoint(pos, host); };
                }
                prefill.clear_routed();
                if (kvg.on && pbuf.lend && pbuf.loan.first >= 0 && pbuf.loan.first < kvg.top && kvg.lo < kvg.top) {
                    report("the prompt path's loan reached the slots the elastic K/V took (a bug: --no-kv-grow)");
                    return 1;
                }
                tr("prompt start", reuse, batched_end);
                pp_from = reuse;
                pp_total = n - 1 - reuse;
                pp_t0 = r0;
                for (int64_t a0 = reuse; a0 < batched_end;) {
                    int64_t b0 = track ? std::min(batched_end, a0 + step) : batched_end;
                    for (int64_t c : cuts)
                        if (c > a0 && c < b0) { b0 = c; break; }
                    pp_at = a0;
                    pp_chunks = 0;
                    lead_seg = b0 - a0;
                    if (!prefill.run(ids.data() + a0, b0 - a0, a0, err)) {
                        // an error while a STOP is set is still an error: the states may have gone past the chunks
                        if (!prefill.stopped()) { report(err); return 1; }
                        // STOP: the session holds the chunks read before it
                        if (track && prefill.processed() > 0) pcache.set(a0, ids.data() + a0, prefill.processed());
                        break;
                    }
                    if (track) {
                        pcache.set(a0, ids.data() + a0, b0 - a0);
                        pcache.checkpoint(b0);
                    }
                    if (split_on) psplit.ran(b0);
                    a0 = b0;
                }
                if (split_on) {   // the second stage's last chunk, and its layers' state back in the session
                    pcache.split_from = 0;
                    pcache.split_save = nullptr;
                    if (!psplit.finish(err)) { report(err); return 1; }
                    tr("prompt split done");
                }
                // the tiers' moves (deterministic modes: refilled before the windows, as they were)
                const bool through_tiers = o.adapt_every > 0 && !o.deterministic_adapt;
                if (through_tiers ? !pbuf.give_back_tiers(&tier, &tier2, n_tiers >= 2 ? &tiers[1].adapt : nullptr,
                                                          &prefill.routed(), *srcp, err)
                                  : !pbuf.give_back(*srcp, err)) {
                    report("refilling a lent slot failed: " + err);
                    return 1;
                }
                add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
                add_prompt_usage(prompt_heat, prefill.routed(), g.n_expert);   // (empty: no learned profile)
                tr("prompt done (slots refilled)");
                if (trace) {   // the runners' totals since the start (a request's: the difference from the line before)
                    const lamina::prefill::PrefillStats& ps = prefill.stats();
                    std::fprintf(stderr, "lamina trace: prompt experts so far: %lld chunks in %.0f ms; main GPU streamed %lld, "
                                         "resident %lld, %.1f ms queuing", (long long) ps.chunks, ps.ms_total,
                                 (long long) ps.experts_streamed, (long long) ps.experts_resident, ps.ms_experts_host);
                    if (pbuf.offload != nullptr)
                        std::fprintf(stderr, "; second GPU streamed %lld (%lld ahead), resident %lld, %.1f ms queuing, %.1f "
                                             "ms GPU", (long long) offload.experts_streamed,
                                     (long long) offload.experts_prefetched, (long long) offload.experts_resident,
                                     offload.ms_host, offload.ms_gpu);
                    if (pbuf.help)
                        std::fprintf(stderr, "; %s GPU resident %lld, %.1f ms queuing, %.1f ms GPU", kTierName[1],
                                     (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
                    for (int st = 0; pbuf.split != nullptr && st < psplit.stages(); ++st) {
                        const lamina::prefill::PrefillStats& p2 = psplit.stats(st);
                        std::fprintf(stderr, "; stage %d %lld chunks in %.0f ms, streamed %lld (%lld ahead), resident %lld, "
                                             "%.1f ms queuing", st + 2, (long long) p2.chunks, p2.ms_total,
                                     (long long) p2.experts_streamed, (long long) p2.experts_prefetched,
                                     (long long) p2.experts_resident, p2.ms_experts_host);
                        if (pbuf.mid && st == 0)
                            std::fprintf(stderr, ", its share on the second GPU streamed %lld (%lld ahead), resident %lld, "
                                                 "%.1f ms queuing, %.1f ms GPU", (long long) pbuf.offload_mid.experts_streamed,
                                         (long long) pbuf.offload_mid.experts_prefetched,
                                         (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                                         pbuf.offload_mid.ms_gpu);
                    }
                    std::fprintf(stderr, "\n");
                    std::fflush(stderr);
                }
            }
            // A window whose logits held a NaN or an infinity (upstream #879): nothing of it is used, the request
            // ends with the finish "nonfinite", and the next one starts from an empty sequence.
            int64_t poison_at = -1;
            // prompt tokens through verify windows as wide as the verifier's: each window is committed whole, and the
            // draft layer catches up on the same cells (its drafts are not used, so its chain stops at the first)
            auto feed = [&](int64_t from, int64_t to) -> bool {
                mtp.set_max_drafts(1);
                for (int64_t j = from; j < to;) {
                    const int T = (int) std::min<int64_t>(W, to - j);
                    for (int i = 0; i < T; ++i) window[(size_t) i] = (int32_t) ids[(size_t) (j + i)];
                    drive.d.layers = 0;
                    drive.d.experts = 0;
                    drive.d.failed = false;
                    drive.adapt_next = drive.flush_next = false;
                    drive_window(&drive, T, true);
                    if (!ver.run(T, window.data(), j, &drive_pool_multi, &drive, outv.data(), err) || drive.d.failed) {
                        if (drive.d.failed && drive.d.fail) err = drive.d.fail;
                        return false;
                    }
                    if (const int r = ver.nonfinite(T); r >= 0) {
                        poison_at = j + r;
                        return true;
                    }
                    if (!ver.commit(T, err, false)) return false;   // beside the draft
                    for (int i = 0; i < T; ++i) outv[(size_t) i] = (int32_t) ids[(size_t) (j + i + 1)];
                    if ((!o.mtp.empty() && !mtp.draft(T, outv.data(), j, T - 1, drafts.data(), err, dprob.data(), (float) o.spec_min_p)) ||
                        !ver.wait_commit(err))
                        return false;
                    if (track) pcache.set(j, ids.data() + j, T);
                    j += T;
                }
                return true;
            };
            int64_t merge_from = n - 1;   // the first decode window's first position: [merge_from, n) are prompt tokens
            clocks.hold();
            if (!stop_req.load()) {
                struct NoHeadSampling {   // every token is committed and the picks are discarded
                    lamina::core::Verifier& v;
                    explicit NoHeadSampling(lamina::core::Verifier& x) : v(x) { v.set_head_sampling(false); }
                    ~NoHeadSampling() { v.set_head_sampling(true); }
                } no_head_sampling(ver);
                if (pp_total == 0) {
                    pp_from = reuse;
                    pp_total = n - 1 - reuse;
                    pp_t0 = r0;
                }
                auto feed_to = [&](int64_t from, int64_t to) -> bool {   // with the `cuts` checkpoints on the way
                    for (int64_t c : cuts)
                        if (track && c > from && c < to) {
                            if (!feed(from, c)) return false;
                            if (poison_at >= 0) return true;
                            pcache.checkpoint(c);
                            from = c;
                        }
                    return feed(from, to);
                };
                const int64_t split = q > batched_end ? q : batched_end;
                // the last feed window takes the prompt's last token too when it has room for it: it runs as the
                // first decode window, its prompt tokens committed as they are and the pick at the last one emitted
                // (a window fewer: the first token 16-20 ms sooner on IQ3_S's follow-up turns); a scored request keeps
                // the last token alone (its row is the first window's first), as does one that emits nothing
                if (n - 1 > split && max_new > 0 && req_score.empty() && !ddump.on()) {
                    int64_t s = split;   // the last piece feed_to runs: from the last cut before the end
                    for (int64_t c : cuts)
                        if (track && c > s && c < n - 1) s = c;
                    const int64_t k = s + (n - 2 - s) / W * W;
                    if (n - 1 - k < W) merge_from = k;
                }
                if (!feed_to(batched_end, split)) { report(err); return 1; }
                if (split > batched_end) pp_line(split);
                if (track && split == q && poison_at < 0) pcache.checkpoint(q);
                if (poison_at < 0 && !feed_to(split, merge_from)) { report(err); return 1; }
                if (merge_from > split) pp_line(merge_from);
                if (track && poison_at < 0) pcache.checkpoint(merge_from);
            }
            pp_total = 0;
            const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            // the verify windows: the first holds the prompt's tokens from merge_from on (its last alone when the last
            // feed window was full, or none ran)
            int64_t p = merge_from;
            int32_t x = (int32_t) ids[(size_t) merge_from];
            bool first_window = true;
            int64_t produced_n = 0;
            const char* finish = poison_at >= 0 ? "nonfinite" : "length";
            const Clock::time_point d0 = Clock::now();
            int64_t draft_offered = 0, draft_accepted = 0;
            // the expert-cache hits of the decode: rows either GPU computes from its VRAM cache, of all routed rows
            const int64_t hits0 = drive.d.cache_hits + drive.d.tier_entries, look0 = hits0 + drive.d.cache_refused;
            std::vector<int32_t> consumed;   // what the state has read, for the penalties
            if (hist_n > 0)
                for (int64_t i = 0; i < merge_from; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
            int lk = 0;   // the next window's drafts from the lookup (0: the draft layer's)
            if (o.spec_lookup > 0) {
                ids32.resize((size_t) n);
                for (int64_t i = 0; i < n; ++i) ids32[(size_t) i] = (int32_t) ids[(size_t) i];
                lookup.assign(ids32.data(), ids32.size());
            }
            mtp.on_draft = [&](int j, int32_t tok, bool keeps) {   // the drafts the next window will verify
                if (lk == 0 && keeps) ver.ple_ahead(j + 1, tok);
            };
            ver.set_logits_wanted(!req_score.empty() || ddump.on());   // score=: a split head's first row whole
            std::vector<float> dd_logits(ddump.on() ? (size_t) W * (size_t) n_vocab : 0);
            while (poison_at < 0 && produced_n < max_new) {
                if (stop_req.load()) { finish = "cancel"; break; }   // the client went away
                int T = 1 + kept;
                if (lk > 0) T = 1 + lk;
                if (first_window) T = (int) (n - merge_from);   // the prompt's last tokens (1: its last alone)
                const std::vector<int32_t>& dr = lk > 0 ? ldrafts : drafts;
                // Never verify past what this request emits: the committed cells then hold exactly the tokens the
                // client saw, so its next turn continues from them.  So the window stops at the output limit and
                // at a drafted end-of-turn token.
                if (!first_window) {
                    T = (int) std::min<int64_t>(T, max_new - produced_n);
                    for (int i = 1; i < T; ++i)
                        if (std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) dr[(size_t) i - 1]) !=
                            o.eos_ids.end()) {
                            T = i + 1;
                            break;
                        }
                }
                if (p + T > o.max_context) break;
                // the elastic K/V: the window's cells and the drafter's beyond them
                if (kvg.on && p + T + 64 > kvg.cells && !kvg_ensure(p + T + 64)) {
                    drive.join_adapt();
                    report("the K/V cannot grow: no VRAM is left");
                    return 1;
                }
                window[0] = x;
                for (int i = 1; i < T; ++i)
                    window[(size_t) i] = first_window ? (int32_t) ids[(size_t) (merge_from + i)] : dr[(size_t) i - 1];
                if (hist_n > 0) {
                    // row t counts what plain decode would have: the state's tokens, then window[0..t]
                    lamina::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T, hist_n,
                                                  hist_stage.data());
                    cudaMemcpy(d_hist, hist_stage.data(), (size_t) T * (size_t) hist_n * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
                }
                drive.d.layers = 0;
                drive.d.experts = 0;
                drive.d.failed = false;
                drive.pos = p;
                drive_window(&drive, T);
                tr("window", p, T);
                drive.adapt_next = !drive.d.usage.empty() && ((rounds + 1) % o.adapt_every) == 0;
                drive.flush_next = !drive.d.usage.empty() && ((rounds + 2) % o.adapt_every) == 0;
                if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), err) || drive.d.failed) {
                    drive.join_adapt();
                    report(drive.d.failed && drive.d.fail ? drive.d.fail : err);
                    return 1;
                }
                if (const int r = ver.nonfinite(T); r >= 0) {
                    drive.join_adapt();
                    poison_at = p + r;
                    finish = "nonfinite";
                    break;
                }
                // score=: the first window's row is the distribution right after the prompt; the candidates'
                // log-probabilities go out as one `LP id:logprob ...` line before the first `T` (an `LP` alone when
                // the row cannot be read: the request fails, the engine goes on)
                if (first_window && !req_score.empty()) {
                    std::vector<float> lp(req_score.size());
                    serve_print("LP");
                    if (ver.candidate_logprobs(req_score.data(), (int) req_score.size(), lp.data(), err))
                        for (size_t i = 0; i < req_score.size(); ++i)
                            serve_print(" %d:%.6g", (int) req_score[i], lp[i]);
                    else
                        std::fprintf(stderr, "lamina serve: score=: %s\n", err.c_str());
                    serve_print("\n");
                    ver.set_logits_wanted(false);
                }
                const bool fw = first_window;
                int a = fw ? T - 1 : 0;   // the first window's prompt tokens are all committed
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                if (!ver.commit(a + 1, err, false)) {   // beside the draft
                    drive.join_adapt();
                    report(err);
                    return 1;
                }
                if (track) pcache.set(p, window.data(), a + 1);   // the committed cells p .. p + a
                if (hist_n > 0) consumed.insert(consumed.end(), window.begin(), window.begin() + a + 1);
                if (!fw) {
                    draft_offered += T - 1;
                    draft_accepted += a;
                }
                ver.ple_ahead(0, outv[(size_t) a]);
                first_window = false;
                bool eos = false;
                for (int i = fw ? a : 0; i <= a && produced_n < max_new && !eos; ++i) {
                    serve_print("T %d\n", (int) outv[(size_t) i]);
                    if (o.spec_lookup > 0) lookup.append(outv[(size_t) i]);
                    ++produced_n;
                    eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                }
                ++rounds;
                // the next window's drafts: the lookup's when they are more than the draft layer's chain allows (the
                // chain stops at its first draft then)
                lk = 0;
                if (o.spec_lookup > 0 && !eos && produced_n < max_new) {
                    lk = lookup.propose(W - 1, ldrafts.data());
                    if (lk < S) lk = 0;
                    for (int j = 0; j < lk; ++j) ver.ple_ahead(j + 1, ldrafts[(size_t) j]);
                }
                mtp.set_max_drafts(lk > 0 ? 1 : S - 1);
                if (fw)   // the draft layer catches up on the prompt tokens: each position's next token is the prompt's
                    for (int i = 0; i < T - 1; ++i) outv[(size_t) i] = (int32_t) ids[(size_t) (merge_from + i + 1)];
                const bool drafted = (o.mtp.empty() || eos || produced_n >= max_new ||
                                      mtp.draft(T, outv.data(), p, a, drafts.data(), err, dprob.data(),
                                                (float) req_spec_min_p, nullptr, &kept)) &&
                                     ver.wait_commit(err);
                if (!drive.join_adapt()) {
                    report("an adaptive refill failed");
                    return 1;
                }
                if (!drafted) {
                    report(err);
                    return 1;
                }
                if (ddump.on()) {   // the window's committed positions: rows, logits, and the drafts made after them
                    if (!ver.copy_logits(a + 1, dd_logits.data(), err)) { report(err); return 1; }
                    ddump.put_rows(ver.final_R_all(), a + 1, g.hc * g.n_embd);
                    for (int i = 0; i <= a; ++i)
                        ddump.put_meta((int32_t) (p + i), window[(size_t) i], outv[(size_t) i],
                                       dd_logits.data() + (size_t) i * (size_t) n_vocab, n_vocab);
                    const bool none = eos || produced_n >= max_new;
                    const float* ch = mtp.chances();
                    const int32_t d3[3] = {none ? -1 : drafts[0], none || W < 3 ? -1 : drafts[1], none || W < 4 ? -1 : drafts[2]};
                    const float p3[3] = {none ? 0.0f : dprob[0], none || W < 3 ? 0.0f : dprob[1], none || W < 4 ? 0.0f : dprob[2]};
                    const float c3[3] = {none ? 0.0f : ch[0], none || W < 3 ? 0.0f : ch[1], none || W < 4 ? 0.0f : ch[2]};
                    ddump.put_round((int32_t) p, T, a, d3, p3, c3, none ? 0 : kept);
                }
                if (eos) { finish = "stop"; break; }
                x = outv[(size_t) a];
                p += a + 1;
            }
            mtp.on_draft = nullptr;
            ver.set_logits_wanted(false);
            if (ddump.on()) {
                prefill.on_final = nullptr;
                ddump.close();
                if (ddump.overflow > 0)
                    std::fprintf(stderr, "lamina serve: --dump-draft-data: %lld values past FP16's range so far\n",
                                 (long long) ddump.overflow);
            }
            if (poison_at >= 0) {
                std::fprintf(stderr, "lamina serve: non-finite logits at position %lld: the request ends, and the next "
                                     "one reads its prompt from the start\n", (long long) poison_at);
                poisoned = true;
            }
            const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
            const int64_t hits1 = drive.d.cache_hits + drive.d.tier_entries, look1 = hits1 + drive.d.cache_refused;
            const TierCounters t1 = tier_counters(), &t0 = req_tiers;
            std::string per_tier;
            for (int t = 0; t < std::max(n_tiers, 1); ++t) {   // the first tier's fields even without one
                const TierCounters::Gpu &a = t0.gpu[t], &b = t1.gpu[t];
                const std::string nm = kTierName[t];
                auto field = [&](const char* key, int64_t v) {
                    per_tier += " " + nm + "_" + key + "=" + std::to_string(v);
                };
                field("entries", b.entries - a.entries);
                field("experts", b.experts - a.experts);
                field("layers", b.layers - a.layers);
                if (t == 0) per_tier += " second_cpu_layers=" + std::to_string(t1.cpu_layers - t0.cpu_layers);
                field("swaps", b.swaps - a.swaps);
                field("fills", b.fills - a.fills);
                field("dropped", b.dropped - a.dropped);
                field("empty_slots", tiers[(size_t) t].adapt.free_slots());
                field("prefetched", b.prefetched - a.prefetched);
                field("prefetch_used", b.prefetch_used - a.prefetch_used);
                if (drive.power[t].sleep_us > 0) {   // --second-gpu-sleep-us: the rounds it slept through
                    field("rounds", b.rounds - a.rounds);
                    field("asleep_rounds", b.rounds_asleep - a.rounds_asleep);
                    field("sleeps", b.sleeps - a.sleeps);
                }
            }
            serve_print("TIERS main_swaps=%lld main_fills=%lld main_dropped=%lld%s deterministic_adapt=%d\n",
                        (long long) (t1.main_swaps - t0.main_swaps), (long long) (t1.main_fills - t0.main_fills),
                        (long long) (t1.main_dropped - t0.main_dropped), per_tier.c_str(), o.deterministic_adapt ? 1 : 0);
            pcache.shed();
            print_cache();
            // DONE <generated> <prompt> <prompt ms> <decode ms> <finish> <drafts accepted> <drafts offered> <reused>
            // <expert-cache hits> <lookups>
            serve_print("DONE %lld %lld %.1f %.1f %s %lld %lld %lld %lld %lld\n", (long long) produced_n, (long long) n,
                        prompt_ms, decode_ms, finish, (long long) draft_accepted, (long long) draft_offered,
                        (long long) reuse, (long long) (hits1 - hits0), (long long) (look1 - look0));
            clocks.release_after(o.clocks_hold);
            const int64_t fresh = n - reuse;
            std::fprintf(stderr, "lamina serve: %lld prompt tokens (%lld cached) in %.0f ms (%.1f tok/s), %lld generated "
                                 "in %.0f ms (%.1f tok/s)\n", (long long) n, (long long) reuse, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * fresh / prompt_ms : 0.0, (long long) produced_n, decode_ms,
                         decode_ms > 0 ? 1000.0 * produced_n / decode_ms : 0.0);
            if (pcache.enabled()) std::fprintf(stderr, "lamina serve: prompt cache: %s\n", pcache.summary().c_str());
            check_stack_limit(o.main_gpu, o.main_gpu);
            for (const int d : o.tier_gpus) check_stack_limit(d, o.main_gpu);
            if (replace) replan();
            profile_dirty = true;
        }
        if (profile_dirty) save_profile("exit");   // QUIT, Ctrl+C, or the server closed stdin
        return 0;
    }

    // ---- plan v0.3 P5: the prompt's conditioning positions [0, n_prompt - 1) in batched chunks.  The token loop
    // then starts at the last prompt position, whose prediction is the first generated token.
    int64_t pos_start = 0;
    int64_t spec_pos = 0;   // plan v0.3 P6: where the speculative loop starts (0 = not used)
    lamina::prefill::Prefill prefill;
    lamina::prefill::ExpertRunner offload;
    lamina::prefill::PromptSplit psplit;   // (its second stage refers to the first: destroyed before it)
    PromptBuffers pbuf;
    double prefill_batched_ms = 0;
    if (o.prefill_chunk > 0 && n_prompt > 1) {
        const int64_t n_batched = n_prompt - 1;
        const bool path_ok = setup_prompt_path(prefill, offload, pbuf, psplit, err);
        const bool halves = path_ok && pbuf.split != nullptr && o.prompt_split_from > 0 && n_batched <= o.prefill_chunk &&
                            n_batched >= (int64_t) o.prompt_split_from;
        int64_t chunk = !path_ok ? 0 : halves ? half_chunk(n_batched)
                                              : prompt_chunk(n_batched, o.prefill_chunk, pbuf.offload != nullptr);
        const bool split_try = path_ok && pbuf.split != nullptr && (n_batched > o.prefill_chunk || halves);
        if (path_ok) pbuf.use_helper(!(split_try && pbuf.mid));
        std::vector<uint64_t> split_need;
        for (int st = 0; split_try && st < psplit.stages(); ++st)
            split_need.push_back(psplit.bytes_for(st, chunk, n_batched));
        bool taken = path_ok && pbuf.take(chunk, err, split_need);
        if (taken && halves && pbuf.split_regions.empty()) {   // the stages' caches cannot lend: one chunk
            chunk = n_batched;
            taken = pbuf.take(chunk, err);
        }
        if (!taken) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        if (pbuf.lend || pbuf.lend2)
            std::fprintf(stderr, "lamina: prompt path borrows %lld cache slots (%.2f GiB), %lld (%.2f GiB) on the "
                                 "second GPU\n", (long long) pbuf.loan.slots(), (double) pbuf.loan.bytes() / 1073741824.0,
                         (long long) pbuf.loan2.slots(), (double) pbuf.loan2.bytes() / 1073741824.0);
        else
            std::fprintf(stderr, "lamina: prompt path allocates its own buffers (no cache slots to borrow)\n");
        if (!o.mtp.empty()) {
            if (!mtp.bind(wt, &native_head, nullptr, err)) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            prefill.draft = o.mtp.empty() ? nullptr : &mtp;   // cell i pairs R_i with the token at i + 1 (every such token is in the prompt)
        }
        prefill.profile = o.prefill_profile;
        const bool split_on = !pbuf.split_regions.empty();
        if (pbuf.split != nullptr) psplit.set_profile(o.prefill_profile);
        const Clock::time_point tp0 = Clock::now();
        // LAMINA_PREFILL_CUT=n (tests): the prompt in two runs split at position n, as a follow-up turn continues a
        // cached prefix (the split's second stage copies that prefix's state in)
        const char* cut_env = std::getenv("LAMINA_PREFILL_CUT");
        const int64_t cut = cut_env != nullptr ? std::min<int64_t>(std::max<int64_t>(std::atoll(cut_env), 0), n_batched) : 0;
        int64_t run_at = 0, run_chunks = 0;   // --second-gpu-clocks: held from the prompt's last chunk on
        prefill.should_stop = [&] {
            if (pbuf.helping || (split_on && pbuf.mid) || run_at + run_chunks++ * chunk >= n_batched - chunk)
                clocks.hold();
            return false;
        };
        for (int64_t a = 0; a < n_batched;) {
            const int64_t b = a < cut ? cut : n_batched;
            run_at = a;
            run_chunks = 0;
            if ((split_on && !psplit.begin(pbuf.split_regions, chunk, a, n_batched, false, err)) ||
                !prefill.run(o.tokens.data() + a, b - a, a, err) || (split_on && !psplit.finish(err))) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            a = b;
        }
        prefill.should_stop = nullptr;
        // refill the lent slots from the arena and give them back to the decode tiers
        const size_t n_lent[3] = {pbuf.loan.lent.size(), pbuf.loan2.lent.size(), pbuf.loan3.lent.size()};
        const Clock::time_point tr = Clock::now();
        const bool through_tiers = o.adapt_every > 0 && !o.deterministic_adapt;
        if (through_tiers ? !pbuf.give_back_tiers(&tier, &tier2, n_tiers >= 2 ? &tiers[1].adapt : nullptr,
                                                  &prefill.routed(), *srcp, err)
                          : !pbuf.give_back(*srcp, err)) {
            std::fprintf(stderr, "lamina: refilling a lent slot failed: %s\n", err.c_str());
            return 1;
        }
        if (n_lent[0] + n_lent[1] + n_lent[2] > 0) {
            char third[48] = "";   // (the tier after the first: PromptBuffers::loan3)
            if (n_tiers >= 2) std::snprintf(third, sizeof third, ", %zu on the %s", n_lent[2], kTierName[1]);
            std::fprintf(stderr, "lamina: lent slots %s (%zu, %zu on the second GPU%s) in %.1f ms\n",
                         through_tiers ? "given back to the tiers" : "refilled", n_lent[0], n_lent[1], third,
                         std::chrono::duration<double, std::milli>(Clock::now() - tr).count());
        }
        prefill_batched_ms = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        prefill_ms += prefill_batched_ms;
        pos_start = n_batched;
        tok = o.tokens[(size_t) pos_start];
        // the PLE window of the token path: the two tokens before `pos_start`
        ss.ple_prev[0] = pos_start >= 2 ? (int32_t) o.tokens[(size_t) (pos_start - 2)] : -1;
        ss.ple_prev[1] = pos_start >= 1 ? (int32_t) o.tokens[(size_t) (pos_start - 1)] : -1;
        const lamina::prefill::PrefillStats& ps = prefill.stats();
        std::fprintf(stderr, "lamina: prefill %lld tokens in %lld chunks, %.1f ms (%.1f tok/s); experts "
                             "streamed %lld (%lld ahead), host %.1f ms, resident %lld; PLE %.1f ms\n",
                     (long long) ps.tokens, (long long) ps.chunks, ps.ms_total,
                     ps.ms_total > 0 ? 1000.0 * (double) ps.tokens / ps.ms_total : 0.0, (long long) ps.experts_streamed,
                     (long long) ps.experts_prefetched, ps.ms_experts_host, (long long) ps.experts_resident, ps.ms_ple);
        if (pbuf.offload != nullptr)
            std::fprintf(stderr, "lamina: prefill on the second GPU: experts streamed %lld (%lld ahead), "
                                 "resident %lld; %.1f ms queuing, %.1f ms GPU\n", (long long) offload.experts_streamed,
                         (long long) offload.experts_prefetched, (long long) offload.experts_resident, offload.ms_host,
                         offload.ms_gpu);
        if (pbuf.helping)
            std::fprintf(stderr, "lamina: prefill on the %s GPU: resident %lld; %.1f ms queuing, %.1f ms GPU\n", kTierName[1],
                         (long long) pbuf.helper.experts_resident, pbuf.helper.ms_host, pbuf.helper.ms_gpu);
        if (split_on) {
            const lamina::prefill::PrefillStats& s2 = psplit.stats();
            std::fprintf(stderr, "lamina: prefill split at layer %lld: the second stage %.1f ms (its experts "
                                 "streamed %lld (%lld ahead), resident %lld, host %.1f ms), the first waited %.1f ms to "
                                 "hand a chunk on, the end %.1f ms, the state's copy in %.1f ms\n",
                         (long long) psplit.at(), s2.ms_total, (long long) s2.experts_streamed,
                         (long long) s2.experts_prefetched, (long long) s2.experts_resident, s2.ms_experts_host,
                         psplit.ms_first_waited, psplit.ms_finish, psplit.ms_copy_in);
            if (pbuf.mid) {
                const lamina::prefill::PrefillStats& s3 = psplit.stats(1);
                std::fprintf(stderr, "lamina: prefill split at layer %lld: the third stage %.1f ms (its experts streamed "
                                     "%lld (%lld ahead), resident %lld, host %.1f ms); the second stage's share on the "
                                     "second GPU: experts streamed %lld (%lld ahead), resident %lld; %.1f ms queuing, "
                                     "%.1f ms GPU\n", (long long) psplit.at(1), s3.ms_total,
                             (long long) s3.experts_streamed, (long long) s3.experts_prefetched,
                             (long long) s3.experts_resident, s3.ms_experts_host,
                             (long long) pbuf.offload_mid.experts_streamed, (long long) pbuf.offload_mid.experts_prefetched,
                             (long long) pbuf.offload_mid.experts_resident, pbuf.offload_mid.ms_host,
                             pbuf.offload_mid.ms_gpu);
            }
        }
        if (o.prefill_profile) {
            const int n_st = split_on ? 1 + psplit.stages() : 1;
            for (int st = 0; st < n_st; ++st) {
                const lamina::prefill::PrefillStats& px = st == 0 ? ps : psplit.stats(st - 1);
                std::fprintf(stderr, "lamina: prefill GPU ms by section%s:",
                             st == 0 ? "" : st == 1 ? " (the second stage)" : " (the third stage)");
                for (int i = 0; i < lamina::prefill::kPsCount; ++i)
                    std::fprintf(stderr, "%s %s %.0f", i ? ";" : "", lamina::prefill::prefill_section_name(i),
                                 px.ms_section[i]);
                std::fprintf(stderr, "\n");
            }
        }
    }

    spec_pos = pos_start;   // the last prompt token is the first verify window

    // ================================ plan v0.3 P6: SPECULATIVE DECODING ================================
    //
    // Each round verifies [the last emitted token, drafts...] in one window; the window's argmax after token t
    // is exactly what greedy decode would emit there, so the first draft that differs ends the round and the
    // round emits (accepted drafts + 1) tokens.  `commit` keeps the state of the tokens that were emitted.
    const bool ended = o.stop_eos && !produced.empty() &&
                       std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) produced.back()) != o.eos_ids.end();
    if (spec_pos > 0 && (int64_t) produced.size() < o.max_new && !ended) {
        auto read_ids = [](const std::string& path, std::vector<int64_t>& ids) {
            std::ifstream in(path);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            std::string e;
            return (bool) in && parse_i64_list(text.c_str(), ids, e);
        };
        std::vector<int64_t> follow;
        if (!o.spec_follow.empty() && !read_ids(o.spec_follow, follow)) {
            std::fprintf(stderr, "lamina: cannot read --spec-follow %s\n", o.spec_follow.c_str());
            return 2;
        }
        // --spec-follow: the run ends with the continuation
        const int64_t max_new = follow.empty() ? o.max_new : std::min<int64_t>(o.max_new, (int64_t) follow.size());
        int64_t follow_differ = 0, follow_emitted = 0;
        if (thits.d_res == nullptr) {
            std::fprintf(stderr, "lamina: --spec needs the device residency table (--expert-profile, "
                                 "--expert-cache and the token graph)\n");
            return 2;
        }
        mem_mark("the head and the prompt path");
        lamina::core::Verifier ver;
        lamina::core::VerifyHits vh;
        vh.res = host_res.data();
        vh.cache_base = thits.cache_base;
        vh.slot_off = xcache.slot_offsets();
        vh.slots = xcache.slots();
        vh.blob = thits.blob;
        ver.set_split_head(split_head.get());
        ver.set_logits_wanted(!o.window_logits.empty());
        if (!ver.init(wt, g, ss, vh, native_head.loaded() ? &native_head : nullptr, o.max_window(), err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        const bool use_mtp = !o.mtp.empty();
        if (use_mtp && !mtp.bind(wt, &native_head, ver.final_R_all(), err)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        if (o.temperature > 0.0) {   // a sampled run: its windows draw as a request with these settings does
            lamina::kernels::SamplerParams sp;
            sp.greedy = false;
            sp.temperature = (float) o.temperature;
            sp.top_p = (float) o.top_p;
            sp.top_k = o.top_k;
            sp.min_p = std::clamp((float) o.min_p, 0.0f, 1.0f);
            sp.seed = o.seed ? o.seed : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
            ver.set_sampling(sp);
            mtp.set_sampling(sp);
        }
        mem_mark("the verifier and the drafter's binding");
        ver.set_host_rows(!o.window_hashes.empty());
        hook_verifier(ver);
        drive.d.plan = ver.plan_sink();
        drive.d.host_res = ver.residency();   // the snapshot the windows decide their GPU hits by
        drive.d.pcie_num = (int) (o.pcie_frac * 256.0 + 0.5);
        if (drive.d.pcie_num < 0) drive.d.pcie_num = 0;
        if (drive.d.pcie_num > 256) drive.d.pcie_num = 256;
        ver.set_pcie_share(drive.d.pcie_num > 0);
        const int64_t pcie0 = drive.d.pcie_experts;
        if (o.adapt_every > 0 && o.adapt_swaps > 0) drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
        if (o.prefill_chunk > 0 && n_prompt > 1) add_prompt_usage(drive.d.usage, prefill.routed(), g.n_expert);
        int64_t p = spec_pos;
        int32_t x = (int32_t) tok;
        const int W = o.max_window();
        std::vector<int32_t> drafts((size_t) W, 0);
        int kept = 0;   // the drafts the last round kept: the next window's
        std::vector<int64_t> window_hist((size_t) W + 1, 0);
        // the first window is the last prompt token alone (it produces the first generated token and the MTP's
        // first cell)
        bool first_window = true;
        if (use_mtp && !first_window &&
            !mtp.draft_first(ss.R, x, p - 1, drafts.data(), err, nullptr, (float) o.spec_min_p, nullptr, &kept)) {
            std::fprintf(stderr, "lamina: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> window((size_t) W), outv((size_t) W);
        std::vector<uint8_t> fdiff((size_t) W, 0);
        std::FILE* hashes = o.window_hashes.empty() ? nullptr : std::fopen(o.window_hashes.c_str(), "w");
        if (!o.window_hashes.empty() && hashes == nullptr) {
            std::fprintf(stderr, "lamina: cannot write %s\n", o.window_hashes.c_str());
            return 1;
        }
        std::FILE* wlog = o.window_logits.empty() ? nullptr : std::fopen(o.window_logits.c_str(), "w");
        if (!o.window_logits.empty() && wlog == nullptr) {
            std::fprintf(stderr, "lamina: cannot write %s\n", o.window_logits.c_str());
            return 1;
        }
        std::vector<float> wl(wlog != nullptr ? (size_t) W * (size_t) n_vocab : 0);
        std::vector<int32_t> wl_ids(wlog != nullptr ? (size_t) n_vocab : 0);
        auto write_logits = [&](int64_t k, int32_t emitted, const float* l) {   // generated token k's line
            constexpr int K = 64;
            double m = l[0], s = 0;
            for (int64_t i = 1; i < n_vocab; ++i) m = std::max(m, (double) l[i]);
            for (int64_t i = 0; i < n_vocab; ++i) s += std::exp((double) l[i] - m);
            const double lse = m + std::log(s);
            for (int64_t i = 0; i < n_vocab; ++i) wl_ids[(size_t) i] = (int32_t) i;
            std::partial_sort(wl_ids.begin(), wl_ids.begin() + K, wl_ids.end(),
                              [&](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
            std::fprintf(wlog, "%lld %d", (long long) k, (int) emitted);
            for (int j = 0; j < K; ++j)
                std::fprintf(wlog, " %d:%.6f", (int) wl_ids[(size_t) j], (double) l[wl_ids[(size_t) j]] - lse);
            std::fprintf(wlog, "\n");
        };
        std::vector<int64_t> accepted_hist((size_t) W, 0);
        int64_t rounds = 0, drafts_total = 0, drafts_ok = 0;
        clocks.hold();
        // prompt lookup: the text so far, the prompt and then each emitted token
        lamina::spec::SuffixDrafter lookup(o.spec_lookup, 32,
                                           o.spec_lookup > 0 ? (size_t) (n_prompt + max_new) + 16 : 16);
        if (o.spec_lookup > 0) {
            for (int64_t t : o.tokens) lookup.append((int32_t) t);
            for (int64_t t : produced) lookup.append((int32_t) t);
        }
        std::vector<int32_t> ldrafts((size_t) W, 0);
        int lk = 0;   // the next window's drafts from the lookup (0: the draft layer's)
        int64_t lookup_rounds = 0, lookup_drafts = 0, lookup_ok = 0;
        const double pool_ms0 = drive.cpu_ms;
        const int64_t misses0 = drive.d.multi_misses, entries0 = drive.d.multi_entries;
        const uint32_t sleeps0 = pool.sleeps();
        if (o.stats) drive.d.routed.assign((size_t) (g.n_layers * g.n_expert), 0);
        if (use_mtp)
            mtp.on_draft = [&](int j, int32_t tok, bool keeps) {   // the drafts the next window will verify
                if (lk == 0 && keeps) ver.ple_ahead(j + 1, tok);
            };
        while ((int64_t) produced.size() < max_new) {
            const Clock::time_point t0 = Clock::now();
            int T = use_mtp ? 1 + kept : o.spec;   // (without a draft layer: windows of zeros, a measurement arm)
            if (lk > 0) T = 1 + lk;
            if (first_window) T = 1;
            T = (int) std::min<int64_t>(T, o.max_context - p);   // near the context's end, the rows that fit
            ++window_hist[(size_t) T];
            window[0] = x;
            for (int i = 1; i < T; ++i) {
                window[(size_t) i] = lk > 0 ? ldrafts[(size_t) i - 1] : use_mtp ? drafts[(size_t) i - 1] : 0;
            }
            drive.d.layers = 0;
            drive.d.experts = 0;
            drive.d.failed = false;
            drive.pos = p;
            drive_window(&drive, T);
            drive.adapt_next = !drive.d.usage.empty() && ((rounds + 1) % o.adapt_every) == 0;
            drive.flush_next = !drive.d.usage.empty() && ((rounds + 2) % o.adapt_every) == 0;
            if (!ver.run(T, window.data(), p, &drive_pool_multi, &drive, outv.data(), err)) {
                drive.join_adapt();
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            if (drive.d.failed) {
                drive.join_adapt();
                std::fprintf(stderr, "lamina: the expert pool failed at layer %lld expert %lld: %s\n",
                             (long long) drive.d.fail_layer, (long long) drive.d.fail_expert,
                             drive.d.fail ? drive.d.fail : "(no message)");
                return 1;
            }
            if (wlog != nullptr && !ver.copy_logits(T, wl.data(), err)) {
                drive.join_adapt();
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            if (hashes != nullptr) {   // FNV-1a over the window's final residual rows
                const size_t n_floats = (size_t) T * (size_t) (g.hc * g.n_embd);
                uint64_t h = 1469598103934665603ull;
                const auto* bytes = (const uint8_t*) ver.final_R_host();
                for (size_t i = 0; i < n_floats * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
                std::fprintf(hashes, "%lld %lld %d %016llx", (long long) rounds, (long long) p, T, (unsigned long long) h);
                for (int i = 0; i < T; ++i) std::fprintf(hashes, " %d", (int) outv[(size_t) i]);
                std::fprintf(hashes, "\n");
            }
            if (!follow.empty()) {   // the continuation stands in for the argmax
                const size_t k0 = produced.size();
                for (int i = 0; i < T && k0 + (size_t) i < follow.size(); ++i) {
                    fdiff[(size_t) i] = outv[(size_t) i] != (int32_t) follow[k0 + (size_t) i];
                    outv[(size_t) i] = (int32_t) follow[k0 + (size_t) i];
                }
            }
            int a = 0;
            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
            if (lk > 0) {
                ++lookup_rounds;
                lookup_drafts += lk;
                lookup_ok += a;
            }
            if (first_window) {
                first_window = false;
                ttft_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
            }
            if (!ver.commit(a + 1, err, false)) {   // beside the draft
                drive.join_adapt();
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            ver.ple_ahead(0, outv[(size_t) a]);
            ++rounds;
            drafts_total += T - 1;
            drafts_ok += a;
            ++accepted_hist[(size_t) a];
            bool eos = false;
            for (int i = 0; i <= a && (int64_t) produced.size() < max_new && !eos; ++i) {
                if (wlog != nullptr)
                    write_logits((int64_t) produced.size(), outv[(size_t) i], wl.data() + (size_t) i * (size_t) n_vocab);
                produced.push_back(outv[(size_t) i]);
                if (o.spec_lookup > 0) lookup.append(outv[(size_t) i]);
                eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) outv[(size_t) i]) != o.eos_ids.end();
                if (!follow.empty()) { follow_differ += fdiff[(size_t) i]; ++follow_emitted; }
            }
            if (eos) {
                drive.join_adapt();
                if (!ver.wait_commit(err)) {
                    std::fprintf(stderr, "lamina: %s\n", err.c_str());
                    return 1;
                }
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                break;
            }
            // the next window's drafts: the lookup's when they are more than the draft layer's chain allows (the
            // chain stops at its first draft then)
            lk = 0;
            if (o.spec_lookup > 0 && (int64_t) produced.size() < max_new) {
                lk = lookup.propose(W - 1, ldrafts.data());
                if (lk < o.spec) lk = 0;
                for (int j = 0; j < lk; ++j) ver.ple_ahead(j + 1, ldrafts[(size_t) j]);
            }
            mtp.set_max_drafts(lk > 0 ? 1 : o.spec - 1);
            const bool drafted = (!use_mtp || (int64_t) produced.size() >= max_new ||
                                  mtp.draft(T, outv.data(), p, a, drafts.data(), err, nullptr, (float) o.spec_min_p,
                                            nullptr, &kept)) &&
                                 ver.wait_commit(err);
            if (!drive.join_adapt()) {
                std::fprintf(stderr, "lamina: %s\n", adapt_err.c_str());
                return 1;
            }
            if (!drafted) {
                std::fprintf(stderr, "lamina: %s\n", err.c_str());
                return 1;
            }
            x = outv[(size_t) a];
            p += a + 1;
            total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (rounds % 64 == 0)
                std::fprintf(stderr, "lamina: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                             (long long) produced.size(), (long long) rounds);
        }
        if (hashes != nullptr) std::fclose(hashes);
        if (wlog != nullptr) std::fclose(wlog);
        serve_print("%-24s %lld rounds of %d, drafts accepted %lld of %lld (%.3f), %.2f tokens per round\n",
                    "speculation", (long long) rounds, o.spec, (long long) drafts_ok, (long long) drafts_total,
                    drafts_total > 0 ? (double) drafts_ok / (double) drafts_total : 0.0,
                    rounds > 0 ? (double) (drafts_ok + rounds) / (double) rounds : 0.0);
        if (!follow.empty())
            serve_print("%-24s %lld of %lld emitted tokens differ from the %s\n", "follow",
                        (long long) follow_differ, (long long) follow_emitted, o.temperature > 0.0 ? "draw" : "argmax");
        if (o.spec_min_p > 0.0) {
            serve_print("%-24s", "window sizes");
            for (size_t i = 1; i < window_hist.size(); ++i) serve_print(" T%zu:%lld", i, (long long) window_hist[i]);
            serve_print("  (min draft probability %.2f)\n", o.spec_min_p);
        }
        serve_print("%-24s", "accepted per round");
        for (size_t i = 0; i < accepted_hist.size(); ++i) serve_print(" %zu:%lld", i, (long long) accepted_hist[i]);
        serve_print("\n");
        if (o.spec_lookup > 0)
            serve_print("%-24s %lld windows of its drafts, %lld of %lld accepted\n", "prompt lookup",
                        (long long) lookup_rounds, (long long) lookup_ok, (long long) lookup_drafts);
        if (rounds > 0)
            serve_print("%-24s wait for rings %.3f  pool %.3f  host %.3f  commit %.3f ms/round; CPU experts %.2f "
                        "distinct / %.2f routed per layer\n",
                        "verify window", ver.ms_wait / rounds, ver.ms_pool / rounds, ver.ms_host / rounds,
                        ver.ms_commit / rounds,
                        (double) (drive.d.multi_misses - misses0) / (double) (rounds * g.n_layers),
                        (double) (drive.d.multi_entries - entries0) / (double) (rounds * g.n_layers));
        if (rounds > 0)
            serve_print("%-24s gate/up %.3f  quantize %.3f  down %.3f ms/round; %.1f GB/s over the rows phases; "
                        "CPU pool call %.3f ms/round; %u worker sleeps; %lld thread moves\n", "pool multi",
                        pool.ms_multi_gu / rounds, pool.ms_multi_q / rounds, pool.ms_multi_down / rounds,
                        (double) pool.multi_bytes / 1e6 / std::max(1e-9, pool.ms_multi_gu + pool.ms_multi_down),
                        (drive.cpu_ms - pool_ms0) / rounds, pool.sleeps() - sleeps0, (long long) placement.moves);
        if (rounds > 0)
            serve_print("%-24s plan %.3f  activation quantize %.3f  jobs %.3f  run %.3f ms/round\n", "dispatch",
                        drive.d.ms_plan / rounds, drive.d.ms_actq / rounds, drive.d.ms_jobs / rounds,
                        drive.d.ms_run / rounds);
        ver.print_profile();
        if (rounds > 0 && !drive.d.usage.empty())
            serve_print("%-24s %lld experts swapped in and %lld into empty slots (every %d rounds, %.3f ms/round), "
                        "%lld moves dropped; %.1f MB/round copied\n", "adaptive tier", (long long) tier.swaps,
                        (long long) tier.fills, o.adapt_every, tier.ms / rounds, (long long) tier.dropped,
                        (double) tier.sent_bytes / 1e6 / (double) rounds);
        for (int t = 0; rounds > 0 && t < n_tiers; ++t) {   // the layers left to the CPU and the predictions: all tiers'
            const lamina::core::SecondGpu& gp = tiers[(size_t) t].gpu;
            const lamina::core::AdaptiveTier& ad = tiers[(size_t) t].adapt;
            serve_print("%-24s %.2f routed entries and %.2f experts per round in %.2f layers (%.2f left to the CPU), "
                        "its rows after the CPU's in %.2f layers, %.3f ms/round; %lld experts swapped in and %lld into "
                        "empty slots (%lld still empty, %lld moves dropped; its copies between windows, %.2f ms, at "
                        "%.1f GB/s); %.2f experts per round prefetched, %.2f of them used (%.3f ms/round of host "
                        "time, %lld predictions waited for)\n", (std::string(kTierName[t]) + " GPU").c_str(),
                        (double) gp.entries_done / (double) rounds, (double) gp.experts / (double) rounds,
                        (double) gp.layers / (double) rounds, (double) drive.d.tier_skipped / (double) rounds,
                        (double) ver.late2[t] / (double) rounds, ver.ms_late2[t] / (double) rounds,
                        (long long) ad.swaps, (long long) ad.fills,
                        (long long) ad.free_slots(), (long long) ad.dropped, drive.gap_ms,
                        ad.copy_rate() / 1e6, (double) gp.prefetch_copied / (double) rounds,
                        (double) gp.prefetch_used / (double) rounds, ver.ms_predict / (double) rounds,
                        (long long) ver.predict_late);
            if (const Drive::TierPower& pw = drive.power[t]; pw.sleep_us > 0)
                serve_print("%-24s asleep in %lld of %lld rounds, %lld sleeps (below %.0f us a layer of the pool without "
                            "it: %.0f predicted over the rounds awake, %.0f measured over the rounds asleep; %.1f of "
                            "its experts a round left to others)\n",
                            (std::string(kTierName[t]) + " GPU").c_str(), (long long) pw.rounds_asleep,
                            (long long) pw.rounds, (long long) pw.sleeps, pw.sleep_us,
                            pw.us_awake / (double) std::max<int64_t>(1, pw.rounds - pw.rounds_asleep),
                            pw.us_asleep / (double) std::max<int64_t>(1, pw.rounds_asleep),
                            (double) drive.d.tiers[t].slept / (double) rounds);
        }
        if (rounds > 0 && !drive.d.routed.empty()) {
            // the share of the routed entries the N most-routed experts of this run take
            std::vector<uint32_t> c = drive.d.routed;
            std::sort(c.begin(), c.end(), std::greater<uint32_t>());
            double total = 0;
            for (uint32_t v : c) total += v;
            serve_print("%-24s", "routing concentration");
            double acc = 0;
            size_t at = 0;
            for (size_t n : {1000, 2000, 4000, 6000, 8000, 10000, 12000, 16000, 20000}) {
                for (; at < n && at < c.size(); ++at) acc += c[at];
                serve_print(" %zu:%.3f", n, total > 0 ? acc / total : 0.0);
            }
            serve_print("  (top-N experts' share of %.0f routed entries)\n", total);
        }
        if (rounds > 0 && drive.d.pcie_num > 0)
            serve_print("%-24s %.2f distinct experts per layer read over PCIe (share %d/256 of the misses)\n",
                        "pcie experts", (double) (drive.d.pcie_experts - pcie0) / (double) (rounds * g.n_layers),
                        drive.d.pcie_num);
        (void) pool_ms0;
        if (use_mtp && rounds > 0)
            serve_print("%-24s %.3f ms/round drafting (%lld rounds), %.0f MiB of VRAM\n", "mtp",
                        mtp.ms_draft / (double) mtp.rounds, (long long) mtp.rounds, (double) mtp.vram_bytes() / 1048576.0);
        drive.d.host_res = host_res.data();   // the verifier's snapshot goes with it
    }

    if (routing != nullptr) {
        std::fclose(routing);
        drive.routing = nullptr;
        serve_print("%-24s %s (%lld records of layer, k, ids, weights)\n", "routing dumped",
                    o.dump_routing.c_str(), (long long) drive.records);
    }

    const int64_t decoded = (int64_t) produced.size();
    serve_print("prompt  :");
    for (int64_t t : o.tokens) serve_print(" %lld", (long long) t);
    serve_print("\noutput  :");
    for (int64_t t : produced) serve_print(" %lld", (long long) t);
    serve_print("\n");
    const double decode_ms = decoded > 0 ? total_ms / (double) decoded : 0.0;
    serve_print("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s\n", "decode", (long long) decoded, total_ms,
                decode_ms > 0.0 ? 1000.0 / decode_ms : 0.0);
    if (n_prompt > 1)
        serve_print("%-24s %lld tokens in %.1f ms  ->  %.2f tok/s  (time to first token %.1f ms)\n", "prefill",
                    (long long) (n_prompt - 1), prefill_ms,
                    prefill_ms > 0 ? 1000.0 * (double) (n_prompt - 1) / prefill_ms : 0.0, ttft_ms);

    if (o.stats) {
        serve_print("%-24s %.3f ms/token (wall clock)\n", "  per token", decode_ms);
        if (const std::string io = ple_table.io_report(); !io.empty()) serve_print("  %s\n", io.c_str());
        // **THE DENOMINATOR IS THE POSITIONS THE POOL ACTUALLY RAN ON, NOT THE DECODED TOKENS (A6).**
        // `drive_pool` is called once per layer per position and PREFILL runs the loop too, so accumulating
        // `cpu_ms` over prefill and then dividing by `decoded` inflates this figure.  `drive.calls / n_layers`
        // is the number of positions - the same correction the ring counters below already received, which is
        // why they print "of 192" rather than "240 of 192".
        const double pool_positions = g.n_layers > 0 ? (double) drive.calls / (double) g.n_layers : 0.0;
        serve_print("%-24s %.3f ms/token over %lld layers (%.0f positions, %lld dispatches)\n",
                    "  the CPU expert pool", pool_positions > 0.0 ? drive.cpu_ms / pool_positions : 0.0,
                    (long long) g.n_layers, pool_positions, (long long) drive.calls);
        // **AND WHERE INSIDE `run()` IT WENT.**  They were one number, which cannot tell a pool that is slow at
        // the WORK from one that is slow at the SYNCHRONISATION - opposite fixes: the drain, or the barrier that
        // closes the phase.
        if (pool_positions > 0.0) {
            double dr = 0, cl = 0;
            pool.phase_ms(dr, cl);
            const double per = pool_positions;
            serve_print("%-24s   drain %.3f  close %.3f  ms/token\n", "  pool phases", dr / per, cl / per);
        }
        serve_print("%-24s %lld blobs read\n", "  expert blobs", (long long) srcp->reads());
        // ---- **R4's DISPATCH MEASUREMENT: h, ON THE ENGINE'S OWN ROUTING.**  No offline trace, no corpus
        // question, no k-fold - these are the ids the router actually produced on this run.  Reported as
        // hits/lookups so it can be read directly as the h the cache would deliver, and alongside `refused`
        // so a full cache is visible rather than silently capping the rate.
        if (o.expert_cache > 0) {
            const int64_t look = drive.d.cache_hits + drive.d.cache_refused;
            serve_print("%-24s %lld of %lld = %.4f\n", "  expert-cache hits", (long long) drive.d.cache_hits,
                        (long long) look, look > 0 ? (double) drive.d.cache_hits / (double) look : 0.0);
        }
    }

    check_stack_limit(o.main_gpu, o.main_gpu);
    for (const int d : o.tier_gpus) check_stack_limit(d, o.main_gpu);
    return 0;
}
