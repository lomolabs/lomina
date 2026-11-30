"""CPU-only sanitizer controls for the actual FlashNext MTP adapter source.

The CUDA row copy and drafter are fixtures. The complete production adapter
lambda and the drafter's exact output-clearing loop are compiled unchanged.
No CUDA library, model, backend, or GPU is used.
"""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(os.environ.get("LAMINA_TEST_OUTPUT", str(Path(tempfile.gettempdir()) / "lamina-public-controls")))
START = "        ops.draft = [&](int b, int first, int n, int64_t p, int a, const int32_t* picks,"
END = "        lamina::program::FlashBatchServe serving("
# LAMINA_BATCH_CYCLE=1: the adapter's two halves (ops.draft_begin / ops.draft_end), a block of their own before the
# one-phase adapter above, which stays exactly as it was
CYCLE_START = "            ops.draft_begin = [&]("
CYCLE_END = "        }   // LAMINA_BATCH_CYCLE adapter end"


def adapter(source):
    first = source.index(START)
    return source[first:source.index(END, first)]


def cycle_adapter(source):
    first = source.index(CYCLE_START)
    return source[first:source.index(CYCLE_END, first)]


def cycle_fixture(actual_cycle, clear_loop):
    return r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>
const int32_t* g_mrope = nullptr;   // the mrope table the last call set
namespace lamina::kernels {
inline constexpr int kVerifyMaxT = 8;
inline void mrope_table_set(const int32_t* t) { g_mrope = t; }
}
namespace lamina::program {
struct FlashSlot { static constexpr int kMaxDrafts = 7; };
}
// the two halves never copy on, or wait for, the main stream: the drafter copies on its own stream (draft_launch); no
// cudaSuccess / cudaMemcpyDeviceToDevice here, so a CUDA copy in the halves does not even compile
int cudaMemcpyAsync(void*, const void*, size_t, int, void*) { assert(false && "the cycle adapter used the main stream"); return 1; }
int cudaStreamSynchronize(void*) { assert(false && "the cycle adapter waited on the main stream"); return 1; }
void* main_stream = reinterpret_cast<void*>(0x1234);
struct Draft {
    int max_t_ = 8;
    float chances_[8]{};
    bool launch_fails = false, collect_fails = false;
    int wanted_kept = 1, chain = 1, chain_limit = -1;
    void set_max_drafts(int n) { chain_limit = n; }
    bool pending = false;
    int launches = 0, collects = 0, seen_n = -1, seen_a = -1;
    int64_t seen_p = -1;
    int32_t seen_pick = -1;
    const void* seen_src = nullptr; void* seen_dst = nullptr; size_t seen_bytes = 0;
    const int32_t* mrope_at_launch = nullptr; const int32_t* mrope_at_collect = nullptr;
    int32_t result = 0;
    bool draft_launch(int rows, const int32_t* picks, int64_t p, int a, std::string& e, const void* src, void* dst,
                      size_t bytes) {
        assert(!pending && "one round in flight per drafter");
        mrope_at_launch = g_mrope;
        if (launch_fails) { e = "fixture launch failure"; return false; }
        ++launches; seen_n = rows; seen_a = a; seen_p = p; seen_pick = picks[a];
        seen_src = src; seen_dst = dst; seen_bytes = bytes;
        std::memcpy(dst, src, bytes);   // the drafter stream's copy, ahead of its round
        pending = true;
        return true;
    }
    bool draft_collect(int32_t* drafts, std::string& e, float* probs, float, int*, int* n_kept) {
        assert(pending && "collected a round that was never launched");
        pending = false; ++collects;
        mrope_at_collect = g_mrope;
        if (collect_fails) { e = "fixture collect failure"; return false; }
        const int n = chain;
        for (int j = 0; j < n; ++j) drafts[j] = result + j;
''' + clear_loop + r'''
        *n_kept = wanted_kept;
        return true;
    }
};
struct Session { const int32_t* mrope = nullptr; };
struct Verifier {
    std::array<float, 32> rows{};
    const float* final_R_all() const { return rows.data(); }
};
struct Ops {
    std::function<bool(int,int,int,int64_t,int,const int32_t*,int,std::string&)> draft_begin;
    std::function<bool(int,int,int32_t*,int&,std::string&)> draft_end;
};
int argv1_max_drafts(int) { return 1; }
int main(int argc, char**) {
    Ops ops;
    struct { int hc = 2, n_embd = 2; } g;
    struct { float spec_min_p = 0; } o;
    Verifier ver;
    for (int i = 0; i < 32; ++i) ver.rows[(size_t)i] = float(i + 1);
    std::array<int32_t, 4> tables{};
    std::array<Session,4> sessions;
    std::array<Session*,4> batch_sessions;
    std::array<std::array<float,32>,4> staging{};
    std::array<float*,4> draft_rows;
    std::array<Draft,4> drafters;
    std::array<Draft*,4> batch_mtp;
    for (int b = 0; b < 4; ++b) {
        sessions[b].mrope = &tables[(size_t) b];
        batch_sessions[b] = &sessions[b]; draft_rows[b] = staging[b].data();
        batch_mtp[b] = &drafters[b]; drafters[b].result = 1000 + b;
    }
''' + actual_cycle + r'''
    const int32_t picks[2] = {71,72};
    if (argc > 1) {
        // an exactly max_drafts-sized heap output: the end copies no more than that, even when the drafter keeps a
        // longer chain (ASAN makes any overflow fatal)
        const int max_drafts = argv1_max_drafts(argc);
        auto out = std::make_unique<int32_t[]>((size_t) max_drafts);
        drafters[0].chain = 7; drafters[0].wanted_kept = 7;
        int n_out = -1; std::string err;
        assert(ops.draft_begin(0,0,1,90,0,picks,max_drafts,err));
        assert(ops.draft_end(0,max_drafts,out.get(),n_out,err));
        assert(n_out == max_drafts);
        for (int j = 0; j < n_out; ++j) assert(out[(size_t) j] == 1000 + j);
        return 0;
    }
    struct Output { uint32_t before = 0x12345678; std::array<int32_t,7> proposals; uint32_t after = 0xabcdef01; };
    for (int slots : {1,2,4}) {
        for (int max_drafts : {1,3,7}) {
            for (int round = 0; round < 16; ++round) {
                const int n = (round % 2) + 1, a = n - 1;
                for (int b = 0; b < slots; ++b) {   // every slot's draft begun first, as the scheduler does
                    drafters[b].chain = 1 + round % 7;
                    drafters[b].wanted_kept = round % 8 <= drafters[b].chain ? round % 8 : drafters[b].chain;
                    std::string err;
                    assert(ops.draft_begin(b,b*2,n,90+round,a,picks,max_drafts,err) && err.empty());
                    assert(drafters[b].chain_limit == max_drafts && drafters[b].mrope_at_launch == &tables[(size_t) b]);
                    assert(drafters[b].seen_n == n && drafters[b].seen_a == a);
                    assert(drafters[b].seen_p == 90+round && drafters[b].seen_pick == picks[a]);
                    assert(drafters[b].seen_dst == draft_rows[b] && drafters[b].seen_src == ver.rows.data() + b*2*4);
                    assert(drafters[b].seen_bytes == (size_t) n * 4 * sizeof(float));
                }
                for (int b = 0; b < slots; ++b) {   // then taken in slot order
                    Output out; out.proposals.fill(19); int n_out = -1; std::string err;
                    assert(ops.draft_end(b,max_drafts,out.proposals.data(),n_out,err));
                    assert(out.before == 0x12345678 && out.after == 0xabcdef01 && err.empty());
                    assert(drafters[b].mrope_at_collect == &tables[(size_t) b]);   // a chain step may capture
                    const int expected = std::min(drafters[b].wanted_kept, max_drafts);
                    assert(n_out == expected);
                    for (int j = 0; j < 7; ++j) assert(out.proposals[(size_t) j] == (j < expected ? 1000 + b + j : 19));
                    for (int j = 0; j < n*4; ++j) assert(staging[b][j] == ver.rows[b*2*4+j]);
                    assert(!drafters[b].pending);
                }
            }
        }
    }
    for (int b = 0; b < 4; ++b) {
        Output out; out.proposals.fill(19); int n_out = -1; std::string err;
        drafters[b].launch_fails = true; const int old = drafters[b].launches;
        assert(!ops.draft_begin(b,0,1,90,0,picks,3,err) && err == "fixture launch failure");
        assert(drafters[b].launches == old && !drafters[b].pending);
        drafters[b].launch_fails = false; err.clear();
        assert(ops.draft_begin(b,0,1,90,0,picks,3,err));
        drafters[b].collect_fails = true;
        assert(!ops.draft_end(b,3,out.proposals.data(),n_out,err));
        assert(out.proposals[0] == 19 && n_out == 0 && err == "fixture collect failure");
        assert(out.before == 0x12345678 && out.after == 0xabcdef01 && !drafters[b].pending);
        drafters[b].collect_fails = false;
    }
}
'''


def fixture(actual_adapter, clear_loop):
    return r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace lamina::kernels {
inline constexpr int kVerifyMaxT = 8;
inline void mrope_table_set(const int32_t*) {}
}
namespace lamina::program {
struct FlashSlot { static constexpr int kMaxDrafts = 7; };
}
constexpr int cudaSuccess = 0, cudaMemcpyDeviceToDevice = 1;
bool copy_fails = false, sync_fails = false, copy_pending = false;
void* queued_dst = nullptr;
const void* queued_src = nullptr;
size_t queued_bytes = 0;
void* main_stream = reinterpret_cast<void*>(0x1234);
int cudaMemcpy(void* dst, const void* src, size_t bytes, int kind) {
    assert(kind == cudaMemcpyDeviceToDevice && !copy_pending);
    if (copy_fails) return 1;
    queued_dst = dst; queued_src = src; queued_bytes = bytes; copy_pending = true;
    return 0;
}
int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, void* stream) {
    assert(stream == main_stream);
    return cudaMemcpy(dst, src, bytes, kind);
}
int cudaStreamSynchronize(void* stream) {
    assert(stream == main_stream && copy_pending);
    if (sync_fails) return 1;
    std::memcpy(queued_dst, queued_src, queued_bytes);
    copy_pending = false;
    return 0;
}
struct Draft {
    int max_t_ = 8;
    float chances_[8]{};
    bool fails = false;
    int wanted_kept = 1, chain = 1, chain_limit = -1;
    void set_max_drafts(int n) { chain_limit = n; }
    int calls = 0, seen_n = -1, seen_a = -1;
    int64_t seen_p = -1;
    int32_t seen_pick = -1;
    int32_t result = 0;
    bool draft(int rows, const int32_t* picks, int64_t p, int a, int32_t* drafts,
               std::string& e, float* probs, float, int*, int* n_kept) {
        // The fixture models a non-blocking draft stream reading private rows.
        assert(!copy_pending && "drafter launched before row copy completed");
        ++calls; seen_n = rows; seen_a = a; seen_p = p; seen_pick = picks[a];
        if (fails) { e = "fixture draft failure"; return false; }
        // The chain makes `chain` drafts (result, result+1, ...) and keeps `wanted_kept` of them.
        const int n = chain;
        for (int j = 0; j < n; ++j) drafts[j] = result + j;
''' + clear_loop + r'''
        *n_kept = wanted_kept;
        return true;
    }
};
struct Session { const int32_t* mrope = nullptr; };
struct Verifier {
    std::array<float, 32> rows{};
    const float* final_R_all() const { return rows.data(); }
};
struct Ops {
    std::function<bool(int,int,int,int64_t,int,const int32_t*,int,int32_t*,int&,std::string&)> draft;
};
int argv1_max_drafts(int) { return 1; }
int main(int argc, char**) {
    Ops ops;
    struct { int hc = 2, n_embd = 2; } g;
    struct { float spec_min_p = 0; } o;
    Verifier ver;
    for (int i = 0; i < 32; ++i) ver.rows[(size_t)i] = float(i + 1);
    std::array<Session,4> sessions;
    std::array<Session*,4> batch_sessions;
    std::array<std::array<float,32>,4> staging{};
    std::array<float*,4> draft_rows;
    std::array<Draft,4> drafters;
    std::array<Draft*,4> batch_mtp;
    for (int b = 0; b < 4; ++b) {
        batch_sessions[b] = &sessions[b]; draft_rows[b] = staging[b].data();
        batch_mtp[b] = &drafters[b]; drafters[b].result = 1000 + b;
    }
''' + actual_adapter + r'''
    const int32_t picks[2] = {71,72};
    if (argc > 1) {
        // An exactly max_drafts-sized heap output: the adapter must copy no more than that, even when the
        // drafter keeps a longer chain. ASAN makes any overflow fatal.
        const int max_drafts = argv1_max_drafts(argc);
        auto out = std::make_unique<int32_t[]>((size_t) max_drafts);
        drafters[0].chain = 7; drafters[0].wanted_kept = 7;
        int n_out = -1; std::string err;
        assert(ops.draft(0,0,1,90,0,picks,max_drafts,out.get(),n_out,err));
        assert(n_out == max_drafts);
        for (int j = 0; j < n_out; ++j) assert(out[(size_t) j] == 1000 + j);
        return 0;
    }
    struct Output { uint32_t before = 0x12345678; std::array<int32_t,7> proposals; uint32_t after = 0xabcdef01; };
    for (int slots : {1,2,4}) {
        for (int max_drafts : {1,3,7}) {
            for (int round = 0; round < 16; ++round) {
                for (int b = 0; b < slots; ++b) {
                    const int n = (round % 2) + 1, a = n - 1, first = b * 2;
                    Output out; out.proposals.fill(19); int n_out = -1; std::string err;
                    drafters[b].chain = 1 + round % 7;
                    drafters[b].wanted_kept = round % 8 <= drafters[b].chain ? round % 8 : drafters[b].chain;
                    assert(ops.draft(b,first,n,90+round,a,picks,max_drafts,out.proposals.data(),n_out,err));
                    assert(out.before == 0x12345678 && out.after == 0xabcdef01 && err.empty());
                    const int expected = std::min(drafters[b].wanted_kept, max_drafts);
                    assert(n_out == expected);
                    assert(drafters[b].chain_limit == max_drafts);   // the drafter chain stops at the scheduler's limit
                    for (int j = 0; j < 7; ++j) assert(out.proposals[(size_t) j] == (j < expected ? 1000 + b + j : 19));
                    assert(drafters[b].seen_n == n && drafters[b].seen_a == a);
                    assert(drafters[b].seen_p == 90+round && drafters[b].seen_pick == picks[a]);
                    for (int j = 0; j < n*4; ++j) assert(staging[b][j] == ver.rows[first*4+j]);
                }
            }
        }
    }
    for (int b = 0; b < 4; ++b) {
        Output out; out.proposals.fill(19); int n_out = -1; std::string err;
        copy_fails = true; const int old_calls = drafters[b].calls;
        assert(!ops.draft(b,0,1,90,0,picks,3,out.proposals.data(),n_out,err));
        assert(out.proposals[0] == 19 && n_out == 0 && drafters[b].calls == old_calls);
        assert(err == "slot MTP row copy failed");
        copy_fails = false; err.clear(); sync_fails = true; n_out = -1;
        assert(!ops.draft(b,0,1,90,0,picks,3,out.proposals.data(),n_out,err));
        assert(out.proposals[0] == 19 && n_out == 0 && drafters[b].calls == old_calls);
        assert(err == "slot MTP row copy failed");
        copy_pending = false; sync_fails = false; err.clear(); drafters[b].fails = true; n_out = -1;
        assert(!ops.draft(b,0,1,90,0,picks,3,out.proposals.data(),n_out,err));
        assert(out.proposals[0] == 19 && n_out == 0 && err == "fixture draft failure");
        assert(out.before == 0x12345678 && out.after == 0xabcdef01);
    }
}
'''


class BatchMtpAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")
        if cls.cxx is None:
            raise RuntimeError("C++ compiler required for the public adapter controls")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(prefix="batch-mtp-adapter-", dir=OUTPUT))
        cls.source = (ROOT / "src/program/generate.cpp").read_text()
        cls.mtp = (ROOT / "src/core/mtp.cpp").read_text()
        cls.actual = adapter(cls.source)
        cls.actual_cycle = cycle_adapter(cls.source)
        verify_header = (ROOT / "include/lamina/kernels/verify_kernels.hpp").read_text()
        match = re.search(r"inline constexpr int kVerifyMaxT = (\d+);", verify_header)
        if match is None or int(match.group(1)) != 8:
            raise RuntimeError("update the fixture for the actual verifier row capacity")
        if "batch > 0 || spec_lookup > 0 ? std::max(spec, lamina::kernels::kVerifyMaxT)" not in cls.source:
            raise RuntimeError("actual batch max_window contract changed")
        cls.clear_loop = "    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; chances_[j] = 0.0f; if (probs) probs[j] = 0.0f; }"
        if cls.mtp.count(cls.clear_loop) != 1:
            raise RuntimeError("actual MtpDrafter output-clearing contract changed")
        # draft() is exactly its two halves, so the one-phase adapter's drafter and the cycle adapter's are one code
        if "return draft_launch(T, tokens, p, a, err) && draft_collect(drafts, err, probs, min_p, n_drafts, n_kept);" not in cls.mtp:
            raise RuntimeError("actual MtpDrafter::draft is no longer draft_launch then draft_collect")

    def compile(self, name, code, sanitize):
        source = self.output / (name + ".cpp")
        binary = self.output / name
        source.write_text(code)
        flags = ["-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror"]
        if sanitize:
            flags += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
        result = subprocess.run([self.cxx, *flags, str(source), "-o", str(binary)], text=True, capture_output=True, timeout=60)
        (self.output / (name + "-compile.log")).write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        return binary

    def run_binary(self, binary, scalar=False):
        env = dict(os.environ, ASAN_OPTIONS="detect_leaks=0:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
        result = subprocess.run([str(binary), *(["scalar"] if scalar else [])], env=env, text=True, capture_output=True, timeout=20)
        (self.output / (binary.name + ("-scalar" if scalar else "") + ".log")).write_text(result.stdout + result.stderr)
        return result

    def test_actual_adapter_and_drafter_clear_contract_under_sanitizers(self):
        self.assertIn("proposals.data()", self.actual)
        self.assertIn("n_out = kept;", self.actual)
        binary = self.compile("fixed-sanitized", fixture(self.actual, self.clear_loop), True)
        for scalar in (False, True):
            result = self.run_binary(binary, scalar)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_unclamped_multi_draft_copy_reproduces_asan_heap_overflow(self):
        clamp = "std::min(max_drafts, lamina::program::FlashSlot::kMaxDrafts)"
        self.assertEqual(self.actual.count(clamp), 1)
        unclamped = self.actual.replace(clamp, "std::max(max_drafts, lamina::program::FlashSlot::kMaxDrafts)")
        binary = self.compile("unclamped-sanitized", fixture(unclamped, self.clear_loop), True)
        result = self.run_binary(binary, True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AddressSanitizer: heap-buffer-overflow", result.stderr)

    def test_previous_default_stream_copy_lacks_required_completion(self):
        unsafe = self.actual.replace("cudaMemcpyAsync(", "cudaMemcpy(").replace(
            "cudaMemcpyDeviceToDevice,\n                                main_stream) != cudaSuccess || cudaStreamSynchronize(main_stream) != cudaSuccess",
            "cudaMemcpyDeviceToDevice) != cudaSuccess")
        self.assertNotIn("cudaStreamSynchronize", unsafe)
        self.assertNotIn("cudaMemcpyAsync", unsafe)
        binary = self.compile("historical-unsynchronized", fixture(unsafe, self.clear_loop), False)
        result = self.run_binary(binary, True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("drafter launched before row copy completed", result.stderr)

    def test_fixed_release_adapter_and_scalar_publication(self):
        binary = self.compile("fixed-release", fixture(self.actual, self.clear_loop), False)
        result = self.run_binary(binary)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cycle_adapter_halves_under_sanitizers(self):
        self.assertIn("draft_launch(", self.actual_cycle)
        self.assertIn("draft_collect(", self.actual_cycle)
        self.assertNotIn("main_stream", self.actual_cycle)
        binary = self.compile("cycle-sanitized", cycle_fixture(self.actual_cycle, self.clear_loop), True)
        for scalar in (False, True):
            result = self.run_binary(binary, scalar)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_cycle_adapter_unclamped_copy_reproduces_asan_heap_overflow(self):
        clamp = "std::min(max_drafts, lamina::program::FlashSlot::kMaxDrafts)"
        self.assertEqual(self.actual_cycle.count(clamp), 1)
        unclamped = self.actual_cycle.replace(clamp, "std::max(max_drafts, lamina::program::FlashSlot::kMaxDrafts)")
        binary = self.compile("cycle-unclamped-sanitized", cycle_fixture(unclamped, self.clear_loop), True)
        result = self.run_binary(binary, True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("AddressSanitizer: heap-buffer-overflow", result.stderr)

    def test_cycle_adapter_without_end_mrope_is_caught(self):
        # the end sets the slot's mrope table again (a chain step may capture there); without it the fixture sees the
        # last begun slot's table
        marker = "                n_out = 0;   // no stale proposals on any failure path\n                lamina::kernels::mrope_table_set(batch_sessions[(size_t) b]->mrope);\n"
        self.assertEqual(self.actual_cycle.count(marker), 1)
        missing = self.actual_cycle.replace(marker, "                n_out = 0;\n")
        binary = self.compile("cycle-no-end-mrope", cycle_fixture(missing, self.clear_loop), False)
        result = self.run_binary(binary)
        self.assertNotEqual(result.returncode, 0)

    @classmethod
    def tearDownClass(cls):
        receipt = {"schema": 1, "kind": "lamina-batch-mtp-adapter-public-controls-v2",
                   "source_root": str(ROOT), "actual_adapter_sha256": hashlib.sha256(cls.actual.encode()).hexdigest(),
                   "actual_drafter_clear_loop_sha256": hashlib.sha256(cls.clear_loop.encode()).hexdigest(),
                   "actual_cycle_adapter_sha256": hashlib.sha256(cls.actual_cycle.encode()).hexdigest(),
                   "cuda_and_drafter_math": "fixtures; no GPU/model execution", "output": str(cls.output)}
        (cls.output / "SOURCE-INPUTS.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        print("PUBLIC adapter artifacts:", cls.output)


if __name__ == "__main__":
    unittest.main()
