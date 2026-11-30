"""PUBLIC CPU regression for Service::prepare's cached-image lifetime.

Compiles the exact current function body with inert Tokenizer/Engine/Vision
interfaces. A deterministic max_context barrier stops request A after encoding;
request B makes one try_lock attempt, then simulates 65-image cache eviction.
The previous scope permits eviction before A copies; the fixed scope excludes it.
This extracted-function test is not native HTTP, real vision or GPU acceptance.

Set LAMINA_NLOHMANN_INCLUDE to llama.cpp's vendor directory if needed. Optional
LAMINA_PREPARE_SOURCE chooses an original source file for the negative/baseline
run; no source is edited. Outputs go to LAMINA_CPU_FIXTURE_ROOT or system tmp.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get('LAMINA_PREPARE_SOURCE', str(ROOT / 'src/server/service_run.cpp')))

HARNESS = r'''
#include <nlohmann/json.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using json = nlohmann::json;
using namespace std::chrono_literals;
thread_local bool request_a = false;
std::filesystem::path root;
std::mutex barrier_mu;
std::condition_variable barrier_cv;
bool a_context = false, a_go = false, b_tried = false, b_available = false, b_done = false;
struct Cancel { bool is_set() const { return false; } };
struct ClientGone : std::runtime_error { ClientGone():runtime_error("gone"){} };
struct RequestError : std::runtime_error { using runtime_error::runtime_error; };
struct EngineStarting : std::runtime_error { using runtime_error::runtime_error; };
constexpr int64_t kCtxSlack = 0;
const json& jget(const json& object, const char* key) {
    static const json nil; auto it = object.find(key); return it == object.end() ? nil : *it;
}
bool is_url(const std::string& value) { return value.rfind("http", 0) == 0; }
std::vector<std::string> images_of(const json& value) { return value[0]["images"].get<std::vector<std::string>>(); }
void say(const std::string&) {}
std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary); if (!in) throw std::runtime_error("cannot open cached image");
    return std::string(std::istreambuf_iterator<char>(in), {});
}
void write_file(const std::filesystem::path& path, const std::string& text) { std::ofstream(path) << text; }
std::string combined_embeddings_path(const std::string&, uintmax_t) { return (root / (request_a ? "combined-a" : "combined-b")).string(); }
void write_temporary(const std::string& path, const std::vector<std::string>& parts) {
    std::ofstream out(path); for (const auto& part : parts) out << read_file(part);
}
struct Tokenizer {
    std::vector<int32_t> encode(const std::string& value, bool special) {
        return {value == "<|vision_start|>" ? 1 : special ? 2 : 3};
    }
    std::string decode(const std::vector<int32_t>&) { return "<think>\n"; }
};
struct Engine {
    int64_t max_context() const {
        if (request_a) {
            std::unique_lock<std::mutex> lock(barrier_mu); a_context = true; barrier_cv.notify_all();
            if (!barrier_cv.wait_for(lock, 3s, [] { return a_go; })) throw std::runtime_error("bounded context barrier");
        }
        return 32768;
    }
    int64_t known_ctx() const { return 32768; }
    bool starting() const { return false; }
};
struct Vision {
    std::string dir;
    static std::string download(const std::string& value) { return value; }
    std::vector<std::pair<std::string, int64_t>> encode_all(const std::vector<std::pair<std::string,bool>>& sources, Cancel*) {
        std::vector<std::pair<std::string,int64_t>> result;
        if (!request_a) {
            // The enabled native cache is oldest-first at 64 entries; this
            // controlled peer has enough distinct images to evict A's entries.
            std::filesystem::remove(root / "cached-a-0"); std::filesystem::remove(root / "cached-a-1");
        }
        for (size_t i=0; i<sources.size(); ++i) {
            auto name = root / ((request_a ? "cached-a-" : "cached-b-") + std::to_string(i));
            write_file(name, request_a ? "A" : "B"); result.emplace_back(name.string(), 1);
        }
        return result;
    }
};
struct Prepared { std::vector<int32_t> ids; bool thinking; int64_t max_new; };
struct Service {
    struct Embeddings { std::string path; std::vector<std::string> keys; };
    static thread_local Embeddings embeddings;
    std::timed_mutex fifo; bool offline = true, fit_max_tokens = false;
    Tokenizer tok; Engine* engine; Vision* vision;
    std::unique_lock<std::timed_mutex> turn(Cancel*) {
        std::unique_lock<std::timed_mutex> lock(fifo, std::defer_lock);
        if (request_a) lock.lock();
        else {
            bool available = lock.try_lock();
            { std::lock_guard<std::mutex> guard(barrier_mu); b_available = available; b_tried = true; barrier_cv.notify_all(); }
            if (!available) lock.lock();
        }
        return lock;
    }
    json note_unreadable_tool_images(json&, Cancel*) { return json::object(); }
    std::vector<int32_t> encode_prompt(const json& messages, const json&, const json&) {
        std::vector<int32_t> ids;
        for (size_t i=0; i<messages[0]["images"].size(); ++i) { ids.push_back(1); ids.push_back(2); }
        return ids;
    }
    void forget_prompt(const std::vector<int32_t>&) {}
    json resolve_prefix(const json&,const json&,const json&,const json&,const std::vector<int32_t>&,bool) { return nullptr; }
    Prepared prepare(json&,const json&,const json&,std::optional<int64_t>,const std::optional<std::string>&,json*,Cancel*);
};
thread_local Service::Embeddings Service::embeddings;
// BEGIN EXACT SOURCE FUNCTION
__PREPARE__
// END EXACT SOURCE FUNCTION
int main(int argc, char** argv) {
    if (argc != 2) return 2; root=argv[1]; std::filesystem::create_directories(root);
    Engine engine; Vision vision; vision.dir=root.string(); Service service; service.engine=&engine; service.vision=&vision;
    std::atomic<bool> first_ok=false, peer_ok=false;
    std::thread first([&] {
        request_a=true; json messages=json::array({{{"images",json::array({"first","second"})}}}); Cancel cancel;
        try { service.prepare(messages,nullptr,json::object(),64,std::nullopt,nullptr,&cancel);
              first_ok=read_file(Service::embeddings.path)=="AA"; } catch(const std::exception&) {}
    });
    { std::unique_lock<std::mutex> lock(barrier_mu); if(!barrier_cv.wait_for(lock, 3s, [] {return a_context;})) return 3; }
    std::thread peer([&] {
        json images=json::array(); for(int i=0;i<65;++i) images.push_back("distinct-"+std::to_string(i));
        json messages=json::array({{{"images",images}}}); Cancel cancel;
        try { service.prepare(messages,nullptr,json::object(),64,std::nullopt,nullptr,&cancel); peer_ok=true; } catch(const std::exception&) {}
        { std::lock_guard<std::mutex> lock(barrier_mu); b_done=true; barrier_cv.notify_all(); }
    });
    { std::unique_lock<std::mutex> lock(barrier_mu);
      if(!barrier_cv.wait_for(lock, 3s, [] {return b_tried;})) return 4;
      if(b_available && !barrier_cv.wait_for(lock, 3s, [] {return b_done;})) return 5;
      a_go=true; barrier_cv.notify_all(); }
    first.join(); peer.join();
    std::cout << json({{"first_copy_ok",bool(first_ok)}, {"peer_copy_ok",bool(peer_ok)},
                      {"peer_acquired_before_first_copy",b_available}, {"peer_distinct_images",65}}).dump() << "\n";
    return 0;
}
'''


def function(source):
    text = source.read_text()
    start = text.index('Prepared Service::prepare(')
    end = text.index('\njson Service::resolve_prefix(', start)
    return text[start:end].rstrip()


def previous_scope(body):
    if 'std::unique_lock<std::timed_mutex> vision_turn;' not in body:
        return body
    body = body.replace('    std::unique_lock<std::timed_mutex> vision_turn;\n', '')
    body = body.replace('        vision_turn = turn(cancel);\n        encoded = vision->encode_all(sources, cancel);',
        '        { const auto held = turn(cancel); encoded = vision->encode_all(sources, cancel); }')
    body = body.replace('        vision_turn.unlock();\n', '')
    return body


class PrepareCacheLifetime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = os.environ.get('CXX') or shutil.which('c++')
        candidates = [Path(os.environ.get('LAMINA_NLOHMANN_INCLUDE', '/nonexistent')),
            Path('/usr/include'), ROOT / 'build/_deps/lamina_llamacpp-src/vendor']
        cls.include = next((path for path in candidates if (path / 'nlohmann/json.hpp').is_file()), None)
        if not cls.compiler or cls.include is None: raise unittest.SkipTest('Host C++ compiler and nlohmann headers required; no GPU')
        base = Path(os.environ.get('LAMINA_CPU_FIXTURE_ROOT', str(Path(tempfile.gettempdir()) / 'lamina-public-cpu-controls')))
        base.mkdir(parents=True, exist_ok=True)
        cls.directory = Path(tempfile.mkdtemp(prefix='vision-lifetime-', dir=base))
        cls.body = function(SOURCE)

    def execute_body(self, body, label):
        source = self.directory / (label + '.cpp'); binary = self.directory / label
        source.write_text(HARNESS.replace('__PREPARE__', body))
        result = subprocess.run([self.compiler, '-std=c++20', '-pthread', '-O1', '-I', str(self.include), str(source), '-o', str(binary)],
            capture_output=True, text=True, timeout=45)
        (self.directory / (label + '-compile.log')).write_text(result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        execution = subprocess.run([str(binary), str(self.directory / (label + '-cache'))], capture_output=True, text=True, timeout=10)
        self.assertEqual(execution.returncode, 0, execution.stderr[-2000:])
        value = json.loads(execution.stdout)
        (self.directory / (label + '-receipt.json')).write_text(json.dumps({'kind': 'exact-prepare-function-CPU-fixture',
            'source_path': str(SOURCE), 'source_file_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'function_body_sha256': hashlib.sha256(body.encode()).hexdigest(),
            'generated_harness_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(), 'results': value,
            'real_native_HTTP': False, 'real_vision_or_GPU': False}, indent=2) + '\n')
        return value

    def test_current_prepare_preserves_cached_images_until_combined_copy(self):
        result = self.execute_body(self.body, 'actual-current-function')
        self.assertTrue(result['first_copy_ok'], result)
        self.assertTrue(result['peer_copy_ok'], result)
        self.assertFalse(result['peer_acquired_before_first_copy'], result)

    def test_previous_unlock_scope_reproduces_cache_eviction_before_copy(self):
        result = self.execute_body(previous_scope(self.body), 'previous-scope-negative-control')
        self.assertFalse(result['first_copy_ok'], result)
        self.assertTrue(result['peer_copy_ok'], result)
        self.assertTrue(result['peer_acquired_before_first_copy'], result)


if __name__ == '__main__': unittest.main()
