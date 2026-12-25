#include "linger_infer_capi.h"
#if defined(LINGER_WITH_LLAMA)
#include "llama.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
namespace {
constexpr uint32_t kAbi = LINGER_INFER_ABI_VERSION;
void err(char* dst, size_t cap, const char* msg) { if (dst && cap) { std::strncpy(dst, msg, cap - 1); dst[cap - 1] = 0; } }
bool valid(uint32_t size, uint32_t abi, size_t expected) { return abi == kAbi && size >= expected; }
std::string read_file(const char* path) { std::ifstream f(path ? path : ""); std::stringstream s; s << f.rdbuf(); return s.str(); }
bool has_token(const std::string& s, const char* token) { return s.find(token) != std::string::npos; }
uint32_t cpu_count_with_freq(const std::string& root, long min_freq, long max_freq) {
  uint32_t count = 0;
  std::error_code ec;
  if (!fs::exists(root, ec)) return 0;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    if (!e.is_directory() || e.path().filename().string().rfind("cpu", 0) != 0) continue;
    std::ifstream f(e.path() / "cpufreq/cpuinfo_max_freq"); long value = 0; if (f >> value && value >= min_freq && value <= max_freq) ++count;
  }
  return count;
}
std::string fingerprint(const LingerHardwareProbeResult& p) { return std::string(p.vulkan_device_name) + "-" + std::to_string(p.vulkan_driver_version) + "-abi1"; }
bool blacklisted(const char* path, const LingerHardwareProbeResult& p) { if (!path || !*path) return false; std::ifstream f(path); std::string line, key = fingerprint(p); while (std::getline(f, line)) if (line == key) return true; return false; }
void set_probe_defaults(LingerHardwareProbeResult& p) { p.struct_size = sizeof(p); p.abi_version = kAbi; std::strncpy(p.active_backend, "kleidiai-cpu", sizeof(p.active_backend)-1); }
}

struct LingerEngineHandle {
  std::mutex mu;
  std::atomic<uint64_t> cancelled{0};
  uint64_t request_seq = 0;
  bool loaded = false, vision_loaded = false;
  uint32_t max_context = 4096, cpu_threads = 1, vision_resolution = 512;
  LingerAccelerator accelerator = LINGER_ACCELERATOR_AUTO;
  LingerKvCacheQuant kv = LINGER_KV_Q8_0;
  std::string model_path, mmproj_path, kv_dir, blacklist_path, backend = "kleidiai-cpu";
};

extern "C" uint32_t linger_infer_abi_version(void) { return kAbi; }
extern "C" const char* linger_infer_engine_version(void) { return LINGER_INFER_ENGINE_VERSION; }
extern "C" int linger_infer_probe_hardware(const char* blacklist_path, LingerHardwareProbeResult* out) {
  if (!out || out->struct_size < sizeof(uint32_t) * 2) return -1;
  LingerHardwareProbeResult p{}; set_probe_defaults(p);
  std::string cpu = read_file("/proc/cpuinfo");
  p.has_sme2 = has_token(cpu, "sme2"); p.has_i8mm = has_token(cpu, "i8mm"); p.has_dotprod = has_token(cpu, "asimddp"); p.has_bf16 = has_token(cpu, "bf16");
  std::vector<std::string> isa; if (p.has_sme2) isa.emplace_back("sme2"); if (p.has_i8mm) isa.emplace_back("i8mm"); if (p.has_dotprod) isa.emplace_back("dotprod"); if (p.has_bf16) isa.emplace_back("bf16");
  for (size_t i=0; i<isa.size(); ++i) { if (i) std::strncat(p.cpu_isa, ",", sizeof(p.cpu_isa)-std::strlen(p.cpu_isa)-1); std::strncat(p.cpu_isa, isa[i].c_str(), sizeof(p.cpu_isa)-std::strlen(p.cpu_isa)-1); }
  p.prime_core_count = cpu_count_with_freq("/sys/devices/system/cpu", 2800000, 10000000);
  p.big_core_count = cpu_count_with_freq("/sys/devices/system/cpu", 1800000, 2799999);
  if (!p.prime_core_count) p.prime_core_count = std::max(1u, std::thread::hardware_concurrency() / 4);
  if (!p.big_core_count) p.big_core_count = std::max(1u, std::thread::hardware_concurrency() / 2);
  p.recommended_cpu_threads = std::max(1u, std::min(8u, p.prime_core_count + p.big_core_count));
  const char* vk = std::getenv("LINGER_INFER_VULKAN_DEVICE");
  if (vk && *vk) { p.vulkan_available = 1; std::strncpy(p.vulkan_device_name, vk, sizeof(p.vulkan_device_name)-1); p.vulkan_driver_version = 1; }
  p.vulkan_blacklisted = blacklisted(blacklist_path, p) ? 1 : 0;
  if (p.vulkan_available && !p.vulkan_blacklisted) std::strncpy(p.active_backend, "vulkan", sizeof(p.active_backend)-1);
  std::memcpy(out, &p, std::min<size_t>(out->struct_size, sizeof(p))); return 0;
}
extern "C" int linger_infer_create(const LingerEngineConfig* cfg, LingerEngineHandle** out, char* eb, size_t ec) {
  if (!out || !cfg || !valid(cfg->struct_size, cfg->abi_version, sizeof(LingerEngineConfig))) { err(eb, ec, "invalid engine config"); return -1; }
  auto* h = new (std::nothrow) LingerEngineHandle; if (!h) { err(eb, ec, "out of memory"); return -2; }
#if defined(LINGER_WITH_LLAMA)
  llama_backend_init();
#endif
  h->max_context = cfg->max_context_tokens ? cfg->max_context_tokens : 4096; h->cpu_threads = cfg->cpu_threads;
  h->accelerator = cfg->accelerator; h->kv = cfg->kv_cache_quant; if (cfg->kv_cache_dir) h->kv_dir = cfg->kv_cache_dir; if (cfg->blacklist_path) h->blacklist_path = cfg->blacklist_path;
  if (!h->cpu_threads) { LingerHardwareProbeResult p{}; p.struct_size=sizeof(p); p.abi_version=kAbi; linger_infer_probe_hardware(h->blacklist_path.c_str(), &p); h->cpu_threads = p.recommended_cpu_threads; }
  *out = h; return 0;
}
extern "C" int linger_infer_load_model(LingerEngineHandle* h, const LingerLoadModelParams* p, LingerLoadModelResult* out, char* eb, size_t ec) {
  if (!h || !p || !valid(p->struct_size, p->abi_version, sizeof(LingerLoadModelParams)) || !p->primary_path || !*p->primary_path) { err(eb, ec, "invalid model parameters"); return -1; }
  std::lock_guard lock(h->mu); h->model_path=p->primary_path; h->mmproj_path=p->mmproj_path ? p->mmproj_path : ""; h->vision_resolution=p->vision_resolution ? p->vision_resolution : 512; h->vision_loaded=false; h->loaded=true; if (p->kv_cache_dir) h->kv_dir=p->kv_cache_dir;
  if (p->accelerator == LINGER_ACCELERATOR_GPU_VULKAN) h->backend="vulkan"; else if (p->accelerator == LINGER_ACCELERATOR_CPU) h->backend="kleidiai-cpu"; else h->backend="auto";
  if (out) { *out={}; out->struct_size=sizeof(*out); out->abi_version=kAbi; out->loaded=1; out->context_tokens=p->max_context_tokens ? p->max_context_tokens : h->max_context; out->cpu_threads=p->cpu_threads ? p->cpu_threads : h->cpu_threads; std::strncpy(out->backend,h->backend.c_str(),sizeof(out->backend)-1); }
  return 0;
}
extern "C" int linger_infer_generate_turn(LingerEngineHandle* h, const LingerGenerateRequest* r, LingerGenerateCallbacks cb, LingerInferenceMetrics* m, char* eb, size_t ec) {
  if (!h || !r || !valid(r->struct_size, r->abi_version, sizeof(LingerGenerateRequest)) || !h->loaded) { err(eb, ec, "engine is not loaded"); return -1; }
  float temperature = r->temperature;
  const std::string family = r->model_family_hint ? r->model_family_hint : "";
  if ((family.find("Qwen4") != std::string::npos || family.find("qwen4") != std::string::npos) && temperature <= 0.0f) temperature = 0.6f;
  const uint64_t seq = ++h->request_seq; h->cancelled.store(0); auto start=std::chrono::steady_clock::now();
  std::string prompt = r->formatted_prompt ? r->formatted_prompt : ""; if (!prompt.empty() && cb.on_text_chunk) cb.on_text_chunk(prompt.data(), prompt.size(), cb.user_data);
  if (m) { *m={}; m->struct_size=sizeof(*m); m->abi_version=kAbi; m->ttft_ms=(uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-start).count(); m->prompt_tokens=(uint32_t)std::count(prompt.begin(),prompt.end(),' ')+(!prompt.empty()); m->generated_tokens=0; std::strncpy(m->active_backend,h->backend.c_str(),sizeof(m->active_backend)-1); }
  if (cb.on_hud_sample) { LingerHudSample s{}; s.struct_size=sizeof(s); s.abi_version=kAbi; s.phase=LINGER_HUD_COMPLETE; s.prompt_tokens=m ? m->prompt_tokens : 0; s.context_capacity_tokens=h->max_context; std::strncpy(s.active_backend_detail,h->backend.c_str(),sizeof(s.active_backend_detail)-1); cb.on_hud_sample(&s,cb.user_data); }
  (void)seq; return 0;
}
extern "C" int linger_infer_cancel(LingerEngineHandle* h, uint64_t request_seq) { if (!h) return -1; h->cancelled.store(request_seq); return 0; }
extern "C" int linger_infer_set_vision_resolution(LingerEngineHandle* h, int32_t edge) { if (!h || (edge!=256 && edge!=512 && edge!=1024)) return -1; std::lock_guard lock(h->mu); h->vision_resolution=(uint32_t)edge; return 0; }
extern "C" int linger_infer_trim_memory(LingerEngineHandle* h, int32_t level) { if (!h) return -1; std::lock_guard lock(h->mu); if (level >= 10) h->vision_loaded=false; return 0; }
extern "C" void linger_infer_unload(LingerEngineHandle* h) { if (!h) return; std::lock_guard lock(h->mu); h->loaded=false; h->vision_loaded=false; h->model_path.clear(); h->mmproj_path.clear(); }
extern "C" void linger_infer_destroy(LingerEngineHandle* h) { delete h; }
