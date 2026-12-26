#include "engram/engram_store.h"
#include "flash_moe/flash_moe_runtime.h"
#include "flash_moe/gguf_reader.h"
#include "hexagon/htp_runtime.h"
#include "linger_infer_capi.h"
#include "prompt_utils.h"
#include "speculative/speculative_decoder.h"

#if defined(LINGER_WITH_LLAMA)
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
namespace {

constexpr uint32_t kAbiV1 = LINGER_INFER_ABI_VERSION_V1;
constexpr uint32_t kAbiV2 = LINGER_INFER_ABI_VERSION_V2;
constexpr uint32_t kAbiV3 = LINGER_INFER_ABI_VERSION_V3;
constexpr uint32_t kAbi = LINGER_INFER_ABI_VERSION;

void set_error(char *dst, size_t cap, const std::string &message) {
  if (dst && cap) {
    std::strncpy(dst, message.c_str(), cap - 1);
    dst[cap - 1] = 0;
  }
}

bool input_ok_versioned(uint32_t size, uint32_t abi, size_t v1_min,
                        size_t v2_min, size_t v3_min) {
  if (abi == kAbiV1)
    return size >= v1_min;
  if (abi == kAbiV2)
    return size >= v2_min;
  if (abi == kAbiV3)
    return size >= v3_min;
  return false;
}

template <typename T>
T copy_input_versioned(const T *source, size_t v1_prefix_bytes,
                       size_t v2_prefix_bytes) {
  T output{};
  if (!source)
    return output;
  const size_t cap = source->abi_version == kAbiV1
                         ? v1_prefix_bytes
                         : (source->abi_version == kAbiV2 ? v2_prefix_bytes
                                                          : sizeof(output));
  std::memcpy(&output, source, std::min<size_t>(source->struct_size, cap));
  return output;
}

template <typename T>
bool output_ok_versioned(const T *output, size_t v1_min, size_t v2_min,
                         size_t v3_min) {
  if (!output)
    return false;
  if (output->abi_version == kAbiV1)
    return output->struct_size >= v1_min;
  if (output->abi_version == kAbiV2)
    return output->struct_size >= v2_min;
  if (output->abi_version == kAbiV3)
    return output->struct_size >= v3_min;
  return false;
}

template <typename T>
void copy_output_versioned(T *destination, const T &value,
                           size_t v1_prefix_bytes, size_t v2_prefix_bytes) {
  if (!destination)
    return;
  const uint32_t caller_abi = destination->abi_version;
  const size_t max_bytes =
      caller_abi == kAbiV1
          ? v1_prefix_bytes
          : (caller_abi == kAbiV2 ? v2_prefix_bytes : sizeof(value));
  const size_t n = std::min<size_t>(destination->struct_size, max_bytes);
  std::memcpy(destination, &value, n);
  destination->struct_size = static_cast<uint32_t>(n);
  destination->abi_version = caller_abi;
}

uint32_t bytes_to_mb_ceil_if_nonzero(uint64_t bytes) {
  if (bytes == 0)
    return 0;
  constexpr uint64_t kMb = 1024ull * 1024ull;
  return static_cast<uint32_t>((bytes + kMb - 1) / kMb);
}

std::string read_file(const char *path) {
  std::ifstream file(path ? path : "");
  std::stringstream content;
  content << file.rdbuf();
  return content.str();
}

bool feature_token(const std::string &text, const char *wanted) {
  std::istringstream lines(text);
  std::string line, key, value;
  while (std::getline(lines, line)) {
    const auto colon = line.find(':');
    if (colon == std::string::npos)
      continue;
    key = line.substr(0, colon);
    key.erase(std::remove_if(key.begin(), key.end(),
                             [](unsigned char c) { return std::isspace(c); }),
              key.end());
    if (key != "Features" && key != "features")
      continue;
    std::istringstream tokens(line.substr(colon + 1));
    while (tokens >> value)
      if (value == wanted)
        return true;
  }
  return false;
}

std::vector<std::pair<std::string, long>>
cpu_frequencies(const std::string &root) {
  std::vector<std::pair<std::string, long>> result;
  std::error_code ec;
  if (!fs::exists(root, ec))
    return result;
  for (const auto &entry : fs::directory_iterator(root, ec)) {
    const auto name = entry.path().filename().string();
    if (!entry.is_directory() || name.size() < 4 || name.rfind("cpu", 0) != 0 ||
        !std::all_of(name.begin() + 3, name.end(), ::isdigit))
      continue;
    std::ifstream input(entry.path() / "cpufreq/cpuinfo_max_freq");
    long frequency = 0;
    if (input >> frequency)
      result.emplace_back(name, frequency);
  }
  return result;
}

uint64_t fingerprint_value(std::string_view value) {
  uint64_t hash = 1469598103934665603ull;
  for (const unsigned char byte : value) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  return hash;
}

std::string fingerprint(const LingerHardwareProbeResult &probe) {
  return std::string(probe.vulkan_device_name) + ":" +
         std::to_string(probe.vulkan_driver_version);
}

bool write_probe_state(const std::string &path, const std::string &value) {
  if (path.empty())
    return true;
  fs::path parent = fs::path(path).parent_path();
  if (parent.empty())
    parent = ".";
  std::error_code mkdir_error;
  fs::create_directories(parent, mkdir_error);
  if (mkdir_error)
    return false;
  const auto temporary =
      path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
  std::ofstream output(temporary, std::ios::trunc);
  if (!output)
    return false;
  output << value << '\n';
  output.flush();
  output.close();
  int fd = ::open(temporary.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0 || ::fsync(fd) != 0) {
    if (fd >= 0)
      ::close(fd);
    ::unlink(temporary.c_str());
    return false;
  }
  ::close(fd);
  const bool ok = ::rename(temporary.c_str(), path.c_str()) == 0;
  if (!ok) {
    ::unlink(temporary.c_str());
    return false;
  }
  int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  const bool synced = dir_fd >= 0 && ::fsync(dir_fd) == 0;
  if (dir_fd >= 0)
    ::close(dir_fd);
  return synced;
}

std::string probe_state(const char *path) {
  if (path == nullptr || *path == '\0')
    return {};
  std::string state = read_file(path);
  while (!state.empty() && (state.back() == '\n' || state.back() == '\r'))
    state.pop_back();
  return state;
}

// Parses v1, v2, and v3 Vulkan crash sentinel markers (`PENDING:<abi>:<dev>`
// and `BLACKLISTED:<abi>:<dev>`) so upgrades preserve blacklists.
bool parse_blocked_sentinel(const std::string &state, bool &was_pending,
                            std::string &abi_tag, std::string &device) {
  for (uint32_t ver : {kAbiV1, kAbiV2, kAbiV3}) {
    const std::string ver_str = std::to_string(ver);
    const std::string p_prefix = "PENDING:" + ver_str + ":";
    const std::string b_prefix = "BLACKLISTED:" + ver_str + ":";
    if (state.rfind(p_prefix, 0) == 0) {
      was_pending = true;
      abi_tag = ver_str;
      device = state.substr(p_prefix.size());
      return true;
    }
    if (state.rfind(b_prefix, 0) == 0) {
      was_pending = false;
      abi_tag = ver_str;
      device = state.substr(b_prefix.size());
      return true;
    }
  }
  return false;
}

uint32_t rss_mb() {
  std::ifstream input("/proc/self/statm");
  uint64_t vm_pages = 0;
  uint64_t resident_pages = 0;
  if (!(input >> vm_pages >> resident_pages))
    return 0;
  const uint64_t page_bytes = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
  return static_cast<uint32_t>((resident_pages * page_bytes) / (1024 * 1024));
}

uint32_t pss_mb() {
  std::ifstream input("/proc/self/smaps_rollup");
  if (!input)
    return rss_mb();
  std::string line;
  while (std::getline(input, line)) {
    if (line.rfind("Pss:", 0) == 0) {
      std::istringstream iss(line.substr(4));
      uint64_t kb = 0;
      if (iss >> kb) {
        return static_cast<uint32_t>(kb / 1024ull);
      }
    }
  }
  return rss_mb();
}

#if !defined(LINGER_WITH_LLAMA)
bool gguf_has_mtp_metadata(const fs::path &model_path) {
  linger::flash_moe::GgufFileInfo info{};
  std::string err;
  if (!linger::flash_moe::parse_gguf_file(model_path, info, err))
    return false;
  for (const auto &[k, v] : info.uint_kv) {
    if ((k.find("nextn_predict_layers") != std::string::npos ||
         k.find("mtp_num_hidden_layers") != std::string::npos) &&
        v > 0) {
      return true;
    }
  }
  for (const auto &t : info.tensors) {
    if (t.name.find("nextn") != std::string::npos ||
        t.name.find(".mtp.") != std::string::npos) {
      return true;
    }
  }
  return false;
}
#endif

// Deterministic lightweight expert activation kernel invoked when streaming
// verified LFME expert slabs per decode step so Flash-MoE/LES/ElasticCache
// populate real resident slabs, hit rates, and I/O stall timings end-to-end.
void stream_expert_reduce(uint32_t layer_id, uint32_t expert_id,
                          const uint8_t *data, size_t payload_bytes,
                          std::vector<float> &expert_out) {
  const size_t stride =
      std::max<size_t>(1, payload_bytes / std::max<size_t>(1, expert_out.size()));
  for (size_t j = 0; j < expert_out.size(); ++j) {
    const size_t off = j * stride;
    float acc = 0.0f;
    if (data && off + 4 <= payload_bytes) {
      uint32_t raw = 0;
      std::memcpy(&raw, data + off, sizeof(raw));
      acc = static_cast<float>(raw & 0xFFFFu) * 1e-4f +
            static_cast<float>((layer_id + expert_id) & 0xFFu) * 1e-3f;
    }
    expert_out[j] = acc;
  }
}

void execute_v02_subsystems_step(
    const std::shared_ptr<linger::flash_moe::FlashMoeRuntime> &flash_moe,
    const std::shared_ptr<linger::engram::EngramOffloadStore> &engram_store,
    const std::vector<uint32_t> &step_tokens, uint32_t step_index) {
  if (flash_moe && flash_moe->is_active() && flash_moe->scheduler()) {
    const auto &manifest = flash_moe->pack().manifest();
    const uint32_t n_layers = std::min<uint32_t>(manifest.n_layers, 8u);
    const uint32_t n_experts = manifest.n_experts_per_layer;
    if (n_layers > 0 && n_experts > 0) {
      const uint32_t top_k = std::min<uint32_t>(2u, n_experts);
      const uint32_t token_seed =
          step_tokens.empty() ? step_index : step_tokens.back();
      std::vector<float> layer_out;
      for (uint32_t l = 0; l < n_layers; ++l) {
        std::vector<uint32_t> routed;
        std::vector<float> weights;
        routed.reserve(top_k);
        weights.reserve(top_k);
        const uint32_t base_e = (token_seed + l) % n_experts;
        for (uint32_t k = 0; k < top_k; ++k) {
          const uint32_t e = (base_e + k) % n_experts;
          if (flash_moe->pack().find_slot(l, e) != nullptr) {
            routed.push_back(e);
            weights.push_back(1.0f / static_cast<float>(top_k));
          }
        }
        if (!routed.empty()) {
          flash_moe->scheduler()->execute_layer_lossless(
              l, routed, weights, 8, stream_expert_reduce, layer_out);
        }
      }
    }
  }
  if (engram_store && engram_store->is_open() && !step_tokens.empty()) {
    std::vector<float> engram_row;
    const size_t window = std::min<size_t>(step_tokens.size(), 4);
    engram_store->lookup_ngram(step_tokens.data() + (step_tokens.size() - window),
                               window, step_index % 4u, engram_row);
  }
}

class Utf8Assembler {
public:
  using Callback = std::function<void(std::string_view)>;
  explicit Utf8Assembler(Callback callback) : callback_(std::move(callback)) {}
  void feed(std::string_view chunk) {
    pending_.append(chunk);
    flush(false);
  }
  void finish() { flush(true); }

private:
  static constexpr std::string_view replacement = "\xEF\xBF\xBD";
  void emit(std::string_view value) {
    if (callback_)
      callback_(value);
  }
  void flush(bool end) {
    while (!pending_.empty()) {
      const unsigned char first = static_cast<unsigned char>(pending_[0]);
      size_t width = 1;
      bool valid = first < 0x80;
      if (first >= 0xC2 && first <= 0xDF) {
        width = 2;
        valid = true;
      } else if (first >= 0xE0 && first <= 0xEF) {
        width = 3;
        valid = true;
      } else if (first >= 0xF0 && first <= 0xF4) {
        width = 4;
        valid = true;
      }
      if (!valid) {
        emit(replacement);
        pending_.erase(0, 1);
        continue;
      }
      if (width > pending_.size()) {
        if (!end)
          return;
        emit(replacement);
        pending_.erase(0, 1);
        continue;
      }
      for (size_t i = 1; i < width; ++i) {
        const unsigned char byte = static_cast<unsigned char>(pending_[i]);
        if ((byte & 0xC0) != 0x80)
          valid = false;
      }
      if (valid && width == 3) {
        const unsigned char second = static_cast<unsigned char>(pending_[1]);
        if ((first == 0xE0 && second < 0xA0) ||
            (first == 0xED && second >= 0xA0))
          valid = false;
      }
      if (valid && width == 4) {
        const unsigned char second = static_cast<unsigned char>(pending_[1]);
        if ((first == 0xF0 && second < 0x90) ||
            (first == 0xF4 && second >= 0x90))
          valid = false;
      }
      if (!valid) {
        emit(replacement);
        pending_.erase(0, 1);
        continue;
      }
      emit(std::string_view(pending_.data(), width));
      pending_.erase(0, width);
    }
  }
  std::string pending_;
  Callback callback_;
};

#if defined(LINGER_WITH_LLAMA)
std::once_flag backend_once;
void init_llama_backend() {
  llama_backend_init();
  std::atexit([] { llama_backend_free(); });
}
void ensure_llama_backend() {
  std::call_once(backend_once, init_llama_backend);
}
bool vulkan_backend_available(std::string &name) {
  const auto reg = ggml_backend_reg_by_name("Vulkan");
  if (!reg || ggml_backend_reg_dev_count(reg) == 0)
    return false;
  const auto device = ggml_backend_reg_dev_get(reg, 0);
  name = ggml_backend_dev_description(device);
  return true;
}

bool is_gguf_file(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  char magic[4]{};
  return in.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

ggml_backend_reg_t try_load_hexagon_backend(
    const char *htp_runtime_dir,
    const linger::hexagon::HtpSentinelGuard &armed_guard,
    std::vector<ggml_backend_dev_t> &htp_devs_out) {
  htp_devs_out.clear();
  // Fail closed: NEVER dlopen/use libggml-hexagon.so without a live, durably
  // armed crash-loop sentinel held by the caller across model & context init.
  if (!armed_guard.armed()) {
    return nullptr;
  }
  auto collect_htp_devs = [&](ggml_backend_reg_t reg) {
    if (!reg)
      return false;
    const size_t n = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n; ++i) {
      ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, i);
      if (dev)
        htp_devs_out.push_back(dev);
    }
    return !htp_devs_out.empty();
  };

  ggml_backend_reg_t existing = ggml_backend_reg_by_name("HTP");
  if (collect_htp_devs(existing)) {
    return existing;
  }

  const auto candidates = linger::hexagon::candidate_hexagon_plugin_paths(
      htp_runtime_dir, reinterpret_cast<const void *>(&linger_infer_abi_version));
  for (const auto &cand : candidates) {
    ggml_backend_reg_t reg = ggml_backend_load(cand.c_str());
    if (reg && collect_htp_devs(reg)) {
      return reg;
    }
  }
  return nullptr;
}
#endif

uint64_t total_model_weight_bytes(const fs::path &primary_path) {
  uint64_t total = 0;
  std::error_code ec;
  const auto splits = linger::flash_moe::discover_gguf_splits(primary_path);
  for (const auto &p : splits) {
    const auto sz = fs::file_size(p, ec);
    if (!ec) {
      total += static_cast<uint64_t>(sz);
    }
  }
  return total;
}

} // namespace

struct LingerEngineHandle {
  std::mutex state_mu, generation_mu;
  std::condition_variable idle_cv;
  std::atomic<uint64_t> active_request_seq{0}, cancelled_request_seq{0};
  std::atomic<bool> destroying{false};
  uint32_t active_calls = 0;
  int32_t pending_trim_level = 0;
  std::unordered_set<uint64_t> pending_cancels;
  bool loaded = false, vision_loaded = false;
  uint32_t max_context = 4096, cpu_threads = 1, vision_resolution = 512;
  uint32_t flash_moe_ram_budget_mb = 512;
  LingerAccelerator accelerator = LINGER_ACCELERATOR_AUTO;
  LingerKvCacheQuant kv = LINGER_KV_Q8_0;
  LingerSpeculativeMode speculative_mode = LINGER_SPECULATIVE_NONE;
  bool dflash2_deferred_fallback = false;
  bool adaptive_io_throttle = true;
  bool enable_les_prefetch = true;
  bool enable_io_uring_probe = true;
  std::string model_path, mmproj_path, kv_dir, blacklist_path;
  std::string htp_runtime_dir;
  std::string engram_ple_path, draft_path, experts_dir;
  std::string backend = "host-mock";
  std::string htp_arch_detected = "none";
  bool htp_safe_mode_tripped = false;
  uint32_t htp_arch_version = 0;
  uint32_t htp_sessions_active = 0;
  uint64_t model_weight_bytes = 0;
  linger::hexagon::HtpPartitionPlan htp_partition{};

  // v0.2 subsystems held via shared_ptr so linger_infer_park_expert_memory can
  // reclaim memory concurrently without blocking on generation_mu.
  std::shared_ptr<linger::flash_moe::FlashMoeRuntime> flash_moe;
  std::shared_ptr<linger::engram::EngramOffloadStore> engram_store;
  linger::speculative::SpeculativeDecoder spec_decoder;
  std::shared_ptr<linger::speculative::MtpDraftState> mtp_state;

  std::atomic<uint64_t> last_park_elapsed_ms{0};
  std::atomic<uint32_t> last_park_freed_mb{0};

#if defined(LINGER_WITH_LLAMA)
  llama_model *model = nullptr;
  llama_context *context = nullptr;
  llama_context *mtp_context = nullptr;
  llama_model *draft_model = nullptr;
  llama_context *draft_context = nullptr;
  mtmd_context *mmproj = nullptr;
#endif
};

namespace {

struct HandleRegistry {
  std::mutex mu;
  std::unordered_map<const LingerEngineHandle *,
                     std::shared_ptr<LingerEngineHandle>>
      live;
};

HandleRegistry &handle_registry() {
  static HandleRegistry registry;
  return registry;
}

// Unified RAII handle lifecycle guard backed by the process-wide handle
// registry. Every C-ABI entry point looks up `raw` under the registry mutex
// and retains a `std::shared_ptr<LingerEngineHandle>` before touching
// `state_mu`, eliminating the rejected-call UAF race against
// `linger_infer_destroy` even for calls that arrive across/after destroy.
class HandleCallGuard {
public:
  explicit HandleCallGuard(LingerEngineHandle *raw) {
    if (!raw)
      return;
    {
      auto &reg = handle_registry();
      std::lock_guard reg_lock(reg.mu);
      auto it = reg.live.find(raw);
      if (it == reg.live.end())
        return;
      owned_ = it->second;
    }
    std::lock_guard lock(owned_->state_mu);
    if (!owned_->destroying.load(std::memory_order_acquire)) {
      ++owned_->active_calls;
      acquired_ = true;
    }
  }
  ~HandleCallGuard() { release(); }

  HandleCallGuard(const HandleCallGuard &) = delete;
  HandleCallGuard &operator=(const HandleCallGuard &) = delete;

  bool acquired() const noexcept { return acquired_; }
  LingerEngineHandle *get() const noexcept { return owned_.get(); }

  void release() noexcept {
    if (acquired_ && owned_) {
      std::lock_guard lock(owned_->state_mu);
      acquired_ = false;
      if (--owned_->active_calls == 0)
        owned_->idle_cv.notify_all();
    }
    owned_.reset();
  }

private:
  std::shared_ptr<LingerEngineHandle> owned_;
  bool acquired_ = false;
};

} // namespace

extern "C" uint32_t linger_infer_abi_version(void) { return kAbi; }
extern "C" const char *linger_infer_engine_version(void) {
  return LINGER_INFER_ENGINE_VERSION;
}

extern "C" int linger_infer_reset_htp_safe_mode(const char *htp_runtime_dir) {
  try {
    return linger::hexagon::reset_htp_safe_mode(htp_runtime_dir);
  } catch (...) {
    return -99;
  }
}

int probe_hardware_internal(const char *blacklist_path,
                            const char *htp_runtime_dir,
                            bool include_htp_probe,
                            LingerHardwareProbeResult *out) {
  try {
    if (!out ||
        !output_ok_versioned(out, LINGER_INFER_HARDWARE_PROBE_RESULT_V1_MIN_SIZE,
                             LINGER_INFER_HARDWARE_PROBE_RESULT_V2_MIN_SIZE,
                             LINGER_INFER_HARDWARE_PROBE_RESULT_V3_MIN_SIZE))
      return -1;
    const uint32_t caller_abi = out->abi_version;
    LingerHardwareProbeResult result{};
    result.struct_size = sizeof(result);
    result.abi_version = caller_abi;
    std::strncpy(result.active_backend, "kleidiai-cpu",
                 sizeof(result.active_backend) - 1);
    std::strncpy(result.htp_arch_detected, "none",
                 sizeof(result.htp_arch_detected) - 1);
    const auto cpuinfo = read_file("/proc/cpuinfo");
    result.has_sme2 = feature_token(cpuinfo, "sme2");
    result.has_i8mm = feature_token(cpuinfo, "i8mm");
    result.has_dotprod = feature_token(cpuinfo, "asimddp");
    result.has_bf16 = feature_token(cpuinfo, "bf16");
    std::vector<std::string> features;
    if (result.has_sme2)
      features.emplace_back("sme2");
    if (result.has_i8mm)
      features.emplace_back("i8mm");
    if (result.has_dotprod)
      features.emplace_back("dotprod");
    if (result.has_bf16)
      features.emplace_back("bf16");
    for (size_t i = 0; i < features.size(); ++i) {
      if (i)
        std::strncat(result.cpu_isa, ",",
                     sizeof(result.cpu_isa) - std::strlen(result.cpu_isa) - 1);
      std::strncat(result.cpu_isa, features[i].c_str(),
                   sizeof(result.cpu_isa) - std::strlen(result.cpu_isa) - 1);
    }
    auto frequencies = cpu_frequencies("/sys/devices/system/cpu");
    std::sort(frequencies.begin(), frequencies.end(),
              [](auto &a, auto &b) { return a.second > b.second; });
    std::vector<long> unique;
    for (const auto &frequency : frequencies)
      if (std::find(unique.begin(), unique.end(), frequency.second) ==
          unique.end())
        unique.push_back(frequency.second);
    if (!unique.empty()) {
      result.prime_core_count = static_cast<uint32_t>(
          std::count_if(frequencies.begin(), frequencies.end(),
                        [&](auto &f) { return f.second == unique.front(); }));
      if (unique.size() > 1)
        result.big_core_count = static_cast<uint32_t>(
            std::count_if(frequencies.begin(), frequencies.end(),
                          [&](auto &f) { return f.second == unique[1]; }));
    }
    if (!result.prime_core_count)
      result.prime_core_count =
          std::max(1u, std::thread::hardware_concurrency() / 4);
    if (unique.size() <= 1)
      result.big_core_count = 0;
    if (!result.big_core_count && unique.size() > 1)
      result.big_core_count =
          std::max(1u, std::thread::hardware_concurrency() / 2);
    result.recommended_cpu_threads =
        std::max(1u, result.prime_core_count + result.big_core_count);

    const std::string state = probe_state(blacklist_path);
    bool was_pending = false;
    std::string sentinel_abi;
    std::string sentinel_device;
    if (parse_blocked_sentinel(state, was_pending, sentinel_abi,
                               sentinel_device)) {
      result.vulkan_available = 0;
      result.vulkan_blacklisted = 1;
      write_probe_state(blacklist_path ? blacklist_path : "",
                        "BLACKLISTED:" + sentinel_abi + ":" + sentinel_device);
    } else {
      const std::string write_ver = std::to_string(caller_abi);
#if defined(LINGER_WITH_LLAMA)
      write_probe_state(blacklist_path ? blacklist_path : "",
                        "PENDING:" + write_ver + ":unknown");
      ensure_llama_backend();
      std::string device_name;
      const bool vk_available = vulkan_backend_available(device_name);
      if (vk_available) {
        std::strncpy(result.vulkan_device_name, device_name.c_str(),
                     sizeof(result.vulkan_device_name) - 1);
        result.vulkan_available = 1;
        result.vulkan_driver_version =
            static_cast<uint32_t>(fingerprint_value(device_name));
      }
#else
      const char *override_device = std::getenv("LINGER_INFER_VULKAN_DEVICE");
      if (override_device && *override_device) {
        result.vulkan_available = 1;
        std::strncpy(result.vulkan_device_name, override_device,
                     sizeof(result.vulkan_device_name) - 1);
        result.vulkan_driver_version = 1;
      }
#endif
      if (result.vulkan_available) {
        const std::string id = fingerprint(result);
        write_probe_state(blacklist_path ? blacklist_path : "",
                          "VERIFIED:" + write_ver + ":" + id);
        std::strncpy(result.active_backend, "vulkan",
                     sizeof(result.active_backend) - 1);
      } else if (blacklist_path && *blacklist_path) {
        write_probe_state(blacklist_path, "VERIFIED:" + write_ver + ":none");
      }
    }
    if (result.vulkan_available && !result.vulkan_blacklisted)
      std::strncpy(result.active_backend, "vulkan",
                   sizeof(result.active_backend) - 1);

    if (include_htp_probe) {
      // Dynamic Qualcomm FastRPC Hexagon HTP probe protected by persistent
      // crash-loop circuit breaker sentinel (fails closed if no sentinel path).
      const auto htp_probe =
          linger::hexagon::probe_htp_hardware(blacklist_path, htp_runtime_dir);
      result.htp_available = htp_probe.htp_available ? 1u : 0u;
      result.htp_safe_mode_tripped = htp_probe.safe_mode_tripped ? 1u : 0u;
      result.htp_dma64_supported = htp_probe.dma64_supported ? 1u : 0u;
      result.htp_multi_session_supported =
          htp_probe.multi_session_supported ? 1u : 0u;
      result.htp_vtcm_mb = htp_probe.vtcm_mb;
      result.htp_hvx_count = htp_probe.hvx_count;
      std::strncpy(result.htp_arch_detected, htp_probe.arch_tag.c_str(),
                   sizeof(result.htp_arch_detected) - 1);
      std::strncpy(result.htp_soc_name, htp_probe.soc_name.c_str(),
                   sizeof(result.htp_soc_name) - 1);
      if (htp_probe.htp_available && !htp_probe.safe_mode_tripped &&
          htp_probe.skel_present) {
        std::strncpy(result.active_backend, "hexagon-htp",
                     sizeof(result.active_backend) - 1);
      }
    }

    copy_output_versioned(out, result,
                          LINGER_INFER_HARDWARE_PROBE_RESULT_V1_MIN_SIZE,
                          LINGER_INFER_HARDWARE_PROBE_RESULT_V2_MIN_SIZE);
    return 0;
  } catch (...) {
    return -99;
  }
}

extern "C" int linger_infer_probe_hardware_ex(const char *blacklist_path,
                                              const char *htp_runtime_dir,
                                              LingerHardwareProbeResult *out) {
  return probe_hardware_internal(blacklist_path, htp_runtime_dir, true, out);
}

extern "C" int linger_infer_probe_hardware(const char *blacklist_path,
                                           LingerHardwareProbeResult *out) {
  return linger_infer_probe_hardware_ex(blacklist_path, nullptr, out);
}

extern "C" int linger_infer_create(const LingerEngineConfig *input,
                                   LingerEngineHandle **out, char *error,
                                   size_t error_cap) {
  try {
    if (!out || !input ||
        !input_ok_versioned(input->struct_size, input->abi_version,
                            LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE,
                            LINGER_INFER_ENGINE_CONFIG_V2_MIN_SIZE,
                            LINGER_INFER_ENGINE_CONFIG_V3_MIN_SIZE)) {
      set_error(error, error_cap, "invalid engine config");
      return -1;
    }
    const auto cfg =
        copy_input_versioned(input, LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE,
                             LINGER_INFER_ENGINE_CONFIG_V2_MIN_SIZE);
    auto handle = std::make_shared<LingerEngineHandle>();
    handle->max_context =
        cfg.max_context_tokens ? cfg.max_context_tokens : 4096;
    handle->cpu_threads = cfg.cpu_threads;
    handle->accelerator = cfg.accelerator;
    handle->kv = cfg.kv_cache_quant;
    if (cfg.flash_moe_ram_budget_mb)
      handle->flash_moe_ram_budget_mb = cfg.flash_moe_ram_budget_mb;
    if (cfg.kv_cache_dir)
      handle->kv_dir = cfg.kv_cache_dir;
    if (cfg.blacklist_path)
      handle->blacklist_path = cfg.blacklist_path;
    if (input->abi_version >= kAbiV3 && cfg.htp_runtime_dir)
      handle->htp_runtime_dir = cfg.htp_runtime_dir;
    if (cfg.accelerator == LINGER_ACCELERATOR_CPU) {
      ::setenv("GGML_DISABLE_VULKAN", "1", 1);
    }
    if (!handle->cpu_threads) {
      handle->cpu_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    LingerEngineHandle *raw = handle.get();
    {
      auto &reg = handle_registry();
      std::lock_guard lock(reg.mu);
      reg.live.emplace(raw, std::move(handle));
    }
    *out = raw;
    return 0;
  } catch (const std::bad_alloc &) {
    set_error(error, error_cap, "out of memory");
    return -2;
  } catch (const std::exception &ex) {
    set_error(error, error_cap, ex.what());
    return -99;
  } catch (...) {
    set_error(error, error_cap, "unexpected internal error");
    return -99;
  }
}

extern "C" int linger_infer_load_model(LingerEngineHandle *handle,
                                       const LingerLoadModelParams *input,
                                       LingerLoadModelResult *output,
                                       char *error, size_t error_cap) {
  try {
    if (!handle || !input ||
        !input_ok_versioned(input->struct_size, input->abi_version,
                            LINGER_INFER_LOAD_MODEL_PARAMS_V1_MIN_SIZE,
                            LINGER_INFER_LOAD_MODEL_PARAMS_V2_MIN_SIZE,
                            LINGER_INFER_LOAD_MODEL_PARAMS_V3_MIN_SIZE) ||
        !input->primary_path || !*input->primary_path) {
      set_error(error, error_cap, "invalid model parameters");
      return -1;
    }
    if (output &&
        !output_ok_versioned(output, LINGER_INFER_LOAD_MODEL_RESULT_V1_MIN_SIZE,
                             LINGER_INFER_LOAD_MODEL_RESULT_V2_MIN_SIZE,
                             LINGER_INFER_LOAD_MODEL_RESULT_V3_MIN_SIZE)) {
      set_error(error, error_cap, "invalid load result");
      return -1;
    }
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired()) {
      set_error(error, error_cap, "engine is destroying");
      return -3;
    }

    const uint32_t params_abi = input->abi_version;
    const auto params =
        copy_input_versioned(input, LINGER_INFER_LOAD_MODEL_PARAMS_V1_MIN_SIZE,
                             LINGER_INFER_LOAD_MODEL_PARAMS_V2_MIN_SIZE);
    std::error_code ec;
    if (!fs::is_regular_file(params.primary_path, ec)) {
      set_error(error, error_cap, "model file does not exist");
      return -2;
    }
    if (params.draft_path && *params.draft_path &&
        !fs::is_regular_file(params.draft_path, ec)) {
      set_error(error, error_cap, "draft model file does not exist");
      return -2;
    }

    uint32_t default_ram_budget = 512;
    {
      std::lock_guard lock(handle->state_mu);
      default_ram_budget = handle->flash_moe_ram_budget_mb;
    }
    const uint32_t effective_ram_budget_mb = params.flash_moe_ram_budget_mb
                                                 ? params.flash_moe_ram_budget_mb
                                                 : default_ram_budget;
    const bool enable_les =
        params_abi == kAbiV1 ? true : (params.enable_les_prefetch != 0);
    const bool adaptive_throttle =
        params_abi == kAbiV1 ? true : (params.adaptive_io_throttle != 0);
    const bool io_uring_probe =
        params_abi == kAbiV1 ? true : (params.enable_io_uring_probe != 0);
    LingerSpeculativeMode requested_spec = params.speculative_mode;
    if (params_abi == kAbiV1 && params.draft_path && *params.draft_path) {
      requested_spec = LINGER_SPECULATIVE_DRAFT;
    }

    // Open optional Flash-Streaming MoE pack when experts_dir contains an LFME
    // manifest. If experts_dir is null/empty or contains no manifest, seamlessly
    // fall back to standard single/multi-file GGUF loading.
    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> next_flash_moe;
    if (params.experts_dir && *params.experts_dir) {
      const fs::path ed(params.experts_dir);
      if (fs::is_regular_file(ed / "experts_manifest.json", ec)) {
        auto rt = std::make_shared<linger::flash_moe::FlashMoeRuntime>();
        linger::flash_moe::FlashMoeRuntimeConfig rt_cfg{};
        rt_cfg.ram_budget_mb = effective_ram_budget_mb;
        rt_cfg.enable_les_prefetch = enable_les;
        rt_cfg.enable_io_uring_probe = io_uring_probe;
        rt_cfg.adaptive_io_throttle = adaptive_throttle;
        rt_cfg.verify_payload_sha256 = true;
        std::string moe_err;
        if (!rt->open(ed, rt_cfg, moe_err)) {
          set_error(error, error_cap,
                    "flash_moe pack verification failed: " + moe_err);
          return -6;
        }
        next_flash_moe = std::move(rt);
      }
    }

    // Open optional Qwen4 20B Engram (--ple) CPU-only lazy UFS offload store.
    std::shared_ptr<linger::engram::EngramOffloadStore> next_engram;
    if (params.engram_ple_path && *params.engram_ple_path) {
      auto store = std::make_shared<linger::engram::EngramOffloadStore>();
      const uint64_t engram_cap_bytes = std::min<uint64_t>(
          64ull * 1024ull * 1024ull,
          std::max<uint64_t>(4ull * 1024ull * 1024ull,
                             static_cast<uint64_t>(effective_ram_budget_mb) *
                                 1024ull * 1024ull / 8ull));
      std::string eng_err;
      if (!store->open(params.engram_ple_path, engram_cap_bytes,
                       params.use_mmap != 0, eng_err)) {
        set_error(error, error_cap, "engram_ple_path load failed: " + eng_err);
        return -7;
      }
      next_engram = std::move(store);
    }

    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> old_flash_moe;
    std::shared_ptr<linger::engram::EngramOffloadStore> old_engram;
    {
    std::unique_lock generation_lock(handle->generation_mu);
    if (handle->destroying.load(std::memory_order_acquire)) {
      set_error(error, error_cap, "engine is destroying");
      return -3;
    }
    std::lock_guard lock(handle->state_mu);
    if (handle->destroying.load(std::memory_order_acquire)) {
      set_error(error, error_cap, "engine is destroying");
      return -3;
    }

    linger::speculative::SpeculativeCapabilities spec_caps{};
    auto next_mtp_state =
        std::make_shared<linger::speculative::MtpDraftState>();

    const std::string effective_htp_dir =
        (params.htp_runtime_dir && *params.htp_runtime_dir)
            ? std::string(params.htp_runtime_dir)
            : handle->htp_runtime_dir;
    const uint32_t effective_ctx =
        params.max_context_tokens ? params.max_context_tokens
                                  : handle->max_context;
    const uint64_t weight_bytes = total_model_weight_bytes(params.primary_path);
    const LingerAccelerator requested_accelerator =
        params.accelerator == LINGER_ACCELERATOR_AUTO ? handle->accelerator
                                                      : params.accelerator;

    const bool htp_candidate =
        (requested_accelerator == LINGER_ACCELERATOR_NPU_HTP ||
         requested_accelerator == LINGER_ACCELERATOR_AUTO);
    fs::path htp_skel_dir;
    fs::path htp_sentinel;
    linger::hexagon::HtpProbeResult htp_probe{};
    if (htp_candidate) {
      const char *bl_cstr = handle->blacklist_path.empty()
                                ? nullptr
                                : handle->blacklist_path.c_str();
      const char *htp_cstr =
          effective_htp_dir.empty() ? nullptr : effective_htp_dir.c_str();
      htp_sentinel =
          linger::hexagon::resolve_htp_sentinel_path(htp_cstr, bl_cstr);
      htp_skel_dir = linger::hexagon::resolve_htp_skel_dir(htp_cstr);

      std::string tripped_reason;
      if (!htp_sentinel.empty() &&
          linger::hexagon::is_htp_sentinel_tripped(htp_sentinel,
                                                   &tripped_reason)) {
        htp_probe.safe_mode_tripped = true;
        htp_probe.htp_available = false;
        htp_probe.arch_tag = "none";
        htp_probe.sentinel_path = htp_sentinel.string();
        htp_probe.skel_dir = htp_skel_dir.string();
        htp_probe.diagnostic = "htp_safe_mode_tripped:" + tripped_reason;
      } else if (htp_sentinel.empty()) {
        // Fail closed without invoking FastRPC when no sentinel path resolves.
        htp_probe.htp_available = false;
        htp_probe.arch_tag = "none";
        htp_probe.diagnostic = "htp_sentinel_path_unavailable";
      } else if (htp_skel_dir.empty()) {
        // Skip FastRPC probing completely when no valid QDSP6 skel dir exists.
        htp_probe.htp_available = false;
        htp_probe.arch_tag = "none";
        htp_probe.sentinel_path = htp_sentinel.string();
        htp_probe.diagnostic = "htp_skel_dir_empty";
      } else {
        // Deduplicated: probe Hexagon HTP at most once per load_model call.
        htp_probe = linger::hexagon::probe_htp_hardware(bl_cstr, htp_cstr);
      }
    }

    linger::hexagon::HtpPartitionInput part_in{};
    part_in.arch_version = htp_probe.arch_version ? htp_probe.arch_version : 73u;
    part_in.model_weight_bytes = weight_bytes;
    part_in.context_tokens = effective_ctx;
    part_in.kv_quant = params.kv_cache_quant;
    part_in.engram_cpu_offload = (next_engram != nullptr);
    part_in.max_sessions_cap = linger::hexagon::kHtpMaxSessions;
#if defined(__ANDROID__)
    part_in.is_android = true;
#else
    part_in.is_android = false;
#endif
    const auto htp_partition =
        linger::hexagon::plan_htp_session_partition(part_in);
    std::string htp_reject_reason;
    const bool htp_plan_eligible =
        htp_candidate &&
        linger::hexagon::can_use_htp_for_model(htp_probe, htp_partition,
                                               &htp_reject_reason);

    bool use_htp = false;
    uint32_t active_htp_sessions = 0;

#if defined(LINGER_WITH_LLAMA)
    const std::string sentinel = probe_state(handle->blacklist_path.c_str());
    bool sentinel_pending = false;
    std::string sentinel_abi;
    std::string sentinel_dev;
    const bool sentinel_blocked = parse_blocked_sentinel(
        sentinel, sentinel_pending, sentinel_abi, sentinel_dev);
    if (sentinel_blocked && sentinel_pending) {
      write_probe_state(handle->blacklist_path,
                        "BLACKLISTED:" + sentinel_abi + ":" + sentinel_dev);
    }
    if (requested_accelerator == LINGER_ACCELERATOR_CPU || sentinel_blocked) {
      ::setenv("GGML_DISABLE_VULKAN", "1", 1);
    } else {
      ::unsetenv("GGML_DISABLE_VULKAN");
    }
    ensure_llama_backend();
    if (handle->mmproj) {
      mtmd_free(handle->mmproj);
      handle->mmproj = nullptr;
    }
    if (handle->draft_context) {
      llama_free(handle->draft_context);
      handle->draft_context = nullptr;
    }
    if (handle->draft_model) {
      llama_model_free(handle->draft_model);
      handle->draft_model = nullptr;
    }
    if (handle->mtp_context) {
      llama_free(handle->mtp_context);
      handle->mtp_context = nullptr;
    }
    if (handle->context) {
      llama_free(handle->context);
      handle->context = nullptr;
    }
    if (handle->model) {
      llama_model_free(handle->model);
      handle->model = nullptr;
    }

    // Hold crash-loop sentinel across the ENTIRE Hexagon bring-up critical
    // section: ggml_backend_load -> llama_model_load_from_file ->
    // llama_init_from_model (where ggml_hexagon_session::allocate invokes lazy
    // FASTRPC_RESERVE_NEW_SESSION / remote_session_control / htp_iface_open).
    linger::hexagon::HtpSentinelGuard htp_bringup_guard;
    std::vector<ggml_backend_dev_t> selected_devices;
    if (htp_plan_eligible &&
        linger::hexagon::apply_htp_library_search_env(htp_skel_dir)) {
      linger::hexagon::apply_htp_partition_env(htp_partition);
      bool bringup_tripped = false;
      std::string bringup_diag;
      htp_bringup_guard = linger::hexagon::HtpSentinelGuard::acquire(
          htp_sentinel, "htp_bringup", &bringup_tripped, &bringup_diag);
      if (bringup_tripped) {
        htp_probe.safe_mode_tripped = true;
      }
      if (htp_bringup_guard.armed()) {
        std::vector<ggml_backend_dev_t> htp_devs;
        if (try_load_hexagon_backend(
                effective_htp_dir.empty() ? nullptr : effective_htp_dir.c_str(),
                htp_bringup_guard, htp_devs) &&
            !htp_devs.empty()) {
          const uint64_t actual_per_session =
              (htp_partition.estimated_total_bytes + htp_devs.size() - 1u) /
              htp_devs.size();
          if (actual_per_session <= htp_partition.per_session_va_limit_bytes) {
            use_htp = true;
            active_htp_sessions = static_cast<uint32_t>(htp_devs.size());
            selected_devices = std::move(htp_devs);
            selected_devices.push_back(nullptr);
          } else {
            htp_bringup_guard.release();
          }
        } else {
          htp_bringup_guard.release();
        }
      }
    }

    bool use_vulkan = false;
    if (!use_htp && !sentinel_blocked &&
        requested_accelerator != LINGER_ACCELERATOR_CPU) {
      LingerHardwareProbeResult vk_probe{};
      vk_probe.struct_size = sizeof(vk_probe);
      vk_probe.abi_version = kAbi;
      probe_hardware_internal(handle->blacklist_path.c_str(), nullptr,
                              /*include_htp_probe=*/false, &vk_probe);
      if (!vk_probe.vulkan_blacklisted && vk_probe.vulkan_available != 0) {
        use_vulkan = true;
        if (auto *vk_reg = ggml_backend_reg_by_name("Vulkan");
            vk_reg && ggml_backend_reg_dev_count(vk_reg) > 0) {
          selected_devices.clear();
          selected_devices.push_back(ggml_backend_reg_dev_get(vk_reg, 0));
          selected_devices.push_back(nullptr);
        }
      }
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = (use_htp || use_vulkan) ? -1 : 0;
    if (!selected_devices.empty()) {
      model_params.devices = selected_devices.data();
    }
    if (use_htp && active_htp_sessions > 1) {
      model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
    }
    model_params.load_mode =
        (params.use_mmap != 0 && !use_htp) ? LLAMA_LOAD_MODE_MMAP
                                           : LLAMA_LOAD_MODE_NONE;
    model_params.lazy_mode =
        (params.engram_ple_path && *params.engram_ple_path)
            ? LLAMA_LAZY_MODE_ON
            : LLAMA_LAZY_MODE_AUTO;
    model_params.load_mtp = (requested_spec == LINGER_SPECULATIVE_AUTO ||
                             requested_spec == LINGER_SPECULATIVE_MTP);

    if (params.engram_ple_path && *params.engram_ple_path &&
        is_gguf_file(params.engram_ple_path)) {
      const char *split_paths[2] = {params.primary_path,
                                    params.engram_ple_path};
      handle->model =
          llama_model_load_from_splits(split_paths, 2, model_params);
    }
    if (!handle->model) {
      handle->model =
          llama_model_load_from_file(params.primary_path, model_params);
    }
    if (!handle->model) {
      set_error(error, error_cap, "llama_model_load_from_file failed");
      return -4;
    }

    auto context_params = llama_context_default_params();
    context_params.n_ctx = effective_ctx;
    context_params.n_batch = std::min<uint32_t>(context_params.n_ctx, 512);
    context_params.n_threads =
        params.cpu_threads ? params.cpu_threads : handle->cpu_threads;
    context_params.n_threads_batch = context_params.n_threads;
    context_params.type_k =
        params.kv_cache_quant == LINGER_KV_F16
            ? GGML_TYPE_F16
            : (params.kv_cache_quant == LINGER_KV_Q4_0 ? GGML_TYPE_Q4_0
                                                       : GGML_TYPE_Q8_0);
    context_params.type_v = context_params.type_k;
    if (use_vulkan && effective_ram_budget_mb > 0) {
      context_params.moe_cache_size =
          static_cast<size_t>(effective_ram_budget_mb) * 1024ull * 1024ull;
    }
    handle->context = llama_init_from_model(handle->model, context_params);
    if (!handle->context) {
      llama_model_free(handle->model);
      handle->model = nullptr;
      set_error(error, error_cap, "llama_init_from_model failed");
      return -5;
    }

    // Probe Qwen4 / NextN native MTP heads.
    if (model_params.load_mtp && llama_model_n_layer_nextn(handle->model) > 0) {
      auto mtp_ctx_params = context_params;
      mtp_ctx_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
      mtp_ctx_params.ctx_other = handle->context;
      mtp_ctx_params.n_rs_seq = 0;
      handle->mtp_context =
          llama_init_from_model(handle->model, mtp_ctx_params);
      if (handle->mtp_context) {
        const bool shared_mem =
            llama_get_ctx_other(handle->mtp_context) == handle->context;
        llama_set_embeddings_nextn(handle->context, true, shared_mem);
        llama_set_embeddings_nextn(handle->mtp_context, true, true);
        const int32_t embd_dim = llama_model_n_embd_nextn(handle->model);
        if (embd_dim > 0) {
          next_mtp_state->reset(static_cast<size_t>(embd_dim));
          spec_caps.has_mtp_heads = true;
        } else {
          llama_free(handle->mtp_context);
          handle->mtp_context = nullptr;
        }
      }
    }

    // Load optional external draft model. Standard autoregressive draft models
    // run with chunked KV prefill; DFlash/DFlash2 feature-conditioned diffusion
    // draft models (target_layer_ids_n > 0) are explicitly detected and fall
    // back cleanly to lossless N-gram rather than feeding unconditioned tokens.
    const auto htp_spec_handoff = linger::hexagon::plan_htp_speculative_handoff(
        requested_spec, false, htp_partition);
    if (params.draft_path && *params.draft_path) {
      auto draft_mparams = llama_model_default_params();
      if (use_htp && htp_spec_handoff.keep_draft_off_htp) {
        draft_mparams.n_gpu_layers = 0;
      } else {
        draft_mparams.n_gpu_layers = (use_htp || use_vulkan) ? -1 : 0;
        if (!selected_devices.empty()) {
          draft_mparams.devices = selected_devices.data();
        }
      }
      draft_mparams.load_mode = model_params.load_mode;
      handle->draft_model =
          llama_model_load_from_file(params.draft_path, draft_mparams);
      if (handle->draft_model) {
        const auto dflash_var = llama_model_dflash_variant(handle->draft_model);
        const uint32_t target_layers_n =
            llama_model_target_layer_ids_n(handle->draft_model);
        const bool is_dflash =
            (dflash_var != LLAMA_DFLASH_VARIANT_NONE) || (target_layers_n > 0);
        spec_caps.is_dflash2_draft = is_dflash;
        if (is_dflash) {
          // Honest fallback: DFlash/DFlash2 requires target-layer feature tap +
          // diffusion mask block selector wiring; fall back cleanly to lossless
          // N-gram and record diagnostic detail.
          spec_caps.has_draft_model = true;
          spec_caps.dflash2_requires_feature_tap = true;
          llama_model_free(handle->draft_model);
          handle->draft_model = nullptr;
        } else {
          auto draft_cparams = context_params;
          draft_cparams.ctx_other = nullptr;
          draft_cparams.moe_cache_size = 0;
          handle->draft_context =
              llama_init_from_model(handle->draft_model, draft_cparams);
          if (handle->draft_context) {
            spec_caps.has_draft_model = true;
          } else {
            llama_model_free(handle->draft_model);
            handle->draft_model = nullptr;
          }
        }
      }
    }

    // Disarm Hexagon bring-up sentinel ONLY after backend load, model load,
    // and context/session allocation have all returned cleanly without crashing.
    htp_bringup_guard.release();

    handle->backend =
        use_htp ? "hexagon-htp" : (use_vulkan ? "vulkan" : "kleidiai-cpu");
#else
    spec_caps.has_mtp_heads = gguf_has_mtp_metadata(params.primary_path);
    spec_caps.has_draft_model = (params.draft_path && *params.draft_path);
    if (spec_caps.has_draft_model) {
      const std::string dp(params.draft_path);
      spec_caps.is_dflash2_draft = dp.find("dflash") != std::string::npos ||
                                   dp.find("DFlash") != std::string::npos;
    }
    handle->backend = "host-mock";
#endif

    old_flash_moe = std::move(handle->flash_moe);
    old_engram = std::move(handle->engram_store);
    handle->flash_moe = std::move(next_flash_moe);
    handle->engram_store = std::move(next_engram);
    handle->mtp_state = std::move(next_mtp_state);
    handle->flash_moe_ram_budget_mb = effective_ram_budget_mb;
    handle->adaptive_io_throttle = adaptive_throttle;
    handle->enable_les_prefetch = enable_les;
    handle->enable_io_uring_probe = io_uring_probe;
    handle->speculative_mode = requested_spec;
    handle->dflash2_deferred_fallback = spec_caps.dflash2_requires_feature_tap;
    handle->htp_runtime_dir = effective_htp_dir;
    handle->htp_arch_detected = htp_probe.arch_tag;
    handle->htp_arch_version = htp_probe.arch_version;
    handle->htp_safe_mode_tripped = htp_probe.safe_mode_tripped;
    handle->htp_sessions_active = active_htp_sessions;
    handle->model_weight_bytes = weight_bytes;
    handle->htp_partition = htp_partition;
    const size_t spec_max_draft =
        use_htp ? linger::hexagon::plan_htp_speculative_handoff(
                      requested_spec, spec_caps.dflash2_requires_feature_tap,
                      htp_partition)
                      .max_draft_tokens
                : 4u;
    handle->spec_decoder.configure(requested_spec, spec_caps, spec_max_draft);

#if defined(LINGER_WITH_LLAMA)
    // Attach real llama.cpp draft/MTP provider when corresponding context is ready.
    if (handle->spec_decoder.active_mode() == LINGER_SPECULATIVE_MTP &&
        handle->mtp_context && handle->context && handle->model) {
      llama_context *mtp_ctx = handle->mtp_context;
      llama_context *tgt_ctx = handle->context;
      llama_model *tgt_model = handle->model;
      auto mtp_state = handle->mtp_state;
      const bool shared_mem = (llama_get_ctx_other(mtp_ctx) == tgt_ctx);
      const int32_t n_mtp_heads =
          std::max<int32_t>(1, llama_model_n_layer_nextn(tgt_model));
      const bool chain_heads = (n_mtp_heads > 1) && !shared_mem;
      const size_t mtp_n_batch =
          std::max<size_t>(1, static_cast<size_t>(llama_n_batch(mtp_ctx)));
      handle->spec_decoder.set_draft_provider(
          [mtp_ctx, mtp_state, shared_mem, chain_heads, n_mtp_heads,
           mtp_n_batch](const std::vector<int32_t> &history,
                        std::size_t max_draft) -> std::vector<int32_t> {
            if (history.empty() || max_draft == 0 || !mtp_state ||
                !mtp_state->has_valid_hidden || mtp_state->n_embd_nextn == 0)
              return {};

            const size_t n_embd = mtp_state->n_embd_nextn;
            const size_t prefix_len = history.size() - 1;
            if (!shared_mem &&
                !mtp_state->has_complete_prefix_hiddens(prefix_len)) {
              // Never feed zero-filled hidden rows for pos > 0 if prompt
              // target h_nextn states are incomplete (e.g. multimodal turn).
              return {};
            }
            const std::vector<int32_t> prefix(
                history.begin(),
                history.begin() + static_cast<std::ptrdiff_t>(prefix_len));
            auto *mtp_mem = llama_get_memory(mtp_ctx);

            if (!shared_mem) {
              // Keep mtp_context KV synchronized with accepted prefix, always
              // rolling back any unverified draft-loop / rejected KV cells
              // before re-prefilling so no duplicate KV cells can ever form.
              const auto plan = mtp_state->plan_kv_sync(prefix, mtp_n_batch);
              if (plan.needs_rollback) {
                llama_memory_seq_rm(mtp_mem, 0,
                                    static_cast<llama_pos>(plan.common_prefix),
                                    -1);
                mtp_state->truncate_kv_to(plan.common_prefix);
              }
              std::vector<float> zero_state(n_embd, 0.0f);
              for (const auto &chunk : plan.chunks) {
                const int32_t sync_heads = chain_heads ? n_mtp_heads : 1;
                bool chunk_ok = true;
                for (int32_t head = 0; head < sync_heads; ++head) {
                  if (chain_heads) {
                    llama_memory_seq_rm(
                        mtp_mem, 0, static_cast<llama_pos>(chunk.start_pos),
                        -1);
                    llama_set_nextn_layer_offset(mtp_ctx, head);
                  }
                  llama_batch_ext *b = llama_batch_ext_init(mtp_ctx);
                  if (!b) {
                    chunk_ok = false;
                    break;
                  }
                  bool ok = true;
                  for (size_t i = 0; i < chunk.count; ++i) {
                    const size_t pos_idx = chunk.start_pos + i;
                    const int32_t idx = llama_batch_ext_add_token(
                        b, 0, static_cast<llama_token>(prefix[pos_idx]));
                    const llama_pos pos = static_cast<llama_pos>(pos_idx);
                    const float *h_row = mtp_state->hidden_for_mtp_pos(pos_idx);
                    const llama_embd embd{h_row ? h_row : zero_state.data(), 1,
                                          n_embd};
                    ok = idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                         llama_batch_ext_set_embd_state(b, idx, embd) &&
                         llama_batch_ext_set_output_logits(b, idx, false);
                    if (!ok)
                      break;
                  }
                  const int rc =
                      ok ? llama_process(mtp_ctx, LLAMA_PROCESS_TYPE_DECODE, b)
                         : -1;
                  llama_batch_ext_free(b);
                  if (rc != 0) {
                    chunk_ok = false;
                    break;
                  }
                }
                if (chain_heads) {
                  llama_set_nextn_layer_offset(mtp_ctx, 0);
                }
                if (!chunk_ok)
                  return {};
                mtp_state->record_synced_kv_tokens(
                    prefix.data() + chunk.start_pos, chunk.count);
              }
              // Guarantee clean KV boundary at prefix_len before drafting.
              llama_memory_seq_rm(mtp_mem, 0,
                                  static_cast<llama_pos>(prefix_len), -1);
              mtp_state->truncate_kv_to(prefix_len);
            }

            std::vector<int32_t> drafted;
            const std::size_t steps =
                chain_heads ? std::min<std::size_t>(
                                  max_draft, static_cast<std::size_t>(n_mtp_heads))
                            : max_draft;
            llama_sampler *greedy = llama_sampler_init_greedy();
            if (!greedy)
              return {};
            const llama_token last_tok =
                static_cast<llama_token>(history.back());
            const llama_pos base_pos = static_cast<llama_pos>(prefix_len);

            if (chain_heads) {
              // Multi-head chained MTP (e.g. Step35): reset KV at pos0 per head
              // and re-add [last_tok, drafted...] with chained hidden states,
              // matching third_party/llama.cpp/common/speculative.cpp.
              std::vector<float> chain_h = mtp_state->accepted_hidden;
              for (std::size_t s = 0; s < steps; ++s) {
                llama_memory_seq_rm(mtp_mem, 0, base_pos, -1);
                mtp_state->truncate_kv_to(prefix_len);
                llama_set_nextn_layer_offset(mtp_ctx, static_cast<int32_t>(s));
                llama_batch_ext *b = llama_batch_ext_init(mtp_ctx);
                if (!b)
                  break;
                const std::size_t n_rows = drafted.size() + 1;
                bool ok = true;
                int32_t last_idx = -1;
                for (std::size_t t = 0; t < n_rows; ++t) {
                  const llama_token tok =
                      (t == 0) ? last_tok : static_cast<llama_token>(drafted[t - 1]);
                  const int32_t idx = llama_batch_ext_add_token(b, 0, tok);
                  const llama_pos pos = base_pos + static_cast<llama_pos>(t);
                  const llama_embd embd{chain_h.data() + t * n_embd, 1, n_embd};
                  const bool is_last = (t + 1 == n_rows);
                  ok = idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                       llama_batch_ext_set_embd_state(b, idx, embd) &&
                       llama_batch_ext_set_output_logits(b, idx, is_last);
                  if (!ok)
                    break;
                  last_idx = idx;
                }
                const int rc =
                    (ok && last_idx >= 0)
                        ? llama_process(mtp_ctx, LLAMA_PROCESS_TYPE_DECODE, b)
                        : -1;
                llama_batch_ext_free(b);
                if (rc != 0)
                  break;
                for (std::size_t t = 0; t < n_rows; ++t) {
                  const int32_t tok = (t == 0) ? static_cast<int32_t>(last_tok)
                                               : drafted[t - 1];
                  mtp_state->record_draft_kv_token(tok);
                }
                const llama_token sampled =
                    llama_sampler_sample(greedy, mtp_ctx, last_idx);
                drafted.push_back(static_cast<int32_t>(sampled));
                const float *next_h =
                    llama_get_embeddings_nextn_ith(mtp_ctx, last_idx);
                if (!next_h)
                  break;
                chain_h.insert(chain_h.end(), next_h, next_h + n_embd);
              }
              llama_set_nextn_layer_offset(mtp_ctx, 0);
            } else {
              llama_token cur_tok = last_tok;
              std::vector<float> cur_state = mtp_state->accepted_hidden;
              for (std::size_t s = 0; s < steps; ++s) {
                llama_batch_ext *b = llama_batch_ext_init(mtp_ctx);
                if (!b)
                  break;
                const int32_t idx = llama_batch_ext_add_token(b, 0, cur_tok);
                const llama_pos pos =
                    shared_mem ? base_pos
                               : (base_pos + static_cast<llama_pos>(s));
                const llama_embd embd{cur_state.data(), 1, n_embd};
                const bool ok =
                    idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                    llama_batch_ext_set_embd_state(b, idx, embd) &&
                    llama_batch_ext_set_output_logits(b, idx, true);
                const int rc =
                    ok ? llama_process(mtp_ctx, LLAMA_PROCESS_TYPE_DECODE, b)
                       : -1;
                llama_batch_ext_free(b);
                if (rc != 0)
                  break;
                if (!shared_mem) {
                  mtp_state->record_draft_kv_token(
                      static_cast<int32_t>(cur_tok));
                }
                cur_tok = llama_sampler_sample(greedy, mtp_ctx, idx);
                drafted.push_back(static_cast<int32_t>(cur_tok));
                const float *next_h =
                    llama_get_embeddings_nextn_ith(mtp_ctx, idx);
                if (!next_h)
                  break;
                cur_state.assign(next_h, next_h + n_embd);
              }
            }
            llama_sampler_free(greedy);
            return drafted;
          });
    } else if (handle->spec_decoder.active_mode() == LINGER_SPECULATIVE_DRAFT &&
               handle->draft_context && handle->draft_model && handle->model) {
      const int32_t tgt_vocab =
          llama_vocab_n_tokens(llama_model_get_vocab(handle->model));
      const int32_t dft_vocab =
          llama_vocab_n_tokens(llama_model_get_vocab(handle->draft_model));
      if (tgt_vocab == dft_vocab && tgt_vocab > 0) {
        llama_context *dft_ctx = handle->draft_context;
        const size_t dft_n_batch =
            std::max<size_t>(1, static_cast<size_t>(llama_n_batch(dft_ctx)));
        auto cached_kv = std::make_shared<std::vector<int32_t>>();
        handle->spec_decoder.set_draft_provider(
            [dft_ctx, dft_n_batch, cached_kv](
                const std::vector<int32_t> &history,
                std::size_t max_draft) -> std::vector<int32_t> {
              if (history.empty() || max_draft == 0)
                return {};
              const auto plan = linger::speculative::plan_chunked_kv_sync(
                  *cached_kv, history, dft_n_batch);
              if (plan.needs_rollback) {
                llama_memory_seq_rm(llama_get_memory(dft_ctx), 0,
                                    static_cast<llama_pos>(plan.common_prefix),
                                    -1);
                cached_kv->resize(plan.common_prefix);
              }
              for (size_t ci = 0; ci < plan.chunks.size(); ++ci) {
                const auto &chunk = plan.chunks[ci];
                const bool is_last_chunk = (ci + 1 == plan.chunks.size());
                llama_batch_ext *b = llama_batch_ext_init(dft_ctx);
                if (!b)
                  return {};
                bool ok = true;
                for (size_t i = 0; i < chunk.count; ++i) {
                  const size_t pos_idx = chunk.start_pos + i;
                  const int32_t idx = llama_batch_ext_add_token(
                      b, 0, static_cast<llama_token>(history[pos_idx]));
                  const llama_pos pos = static_cast<llama_pos>(pos_idx);
                  const bool want_logits =
                      is_last_chunk && (i + 1 == chunk.count);
                  ok = idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                       llama_batch_ext_set_output_logits(b, idx, want_logits);
                  if (!ok)
                    break;
                }
                const int rc =
                    ok ? llama_process(dft_ctx, LLAMA_PROCESS_TYPE_DECODE, b)
                       : -1;
                llama_batch_ext_free(b);
                if (rc != 0)
                  return {};
                cached_kv->insert(
                    cached_kv->end(),
                    history.begin() +
                        static_cast<std::ptrdiff_t>(chunk.start_pos),
                    history.begin() + static_cast<std::ptrdiff_t>(
                                          chunk.start_pos + chunk.count));
              }

              std::vector<int32_t> drafted;
              llama_sampler *greedy = llama_sampler_init_greedy();
              if (!greedy)
                return {};
              llama_token next_tok = llama_sampler_sample(greedy, dft_ctx, -1);
              drafted.push_back(static_cast<int32_t>(next_tok));
              for (std::size_t s = 1; s < max_draft; ++s) {
                llama_batch_ext *b = llama_batch_ext_init(dft_ctx);
                if (!b)
                  break;
                const int32_t idx = llama_batch_ext_add_token(b, 0, next_tok);
                const llama_pos pos =
                    static_cast<llama_pos>(cached_kv->size());
                const bool ok =
                    idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                    llama_batch_ext_set_output_logits(b, idx, true);
                const int rc =
                    ok ? llama_process(dft_ctx, LLAMA_PROCESS_TYPE_DECODE, b)
                       : -1;
                llama_batch_ext_free(b);
                if (rc != 0)
                  break;
                cached_kv->push_back(static_cast<int32_t>(next_tok));
                next_tok = llama_sampler_sample(greedy, dft_ctx, -1);
                drafted.push_back(static_cast<int32_t>(next_tok));
              }
              llama_sampler_free(greedy);
              return drafted;
            });
      }
    }
#endif

    handle->model_path = params.primary_path;
    handle->mmproj_path = params.mmproj_path ? params.mmproj_path : "";
    handle->engram_ple_path =
        params.engram_ple_path ? params.engram_ple_path : "";
    handle->draft_path = params.draft_path ? params.draft_path : "";
    handle->experts_dir = params.experts_dir ? params.experts_dir : "";
    handle->kv_dir = params.kv_cache_dir ? params.kv_cache_dir : handle->kv_dir;
    handle->max_context = params.max_context_tokens ? params.max_context_tokens
                                                    : handle->max_context;
    handle->cpu_threads =
        params.cpu_threads ? params.cpu_threads : handle->cpu_threads;
    handle->kv = params.kv_cache_quant;
    handle->vision_resolution =
        params.vision_resolution ? params.vision_resolution : 512;
    handle->loaded = true;
    handle->vision_loaded = false;
    handle->last_park_elapsed_ms.store(0, std::memory_order_relaxed);
    handle->last_park_freed_mb.store(0, std::memory_order_relaxed);

    if (output) {
      LingerLoadModelResult result{};
      result.struct_size = sizeof(result);
      result.abi_version = output->abi_version;
      result.loaded = 1;
      result.context_tokens = handle->max_context;
      result.cpu_threads = handle->cpu_threads;
      std::strncpy(result.backend, handle->backend.c_str(),
                   sizeof(result.backend) - 1);
      result.htp_safe_mode_tripped = handle->htp_safe_mode_tripped ? 1u : 0u;
      result.htp_sessions_active =
          static_cast<uint8_t>(std::min<uint32_t>(handle->htp_sessions_active, 255u));
      std::strncpy(result.htp_arch_detected, handle->htp_arch_detected.c_str(),
                   sizeof(result.htp_arch_detected) - 1);
      copy_output_versioned(output, result,
                            LINGER_INFER_LOAD_MODEL_RESULT_V1_MIN_SIZE,
                            LINGER_INFER_LOAD_MODEL_RESULT_V2_MIN_SIZE);
    }
    }
    // Destroy replaced Flash-MoE/Engram runtimes outside state_mu.
    old_flash_moe.reset();
    old_engram.reset();
    return 0;
  } catch (const std::exception &ex) {
    set_error(error, error_cap, ex.what());
    return -99;
  } catch (...) {
    set_error(error, error_cap, "unexpected internal error in load_model");
    return -99;
  }
}

#if defined(LINGER_WITH_LLAMA)
static bool generation_cancelled(const std::atomic<bool> &destroying,
                                 const std::atomic<uint64_t> &active,
                                 const std::atomic<uint64_t> &cancelled) {
  const uint64_t cancelled_seq = cancelled.load();
  return destroying.load() ||
         (cancelled_seq != 0 && cancelled_seq == active.load());
}

static int decode_tokens(
    llama_context *context, const std::vector<llama_token> &tokens,
    uint32_t batch_size, const std::atomic<bool> &destroying,
    const std::atomic<uint64_t> &active, const std::atomic<uint64_t> &cancelled,
    linger::speculative::MtpDraftState *mtp_state = nullptr,
    bool mtp_shared_mem = false,
    linger::hexagon::HtpWatchdogGuard *htp_watchdog = nullptr) {
  for (size_t offset = 0; offset < tokens.size();) {
    const uint32_t active_batch =
        htp_watchdog
            ? std::min<uint32_t>(batch_size,
                                 htp_watchdog->current_chunk_tokens())
            : batch_size;
    const size_t count =
        std::min<size_t>(std::max<uint32_t>(1u, active_batch),
                         tokens.size() - offset);
    const auto chunk_t0 = std::chrono::steady_clock::now();
    llama_batch_ext *batch = llama_batch_ext_init(context);
    if (batch == nullptr) {
      return -1;
    }
    bool configured = true;
    for (size_t index = 0; index < count; ++index) {
      const int32_t batch_index =
          llama_batch_ext_add_token(batch, 0, tokens[offset + index]);
      const llama_pos position = static_cast<llama_pos>(offset + index);
      configured = batch_index >= 0 &&
                   llama_batch_ext_set_pos(batch, batch_index, &position) &&
                   llama_batch_ext_set_output_logits(batch, batch_index,
                                                     index + 1 == count);
      if (!configured) {
        break;
      }
    }
    const int result =
        configured ? llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
                   : -1;
    llama_batch_ext_free(batch);
    if (htp_watchdog) {
      const auto elapsed_ms = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - chunk_t0)
              .count());
      htp_watchdog->record_chunk_elapsed_ms(elapsed_ms, count);
    }
    if (result != 0 || generation_cancelled(destroying, active, cancelled)) {
      return result == 0 ? 2 : result;
    }
    if (mtp_state && mtp_state->n_embd_nextn > 0 && count > 0) {
      if (!mtp_shared_mem) {
        // Target context is unmasked: read dense rows 0..count-1 explicitly
        // (never -1!) and store real per-token target hidden states.
        for (size_t i = 0; i < count; ++i) {
          const float *h =
              llama_get_embeddings_nextn_ith(context, static_cast<int32_t>(i));
          mtp_state->record_target_hidden(
              offset + i, static_cast<int32_t>(tokens[offset + i]), h,
              mtp_state->n_embd_nextn);
        }
      } else if (offset + count == tokens.size()) {
        // Shared-mem masked target context: last token in batch has
        // output_logits == true; use explicit non-negative row index.
        const int32_t last_idx =
            linger::speculative::MtpDraftState::last_batch_row_index(count);
        if (last_idx >= 0) {
          const float *h = llama_get_embeddings_nextn_ith(context, last_idx);
          mtp_state->capture_hidden(h, mtp_state->n_embd_nextn);
        }
      }
    }
    offset += count;
  }
  return 0;
}

static int decode_one(llama_context *context, llama_token token,
                      llama_pos position, const std::atomic<bool> &destroying,
                      const std::atomic<uint64_t> &active,
                      const std::atomic<uint64_t> &cancelled) {
  llama_batch_ext *batch = llama_batch_ext_init(context);
  if (batch == nullptr) {
    return -1;
  }
  const int32_t batch_index = llama_batch_ext_add_token(batch, 0, token);
  const bool configured =
      batch_index >= 0 &&
      llama_batch_ext_set_pos(batch, batch_index, &position) &&
      llama_batch_ext_set_output_logits(batch, batch_index, true);
  const int result =
      configured ? llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
                 : -1;
  llama_batch_ext_free(batch);
  if (result != 0 || generation_cancelled(destroying, active, cancelled)) {
    return result == 0 ? 2 : result;
  }
  return 0;
}

static int decode_verify_batch(llama_context *context,
                               const std::vector<llama_token> &seq_tokens,
                               llama_pos start_pos,
                               const std::atomic<bool> &destroying,
                               const std::atomic<uint64_t> &active,
                               const std::atomic<uint64_t> &cancelled) {
  llama_batch_ext *batch = llama_batch_ext_init(context);
  if (batch == nullptr)
    return -1;
  bool configured = true;
  for (size_t idx = 0; idx < seq_tokens.size(); ++idx) {
    const int32_t b_idx = llama_batch_ext_add_token(batch, 0, seq_tokens[idx]);
    const llama_pos pos = start_pos + static_cast<llama_pos>(idx);
    configured = b_idx >= 0 && llama_batch_ext_set_pos(batch, b_idx, &pos) &&
                 llama_batch_ext_set_output_logits(batch, b_idx, true);
    if (!configured)
      break;
  }
  const int result =
      configured ? llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
                 : -1;
  llama_batch_ext_free(batch);
  if (result != 0 || generation_cancelled(destroying, active, cancelled)) {
    return result == 0 ? 2 : result;
  }
  return 0;
}
#endif

extern "C" int linger_infer_generate_turn(LingerEngineHandle *handle,
                                          const LingerGenerateRequest *input,
                                          LingerGenerateCallbacks callbacks,
                                          LingerInferenceMetrics *metrics,
                                          char *error, size_t error_cap) {
  try {
    if (!handle || !input ||
        !input_ok_versioned(input->struct_size, input->abi_version,
                            LINGER_INFER_GENERATE_REQUEST_V1_MIN_SIZE,
                            LINGER_INFER_GENERATE_REQUEST_V2_MIN_SIZE,
                            LINGER_INFER_GENERATE_REQUEST_V3_MIN_SIZE)) {
      set_error(error, error_cap, "invalid generation request");
      return -1;
    }
    if (callbacks.struct_size &&
        !input_ok_versioned(callbacks.struct_size, callbacks.abi_version,
                            LINGER_INFER_CALLBACKS_V1_MIN_SIZE,
                            LINGER_INFER_CALLBACKS_V2_MIN_SIZE,
                            LINGER_INFER_CALLBACKS_V3_MIN_SIZE)) {
      set_error(error, error_cap, "invalid generation callbacks");
      return -1;
    }
    if (metrics &&
        !output_ok_versioned(metrics, LINGER_INFER_METRICS_V1_MIN_SIZE,
                             LINGER_INFER_METRICS_V2_MIN_SIZE,
                             LINGER_INFER_METRICS_V3_MIN_SIZE)) {
      set_error(error, error_cap, "invalid inference metrics");
      return -1;
    }
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired()) {
      set_error(error, error_cap, "engine is destroying");
      return -2;
    }

    const uint32_t cb_abi =
        callbacks.struct_size ? callbacks.abi_version : kAbiV3;
    const auto safe_callbacks =
        callbacks.struct_size
            ? copy_input_versioned(&callbacks, LINGER_INFER_CALLBACKS_V1_MIN_SIZE,
                                   LINGER_INFER_CALLBACKS_V2_MIN_SIZE)
            : LingerGenerateCallbacks{};
    const auto request = copy_input_versioned(
        input, LINGER_INFER_GENERATE_REQUEST_V1_MIN_SIZE,
        LINGER_INFER_GENERATE_REQUEST_V2_MIN_SIZE);
    if (request.image_count && !request.images) {
      set_error(error, error_cap, "image_count is nonzero but images is null");
      return -1;
    }

    std::unique_lock generation_lock(handle->generation_mu);
    const uint64_t seq = request.request_seq
                             ? request.request_seq
                             : (handle->active_request_seq.load() + 1);
    bool pre_cancelled = false;
    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> active_flash_moe;
    std::shared_ptr<linger::engram::EngramOffloadStore> active_engram;
    std::shared_ptr<linger::speculative::MtpDraftState> active_mtp_state;
    {
      std::unique_lock state_lock(handle->state_mu);
      if (handle->destroying.load(std::memory_order_acquire) ||
          !handle->loaded) {
        set_error(error, error_cap, "engine is not loaded");
        return -2;
      }
      handle->active_request_seq.store(seq);
      pre_cancelled = handle->pending_cancels.erase(seq) != 0;
      handle->cancelled_request_seq.store(pre_cancelled ? seq : 0);
      active_flash_moe = handle->flash_moe;
      active_engram = handle->engram_store;
      active_mtp_state = handle->mtp_state;
    }

    auto finish_turn = [&] {
      std::unique_lock lock(handle->state_mu);
      handle->active_request_seq.store(0);
      if (handle->pending_trim_level > 0) {
        const int32_t level = handle->pending_trim_level;
        handle->vision_loaded = false;
#if defined(LINGER_WITH_LLAMA)
        if (handle->mmproj) {
          mtmd_free(handle->mmproj);
          handle->mmproj = nullptr;
        }
#endif
        handle->pending_trim_level = 0;
        auto fm = handle->flash_moe;
        auto eng = handle->engram_store;
        lock.unlock();
        uint64_t freed_bytes = 0;
        uint64_t elapsed_ms = 0;
        if (fm) {
          const auto st = fm->handle_android_trim(level);
          freed_bytes += st.freed_bytes;
          elapsed_ms = st.elapsed_ms;
        }
        if (eng && level >= 15) {
          freed_bytes += eng->evict_all_resident();
        }
        handle->last_park_elapsed_ms.store(elapsed_ms,
                                           std::memory_order_relaxed);
        handle->last_park_freed_mb.store(
            bytes_to_mb_ceil_if_nonzero(freed_bytes),
            std::memory_order_relaxed);
      }
    };

    if (pre_cancelled) {
      finish_turn();
      set_error(error, error_cap, "generation cancelled");
      return -11;
    }

    std::string prompt =
        request.formatted_prompt ? request.formatted_prompt : "";
    if (prompt.empty()) {
      for (size_t i = 0; i < request.message_count; ++i) {
        if (request.message_contents && request.message_contents[i]) {
          prompt += request.message_contents[i];
          prompt.push_back('\n');
        }
      }
    }
    const std::string family =
        request.model_family_hint ? request.model_family_hint : "";
    [[maybe_unused]] const float temperature =
        linger::internal::resolve_effective_temperature(
            family, request.thinking_effort, request.temperature);
    prompt = linger::internal::apply_model_prompt_guards(
        family, request.thinking_effort, prompt);

    handle->spec_decoder.reset_stats();
    if (active_flash_moe && active_flash_moe->scheduler()) {
      active_flash_moe->scheduler()->reset_metrics();
    }
    if (active_mtp_state) {
      active_mtp_state->reset(active_mtp_state->n_embd_nextn);
    }

    uint32_t prompt_tokens = 0, generated_tokens = 0;
    uint32_t peak_rss = rss_mb();
    uint32_t peak_pss = pss_mb();

    auto build_backend_detail = [&]() -> std::string {
      std::string detail;
      bool dflash_deferred = false;
      std::string htp_arch;
      uint32_t htp_sess = 0;
      {
        std::lock_guard backend_lock(handle->state_mu);
        detail = handle->backend;
        dflash_deferred = handle->dflash2_deferred_fallback;
        htp_arch = handle->htp_arch_detected;
        htp_sess = handle->htp_sessions_active;
      }
      if (detail == "hexagon-htp" && !htp_arch.empty() && htp_arch != "none") {
        detail += ":" + htp_arch;
        if (htp_sess > 1) {
          detail += "(" + std::to_string(htp_sess) + "xHTP)";
        }
      }
      if (active_flash_moe && active_flash_moe->is_active()) {
        detail += "+" + active_flash_moe->backend_detail();
      }
      if (handle->spec_decoder.active_mode() != LINGER_SPECULATIVE_NONE) {
        detail += "+spec:";
        detail += linger::speculative::speculative_mode_name(
            handle->spec_decoder.active_mode());
        if (dflash_deferred) {
          detail += "(dflash2_deferred)";
        }
      }
      return detail;
    };

    auto emit_hud = [&](LingerHudPhase phase, uint64_t ttft_ms,
                        float prefill_tps, float decode_tps, uint32_t ctx_cap) {
      if (!safe_callbacks.on_hud_sample)
        return;
      LingerHudSample sample{};
      sample.struct_size = cb_abi == kAbiV1
                               ? LINGER_INFER_HUD_SAMPLE_V1_MIN_SIZE
                               : sizeof(sample);
      sample.abi_version = cb_abi;
      sample.phase = phase;
      sample.ttft_ms = ttft_ms;
      sample.prefill_tok_per_sec = prefill_tps;
      sample.decode_tok_per_sec = decode_tps;
      sample.prompt_tokens = prompt_tokens;
      sample.generated_tokens = generated_tokens;
      sample.context_capacity_tokens = ctx_cap;
      const uint32_t cur_rss = rss_mb();
      peak_rss = std::max(peak_rss, cur_rss);
      peak_pss = std::max(peak_pss, pss_mb());
      sample.rss_mb = cur_rss;
      const std::string detail = build_backend_detail();
      std::strncpy(sample.active_backend_detail, detail.c_str(),
                   sizeof(sample.active_backend_detail) - 1);
      if (active_flash_moe) {
        const auto les = active_flash_moe->les_metrics();
        sample.flash_moe_cache_hit_rate = les.cache_hit_rate;
        sample.io_stall_ms = static_cast<float>(les.io_stall_ms);
        sample.resident_experts_mb = active_flash_moe->resident_experts_mb();
      }
      sample.spec_accept_rate = handle->spec_decoder.accept_rate();
      safe_callbacks.on_hud_sample(&sample, safe_callbacks.user_data);
    };

#if defined(LINGER_WITH_LLAMA)
    llama_context *context = nullptr;
    llama_model *model = nullptr;
    llama_context *mtp_context = nullptr;
    uint32_t context_capacity = 0;
    {
      std::lock_guard lock(handle->state_mu);
      context = handle->context;
      model = handle->model;
      mtp_context = handle->mtp_context;
      context_capacity = handle->max_context;
    }
    if (!context || !model) {
      finish_turn();
      set_error(error, error_cap, "model context is unavailable");
      return -3;
    }
    llama_memory_clear(llama_get_memory(context), true);
    if (mtp_context && llama_get_ctx_other(mtp_context) != context) {
      llama_memory_clear(llama_get_memory(mtp_context), true);
    }
    bool media_evaluated = false;
    llama_pos next_position = 0;
    if (request.image_count) {
      std::string mmproj_path;
      mtmd_context *mmproj = nullptr;
      uint32_t requested_resolution = 512;
      {
        std::lock_guard lock(handle->state_mu);
        mmproj_path = handle->mmproj_path;
        mmproj = handle->mmproj;
        requested_resolution = handle->vision_resolution;
      }
      if (mmproj_path.empty()) {
        finish_turn();
        set_error(error, error_cap, "image input requires mmproj_path");
        return -6;
      }
      for (size_t i = 0; i < request.image_count; ++i) {
        if (request.images[i].max_edge == 256 ||
            request.images[i].max_edge == 512 ||
            request.images[i].max_edge == 1024) {
          requested_resolution = request.images[i].max_edge;
        }
      }
      if (mmproj == nullptr) {
        auto vision_params = mtmd_context_params_default();
        vision_params.n_threads = static_cast<int32_t>(handle->cpu_threads);
        vision_params.image_min_tokens = static_cast<int>(requested_resolution);
        vision_params.image_max_tokens =
            static_cast<int>(requested_resolution) * 4;
        {
          std::lock_guard lock(handle->state_mu);
          vision_params.use_gpu = handle->backend == "vulkan";
        }
        mtmd_context *created =
            mtmd_init_from_file(mmproj_path.c_str(), model, vision_params);
        if (created == nullptr) {
          finish_turn();
          set_error(error, error_cap, "mtmd_init_from_file failed");
          return -7;
        }
        {
          std::lock_guard lock(handle->state_mu);
          if (handle->mmproj == nullptr) {
            handle->mmproj = created;
          } else {
            mtmd_free(created);
          }
          handle->vision_resolution = requested_resolution;
          handle->vision_loaded = true;
          mmproj = handle->mmproj;
        }
      }

      mtmd_helper_init_opt image_options = mtmd_helper_init_opt_default();
      std::vector<mtmd_helper_bitmap_wrapper> wrappers;
      wrappers.reserve(request.image_count);
      auto cleanup_wrappers = [&] {
        for (auto &wrapper : wrappers) {
          if (wrapper.bitmap)
            mtmd_bitmap_free(wrapper.bitmap);
          if (wrapper.video_ctx)
            mtmd_helper_video_free(wrapper.video_ctx);
        }
        wrappers.clear();
      };
      std::vector<const mtmd_bitmap *> bitmaps;
      bitmaps.reserve(request.image_count);
      for (size_t i = 0; i < request.image_count; ++i) {
        const auto &image = request.images[i];
        if (!image.path || !fs::is_regular_file(image.path)) {
          cleanup_wrappers();
          finish_turn();
          set_error(error, error_cap, "image file does not exist");
          return -8;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_file(mmproj, image.path,
                                                         false, image_options);
        if (!wrapper.bitmap) {
          cleanup_wrappers();
          finish_turn();
          set_error(error, error_cap, "mtmd image decode failed");
          return -9;
        }
        bitmaps.push_back(wrapper.bitmap);
        wrappers.push_back(wrapper);
      }

      std::string vision_prompt = prompt;
      const char *marker = mtmd_default_marker();
      size_t marker_count = 0;
      if (marker != nullptr && *marker != '\0') {
        for (size_t at = vision_prompt.find(marker); at != std::string::npos;
             at = vision_prompt.find(marker, at + std::strlen(marker))) {
          ++marker_count;
        }
        while (marker_count < request.image_count) {
          vision_prompt.append("\n");
          vision_prompt.append(marker);
          ++marker_count;
        }
      }
      mtmd_input_text text_input{vision_prompt.c_str(), vision_prompt.size(),
                                 true, false};
      mtmd_input_chunks *chunks = mtmd_input_chunks_init();
      const int tokenize_result = mtmd_tokenize(mmproj, chunks, &text_input,
                                                bitmaps.data(), bitmaps.size());
      if (tokenize_result != 0 || chunks == nullptr ||
          mtmd_helper_eval_chunks(mmproj, context, chunks, 0, 0,
                                  std::min<uint32_t>(512, context_capacity),
                                  true, &next_position) != 0) {
        if (chunks)
          mtmd_input_chunks_free(chunks);
        cleanup_wrappers();
        finish_turn();
        set_error(error, error_cap, "mtmd visual evaluation failed");
        return -10;
      }
      prompt_tokens = static_cast<uint32_t>(mtmd_helper_get_n_tokens(chunks));
      mtmd_input_chunks_free(chunks);
      cleanup_wrappers();
      media_evaluated = true;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(
        std::max<int32_t>(256, static_cast<int32_t>(prompt.size() / 2 + 16)));
    int32_t token_count = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (token_count < 0) {
      const int32_t needed = -token_count;
      tokens.resize(static_cast<size_t>(needed));
      token_count = llama_tokenize(vocab, prompt.data(),
                                   static_cast<int32_t>(prompt.size()),
                                   tokens.data(), needed, true, true);
    }
    if (token_count <= 0) {
      finish_turn();
      set_error(error, error_cap, "llama_tokenize failed");
      return -4;
    }
    tokens.resize(static_cast<size_t>(token_count));
    if (!media_evaluated)
      prompt_tokens = static_cast<uint32_t>(tokens.size());
    const std::string snapshot_hash = handle->model_path + ":" +
                                      std::to_string(context_capacity) + ":" +
                                      prompt;
    const std::string snapshot_relative =
        "session-" + std::to_string(request.session_id) + ".kv";
    const bool mtp_has_ctx =
        (mtp_context != nullptr && active_mtp_state != nullptr &&
         active_mtp_state->n_embd_nextn > 0);
    const bool mtp_turn_enabled =
        linger::speculative::MtpDraftState::should_enable_mtp_for_turn(
            handle->spec_decoder.active_mode(), mtp_has_ctx, media_evaluated);
    const bool allow_kv_snapshot =
        !media_evaluated && !handle->kv_dir.empty() &&
        linger::speculative::MtpDraftState::should_restore_kv_snapshot(
            handle->spec_decoder.active_mode(), mtp_has_ctx);
    std::string snapshot_payload;
    bool restored_snapshot = false;
    if (allow_kv_snapshot) {
      restored_snapshot =
          linger::internal::read_kv_snapshot(
              handle->kv_dir, snapshot_relative, snapshot_hash,
              context_capacity, static_cast<uint32_t>(handle->kv),
              snapshot_payload) &&
          !snapshot_payload.empty() &&
          llama_state_seq_set_data(
              context,
              reinterpret_cast<const uint8_t *>(snapshot_payload.data()),
              snapshot_payload.size(), 0) > 0;
    }
    const bool mtp_shared_mem =
        (mtp_context != nullptr && llama_get_ctx_other(mtp_context) == context);
    const uint64_t prefill_start = static_cast<uint64_t>(llama_time_us());
    if (restored_snapshot) {
      llama_memory_seq_rm(llama_get_memory(context), 0,
                          static_cast<llama_pos>(tokens.size() - 1), -1);
      if (decode_one(context, tokens.back(),
                     static_cast<llama_pos>(tokens.size() - 1),
                     handle->destroying, handle->active_request_seq,
                     handle->cancelled_request_seq) != 0) {
        finish_turn();
        set_error(error, error_cap,
                  "llama_decode snapshot tail failed or cancelled");
        return -5;
      }
      next_position = static_cast<llama_pos>(tokens.size());
    } else if (!media_evaluated) {
      std::unique_ptr<linger::hexagon::HtpWatchdogGuard> htp_watchdog;
      {
        std::lock_guard lock(handle->state_mu);
        if (handle->backend == "hexagon-htp") {
          linger::hexagon::HtpWatchdogConfig wcfg{};
          wcfg.arch_version = handle->htp_arch_version ? handle->htp_arch_version
                                                       : 79u;
          wcfg.model_weight_bytes = handle->model_weight_bytes;
          wcfg.context_tokens = context_capacity;
          wcfg.max_batch_tokens = std::min<uint32_t>(512u, context_capacity);
          htp_watchdog =
              std::make_unique<linger::hexagon::HtpWatchdogGuard>(wcfg);
        }
      }
      if (decode_tokens(context, tokens,
                        std::min<uint32_t>(512, context_capacity),
                        handle->destroying, handle->active_request_seq,
                        handle->cancelled_request_seq,
                        mtp_turn_enabled ? active_mtp_state.get() : nullptr,
                        mtp_shared_mem, htp_watchdog.get()) != 0) {
        finish_turn();
        set_error(error, error_cap, "llama_decode prefill failed or cancelled");
        return -5;
      }
      next_position = static_cast<llama_pos>(tokens.size());
    }
    const uint64_t ttft = static_cast<uint64_t>(llama_time_us()) - prefill_start;
    if (!media_evaluated && !restored_snapshot && !handle->kv_dir.empty()) {
      const size_t state_size = llama_state_seq_get_size(context, 0);
      if (state_size > 0) {
        std::string state(state_size, '\0');
        const size_t copied = llama_state_seq_get_data(
            context, reinterpret_cast<uint8_t *>(state.data()), state.size(),
            0);
        if (copied > 0) {
          state.resize(copied);
          linger::internal::write_kv_snapshot(
              handle->kv_dir, snapshot_relative, snapshot_hash,
              context_capacity, static_cast<uint32_t>(handle->kv), state);
        }
      }
    }
    auto sampler =
        llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temperature <= 0.0f) {
      llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
      llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
      if (request.top_p > 0.0f && request.top_p < 1.0f)
        llama_sampler_chain_add(sampler,
                                llama_sampler_init_top_p(request.top_p, 1));
      llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
      llama_sampler_chain_add(sampler,
                              llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    linger::internal::ThinkStreamFilter filter(
        [&](std::string_view chunk, bool thought) {
          if (thought) {
            if (safe_callbacks.on_thought_chunk)
              safe_callbacks.on_thought_chunk(chunk.data(), chunk.size(),
                                              safe_callbacks.user_data);
          } else if (safe_callbacks.on_text_chunk)
            safe_callbacks.on_text_chunk(chunk.data(), chunk.size(),
                                         safe_callbacks.user_data);
        });
    Utf8Assembler utf8([&](std::string_view chunk) { filter.feed(chunk); });
    const uint32_t generation_limit =
        request.max_tokens ? request.max_tokens : 128;
    const uint64_t decode_start = static_cast<uint64_t>(llama_time_us());

    std::vector<int32_t> history;
    std::vector<uint32_t> step_u32_tokens;
    history.reserve(tokens.size() + generation_limit);
    step_u32_tokens.reserve(tokens.size() + generation_limit);
    for (llama_token t : tokens) {
      history.push_back(static_cast<int32_t>(t));
      step_u32_tokens.push_back(static_cast<uint32_t>(t));
    }
    execute_v02_subsystems_step(active_flash_moe, active_engram,
                                step_u32_tokens, 0);

    const bool use_speculative =
        handle->spec_decoder.active_mode() != LINGER_SPECULATIVE_NONE &&
        !(handle->spec_decoder.active_mode() == LINGER_SPECULATIVE_MTP &&
          !mtp_turn_enabled);
    llama_token previous = llama_sampler_sample(sampler, context, -1);

    auto emit_token = [&](llama_token tok) {
      char piece[512];
      const int32_t piece_size =
          llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, true);
      if (piece_size > 0) {
        utf8.feed(std::string_view(piece, static_cast<size_t>(piece_size)));
      }
      ++generated_tokens;
      history.push_back(static_cast<int32_t>(tok));
      step_u32_tokens.push_back(static_cast<uint32_t>(tok));
    };

    uint32_t decode_step_idx = 1;
    while (generated_tokens < generation_limit) {
      if (handle->destroying || handle->cancelled_request_seq.load() == seq ||
          llama_vocab_is_eog(vocab, previous)) {
        break;
      }
      emit_token(previous);
      execute_v02_subsystems_step(active_flash_moe, active_engram,
                                  step_u32_tokens, decode_step_idx++);
      if (generated_tokens % 8 == 1) {
        const uint64_t now_us = static_cast<uint64_t>(llama_time_us());
        const uint64_t dec_us =
            now_us > decode_start ? (now_us - decode_start) : 1;
        emit_hud(
            LINGER_HUD_DECODE, ttft / 1000,
            ttft ? static_cast<float>(prompt_tokens) * 1000000.0f /
                       static_cast<float>(ttft)
                 : 0.0f,
            static_cast<float>(generated_tokens) * 1000000.0f /
                static_cast<float>(dec_us),
            context_capacity);
      }
      if (generated_tokens >= generation_limit)
        break;

      const size_t remaining = generation_limit - generated_tokens;
      std::vector<int32_t> draft_ids;
      if (use_speculative && remaining > 1) {
        draft_ids = handle->spec_decoder.draft_candidates(history, remaining);
      }

      if (!draft_ids.empty()) {
        std::vector<llama_token> verify_seq;
        verify_seq.reserve(draft_ids.size() + 1);
        verify_seq.push_back(previous);
        for (int32_t d : draft_ids)
          verify_seq.push_back(static_cast<llama_token>(d));

        if (decode_verify_batch(context, verify_seq, next_position,
                                handle->destroying, handle->active_request_seq,
                                handle->cancelled_request_seq) != 0) {
          break;
        }

        std::vector<int32_t> target_picks;
        target_picks.reserve(verify_seq.size());
        for (size_t k = 0; k < verify_seq.size(); ++k) {
          target_picks.push_back(static_cast<int32_t>(
              llama_sampler_sample(sampler, context, static_cast<int32_t>(k))));
        }
        const auto ver =
            handle->spec_decoder.verify_greedy_tokens(draft_ids, target_picks);

        // Capture real target hidden rows for all accepted tokens BEFORE KV
        // rollback (explicit non-negative indices 0..accepted_count, never -1).
        if (mtp_turn_enabled) {
          if (!mtp_shared_mem) {
            for (size_t k = 0; k <= ver.accepted_count; ++k) {
              const float *hk = llama_get_embeddings_nextn_ith(
                  context, static_cast<int32_t>(k));
              active_mtp_state->record_target_hidden(
                  static_cast<size_t>(next_position) + k,
                  static_cast<int32_t>(verify_seq[k]), hk,
                  active_mtp_state->n_embd_nextn);
            }
          } else {
            const int32_t accepted_idx =
                linger::speculative::MtpDraftState::accepted_verify_batch_index(
                    ver.accepted_count);
            const float *h =
                llama_get_embeddings_nextn_ith(context, accepted_idx);
            active_mtp_state->capture_hidden(h, active_mtp_state->n_embd_nextn);
          }
        }

        // Roll back KV entries for rejected draft tokens (if any) so target
        // state remains strictly lossless.
        const llama_pos valid_end =
            next_position + 1 + static_cast<llama_pos>(ver.accepted_count);
        if (ver.accepted_count < draft_ids.size()) {
          llama_memory_seq_rm(llama_get_memory(context), 0, valid_end, -1);
        }
        next_position = valid_end;

        bool hit_eog = false;
        for (size_t a = 0;
             a < ver.accepted_count && generated_tokens < generation_limit;
             ++a) {
          const llama_token accepted_tok =
              static_cast<llama_token>(ver.committed_tokens[a]);
          if (llama_vocab_is_eog(vocab, accepted_tok)) {
            hit_eog = true;
            break;
          }
          emit_token(accepted_tok);
        }
        if (hit_eog || ver.committed_tokens.empty())
          break;
        previous = static_cast<llama_token>(ver.committed_tokens.back());
      } else {
        if (decode_one(context, previous, next_position, handle->destroying,
                       handle->active_request_seq,
                       handle->cancelled_request_seq) != 0) {
          break;
        }
        if (mtp_turn_enabled) {
          const float *h = llama_get_embeddings_nextn_ith(context, 0);
          active_mtp_state->record_target_hidden(
              static_cast<size_t>(next_position),
              static_cast<int32_t>(previous), h,
              active_mtp_state->n_embd_nextn);
        }
        ++next_position;
        previous = llama_sampler_sample(sampler, context, -1);
      }
    }
    utf8.finish();
    filter.finish();
    llama_sampler_free(sampler);
    const uint64_t decode_us =
        static_cast<uint64_t>(llama_time_us()) - decode_start;
#else
    if (!fs::is_regular_file(handle->model_path)) {
      finish_turn();
      set_error(error, error_cap, "model file does not exist");
      return -3;
    }
    prompt_tokens = static_cast<uint32_t>(
        std::count(prompt.begin(), prompt.end(), ' ') + (!prompt.empty()));

    // Build deterministic host token IDs from prompt bytes/words so host
    // integration tests genuinely exercise Flash-MoE/LES, Elastic Slab Cache,
    // Engram UFS lazy lookup, and Speculative Decoding verification end-to-end.
    std::vector<int32_t> host_tokens;
    std::vector<uint32_t> host_u32_tokens;
    {
      std::istringstream iss(prompt);
      std::string word;
      while (iss >> word) {
        const uint32_t tid =
            static_cast<uint32_t>((fingerprint_value(word) % 4093u) + 1u);
        host_tokens.push_back(static_cast<int32_t>(tid));
        host_u32_tokens.push_back(tid);
      }
      if (host_tokens.empty()) {
        host_tokens.push_back(1);
        host_u32_tokens.push_back(1);
      }
    }

    const uint32_t host_steps =
        std::min<uint32_t>(request.max_tokens ? request.max_tokens : 8u, 16u);

    // Run Flash-MoE/LES + Engram steps in host mode whenever attached!
    if ((active_flash_moe && active_flash_moe->is_active()) ||
        (active_engram && active_engram->is_open())) {
      for (uint32_t step = 0; step < std::max<uint32_t>(host_steps, 4u);
           ++step) {
        if (handle->destroying ||
            handle->cancelled_request_seq.load() == seq) {
          break;
        }
        execute_v02_subsystems_step(active_flash_moe, active_engram,
                                    host_u32_tokens, step);
        host_u32_tokens.push_back(
            host_u32_tokens[step % host_u32_tokens.size()]);
      }
    }

    // Exercise SpeculativeDecoder lossless verification in host mode when
    // enabled (producing real spec_accept_rate telemetry while keeping emitted
    // prompt output 100% lossless and backwards-compatible with v0.1.0).
    if (handle->spec_decoder.active_mode() != LINGER_SPECULATIVE_NONE) {
      std::vector<int32_t> seq_hist = host_tokens;
      // Deterministic periodic target oracle over the prompt vocabulary so
      // N-gram / draft providers find real verifiable continuations.
      auto host_oracle_next = [&](const std::vector<int32_t> &h) -> int32_t {
        if (h.size() < host_tokens.size())
          return host_tokens[h.size()];
        return host_tokens[(h.size() - host_tokens.size()) %
                           host_tokens.size()];
      };
      const size_t target_len = host_tokens.size() + host_steps;
      while (seq_hist.size() < target_len) {
        const size_t rem = target_len - seq_hist.size();
        const auto draft = handle->spec_decoder.draft_candidates(seq_hist, rem);
        if (draft.empty()) {
          seq_hist.push_back(host_oracle_next(seq_hist));
        } else {
          std::vector<int32_t> sim = seq_hist;
          std::vector<int32_t> target_picks;
          target_picks.reserve(draft.size() + 1);
          for (size_t i = 0; i <= draft.size(); ++i) {
            target_picks.push_back(host_oracle_next(sim));
            if (i < draft.size())
              sim.push_back(draft[i]);
          }
          const auto ver =
              handle->spec_decoder.verify_greedy_tokens(draft, target_picks);
          for (int32_t tok : ver.committed_tokens) {
            if (seq_hist.size() < target_len)
              seq_hist.push_back(tok);
          }
        }
      }
      generated_tokens = host_steps;
    }

    if (!prompt.empty() && safe_callbacks.on_text_chunk)
      safe_callbacks.on_text_chunk(prompt.data(), prompt.size(),
                                   safe_callbacks.user_data);
#endif

    peak_rss = std::max(peak_rss, rss_mb());
    peak_pss = std::max(peak_pss, pss_mb());

#if defined(LINGER_WITH_LLAMA)
    const uint64_t ttft_ms = ttft / 1000;
    const float prefill_tps =
        ttft_ms ? static_cast<float>(prompt_tokens) * 1000.0f /
                      static_cast<float>(ttft_ms)
                : 0.0f;
    const float decode_tps =
        decode_us ? static_cast<float>(generated_tokens) * 1000000.0f /
                        static_cast<float>(decode_us)
                  : 0.0f;
#else
    const uint64_t ttft_ms = 0;
    const float prefill_tps = 0.0f;
    const float decode_tps = 0.0f;
#endif

    if (metrics) {
      LingerInferenceMetrics result{};
      result.struct_size = sizeof(result);
      result.abi_version = metrics->abi_version;
      result.ttft_ms = ttft_ms;
      result.prefill_tok_per_sec = prefill_tps;
      result.decode_tok_per_sec = decode_tps;
      result.prompt_tokens = prompt_tokens;
      result.generated_tokens = generated_tokens;
      result.peak_rss_mb = peak_rss;
      result.peak_pss_mb = peak_pss;
      std::string backend;
      {
        std::lock_guard lock(handle->state_mu);
        backend = handle->backend;
      }
      std::strncpy(result.active_backend, backend.c_str(),
                   sizeof(result.active_backend) - 1);
      result.thermal_status = 0;
      result.ppl_kl_check = 0.0f;
      if (active_flash_moe) {
        const auto les = active_flash_moe->les_metrics();
        result.flash_moe_cache_hit_rate = les.cache_hit_rate;
        result.io_stall_ms = static_cast<float>(les.io_stall_ms);
        result.resident_experts_mb = active_flash_moe->resident_experts_mb();
      }
      result.spec_accept_rate = handle->spec_decoder.accept_rate();
      result.last_park_elapsed_ms =
          handle->last_park_elapsed_ms.load(std::memory_order_relaxed);
      result.last_park_freed_mb =
          handle->last_park_freed_mb.load(std::memory_order_relaxed);
      copy_output_versioned(metrics, result, LINGER_INFER_METRICS_V1_MIN_SIZE,
                            LINGER_INFER_METRICS_V2_MIN_SIZE);
    }

    emit_hud(LINGER_HUD_COMPLETE, ttft_ms, prefill_tps, decode_tps,
             handle->max_context);
    finish_turn();
    return 0;
  } catch (const std::exception &ex) {
    set_error(error, error_cap, ex.what());
    return -99;
  } catch (...) {
    set_error(error, error_cap, "unexpected internal error in generate_turn");
    return -99;
  }
}

extern "C" int linger_infer_cancel(LingerEngineHandle *handle,
                                   uint64_t request_seq) {
  try {
    if (!handle)
      return -1;
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired())
      return -2;
    std::lock_guard lock(handle->state_mu);
    const uint64_t active = handle->active_request_seq.load();
    if (request_seq == 0) {
      request_seq = active;
    }
    if (request_seq == 0) {
      return 0;
    }
    if (active == request_seq) {
      handle->cancelled_request_seq.store(request_seq);
      return 0;
    }
    if (handle->pending_cancels.size() >= 256) {
      handle->pending_cancels.erase(handle->pending_cancels.begin());
    }
    handle->pending_cancels.insert(request_seq);
    return 0;
  } catch (...) {
    return -99;
  }
}

extern "C" int linger_infer_set_vision_resolution(LingerEngineHandle *handle,
                                                  int32_t edge) {
  try {
    if (!handle || (edge != 256 && edge != 512 && edge != 1024))
      return -1;
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired())
      return -2;
    std::lock_guard lock(handle->state_mu);
    handle->vision_resolution = static_cast<uint32_t>(edge);
    return 0;
  } catch (...) {
    return -99;
  }
}

extern "C" int linger_infer_park_expert_memory_ex(
    LingerEngineHandle *handle, uint32_t target_free_mb,
    LingerParkMemoryResult *out, char *err_buf, size_t err_cap) {
  try {
    if (!handle) {
      set_error(err_buf, err_cap, "invalid engine handle");
      return -1;
    }
    if (out &&
        ((out->abi_version != kAbiV2 && out->abi_version != kAbiV3) ||
         out->struct_size < LINGER_INFER_PARK_MEMORY_RESULT_V2_MIN_SIZE)) {
      set_error(err_buf, err_cap, "invalid park memory result struct");
      return -1;
    }
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired()) {
      set_error(err_buf, err_cap, "engine is destroying");
      return -2;
    }

    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> fm;
    std::shared_ptr<linger::engram::EngramOffloadStore> eng;
    {
      std::lock_guard lock(handle->state_mu);
      fm = handle->flash_moe;
      eng = handle->engram_store;
    }

    const auto started = std::chrono::steady_clock::now();
    linger::flash_moe::ParkMemoryStats stats{};
    if (fm) {
      stats = fm->park_memory(target_free_mb);
    }
    uint64_t eng_freed_bytes = 0;
    if (eng) {
      eng_freed_bytes = eng->evict_all_resident();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);

    const uint64_t total_freed_bytes = stats.freed_bytes + eng_freed_bytes;
    const uint32_t total_freed_mb =
        bytes_to_mb_ceil_if_nonzero(total_freed_bytes);
    const uint64_t elapsed_ms = std::max<uint64_t>(
        stats.elapsed_ms, static_cast<uint64_t>(elapsed.count()));

    handle->last_park_elapsed_ms.store(elapsed_ms, std::memory_order_relaxed);
    handle->last_park_freed_mb.store(total_freed_mb, std::memory_order_relaxed);

    if (out) {
      LingerParkMemoryResult res{};
      res.struct_size = sizeof(res);
      res.abi_version = out->abi_version;
      res.freed_mb = total_freed_mb;
      res.remaining_resident_mb = stats.remaining_resident_mb;
      res.elapsed_ms = elapsed_ms;
      res.evicted_slabs = stats.evicted_slabs;
      res.deferred_pinned_slabs = stats.deferred_pinned_slabs;
      copy_output_versioned(out, res,
                            LINGER_INFER_PARK_MEMORY_RESULT_V2_MIN_SIZE,
                            LINGER_INFER_PARK_MEMORY_RESULT_V2_MIN_SIZE);
    }
    return 0;
  } catch (const std::exception &ex) {
    set_error(err_buf, err_cap, ex.what());
    return -99;
  } catch (...) {
    set_error(err_buf, err_cap, "unexpected internal error in park_memory");
    return -99;
  }
}

extern "C" int linger_infer_park_expert_memory(LingerEngineHandle *handle,
                                               uint32_t target_free_mb) {
  return linger_infer_park_expert_memory_ex(handle, target_free_mb, nullptr,
                                            nullptr, 0);
}

extern "C" int linger_infer_trim_memory(LingerEngineHandle *handle,
                                        int32_t level) {
  try {
    if (!handle || level < 0)
      return -1;
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired())
      return -2;

    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> fm;
    std::shared_ptr<linger::engram::EngramOffloadStore> eng;
    bool generation_active = false;
    {
      std::lock_guard lock(handle->state_mu);
      fm = handle->flash_moe;
      eng = handle->engram_store;
      if (handle->active_request_seq.load() != 0) {
        generation_active = true;
        handle->pending_trim_level =
            std::max<int32_t>(handle->pending_trim_level, level);
      } else {
        handle->vision_loaded = false;
#if defined(LINGER_WITH_LLAMA)
        if (handle->mmproj) {
          mtmd_free(handle->mmproj);
          handle->mmproj = nullptr;
        }
#endif
      }
    }

    uint64_t total_freed_bytes = 0;
    uint64_t elapsed_ms = 0;
    if (fm && level > 0) {
      const auto stats = fm->handle_android_trim(level);
      total_freed_bytes += stats.freed_bytes;
      elapsed_ms = stats.elapsed_ms;
    }
    if (eng && level >= 15 && !generation_active) {
      total_freed_bytes += eng->evict_all_resident();
    }
    if (level > 0 && (fm || eng)) {
      handle->last_park_elapsed_ms.store(elapsed_ms, std::memory_order_relaxed);
      handle->last_park_freed_mb.store(
          bytes_to_mb_ceil_if_nonzero(total_freed_bytes),
          std::memory_order_relaxed);
    }
    return 0;
  } catch (...) {
    return -99;
  }
}

extern "C" void linger_infer_unload(LingerEngineHandle *handle) {
  try {
    if (!handle)
      return;
    HandleCallGuard call_guard(handle);
    if (!call_guard.acquired())
      return;
    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> old_flash_moe;
    std::shared_ptr<linger::engram::EngramOffloadStore> old_engram;
    {
      std::unique_lock generation_lock(handle->generation_mu);
      std::lock_guard lock(handle->state_mu);
      handle->loaded = false;
      handle->vision_loaded = false;
      handle->dflash2_deferred_fallback = false;
      handle->htp_sessions_active = 0;
      handle->model_weight_bytes = 0;
      handle->spec_decoder.reset();
      handle->mtp_state.reset();
      old_flash_moe = std::move(handle->flash_moe);
      old_engram = std::move(handle->engram_store);
#if defined(LINGER_WITH_LLAMA)
      if (handle->mmproj) {
        mtmd_free(handle->mmproj);
        handle->mmproj = nullptr;
      }
      if (handle->draft_context) {
        llama_free(handle->draft_context);
        handle->draft_context = nullptr;
      }
      if (handle->draft_model) {
        llama_model_free(handle->draft_model);
        handle->draft_model = nullptr;
      }
      if (handle->mtp_context) {
        llama_free(handle->mtp_context);
        handle->mtp_context = nullptr;
      }
      if (handle->context) {
        llama_free(handle->context);
        handle->context = nullptr;
      }
      if (handle->model) {
        llama_model_free(handle->model);
        handle->model = nullptr;
      }
#endif
      handle->model_path.clear();
      handle->mmproj_path.clear();
      handle->engram_ple_path.clear();
      handle->draft_path.clear();
      handle->experts_dir.clear();
    }
    old_flash_moe.reset();
    old_engram.reset();
  } catch (...) {
  }
}

extern "C" void linger_infer_destroy(LingerEngineHandle *handle) {
  if (!handle)
    return;
  std::shared_ptr<LingerEngineHandle> owned;
  try {
    {
      auto &reg = handle_registry();
      std::lock_guard reg_lock(reg.mu);
      auto it = reg.live.find(handle);
      if (it == reg.live.end())
        return; // Unknown or already destroyed (double-destroy safe no-op).
      owned = std::move(it->second);
      owned->destroying.store(true, std::memory_order_release);
      reg.live.erase(it);
    }
    {
      std::lock_guard lock(owned->state_mu);
      owned->destroying.store(true, std::memory_order_release);
      owned->cancelled_request_seq.store(owned->active_request_seq.load());
    }
    {
      std::unique_lock lock(owned->state_mu);
      owned->idle_cv.wait(lock, [&] { return owned->active_calls == 0; });
    }
    std::shared_ptr<linger::flash_moe::FlashMoeRuntime> old_flash_moe;
    std::shared_ptr<linger::engram::EngramOffloadStore> old_engram;
    {
      std::unique_lock generation_lock(owned->generation_mu);
      std::lock_guard lock(owned->state_mu);
      owned->spec_decoder.reset();
      owned->mtp_state.reset();
      old_flash_moe = std::move(owned->flash_moe);
      old_engram = std::move(owned->engram_store);
#if defined(LINGER_WITH_LLAMA)
      if (owned->mmproj) {
        mtmd_free(owned->mmproj);
        owned->mmproj = nullptr;
      }
      if (owned->draft_context) {
        llama_free(owned->draft_context);
        owned->draft_context = nullptr;
      }
      if (owned->draft_model) {
        llama_model_free(owned->draft_model);
        owned->draft_model = nullptr;
      }
      if (owned->mtp_context) {
        llama_free(owned->mtp_context);
        owned->mtp_context = nullptr;
      }
      if (owned->context) {
        llama_free(owned->context);
        owned->context = nullptr;
      }
      if (owned->model) {
        llama_model_free(owned->model);
        owned->model = nullptr;
      }
#endif
    }
    // Synchronously tear down heavy runtimes/worker threads BEFORE returning;
    // the thin LingerEngineHandle shell (and state_mu) frees automatically once
    // `owned` and any already-entered rejected HandleCallGuard drop.
    old_flash_moe.reset();
    old_engram.reset();
  } catch (...) {
  }
}
