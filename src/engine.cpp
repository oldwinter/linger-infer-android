#include "linger_infer_capi.h"
#include "prompt_utils.h"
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
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
namespace {
constexpr uint32_t kAbi = LINGER_INFER_ABI_VERSION;
void set_error(char *dst, size_t cap, const std::string &message) {
  if (dst && cap) {
    std::strncpy(dst, message.c_str(), cap - 1);
    dst[cap - 1] = 0;
  }
}
bool input_ok(uint32_t size, uint32_t abi, size_t minimum) {
  return abi == kAbi && size >= minimum;
}
template <typename T> T copy_input(const T *source) {
  T output{};
  if (source)
    std::memcpy(&output, source,
                std::min<size_t>(source->struct_size, sizeof(output)));
  return output;
}
template <typename T> bool output_ok(const T *output) {
  return output && output->struct_size >= sizeof(uint32_t) * 2 &&
         output->abi_version == kAbi;
}
template <typename T> void copy_output(T *destination, const T &value) {
  if (!destination)
    return;
  const auto n = std::min<size_t>(destination->struct_size, sizeof(value));
  std::memcpy(destination, &value, n);
  destination->struct_size = static_cast<uint32_t>(n);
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
uint32_t rss_mb() {
  std::ifstream input("/proc/self/statm");
  uint64_t pages = 0;
  input >> pages;
  return static_cast<uint32_t>(
      (pages * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE))) / (1024 * 1024));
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
#endif
} // namespace

struct LingerEngineHandle {
  std::mutex state_mu, generation_mu;
  std::condition_variable idle_cv;
  std::atomic<uint64_t> active_request_seq{0}, cancelled_request_seq{0};
  std::atomic<bool> destroying{false};
  uint32_t active_calls = 0, pending_trim_level = 0;
  std::unordered_set<uint64_t> pending_cancels;
  bool loaded = false, vision_loaded = false;
  uint32_t max_context = 4096, cpu_threads = 1, vision_resolution = 512;
  LingerAccelerator accelerator = LINGER_ACCELERATOR_AUTO;
  LingerKvCacheQuant kv = LINGER_KV_Q8_0;
  std::string model_path, mmproj_path, kv_dir, blacklist_path,
      backend = "host-mock";
#if defined(LINGER_WITH_LLAMA)
  llama_model *model = nullptr;
  llama_context *context = nullptr;
  mtmd_context *mmproj = nullptr;
#endif
};

extern "C" uint32_t linger_infer_abi_version(void) { return kAbi; }
extern "C" const char *linger_infer_engine_version(void) {
  return LINGER_INFER_ENGINE_VERSION;
}

extern "C" int linger_infer_probe_hardware(const char *blacklist_path,
                                           LingerHardwareProbeResult *out) {
  if (!out || !input_ok(out->struct_size, out->abi_version,
                        LINGER_INFER_HARDWARE_PROBE_RESULT_MIN_SIZE))
    return -1;
  LingerHardwareProbeResult result{};
  result.struct_size = sizeof(result);
  result.abi_version = kAbi;
  std::strncpy(result.active_backend, "kleidiai-cpu",
               sizeof(result.active_backend) - 1);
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
  const std::string prefix = "PENDING:" + std::to_string(kAbi) + ":";
  const std::string blacklist_prefix =
      "BLACKLISTED:" + std::to_string(kAbi) + ":";
  // A pending marker means the previous process died while touching Vulkan.
  // Promote it to a permanent blacklist before loading any Vulkan backend in
  // this process.
  if (state.rfind(prefix, 0) == 0 || state.rfind(blacklist_prefix, 0) == 0) {
    result.vulkan_available = 0;
    result.vulkan_blacklisted = 1;
    const std::string device = state.rfind(prefix, 0) == 0
                                   ? state.substr(prefix.size())
                                   : state.substr(blacklist_prefix.size());
    write_probe_state(blacklist_path ? blacklist_path : "",
                      blacklist_prefix + device);
  } else {
#if defined(LINGER_WITH_LLAMA)
    // Mark the probe before touching the backend. If this process aborts, the
    // next launch will take the branch above and remain on the CPU path.
    write_probe_state(blacklist_path ? blacklist_path : "", prefix + "unknown");
    ensure_llama_backend();
    std::string device_name;
    const bool vk_available = vulkan_backend_available(device_name);
    if (vk_available) {
      std::strncpy(result.vulkan_device_name, device_name.c_str(),
                   sizeof(result.vulkan_device_name) - 1);
      result.vulkan_available = 1;
      result.vulkan_driver_version = fingerprint_value(device_name);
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
      // Enumeration completed without a crash, so clear the pending marker.
      write_probe_state(blacklist_path ? blacklist_path : "",
                        "VERIFIED:" + std::to_string(kAbi) + ":" + id);
      std::strncpy(result.active_backend, "vulkan",
                   sizeof(result.active_backend) - 1);
    } else if (blacklist_path && *blacklist_path) {
      // Preserve a verified marker when Vulkan is simply unavailable. A real
      // crash is represented by a pending marker and handled above.
      write_probe_state(blacklist_path,
                        "VERIFIED:" + std::to_string(kAbi) + ":none");
    }
  }
  if (result.vulkan_available && !result.vulkan_blacklisted)
    std::strncpy(result.active_backend, "vulkan",
                 sizeof(result.active_backend) - 1);
  copy_output(out, result);
  return 0;
}

extern "C" int linger_infer_create(const LingerEngineConfig *input,
                                   LingerEngineHandle **out, char *error,
                                   size_t error_cap) {
  if (!out || !input ||
      !input_ok(input->struct_size, input->abi_version,
                LINGER_INFER_ENGINE_CONFIG_MIN_SIZE)) {
    set_error(error, error_cap, "invalid engine config");
    return -1;
  }
  const auto cfg = copy_input(input);
  auto *handle = new (std::nothrow) LingerEngineHandle;
  if (!handle) {
    set_error(error, error_cap, "out of memory");
    return -2;
  }
  handle->max_context = cfg.max_context_tokens ? cfg.max_context_tokens : 4096;
  handle->cpu_threads = cfg.cpu_threads;
  handle->accelerator = cfg.accelerator;
  handle->kv = cfg.kv_cache_quant;
  if (cfg.kv_cache_dir)
    handle->kv_dir = cfg.kv_cache_dir;
  if (cfg.blacklist_path)
    handle->blacklist_path = cfg.blacklist_path;
  if (cfg.accelerator == LINGER_ACCELERATOR_CPU) {
    ::setenv("GGML_DISABLE_VULKAN", "1", 1);
  }
  if (!handle->cpu_threads) {
    handle->cpu_threads = std::max(1u, std::thread::hardware_concurrency());
  }
  *out = handle;
  return 0;
}

extern "C" int linger_infer_load_model(LingerEngineHandle *handle,
                                       const LingerLoadModelParams *input,
                                       LingerLoadModelResult *output,
                                       char *error, size_t error_cap) {
  if (!handle || !input ||
      !input_ok(input->struct_size, input->abi_version,
                LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE) ||
      !input->primary_path || !*input->primary_path) {
    set_error(error, error_cap, "invalid model parameters");
    return -1;
  }
  if (output && !output_ok(output)) {
    set_error(error, error_cap, "invalid load result");
    return -1;
  }
  const auto params = copy_input(input);
  std::error_code ec;
  if (!fs::is_regular_file(params.primary_path, ec)) {
    set_error(error, error_cap, "model file does not exist");
    return -2;
  }
  std::unique_lock generation_lock(handle->generation_mu);
  std::lock_guard lock(handle->state_mu);
  if (handle->destroying) {
    set_error(error, error_cap, "engine is destroying");
    return -3;
  }
#if defined(LINGER_WITH_LLAMA)
  const LingerAccelerator requested_accelerator =
      params.accelerator == LINGER_ACCELERATOR_AUTO ? handle->accelerator
                                                    : params.accelerator;
  const std::string sentinel = probe_state(handle->blacklist_path.c_str());
  const std::string pending_prefix = "PENDING:" + std::to_string(kAbi) + ":";
  const std::string blocked_prefix =
      "BLACKLISTED:" + std::to_string(kAbi) + ":";
  bool sentinel_blocked = sentinel.rfind(pending_prefix, 0) == 0 ||
                          sentinel.rfind(blocked_prefix, 0) == 0;
  if (sentinel_blocked && sentinel.rfind(pending_prefix, 0) == 0) {
    write_probe_state(handle->blacklist_path,
                      blocked_prefix + sentinel.substr(pending_prefix.size()));
  }
  LingerHardwareProbeResult initial_probe{};
  initial_probe.struct_size = sizeof(initial_probe);
  initial_probe.abi_version = kAbi;
  if (!sentinel_blocked && requested_accelerator != LINGER_ACCELERATOR_CPU) {
    linger_infer_probe_hardware(handle->blacklist_path.c_str(), &initial_probe);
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
  if (handle->context) {
    llama_free(handle->context);
    handle->context = nullptr;
  }
  if (handle->model) {
    llama_model_free(handle->model);
    handle->model = nullptr;
  }
  LingerHardwareProbeResult probe{};
  probe.struct_size = sizeof(probe);
  probe.abi_version = kAbi;
  linger_infer_probe_hardware(handle->blacklist_path.c_str(), &probe);
  bool use_vulkan = false;
  if (!sentinel_blocked && !probe.vulkan_blacklisted) {
    if (requested_accelerator == LINGER_ACCELERATOR_GPU_VULKAN ||
        requested_accelerator == LINGER_ACCELERATOR_AUTO) {
      use_vulkan = probe.vulkan_available != 0;
    }
  }
  auto model_params = llama_model_default_params();
  model_params.n_gpu_layers = use_vulkan ? -1 : 0;
  model_params.load_mode =
      params.use_mmap != 0 ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
  handle->model = llama_model_load_from_file(params.primary_path, model_params);
  if (!handle->model) {
    set_error(error, error_cap, "llama_model_load_from_file failed");
    return -4;
  }
  auto context_params = llama_context_default_params();
  context_params.n_ctx = params.max_context_tokens ? params.max_context_tokens
                                                   : handle->max_context;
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
  handle->context = llama_init_from_model(handle->model, context_params);
  if (!handle->context) {
    llama_model_free(handle->model);
    handle->model = nullptr;
    set_error(error, error_cap, "llama_init_from_model failed");
    return -5;
  }
  handle->backend = use_vulkan ? "vulkan" : "kleidiai-cpu";
#else
  handle->backend = "host-mock";
#endif
  handle->model_path = params.primary_path;
  handle->mmproj_path = params.mmproj_path ? params.mmproj_path : "";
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
  if (output && output_ok(output)) {
    LingerLoadModelResult result{};
    result.struct_size = sizeof(result);
    result.abi_version = kAbi;
    result.loaded = 1;
    result.context_tokens = handle->max_context;
    result.cpu_threads = handle->cpu_threads;
    std::strncpy(result.backend, handle->backend.c_str(),
                 sizeof(result.backend) - 1);
    copy_output(output, result);
  }
  return 0;
}

#if defined(LINGER_WITH_LLAMA)
static bool generation_cancelled(const std::atomic<bool> &destroying,
                                 const std::atomic<uint64_t> &active,
                                 const std::atomic<uint64_t> &cancelled) {
  const uint64_t cancelled_seq = cancelled.load();
  return destroying.load() ||
         (cancelled_seq != 0 && cancelled_seq == active.load());
}

static int decode_tokens(llama_context *context,
                         const std::vector<llama_token> &tokens,
                         uint32_t batch_size,
                         const std::atomic<bool> &destroying,
                         const std::atomic<uint64_t> &active,
                         const std::atomic<uint64_t> &cancelled) {
  for (size_t offset = 0; offset < tokens.size(); offset += batch_size) {
    const size_t count = std::min<size_t>(batch_size, tokens.size() - offset);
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
    if (result != 0 || generation_cancelled(destroying, active, cancelled)) {
      return result == 0 ? 2 : result;
    }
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
#endif

extern "C" int linger_infer_generate_turn(LingerEngineHandle *handle,
                                          const LingerGenerateRequest *input,
                                          LingerGenerateCallbacks callbacks,
                                          LingerInferenceMetrics *metrics,
                                          char *error, size_t error_cap) {
  if (!handle || !input ||
      !input_ok(input->struct_size, input->abi_version,
                LINGER_INFER_GENERATE_REQUEST_MIN_SIZE)) {
    set_error(error, error_cap, "invalid generation request");
    return -1;
  }
  if (callbacks.struct_size &&
      !input_ok(callbacks.struct_size, callbacks.abi_version,
                LINGER_INFER_CALLBACKS_MIN_SIZE)) {
    set_error(error, error_cap, "invalid generation callbacks");
    return -1;
  }
  if (metrics && !output_ok(metrics)) {
    set_error(error, error_cap, "invalid inference metrics");
    return -1;
  }
  const auto safe_callbacks = callbacks.struct_size ? copy_input(&callbacks)
                                                    : LingerGenerateCallbacks{};
  const auto request = copy_input(input);
  if (request.image_count && !request.images) {
    set_error(error, error_cap, "image_count is nonzero but images is null");
    return -1;
  }
  std::unique_lock generation_lock(handle->generation_mu);
  const uint64_t seq = request.request_seq
                           ? request.request_seq
                           : (handle->active_request_seq.load() + 1);
  bool pre_cancelled = false;
  {
    std::unique_lock state_lock(handle->state_mu);
    if (handle->destroying || !handle->loaded) {
      set_error(error, error_cap, "engine is not loaded");
      return -2;
    }
    ++handle->active_calls;
    handle->active_request_seq.store(seq);
    pre_cancelled = handle->pending_cancels.erase(seq) != 0;
    handle->cancelled_request_seq.store(pre_cancelled ? seq : 0);
  }
  auto finish = [&] {
    std::unique_lock lock(handle->state_mu);
    handle->active_request_seq.store(0);
    if (handle->pending_trim_level) {
      handle->vision_loaded = false;
#if defined(LINGER_WITH_LLAMA)
      if (handle->mmproj) {
        mtmd_free(handle->mmproj);
        handle->mmproj = nullptr;
      }
#endif
      handle->pending_trim_level = 0;
    }
    if (--handle->active_calls == 0)
      handle->idle_cv.notify_all();
  };
  if (pre_cancelled) {
    finish();
    set_error(error, error_cap, "generation cancelled");
    return -11;
  }
  std::string prompt = request.formatted_prompt ? request.formatted_prompt : "";
  if (prompt.empty())
    for (size_t i = 0; i < request.message_count; ++i) {
      if (request.message_contents && request.message_contents[i]) {
        prompt += request.message_contents[i];
        prompt.push_back('\n');
      }
    }
  const std::string family =
      request.model_family_hint ? request.model_family_hint : "";
  const bool spark = family.find("spark2_5") != std::string::npos ||
                     family.find("Spark-X2.6-4B") != std::string::npos;
  const bool qwen = family.find("Qwen4") != std::string::npos ||
                    family.find("qwen4") != std::string::npos;
  float temperature = request.temperature;
  if (qwen && temperature <= 0.0f)
    temperature = request.thinking_effort == LINGER_THINKING_LOW ? 0.4f : 0.6f;
  if (temperature <= 0.0f)
    temperature = 0.6f;
  if (spark && request.thinking_effort == LINGER_THINKING_NONE)
    prompt = "<|enable_thinking|>false\n" + prompt;
  const auto started = std::chrono::steady_clock::now();
  uint32_t prompt_tokens = 0, generated_tokens = 0;
#if defined(LINGER_WITH_LLAMA)
  llama_context *context = nullptr;
  llama_model *model = nullptr;
  uint32_t context_capacity = 0;
  {
    std::lock_guard lock(handle->state_mu);
    context = handle->context;
    model = handle->model;
    context_capacity = handle->max_context;
  }
  if (!context || !model) {
    finish();
    set_error(error, error_cap, "model context is unavailable");
    return -3;
  }
  llama_memory_clear(llama_get_memory(context), true);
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
      finish();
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
        finish();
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
        finish();
        set_error(error, error_cap, "image file does not exist");
        return -8;
      }
      auto wrapper = mtmd_helper_bitmap_init_from_file(mmproj, image.path,
                                                       false, image_options);
      if (!wrapper.bitmap) {
        cleanup_wrappers();
        finish();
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
                                std::min<uint32_t>(512, context_capacity), true,
                                &next_position) != 0) {
      if (chunks)
        mtmd_input_chunks_free(chunks);
      cleanup_wrappers();
      finish();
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
      vocab, prompt.data(), static_cast<int32_t>(prompt.size()), tokens.data(),
      static_cast<int32_t>(tokens.size()), true, true);
  if (token_count < 0) {
    const int32_t needed = -token_count;
    tokens.resize(static_cast<size_t>(needed));
    token_count = llama_tokenize(vocab, prompt.data(),
                                 static_cast<int32_t>(prompt.size()),
                                 tokens.data(), needed, true, true);
  }
  if (token_count <= 0) {
    finish();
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
  std::string snapshot_payload;
  bool restored_snapshot = false;
  if (!media_evaluated && !handle->kv_dir.empty()) {
    restored_snapshot =
        linger::internal::read_kv_snapshot(
            handle->kv_dir, snapshot_relative, snapshot_hash, context_capacity,
            static_cast<uint32_t>(handle->kv), snapshot_payload) &&
        !snapshot_payload.empty() &&
        llama_state_seq_set_data(
            context, reinterpret_cast<const uint8_t *>(snapshot_payload.data()),
            snapshot_payload.size(), 0) > 0;
  }
  const uint64_t prefill_start = static_cast<uint64_t>(llama_time_us());
  if (restored_snapshot) {
    llama_memory_seq_rm(llama_get_memory(context), 0,
                        static_cast<llama_pos>(tokens.size() - 1), -1);
    if (decode_one(context, tokens.back(),
                   static_cast<llama_pos>(tokens.size() - 1),
                   handle->destroying, handle->active_request_seq,
                   handle->cancelled_request_seq) != 0) {
      finish();
      set_error(error, error_cap,
                "llama_decode snapshot tail failed or cancelled");
      return -5;
    }
    next_position = static_cast<llama_pos>(tokens.size());
  } else if (!media_evaluated) {
    if (decode_tokens(context, tokens,
                      std::min<uint32_t>(512, context_capacity),
                      handle->destroying, handle->active_request_seq,
                      handle->cancelled_request_seq) != 0) {
      finish();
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
          context, reinterpret_cast<uint8_t *>(state.data()), state.size(), 0);
      if (copied > 0) {
        state.resize(copied);
        linger::internal::write_kv_snapshot(
            handle->kv_dir, snapshot_relative, snapshot_hash, context_capacity,
            static_cast<uint32_t>(handle->kv), state);
      }
    }
  }
  auto sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
  llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
  if (request.top_p > 0.0f && request.top_p < 1.0f)
    llama_sampler_chain_add(sampler,
                            llama_sampler_init_top_p(request.top_p, 1));
  llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
  llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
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
  llama_token previous = llama_sampler_sample(sampler, context, -1);
  for (uint32_t i = 0; i < generation_limit; ++i) {
    if (handle->destroying || handle->cancelled_request_seq.load() == seq ||
        llama_vocab_is_eog(vocab, previous)) {
      break;
    }
    char piece[512];
    const int32_t piece_size =
        llama_token_to_piece(vocab, previous, piece, sizeof(piece), 0, true);
    if (piece_size > 0) {
      utf8.feed(std::string_view(piece, static_cast<size_t>(piece_size)));
    }
    ++generated_tokens;
    if (safe_callbacks.on_hud_sample && (i % 8 == 0)) {
      LingerHudSample sample{};
      sample.struct_size = sizeof(sample);
      sample.abi_version = kAbi;
      sample.phase = LINGER_HUD_DECODE;
      sample.ttft_ms =
          (static_cast<uint64_t>(llama_time_us()) - prefill_start) / 1000;
      sample.prompt_tokens = prompt_tokens;
      sample.generated_tokens = generated_tokens;
      sample.context_capacity_tokens = context_capacity;
      sample.rss_mb = rss_mb();
      std::string sample_backend;
      {
        std::lock_guard backend_lock(handle->state_mu);
        sample_backend = handle->backend;
      }
      std::strncpy(sample.active_backend_detail, sample_backend.c_str(),
                   sizeof(sample.active_backend_detail) - 1);
      safe_callbacks.on_hud_sample(&sample, safe_callbacks.user_data);
    }
    if (generated_tokens >= generation_limit) {
      break;
    }
    if (decode_one(context, previous, next_position, handle->destroying,
                   handle->active_request_seq,
                   handle->cancelled_request_seq) != 0) {
      break;
    }
    ++next_position;
    previous = llama_sampler_sample(sampler, context, -1);
  }
  utf8.finish();
  filter.finish();
  llama_sampler_free(sampler);
  const uint64_t decode_us =
      static_cast<uint64_t>(llama_time_us()) - decode_start;
#else
  if (!fs::is_regular_file(handle->model_path)) {
    finish();
    set_error(error, error_cap, "model file does not exist");
    return -3;
  }
  const uint64_t ttft = 0;
  prompt_tokens = static_cast<uint32_t>(
      std::count(prompt.begin(), prompt.end(), ' ') + (!prompt.empty()));
  const uint64_t decode_us = 1;
  if (!prompt.empty() && safe_callbacks.on_text_chunk)
    safe_callbacks.on_text_chunk(prompt.data(), prompt.size(),
                                 safe_callbacks.user_data);
#endif
  if (metrics && output_ok(metrics)) {
    LingerInferenceMetrics result{};
    result.struct_size = sizeof(result);
    result.abi_version = kAbi;
    result.ttft_ms =
#if defined(LINGER_WITH_LLAMA)
        ttft / 1000;
#else
        0;
#endif
    result.prefill_tok_per_sec =
        result.ttft_ms
            ? static_cast<float>(prompt_tokens) * 1000.0f / result.ttft_ms
            : 0.0f;
    result.decode_tok_per_sec =
#if defined(LINGER_WITH_LLAMA)
        decode_us
            ? static_cast<float>(generated_tokens) * 1000000.0f / decode_us
            : 0.0f;
#else
        0.0f;
#endif
    result.prompt_tokens = prompt_tokens;
    result.generated_tokens = generated_tokens;
    result.peak_rss_mb = rss_mb();
    result.peak_pss_mb = result.peak_rss_mb;
    std::string backend;
    {
      std::lock_guard lock(handle->state_mu);
      backend = handle->backend;
    }
    std::strncpy(result.active_backend, backend.c_str(),
                 sizeof(result.active_backend) - 1);
    result.thermal_status = 0;
    copy_output(metrics, result);
  }
  if (safe_callbacks.on_hud_sample) {
    LingerHudSample hud{};
    hud.struct_size = sizeof(hud);
    hud.abi_version = kAbi;
    hud.phase = LINGER_HUD_COMPLETE;
    hud.ttft_ms =
#if defined(LINGER_WITH_LLAMA)
        ttft / 1000;
#else
        0;
#endif
    hud.prefill_tok_per_sec =
        hud.ttft_ms ? static_cast<float>(prompt_tokens) * 1000.0f / hud.ttft_ms
                    : 0.0f;
    hud.decode_tok_per_sec = decode_us ? static_cast<float>(generated_tokens) *
                                             1000000.0f / decode_us
                                       : 0.0f;
    hud.prompt_tokens = prompt_tokens;
    hud.generated_tokens = generated_tokens;
    hud.context_capacity_tokens = handle->max_context;
    hud.rss_mb = rss_mb();
    std::string hud_backend;
    {
      std::lock_guard backend_lock(handle->state_mu);
      hud_backend = handle->backend;
    }
    std::strncpy(hud.active_backend_detail, hud_backend.c_str(),
                 sizeof(hud.active_backend_detail) - 1);
    safe_callbacks.on_hud_sample(&hud, safe_callbacks.user_data);
  }
  finish();
  return 0;
}

extern "C" int linger_infer_cancel(LingerEngineHandle *handle,
                                   uint64_t request_seq) {
  if (!handle)
    return -1;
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
}
extern "C" int linger_infer_set_vision_resolution(LingerEngineHandle *handle,
                                                  int32_t edge) {
  if (!handle || (edge != 256 && edge != 512 && edge != 1024))
    return -1;
  std::lock_guard lock(handle->state_mu);
  handle->vision_resolution = static_cast<uint32_t>(edge);
  return 0;
}
extern "C" int linger_infer_trim_memory(LingerEngineHandle *handle,
                                        int32_t level) {
  if (!handle)
    return -1;
  std::lock_guard lock(handle->state_mu);
  if (handle->active_calls)
    handle->pending_trim_level =
        std::max(handle->pending_trim_level, static_cast<uint32_t>(level));
  else {
    handle->vision_loaded = false;
#if defined(LINGER_WITH_LLAMA)
    if (handle->mmproj) {
      mtmd_free(handle->mmproj);
      handle->mmproj = nullptr;
    }
#endif
  }
  return 0;
}
extern "C" void linger_infer_unload(LingerEngineHandle *handle) {
  if (!handle)
    return;
  std::unique_lock generation_lock(handle->generation_mu);
  std::lock_guard lock(handle->state_mu);
  handle->loaded = false;
  handle->vision_loaded = false;
#if defined(LINGER_WITH_LLAMA)
  if (handle->mmproj) {
    mtmd_free(handle->mmproj);
    handle->mmproj = nullptr;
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
}
extern "C" void linger_infer_destroy(LingerEngineHandle *handle) {
  if (!handle)
    return;
  {
    std::lock_guard lock(handle->state_mu);
    handle->destroying = true;
    handle->cancelled_request_seq.store(handle->active_request_seq.load());
  }
  {
    std::unique_lock generation_lock(handle->generation_mu);
    std::unique_lock lock(handle->state_mu);
    handle->idle_cv.wait(lock, [&] { return handle->active_calls == 0; });
#if defined(LINGER_WITH_LLAMA)
    if (handle->mmproj) {
      mtmd_free(handle->mmproj);
      handle->mmproj = nullptr;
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
  }
  delete handle;
}
