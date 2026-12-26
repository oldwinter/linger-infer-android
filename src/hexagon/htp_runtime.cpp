#include "hexagon/htp_runtime.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unistd.h>

namespace fs = std::filesystem;

namespace linger::hexagon {
namespace {

constexpr const char *kSentinelFilename = ".linger_htp_probe.sentinel";

std::mutex &safe_mode_mu() {
  static std::mutex mu;
  return mu;
}

// Tracks paths known to be tripped within this process even if the caller later
// omits explicit paths; cleared by reset_htp_safe_mode().
bool &process_safe_mode_latched() {
  static bool latched = false;
  return latched;
}

bool atomic_write_file(const fs::path &path, const std::string &content) {
  if (path.empty())
    return false;
  fs::path parent = path.parent_path();
  if (parent.empty())
    parent = ".";
  std::error_code ec;
  fs::create_directories(parent, ec);
  if (ec)
    return false;

  const std::string tmp = path.string() + ".tmp." +
                          std::to_string(static_cast<long long>(::getpid()));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out)
      return false;
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.flush();
    if (!out) {
      ::unlink(tmp.c_str());
      return false;
    }
  }
  int fd = ::open(tmp.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0 || ::fsync(fd) != 0) {
    if (fd >= 0)
      ::close(fd);
    ::unlink(tmp.c_str());
    return false;
  }
  ::close(fd);

  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir_fd >= 0) {
    (void)::fsync(dir_fd);
    ::close(dir_fd);
  }
  return true;
}

bool atomic_unlink_file(const fs::path &path) {
  if (path.empty())
    return true;
  std::error_code ec;
  if (!fs::exists(path, ec))
    return true;
  if (::unlink(path.c_str()) != 0 && errno != ENOENT)
    return false;
  fs::path parent = path.parent_path();
  if (parent.empty())
    parent = ".";
  int dir_fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir_fd >= 0) {
    (void)::fsync(dir_fd);
    ::close(dir_fd);
  }
  return true;
}

std::string read_trimmed_file(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::ostringstream ss;
  ss << in.rdbuf();
  std::string text = ss.str();
  while (!text.empty() &&
         (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) {
    text.pop_back();
  }
  return text;
}

bool dir_contains_htp_skel(const fs::path &dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec))
    return false;
  for (const auto &entry : fs::directory_iterator(dir, ec)) {
    if (ec)
      break;
    const std::string name = entry.path().filename().string();
    if (name.rfind("libggml-htp-v", 0) == 0 && name.size() > 16 &&
        name.compare(name.size() - 3, 3, ".so") == 0) {
      return true;
    }
  }
  return false;
}

std::uint64_t estimate_kv_cache_bytes(std::uint32_t context_tokens,
                                      LingerKvCacheQuant kv_quant) {
  // Conservative mobile 7B-35B GQA KV cache footprint heuristic (bytes/token)
  // used solely for PD VA session partitioning headroom.
  std::uint64_t bytes_per_tok = 64ull * 1024ull;  // Q8_0 default (~64 KiB/tok)
  if (kv_quant == LINGER_KV_F16) {
    bytes_per_tok = 128ull * 1024ull;
  } else if (kv_quant == LINGER_KV_Q4_0) {
    bytes_per_tok = 36ull * 1024ull;
  }
  return static_cast<std::uint64_t>(context_tokens) * bytes_per_tok;
}

} // namespace

std::uint32_t decode_fastrpc_arch_ver(std::uint32_t raw_capability) noexcept {
  const std::uint32_t val = raw_capability & 0xffu;
  const std::uint32_t hi = (val >> 4) & 0x0fu;
  const std::uint32_t lo = val & 0x0fu;
  if (hi > 9u || lo > 9u)
    return 0u;
  return hi * 10u + lo;
}

std::uint32_t normalize_supported_htp_arch(std::uint32_t raw_arch) noexcept {
  if (raw_arch < 73u)
    return 0u;
  if (raw_arch >= 85u)
    return 85u;
  if (raw_arch >= 81u)
    return 81u;
  if (raw_arch >= 79u)
    return 79u;
  if (raw_arch >= 75u)
    return 75u;
  return 73u;
}

HtpArchSpec htp_arch_spec(std::uint32_t arch_version) noexcept {
  switch (normalize_supported_htp_arch(arch_version)) {
  case 73u:
    return HtpArchSpec{73u,
                       "v73",
                       "Snapdragon 8 Gen 3 (Hexagon HTP v73)",
                       "libggml-htp-v73.so",
                       8u,
                       4u,
                       false,
                       false,
                       kHtpPdVaLimitV73Bytes};
  case 75u:
    return HtpArchSpec{75u,
                       "v75",
                       "Snapdragon 8s Gen 3 / HTP v75",
                       "libggml-htp-v75.so",
                       8u,
                       6u,
                       true,
                       false,
                       kHtpPdVaLimitV75PlusBytes};
  case 79u:
    return HtpArchSpec{79u,
                       "v79",
                       "Snapdragon 8 Elite (Hexagon HTP v79)",
                       "libggml-htp-v79.so",
                       8u,
                       8u,
                       true,
                       false,
                       kHtpPdVaLimitV75PlusBytes};
  case 81u:
    return HtpArchSpec{81u,
                       "v81",
                       "Snapdragon 8 Elite Gen 5 (Hexagon HTP v81)",
                       "libggml-htp-v81.so",
                       8u,
                       8u,
                       true,
                       true,
                       kHtpPdVaLimitV75PlusBytes};
  case 85u:
    return HtpArchSpec{85u,
                       "v85",
                       "Snapdragon 8 Elite Gen 6 (Hexagon HTP v85)",
                       "libggml-htp-v85.so",
                       8u,
                       8u,
                       true,
                       true,
                       kHtpPdVaLimitV75PlusBytes};
  default:
    return HtpArchSpec{};
  }
}

std::uint32_t parse_htp_arch_tag(const char *tag) noexcept {
  if (!tag || !*tag)
    return 0u;
  const char *p = tag;
  if (*p == 'v' || *p == 'V')
    ++p;
  if (!std::isdigit(static_cast<unsigned char>(*p)))
    return 0u;
  char *end = nullptr;
  const unsigned long v = std::strtoul(p, &end, 10);
  if (!end || *end != '\0' || v > 999ul)
    return 0u;
  return normalize_supported_htp_arch(static_cast<std::uint32_t>(v));
}

FastRpcProbeTransport make_system_fastrpc_transport() {
  struct DlState {
    void *handle = nullptr;
    using RemoteHandleControlFn = int (*)(std::uint32_t req, void *data,
                                          std::uint32_t datalen);
    RemoteHandleControlFn remote_handle_control = nullptr;
  };
  auto state = std::make_shared<DlState>();
  FastRpcProbeTransport transport{};
  transport.open_driver = [state](std::string &error) -> bool {
    state->handle = ::dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!state->handle) {
      const char *dlerr = ::dlerror();
      error = dlerr ? std::string("dlopen(libcdsprpc.so) failed: ") + dlerr
                    : "dlopen(libcdsprpc.so) unavailable";
      return false;
    }
    state->remote_handle_control =
        reinterpret_cast<DlState::RemoteHandleControlFn>(
            ::dlsym(state->handle, "remote_handle_control"));
    if (!state->remote_handle_control) {
      ::dlclose(state->handle);
      state->handle = nullptr;
      error = "dlsym(remote_handle_control) missing in libcdsprpc.so";
      return false;
    }
    return true;
  };
  transport.query_capability = [state](std::uint32_t domain,
                                       std::uint32_t attr_id,
                                       std::uint32_t &out_cap) -> int {
    if (!state->remote_handle_control)
      return -1;
    RemoteDspCapability cap{};
    cap.domain = domain;
    cap.attribute_id = attr_id;
    cap.capability = 0;
    const int rc = state->remote_handle_control(
        kFastRpcReqGetDspInfo, &cap, static_cast<std::uint32_t>(sizeof(cap)));
    if (rc == 0) {
      out_cap = cap.capability;
    }
    return rc;
  };
  transport.close_driver = [state]() {
    if (state->handle) {
      ::dlclose(state->handle);
      state->handle = nullptr;
      state->remote_handle_control = nullptr;
    }
  };
  return transport;
}

fs::path resolve_htp_sentinel_path(const char *htp_runtime_dir,
                                   const char *blacklist_path) {
  if (htp_runtime_dir && *htp_runtime_dir) {
    return fs::path(htp_runtime_dir) / kSentinelFilename;
  }
  if (blacklist_path && *blacklist_path) {
    return fs::path(std::string(blacklist_path) + ".htp.sentinel");
  }
  const char *env_dir = std::getenv("LINGER_HTP_STATE_DIR");
  if (env_dir && *env_dir) {
    return fs::path(env_dir) / kSentinelFilename;
  }
  return {};
}

fs::path resolve_htp_skel_dir(const char *htp_runtime_dir) {
  std::vector<fs::path> candidates;
  if (htp_runtime_dir && *htp_runtime_dir) {
    candidates.emplace_back(htp_runtime_dir);
    candidates.emplace_back(fs::path(htp_runtime_dir) / "htp");
  }
  const char *env_dir = std::getenv("GGML_HEXAGON_LIBHTP_DIR");
  if (env_dir && *env_dir) {
    candidates.emplace_back(env_dir);
  }
  for (const auto &cand : candidates) {
    if (dir_contains_htp_skel(cand)) {
      std::error_code ec;
      fs::path canon = fs::canonical(cand, ec);
      return ec ? fs::absolute(cand, ec) : canon;
    }
  }
  if (htp_runtime_dir && *htp_runtime_dir) {
    std::error_code ec;
    fs::path p(htp_runtime_dir);
    if (fs::is_directory(p, ec)) {
      fs::path canon = fs::canonical(p, ec);
      return ec ? fs::absolute(p, ec) : canon;
    }
  }
  return {};
}

std::vector<std::string>
candidate_hexagon_plugin_paths(const char *htp_runtime_dir,
                               const void *anchor_symbol) {
  std::vector<std::string> out;
  auto push_unique = [&](const std::string &p) {
    if (!p.empty() && std::find(out.begin(), out.end(), p) == out.end()) {
      out.push_back(p);
    }
  };
  if (htp_runtime_dir && *htp_runtime_dir) {
    const fs::path base(htp_runtime_dir);
    push_unique((base / "libggml-hexagon.so").string());
    push_unique((base.parent_path() / "lib" / "libggml-hexagon.so").string());
    push_unique((base.parent_path() / "libggml-hexagon.so").string());
  }
  if (anchor_symbol) {
    Dl_info info{};
    if (::dladdr(anchor_symbol, &info) != 0 && info.dli_fname &&
        *info.dli_fname) {
      std::error_code ec;
      fs::path mod = fs::canonical(info.dli_fname, ec);
      if (ec)
        mod = fs::absolute(info.dli_fname, ec);
      push_unique((mod.parent_path() / "libggml-hexagon.so").string());
    }
  }
  push_unique("libggml-hexagon.so");
  return out;
}

std::string build_adsp_library_path(const fs::path &skel_dir) {
  std::string dir = skel_dir.string();
  while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) {
    dir.pop_back();
  }
  const std::string vendor_tail =
      "/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
  if (dir.empty())
    return vendor_tail;
  return dir + ";" + vendor_tail;
}

void apply_htp_library_search_env(const fs::path &skel_dir) {
  if (skel_dir.empty())
    return;
  std::string clean_dir = skel_dir.string();
  while (clean_dir.size() > 1 &&
         (clean_dir.back() == '/' || clean_dir.back() == '\\')) {
    clean_dir.pop_back();
  }
  const std::string adsp_path = build_adsp_library_path(clean_dir);
  ::setenv("GGML_HEXAGON_LIBHTP_DIR", clean_dir.c_str(), 1);
  ::setenv("ADSP_LIBRARY_PATH", adsp_path.c_str(), 1);
  ::setenv("CDSP_LIBRARY_PATH", adsp_path.c_str(), 1);
  ::setenv("CDSP1_LIBRARY_PATH", adsp_path.c_str(), 1);
}

bool is_htp_sentinel_tripped(const fs::path &sentinel_path,
                             std::string *reason_out) {
  if (sentinel_path.empty())
    return false;
  std::error_code ec;
  if (!fs::exists(sentinel_path, ec))
    return false;
  const std::string state = read_trimmed_file(sentinel_path);
  if (state.rfind("CLEAN:", 0) == 0)
    return false;
  if (reason_out) {
    *reason_out = state.empty() ? "corrupt_or_empty_sentinel" : state;
  }
  return true;
}

bool arm_htp_probe_sentinel(const fs::path &sentinel_path,
                            const std::string &stage) {
  if (sentinel_path.empty())
    return true;
  const std::string payload =
      "PROBING:" + std::to_string(static_cast<long long>(::getpid())) + ":" +
      stage + "\n";
  return atomic_write_file(sentinel_path, payload);
}

bool trip_htp_probe_sentinel(const fs::path &sentinel_path,
                             const std::string &reason) {
  if (sentinel_path.empty())
    return true;
  return atomic_write_file(sentinel_path, "TRIPPED:" + reason + "\n");
}

bool clear_htp_probe_sentinel(const fs::path &sentinel_path) {
  return atomic_unlink_file(sentinel_path);
}

int reset_htp_safe_mode(const char *htp_runtime_dir_or_path) {
  std::lock_guard lock(safe_mode_mu());
  process_safe_mode_latched() = false;

  if (!htp_runtime_dir_or_path || !*htp_runtime_dir_or_path) {
    const fs::path env_sentinel = resolve_htp_sentinel_path(nullptr, nullptr);
    if (!env_sentinel.empty() && !clear_htp_probe_sentinel(env_sentinel)) {
      return -1;
    }
    return 0;
  }

  const fs::path input(htp_runtime_dir_or_path);
  std::error_code ec;
  bool ok = true;
  if (fs::is_directory(input, ec)) {
    ok = clear_htp_probe_sentinel(input / kSentinelFilename) && ok;
  } else {
    const std::string s = input.string();
    const std::string suffix = ".sentinel";
    if (s.size() >= suffix.size() &&
        s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0) {
      ok = clear_htp_probe_sentinel(input) && ok;
    }
    // Also clear sibling `<blacklist_path>.htp.sentinel` and
    // `<dir>/.linger_htp_probe.sentinel` (handles non-existent dir paths too).
    ok = clear_htp_probe_sentinel(fs::path(s + ".htp.sentinel")) && ok;
    ok = clear_htp_probe_sentinel(input / kSentinelFilename) && ok;
  }
  return ok ? 0 : -1;
}

HtpProbeResult probe_htp_hardware(const char *blacklist_path,
                                  const char *htp_runtime_dir,
                                  const FastRpcProbeTransport *transport) {
  HtpProbeResult res{};
  const fs::path sentinel =
      resolve_htp_sentinel_path(htp_runtime_dir, blacklist_path);
  res.sentinel_path = sentinel.string();
  const fs::path skel_dir = resolve_htp_skel_dir(htp_runtime_dir);
  res.skel_dir = skel_dir.string();

  std::lock_guard lock(safe_mode_mu());

  // 1. Check persistent crash-loop sentinel BEFORE ever touching libcdsprpc.so!
  std::string tripped_reason;
  if (is_htp_sentinel_tripped(sentinel, &tripped_reason)) {
    res.safe_mode_tripped = true;
    res.htp_available = false;
    res.arch_tag = "none";
    res.diagnostic = "htp_safe_mode_tripped:" + tripped_reason;
    // Persist explicit TRIPPED marker so subsequent boots stay latched even
    // after initial PROBING detection, until reset_htp_safe_mode() is called.
    if (tripped_reason.rfind("TRIPPED:", 0) != 0) {
      (void)trip_htp_probe_sentinel(sentinel, tripped_reason);
    }
    process_safe_mode_latched() = true;
    return res;
  }
  if (sentinel.empty() && process_safe_mode_latched()) {
    res.safe_mode_tripped = true;
    res.htp_available = false;
    res.arch_tag = "none";
    res.diagnostic = "htp_safe_mode_tripped:in_process_latch";
    return res;
  }

  // 2. Atomically arm persistent sentinel BEFORE invoking dlopen/FastRPC.
  if (!sentinel.empty()) {
    if (!arm_htp_probe_sentinel(sentinel, "fastrpc_probe")) {
      // Fail-safe: if sentinel cannot be durably persisted, refuse unguarded
      // FastRPC dlopen to guarantee zero crash-loop risk.
      res.htp_available = false;
      res.arch_tag = "none";
      res.diagnostic = "htp_sentinel_write_failed";
      return res;
    }
  }

  // RAII cleanup: removes sentinel on normal exit (crash/SIGSEGV bypasses this
  // destructor and leaves PROBING:... durably on disk for next startup!).
  struct SentinelDisarm {
    fs::path path;
    bool active = false;
    ~SentinelDisarm() {
      if (active && !path.empty()) {
        (void)clear_htp_probe_sentinel(path);
      }
    }
  } disarm{sentinel, !sentinel.empty()};

  FastRpcProbeTransport owned_transport;
  const FastRpcProbeTransport *active_transport = transport;
  if (!active_transport) {
    owned_transport = make_system_fastrpc_transport();
    active_transport = &owned_transport;
  }

  std::string open_err;
  if (!active_transport->open_driver ||
      !active_transport->open_driver(open_err)) {
    res.htp_available = false;
    res.arch_tag = "none";
    res.diagnostic = open_err.empty() ? "libcdsprpc_unavailable" : open_err;
    return res;
  }

  struct DriverCloseGuard {
    const FastRpcProbeTransport *t = nullptr;
    ~DriverCloseGuard() {
      if (t && t->close_driver)
        t->close_driver();
    }
  } close_guard{active_transport};

  // Optional CDSP domain support check (non-fatal if vendor driver lacks attr).
  std::uint32_t domain_support = 1u;
  if (active_transport->query_capability) {
    std::uint32_t cap = 0;
    if (active_transport->query_capability(
            kFastRpcCdspDomainId, kFastRpcAttrDomainSupport, cap) == 0) {
      domain_support = cap;
    }
  }
  if (domain_support == 0u) {
    res.htp_available = false;
    res.arch_tag = "none";
    res.diagnostic = "cdsp_domain_unsupported";
    return res;
  }

  std::uint32_t raw_arch_cap = 0;
  const int arch_rc =
      active_transport->query_capability
          ? active_transport->query_capability(kFastRpcCdspDomainId,
                                               kFastRpcAttrArchVer, raw_arch_cap)
          : -1;
  if (arch_rc != 0) {
    res.htp_available = false;
    res.arch_tag = "none";
    res.diagnostic = "fastrpc_arch_query_failed:" + std::to_string(arch_rc);
    return res;
  }

  const std::uint32_t decoded_arch = decode_fastrpc_arch_ver(raw_arch_cap);
  const std::uint32_t normalized = normalize_supported_htp_arch(decoded_arch);
  res.raw_arch_version = decoded_arch;
  if (normalized == 0u) {
    res.htp_available = false;
    res.arch_version = 0u;
    res.arch_tag = "none";
    res.diagnostic = "unsupported_htp_arch:" + std::to_string(decoded_arch);
    return res;
  }

  const HtpArchSpec spec = htp_arch_spec(normalized);
  res.htp_available = true;
  res.arch_version = spec.arch_version;
  res.arch_tag = spec.arch_tag;
  res.soc_name = spec.soc_name;
  res.vtcm_mb = spec.default_vtcm_mb;
  res.hvx_count = spec.default_hvx_count;
  res.dma64_supported = spec.supports_dma64;
  res.multi_session_supported = spec.supports_multi_session;

  // Enrich HVX/VTCM from live FastRPC attributes if reported by the DSP.
  if (active_transport->query_capability) {
    std::uint32_t hvx = 0;
    if (active_transport->query_capability(kFastRpcCdspDomainId,
                                           kFastRpcAttrHvx128B, hvx) == 0 &&
        hvx > 0 && hvx <= 64u) {
      res.hvx_count = hvx;
    }
    std::uint32_t vtcm_page = 0;
    std::uint32_t vtcm_count = 0;
    if (active_transport->query_capability(kFastRpcCdspDomainId,
                                           kFastRpcAttrVtcmPage,
                                           vtcm_page) == 0 &&
        active_transport->query_capability(kFastRpcCdspDomainId,
                                           kFastRpcAttrVtcmCount,
                                           vtcm_count) == 0 &&
        vtcm_page > 0 && vtcm_count > 0) {
      const std::uint64_t vtcm_bytes =
          static_cast<std::uint64_t>(vtcm_page) *
          static_cast<std::uint64_t>(vtcm_count);
      const std::uint32_t mb =
          static_cast<std::uint32_t>(vtcm_bytes / (1024ull * 1024ull));
      if (mb > 0 && mb <= 256u) {
        res.vtcm_mb = mb;
      }
    }
  }

  if (!skel_dir.empty() && spec.skel_filename && *spec.skel_filename) {
    std::error_code ec;
    res.skel_present = fs::is_regular_file(skel_dir / spec.skel_filename, ec);
  }
  res.diagnostic = "ok";
  return res;
}

HtpPartitionPlan plan_htp_session_partition(const HtpPartitionInput &input) {
  HtpPartitionPlan plan{};
  const std::uint32_t arch = normalize_supported_htp_arch(input.arch_version);
  const HtpArchSpec spec = htp_arch_spec(arch ? arch : 73u);

  plan.per_session_va_limit_bytes = spec.pd_va_limit_bytes;
  plan.enable_dma64 = spec.supports_dma64;
  plan.recommended_vtcm_mb = spec.default_vtcm_mb ? spec.default_vtcm_mb : 8u;
  plan.oppoll_ms = 50u;
  plan.power_mode = "sustained_high_performance";
  plan.kv_quant_native_q8_recommended = true;

  const std::uint64_t kv_bytes =
      estimate_kv_cache_bytes(input.context_tokens, input.kv_quant);
  plan.estimated_total_bytes = input.model_weight_bytes + kv_bytes;

  // Disable FastRPC hostbuf mapping for large models or CPU-offloaded Engram
  // PLE tables so host-side embeddings never exhaust CDSP IOVA address space.
  plan.enable_hostbuf =
      !input.engram_cpu_offload &&
      (plan.estimated_total_bytes <= 2048ull * 1024ull * 1024ull);

  const bool allow_multi =
      spec.supports_multi_session && !(input.is_android && arch < 75u);
  const std::uint32_t max_sessions =
      std::clamp<std::uint32_t>(input.max_sessions_cap, 1u, 4u);

  if (!allow_multi) {
    plan.session_count = 1u;
    plan.devices_spec = "HTP0:0";
    plan.estimated_per_session_bytes = plan.estimated_total_bytes;
    plan.uses_dynamic_vmem_paging =
        plan.estimated_total_bytes > kHtpSessionSafeBudgetBytes;
    plan.weights_within_pd_limit =
        plan.estimated_per_session_bytes <= plan.per_session_va_limit_bytes ||
        plan.uses_dynamic_vmem_paging;
    return plan;
  }

  std::uint32_t needed = 1u;
  if (plan.estimated_total_bytes > kHtpSessionSafeBudgetBytes) {
    const std::uint64_t raw_needed =
        (plan.estimated_total_bytes + kHtpSessionSafeBudgetBytes - 1ull) /
        kHtpSessionSafeBudgetBytes;
    needed = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(raw_needed, max_sessions));
  }
  plan.session_count = std::max<std::uint32_t>(1u, needed);
  plan.estimated_per_session_bytes =
      (plan.estimated_total_bytes + plan.session_count - 1u) /
      plan.session_count;
  plan.uses_dynamic_vmem_paging =
      plan.estimated_per_session_bytes > kHtpSessionSafeBudgetBytes;
  plan.weights_within_pd_limit =
      plan.estimated_per_session_bytes <= plan.per_session_va_limit_bytes;

  std::ostringstream devs;
  for (std::uint32_t i = 0; i < plan.session_count; ++i) {
    if (i > 0)
      devs << ',';
    devs << "HTP0:" << i;
  }
  plan.devices_spec = devs.str();
  return plan;
}

void apply_htp_partition_env(const HtpPartitionPlan &plan) {
  if (!plan.devices_spec.empty()) {
    ::setenv("GGML_HEXAGON_DEVICES", plan.devices_spec.c_str(), 1);
  }
  ::setenv("GGML_HEXAGON_DMA64", plan.enable_dma64 ? "1" : "0", 1);
  ::setenv("GGML_HEXAGON_HOSTBUF", plan.enable_hostbuf ? "1" : "0", 1);
  if (!std::getenv("GGML_HEXAGON_POWER_MODE") && plan.power_mode) {
    ::setenv("GGML_HEXAGON_POWER_MODE", plan.power_mode, 1);
  }
  if (!std::getenv("GGML_HEXAGON_OPPOLL")) {
    const std::string oppoll = std::to_string(plan.oppoll_ms);
    ::setenv("GGML_HEXAGON_OPPOLL", oppoll.c_str(), 1);
  }
}

bool is_htp_native_weight_ggml_type(std::uint32_t ggml_type) noexcept {
  switch (ggml_type) {
  case 1:   // F16
  case 2:   // Q4_0
  case 8:   // Q8_0
  case 12:  // Q4_K
  case 14:  // Q6_K
  case 20:  // IQ4_NL
  case 23:  // IQ4_XS
  case 30:  // BF16
  case 39:  // MXFP4
    return true;
  default:
    return false;
  }
}

HtpChunkPlan plan_htp_watchdog_prefill_chunks(const HtpWatchdogConfig &cfg,
                                              std::size_t total_tokens) {
  HtpChunkPlan plan{};
  const std::uint64_t timeout_ms =
      cfg.watchdog_timeout_ms ? cfg.watchdog_timeout_ms : kHtpDspWatchdogHardMs;
  const double ratio = std::clamp(cfg.safety_margin_ratio, 0.1, 0.75);
  plan.target_chunk_budget_ms = std::max<std::uint64_t>(
      500ull, static_cast<std::uint64_t>(std::floor(
                  static_cast<double>(timeout_ms) * ratio)));

  const std::uint32_t arch = normalize_supported_htp_arch(cfg.arch_version);
  std::uint32_t chunk = cfg.max_batch_tokens ? cfg.max_batch_tokens : 512u;

  // Scale chunk size conservatively for older HTP generations, large weights,
  // and long contexts so no single DSP opbatch approaches the 10s watchdog.
  if (arch <= 73u) {
    chunk = std::min<std::uint32_t>(chunk, 128u);
  } else if (arch <= 75u) {
    chunk = std::min<std::uint32_t>(chunk, 192u);
  } else {
    chunk = std::min<std::uint32_t>(chunk, 256u);
  }
  if (cfg.model_weight_bytes >= 6ull * 1024ull * 1024ull * 1024ull) {
    chunk = std::min<std::uint32_t>(chunk, 128u);
  }
  if (cfg.context_tokens >= 8192u) {
    chunk = std::min<std::uint32_t>(chunk, 128u);
  }
  if (cfg.context_tokens >= 16384u) {
    chunk = std::min<std::uint32_t>(chunk, 64u);
  }
  chunk = std::max<std::uint32_t>(16u, chunk);
  if (cfg.max_batch_tokens > 0) {
    chunk = std::min<std::uint32_t>(chunk, cfg.max_batch_tokens);
  }
  chunk = std::max<std::uint32_t>(1u, chunk);

  plan.chunk_tokens = chunk;
  for (std::size_t off = 0; off < total_tokens; off += chunk) {
    const std::size_t count =
        std::min<std::size_t>(chunk, total_tokens - off);
    plan.chunks.push_back(HtpPrefillChunk{off, count});
  }
  return plan;
}

HtpWatchdogGuard::HtpWatchdogGuard(const HtpWatchdogConfig &cfg) {
  const auto init_plan = plan_htp_watchdog_prefill_chunks(cfg, 1u);
  watchdog_timeout_ms_ =
      cfg.watchdog_timeout_ms ? cfg.watchdog_timeout_ms : kHtpDspWatchdogHardMs;
  target_budget_ms_ = init_plan.target_chunk_budget_ms;
  max_chunk_tokens_ = cfg.max_batch_tokens ? cfg.max_batch_tokens : 512u;
  min_chunk_tokens_ = std::min<std::uint32_t>(16u, max_chunk_tokens_);
  chunk_tokens_ = init_plan.chunk_tokens;
}

void HtpWatchdogGuard::record_chunk_elapsed_ms(
    std::uint64_t elapsed_ms, std::size_t submitted_tokens) noexcept {
  if (submitted_tokens == 0)
    return;
  if (elapsed_ms * 10ull >= watchdog_timeout_ms_ * 8ull) {
    // >= 80% of hard 10s DSP watchdog: flag risk and drop immediately to min.
    watchdog_trip_risk_ = true;
    ++throttle_events_;
    chunk_tokens_ = min_chunk_tokens_;
    return;
  }
  if (elapsed_ms > target_budget_ms_) {
    ++throttle_events_;
    chunk_tokens_ = std::max<std::uint32_t>(min_chunk_tokens_, chunk_tokens_ / 2u);
    return;
  }
  if (elapsed_ms * 2ull > target_budget_ms_ && chunk_tokens_ > min_chunk_tokens_) {
    // Approaching budget (>50%): gently step down by 25%.
    ++throttle_events_;
    const std::uint32_t reduced = (chunk_tokens_ * 3u) / 4u;
    chunk_tokens_ = std::max<std::uint32_t>(min_chunk_tokens_, reduced);
  }
}

HtpSpeculativeHandoff plan_htp_speculative_handoff(
    LingerSpeculativeMode resolved_mode, bool is_dflash2_deferred,
    const HtpPartitionPlan &partition) {
  HtpSpeculativeHandoff out{};
  out.effective_mode = resolved_mode;
  out.dflash2_deferred_to_ngram = is_dflash2_deferred;
  // Bound verify batch size (K+1 <= 5) on HTP to stay inside HVX/HMX optimal
  // low-M regime and prevent long verify stalls.
  out.max_draft_tokens = 4u;
  // When primary model uses multi-session HTP or > 2 GiB VA, keep external
  // draft models off HTP (CPU/Vulkan) so they never compete for PD VA space.
  out.keep_draft_off_htp =
      (partition.session_count > 1u) ||
      (partition.estimated_total_bytes > 2048ull * 1024ull * 1024ull);
  return out;
}

} // namespace linger::hexagon
