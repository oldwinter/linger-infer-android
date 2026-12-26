#include "hexagon/htp_runtime.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace linger::hexagon {
namespace {

constexpr const char *kSentinelFilename = ".linger_htp_probe.sentinel";
constexpr const char *kBlacklistSentinelSuffix = ".htp.sentinel";

std::mutex &safe_mode_mu() {
  static std::mutex mu;
  return mu;
}

std::mutex &htp_env_mu() {
  static std::mutex mu;
  return mu;
}

std::atomic<std::uint64_t> &probe_counter() {
  static std::atomic<std::uint64_t> counter{0};
  return counter;
}

// Tracks active guarded sections per canonical sentinel path under
// safe_mode_mu() so concurrent probes/bring-ups never disarm each other's
// sentinel and reset_htp_safe_mode() cannot delete a live probe sentinel.
std::unordered_map<std::string, std::size_t> &active_sentinel_refs() {
  static std::unordered_map<std::string, std::size_t> refs;
  return refs;
}

std::unordered_set<std::string> &tripped_active_keys() {
  static std::unordered_set<std::string> tripped;
  return tripped;
}

// Tracks whether safe mode was tripped within this process even if a caller
// later omits explicit paths; cleared by reset_htp_safe_mode().
bool &process_safe_mode_latched() {
  static bool latched = false;
  return latched;
}

bool contains_control_chars(const std::string &s) noexcept {
  for (unsigned char ch : s) {
    if (ch < 0x20u || ch == 0x7fu)
      return true;
  }
  return false;
}

bool has_path_traversal(const fs::path &path) {
  const std::string raw = path.string();
  if (raw.empty() || contains_control_chars(raw))
    return true;
  for (const auto &part : path) {
    if (part == "..")
      return true;
  }
  return false;
}

bool is_allowed_sentinel_path(const fs::path &path) {
  if (path.empty() || has_path_traversal(path))
    return false;
  const std::string name = path.filename().string();
  if (name == kSentinelFilename)
    return true;
  const std::string suffix(kBlacklistSentinelSuffix);
  return name.size() > suffix.size() &&
         name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string normalize_sentinel_key(const fs::path &path) {
  if (path.empty())
    return {};
  std::error_code ec;
  fs::path parent = path.parent_path();
  if (parent.empty())
    parent = ".";
  fs::path canon_parent = fs::weakly_canonical(parent, ec);
  if (ec) {
    canon_parent = fs::absolute(parent, ec);
    if (ec)
      canon_parent = parent;
  }
  return (canon_parent / path.filename()).lexically_normal().string();
}

bool atomic_write_file(const fs::path &path, const std::string &content) {
  if (path.empty() || has_path_traversal(path))
    return false;
  fs::path parent = path.parent_path();
  if (parent.empty())
    parent = ".";
  std::error_code ec;
  fs::create_directories(parent, ec);
  if (ec)
    return false;

  // Never follow a symlink or overwrite a directory when writing a sentinel.
  const fs::file_status dst_st = fs::symlink_status(path, ec);
  if (!ec && (dst_st.type() == fs::file_type::directory ||
              dst_st.type() == fs::file_type::symlink)) {
    return false;
  }

  static std::atomic<std::uint64_t> tmp_seq{0};
  const std::uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string tmp =
      path.string() + ".tmp." +
      std::to_string(static_cast<long long>(::getpid())) + "." +
      std::to_string(seq);

  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0)
    return false;

  const char *ptr = content.data();
  std::size_t rem = content.size();
  while (rem > 0) {
    const ssize_t n = ::write(fd, ptr, rem);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      ::close(fd);
      ::unlink(tmp.c_str());
      return false;
    }
    ptr += n;
    rem -= static_cast<std::size_t>(n);
  }
  if (::fsync(fd) != 0) {
    ::close(fd);
    ::unlink(tmp.c_str());
    return false;
  }
  if (::close(fd) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }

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
  if (has_path_traversal(path))
    return false;
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(path, ec);
  if (ec == std::errc::no_such_file_or_directory ||
      ec == std::errc::not_a_directory ||
      st.type() == fs::file_type::not_found) {
    return true;
  }
  if (ec)
    return false;
  // Never remove directories; unlink removes both regular files and
  // live/dangling symlinks without following symlink targets.
  if (st.type() == fs::file_type::directory)
    return false;
  if (::unlink(path.c_str()) != 0 && errno != ENOENT && errno != ENOTDIR)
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

bool is_htp_sentinel_tripped_locked(const fs::path &sentinel_path,
                                    std::string *reason_out,
                                    bool *is_symlink_out = nullptr) {
  if (is_symlink_out)
    *is_symlink_out = false;
  if (sentinel_path.empty())
    return false;
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(sentinel_path, ec);
  if (ec == std::errc::no_such_file_or_directory ||
      ec == std::errc::not_a_directory ||
      st.type() == fs::file_type::not_found) {
    return false;
  }
  if (ec) {
    if (reason_out)
      *reason_out = "sentinel_stat_error";
    return true;
  }
  if (st.type() == fs::file_type::symlink) {
    if (is_symlink_out)
      *is_symlink_out = true;
    if (reason_out)
      *reason_out = "symlink_sentinel";
    return true;
  }
  if (st.type() != fs::file_type::regular) {
    if (reason_out)
      *reason_out = "non_regular_sentinel";
    return true;
  }
  const std::string state = read_trimmed_file(sentinel_path);
  if (state.rfind("CLEAN:", 0) == 0)
    return false;
  if (reason_out) {
    *reason_out = state.empty() ? "corrupt_or_empty_sentinel" : state;
  }
  return true;
}

void set_env_if_unset_locked(const char *name, const char *value) {
  if (!name || !*name || !value || !*value)
    return;
  const char *existing = std::getenv(name);
  if (!existing || !*existing) {
    ::setenv(name, value, 1);
  }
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
    const fs::path base(htp_runtime_dir);
    if (has_path_traversal(base))
      return {};
    return base / kSentinelFilename;
  }
  if (blacklist_path && *blacklist_path) {
    const fs::path p(std::string(blacklist_path) + kBlacklistSentinelSuffix);
    if (has_path_traversal(p))
      return {};
    return p;
  }
  std::lock_guard env_lock(htp_env_mu());
  const char *env_dir = std::getenv("LINGER_HTP_STATE_DIR");
  if (env_dir && *env_dir) {
    const fs::path base(env_dir);
    if (has_path_traversal(base))
      return {};
    return base / kSentinelFilename;
  }
  return {};
}

bool is_valid_htp_search_dir(const fs::path &dir) noexcept {
  const std::string s = dir.string();
  if (s.empty())
    return false;
  for (unsigned char ch : s) {
    if (ch == ';' || ch < 0x20u || ch == 0x7fu)
      return false;
  }
  return true;
}

fs::path resolve_htp_skel_dir(const char *htp_runtime_dir) {
  std::vector<fs::path> candidates;
  if (htp_runtime_dir && *htp_runtime_dir) {
    const fs::path base(htp_runtime_dir);
    if (is_valid_htp_search_dir(base)) {
      candidates.emplace_back(base);
      candidates.emplace_back(base / "htp");
    }
  }
  {
    std::lock_guard env_lock(htp_env_mu());
    const char *env_dir = std::getenv("GGML_HEXAGON_LIBHTP_DIR");
    if (env_dir && *env_dir) {
      const fs::path env_path(env_dir);
      if (is_valid_htp_search_dir(env_path)) {
        candidates.emplace_back(env_path);
      }
    }
  }
  for (const auto &cand : candidates) {
    if (dir_contains_htp_skel(cand)) {
      std::error_code ec;
      fs::path canon = fs::canonical(cand, ec);
      fs::path out = ec ? fs::absolute(cand, ec) : canon;
      if (is_valid_htp_search_dir(out))
        return out;
    }
  }
  if (htp_runtime_dir && *htp_runtime_dir) {
    std::error_code ec;
    fs::path p(htp_runtime_dir);
    if (is_valid_htp_search_dir(p) && fs::is_directory(p, ec)) {
      fs::path canon = fs::canonical(p, ec);
      fs::path out = ec ? fs::absolute(p, ec) : canon;
      if (is_valid_htp_search_dir(out))
        return out;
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

std::string build_adsp_library_path(const fs::path &skel_dir,
                                    const char *existing_path) {
  std::vector<std::string> ordered;
  auto push_unique = [&](std::string entry) {
    while (entry.size() > 1 && (entry.back() == '/' || entry.back() == '\\')) {
      entry.pop_back();
    }
    if (entry.empty() || contains_control_chars(entry) ||
        entry.find(';') != std::string::npos) {
      return;
    }
    if (std::find(ordered.begin(), ordered.end(), entry) == ordered.end()) {
      ordered.push_back(std::move(entry));
    }
  };

  if (!skel_dir.empty()) {
    if (!is_valid_htp_search_dir(skel_dir))
      return {};
    push_unique(skel_dir.string());
  }

  if (existing_path && *existing_path) {
    std::string cur(existing_path);
    std::size_t pos = 0;
    while (pos <= cur.size()) {
      const std::size_t sep = cur.find(';', pos);
      const std::size_t len =
          (sep == std::string::npos) ? (cur.size() - pos) : (sep - pos);
      if (len > 0) {
        push_unique(cur.substr(pos, len));
      }
      if (sep == std::string::npos)
        break;
      pos = sep + 1;
    }
  }

  for (const char *vendor : {"/vendor/lib/rfsa/adsp", "/vendor/dsp/cdsp",
                             "/system/lib/rfsa/adsp", "/dsp"}) {
    push_unique(vendor);
  }

  std::string joined;
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    if (i > 0)
      joined.push_back(';');
    joined += ordered[i];
  }
  return joined;
}

bool apply_htp_library_search_env(const fs::path &skel_dir) {
  if (!is_valid_htp_search_dir(skel_dir))
    return false;
  std::string clean_dir = skel_dir.string();
  while (clean_dir.size() > 1 &&
         (clean_dir.back() == '/' || clean_dir.back() == '\\')) {
    clean_dir.pop_back();
  }
  if (!is_valid_htp_search_dir(clean_dir))
    return false;

  std::lock_guard env_lock(htp_env_mu());
  ::setenv("GGML_HEXAGON_LIBHTP_DIR", clean_dir.c_str(), 1);
  for (const char *var :
       {"ADSP_LIBRARY_PATH", "CDSP_LIBRARY_PATH", "CDSP1_LIBRARY_PATH"}) {
    const char *existing = std::getenv(var);
    const std::string merged = build_adsp_library_path(clean_dir, existing);
    if (merged.empty())
      return false;
    ::setenv(var, merged.c_str(), 1);
  }
  return true;
}

bool is_htp_sentinel_tripped(const fs::path &sentinel_path,
                             std::string *reason_out) {
  std::lock_guard lock(safe_mode_mu());
  return is_htp_sentinel_tripped_locked(sentinel_path, reason_out);
}

bool arm_htp_probe_sentinel(const fs::path &sentinel_path,
                            const std::string &stage) {
  std::lock_guard lock(safe_mode_mu());
  if (!is_allowed_sentinel_path(sentinel_path))
    return false;
  const std::string payload =
      "PROBING:" + std::to_string(static_cast<long long>(::getpid())) + ":" +
      stage + "\n";
  return atomic_write_file(sentinel_path, payload);
}

bool trip_htp_probe_sentinel(const fs::path &sentinel_path,
                             const std::string &reason) {
  std::lock_guard lock(safe_mode_mu());
  if (!is_allowed_sentinel_path(sentinel_path))
    return false;
  process_safe_mode_latched() = true;
  const std::string key = normalize_sentinel_key(sentinel_path);
  auto &refs = active_sentinel_refs();
  if (refs.find(key) != refs.end()) {
    tripped_active_keys().insert(key);
  }
  return atomic_write_file(sentinel_path, "TRIPPED:" + reason + "\n");
}

bool clear_htp_probe_sentinel(const fs::path &sentinel_path) {
  std::lock_guard lock(safe_mode_mu());
  if (!is_allowed_sentinel_path(sentinel_path))
    return false;
  const std::string key = normalize_sentinel_key(sentinel_path);
  auto &refs = active_sentinel_refs();
  if (auto it = refs.find(key); it != refs.end() && it->second > 0) {
    return false;
  }
  return atomic_unlink_file(sentinel_path);
}

HtpSentinelGuard::HtpSentinelGuard(fs::path path, std::string key) noexcept
    : path_(std::move(path)), key_(std::move(key)), armed_(true) {}

HtpSentinelGuard::HtpSentinelGuard(HtpSentinelGuard &&other) noexcept
    : path_(std::move(other.path_)), key_(std::move(other.key_)),
      armed_(other.armed_) {
  other.armed_ = false;
}

HtpSentinelGuard &
HtpSentinelGuard::operator=(HtpSentinelGuard &&other) noexcept {
  if (this != &other) {
    release();
    path_ = std::move(other.path_);
    key_ = std::move(other.key_);
    armed_ = other.armed_;
    other.armed_ = false;
  }
  return *this;
}

HtpSentinelGuard::~HtpSentinelGuard() { release(); }

void HtpSentinelGuard::release() noexcept {
  if (!armed_)
    return;
  armed_ = false;
  try {
    std::lock_guard lock(safe_mode_mu());
    auto &refs = active_sentinel_refs();
    auto it = refs.find(key_);
    if (it != refs.end()) {
      if (it->second > 1) {
        --it->second;
        return;
      }
      refs.erase(it);
    }
    auto &tripped = tripped_active_keys();
    if (tripped.erase(key_) > 0) {
      return;
    }
    if (!path_.empty()) {
      (void)atomic_unlink_file(path_);
    }
  } catch (...) {
  }
}

HtpSentinelGuard
HtpSentinelGuard::acquire(const fs::path &sentinel_path,
                          const std::string &stage,
                          bool *safe_mode_tripped_out,
                          std::string *diagnostic_out) {
  if (safe_mode_tripped_out)
    *safe_mode_tripped_out = false;
  if (diagnostic_out)
    diagnostic_out->clear();

  std::lock_guard lock(safe_mode_mu());
  if (sentinel_path.empty()) {
    if (process_safe_mode_latched()) {
      if (safe_mode_tripped_out)
        *safe_mode_tripped_out = true;
      if (diagnostic_out)
        *diagnostic_out = "htp_safe_mode_tripped:in_process_latch";
    } else if (diagnostic_out) {
      *diagnostic_out = "htp_sentinel_path_unavailable";
    }
    return {};
  }
  if (!is_allowed_sentinel_path(sentinel_path)) {
    if (diagnostic_out)
      *diagnostic_out = "htp_sentinel_path_invalid";
    return {};
  }

  const std::string key = normalize_sentinel_key(sentinel_path);
  auto &refs = active_sentinel_refs();
  auto it = refs.find(key);
  if (it != refs.end() && it->second > 0) {
    if (tripped_active_keys().count(key) > 0) {
      if (safe_mode_tripped_out)
        *safe_mode_tripped_out = true;
      if (diagnostic_out)
        *diagnostic_out = "htp_safe_mode_tripped:active_trip";
      return {};
    }
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(sentinel_path, ec);
    if (st.type() == fs::file_type::symlink ||
        st.type() == fs::file_type::directory) {
      if (safe_mode_tripped_out)
        *safe_mode_tripped_out = true;
      if (diagnostic_out)
        *diagnostic_out = "htp_safe_mode_tripped:symlink_sentinel";
      return {};
    }
    if (ec || st.type() != fs::file_type::regular) {
      const std::string payload =
          "PROBING:" + std::to_string(static_cast<long long>(::getpid())) +
          ":" + stage + "\n";
      if (!atomic_write_file(sentinel_path, payload)) {
        if (diagnostic_out)
          *diagnostic_out = "htp_sentinel_write_failed";
        return {};
      }
    }
    ++it->second;
    return HtpSentinelGuard(sentinel_path, key);
  }

  std::string tripped_reason;
  bool is_symlink = false;
  if (is_htp_sentinel_tripped_locked(sentinel_path, &tripped_reason,
                                     &is_symlink)) {
    if (safe_mode_tripped_out)
      *safe_mode_tripped_out = true;
    if (diagnostic_out)
      *diagnostic_out = "htp_safe_mode_tripped:" + tripped_reason;
    if (!is_symlink && tripped_reason.rfind("TRIPPED:", 0) != 0) {
      (void)atomic_write_file(sentinel_path, "TRIPPED:" + tripped_reason + "\n");
    }
    process_safe_mode_latched() = true;
    return {};
  }

  const std::string payload =
      "PROBING:" + std::to_string(static_cast<long long>(::getpid())) + ":" +
      stage + "\n";
  if (!atomic_write_file(sentinel_path, payload)) {
    if (diagnostic_out)
      *diagnostic_out = "htp_sentinel_write_failed";
    return {};
  }

  refs[key] = 1u;
  return HtpSentinelGuard(sentinel_path, key);
}

bool run_guarded_htp_bringup(const fs::path &sentinel_path,
                             const std::function<bool()> &load_backend,
                             const std::function<bool()> &load_model,
                             const std::function<bool()> &init_context,
                             bool *safe_mode_tripped_out,
                             std::string *diagnostic_out) {
  auto guard = HtpSentinelGuard::acquire(sentinel_path, "htp_bringup",
                                         safe_mode_tripped_out, diagnostic_out);
  if (!guard.armed())
    return false;
  if (!load_backend || !load_backend()) {
    if (diagnostic_out && diagnostic_out->empty())
      *diagnostic_out = "htp_backend_load_failed";
    return false;
  }
  if (!load_model || !load_model()) {
    if (diagnostic_out && diagnostic_out->empty())
      *diagnostic_out = "htp_model_load_failed";
    return false;
  }
  if (!init_context || !init_context()) {
    if (diagnostic_out && diagnostic_out->empty())
      *diagnostic_out = "htp_context_init_failed";
    return false;
  }
  return true;
}

int reset_htp_safe_mode(const char *htp_runtime_dir_or_path) {
  std::lock_guard lock(safe_mode_mu());
  auto &refs = active_sentinel_refs();

  if (!htp_runtime_dir_or_path || !*htp_runtime_dir_or_path) {
    fs::path env_sentinel;
    {
      std::lock_guard env_lock(htp_env_mu());
      const char *env_dir = std::getenv("LINGER_HTP_STATE_DIR");
      if (env_dir && *env_dir) {
        env_sentinel = fs::path(env_dir) / kSentinelFilename;
      }
    }
    if (!env_sentinel.empty()) {
      if (!is_allowed_sentinel_path(env_sentinel))
        return -1;
      const std::string key = normalize_sentinel_key(env_sentinel);
      if (auto it = refs.find(key); it != refs.end() && it->second > 0)
        return -2;
      if (!atomic_unlink_file(env_sentinel))
        return -1;
    }
    if (refs.empty()) {
      process_safe_mode_latched() = false;
    }
    return 0;
  }

  const fs::path input(htp_runtime_dir_or_path);
  if (has_path_traversal(input))
    return -1;

  std::vector<fs::path> candidates;
  std::error_code ec;
  const fs::file_status st = fs::symlink_status(input, ec);
  if (is_allowed_sentinel_path(input)) {
    candidates.push_back(input);
  } else if (!ec && st.type() == fs::file_type::directory) {
    candidates.push_back(input / kSentinelFilename);
  } else if (!ec && st.type() == fs::file_type::symlink) {
    // Never follow a symlink pointing to an arbitrary non-sentinel path.
    return -1;
  } else {
    // Treat as blacklist_path or not-yet-created runtime directory: only touch
    // exact canonical `.linger_htp_probe.sentinel` / `.htp.sentinel` markers.
    candidates.emplace_back(input.string() + kBlacklistSentinelSuffix);
    candidates.push_back(input / kSentinelFilename);
  }

  for (const auto &cand : candidates) {
    if (!is_allowed_sentinel_path(cand))
      return -1;
    const std::string key = normalize_sentinel_key(cand);
    if (auto it = refs.find(key); it != refs.end() && it->second > 0)
      return -2;
  }

  bool ok = true;
  for (const auto &cand : candidates) {
    ok = atomic_unlink_file(cand) && ok;
  }
  if (ok) {
    process_safe_mode_latched() = false;
  }
  return ok ? 0 : -1;
}

std::uint64_t htp_probe_invocation_count() noexcept {
  return probe_counter().load(std::memory_order_relaxed);
}

HtpProbeResult probe_htp_hardware(const char *blacklist_path,
                                  const char *htp_runtime_dir,
                                  const FastRpcProbeTransport *transport) {
  probe_counter().fetch_add(1, std::memory_order_relaxed);
  HtpProbeResult res{};
  const fs::path sentinel =
      resolve_htp_sentinel_path(htp_runtime_dir, blacklist_path);
  res.sentinel_path = sentinel.string();
  const fs::path skel_dir = resolve_htp_skel_dir(htp_runtime_dir);
  res.skel_dir = skel_dir.string();

  // Fail closed: NEVER invoke dlopen("libcdsprpc.so") / remote_handle_control
  // unless a valid writable crash-loop sentinel file is durably armed on disk.
  bool tripped = false;
  std::string guard_diag;
  auto guard = HtpSentinelGuard::acquire(sentinel, "fastrpc_probe", &tripped,
                                         &guard_diag);
  if (!guard.armed()) {
    res.safe_mode_tripped = tripped;
    res.htp_available = false;
    res.arch_tag = "none";
    res.diagnostic =
        guard_diag.empty() ? "htp_sentinel_guard_unavailable" : guard_diag;
    return res;
  }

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
  const std::uint32_t eff_arch = arch ? arch : 73u;
  const HtpArchSpec spec = htp_arch_spec(eff_arch);

  plan.per_session_va_limit_bytes = spec.pd_va_limit_bytes;
  plan.recommended_vmem_mb = static_cast<std::uint32_t>(
      plan.per_session_va_limit_bytes / (1024ull * 1024ull));
  const std::uint64_t safe_budget_bytes =
      (eff_arch < 75u) ? kHtpSessionSafeBudgetV73Bytes
                       : kHtpSessionSafeBudgetV75PlusBytes;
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
      spec.supports_multi_session && !(input.is_android && eff_arch < 75u);
  const std::uint32_t max_sessions =
      std::clamp<std::uint32_t>(input.max_sessions_cap, 1u, kHtpMaxSessions);

  if (!allow_multi) {
    plan.session_count = 1u;
    plan.devices_spec = "HTP0:0";
    plan.estimated_per_session_bytes = plan.estimated_total_bytes;
    plan.weights_within_pd_limit =
        (plan.estimated_per_session_bytes <= plan.per_session_va_limit_bytes);
    plan.uses_dynamic_vmem_paging =
        plan.weights_within_pd_limit &&
        (plan.estimated_per_session_bytes > safe_budget_bytes);
    if (!plan.weights_within_pd_limit) {
      const std::uint64_t need_mb =
          (plan.estimated_per_session_bytes + (1024ull * 1024ull) - 1ull) /
          (1024ull * 1024ull);
      plan.fallback_reason =
          "htp_pd_va_limit_exceeded:single_session_need_" +
          std::to_string(need_mb) + "MiB_limit_" +
          std::to_string(plan.recommended_vmem_mb) + "MiB";
    }
    return plan;
  }

  std::uint32_t needed = 1u;
  if (plan.estimated_total_bytes > safe_budget_bytes) {
    const std::uint64_t raw_needed =
        (plan.estimated_total_bytes + safe_budget_bytes - 1ull) /
        safe_budget_bytes;
    needed = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(raw_needed, max_sessions));
  }
  plan.session_count = std::max<std::uint32_t>(1u, needed);
  plan.estimated_per_session_bytes =
      (plan.estimated_total_bytes + plan.session_count - 1u) /
      plan.session_count;
  plan.weights_within_pd_limit =
      (plan.estimated_per_session_bytes <= plan.per_session_va_limit_bytes);
  plan.uses_dynamic_vmem_paging =
      plan.weights_within_pd_limit &&
      (plan.estimated_per_session_bytes > safe_budget_bytes);
  if (!plan.weights_within_pd_limit) {
    const std::uint64_t per_mb =
        (plan.estimated_per_session_bytes + (1024ull * 1024ull) - 1ull) /
        (1024ull * 1024ull);
    plan.fallback_reason =
        "htp_pd_va_limit_exceeded:sessions_" +
        std::to_string(plan.session_count) + "_per_session_" +
        std::to_string(per_mb) + "MiB_limit_" +
        std::to_string(plan.recommended_vmem_mb) + "MiB";
  }

  std::ostringstream devs;
  for (std::uint32_t i = 0; i < plan.session_count; ++i) {
    if (i > 0)
      devs << ',';
    devs << "HTP0:" << i;
  }
  plan.devices_spec = devs.str();
  return plan;
}

bool can_use_htp_for_model(const HtpProbeResult &probe,
                           const HtpPartitionPlan &plan,
                           std::string *reason_out) {
  auto fail = [&](std::string msg) {
    if (reason_out)
      *reason_out = std::move(msg);
    return false;
  };
  if (probe.safe_mode_tripped)
    return fail("htp_safe_mode_tripped");
  if (!probe.htp_available)
    return fail(probe.diagnostic.empty() ? "htp_unavailable" : probe.diagnostic);
  if (!probe.skel_present)
    return fail("htp_skel_missing");
  if (!plan.weights_within_pd_limit)
    return fail(plan.fallback_reason.empty() ? "htp_pd_va_limit_exceeded"
                                             : plan.fallback_reason);
  if (reason_out)
    reason_out->clear();
  return true;
}

void apply_htp_partition_env(const HtpPartitionPlan &plan) {
  std::lock_guard env_lock(htp_env_mu());
  if (!plan.devices_spec.empty()) {
    set_env_if_unset_locked("GGML_HEXAGON_DEVICES", plan.devices_spec.c_str());
  }
  set_env_if_unset_locked("GGML_HEXAGON_DMA64", plan.enable_dma64 ? "1" : "0");
  set_env_if_unset_locked("GGML_HEXAGON_HOSTBUF",
                          plan.enable_hostbuf ? "1" : "0");
  if (plan.recommended_vmem_mb > 0) {
    const std::string vmem = std::to_string(plan.recommended_vmem_mb) + "M";
    set_env_if_unset_locked("GGML_HEXAGON_VMEM", vmem.c_str());
  }
  if (plan.power_mode) {
    set_env_if_unset_locked("GGML_HEXAGON_POWER_MODE", plan.power_mode);
  }
  const std::string oppoll = std::to_string(plan.oppoll_ms);
  set_env_if_unset_locked("GGML_HEXAGON_OPPOLL", oppoll.c_str());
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
