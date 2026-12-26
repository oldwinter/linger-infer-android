#pragma once

#include "linger_infer_capi.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace linger::hexagon {

// Qualcomm FastRPC CDSP control ABI constants matching Hexagon SDK `remote.h`
// and upstream MIT `ggml-org/llama.cpp` `ggml-hexagon/htp-drv.cpp`.
constexpr std::uint32_t kFastRpcCdspDomainId = 3u;
constexpr std::uint32_t kFastRpcReqGetDspInfo = 2u;       // DSPRPC_GET_DSP_INFO
constexpr std::uint32_t kFastRpcAttrDomainSupport = 0u;   // DOMAIN_SUPPORT
constexpr std::uint32_t kFastRpcAttrUnsignedPd = 1u;      // UNSIGNED_PD_SUPPORT
constexpr std::uint32_t kFastRpcAttrHvx128B = 3u;         // HVX_SUPPORT_128B
constexpr std::uint32_t kFastRpcAttrVtcmPage = 4u;        // VTCM_PAGE
constexpr std::uint32_t kFastRpcAttrVtcmCount = 5u;       // VTCM_COUNT
constexpr std::uint32_t kFastRpcAttrArchVer = 6u;         // ARCH_VER
constexpr std::uint32_t kFastRpcAttrHmxDepth = 7u;        // HMX_SUPPORT_DEPTH

// Hexagon User PD virtual address ceiling (3.5 GiB on v75+, 3.0 GiB on v73).
constexpr std::uint64_t kHtpPdVaLimitV75PlusBytes = 3584ull * 1024ull * 1024ull;
constexpr std::uint64_t kHtpPdVaLimitV73Bytes = 3000ull * 1024ull * 1024ull;
// Conservative per-session weight+KV budget leaving ~1 GiB headroom for
// compute buffers, runtime repacking, and FastRPC descriptor overhead.
constexpr std::uint64_t kHtpSessionSafeBudgetBytes = 2560ull * 1024ull * 1024ull;
// Qualcomm CDSP FastRPC kernel watchdog hard timeout (10 seconds).
constexpr std::uint64_t kHtpDspWatchdogHardMs = 10000ull;

struct RemoteDspCapability {
  std::uint32_t domain = kFastRpcCdspDomainId;
  std::uint32_t attribute_id = 0;
  std::uint32_t capability = 0;
};

struct HtpArchSpec {
  std::uint32_t arch_version = 0;  // 73, 75, 79, 81, 85 (0 = unsupported/none)
  const char *arch_tag = "none";
  const char *soc_name = "";
  const char *skel_filename = "";
  std::uint32_t default_vtcm_mb = 0;
  std::uint32_t default_hvx_count = 0;
  bool supports_multi_session = false;
  bool supports_dma64 = false;
  std::uint64_t pd_va_limit_bytes = 0;
};

// Decodes Qualcomm FastRPC ARCH_VER BCD capability byte (e.g. 0x79 -> 79).
std::uint32_t decode_fastrpc_arch_ver(std::uint32_t raw_capability) noexcept;

// Maps any raw Hexagon arch version into the highest supported v73-v85 target
// <= raw_arch (or 0 if < 73).
std::uint32_t normalize_supported_htp_arch(std::uint32_t raw_arch) noexcept;

// Looks up static capabilities for a normalized Hexagon arch (73/75/79/81/85).
HtpArchSpec htp_arch_spec(std::uint32_t arch_version) noexcept;

// Parses an arch tag string ("v73", "79", "V81", etc.) to numeric version.
std::uint32_t parse_htp_arch_tag(const char *tag) noexcept;

// Injectable FastRPC transport for real dlopen("libcdsprpc.so") probing and
// deterministic unit/fault-injection testing without a physical Snapdragon SoC.
struct FastRpcProbeTransport {
  // Returns 0 on success (writes capability into out_cap), non-zero on error.
  // A transport may also fail before any query (e.g. libcdsprpc.so missing).
  std::function<bool(std::string &error)> open_driver;
  std::function<int(std::uint32_t domain, std::uint32_t attr_id,
                    std::uint32_t &out_cap)>
      query_capability;
  std::function<void()> close_driver;
};

// Default transport that dynamically dlopen("libcdsprpc.so") + dlsym
// "remote_handle_control" without compile-time Hexagon SDK linkage.
FastRpcProbeTransport make_system_fastrpc_transport();

struct HtpProbeResult {
  bool htp_available = false;
  bool safe_mode_tripped = false;
  bool skel_present = false;
  std::uint32_t raw_arch_version = 0;
  std::uint32_t arch_version = 0;  // normalized: 0, 73, 75, 79, 81, 85
  std::uint32_t vtcm_mb = 0;
  std::uint32_t hvx_count = 0;
  bool dma64_supported = false;
  bool multi_session_supported = false;
  std::string arch_tag = "none";
  std::string soc_name;
  std::string skel_dir;
  std::string sentinel_path;
  std::string diagnostic;
};

// Resolves persistent sentinel path:
// 1. `<htp_runtime_dir>/.linger_htp_probe.sentinel` when htp_runtime_dir given
// 2. `<blacklist_path>.htp.sentinel` when blacklist_path given
// 3. `$LINGER_HTP_STATE_DIR/.linger_htp_probe.sentinel` when env set
std::filesystem::path
resolve_htp_sentinel_path(const char *htp_runtime_dir,
                          const char *blacklist_path);

// Resolves directory containing `libggml-htp-v*.so` skels from htp_runtime_dir
// (checking `<dir>` and `<dir>/htp`) or `GGML_HEXAGON_LIBHTP_DIR`.
std::filesystem::path resolve_htp_skel_dir(const char *htp_runtime_dir);

// Resolves candidate ARM64 `libggml-hexagon.so` paths (htp_runtime_dir,
// sibling `../lib`, module directory of `liblinger_infer.so`, and bare soname).
std::vector<std::string>
candidate_hexagon_plugin_paths(const char *htp_runtime_dir,
                               const void *anchor_symbol = nullptr);

// Formats standard Qualcomm FastRPC semicolon-separated library search path
// prepending `skel_dir` ahead of vendor DSP paths.
std::string build_adsp_library_path(const std::filesystem::path &skel_dir);

// Applies `GGML_HEXAGON_LIBHTP_DIR`, `ADSP_LIBRARY_PATH`, `CDSP_LIBRARY_PATH`,
// and `CDSP1_LIBRARY_PATH` in the current process environment.
void apply_htp_library_search_env(const std::filesystem::path &skel_dir);

// Crash-loop circuit breaker helpers (atomic temp+fsync+rename+dir fsync).
bool is_htp_sentinel_tripped(const std::filesystem::path &sentinel_path,
                             std::string *reason_out = nullptr);
bool arm_htp_probe_sentinel(const std::filesystem::path &sentinel_path,
                            const std::string &stage);
bool trip_htp_probe_sentinel(const std::filesystem::path &sentinel_path,
                             const std::string &reason);
bool clear_htp_probe_sentinel(const std::filesystem::path &sentinel_path);

// Resets HTP safe-mode sentinel (accepts htp_runtime_dir, blacklist_path,
// direct sentinel file path, or nullptr for env/in-process reset).
int reset_htp_safe_mode(const char *htp_runtime_dir_or_path);

// Probes Hexagon HTP hardware guarded by the persistent crash-loop sentinel.
// Before invoking `open_driver` / FastRPC queries, atomically writes a PROBING
// sentinel; removes it immediately after the probe finishes cleanly. If a prior
// crash left an uncleared sentinel, skips FastRPC completely and sets
// `safe_mode_tripped = true`.
HtpProbeResult probe_htp_hardware(const char *blacklist_path,
                                  const char *htp_runtime_dir,
                                  const FastRpcProbeTransport *transport = nullptr);

// Multi-HTP session partitioning & runtime tuning plan for large-weight and
// long-context workloads staying safely under the 3.5 GiB Hexagon PD VA limit.
struct HtpPartitionInput {
  std::uint32_t arch_version = 0;  // 73, 75, 79, 81, 85
  std::uint64_t model_weight_bytes = 0;
  std::uint32_t context_tokens = 4096;
  LingerKvCacheQuant kv_quant = LINGER_KV_Q8_0;
  bool engram_cpu_offload = false;
  bool is_android = true;
  std::uint32_t max_sessions_cap = 4;
};

struct HtpPartitionPlan {
  std::uint32_t session_count = 1;
  std::string devices_spec = "HTP0:0";  // Value for GGML_HEXAGON_DEVICES
  std::uint64_t per_session_va_limit_bytes = kHtpPdVaLimitV75PlusBytes;
  std::uint64_t estimated_total_bytes = 0;
  std::uint64_t estimated_per_session_bytes = 0;
  bool uses_dynamic_vmem_paging = false;
  bool enable_dma64 = false;
  bool enable_hostbuf = true;
  std::uint32_t recommended_vtcm_mb = 8;
  std::uint32_t oppoll_ms = 50;
  const char *power_mode = "sustained_high_performance";
  bool kv_quant_native_q8_recommended = true;
  bool weights_within_pd_limit = true;
};

HtpPartitionPlan plan_htp_session_partition(const HtpPartitionInput &input);

// Exports partition/DMA/VTCM/power-mode environment variables consumed by
// `ggml-hexagon` before loading `libggml-hexagon.so`.
void apply_htp_partition_env(const HtpPartitionPlan &plan);

// Checks whether a GGUF quant type is natively accelerated on Hexagon HTP
// (e.g. Q4_0=2, Q8_0=8, IQ4_NL=20, Q4_K=12, Q6_K=14, MXFP4=39, F16=1).
bool is_htp_native_weight_ggml_type(std::uint32_t ggml_type) noexcept;

// DSP 10s watchdog chunked submission planner & adaptive runtime guard.
struct HtpWatchdogConfig {
  std::uint32_t arch_version = 79;
  std::uint64_t model_weight_bytes = 0;
  std::uint32_t context_tokens = 4096;
  std::uint32_t max_batch_tokens = 512;
  std::uint64_t watchdog_timeout_ms = kHtpDspWatchdogHardMs;
  double safety_margin_ratio = 0.35;  // target <= 3.5s per chunk (< 10s kill)
};

struct HtpPrefillChunk {
  std::size_t start_token = 0;
  std::size_t token_count = 0;
};

struct HtpChunkPlan {
  std::uint32_t chunk_tokens = 128;
  std::uint64_t target_chunk_budget_ms = 3500;
  std::vector<HtpPrefillChunk> chunks;
};

HtpChunkPlan plan_htp_watchdog_prefill_chunks(const HtpWatchdogConfig &cfg,
                                              std::size_t total_tokens);

class HtpWatchdogGuard {
public:
  explicit HtpWatchdogGuard(const HtpWatchdogConfig &cfg);

  std::uint32_t current_chunk_tokens() const noexcept { return chunk_tokens_; }
  std::uint64_t target_budget_ms() const noexcept { return target_budget_ms_; }
  std::uint32_t throttle_events() const noexcept { return throttle_events_; }
  bool watchdog_trip_risk() const noexcept { return watchdog_trip_risk_; }

  // Updates adaptive chunk size after a completed DSP prefill chunk.
  void record_chunk_elapsed_ms(std::uint64_t elapsed_ms,
                               std::size_t submitted_tokens) noexcept;

private:
  std::uint32_t min_chunk_tokens_ = 16;
  std::uint32_t max_chunk_tokens_ = 512;
  std::uint32_t chunk_tokens_ = 128;
  std::uint64_t watchdog_timeout_ms_ = kHtpDspWatchdogHardMs;
  std::uint64_t target_budget_ms_ = 3500;
  std::uint32_t throttle_events_ = 0;
  bool watchdog_trip_risk_ = false;
};

// Coordinates speculative decoding policy when Hexagon HTP is active so
// MTP / Draft / DFlash2 handoff respects HTP batch bounds and PD VA budget.
struct HtpSpeculativeHandoff {
  LingerSpeculativeMode effective_mode = LINGER_SPECULATIVE_NONE;
  std::size_t max_draft_tokens = 4;
  bool keep_draft_off_htp = false;
  bool dflash2_deferred_to_ngram = false;
};

HtpSpeculativeHandoff plan_htp_speculative_handoff(
    LingerSpeculativeMode resolved_mode, bool is_dflash2_deferred,
    const HtpPartitionPlan &partition);

} // namespace linger::hexagon
