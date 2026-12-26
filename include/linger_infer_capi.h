#ifndef LINGER_INFER_CAPI_H_
#define LINGER_INFER_CAPI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINGER_INFER_ABI_VERSION_V1 1u
#define LINGER_INFER_ABI_VERSION_V2 2u
#define LINGER_INFER_ABI_VERSION_V3 3u
#define LINGER_INFER_ABI_VERSION LINGER_INFER_ABI_VERSION_V3
#ifndef LINGER_INFER_ENGINE_VERSION
#define LINGER_INFER_ENGINE_VERSION "0.3.0"
#endif

typedef struct LingerEngineHandle LingerEngineHandle;

typedef enum LingerAccelerator {
  LINGER_ACCELERATOR_AUTO = 0,
  LINGER_ACCELERATOR_GPU_VULKAN = 1,
  LINGER_ACCELERATOR_CPU = 2,
  LINGER_ACCELERATOR_NPU_HTP = 3
} LingerAccelerator;

typedef enum LingerKvCacheQuant {
  LINGER_KV_F16 = 0,
  LINGER_KV_Q8_0 = 1,
  LINGER_KV_Q4_0 = 2
} LingerKvCacheQuant;

typedef enum LingerThinkingEffort {
  LINGER_THINKING_NONE = 0,
  LINGER_THINKING_LOW = 1,
  LINGER_THINKING_MEDIUM = 2,
  LINGER_THINKING_HIGH = 3
} LingerThinkingEffort;

typedef enum LingerHudPhase {
  LINGER_HUD_IDLE = 0,
  LINGER_HUD_PREFILL = 1,
  LINGER_HUD_DECODE = 2,
  LINGER_HUD_COMPLETE = 3,
  LINGER_HUD_ERROR = 4
} LingerHudPhase;

typedef enum LingerSpeculativeMode {
  LINGER_SPECULATIVE_NONE = 0,
  LINGER_SPECULATIVE_AUTO = 1,
  LINGER_SPECULATIVE_NGRAM = 2,
  LINGER_SPECULATIVE_DRAFT = 3,
  LINGER_SPECULATIVE_MTP = 4,
  LINGER_SPECULATIVE_DFLASH2 = 5
} LingerSpeculativeMode;

typedef struct LingerHardwareProbeResult {
  uint32_t struct_size, abi_version;
  uint8_t has_sme2, has_i8mm, has_dotprod, has_bf16;
  uint8_t vulkan_available, vulkan_blacklisted;
  uint32_t prime_core_count, big_core_count, recommended_cpu_threads;
  uint32_t vulkan_driver_version;
  char cpu_isa[128];
  char vulkan_device_name[128];
  char active_backend[32];
  /* Appended in ABI v3 (0.3.0). Callers using abi_version <= 2 omit these. */
  uint8_t htp_available;
  uint8_t htp_safe_mode_tripped;
  uint8_t htp_dma64_supported;
  uint8_t htp_multi_session_supported;
  uint32_t htp_vtcm_mb;
  uint32_t htp_hvx_count;
  char htp_arch_detected[16];
  char htp_soc_name[64];
} LingerHardwareProbeResult;

typedef struct LingerEngineConfig {
  uint32_t struct_size, abi_version;
  const char* kv_cache_dir;
  const char* blacklist_path;
  uint32_t max_context_tokens, cpu_threads;
  LingerAccelerator accelerator;
  LingerKvCacheQuant kv_cache_quant;
  uint32_t flash_moe_ram_budget_mb;
  uint8_t use_mmap;
  /* Appended in ABI v3 (0.3.0). Callers using abi_version <= 2 omit these. */
  const char* htp_runtime_dir;
} LingerEngineConfig;

typedef struct LingerLoadModelParams {
  uint32_t struct_size, abi_version;
  const char* primary_path;
  const char* mmproj_path;
  const char* engram_ple_path;
  const char* draft_path;
  const char* experts_dir;
  LingerAccelerator accelerator;
  uint32_t max_context_tokens, cpu_threads;
  LingerKvCacheQuant kv_cache_quant;
  uint32_t flash_moe_ram_budget_mb;
  uint8_t use_mmap;
  const char* htp_runtime_dir;
  const char* kv_cache_dir;
  uint32_t vision_resolution;
  /* Appended in ABI v2 (0.2.0). Callers using abi_version == 1 omit these. */
  LingerSpeculativeMode speculative_mode;
  uint8_t adaptive_io_throttle;
  uint8_t enable_les_prefetch;
  uint8_t enable_io_uring_probe;
} LingerLoadModelParams;

typedef struct LingerLoadModelResult {
  uint32_t struct_size, abi_version;
  uint8_t loaded, vision_loaded;
  uint32_t context_tokens, cpu_threads;
  char backend[32];
  /* Appended in ABI v3 (0.3.0). Callers using abi_version <= 2 omit these. */
  uint8_t htp_safe_mode_tripped;
  uint8_t htp_sessions_active;
  char htp_arch_detected[16];
} LingerLoadModelResult;

typedef struct LingerImageAttachment {
  const char* path;
  const char* mime;
  uint32_t max_edge;
} LingerImageAttachment;

typedef struct LingerGenerateRequest {
  uint32_t struct_size, abi_version;
  uint64_t request_seq;
  uint64_t session_id;
  const char* formatted_prompt;
  const char* const* message_roles;
  const char* const* message_contents;
  size_t message_count;
  const LingerImageAttachment* images;
  size_t image_count;
  LingerThinkingEffort thinking_effort;
  float temperature, top_p;
  uint32_t max_tokens;
  const char* model_family_hint;
} LingerGenerateRequest;

typedef struct LingerHudSample {
  uint32_t struct_size, abi_version;
  LingerHudPhase phase;
  uint64_t ttft_ms;
  float prefill_tok_per_sec, decode_tok_per_sec;
  uint32_t prompt_tokens, generated_tokens, context_capacity_tokens;
  uint32_t rss_mb, kv_cache_mb;
  char active_backend_detail[64];
  float flash_moe_cache_hit_rate;
  /* Appended in ABI v2 (0.2.0). */
  float io_stall_ms;
  uint32_t resident_experts_mb;
  float spec_accept_rate;
} LingerHudSample;

typedef struct LingerInferenceMetrics {
  uint32_t struct_size, abi_version;
  uint64_t ttft_ms;
  float prefill_tok_per_sec, decode_tok_per_sec;
  uint32_t prompt_tokens, generated_tokens;
  uint32_t peak_rss_mb, peak_pss_mb;
  char active_backend[32];
  int32_t thermal_status;
  float ppl_kl_check;
  /* Appended in ABI v2 (0.2.0). */
  float flash_moe_cache_hit_rate;
  float io_stall_ms;
  uint32_t resident_experts_mb;
  float spec_accept_rate;
  uint64_t last_park_elapsed_ms;
  uint32_t last_park_freed_mb;
} LingerInferenceMetrics;

typedef struct LingerParkMemoryResult {
  uint32_t struct_size, abi_version;
  uint32_t freed_mb;
  uint32_t remaining_resident_mb;
  uint64_t elapsed_ms;
  uint32_t evicted_slabs;
  uint32_t deferred_pinned_slabs;
} LingerParkMemoryResult;

typedef void (*LingerTextChunkCallback)(const char* text, size_t length, void* user_data);
typedef void (*LingerHudCallback)(const LingerHudSample* sample, void* user_data);

typedef struct LingerGenerateCallbacks {
  uint32_t struct_size, abi_version;
  LingerTextChunkCallback on_text_chunk;
  LingerTextChunkCallback on_thought_chunk;
  LingerHudCallback on_hud_sample;
  void* user_data;
} LingerGenerateCallbacks;

/* Explicit v1, v2, and v3 minimum prefix sizes (byte-for-byte compatible with
 * v0.1.0 and v0.2.0). Canonical *_MIN_SIZE macros match LINGER_INFER_ABI_VERSION
 * (v3) so callers passing (MIN_SIZE, LINGER_INFER_ABI_VERSION) always succeed;
 * binary v1/v2 callers pass (*_V1_MIN_SIZE, 1) or (*_V2_MIN_SIZE, 2). */
#define LINGER_INFER_HARDWARE_PROBE_RESULT_V1_MIN_SIZE \
  ((uint32_t)(offsetof(LingerHardwareProbeResult, active_backend) + 32u))
#define LINGER_INFER_HARDWARE_PROBE_RESULT_V2_MIN_SIZE \
  LINGER_INFER_HARDWARE_PROBE_RESULT_V1_MIN_SIZE
#define LINGER_INFER_HARDWARE_PROBE_RESULT_V3_MIN_SIZE ((uint32_t)sizeof(LingerHardwareProbeResult))
#define LINGER_INFER_HARDWARE_PROBE_RESULT_MIN_SIZE LINGER_INFER_HARDWARE_PROBE_RESULT_V3_MIN_SIZE

#define LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE \
  ((uint32_t)(offsetof(LingerEngineConfig, use_mmap) + sizeof(uint8_t)))
#define LINGER_INFER_ENGINE_CONFIG_V2_MIN_SIZE LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE
#define LINGER_INFER_ENGINE_CONFIG_V3_MIN_SIZE ((uint32_t)sizeof(LingerEngineConfig))
#define LINGER_INFER_ENGINE_CONFIG_MIN_SIZE LINGER_INFER_ENGINE_CONFIG_V3_MIN_SIZE

#define LINGER_INFER_LOAD_MODEL_PARAMS_V1_MIN_SIZE \
  ((uint32_t)(offsetof(LingerLoadModelParams, vision_resolution) + sizeof(uint32_t)))
#define LINGER_INFER_LOAD_MODEL_PARAMS_V2_MIN_SIZE ((uint32_t)sizeof(LingerLoadModelParams))
#define LINGER_INFER_LOAD_MODEL_PARAMS_V3_MIN_SIZE ((uint32_t)sizeof(LingerLoadModelParams))
#define LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE LINGER_INFER_LOAD_MODEL_PARAMS_V3_MIN_SIZE

#define LINGER_INFER_LOAD_MODEL_RESULT_V1_MIN_SIZE \
  ((uint32_t)(offsetof(LingerLoadModelResult, backend) + 32u))
#define LINGER_INFER_LOAD_MODEL_RESULT_V2_MIN_SIZE LINGER_INFER_LOAD_MODEL_RESULT_V1_MIN_SIZE
#define LINGER_INFER_LOAD_MODEL_RESULT_V3_MIN_SIZE ((uint32_t)sizeof(LingerLoadModelResult))
#define LINGER_INFER_LOAD_MODEL_RESULT_MIN_SIZE LINGER_INFER_LOAD_MODEL_RESULT_V3_MIN_SIZE

#define LINGER_INFER_GENERATE_REQUEST_V1_MIN_SIZE ((uint32_t)sizeof(LingerGenerateRequest))
#define LINGER_INFER_GENERATE_REQUEST_V2_MIN_SIZE ((uint32_t)sizeof(LingerGenerateRequest))
#define LINGER_INFER_GENERATE_REQUEST_V3_MIN_SIZE ((uint32_t)sizeof(LingerGenerateRequest))
#define LINGER_INFER_GENERATE_REQUEST_MIN_SIZE LINGER_INFER_GENERATE_REQUEST_V3_MIN_SIZE

#define LINGER_INFER_HUD_SAMPLE_V1_MIN_SIZE \
  ((uint32_t)(offsetof(LingerHudSample, flash_moe_cache_hit_rate) + sizeof(float)))
#define LINGER_INFER_HUD_SAMPLE_V2_MIN_SIZE ((uint32_t)sizeof(LingerHudSample))
#define LINGER_INFER_HUD_SAMPLE_V3_MIN_SIZE ((uint32_t)sizeof(LingerHudSample))
#define LINGER_INFER_HUD_SAMPLE_MIN_SIZE LINGER_INFER_HUD_SAMPLE_V3_MIN_SIZE

#define LINGER_INFER_METRICS_V1_MIN_SIZE \
  ((uint32_t)(offsetof(LingerInferenceMetrics, ppl_kl_check) + sizeof(float)))
#define LINGER_INFER_METRICS_V2_MIN_SIZE ((uint32_t)sizeof(LingerInferenceMetrics))
#define LINGER_INFER_METRICS_V3_MIN_SIZE ((uint32_t)sizeof(LingerInferenceMetrics))
#define LINGER_INFER_METRICS_MIN_SIZE LINGER_INFER_METRICS_V3_MIN_SIZE

#define LINGER_INFER_CALLBACKS_V1_MIN_SIZE ((uint32_t)sizeof(LingerGenerateCallbacks))
#define LINGER_INFER_CALLBACKS_V2_MIN_SIZE ((uint32_t)sizeof(LingerGenerateCallbacks))
#define LINGER_INFER_CALLBACKS_V3_MIN_SIZE ((uint32_t)sizeof(LingerGenerateCallbacks))
#define LINGER_INFER_CALLBACKS_MIN_SIZE LINGER_INFER_CALLBACKS_V3_MIN_SIZE

#define LINGER_INFER_PARK_MEMORY_RESULT_V2_MIN_SIZE ((uint32_t)sizeof(LingerParkMemoryResult))
#define LINGER_INFER_PARK_MEMORY_RESULT_V3_MIN_SIZE ((uint32_t)sizeof(LingerParkMemoryResult))
#define LINGER_INFER_PARK_MEMORY_RESULT_MIN_SIZE LINGER_INFER_PARK_MEMORY_RESULT_V3_MIN_SIZE

uint32_t linger_infer_abi_version(void);
const char* linger_infer_engine_version(void);
int linger_infer_probe_hardware(const char* blacklist_path, LingerHardwareProbeResult* out);
int linger_infer_probe_hardware_ex(const char* blacklist_path, const char* htp_runtime_dir, LingerHardwareProbeResult* out);
int linger_infer_reset_htp_safe_mode(const char* htp_runtime_dir);
int linger_infer_create(const LingerEngineConfig* cfg, LingerEngineHandle** out, char* err_buf, size_t err_cap);
int linger_infer_load_model(LingerEngineHandle* handle, const LingerLoadModelParams* params, LingerLoadModelResult* out, char* err_buf, size_t err_cap);
int linger_infer_generate_turn(LingerEngineHandle* handle, const LingerGenerateRequest* req, LingerGenerateCallbacks cb, LingerInferenceMetrics* out, char* err_buf, size_t err_cap);
int linger_infer_cancel(LingerEngineHandle* handle, uint64_t request_seq);
int linger_infer_set_vision_resolution(LingerEngineHandle* handle, int32_t max_edge);
int linger_infer_trim_memory(LingerEngineHandle* handle, int32_t android_trim_level);
int linger_infer_park_expert_memory(LingerEngineHandle* handle, uint32_t target_free_mb);
int linger_infer_park_expert_memory_ex(LingerEngineHandle* handle, uint32_t target_free_mb, LingerParkMemoryResult* out, char* err_buf, size_t err_cap);
void linger_infer_unload(LingerEngineHandle* handle);
void linger_infer_destroy(LingerEngineHandle* handle);

#ifdef __cplusplus
}
#endif
#endif
