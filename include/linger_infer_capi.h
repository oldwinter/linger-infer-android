#ifndef LINGER_INFER_CAPI_H_
#define LINGER_INFER_CAPI_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINGER_INFER_ABI_VERSION 1u
#ifndef LINGER_INFER_ENGINE_VERSION
#define LINGER_INFER_ENGINE_VERSION "0.1.0"
#endif

typedef struct LingerEngineHandle LingerEngineHandle;

typedef enum LingerAccelerator { LINGER_ACCELERATOR_AUTO = 0, LINGER_ACCELERATOR_GPU_VULKAN = 1, LINGER_ACCELERATOR_CPU = 2, LINGER_ACCELERATOR_NPU_HTP = 3 } LingerAccelerator;
typedef enum LingerKvCacheQuant { LINGER_KV_F16 = 0, LINGER_KV_Q8_0 = 1, LINGER_KV_Q4_0 = 2 } LingerKvCacheQuant;
typedef enum LingerThinkingEffort { LINGER_THINKING_NONE = 0, LINGER_THINKING_LOW = 1, LINGER_THINKING_MEDIUM = 2, LINGER_THINKING_HIGH = 3 } LingerThinkingEffort;
typedef enum LingerHudPhase { LINGER_HUD_IDLE = 0, LINGER_HUD_PREFILL = 1, LINGER_HUD_DECODE = 2, LINGER_HUD_COMPLETE = 3, LINGER_HUD_ERROR = 4 } LingerHudPhase;

typedef struct LingerHardwareProbeResult {
  uint32_t struct_size, abi_version;
  uint8_t has_sme2, has_i8mm, has_dotprod, has_bf16;
  uint8_t vulkan_available, vulkan_blacklisted;
  uint32_t prime_core_count, big_core_count, recommended_cpu_threads;
  uint32_t vulkan_driver_version;
  char cpu_isa[128];
  char vulkan_device_name[128];
  char active_backend[32];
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
} LingerLoadModelParams;

typedef struct LingerLoadModelResult {
  uint32_t struct_size, abi_version;
  uint8_t loaded, vision_loaded;
  uint32_t context_tokens, cpu_threads;
  char backend[32];
} LingerLoadModelResult;

typedef struct LingerImageAttachment { const char* path; const char* mime; uint32_t max_edge; } LingerImageAttachment;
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
} LingerInferenceMetrics;

typedef void (*LingerTextChunkCallback)(const char* text, size_t length, void* user_data);
typedef void (*LingerHudCallback)(const LingerHudSample* sample, void* user_data);
typedef struct LingerGenerateCallbacks {
  uint32_t struct_size, abi_version;
  LingerTextChunkCallback on_text_chunk;
  LingerTextChunkCallback on_thought_chunk;
  LingerHudCallback on_hud_sample;
  void* user_data;
} LingerGenerateCallbacks;


/* The v1 minimum is the complete v1 prefix. Future fields may be appended and
 * callers may pass a larger struct_size without breaking older engines. */
#define LINGER_INFER_HARDWARE_PROBE_RESULT_MIN_SIZE ((uint32_t)sizeof(LingerHardwareProbeResult))
#define LINGER_INFER_ENGINE_CONFIG_MIN_SIZE ((uint32_t)sizeof(LingerEngineConfig))
#define LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE ((uint32_t)sizeof(LingerLoadModelParams))
#define LINGER_INFER_LOAD_MODEL_RESULT_MIN_SIZE ((uint32_t)sizeof(LingerLoadModelResult))
#define LINGER_INFER_GENERATE_REQUEST_MIN_SIZE ((uint32_t)sizeof(LingerGenerateRequest))
#define LINGER_INFER_HUD_SAMPLE_MIN_SIZE ((uint32_t)sizeof(LingerHudSample))
#define LINGER_INFER_METRICS_MIN_SIZE ((uint32_t)sizeof(LingerInferenceMetrics))
#define LINGER_INFER_CALLBACKS_MIN_SIZE ((uint32_t)sizeof(LingerGenerateCallbacks))

uint32_t linger_infer_abi_version(void);
const char* linger_infer_engine_version(void);
int linger_infer_probe_hardware(const char* blacklist_path, LingerHardwareProbeResult* out);
int linger_infer_create(const LingerEngineConfig* cfg, LingerEngineHandle** out, char* err_buf, size_t err_cap);
int linger_infer_load_model(LingerEngineHandle* handle, const LingerLoadModelParams* params, LingerLoadModelResult* out, char* err_buf, size_t err_cap);
int linger_infer_generate_turn(LingerEngineHandle* handle, const LingerGenerateRequest* req, LingerGenerateCallbacks cb, LingerInferenceMetrics* out, char* err_buf, size_t err_cap);
int linger_infer_cancel(LingerEngineHandle* handle, uint64_t request_seq);
int linger_infer_set_vision_resolution(LingerEngineHandle* handle, int32_t max_edge);
int linger_infer_trim_memory(LingerEngineHandle* handle, int32_t android_trim_level);
void linger_infer_unload(LingerEngineHandle* handle);
void linger_infer_destroy(LingerEngineHandle* handle);

#ifdef __cplusplus
}
#endif
#endif
