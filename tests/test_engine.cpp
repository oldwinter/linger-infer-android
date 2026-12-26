#include "engram/engram_store.h"
#include "flash_moe/block_io.h"
#include "flash_moe/elastic_cache.h"
#include "flash_moe/expert_pack.h"
#include "flash_moe/flash_moe_runtime.h"
#include "flash_moe/gguf_reader.h"
#include "flash_moe/les_scheduler.h"
#include "flash_moe/sha256.h"
#include "hexagon/htp_runtime.h"
#include "linger_infer.h"
#include "linger_infer_capi.h"
#include "prompt_utils.h"
#include "speculative/speculative_decoder.h"

#if defined(LINGER_WITH_LLAMA)
#include "ggml.h"
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "REQUIRE failed at %s:%d: %s\n", __FILE__,          \
                   __LINE__, #condition);                                      \
      std::abort();                                                            \
    }                                                                          \
  } while (false)

namespace fs = std::filesystem;

namespace {

// Exact v0.1.0 / v0.2.0 ABI binary structs used to verify strict binary prefix
// backwards compatibility from v1 & v2 callers against the v0.3.0 engine.
struct LingerHardwareProbeResultV1 {
  uint32_t struct_size, abi_version;
  uint8_t has_sme2, has_i8mm, has_dotprod, has_bf16;
  uint8_t vulkan_available, vulkan_blacklisted;
  uint32_t prime_core_count, big_core_count, recommended_cpu_threads;
  uint32_t vulkan_driver_version;
  char cpu_isa[128];
  char vulkan_device_name[128];
  char active_backend[32];
};

struct LingerEngineConfigV1 {
  uint32_t struct_size, abi_version;
  const char *kv_cache_dir;
  const char *blacklist_path;
  uint32_t max_context_tokens, cpu_threads;
  LingerAccelerator accelerator;
  LingerKvCacheQuant kv_cache_quant;
  uint32_t flash_moe_ram_budget_mb;
  uint8_t use_mmap;
};

struct LingerLoadModelResultV1 {
  uint32_t struct_size, abi_version;
  uint8_t loaded, vision_loaded;
  uint32_t context_tokens, cpu_threads;
  char backend[32];
};

struct LingerLoadModelParamsV1 {
  uint32_t struct_size, abi_version;
  const char *primary_path;
  const char *mmproj_path;
  const char *engram_ple_path;
  const char *draft_path;
  const char *experts_dir;
  LingerAccelerator accelerator;
  uint32_t max_context_tokens, cpu_threads;
  LingerKvCacheQuant kv_cache_quant;
  uint32_t flash_moe_ram_budget_mb;
  uint8_t use_mmap;
  const char *htp_runtime_dir;
  const char *kv_cache_dir;
  uint32_t vision_resolution;
};

struct LingerHudSampleV1 {
  uint32_t struct_size, abi_version;
  LingerHudPhase phase;
  uint64_t ttft_ms;
  float prefill_tok_per_sec, decode_tok_per_sec;
  uint32_t prompt_tokens, generated_tokens, context_capacity_tokens;
  uint32_t rss_mb, kv_cache_mb;
  char active_backend_detail[64];
  float flash_moe_cache_hit_rate;
};

struct LingerInferenceMetricsV1 {
  uint32_t struct_size, abi_version;
  uint64_t ttft_ms;
  float prefill_tok_per_sec, decode_tok_per_sec;
  uint32_t prompt_tokens, generated_tokens;
  uint32_t peak_rss_mb, peak_pss_mb;
  char active_backend[32];
  int32_t thermal_status;
  float ppl_kl_check;
};

static_assert(sizeof(LingerHardwareProbeResultV1) ==
                  LINGER_INFER_HARDWARE_PROBE_RESULT_V1_MIN_SIZE,
              "LingerHardwareProbeResult v1/v2 layout drifted");
static_assert(sizeof(LingerEngineConfigV1) >=
                  LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE,
              "LingerEngineConfig V1_MIN_SIZE exceeds v1/v2 sizeof");
static_assert(sizeof(LingerLoadModelResultV1) ==
                  LINGER_INFER_LOAD_MODEL_RESULT_V1_MIN_SIZE,
              "LingerLoadModelResult v1/v2 layout drifted");
static_assert(offsetof(LingerLoadModelParams, vision_resolution) ==
                  offsetof(LingerLoadModelParamsV1, vision_resolution),
              "LingerLoadModelParams v1 prefix layout drifted");
static_assert(sizeof(LingerLoadModelParamsV1) >=
                  LINGER_INFER_LOAD_MODEL_PARAMS_V1_MIN_SIZE,
              "LingerLoadModelParams V1_MIN_SIZE exceeds v1 sizeof");
static_assert(sizeof(LingerHudSampleV1) == LINGER_INFER_HUD_SAMPLE_V1_MIN_SIZE,
              "LingerHudSample v1 layout drifted");
static_assert(sizeof(LingerInferenceMetricsV1) ==
                  LINGER_INFER_METRICS_V1_MIN_SIZE,
              "LingerInferenceMetrics v1 layout drifted");
// Canonical *_MIN_SIZE macros match LINGER_INFER_ABI_VERSION (v3)
static_assert(LINGER_INFER_HARDWARE_PROBE_RESULT_MIN_SIZE ==
                  LINGER_INFER_HARDWARE_PROBE_RESULT_V3_MIN_SIZE,
              "canonical HARDWARE_PROBE_RESULT_MIN_SIZE must match ABI v3");
static_assert(LINGER_INFER_ENGINE_CONFIG_MIN_SIZE ==
                  LINGER_INFER_ENGINE_CONFIG_V3_MIN_SIZE,
              "canonical ENGINE_CONFIG_MIN_SIZE must match ABI v3");
static_assert(LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE ==
                  LINGER_INFER_LOAD_MODEL_PARAMS_V3_MIN_SIZE,
              "canonical LOAD_MODEL_PARAMS_MIN_SIZE must match ABI v3");
static_assert(LINGER_INFER_LOAD_MODEL_RESULT_MIN_SIZE ==
                  LINGER_INFER_LOAD_MODEL_RESULT_V3_MIN_SIZE,
              "canonical LOAD_MODEL_RESULT_MIN_SIZE must match ABI v3");
static_assert(LINGER_INFER_HUD_SAMPLE_MIN_SIZE ==
                  LINGER_INFER_HUD_SAMPLE_V3_MIN_SIZE,
              "canonical HUD_SAMPLE_MIN_SIZE must match ABI v3");
static_assert(LINGER_INFER_METRICS_MIN_SIZE == LINGER_INFER_METRICS_V3_MIN_SIZE,
              "canonical METRICS_MIN_SIZE must match ABI v3");

#if !defined(LINGER_WITH_LLAMA)
void collect_chunk(const char *text, size_t length, void *user) {
  static_cast<std::string *>(user)->append(text, length);
}

struct HudCapture {
  std::vector<LingerHudSample> samples;
  uint32_t last_abi = 0;
  uint32_t last_size = 0;
};

void capture_hud(const LingerHudSample *sample, void *user) {
  auto *cap = static_cast<HudCapture *>(user);
  cap->last_abi = sample->abi_version;
  cap->last_size = sample->struct_size;
  LingerHudSample copy{};
  std::memcpy(&copy, sample,
              std::min<size_t>(sample->struct_size, sizeof(copy)));
  cap->samples.push_back(copy);
}

struct BlockingState {
  std::mutex mutex;
  std::condition_variable condition;
  bool entered = false;
  bool release = false;
};

void blocking_chunk(const char *, size_t, void *user) {
  auto *state = static_cast<BlockingState *>(user);
  std::unique_lock lock(state->mutex);
  state->entered = true;
  state->condition.notify_all();
  state->condition.wait(lock, [&] { return state->release; });
}
#endif

void append_le32(std::vector<uint8_t> &buf, uint32_t v) {
  for (int i = 0; i < 4; ++i)
    buf.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void append_le64(std::vector<uint8_t> &buf, uint64_t v) {
  for (int i = 0; i < 8; ++i)
    buf.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void append_gguf_str(std::vector<uint8_t> &buf, const std::string &s) {
  append_le64(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

void write_synthetic_moe_gguf(const fs::path &path, bool include_ple,
                              bool include_mtp_kv) {
  struct TensorDef {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t ggml_type;
    std::vector<uint8_t> data;
    uint64_t rel_offset = 0;
  };

  auto make_f32_bytes = [](size_t count, float base) {
    std::vector<uint8_t> raw(count * 4);
    for (size_t i = 0; i < count; ++i) {
      float v = base + static_cast<float>(i) * 0.01f;
      std::memcpy(raw.data() + i * 4, &v, 4);
    }
    return raw;
  };

  std::vector<TensorDef> tensors;
  tensors.push_back({"blk.0.ffn_gate_exps.weight", {32, 16, 4}, 0,
                     make_f32_bytes(32 * 16 * 4, 1.0f)});
  tensors.push_back({"blk.0.ffn_up_exps.weight", {32, 16, 4}, 0,
                     make_f32_bytes(32 * 16 * 4, 2.0f)});
  tensors.push_back({"blk.0.ffn_down_exps.weight", {16, 32, 4}, 0,
                     make_f32_bytes(16 * 32 * 4, 3.0f)});
  for (uint32_t e = 0; e < 4; ++e) {
    tensors.push_back({"blk.1.ffn_gate." + std::to_string(e) + ".weight",
                       {32, 16},
                       0,
                       make_f32_bytes(32 * 16, 10.0f + e)});
    tensors.push_back({"blk.1.ffn_up." + std::to_string(e) + ".weight",
                       {32, 16},
                       0,
                       make_f32_bytes(32 * 16, 20.0f + e)});
    tensors.push_back({"blk.1.ffn_down." + std::to_string(e) + ".weight",
                       {16, 32},
                       0,
                       make_f32_bytes(16 * 32, 30.0f + e)});
  }
  if (include_ple) {
    tensors.push_back({"per_layer_token_embd.weight",
                       {64, 128},
                       0,
                       make_f32_bytes(64 * 128, 0.25f)});
  }

  constexpr uint64_t kAlign = 32;
  uint64_t rel = 0;
  for (auto &t : tensors) {
    t.rel_offset = rel;
    rel += t.data.size();
    const uint64_t rem = rel % kAlign;
    if (rem)
      rel += kAlign - rem;
  }

  std::vector<uint8_t> out;
  out.insert(out.end(), {'G', 'G', 'U', 'F'});
  append_le32(out, 3);
  append_le64(out, tensors.size());
  const uint64_t n_kv = include_mtp_kv ? 2 : 1;
  append_le64(out, n_kv);

  append_gguf_str(out, "general.alignment");
  append_le32(out, 4);
  append_le32(out, 32);

  if (include_mtp_kv) {
    append_gguf_str(out, "qwen4.nextn_predict_layers");
    append_le32(out, 4);
    append_le32(out, 1);
  }

  for (const auto &t : tensors) {
    append_gguf_str(out, t.name);
    append_le32(out, static_cast<uint32_t>(t.ne.size()));
    for (uint64_t d : t.ne)
      append_le64(out, d);
    append_le32(out, t.ggml_type);
    append_le64(out, t.rel_offset);
  }

  while (out.size() % kAlign != 0)
    out.push_back(0);
  const size_t data_start = out.size();
  out.resize(data_start + rel, 0);
  for (const auto &t : tensors) {
    std::memcpy(out.data() + data_start + t.rel_offset, t.data.data(),
                t.data.size());
  }

  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  REQUIRE(file.good());
  file.write(reinterpret_cast<const char *>(out.data()),
             static_cast<std::streamsize>(out.size()));
  REQUIRE(file.good());
}

void deterministic_expert_compute(uint32_t layer_id, uint32_t expert_id,
                                  const uint8_t *data, size_t payload_bytes,
                                  std::vector<float> &expert_out) {
  const size_t n_floats = payload_bytes / sizeof(float);
  for (size_t j = 0; j < expert_out.size(); ++j) {
    float acc = 0.0f;
    for (size_t k = 0; k < 16 && (j * 16 + k) < n_floats; ++k) {
      float w = 0.0f;
      std::memcpy(&w, data + (j * 16 + k) * sizeof(float), sizeof(float));
      acc += w * (0.125f + static_cast<float>((layer_id + expert_id + k) % 7));
    }
    expert_out[j] = acc;
  }
}

void test_v010_foundations_and_model_guards(const fs::path &root) {
  REQUIRE(linger_infer_abi_version() == 3);
  REQUIRE(std::string(linger_infer_engine_version()) == "0.3.0");

  std::string thought;
  std::string visible;
  linger::internal::ThinkStreamFilter filter(
      [&](std::string_view chunk, bool is_thought) {
        (is_thought ? thought : visible).append(chunk);
      });
  filter.feed("pre<thi");
  filter.feed("nk>a<think>b</think>c</think>post");
  filter.finish();
  REQUIRE(thought == "abc");
  REQUIRE(visible == "prepost");
  REQUIRE(linger::internal::strip_closed_thinking_blocks(
              "a<think>x</think>b") == "ab");
  REQUIRE(linger::internal::strip_closed_thinking_blocks("a<think>x") ==
          "a<think>x");

  std::string utf8_visible;
  linger::internal::ThinkStreamFilter utf8_filter(
      [&](std::string_view chunk, bool thought_chunk) {
        if (!thought_chunk)
          utf8_visible.append(chunk);
      });
  utf8_filter.feed("\xE4");
  utf8_filter.feed("\xB8\xAD");
  utf8_filter.feed("\xF0\x9F");
  utf8_filter.feed("\x98\x80");
  utf8_filter.finish();
  REQUIRE(utf8_visible == "中😀");
  REQUIRE(linger::internal::sanitize_utf8(std::string("\x80\xF5", 2)) ==
          "\xEF\xBF\xBD\xEF\xBF\xBD");

  // P2-4: Qwen4 temperature anti-collapse guard applies STRICTLY to Qwen4;
  // non-Qwen4 families preserve 0.0f for deterministic greedy decoding.
  REQUIRE(std::fabs(linger::internal::resolve_effective_temperature(
                        "Qwen4-35B-A3B", LINGER_THINKING_NONE, 0.0f) -
                    0.6f) < 1e-6f);
  REQUIRE(std::fabs(linger::internal::resolve_effective_temperature(
                        "qwen4", LINGER_THINKING_MEDIUM, 0.0f) -
                    0.6f) < 1e-6f);
  REQUIRE(std::fabs(linger::internal::resolve_effective_temperature(
                        "Qwen4-35B-A3B", LINGER_THINKING_LOW, 0.0f) -
                    0.4f) < 1e-6f);
  REQUIRE(std::fabs(linger::internal::resolve_effective_temperature(
                        "Qwen4-35B-A3B", LINGER_THINKING_LOW, 0.75f) -
                    0.75f) < 1e-6f);
  REQUIRE(linger::internal::resolve_effective_temperature(
              "MiniCPM5-15B-A2.5B", LINGER_THINKING_NONE, 0.0f) == 0.0f);
  REQUIRE(linger::internal::resolve_effective_temperature(
              "spark2_5", LINGER_THINKING_NONE, 0.0f) == 0.0f);
  REQUIRE(linger::internal::resolve_effective_temperature(
              "", LINGER_THINKING_NONE, 0.0f) == 0.0f);
  REQUIRE(linger::internal::resolve_effective_temperature(
              "generic", LINGER_THINKING_NONE, -1.0f) == 0.0f);
  REQUIRE(linger::internal::resolve_effective_temperature(
              "generic", LINGER_THINKING_NONE,
              std::numeric_limits<float>::quiet_NaN()) == 0.0f);

  const std::string spark_guarded = linger::internal::apply_model_prompt_guards(
      "spark2_5", LINGER_THINKING_NONE, "Hello");
  REQUIRE(spark_guarded == "<|enable_thinking|>false\nHello");
  REQUIRE(spark_guarded.find("reasoning_effort") == std::string::npos);
  const std::string spark_alias = linger::internal::apply_model_prompt_guards(
      "Spark-X2.6-4B", LINGER_THINKING_NONE, "Hi");
  REQUIRE(spark_alias == "<|enable_thinking|>false\nHi");
  const std::string spark_thinking =
      linger::internal::apply_model_prompt_guards("spark2_5",
                                                  LINGER_THINKING_HIGH, "Hi");
  REQUIRE(spark_thinking == "Hi");

  // Disk KV snapshots
  std::string value = "snapshot";
  REQUIRE(linger::internal::write_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, value));
  std::string got;
  REQUIRE(linger::internal::read_kv_snapshot(root, "session.kv", "model", 128,
                                             LINGER_KV_Q8_0, got));
  REQUIRE(got == value);
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "other", 128,
                                              LINGER_KV_Q8_0, got));
  REQUIRE(!linger::internal::write_kv_snapshot(root, "../escape.kv", "model",
                                               128, LINGER_KV_Q8_0, value));
  REQUIRE(!linger::internal::read_kv_snapshot(root, "../escape.kv", "model",
                                              128, LINGER_KV_Q8_0, got));
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "model", 64,
                                              LINGER_KV_Q8_0, got));
  {
    std::fstream file(root / "session.kv",
                      std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(40);
    char corrupted = static_cast<char>(0xff);
    file.write(&corrupted, 1);
  }
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, got));
  REQUIRE(linger::internal::write_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, value));
  fs::resize_file(root / "session.kv", 10);
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, got));
}

void test_abi_v1_v2_and_handle_lifetime(const fs::path &root) {
  // Sentinel promotion works for both legacy v1 PENDING:1: and v2 PENDING:2:
  const auto bl_v1 = root / "vulkan_v1.sentinel";
  {
    std::ofstream pending(bl_v1);
    pending << "PENDING:1:test-device\n";
  }
  LingerHardwareProbeResult probe_v1{};
  probe_v1.struct_size = LINGER_INFER_HARDWARE_PROBE_RESULT_V1_MIN_SIZE;
  probe_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  REQUIRE(linger_infer_probe_hardware(bl_v1.c_str(), &probe_v1) == 0);
  REQUIRE(probe_v1.abi_version == LINGER_INFER_ABI_VERSION_V1);
  REQUIRE(probe_v1.vulkan_available == 0 && probe_v1.vulkan_blacklisted == 1);
  REQUIRE(std::string(probe_v1.active_backend) == "kleidiai-cpu");
  {
    std::ifstream marker(bl_v1);
    std::string text((std::istreambuf_iterator<char>(marker)), {});
    REQUIRE(text == "BLACKLISTED:1:test-device\n");
  }

  const auto bl_v2 = root / "vulkan_v2.sentinel";
  {
    std::ofstream pending(bl_v2);
    pending << "PENDING:2:mali-g925\n";
  }
  // Canonical MIN_SIZE + LINGER_INFER_ABI_VERSION (v3) succeeds everywhere,
  // and binary v2 callers pass (*_V2_MIN_SIZE, 2).
  LingerHardwareProbeResult probe_v2{};
  probe_v2.struct_size = LINGER_INFER_HARDWARE_PROBE_RESULT_V2_MIN_SIZE;
  probe_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
  REQUIRE(linger_infer_probe_hardware(bl_v2.c_str(), &probe_v2) == 0);
  REQUIRE(probe_v2.abi_version == LINGER_INFER_ABI_VERSION_V2);
  REQUIRE(probe_v2.vulkan_blacklisted == 1);

  LingerHardwareProbeResult probe_v3{};
  probe_v3.struct_size = LINGER_INFER_HARDWARE_PROBE_RESULT_MIN_SIZE;
  probe_v3.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_probe_hardware(bl_v2.c_str(), &probe_v3) == 0);
  REQUIRE(probe_v3.abi_version == LINGER_INFER_ABI_VERSION_V3);
  REQUIRE(probe_v3.vulkan_blacklisted == 1);
  REQUIRE(std::string(probe_v3.htp_arch_detected) == "none");

  LingerHardwareProbeResult bad_probe{};
  bad_probe.struct_size = sizeof(bad_probe);
  bad_probe.abi_version = 0;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);
  bad_probe.abi_version = 4;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);
  bad_probe.abi_version = 1;
  bad_probe.struct_size = 8;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);
  bad_probe.abi_version = LINGER_INFER_ABI_VERSION_V3;
  bad_probe.struct_size = LINGER_INFER_HARDWARE_PROBE_RESULT_V2_MIN_SIZE;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);

  // Create engine using canonical v2 MIN_SIZE
  LingerEngineConfig cfg_v2{};
  cfg_v2.struct_size = LINGER_INFER_ENGINE_CONFIG_MIN_SIZE;
  cfg_v2.abi_version = LINGER_INFER_ABI_VERSION;
  cfg_v2.max_context_tokens = 512;
  cfg_v2.kv_cache_dir = root.c_str();
  cfg_v2.blacklist_path = bl_v2.c_str();
  LingerEngineHandle *h_canon = nullptr;
  char error[256]{};
  REQUIRE(linger_infer_create(&cfg_v2, &h_canon, error, sizeof(error)) == 0 &&
          h_canon);

  // P3-1: negative trim_memory level rejected cleanly
  REQUIRE(linger_infer_trim_memory(h_canon, -1) == -1);
  REQUIRE(linger_infer_trim_memory(h_canon, -100) == -1);
  REQUIRE(linger_infer_trim_memory(h_canon, 0) == 0);

  // P2-2: Registry-backed HandleCallGuard + linger_infer_destroy safety across
  // and AFTER destroy (runs in both host and LINGER_WITH_LLAMA builds): 4
  // cancel threads continuously hammer linger_infer_cancel across and after
  // linger_infer_destroy completes, plus double-destroy no-op check.
  for (int iter = 0; iter < 30; ++iter) {
    LingerEngineHandle *hr = nullptr;
    REQUIRE(linger_infer_create(&cfg_v2, &hr, error, sizeof(error)) == 0 && hr);
    std::atomic<int> started{0};
    std::atomic<bool> destroyed{false};
    std::atomic<int> post_destroy_calls{0};
    std::atomic<bool> stop_threads{false};
    std::vector<std::thread> cancelers;
    for (int t = 0; t < 4; ++t) {
      cancelers.emplace_back([&] {
        started.fetch_add(1, std::memory_order_release);
        while (!stop_threads.load(std::memory_order_acquire)) {
          const bool after_destroy = destroyed.load(std::memory_order_acquire);
          const int rc = linger_infer_cancel(hr, 12345);
          REQUIRE(rc == 0 || rc == -2);
          if (after_destroy) {
            REQUIRE(rc == -2);
            post_destroy_calls.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    while (started.load(std::memory_order_acquire) < 4) {
      std::this_thread::yield();
    }
    linger_infer_destroy(hr);
    // Double destroy must be a safe no-op.
    linger_infer_destroy(hr);
    destroyed.store(true, std::memory_order_release);
    while (post_destroy_calls.load(std::memory_order_relaxed) < 40) {
      std::this_thread::yield();
    }
    stop_threads.store(true, std::memory_order_release);
    for (auto &t : cancelers)
      t.join();
  }

  // P2-3: Concurrent park_expert_memory_ex + trim_memory + set_vision_resolution
  // racing against linger_infer_destroy while HandleCallGuard protects lifetime.
  {
    LingerParkMemoryResult pr{};
    pr.struct_size = LINGER_INFER_PARK_MEMORY_RESULT_MIN_SIZE;
    pr.abi_version = LINGER_INFER_ABI_VERSION;
    REQUIRE(linger_infer_park_expert_memory_ex(h_canon, 64, &pr, error,
                                               sizeof(error)) == 0);
    linger_infer_destroy(h_canon);
  }

#if !defined(LINGER_WITH_LLAMA)
  // Full v1 + v2 host-mock C-ABI compatibility & end-to-end P1-4/P2-5/P2-6/P3-1/P3-2
  LingerEngineConfig cfg_v1{};
  cfg_v1.struct_size = LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE;
  cfg_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  cfg_v1.max_context_tokens = 512;
  cfg_v1.kv_cache_dir = root.c_str();
  cfg_v1.blacklist_path = bl_v1.c_str();
  LingerEngineHandle *handle = nullptr;
  REQUIRE(linger_infer_create(&cfg_v1, &handle, error, sizeof(error)) == 0 &&
          handle);

  const auto fixture = root / "fixture.gguf";
  {
    std::ofstream file(fixture);
    file << "host fixture";
  }

  // Test v1 LingerLoadModelParams with poisoned trailing padding bytes
  alignas(LingerLoadModelParams)
      uint8_t raw_v1_params[sizeof(LingerLoadModelParamsV1)];
  std::memset(raw_v1_params, 0xAA, sizeof(raw_v1_params));
  LingerLoadModelParamsV1 p_v1{};
  p_v1.struct_size = sizeof(LingerLoadModelParamsV1);
  p_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  p_v1.primary_path = fixture.c_str();
  p_v1.kv_cache_dir = root.c_str();
  p_v1.vision_resolution = 512;
  std::memcpy(raw_v1_params, &p_v1, LINGER_INFER_LOAD_MODEL_PARAMS_V1_MIN_SIZE);
  LingerLoadModelResult loaded_v1{};
  loaded_v1.struct_size = sizeof(loaded_v1);
  loaded_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  REQUIRE(linger_infer_load_model(
              handle,
              reinterpret_cast<const LingerLoadModelParams *>(raw_v1_params),
              &loaded_v1, error, sizeof(error)) == 0 &&
          loaded_v1.loaded == 1 &&
          loaded_v1.abi_version == LINGER_INFER_ABI_VERSION_V1);

  // Reject v2 caller with truncated v1 struct_size
  LingerLoadModelParams trunc_v2{};
  trunc_v2.struct_size = LINGER_INFER_LOAD_MODEL_PARAMS_V1_MIN_SIZE;
  trunc_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
  trunc_v2.primary_path = fixture.c_str();
  REQUIRE(linger_infer_load_model(handle, &trunc_v2, nullptr, error,
                                  sizeof(error)) != 0);

  // P2-5: Accept canonical (LINGER_INFER_*_MIN_SIZE, LINGER_INFER_ABI_VERSION)
  LingerLoadModelParams canon_v2{};
  canon_v2.struct_size = LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE;
  canon_v2.abi_version = LINGER_INFER_ABI_VERSION;
  canon_v2.primary_path = fixture.c_str();
  canon_v2.kv_cache_dir = root.c_str();
  canon_v2.use_mmap = 1;
  LingerLoadModelResult canon_res{};
  canon_res.struct_size = LINGER_INFER_LOAD_MODEL_RESULT_MIN_SIZE;
  canon_res.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_load_model(handle, &canon_v2, &canon_res, error,
                                  sizeof(error)) == 0 &&
          canon_res.loaded == 1);

  // v1 caller generate_turn
  std::string generated;
  HudCapture hud_v1;
  LingerGenerateCallbacks cb_v1{};
  cb_v1.struct_size = LINGER_INFER_CALLBACKS_V1_MIN_SIZE;
  cb_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  cb_v1.on_text_chunk = collect_chunk;
  cb_v1.user_data = &generated;

  LingerGenerateRequest req_v1{};
  req_v1.struct_size = LINGER_INFER_GENERATE_REQUEST_V1_MIN_SIZE;
  req_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  req_v1.request_seq = 41;
  req_v1.formatted_prompt = "hello";
  req_v1.model_family_hint = "spark2_5";
  req_v1.thinking_effort = LINGER_THINKING_NONE;

  LingerInferenceMetricsV1 metrics_v1{};
  metrics_v1.struct_size = sizeof(metrics_v1);
  metrics_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  REQUIRE(linger_infer_generate_turn(
              handle, &req_v1, cb_v1,
              reinterpret_cast<LingerInferenceMetrics *>(&metrics_v1), error,
              sizeof(error)) == 0);
  REQUIRE(generated == "<|enable_thinking|>false\nhello");
  REQUIRE(metrics_v1.abi_version == LINGER_INFER_ABI_VERSION_V1);
  REQUIRE(metrics_v1.struct_size == sizeof(LingerInferenceMetricsV1));

  cb_v1.on_text_chunk = nullptr;
  cb_v1.on_hud_sample = capture_hud;
  cb_v1.user_data = &hud_v1;
  req_v1.request_seq = 42;
  req_v1.model_family_hint = nullptr;
  REQUIRE(linger_infer_generate_turn(
              handle, &req_v1, cb_v1,
              reinterpret_cast<LingerInferenceMetrics *>(&metrics_v1), error,
              sizeof(error)) == 0);
  REQUIRE(hud_v1.last_abi == LINGER_INFER_ABI_VERSION_V1);
  REQUIRE(hud_v1.last_size == LINGER_INFER_HUD_SAMPLE_V1_MIN_SIZE);

  // Pre-cancel + blocking concurrent destroy
  LingerGenerateRequest req_v2{};
  req_v2.struct_size = LINGER_INFER_GENERATE_REQUEST_MIN_SIZE;
  req_v2.abi_version = LINGER_INFER_ABI_VERSION;
  req_v2.formatted_prompt = "world";
  req_v2.request_seq = 44;
  LingerInferenceMetrics metrics_v2{};
  metrics_v2.struct_size = LINGER_INFER_METRICS_MIN_SIZE;
  metrics_v2.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_cancel(handle, 44) == 0);
  REQUIRE(linger_infer_generate_turn(handle, &req_v2, {}, &metrics_v2, error,
                                     sizeof(error)) != 0);

  BlockingState blocking;
  LingerGenerateCallbacks blocking_cb{};
  blocking_cb.struct_size = LINGER_INFER_CALLBACKS_MIN_SIZE;
  blocking_cb.abi_version = LINGER_INFER_ABI_VERSION;
  blocking_cb.on_text_chunk = blocking_chunk;
  blocking_cb.user_data = &blocking;
  req_v2.request_seq = 100;
  std::thread worker([&] {
    LingerInferenceMetrics lm{};
    lm.struct_size = LINGER_INFER_METRICS_MIN_SIZE;
    lm.abi_version = LINGER_INFER_ABI_VERSION;
    char le[256]{};
    linger_infer_generate_turn(handle, &req_v2, blocking_cb, &lm, le,
                               sizeof(le));
  });
  {
    std::unique_lock lock(blocking.mutex);
    blocking.condition.wait(lock, [&] { return blocking.entered; });
  }
  std::thread destroyer([&] { linger_infer_destroy(handle); });
  // Wait deterministically until destroyer has entered teardown (destroying ==
  // true) while worker still holds HandleCallGuard so handle remains alive.
  while (linger_infer_set_vision_resolution(handle, 512) == 0) {
    std::this_thread::yield();
  }
  // P2-1 & P2-3: While generation is active and destroy is waiting on
  // active_calls == 0, hammer park_expert_memory_ex, trim_memory,
  // set_vision_resolution, cancel, and load_model concurrently across threads;
  // every call fails fast with destroying (-2/-3) without deadlock or UAF!
  std::vector<std::thread> concurrent_ops;
  for (int t = 0; t < 3; ++t) {
    concurrent_ops.emplace_back([&] {
      for (int i = 0; i < 30; ++i) {
        LingerParkMemoryResult pr{};
        pr.struct_size = LINGER_INFER_PARK_MEMORY_RESULT_MIN_SIZE;
        pr.abi_version = LINGER_INFER_ABI_VERSION;
        char perr[128]{};
        REQUIRE(linger_infer_park_expert_memory_ex(handle, 32, &pr, perr,
                                                   sizeof(perr)) == -2);
        REQUIRE(linger_infer_trim_memory(handle, 15) == -2);
        REQUIRE(linger_infer_set_vision_resolution(handle, 512) == -2);
        REQUIRE(linger_infer_cancel(handle, req_v2.request_seq) == -2);
        REQUIRE(linger_infer_load_model(handle, &canon_v2, nullptr, perr,
                                        sizeof(perr)) == -3);
      }
    });
  }
  for (auto &t : concurrent_ops)
    t.join();
  const int cancel_rc = linger_infer_cancel(handle, req_v2.request_seq);
  REQUIRE(cancel_rc == 0 || cancel_rc == -2);
  {
    std::lock_guard lock(blocking.mutex);
    blocking.release = true;
  }
  blocking.condition.notify_all();
  worker.join();
  destroyer.join();

  // R4 P2-2 + P1-3 regression: 30 iterations with active blocking generation,
  // 4 cancel threads continuously hammering linger_infer_cancel(h2, 12345)
  // across AND AFTER generate_turn exits and linger_infer_destroy completes,
  // plus concurrent load_model via explicit cv rendezvous (zero sleep_for!).
  for (int iter = 0; iter < 30; ++iter) {
    LingerEngineHandle *h2 = nullptr;
    REQUIRE(linger_infer_create(&cfg_v1, &h2, error, sizeof(error)) == 0 && h2);
    REQUIRE(linger_infer_load_model(h2, &canon_v2, nullptr, error,
                                    sizeof(error)) == 0);
    BlockingState blocking2;
    LingerGenerateCallbacks bcb2{};
    bcb2.struct_size = LINGER_INFER_CALLBACKS_MIN_SIZE;
    bcb2.abi_version = LINGER_INFER_ABI_VERSION;
    bcb2.on_text_chunk = blocking_chunk;
    bcb2.user_data = &blocking2;
    LingerGenerateRequest breq = req_v2;
    breq.request_seq = static_cast<uint64_t>(200 + iter);
    std::thread worker2([&] {
      LingerInferenceMetrics lm{};
      lm.struct_size = LINGER_INFER_METRICS_MIN_SIZE;
      lm.abi_version = LINGER_INFER_ABI_VERSION;
      char le[256]{};
      linger_infer_generate_turn(h2, &breq, bcb2, &lm, le, sizeof(le));
    });
    {
      std::unique_lock lock(blocking2.mutex);
      blocking2.condition.wait(lock, [&] { return blocking2.entered; });
    }
    REQUIRE(linger_infer_cancel(h2, breq.request_seq) == 0);

    std::mutex start_mu;
    std::condition_variable start_cv;
    int ready_count = 0;
    bool go = false;
    std::atomic<int> load_rc{0};
    std::atomic<bool> destroyed{false};
    std::atomic<int> post_destroy_calls{0};
    std::atomic<bool> stop_cancels{false};

    auto wait_start = [&] {
      std::unique_lock lock(start_mu);
      ++ready_count;
      start_cv.notify_all();
      start_cv.wait(lock, [&] { return go; });
    };

    std::thread load_thread([&] {
      wait_start();
      char lerr[128]{};
      load_rc.store(
          linger_infer_load_model(h2, &canon_v2, nullptr, lerr, sizeof(lerr)),
          std::memory_order_release);
    });
    std::vector<std::thread> cancel_threads;
    cancel_threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
      cancel_threads.emplace_back([&] {
        wait_start();
        while (!stop_cancels.load(std::memory_order_acquire)) {
          const bool after_destroy = destroyed.load(std::memory_order_acquire);
          const int rc = linger_infer_cancel(h2, 12345);
          REQUIRE(rc == 0 || rc == -2);
          if (after_destroy) {
            REQUIRE(rc == -2);
            post_destroy_calls.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    std::thread destroyer2([&] {
      wait_start();
      linger_infer_destroy(h2);
    });

    {
      std::unique_lock lock(start_mu);
      start_cv.wait(lock, [&] { return ready_count == 6; });
      go = true;
    }
    start_cv.notify_all();

    while (linger_infer_set_vision_resolution(h2, 512) == 0) {
      std::this_thread::yield();
    }
    {
      std::lock_guard lock(blocking2.mutex);
      blocking2.release = true;
    }
    blocking2.condition.notify_all();
    worker2.join();
    load_thread.join();
    destroyer2.join();
    destroyed.store(true, std::memory_order_release);
    while (post_destroy_calls.load(std::memory_order_relaxed) < 40) {
      std::this_thread::yield();
    }
    stop_cancels.store(true, std::memory_order_release);
    for (auto &ct : cancel_threads)
      ct.join();
    REQUIRE(load_rc.load(std::memory_order_acquire) == -3);
  }
#endif
}

#if !defined(LINGER_WITH_LLAMA)
// P1-4, P2-6, P3-1, P3-2: End-to-end C-ABI integration proving generate_turn
// actually streams Flash-MoE/LES slabs, performs Engram lazy lookups, runs
// speculative decoding verification, parks real resident slabs, and reloads
// transparently with bit-identical output!
void test_capi_end_to_end_flash_moe_engram_spec_and_park(const fs::path &root) {
  const fs::path model = root / "e2e_moe.gguf";
  write_synthetic_moe_gguf(model, true, false);

  const fs::path pack_dir = root / "e2e_lfme_pack";
  linger::flash_moe::ExpertPackOptions popts{};
  popts.alignment = 16384;
  linger::flash_moe::ExpertPackSummary psum{};
  std::string perr;
  REQUIRE(linger::flash_moe::repack_gguf_experts_to_lfme(
      {model}, pack_dir, popts, psum, perr));

  LingerEngineConfig ecfg{};
  ecfg.struct_size = LINGER_INFER_ENGINE_CONFIG_MIN_SIZE;
  ecfg.abi_version = LINGER_INFER_ABI_VERSION;
  ecfg.flash_moe_ram_budget_mb = 64;
  LingerEngineHandle *h = nullptr;
  char cerr[256]{};
  REQUIRE(linger_infer_create(&ecfg, &h, cerr, sizeof(cerr)) == 0);

  LingerLoadModelParams lp{};
  lp.struct_size = LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE;
  lp.abi_version = LINGER_INFER_ABI_VERSION;
  lp.primary_path = model.c_str();
  lp.experts_dir = pack_dir.c_str();
  lp.engram_ple_path = model.c_str();
  lp.flash_moe_ram_budget_mb = 64;
  lp.use_mmap = 1;
  lp.speculative_mode = LINGER_SPECULATIVE_NGRAM;
  lp.adaptive_io_throttle = 1;
  lp.enable_les_prefetch = 1;
  lp.enable_io_uring_probe = 1;
  REQUIRE(linger_infer_load_model(h, &lp, nullptr, cerr, sizeof(cerr)) == 0);

  // Generate turn #1 with repeated prompt tokens so N-gram speculative matches
  std::string out1;
  HudCapture hud1;
  LingerGenerateCallbacks cb1{};
  cb1.struct_size = LINGER_INFER_CALLBACKS_MIN_SIZE;
  cb1.abi_version = LINGER_INFER_ABI_VERSION;
  cb1.on_text_chunk = collect_chunk;
  cb1.on_hud_sample = capture_hud;
  cb1.user_data = &out1;

  LingerGenerateRequest req{};
  req.struct_size = LINGER_INFER_GENERATE_REQUEST_MIN_SIZE;
  req.abi_version = LINGER_INFER_ABI_VERSION;
  req.formatted_prompt = "alpha beta gamma alpha beta gamma alpha beta";
  req.max_tokens = 12;

  LingerInferenceMetrics m1{};
  m1.struct_size = LINGER_INFER_METRICS_MIN_SIZE;
  m1.abi_version = LINGER_INFER_ABI_VERSION;
  cb1.on_hud_sample = nullptr;
  REQUIRE(linger_infer_generate_turn(h, &req, cb1, &m1, cerr, sizeof(cerr)) ==
          0);
  // P1-4: real Flash-MoE streaming occurred during generate_turn!
  REQUIRE(m1.resident_experts_mb > 0);
  REQUIRE(m1.flash_moe_cache_hit_rate > 0.0f);
  // P2-6: real host speculative decoding executed and produced > 0 accept rate!
  REQUIRE(m1.spec_accept_rate > 0.0f);

  // Verify HUD callback also receives real live non-zero v2 metrics
  LingerGenerateCallbacks hud_cb{};
  hud_cb.struct_size = LINGER_INFER_CALLBACKS_MIN_SIZE;
  hud_cb.abi_version = LINGER_INFER_ABI_VERSION;
  hud_cb.on_hud_sample = capture_hud;
  hud_cb.user_data = &hud1;
  REQUIRE(linger_infer_generate_turn(h, &req, hud_cb, &m1, cerr, sizeof(cerr)) ==
          0);
  REQUIRE(!hud1.samples.empty());
  REQUIRE(hud1.samples.back().resident_experts_mb > 0);
  REQUIRE(hud1.samples.back().flash_moe_cache_hit_rate > 0.0f);
  REQUIRE(hud1.samples.back().spec_accept_rate > 0.0f);

  // P3-1: negative trim level MUST fail and leave slabs resident!
  REQUIRE(linger_infer_trim_memory(h, -5) == -1);

  // P1-4: park_expert_memory_ex ACTUALLY evicts resident slabs & frees > 0 MB!
  LingerParkMemoryResult park{};
  park.struct_size = LINGER_INFER_PARK_MEMORY_RESULT_MIN_SIZE;
  park.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_park_expert_memory_ex(h, 64, &park, cerr, sizeof(cerr)) ==
          0);
  REQUIRE(park.evicted_slabs > 0);
  REQUIRE(park.freed_mb > 0);
  REQUIRE(park.remaining_resident_mb == 0);

  // Subsequent generate_turn transparently reloads evicted slabs from UFS and
  // produces bit-identical output!
  std::string out2;
  cb1.user_data = &out2;
  LingerInferenceMetrics m2{};
  m2.struct_size = LINGER_INFER_METRICS_MIN_SIZE;
  m2.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_generate_turn(h, &req, cb1, &m2, cerr, sizeof(cerr)) ==
          0);
  REQUIRE(out2 == out1);
  REQUIRE(m2.resident_experts_mb > 0);
  REQUIRE(m2.last_park_freed_mb > 0);

  // P3-2: trim_memory(80) with Engram-only (no Flash-MoE) still accounts Engram
  // evicted bytes into last_park_freed_mb!
  LingerLoadModelParams lp_eng = lp;
  lp_eng.experts_dir = nullptr;
  lp_eng.speculative_mode = LINGER_SPECULATIVE_NONE;
  REQUIRE(linger_infer_load_model(h, &lp_eng, nullptr, cerr, sizeof(cerr)) ==
          0);
  std::string out_none;
  cb1.user_data = &out_none;
  LingerInferenceMetrics m_none{};
  m_none.struct_size = LINGER_INFER_METRICS_MIN_SIZE;
  m_none.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_generate_turn(h, &req, cb1, &m_none, cerr,
                                     sizeof(cerr)) == 0);
  REQUIRE(out_none == out1);
  REQUIRE(m_none.spec_accept_rate == 0.0f);
  REQUIRE(linger_infer_trim_memory(h, 80) == 0);
  REQUIRE(linger_infer_generate_turn(h, &req, cb1, &m_none, cerr,
                                     sizeof(cerr)) == 0);
  REQUIRE(m_none.last_park_freed_mb > 0);

  linger_infer_destroy(h);
}
#endif

void test_lfme_packer_tamper_and_malformed_bounds(const fs::path &root) {
  const fs::path gguf_path = root / "synthetic_moe.gguf";
  write_synthetic_moe_gguf(gguf_path, true, true);

  for (uint32_t alignment :
       {linger::flash_moe::kLfmeAlign4K, linger::flash_moe::kLfmeAlign16K}) {
    const fs::path pack_dir =
        root / ("lfme_pack_" + std::to_string(alignment));
    linger::flash_moe::ExpertPackOptions opts{};
    opts.alignment = alignment;
    opts.layers_per_shard = 1;
    opts.verify_after_write = true;

    linger::flash_moe::ExpertPackSummary summary{};
    std::string err;
    REQUIRE(linger::flash_moe::repack_gguf_experts_to_lfme(
        {gguf_path}, pack_dir, opts, summary, err));
    REQUIRE(summary.n_layers == 2);
    REQUIRE(summary.n_experts_per_layer == 4);
    REQUIRE(summary.total_slots == 8);
    REQUIRE(summary.shard_count == 2);
    REQUIRE(summary.alignment == alignment);

    linger::flash_moe::LfmePackIndex idx;
    REQUIRE(idx.open(pack_dir, err, true));
    for (uint32_t l = 0; l < 2; ++l) {
      for (uint32_t e = 0; e < 4; ++e) {
        const auto *loc = idx.find_slot(l, e);
        REQUIRE(loc != nullptr);
        REQUIRE(loc->slot.file_offset % alignment == 0);
        REQUIRE(loc->slot.aligned_bytes % alignment == 0);
        REQUIRE(loc->slot.gate_bytes == 32 * 16 * 4);
        REQUIRE(loc->slot.up_bytes == 32 * 16 * 4);
        REQUIRE(loc->slot.down_bytes == 16 * 32 * 4);
      }
    }

    // Tamper 1 byte in shard payload -> MUST reject fail-closed!
    const fs::path shard0 = pack_dir / "experts_shard_000.lfme";
    {
      std::fstream f(shard0, std::ios::in | std::ios::out | std::ios::binary);
      REQUIRE(f.good());
      f.seekp(static_cast<std::streamoff>(alignment + 8));
      char b = 0;
      f.read(&b, 1);
      b ^= 0x55;
      f.seekp(static_cast<std::streamoff>(alignment + 8));
      f.write(&b, 1);
    }
    linger::flash_moe::LfmeManifest bad_manifest{};
    REQUIRE(!linger::flash_moe::load_and_verify_lfme_pack(pack_dir, bad_manifest,
                                                          err, true));
  }

  // P1-5: Unbounded manifest n_layers (200000000 & 4294967295) + n_experts_per_layer
  // (999999999) + path traversal MUST be rejected fail-closed with tiny memory!
  const fs::path huge_layers_dir = root / "lfme_huge_layers";
  fs::create_directories(huge_layers_dir);
  for (const char *bad_json : {
           "{\"format\":\"LFME\",\"version\":1,\"alignment\":16384,"
           "\"n_layers\":200000000,\"n_experts_per_layer\":4,\"shards\":[]}",
           "{\"format\":\"LFME\",\"version\":1,\"alignment\":16384,"
           "\"n_layers\":4294967295,\"n_experts_per_layer\":4,\"shards\":[]}",
           "{\"format\":\"LFME\",\"version\":1,\"alignment\":16384,"
           "\"n_layers\":2,\"n_experts_per_layer\":999999999,\"shards\":[]}",
           "{\"format\":\"LFME\",\"version\":1,\"alignment\":16384,"
           "\"n_layers\":1,\"n_experts_per_layer\":1,\"shards\":["
           "{\"file\":\"../escape.lfme\",\"size_bytes\":16384,"
           "\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}]}",
       }) {
    {
      std::ofstream m(huge_layers_dir / "experts_manifest.json",
                      std::ios::trunc);
      m << bad_json;
    }
    linger::flash_moe::LfmeManifest m_out{};
    std::string err;
    REQUIRE(!linger::flash_moe::load_and_verify_lfme_pack(huge_layers_dir,
                                                          m_out, err));
  }

  // P1-5: Manifest vs binary shard header dimension mismatch rejected!
  {
    const fs::path mismatch_dir = root / "lfme_dim_mismatch";
    linger::flash_moe::ExpertPackOptions opts{};
    opts.alignment = 16384;
    linger::flash_moe::ExpertPackSummary sum{};
    std::string err;
    REQUIRE(linger::flash_moe::repack_gguf_experts_to_lfme(
        {gguf_path}, mismatch_dir, opts, sum, err));
    // Patch manifest n_layers from 2 -> 99 without changing binary shard header
    std::ifstream in(mismatch_dir / "experts_manifest.json");
    std::string text((std::istreambuf_iterator<char>(in)), {});
    in.close();
    const auto pos = text.find("\"n_layers\": 2");
    REQUIRE(pos != std::string::npos);
    text.replace(pos, 13, "\"n_layers\": 99");
    std::ofstream out(mismatch_dir / "experts_manifest.json", std::ios::trunc);
    out << text;
    out.close();
    linger::flash_moe::LfmeManifest m_out{};
    REQUIRE(
        !linger::flash_moe::load_and_verify_lfme_pack(mismatch_dir, m_out, err));
  }

  // P2-7: Crafted GGUF with huge overflowing layer number in tensor name
  // (`blk.99999999999999999999999.ffn_gate_exps.weight`) returns clean false!
  {
    const fs::path bad_name_gguf = root / "overflow_tensor_name.gguf";
    std::vector<uint8_t> raw;
    raw.insert(raw.end(), {'G', 'G', 'U', 'F'});
    append_le32(raw, 3);
    append_le64(raw, 1);
    append_le64(raw, 1);
    append_gguf_str(raw, "general.alignment");
    append_le32(raw, 4);
    append_le32(raw, 32);
    append_gguf_str(raw, "blk.99999999999999999999999.ffn_gate_exps.weight");
    append_le32(raw, 3);
    append_le64(raw, 4);
    append_le64(raw, 4);
    append_le64(raw, 2);
    append_le32(raw, 0); // F32
    append_le64(raw, 0);
    while (raw.size() % 32 != 0)
      raw.push_back(0);
    raw.resize(raw.size() + 4 * 4 * 2 * 4, 0);
    std::ofstream f(bad_name_gguf, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(raw.data()),
            static_cast<std::streamsize>(raw.size()));
    f.close();

    linger::flash_moe::ExpertPackOptions opts{};
    linger::flash_moe::ExpertPackSummary sum{};
    std::string err;
    REQUIRE(!linger::flash_moe::repack_gguf_experts_to_lfme(
        {bad_name_gguf}, root / "bad_name_out", opts, sum, err));
  }
}

void test_block_io_o_direct_preadv_and_iouring(const fs::path &root) {
  const fs::path pack_dir = root / "io_test_pack";
  std::vector<linger::flash_moe::SyntheticExpertSlotInput> slots;
  for (uint32_t e = 0; e < 4; ++e) {
    linger::flash_moe::SyntheticExpertSlotInput s{};
    s.layer_id = 0;
    s.expert_id = e;
    s.gate.resize(16384, static_cast<uint8_t>(0x10 + e));
    s.up.resize(16384, static_cast<uint8_t>(0x20 + e));
    s.down.resize(16384, static_cast<uint8_t>(0x30 + e));
    slots.push_back(std::move(s));
  }
  linger::flash_moe::ExpertPackOptions opts{};
  opts.alignment = 16384;
  linger::flash_moe::ExpertPackSummary sum{};
  std::string err;
  REQUIRE(linger::flash_moe::write_lfme_pack_from_slots(
      pack_dir, 1, 4, 0, 64, 64, "io-fp", slots, opts, sum, err));

  linger::flash_moe::LfmePackIndex idx;
  REQUIRE(idx.open(pack_dir, err, true));
  const auto *loc = idx.find_slot(0, 2);
  REQUIRE(loc != nullptr);

  for (int mode = 0; mode < 3; ++mode) {
    linger::flash_moe::BlockIoConfig cfg{};
    cfg.alignment = 16384;
    cfg.enable_o_direct = (mode != 2);
    cfg.enable_io_uring_probe = (mode == 0);
    cfg.adaptive_throttle = true;

    linger::flash_moe::BlockIoEngine io(cfg);
    const int sh = io.open_shard(idx.manifest().shards[0].resolved_path, err);
    REQUIRE(sh >= 0);

    linger::flash_moe::AlignedMmapBuffer buf;
    REQUIRE(buf.allocate(static_cast<size_t>(loc->slot.aligned_bytes), 16384));
    auto fut = io.read_async(sh, loc->slot.file_offset, buf.data(),
                             static_cast<size_t>(loc->slot.aligned_bytes),
                             linger::flash_moe::IoPriority::Demand);
    REQUIRE(fut.get());
    REQUIRE(buf.data()[0] == 0x12);
    REQUIRE(buf.data()[16384] == 0x22);
    REQUIRE(buf.data()[32768] == 0x32);

    const auto st = io.stats();
    REQUIRE(st.read_ops >= 1);
    REQUIRE(st.bytes_read >= loc->slot.aligned_bytes);
    const std::string bname =
        linger::flash_moe::io_backend_name(st.active_backend);
    REQUIRE(bname == "io_uring" || bname == "o_direct_preadv" ||
            bname == "buffered_preadv");

    io.set_pressure_level(0);
    REQUIRE(io.max_prefetch_inflight() == 4);
    io.set_pressure_level(1);
    REQUIRE(io.max_prefetch_inflight() == 2);
    io.set_pressure_level(2);
    REQUIRE(io.max_prefetch_inflight() == 1);
    io.set_pressure_level(3);
    REQUIRE(io.max_prefetch_inflight() == 0);
    REQUIRE(!io.allow_prefetch_enqueue());
  }
}

void test_les_strict_lossless_and_p13_async_teardown(const fs::path &root) {
  const fs::path pack_dir = root / "les_parity_pack";
  constexpr uint32_t kLayers = 4;
  constexpr uint32_t kExperts = 8;
  constexpr size_t kOutDim = 32;
  constexpr size_t kSlotFloats = 4096;

  std::vector<linger::flash_moe::SyntheticExpertSlotInput> slots;
  for (uint32_t l = 0; l < kLayers; ++l) {
    for (uint32_t e = 0; e < kExperts; ++e) {
      linger::flash_moe::SyntheticExpertSlotInput s{};
      s.layer_id = l;
      s.expert_id = e;
      s.gate.resize(kSlotFloats * sizeof(float));
      for (size_t i = 0; i < kSlotFloats; ++i) {
        const float val =
            std::sin(static_cast<float>(l * 31 + e * 13 + i) * 0.03f);
        std::memcpy(s.gate.data() + i * sizeof(float), &val, sizeof(float));
      }
      slots.push_back(std::move(s));
    }
  }

  linger::flash_moe::ExpertPackOptions opts{};
  opts.alignment = 16384;
  opts.layers_per_shard = 2;
  linger::flash_moe::ExpertPackSummary sum{};
  std::string err;
  REQUIRE(linger::flash_moe::write_lfme_pack_from_slots(
      pack_dir, kLayers, kExperts, 0, 64, 64, "les-fp", slots, opts, sum, err));

  const std::vector<std::vector<uint32_t>> routes = {
      {1, 5, 2, 7}, {3, 0, 6, 4}, {7, 2, 1, 5}, {4, 6, 0, 3}};
  const std::vector<float> weights = {0.41f, 0.27f, 0.19f, 0.13f};

  std::vector<std::vector<float>> golden(kLayers);
  for (uint32_t l = 0; l < kLayers; ++l) {
    golden[l].assign(kOutDim, 0.0f);
    for (size_t idx = 0; idx < routes[l].size(); ++idx) {
      const uint32_t e = routes[l][idx];
      const auto &src = slots[l * kExperts + e];
      std::vector<float> partial(kOutDim, 0.0f);
      deterministic_expert_compute(l, e, src.gate.data(), src.gate.size(),
                                   partial);
      for (size_t j = 0; j < kOutDim; ++j)
        golden[l][j] += weights[idx] * partial[j];
    }
  }

  linger::flash_moe::FlashMoeRuntime rt;
  linger::flash_moe::FlashMoeRuntimeConfig rt_cfg{};
  rt_cfg.ram_budget_mb = 8;
  rt_cfg.enable_les_prefetch = true;
  REQUIRE(rt.open(pack_dir, rt_cfg, err));

  // Scenario 1: 0% hit + mispredicted hint
  rt.park_memory(0);
  rt.scheduler()->reset_metrics();
  for (uint32_t l = 0; l < kLayers; ++l) {
    std::vector<float> out;
    std::vector<float> wrong_hint(kExperts, -1.0f);
    wrong_hint[0] = 5.0f;
    REQUIRE(rt.scheduler()->execute_layer_lossless(
        l, routes[l], weights, kOutDim, deterministic_expert_compute, out,
        &wrong_hint, &err));
    REQUIRE(std::memcmp(out.data(), golden[l].data(), kOutDim * sizeof(float)) ==
            0);
  }
  const auto m_cold = rt.les_metrics();
  REQUIRE(m_cold.total_routed_experts == kLayers * 4);
  REQUIRE(std::isfinite(m_cold.io_stall_ms) && m_cold.io_stall_ms >= 0.0);

  // Scenario 2: 100% hit
  rt.scheduler()->reset_metrics();
  for (uint32_t l = 0; l < kLayers; ++l) {
    std::vector<float> out;
    REQUIRE(rt.scheduler()->execute_layer_lossless(
        l, routes[l], weights, kOutDim, deterministic_expert_compute, out,
        nullptr, &err));
    REQUIRE(std::memcmp(out.data(), golden[l].data(), kOutDim * sizeof(float)) ==
            0);
  }
  REQUIRE(rt.les_metrics().cache_hit_rate == 1.0f);

  // Scenario 3: 50% hit
  rt.park_memory(0);
  REQUIRE(rt.cache()->resident_slab_count() == 0);
  {
    std::vector<float> dummy;
    REQUIRE(rt.scheduler()->execute_layer_lossless(
        0, {routes[0][0], routes[0][2]}, {0.5f, 0.5f}, kOutDim,
        deterministic_expert_compute, dummy, nullptr, &err));
  }
  rt.scheduler()->reset_metrics();
  std::vector<float> partial_out;
  REQUIRE(rt.scheduler()->execute_layer_lossless(
      0, routes[0], weights, kOutDim, deterministic_expert_compute, partial_out,
      nullptr, &err));
  REQUIRE(std::memcmp(partial_out.data(), golden[0].data(),
                      kOutDim * sizeof(float)) == 0);
  const auto m_partial = rt.les_metrics();
  REQUIRE(m_partial.resident_hits == 2);
  REQUIRE(std::fabs(m_partial.cache_hit_rate - 0.5f) < 1e-6f);

  // P1-1 regression test: prefetch_layer immediately followed by park_memory(0)
  // across 20 iterations MUST synchronously cancel/drain all in-flight LES
  // prefetches and reclaim 100% of slabs with zero deferred_pinned_slabs!
  for (int iter = 0; iter < 20; ++iter) {
    rt.scheduler()->prefetch_layer(0, {0, 1, 2, 3});
    const auto pstat = rt.park_memory(0);
    REQUIRE(pstat.remaining_resident_bytes == 0);
    REQUIRE(pstat.remaining_resident_mb == 0);
    REQUIRE(rt.cache()->resident_slab_count() == 0);
    REQUIRE(rt.cache()->resident_bytes() == 0);
    REQUIRE(pstat.deferred_pinned_slabs == 0);
  }

  // R4 P2-1 regression test A: two threads simultaneously calling park_memory(0)
  // right after scheduler prefetch_layer across 30 iterations -> BOTH threads
  // MUST observe remaining_resident_bytes == 0 and deferred_pinned_slabs == 0!
  for (int iter = 0; iter < 30; ++iter) {
    rt.scheduler()->prefetch_layer(0, {0, 1, 2, 3});
    rt.scheduler()->prefetch_layer(1, {0, 1, 2, 3});
    std::mutex bmu;
    std::condition_variable bcv;
    int ready = 0;
    bool go = false;
    linger::flash_moe::ParkMemoryStats p1{}, p2{};
    auto run_park = [&](linger::flash_moe::ParkMemoryStats &out_stat) {
      {
        std::unique_lock lock(bmu);
        ++ready;
        bcv.notify_all();
        bcv.wait(lock, [&] { return go; });
      }
      out_stat = rt.park_memory(0);
    };
    std::thread t1(run_park, std::ref(p1));
    std::thread t2(run_park, std::ref(p2));
    {
      std::unique_lock lock(bmu);
      bcv.wait(lock, [&] { return ready == 2; });
      go = true;
    }
    bcv.notify_all();
    t1.join();
    t2.join();
    REQUIRE(p1.remaining_resident_bytes == 0);
    REQUIRE(p1.remaining_resident_mb == 0);
    REQUIRE(p1.deferred_pinned_slabs == 0);
    REQUIRE(p2.remaining_resident_bytes == 0);
    REQUIRE(p2.remaining_resident_mb == 0);
    REQUIRE(p2.deferred_pinned_slabs == 0);
    REQUIRE(rt.cache()->resident_slab_count() == 0);
    REQUIRE(rt.cache()->resident_bytes() == 0);
  }

  // R4 P2-1 regression test B: 96 queued async Prefetch jobs followed by two
  // concurrent park_memory(0) callers across 10 iterations -> BOTH callers
  // MUST wait for ALL cancelled + worker prefetch completions and observe zero
  // residual/deferred slabs!
  {
    const auto *slot0 = rt.pack().find_slot(0, 0);
    REQUIRE(slot0 != nullptr);
    for (int iter = 0; iter < 10; ++iter) {
      for (uint32_t j = 0; j < 96; ++j) {
        auto acq = rt.cache()->acquire_or_reserve(
            linger::flash_moe::ExpertKey{100u, j}, slot0->slot.payload_bytes,
            slot0->slot.aligned_bytes);
        REQUIRE(acq.needs_load && acq.pin);
        auto held_pin =
            std::make_shared<linger::flash_moe::PinGuard>(std::move(acq.pin));
        linger::flash_moe::ExpertSlab *raw_slab = held_pin->get();
        rt.io()->read_async(
            0, slot0->slot.file_offset, raw_slab->buffer.data(),
            static_cast<size_t>(slot0->slot.aligned_bytes),
            linger::flash_moe::IoPriority::Prefetch,
            [raw_slab, held_pin = std::move(held_pin)](bool ok) {
              if (ok) {
                raw_slab->mark_ready();
              } else {
                raw_slab->mark_failed();
                raw_slab->park_deferred.store(true, std::memory_order_seq_cst);
              }
              held_pin->reset();
            });
      }
      std::mutex bmu;
      std::condition_variable bcv;
      int ready = 0;
      bool go = false;
      linger::flash_moe::ParkMemoryStats p1{}, p2{};
      auto run_park = [&](linger::flash_moe::ParkMemoryStats &out_stat,
                          bool use_trim) {
        {
          std::unique_lock lock(bmu);
          ++ready;
          bcv.notify_all();
          bcv.wait(lock, [&] { return go; });
        }
        out_stat = use_trim ? rt.handle_android_trim(15) : rt.park_memory(0);
      };
      std::thread t1(run_park, std::ref(p1), false);
      std::thread t2(run_park, std::ref(p2), (iter % 2) == 1);
      {
        std::unique_lock lock(bmu);
        bcv.wait(lock, [&] { return ready == 2; });
        go = true;
      }
      bcv.notify_all();
      t1.join();
      t2.join();
      REQUIRE(p1.remaining_resident_bytes == 0);
      REQUIRE(p1.remaining_resident_mb == 0);
      REQUIRE(p1.deferred_pinned_slabs == 0);
      REQUIRE(p2.remaining_resident_bytes == 0);
      REQUIRE(p2.remaining_resident_mb == 0);
      REQUIRE(p2.deferred_pinned_slabs == 0);
      REQUIRE(rt.cache()->resident_slab_count() == 0);
      REQUIRE(rt.cache()->resident_bytes() == 0);
    }
    rt.io()->set_pressure_level(0);
  }

  // P1-3 regression test: enqueue async LES prefetches and immediately destroy
  // FlashMoeRuntime across 30 rapid cycles under ASAN+UBSAN (0 UAF/crash/leak).
  for (int cycle = 0; cycle < 30; ++cycle) {
    linger::flash_moe::FlashMoeRuntime fast_rt;
    linger::flash_moe::FlashMoeRuntimeConfig cfg{};
    cfg.ram_budget_mb = 4;
    cfg.enable_les_prefetch = true;
    cfg.verify_payload_sha256 = false;
    REQUIRE(fast_rt.open(pack_dir, cfg, err));
    fast_rt.scheduler()->prefetch_layer(0, {0, 1, 2, 3, 4, 5, 6, 7});
    fast_rt.scheduler()->prefetch_layer(1, {0, 1, 2, 3, 4, 5, 6, 7});
    fast_rt.scheduler()->prefetch_layer(2, {0, 1, 2, 3});
    // Immediate close/destroy while prefetches are actively queued & in-flight!
    fast_rt.close();
  }
}

void test_elastic_cache_budget_p22_race_and_multithreaded_stress(
    const fs::path &root) {
  // 1. Budget enforcement + LFU/LRU eviction
  {
    linger::flash_moe::ElasticCacheConfig cfg{};
    cfg.ram_budget_bytes = 4ull * 1024ull * 1024ull;
    cfg.n_layers = 2;
    cfg.page_alignment = 16384;
    linger::flash_moe::ElasticExpertCache cache(cfg);

    constexpr uint64_t kSlabSz = 1024ull * 1024ull;
    for (uint32_t e = 0; e < 4; ++e) {
      auto acq = cache.acquire_or_reserve({0, e}, kSlabSz, kSlabSz);
      REQUIRE(acq.needs_load && acq.pin);
      acq.pin->mark_ready();
    }
    REQUIRE(cache.resident_bytes() == 4 * kSlabSz);

    for (int r = 0; r < 10; ++r) {
      auto p = cache.try_pin_ready({0, 0});
      REQUIRE(static_cast<bool>(p));
    }

    for (uint32_t e = 4; e < 7; ++e) {
      auto acq = cache.acquire_or_reserve({0, e}, kSlabSz, kSlabSz);
      REQUIRE(acq.needs_load && acq.pin);
      acq.pin->mark_ready();
    }
    REQUIRE(cache.resident_bytes() <= cfg.ram_budget_bytes);
    REQUIRE(static_cast<bool>(cache.try_pin_ready({0, 0})));

    const auto t5 = cache.handle_android_trim(5);
    REQUIRE(t5.evicted_slabs >= 1);
    const auto t15 = cache.handle_android_trim(15);
    REQUIRE(cache.resident_bytes() == 0);
    REQUIRE(t15.remaining_resident_mb == 0);
  }

  // 2. P2-2 regression test: tight Dekker race between PinGuard::reset() and
  //    park_memory() deferred marking -> ZERO leaked resident slabs!
  {
    linger::flash_moe::ElasticCacheConfig cfg{};
    cfg.ram_budget_bytes = 32ull * 1024ull * 1024ull;
    cfg.n_layers = 1;
    cfg.page_alignment = 16384;
    linger::flash_moe::ElasticExpertCache cache(cfg);

    for (int iter = 0; iter < 150; ++iter) {
      std::vector<linger::flash_moe::PinGuard> pins;
      for (uint32_t e = 0; e < 8; ++e) {
        auto acq = cache.acquire_or_reserve({0, e}, 16384, 16384);
        REQUIRE(acq.pin);
        if (acq.needs_load)
          acq.pin->mark_ready();
        pins.push_back(std::move(acq.pin));
      }
      std::atomic<bool> go{false};
      std::thread parker([&] {
        while (!go.load(std::memory_order_acquire)) {
        }
        cache.park_memory(0);
      });
      go.store(true, std::memory_order_release);
      pins.clear(); // Races directly against park_memory(0)
      parker.join();
      // Every slab was either evicted immediately or reclaimed on pin release!
      REQUIRE(cache.resident_slab_count() == 0);
      REQUIRE(cache.resident_bytes() == 0);
    }
  }

  // 3. 64 MiB millisecond park latency test
  {
    linger::flash_moe::ElasticCacheConfig cfg{};
    cfg.ram_budget_bytes = 128ull * 1024ull * 1024ull;
    cfg.n_layers = 4;
    cfg.page_alignment = 16384;
    linger::flash_moe::ElasticExpertCache cache(cfg);

    constexpr uint64_t kSlabSz = 2ull * 1024ull * 1024ull;
    for (uint32_t i = 0; i < 32; ++i) {
      auto acq = cache.acquire_or_reserve({i / 8, i % 8}, kSlabSz, kSlabSz);
      REQUIRE(acq.needs_load && acq.pin);
      for (size_t off = 0; off < kSlabSz; off += 4096) {
        acq.pin->buffer.data()[off] = static_cast<uint8_t>(i);
      }
      acq.pin->mark_ready();
    }
    REQUIRE(cache.resident_mb() == 64);
    const auto park = cache.park_memory(64);
    REQUIRE(park.freed_mb == 64);
    REQUIRE(park.remaining_resident_mb == 0);
    REQUIRE(park.evicted_slabs == 32);
    REQUIRE(park.elapsed_ms < 250);
  }

  // 4. Multi-threaded compute + concurrent park stress test (exercises P3-3
  //    atomic ExpertSlab::state under contention too).
  {
    const fs::path pack_dir = root / "stress_pack";
    constexpr uint32_t kLayers = 2;
    constexpr uint32_t kExperts = 8;
    constexpr size_t kOutDim = 16;
    std::vector<linger::flash_moe::SyntheticExpertSlotInput> slots;
    for (uint32_t l = 0; l < kLayers; ++l) {
      for (uint32_t e = 0; e < kExperts; ++e) {
        linger::flash_moe::SyntheticExpertSlotInput s{};
        s.layer_id = l;
        s.expert_id = e;
        s.gate.resize(16384);
        for (size_t i = 0; i < 4096; ++i) {
          float v = static_cast<float>((l + 1) * 100 + e) * 0.01f +
                    static_cast<float>(i % 17) * 0.001f;
          std::memcpy(s.gate.data() + i * 4, &v, 4);
        }
        slots.push_back(std::move(s));
      }
    }
    linger::flash_moe::ExpertPackOptions opts{};
    opts.alignment = 16384;
    linger::flash_moe::ExpertPackSummary sum{};
    std::string err;
    REQUIRE(linger::flash_moe::write_lfme_pack_from_slots(
        pack_dir, kLayers, kExperts, 0, 64, 64, "stress-fp", slots, opts, sum,
        err));

    const std::vector<uint32_t> route = {0, 3, 5, 7};
    const std::vector<float> weights = {0.4f, 0.3f, 0.2f, 0.1f};
    std::vector<float> golden(kOutDim, 0.0f);
    for (size_t idx = 0; idx < route.size(); ++idx) {
      std::vector<float> part(kOutDim, 0.0f);
      const auto &src = slots[route[idx]];
      deterministic_expert_compute(0, route[idx], src.gate.data(),
                                   src.gate.size(), part);
      for (size_t j = 0; j < kOutDim; ++j)
        golden[j] += weights[idx] * part[j];
    }

    linger::flash_moe::FlashMoeRuntime rt;
    linger::flash_moe::FlashMoeRuntimeConfig cfg{};
    cfg.ram_budget_mb = 2;
    cfg.enable_les_prefetch = true;
    REQUIRE(rt.open(pack_dir, cfg, err));

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> parity_failures{0};
    std::atomic<uint64_t> total_parks{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t] {
        for (int iter = 0; iter < 60; ++iter) {
          std::vector<float> out;
          std::string lerr;
          const bool ok = rt.scheduler()->execute_layer_lossless(
              0, route, weights, kOutDim, deterministic_expert_compute, out,
              nullptr, &lerr);
          if (!ok || std::memcmp(out.data(), golden.data(),
                                 kOutDim * sizeof(float)) != 0) {
            parity_failures.fetch_add(1);
          }
          std::vector<float> out1;
          rt.scheduler()->execute_layer_lossless(
              1, {(static_cast<uint32_t>(t + iter)) % kExperts,
                  (static_cast<uint32_t>(t + iter + 3)) % kExperts},
              {0.5f, 0.5f}, kOutDim, deterministic_expert_compute, out1,
              nullptr, &lerr);
        }
      });
    }

    std::thread parker([&] {
      while (!stop.load()) {
        rt.park_memory(1);
        rt.handle_android_trim(15);
        total_parks.fetch_add(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });

    for (auto &w : workers)
      w.join();
    stop.store(true);
    parker.join();

    REQUIRE(parity_failures.load() == 0);
    REQUIRE(total_parks.load() > 0);
  }
}

void test_engram_ple_and_p11_p12_p34_overflows(const fs::path &root) {
  // 1. Valid LENGRAM1 F32 table with bounded residency eviction
  const fs::path table_path = root / "qwen4_engram.ple";
  constexpr uint64_t kRows = 256;
  constexpr uint32_t kDim = 256;
  std::vector<uint8_t> raw(kRows * kDim * sizeof(float));
  for (uint64_t r = 0; r < kRows; ++r) {
    for (uint32_t c = 0; c < kDim; ++c) {
      const float val =
          static_cast<float>(r) * 0.5f + static_cast<float>(c) * 0.01f;
      std::memcpy(raw.data() + (r * kDim + c) * sizeof(float), &val,
                  sizeof(float));
    }
  }
  std::string err;
  REQUIRE(linger::engram::EngramOffloadStore::write_standalone_table(
      table_path, kRows, kDim, 0, raw.data(), raw.size(), err));

  for (bool use_mmap : {true, false}) {
    linger::engram::EngramOffloadStore store;
    const uint64_t cap = 16ull * 1024ull;
    REQUIRE(store.open(table_path, cap, use_mmap, err));
    for (uint64_t r = 0; r < kRows; r += 4) {
      std::vector<float> row;
      REQUIRE(store.lookup_row(r, row, &err));
      REQUIRE(row.size() == kDim);
      REQUIRE(std::fabs(row[0] - static_cast<float>(r) * 0.5f) < 1e-5f);
      REQUIRE(std::fabs(row[7] - (static_cast<float>(r) * 0.5f + 0.07f)) <
              1e-5f);
    }
    const auto st = store.stats();
    REQUIRE(st.resident_bytes <= st.max_resident_bytes);
    REQUIRE(st.page_evictions > 0);

    const uint32_t toks[3] = {101, 202, 303};
    std::vector<float> ng1, ng2;
    REQUIRE(store.lookup_ngram(toks, 3, 2, ng1, &err));
    REQUIRE(store.lookup_ngram(toks, 3, 2, ng2, &err));
    REQUIRE(ng1 == ng2);

    // P3-4: null/empty tokens rejected safely without crash!
    std::vector<float> bad_ng;
    REQUIRE(!store.lookup_ngram(nullptr, 3, 0, bad_ng, &err));
    REQUIRE(!store.lookup_ngram(toks, 0, 0, bad_ng, &err));

    store.evict_all_resident();
    REQUIRE(store.stats().resident_bytes == 0);
  }

  // 2. P1-1 regression test: crafted 82-byte LENGRAM1 file with n_rows =
  //    0x8000000000000001 (Q4_0, row_dim=32 -> row_bytes=18 -> 18 * n_rows
  //    wraps modulo 2^64 to 18!). MUST fail-closed at open()!
  {
    const fs::path crafted_ple = root / "p11_overflow.ple";
    std::vector<uint8_t> buf(82, 0);
    std::memcpy(buf.data(), "LENGRAM1", 8);
    auto put32 = [&](size_t off, uint32_t v) {
      for (int i = 0; i < 4; ++i)
        buf[off + i] = static_cast<uint8_t>(v >> (8 * i));
    };
    auto put64 = [&](size_t off, uint64_t v) {
      for (int i = 0; i < 8; ++i)
        buf[off + i] = static_cast<uint8_t>(v >> (8 * i));
    };
    put32(8, 1);                      // version
    put32(12, 2);                     // Q4_0 (block_elems=32, block_bytes=18)
    put32(16, 32);                    // row_dim
    put64(24, 0x8000000000000001ull); // overflows row_bytes * n_rows -> 18!
    put64(32, 64);                    // table_offset
    std::ofstream f(crafted_ple, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    f.close();

    linger::engram::EngramOffloadStore store;
    REQUIRE(!store.open(crafted_ple, 16384, true, err));
    REQUIRE(!store.open(crafted_ple, 16384, false, err));
  }

  // 3. P1-2 regression test: crafted 112-byte GGUF with Q8_0
  //    ne[0] = 17361641481138401536 (wraps (ne[0]/32)*34 to 16 bytes!).
  //    MUST fail-closed in BOTH parse_gguf_file AND EngramOffloadStore::open!
  {
    const fs::path crafted_gguf = root / "p12_gguf_overflow.gguf";
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_le32(buf, 3);
    append_le64(buf, 1);
    append_le64(buf, 0);
    append_gguf_str(buf, "per_layer_token_embd.weight");
    append_le32(buf, 2);
    append_le64(buf, 17361641481138401536ull);
    append_le64(buf, 1);
    append_le32(buf, 8); // Q8_0
    append_le64(buf, 0);
    while (buf.size() < 112)
      buf.push_back(0);
    std::ofstream f(crafted_gguf, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    f.close();

    linger::flash_moe::GgufFileInfo info{};
    REQUIRE(!linger::flash_moe::parse_gguf_file(crafted_gguf, info, err));
    REQUIRE(err.find("invalid tensor dimensions or byte-size overflow") !=
            std::string::npos);
    REQUIRE(err.find("unsupported ggml_type") == std::string::npos);
    linger::engram::EngramOffloadStore store;
    REQUIRE(!store.open(crafted_gguf, 16384, true, err));
  }

  // 3b. P3-1 regression test: genuinely unsupported ggml_type still reports
  //     "unsupported ggml_type=..." accurately.
  {
    const fs::path bad_type_gguf = root / "p31_unsupported_ggml_type.gguf";
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_le32(buf, 3);
    append_le64(buf, 1);
    append_le64(buf, 0);
    append_gguf_str(buf, "bad.weight");
    append_le32(buf, 2);
    append_le64(buf, 32);
    append_le64(buf, 1);
    append_le32(buf, 999); // unsupported ggml_type
    append_le64(buf, 0);
    while (buf.size() < 112)
      buf.push_back(0);
    std::ofstream f(bad_type_gguf, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    f.close();

    linger::flash_moe::GgufFileInfo info{};
    REQUIRE(!linger::flash_moe::parse_gguf_file(bad_type_gguf, info, err));
    REQUIRE(err.find("unsupported ggml_type=999") != std::string::npos);
  }

  // 4. P3-4 regression test: unsupported ggml_type (e.g. Q4_K=12 or I8=24)
  //    MUST be rejected fail-closed at open()!
  {
    const fs::path unsup_ple = root / "p34_unsupported_type.ple";
    std::vector<uint8_t> buf(64 + 144, 0);
    std::memcpy(buf.data(), "LENGRAM1", 8);
    buf[8] = 1;    // version = 1
    buf[12] = 12;  // Q4_K (unsupported by Engram CPU dequant)
    buf[16] = 0;
    buf[17] = 1;   // row_dim = 256
    buf[24] = 1;   // n_rows = 1
    buf[32] = 64;  // table_offset = 64
    std::ofstream f(unsup_ple, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    f.close();

    linger::engram::EngramOffloadStore store;
    REQUIRE(!store.open(unsup_ple, 16384, true, err));
  }

  // 5. Valid GGUF-backed per_layer_token_embd.weight lazy lookup
  const fs::path gguf_ple = root / "qwen4_ple.gguf";
  write_synthetic_moe_gguf(gguf_ple, true, false);
  linger::engram::EngramOffloadStore gguf_store;
  REQUIRE(gguf_store.open(gguf_ple, 16384, true, err));
  const auto gs = gguf_store.stats();
  REQUIRE(gs.is_gguf_backing);
  REQUIRE(gs.row_dim == 64);
  REQUIRE(gs.n_rows == 128);
  std::vector<float> row0;
  REQUIRE(gguf_store.lookup_row(0, row0, &err));
  REQUIRE(std::fabs(row0[0] - 0.25f) < 1e-5f);
}

void write_synthetic_iq4nl_split_ggufs(const fs::path &dir,
                                       uint32_t row_dim, uint64_t n_rows,
                                       const std::vector<uint8_t> &iq4_bytes,
                                       fs::path &split1_out,
                                       fs::path &split2_out) {
  fs::create_directories(dir);
  split1_out = dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
  split2_out = dir / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";

  // Split-1: core layer tensor only (no per_layer_token_embd.weight)
  {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_le32(out, 3);
    append_le64(out, 1);
    append_le64(out, 1);
    append_gguf_str(out, "general.alignment");
    append_le32(out, 4);
    append_le32(out, 32);
    append_gguf_str(out, "blk.0.attn_norm.weight");
    append_le32(out, 1);
    append_le64(out, 32);
    append_le32(out, 0);  // F32
    append_le64(out, 0);
    while (out.size() % 32 != 0)
      out.push_back(0);
    out.resize(out.size() + 32 * 4, 0);
    std::ofstream f(split1_out, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char *>(out.data()),
            static_cast<std::streamsize>(out.size()));
    REQUIRE(f.good());
  }

  // Split-2: Unsloth Qwen4-35B-A3B `per_layer_token_embd.weight` with
  // ggml_type=20 (IQ4_NL), preceded by a small odd-sized tensor to verify
  // non-trivial offset + multi-block row strides.
  {
    constexpr uint64_t kAlign = 32;
    const uint64_t prefix_bytes = 32 * 4;
    const uint64_t iq4_rel_offset = prefix_bytes;
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_le32(out, 3);
    append_le64(out, 2);
    append_le64(out, 1);
    append_gguf_str(out, "general.alignment");
    append_le32(out, 4);
    append_le32(out, static_cast<uint32_t>(kAlign));

    append_gguf_str(out, "output_norm.weight");
    append_le32(out, 1);
    append_le64(out, 32);
    append_le32(out, 0);  // F32
    append_le64(out, 0);

    append_gguf_str(out, "per_layer_token_embd.weight");
    append_le32(out, 2);
    append_le64(out, row_dim);
    append_le64(out, n_rows);
    append_le32(out, linger::engram::kGgmlTypeIq4Nl);  // ggml_type=20
    append_le64(out, iq4_rel_offset);

    while (out.size() % kAlign != 0)
      out.push_back(0);
    const size_t data_start = out.size();
    out.resize(data_start + iq4_rel_offset + iq4_bytes.size(), 0);
    std::memcpy(out.data() + data_start + iq4_rel_offset, iq4_bytes.data(),
                iq4_bytes.size());
    std::ofstream f(split2_out, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f.write(reinterpret_cast<const char *>(out.data()),
            static_cast<std::streamsize>(out.size()));
    REQUIRE(f.good());
  }
}

void test_engram_iq4_nl_and_stress(const fs::path &root) {
  using namespace linger::engram;

  // 1. Verify exact 16-entry kvalues_iq4nl LUT + FP16 scale edge cases
  //    (positive, negative, +0.0, -0.0, subnormals, max finite) + unaligned
  //    pointers (UBSAN clean).
  const std::vector<uint16_t> edge_scales = {
      0x3c00,  // +1.0
      0xbc00,  // -1.0
      0x3800,  // +0.5
      0xb400,  // -0.25
      0x4280,  // +3.25
      0x0000,  // +0.0
      0x8000,  // -0.0
      0x0001,  // smallest +subnormal (2^-24)
      0x03ff,  // largest +subnormal (1023 * 2^-24)
      0x8001,  // smallest -subnormal
      0x83ff,  // largest -subnormal
      0x7bff,  // +65504.0 (max finite fp16)
      0xfbff,  // -65504.0 (min finite fp16)
      0x3555,  // ~0.333251953
      0xb99a,  // ~-0.600097656
      0x2c00,  // +0.0625
  };

  auto ref_fp16_to_f32 = [](uint16_t h) -> float {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    if (exp == 0) {
      if (frac == 0) {
        float z = 0.0f;
        std::memcpy(&z, &sign, sizeof(z));
        return z;
      }
      const float v = std::ldexp(static_cast<float>(frac), -24);
      return sign ? -v : v;
    }
    const uint32_t bits = sign | ((exp + 112u) << 23) | (frac << 13);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
  };

  // Build 16 blocks (= 512 elements) testing EVERY scale and EVERY low/high
  // nibble value 0..15.
  const uint32_t n_blocks = static_cast<uint32_t>(edge_scales.size());
  const uint32_t test_dim = n_blocks * kQk4Nl;
  std::vector<uint8_t> blocks(n_blocks * kBlockIq4NlBytes, 0);
  for (uint32_t b = 0; b < n_blocks; ++b) {
    uint8_t *blk = blocks.data() + b * kBlockIq4NlBytes;
    const uint16_t sc = edge_scales[b];
    blk[0] = static_cast<uint8_t>(sc & 0xffu);
    blk[1] = static_cast<uint8_t>((sc >> 8) & 0xffu);
    for (uint32_t j = 0; j < 16u; ++j) {
      const uint8_t lo = static_cast<uint8_t>((j + b) & 0x0fu);
      const uint8_t hi = static_cast<uint8_t>((15u - j + b) & 0x0fu);
      blk[2u + j] = static_cast<uint8_t>((hi << 4) | lo);
    }
  }

  std::vector<float> got;
  REQUIRE(dequantize_engram_row(kGgmlTypeIq4Nl, blocks.data(), blocks.size(),
                                test_dim, got));
  REQUIRE(got.size() == test_dim);

  // Verify bit-exact match against independent reference formula
  for (uint32_t b = 0; b < n_blocks; ++b) {
    const float d = ref_fp16_to_f32(edge_scales[b]);
    for (uint32_t j = 0; j < 16u; ++j) {
      const uint8_t lo = static_cast<uint8_t>((j + b) & 0x0fu);
      const uint8_t hi = static_cast<uint8_t>((15u - j + b) & 0x0fu);
      const float exp_lo = d * static_cast<float>(kValuesIq4Nl[lo]);
      const float exp_hi = d * static_cast<float>(kValuesIq4Nl[hi]);
      REQUIRE(std::memcmp(&got[b * 32u + j], &exp_lo, sizeof(float)) == 0);
      REQUIRE(std::memcmp(&got[b * 32u + j + 16u], &exp_hi, sizeof(float)) ==
              0);
    }
  }

  // Unaligned buffer offsets (+1, +3, +7 bytes) -> bit-identical & UBSAN clean!
  for (size_t shift : {1u, 3u, 7u}) {
    std::vector<uint8_t> shifted(shift + blocks.size(), 0xCC);
    std::memcpy(shifted.data() + shift, blocks.data(), blocks.size());
    std::vector<float> unaligned_out;
    REQUIRE(dequantize_engram_row(kGgmlTypeIq4Nl, shifted.data() + shift,
                                  blocks.size(), test_dim, unaligned_out));
    REQUIRE(std::memcmp(unaligned_out.data(), got.data(),
                        test_dim * sizeof(float)) == 0);
  }

#if defined(LINGER_WITH_LLAMA)
  // Bit-exact verification against llama.cpp's OWN dequantize_row_iq4_nl!
  {
    const auto *traits = ggml_get_type_traits(GGML_TYPE_IQ4_NL);
    REQUIRE(traits != nullptr && traits->to_float != nullptr);
    REQUIRE(traits->blck_size == static_cast<int64_t>(kQk4Nl));
    REQUIRE(traits->type_size == kBlockIq4NlBytes);

    std::vector<float> llama_out(test_dim, 0.0f);
    traits->to_float(blocks.data(), llama_out.data(),
                     static_cast<int64_t>(test_dim));
    REQUIRE(std::memcmp(got.data(), llama_out.data(),
                        test_dim * sizeof(float)) == 0);

    // Also test Qwen4-sized 2048-dim multi-block row (64 blocks = 1152 bytes)
    constexpr uint32_t kQwenDim = 2048;
    std::vector<uint8_t> big_row((kQwenDim / kQk4Nl) * kBlockIq4NlBytes);
    for (uint32_t b = 0; b < kQwenDim / kQk4Nl; ++b) {
      const uint16_t sc = edge_scales[b % edge_scales.size()];
      big_row[b * kBlockIq4NlBytes + 0] = static_cast<uint8_t>(sc & 0xffu);
      big_row[b * kBlockIq4NlBytes + 1] =
          static_cast<uint8_t>((sc >> 8) & 0xffu);
      for (uint32_t j = 0; j < 16u; ++j) {
        big_row[b * kBlockIq4NlBytes + 2u + j] =
            static_cast<uint8_t>(((b * 7u + j) * 13u) & 0xffu);
      }
    }
    std::vector<float> our_big, llama_big(kQwenDim, 0.0f);
    REQUIRE(dequantize_engram_row(kGgmlTypeIq4Nl, big_row.data(),
                                  big_row.size(), kQwenDim, our_big));
    traits->to_float(big_row.data(), llama_big.data(),
                     static_cast<int64_t>(kQwenDim));
    REQUIRE(std::memcmp(our_big.data(), llama_big.data(),
                        kQwenDim * sizeof(float)) == 0);
    // Also verify exhaustive 65,536-pattern FP16 bit-exact parity (including
    // quieted sNaN, e.g. 0x7c01 -> 0x7fc02000) against llama.cpp's OWN
    // ggml_fp16_to_fp32 and GGML_TYPE_IQ4_NL dequantizer!
    {
      constexpr uint32_t kAllFp16 = 65536u;
      std::vector<uint8_t> f16_raw(kAllFp16 * 2u);
      for (uint32_t h = 0; h < kAllFp16; ++h) {
        f16_raw[h * 2u + 0u] = static_cast<uint8_t>(h & 0xffu);
        f16_raw[h * 2u + 1u] = static_cast<uint8_t>((h >> 8) & 0xffu);
      }
      std::vector<float> our_f16;
      REQUIRE(dequantize_engram_row(1u, f16_raw.data(), f16_raw.size(),
                                    kAllFp16, our_f16));
      REQUIRE(our_f16.size() == kAllFp16);
      for (uint32_t h = 0; h < kAllFp16; ++h) {
        const float ref = ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(h));
        REQUIRE(std::memcmp(&our_f16[h], &ref, sizeof(float)) == 0);
      }

      // Verify all 65,536 fp16 scales through IQ4_NL (16 nibble pairs/block)
      // in batches of 1024 blocks (32768 elements) against traits->to_float.
      constexpr uint32_t kBatchBlocks = 1024u;
      constexpr uint32_t kBatchDim = kBatchBlocks * kQk4Nl;
      std::vector<uint8_t> iq_batch(kBatchBlocks * kBlockIq4NlBytes);
      std::vector<float> our_iq, llama_iq(kBatchDim, 0.0f);
      for (uint32_t base = 0; base < kAllFp16; base += kBatchBlocks) {
        for (uint32_t b = 0; b < kBatchBlocks; ++b) {
          const uint32_t h = base + b;
          uint8_t *blk = iq_batch.data() + b * kBlockIq4NlBytes;
          blk[0] = static_cast<uint8_t>(h & 0xffu);
          blk[1] = static_cast<uint8_t>((h >> 8) & 0xffu);
          for (uint32_t j = 0; j < 16u; ++j) {
            blk[2u + j] = static_cast<uint8_t>((j & 0x0fu) |
                                               (((15u - j) & 0x0fu) << 4));
          }
        }
        REQUIRE(dequantize_engram_row(kGgmlTypeIq4Nl, iq_batch.data(),
                                      iq_batch.size(), kBatchDim, our_iq));
        traits->to_float(iq_batch.data(), llama_iq.data(),
                         static_cast<int64_t>(kBatchDim));
        REQUIRE(std::memcmp(our_iq.data(), llama_iq.data(),
                            kBatchDim * sizeof(float)) == 0);
      }
    }
  }
#endif

  // Exhaustive 65,536-pattern FP16 + sNaN quieting check (runs in ALL builds,
  // including host mock without LINGER_WITH_LLAMA).
  {
    constexpr uint32_t kAllFp16 = 65536u;
    std::vector<uint8_t> f16_raw(kAllFp16 * 2u);
    for (uint32_t h = 0; h < kAllFp16; ++h) {
      f16_raw[h * 2u + 0u] = static_cast<uint8_t>(h & 0xffu);
      f16_raw[h * 2u + 1u] = static_cast<uint8_t>((h >> 8) & 0xffu);
    }
    std::vector<float> got_f16;
    REQUIRE(dequantize_engram_row(1u, f16_raw.data(), f16_raw.size(), kAllFp16,
                                  got_f16));
    REQUIRE(got_f16.size() == kAllFp16);

    auto bits_of = [](float f) {
      uint32_t b = 0;
      std::memcpy(&b, &f, sizeof(b));
      return b;
    };
    // Explicit IEEE-754 / ggml_fp16_to_fp32 bit-exact checks for +/-0, +/-Inf,
    // +/-sNaN (must set quiet bit 0x00400000), and +/-qNaN.
    REQUIRE(bits_of(got_f16[0x0000]) == 0x00000000u);
    REQUIRE(bits_of(got_f16[0x8000]) == 0x80000000u);
    REQUIRE(bits_of(got_f16[0x7c00]) == 0x7f800000u);
    REQUIRE(bits_of(got_f16[0xfc00]) == 0xff800000u);
    REQUIRE(bits_of(got_f16[0x7c01]) == 0x7fc02000u);
    REQUIRE(bits_of(got_f16[0xfc01]) == 0xffc02000u);
    REQUIRE(bits_of(got_f16[0x7dff]) == 0x7fffe000u);
    REQUIRE(bits_of(got_f16[0x7e00]) == 0x7fc00000u);
    REQUIRE(bits_of(got_f16[0xffff]) == 0xffffe000u);

    for (uint32_t h = 0; h < kAllFp16; ++h) {
      const uint32_t sign = (h & 0x8000u) << 16;
      const uint32_t exp = (h >> 10) & 0x1fu;
      const uint32_t frac = h & 0x03ffu;
      uint32_t expected_bits = 0;
      if (exp == 0) {
        if (frac == 0) {
          expected_bits = sign;
        } else {
          float v = std::ldexp(static_cast<float>(frac), -24);
          if (sign)
            v = -v;
          expected_bits = bits_of(v);
        }
      } else if (exp == 31) {
        expected_bits = frac == 0
                            ? (sign | 0x7f800000u)
                            : (sign | 0x7f800000u | 0x00400000u | (frac << 13));
      } else {
        expected_bits = sign | ((exp + 112u) << 23) | (frac << 13);
      }
      REQUIRE(bits_of(got_f16[h]) == expected_bits);
    }
  }

  // 2. Bounds & corruption safety on dequantize_engram_row
  {
    std::vector<float> dummy;
    REQUIRE(!dequantize_engram_row(kGgmlTypeIq4Nl, nullptr, 18, 32, dummy));
    REQUIRE(!dequantize_engram_row(kGgmlTypeIq4Nl, blocks.data(), 17, 32,
                                   dummy));  // truncated block!
    REQUIRE(!dequantize_engram_row(kGgmlTypeIq4Nl, blocks.data(), blocks.size(),
                                   0, dummy));
    REQUIRE(!dequantize_engram_row(kGgmlTypeIq4Nl, blocks.data(), blocks.size(),
                                   30, dummy));  // non-multiple of 32
    REQUIRE(!dequantize_engram_row(kGgmlTypeIq4Nl, blocks.data(), blocks.size(),
                                   33, dummy));
  }

  // 3. End-to-end Unsloth Qwen4-35B-A3B Split-2 IQ4_NL GGUF + LENGRAM1 v1 +
  //    prefetch + concurrent stress under ASAN/UBSAN
  constexpr uint32_t kRowDim = 256;  // 8 IQ4_NL blocks -> 144 bytes/row
  constexpr uint64_t kRows = 128;
  const size_t row_bytes = (kRowDim / kQk4Nl) * kBlockIq4NlBytes;
  std::vector<uint8_t> table_raw(kRows * row_bytes, 0);
  for (uint64_t r = 0; r < kRows; ++r) {
    for (uint32_t b = 0; b < kRowDim / kQk4Nl; ++b) {
      uint8_t *blk = table_raw.data() + r * row_bytes + b * kBlockIq4NlBytes;
      const uint16_t sc = edge_scales[(r + b) % edge_scales.size()];
      blk[0] = static_cast<uint8_t>(sc & 0xffu);
      blk[1] = static_cast<uint8_t>((sc >> 8) & 0xffu);
      for (uint32_t j = 0; j < 16u; ++j) {
        blk[2u + j] = static_cast<uint8_t>(((r * 5u + b * 3u + j) & 0x0fu) |
                                           (((r + j) & 0x0fu) << 4));
      }
    }
  }

  fs::path split1, split2;
  write_synthetic_iq4nl_split_ggufs(root / "qwen4_iq4_splits", kRowDim, kRows,
                                    table_raw, split1, split2);

  // Precompute golden F32 rows
  std::vector<std::vector<float>> golden_rows(kRows);
  for (uint64_t r = 0; r < kRows; ++r) {
    REQUIRE(dequantize_engram_row(kGgmlTypeIq4Nl,
                                  table_raw.data() + r * row_bytes, row_bytes,
                                  kRowDim, golden_rows[r]));
  }

  std::string err;
  // Direct Split-2 open (mmap + pread) AND Split-1 auto-discovery!
  for (const fs::path &open_path : {split2, split1}) {
    for (bool use_mmap : {true, false}) {
      EngramOffloadStore store;
      REQUIRE(store.open(open_path, 8192, use_mmap, err));
      const auto st0 = store.stats();
      REQUIRE(st0.is_gguf_backing);
      REQUIRE(st0.ggml_type == kGgmlTypeIq4Nl);
      REQUIRE(st0.row_dim == kRowDim);
      REQUIRE(st0.n_rows == kRows);
      REQUIRE(st0.row_bytes == row_bytes);

      const uint64_t pref_ids[4] = {0, 17, 63, 127};
      REQUIRE(store.prefetch_rows(pref_ids, 4) == 4);
      const uint32_t ng_toks[3] = {42, 1337, 9001};
      REQUIRE(store.prefetch_ngram(ng_toks, 3, 1));
      REQUIRE(store.stats().prefetches >= 5);

      for (uint64_t r : {0ull, 1ull, 17ull, 63ull, 127ull}) {
        std::vector<float> row;
        REQUIRE(store.lookup_row(r, row, &err));
        REQUIRE(std::memcmp(row.data(), golden_rows[r].data(),
                            kRowDim * sizeof(float)) == 0);
      }
      // Out-of-range row rejected cleanly
      std::vector<float> bad_row;
      REQUIRE(!store.lookup_row(kRows, bad_row, &err));

      // N-gram lookup matches golden hashed row
      const uint64_t expected_row =
          EngramOffloadStore::hash_ngram_row(ng_toks, 3, 1, kRows);
      std::vector<float> ng_row;
      REQUIRE(store.lookup_ngram(ng_toks, 3, 1, ng_row, &err));
      REQUIRE(std::memcmp(ng_row.data(), golden_rows[expected_row].data(),
                          kRowDim * sizeof(float)) == 0);
    }
  }

  // LENGRAM1 v1 standalone table with IQ4_NL (ggml_type=20)
  const fs::path lengram_iq4 = root / "engram_iq4nl.ple";
  REQUIRE(EngramOffloadStore::write_standalone_table(
      lengram_iq4, kRows, kRowDim, kGgmlTypeIq4Nl, table_raw.data(),
      table_raw.size(), err));
  {
    EngramOffloadStore store;
    REQUIRE(store.open(lengram_iq4, 8192, false, err));
    REQUIRE(store.stats().ggml_type == kGgmlTypeIq4Nl);
    std::vector<float> row;
    REQUIRE(store.lookup_row(19, row, &err));
    REQUIRE(std::memcmp(row.data(), golden_rows[19].data(),
                        kRowDim * sizeof(float)) == 0);

    // Concurrent multi-threaded lookup + prefetch + evict stress
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> failures{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
      readers.emplace_back([&, t] {
        for (int iter = 0; iter < 80; ++iter) {
          const uint64_t r = static_cast<uint64_t>((t * 31 + iter) % kRows);
          if ((iter % 4) == 0) {
            store.prefetch_rows(&r, 1);
          }
          std::vector<float> out;
          if (!store.lookup_row(r, out) || out.size() != kRowDim ||
              std::memcmp(out.data(), golden_rows[r].data(),
                          kRowDim * sizeof(float)) != 0) {
            failures.fetch_add(1);
          }
        }
      });
    }
    std::thread evictor([&] {
      while (!stop.load(std::memory_order_acquire)) {
        store.evict_all_resident();
        std::this_thread::yield();
      }
    });
    for (auto &th : readers)
      th.join();
    stop.store(true, std::memory_order_release);
    evictor.join();
    REQUIRE(failures.load() == 0);
  }

  // Truncated IQ4_NL GGUF file -> rejected fail-closed at open()!
  {
    const fs::path trunc_gguf = root / "truncated_iq4nl.gguf";
    fs::copy_file(split2, trunc_gguf, fs::copy_options::overwrite_existing);
    fs::resize_file(trunc_gguf, fs::file_size(trunc_gguf) - 7);
    EngramOffloadStore store;
    REQUIRE(!store.open(trunc_gguf, 8192, true, err));
    REQUIRE(!store.open(trunc_gguf, 8192, false, err));
  }

  // Truncated IQ4_NL LENGRAM1 file -> rejected fail-closed at open()!
  {
    const fs::path trunc_ple = root / "truncated_iq4nl.ple";
    fs::copy_file(lengram_iq4, trunc_ple, fs::copy_options::overwrite_existing);
    fs::resize_file(trunc_ple, fs::file_size(trunc_ple) - 1);
    EngramOffloadStore store;
    REQUIRE(!store.open(trunc_ple, 8192, true, err));
    REQUIRE(!store.open(trunc_ple, 8192, false, err));
  }
}

void test_hexagon_htp_fastrpc_circuit_breaker_and_stability(
    const fs::path &root) {
  using namespace linger::hexagon;

  // 1. BCD ARCH_VER decoding + normalization across v73-v85 + edge cases
  REQUIRE(decode_fastrpc_arch_ver(0x73) == 73);
  REQUIRE(decode_fastrpc_arch_ver(0x75) == 75);
  REQUIRE(decode_fastrpc_arch_ver(0x79) == 79);
  REQUIRE(decode_fastrpc_arch_ver(0x81) == 81);
  REQUIRE(decode_fastrpc_arch_ver(0x85) == 85);
  REQUIRE(decode_fastrpc_arch_ver(0x00000185) == 85);
  REQUIRE(decode_fastrpc_arch_ver(0xAB) == 0);
  REQUIRE(normalize_supported_htp_arch(68) == 0);
  REQUIRE(normalize_supported_htp_arch(73) == 73);
  REQUIRE(normalize_supported_htp_arch(74) == 73);
  REQUIRE(normalize_supported_htp_arch(75) == 75);
  REQUIRE(normalize_supported_htp_arch(79) == 79);
  REQUIRE(normalize_supported_htp_arch(81) == 81);
  REQUIRE(normalize_supported_htp_arch(83) == 81);
  REQUIRE(normalize_supported_htp_arch(85) == 85);
  REQUIRE(normalize_supported_htp_arch(87) == 85);
  REQUIRE(parse_htp_arch_tag("v79") == 79);
  REQUIRE(parse_htp_arch_tag("V85") == 85);
  REQUIRE(parse_htp_arch_tag("81") == 81);
  REQUIRE(parse_htp_arch_tag("bad") == 0);

  // 2. Dynamic FastRPC probe across all five Snapdragon generations (v73-v85)
  //    AND proof that sentinel is durably written BEFORE open_driver and
  //    removed cleanly AFTER probing!
  const fs::path htp_dir = root / "htp_cache_dir";
  fs::create_directories(htp_dir);
  for (const char *arch : {"v73", "v75", "v79", "v81", "v85"}) {
    std::ofstream skel(htp_dir / (std::string("libggml-htp-") + arch + ".so"));
    skel << "placeholder";
  }

  struct ArchCase {
    uint32_t bcd;
    uint32_t expected_ver;
    const char *tag;
    bool expect_multi;
    bool expect_dma64;
  };
  const std::vector<ArchCase> cases = {
      {0x73, 73, "v73", false, false},
      {0x75, 75, "v75", true, false},
      {0x79, 79, "v79", true, false},
      {0x81, 81, "v81", true, true},
      {0x85, 85, "v85", true, true},
  };
  const fs::path sentinel_file = htp_dir / ".linger_htp_probe.sentinel";
  for (const auto &c : cases) {
    bool saw_armed_sentinel = false;
    FastRpcProbeTransport transport{};
    transport.open_driver = [&](std::string &) -> bool {
      // Sentinel MUST already exist on disk before dlopen/FastRPC runs!
      saw_armed_sentinel = fs::exists(sentinel_file) &&
                           is_htp_sentinel_tripped(sentinel_file);
      return true;
    };
    transport.query_capability = [&](uint32_t domain, uint32_t attr_id,
                                     uint32_t &out_cap) -> int {
      REQUIRE(domain == kFastRpcCdspDomainId);
      if (attr_id == kFastRpcAttrDomainSupport) {
        out_cap = 1;
        return 0;
      }
      if (attr_id == kFastRpcAttrArchVer) {
        out_cap = c.bcd;
        return 0;
      }
      if (attr_id == kFastRpcAttrHvx128B) {
        out_cap = (c.expected_ver == 73) ? 4 : 8;
        return 0;
      }
      if (attr_id == kFastRpcAttrVtcmPage) {
        out_cap = 4u * 1024u * 1024u;
        return 0;
      }
      if (attr_id == kFastRpcAttrVtcmCount) {
        out_cap = 2u;
        return 0;
      }
      return -1;
    };
    transport.close_driver = []() {};

    const auto res =
        probe_htp_hardware(nullptr, htp_dir.c_str(), &transport);
    REQUIRE(saw_armed_sentinel);
    REQUIRE(!fs::exists(sentinel_file));  // Cleared immediately on success!
    REQUIRE(res.htp_available);
    REQUIRE(!res.safe_mode_tripped);
    REQUIRE(res.skel_present);
    REQUIRE(res.arch_version == c.expected_ver);
    REQUIRE(res.arch_tag == c.tag);
    REQUIRE(res.multi_session_supported == c.expect_multi);
    REQUIRE(res.dma64_supported == c.expect_dma64);
    REQUIRE(res.vtcm_mb == 8);
    REQUIRE(!res.soc_name.empty());
  }

  // 3. Persistent Crash-Loop Circuit Breaker:
  //    Simulate a broken vendor ROM SIGSEGV leaving PROBING:... on disk ->
  //    subsequent startups MUST NOT invoke libcdsprpc.so at all, MUST trip
  //    htp_safe_mode_tripped = true, fall back cleanly, and recover ONLY after
  //    linger_infer_reset_htp_safe_mode()!
  REQUIRE(arm_htp_probe_sentinel(sentinel_file, "simulated_sigsegv"));
  REQUIRE(is_htp_sentinel_tripped(sentinel_file));

  std::atomic<int> open_calls{0};
  FastRpcProbeTransport spy_transport{};
  spy_transport.open_driver = [&](std::string &) -> bool {
    open_calls.fetch_add(1);
    return true;
  };
  spy_transport.query_capability = [&](uint32_t, uint32_t attr_id,
                                       uint32_t &out_cap) -> int {
    if (attr_id == kFastRpcAttrArchVer) {
      out_cap = 0x79;
      return 0;
    }
    if (attr_id == kFastRpcAttrDomainSupport) {
      out_cap = 1;
      return 0;
    }
    return -1;
  };
  spy_transport.close_driver = []() {};

  const auto tripped =
      probe_htp_hardware(nullptr, htp_dir.c_str(), &spy_transport);
  REQUIRE(open_calls.load() == 0);  // ZERO dlopen("libcdsprpc.so") calls!
  REQUIRE(tripped.safe_mode_tripped);
  REQUIRE(!tripped.htp_available);
  REQUIRE(tripped.arch_tag == "none");
  // Sentinel transitioned durably to TRIPPED:
  {
    std::ifstream in(sentinel_file);
    std::string content((std::istreambuf_iterator<char>(in)), {});
    REQUIRE(content.rfind("TRIPPED:", 0) == 0);
  }

  // C-ABI v3 probe_hardware_ex observes tripped safe mode and falls back
  // cleanly to Vulkan/CPU without crashing!
  LingerHardwareProbeResult cabi_probe{};
  cabi_probe.struct_size = LINGER_INFER_HARDWARE_PROBE_RESULT_MIN_SIZE;
  cabi_probe.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_probe_hardware_ex(nullptr, htp_dir.c_str(),
                                         &cabi_probe) == 0);
  REQUIRE(cabi_probe.htp_safe_mode_tripped == 1);
  REQUIRE(cabi_probe.htp_available == 0);
  REQUIRE(std::string(cabi_probe.htp_arch_detected) == "none");
  REQUIRE(std::string(cabi_probe.active_backend) != "hexagon-htp");

  // Manual reset clears sentinel -> subsequent probe invokes FastRPC cleanly!
  REQUIRE(linger_infer_reset_htp_safe_mode(htp_dir.c_str()) == 0);
  REQUIRE(!fs::exists(sentinel_file));
  const auto recovered =
      probe_htp_hardware(nullptr, htp_dir.c_str(), &spy_transport);
  REQUIRE(open_calls.load() == 1);
  REQUIRE(!recovered.safe_mode_tripped);
  REQUIRE(recovered.htp_available);
  REQUIRE(recovered.arch_tag == "v79");

  // Corrupt/empty sentinel file also trips fail-closed!
  {
    std::ofstream corrupt(sentinel_file, std::ios::trunc);
  }
  const auto corrupt_res =
      probe_htp_hardware(nullptr, htp_dir.c_str(), &spy_transport);
  REQUIRE(open_calls.load() == 1);  // Still not called!
  REQUIRE(corrupt_res.safe_mode_tripped);
  REQUIRE(linger_infer_reset_htp_safe_mode(htp_dir.c_str()) == 0);

  // 3b. [P1-1] Circuit Breaker MUST fail closed when NO sentinel path resolves
  //     (null/empty htp_runtime_dir, blacklist_path, and LINGER_HTP_STATE_DIR):
  //     open_calls == 0, htp_available == false, zero unguarded dlopen!
  {
    const char *saved_state_dir = std::getenv("LINGER_HTP_STATE_DIR");
    const std::string saved_state_str =
        saved_state_dir ? std::string(saved_state_dir) : std::string();
    ::unsetenv("LINGER_HTP_STATE_DIR");

    std::atomic<int> unguarded_opens{0};
    FastRpcProbeTransport fail_closed_spy{};
    fail_closed_spy.open_driver = [&](std::string &) -> bool {
      unguarded_opens.fetch_add(1);
      return true;
    };
    fail_closed_spy.query_capability = [&](uint32_t, uint32_t,
                                           uint32_t &out_cap) -> int {
      out_cap = 0x79;
      return 0;
    };
    fail_closed_spy.close_driver = []() {};

    const auto null_res =
        probe_htp_hardware(nullptr, nullptr, &fail_closed_spy);
    REQUIRE(unguarded_opens.load() == 0);
    REQUIRE(!null_res.htp_available);
    REQUIRE(null_res.arch_tag == "none");
    REQUIRE(null_res.diagnostic == "htp_sentinel_path_unavailable");

    const auto empty_res = probe_htp_hardware("", "", &fail_closed_spy);
    REQUIRE(unguarded_opens.load() == 0);
    REQUIRE(!empty_res.htp_available);
    REQUIRE(empty_res.arch_tag == "none");

    REQUIRE(!arm_htp_probe_sentinel(fs::path{}, "empty_test"));
    REQUIRE(!HtpSentinelGuard::acquire(fs::path{}, "empty_bringup").armed());
    int stage_calls = 0;
    REQUIRE(!run_guarded_htp_bringup(
        fs::path{},
        [&]() {
          ++stage_calls;
          return true;
        },
        [&]() {
          ++stage_calls;
          return true;
        },
        [&]() {
          ++stage_calls;
          return true;
        }));
    REQUIRE(stage_calls == 0);

    if (saved_state_dir) {
      ::setenv("LINGER_HTP_STATE_DIR", saved_state_str.c_str(), 1);
    }
  }

  // 3c. [P2-1] 8-thread concurrent sentinel stress (1600 ops -> 0 failures)
  //     AND proof that concurrent probe/reset cannot disarm an active probe's
  //     sentinel while another thread is inside open_driver!
  {
    const fs::path stress_dir = root / "htp_stress_dir";
    fs::create_directories(stress_dir);
    std::atomic<int> stress_failures{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
      workers.emplace_back([&, t]() {
        const fs::path own_dir = stress_dir / ("t" + std::to_string(t));
        fs::create_directories(own_dir);
        const fs::path own_sent = own_dir / ".linger_htp_probe.sentinel";
        for (int iter = 0; iter < 200; ++iter) {
          if (!arm_htp_probe_sentinel(own_sent, "stress")) {
            stress_failures.fetch_add(1);
          }
          if (!clear_htp_probe_sentinel(own_sent)) {
            stress_failures.fetch_add(1);
          }
        }
      });
    }
    for (auto &th : workers)
      th.join();
    REQUIRE(stress_failures.load() == 0);

    // Concurrent probes sharing the SAME sentinel path: Thread A pauses inside
    // open_driver; Thread B runs probe + attempts clear + attempts reset ->
    // sentinel MUST stay on disk until Thread A finishes!
    const fs::path shared_dir = root / "htp_shared_dir";
    fs::create_directories(shared_dir);
    const fs::path shared_sent = shared_dir / ".linger_htp_probe.sentinel";
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool a_entered = false;
    bool allow_a_exit = false;
    bool a_saw_sentinel_on_exit = false;

    FastRpcProbeTransport slow_t{};
    slow_t.open_driver = [&](std::string &) -> bool {
      {
        std::lock_guard lk(gate_mu);
        a_entered = true;
      }
      gate_cv.notify_all();
      std::unique_lock lk(gate_mu);
      gate_cv.wait(lk, [&]() { return allow_a_exit; });
      a_saw_sentinel_on_exit = fs::exists(shared_sent);
      return true;
    };
    slow_t.query_capability = [&](uint32_t, uint32_t attr_id,
                                  uint32_t &out_cap) -> int {
      if (attr_id == kFastRpcAttrArchVer) {
        out_cap = 0x79;
        return 0;
      }
      if (attr_id == kFastRpcAttrDomainSupport) {
        out_cap = 1;
        return 0;
      }
      return -1;
    };
    slow_t.close_driver = []() {};

    HtpProbeResult res_a{};
    std::thread thread_a([&]() {
      res_a = probe_htp_hardware(nullptr, shared_dir.c_str(), &slow_t);
    });
    {
      std::unique_lock lk(gate_mu);
      gate_cv.wait(lk, [&]() { return a_entered; });
    }

    // Thread B finishes a fast probe on the SAME sentinel path while Thread A
    // is still inside open_driver.
    const auto res_b =
        probe_htp_hardware(nullptr, shared_dir.c_str(), &spy_transport);
    REQUIRE(res_b.htp_available);
    REQUIRE(!res_b.safe_mode_tripped);
    // Sentinel MUST remain on disk while Thread A is still inside open_driver!
    REQUIRE(fs::exists(shared_sent));
    // Direct clear and reset MUST refuse to delete an active probe's sentinel!
    REQUIRE(!clear_htp_probe_sentinel(shared_sent));
    REQUIRE(linger_infer_reset_htp_safe_mode(shared_dir.c_str()) == -2);
    REQUIRE(fs::exists(shared_sent));

    {
      std::lock_guard lk(gate_mu);
      allow_a_exit = true;
    }
    gate_cv.notify_all();
    thread_a.join();

    REQUIRE(a_saw_sentinel_on_exit);
    REQUIRE(res_a.htp_available);
    REQUIRE(!fs::exists(shared_sent));  // Disarmed only after ALL guards done!
  }

  // 3d. [P2-2] Sentinel stays armed across backend load -> model load ->
  //     context init (lazy FastRPC session allocation) and clears ONLY after!
  {
    const fs::path bringup_dir = root / "htp_bringup_dir";
    fs::create_directories(bringup_dir);
    const fs::path bringup_sent = bringup_dir / ".linger_htp_probe.sentinel";
    bool saw_in_backend = false;
    bool saw_in_model = false;
    bool saw_in_ctx = false;
    bool tripped_flag = false;
    std::string diag;
    REQUIRE(run_guarded_htp_bringup(
        bringup_sent,
        [&]() {
          saw_in_backend = fs::exists(bringup_sent) &&
                           is_htp_sentinel_tripped(bringup_sent);
          return true;
        },
        [&]() {
          saw_in_model = fs::exists(bringup_sent) &&
                         is_htp_sentinel_tripped(bringup_sent);
          return true;
        },
        [&]() {
          saw_in_ctx = fs::exists(bringup_sent) &&
                       is_htp_sentinel_tripped(bringup_sent);
          return true;
        },
        &tripped_flag, &diag));
    REQUIRE(saw_in_backend);
    REQUIRE(saw_in_model);
    REQUIRE(saw_in_ctx);
    REQUIRE(!tripped_flag);
    REQUIRE(!fs::exists(bringup_sent));

    // Pre-existing uncleared sentinel blocks all 3 bring-up stages fail-closed.
    REQUIRE(arm_htp_probe_sentinel(bringup_sent, "prior_ctx_crash"));
    int calls = 0;
    REQUIRE(!run_guarded_htp_bringup(
        bringup_sent,
        [&]() {
          ++calls;
          return true;
        },
        [&]() {
          ++calls;
          return true;
        },
        [&]() {
          ++calls;
          return true;
        },
        &tripped_flag, &diag));
    REQUIRE(tripped_flag);
    REQUIRE(calls == 0);
    REQUIRE(linger_infer_reset_htp_safe_mode(bringup_dir.c_str()) == 0);
  }

  // 3e. [P3-2] Dangling symlink removal, live symlink target preservation,
  //     exact marker restriction, and `..` path traversal rejection!
  {
    const fs::path sym_dir = root / "htp_symlink_dir";
    fs::create_directories(sym_dir);
    const fs::path sym_sent = sym_dir / ".linger_htp_probe.sentinel";

    // Dangling symlink -> trips fail-closed and is cleanly unlinked by reset!
    fs::create_symlink(sym_dir / "does_not_exist_target", sym_sent);
    REQUIRE(fs::symlink_status(sym_sent).type() == fs::file_type::symlink);
    REQUIRE(is_htp_sentinel_tripped(sym_sent));
    const int before_opens = open_calls.load();
    const auto sym_probe =
        probe_htp_hardware(nullptr, sym_dir.c_str(), &spy_transport);
    REQUIRE(open_calls.load() == before_opens);
    REQUIRE(sym_probe.safe_mode_tripped);
    REQUIRE(!sym_probe.htp_available);
    REQUIRE(linger_infer_reset_htp_safe_mode(sym_dir.c_str()) == 0);
    REQUIRE(fs::symlink_status(sym_sent).type() == fs::file_type::not_found);

    // Live symlink -> unlinks symlink ONLY, never deletes or modifies target!
    const fs::path victim = sym_dir / "victim.txt";
    {
      std::ofstream vf(victim);
      vf << "keep-me";
    }
    fs::create_symlink(victim, sym_sent);
    REQUIRE(linger_infer_reset_htp_safe_mode(sym_sent.c_str()) == 0);
    REQUIRE(fs::symlink_status(sym_sent).type() == fs::file_type::not_found);
    REQUIRE(fs::exists(victim));

    // Arbitrary non-canonical *.sentinel file is NOT deleted by reset!
    const fs::path arbitrary = sym_dir / "unrelated.sentinel";
    {
      std::ofstream af(arbitrary);
      af << "keep-unrelated";
    }
    REQUIRE(linger_infer_reset_htp_safe_mode(arbitrary.c_str()) == 0);
    REQUIRE(fs::exists(arbitrary));

    // Path traversal (`..`) rejected cleanly by reset and sentinel resolution!
    const std::string traversal = (sym_dir / ".." / "htp_symlink_dir").string();
    REQUIRE(linger_infer_reset_htp_safe_mode(traversal.c_str()) == -1);
    REQUIRE(resolve_htp_sentinel_path(traversal.c_str(), nullptr).empty());
  }

  // 4. [P2-3] Dynamic ADSP_LIBRARY_PATH preservation, `;` injection rejection,
  //    and explicit GGML_HEXAGON_* user override preservation!
  const fs::path resolved = resolve_htp_skel_dir(htp_dir.c_str());
  REQUIRE(!resolved.empty());
  const std::string adsp = build_adsp_library_path(resolved);
  REQUIRE(adsp.rfind(resolved.string() + ";", 0) == 0);
  REQUIRE(adsp.find("/vendor/lib/rfsa/adsp") != std::string::npos);
  const auto plugin_cands =
      candidate_hexagon_plugin_paths(htp_dir.c_str(), nullptr);
  REQUIRE(!plugin_cands.empty());
  REQUIRE(plugin_cands.back() == "libggml-hexagon.so");

  {
    auto save_env = [](const char *k) -> std::pair<bool, std::string> {
      const char *v = std::getenv(k);
      return v ? std::make_pair(true, std::string(v))
               : std::make_pair(false, std::string());
    };
    auto restore_env = [](const char *k,
                          const std::pair<bool, std::string> &saved) {
      if (saved.first)
        ::setenv(k, saved.second.c_str(), 1);
      else
        ::unsetenv(k);
    };
    const auto s_adsp = save_env("ADSP_LIBRARY_PATH");
    const auto s_cdsp = save_env("CDSP_LIBRARY_PATH");
    const auto s_cdsp1 = save_env("CDSP1_LIBRARY_PATH");
    const auto s_libhtp = save_env("GGML_HEXAGON_LIBHTP_DIR");
    const auto s_devs = save_env("GGML_HEXAGON_DEVICES");
    const auto s_dma64 = save_env("GGML_HEXAGON_DMA64");
    const auto s_hostbuf = save_env("GGML_HEXAGON_HOSTBUF");
    const auto s_vmem = save_env("GGML_HEXAGON_VMEM");

    // Existing custom entries in ADSP_LIBRARY_PATH are preserved without dups.
    ::setenv("ADSP_LIBRARY_PATH", "/custom/oem/dsp;/vendor/dsp/cdsp", 1);
    ::setenv("CDSP_LIBRARY_PATH", "/custom/cdsp/extra", 1);
    REQUIRE(apply_htp_library_search_env(resolved));
    const std::string merged_adsp = std::getenv("ADSP_LIBRARY_PATH");
    REQUIRE(merged_adsp.rfind(resolved.string() + ";", 0) == 0);
    REQUIRE(merged_adsp.find("/custom/oem/dsp") != std::string::npos);
    const size_t first_cdsp = merged_adsp.find("/vendor/dsp/cdsp");
    REQUIRE(first_cdsp != std::string::npos);
    REQUIRE(merged_adsp.find("/vendor/dsp/cdsp", first_cdsp + 1) ==
            std::string::npos);
    const std::string merged_cdsp = std::getenv("CDSP_LIBRARY_PATH");
    REQUIRE(merged_cdsp.find("/custom/cdsp/extra") != std::string::npos);

    // `;` and control chars in skel_dir are strictly rejected without mutation!
    REQUIRE(!is_valid_htp_search_dir(fs::path("/tmp/bad;inject")));
    REQUIRE(!is_valid_htp_search_dir(fs::path("/tmp/bad\ninject")));
    REQUIRE(!apply_htp_library_search_env(fs::path("/tmp/bad;inject")));
    REQUIRE(!apply_htp_library_search_env(fs::path("/tmp/bad\rinject")));
    REQUIRE(std::string(std::getenv("ADSP_LIBRARY_PATH")) == merged_adsp);
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_LIBHTP_DIR")) ==
            resolved.string());

    // Explicit GGML_HEXAGON_* user overrides are preserved by partition env!
    HtpPartitionInput ov_in{};
    ov_in.arch_version = 81;
    ov_in.model_weight_bytes = 6800ull * 1024ull * 1024ull;
    ov_in.context_tokens = 8192;
    ov_in.engram_cpu_offload = true;
    const auto ov_plan = plan_htp_session_partition(ov_in);
    REQUIRE(ov_plan.session_count == 3);
    REQUIRE(ov_plan.enable_dma64);
    REQUIRE(!ov_plan.enable_hostbuf);
    REQUIRE(ov_plan.recommended_vmem_mb == 3200);

    ::setenv("GGML_HEXAGON_DEVICES", "HTP0:0,HTP0:1", 1);
    ::setenv("GGML_HEXAGON_DMA64", "0", 1);
    ::setenv("GGML_HEXAGON_HOSTBUF", "1", 1);
    ::setenv("GGML_HEXAGON_VMEM", "2048M", 1);
    apply_htp_partition_env(ov_plan);
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_DEVICES")) == "HTP0:0,HTP0:1");
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_DMA64")) == "0");
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_HOSTBUF")) == "1");
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_VMEM")) == "2048M");

    // When unset, planner populates GGML_HEXAGON_* including GGML_HEXAGON_VMEM!
    ::unsetenv("GGML_HEXAGON_DEVICES");
    ::unsetenv("GGML_HEXAGON_DMA64");
    ::unsetenv("GGML_HEXAGON_HOSTBUF");
    ::unsetenv("GGML_HEXAGON_VMEM");
    apply_htp_partition_env(ov_plan);
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_DEVICES")) ==
            "HTP0:0,HTP0:1,HTP0:2");
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_DMA64")) == "1");
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_HOSTBUF")) == "0");
    REQUIRE(std::string(std::getenv("GGML_HEXAGON_VMEM")) == "3200M");

    restore_env("ADSP_LIBRARY_PATH", s_adsp);
    restore_env("CDSP_LIBRARY_PATH", s_cdsp);
    restore_env("CDSP1_LIBRARY_PATH", s_cdsp1);
    restore_env("GGML_HEXAGON_LIBHTP_DIR", s_libhtp);
    restore_env("GGML_HEXAGON_DEVICES", s_devs);
    restore_env("GGML_HEXAGON_DMA64", s_dma64);
    restore_env("GGML_HEXAGON_HOSTBUF", s_hostbuf);
    restore_env("GGML_HEXAGON_VMEM", s_vmem);
  }

  // 5. [P1-2] Multi-HTP session partitioning enforcing real upstream per-session
  //    PD VA limits (3000 MiB v73 / 3200 MiB v75+, up to 16 sessions) & fallback
  {
    REQUIRE(kHtpMaxSessions == 16u);
    REQUIRE(kHtpPdVaLimitV73Bytes == 3000ull * 1024ull * 1024ull);
    REQUIRE(kHtpPdVaLimitV75PlusBytes == 3200ull * 1024ull * 1024ull);

    // Small 1.5 GiB model on v79 -> 1 session
    HtpPartitionInput small_in{};
    small_in.arch_version = 79;
    small_in.model_weight_bytes = 1536ull * 1024ull * 1024ull;
    small_in.context_tokens = 4096;
    small_in.kv_quant = LINGER_KV_Q8_0;
    const auto p_small = plan_htp_session_partition(small_in);
    REQUIRE(p_small.session_count == 1);
    REQUIRE(p_small.devices_spec == "HTP0:0");
    REQUIRE(p_small.recommended_vmem_mb == 3200);
    REQUIRE(p_small.enable_hostbuf);
    REQUIRE(!p_small.enable_dma64);
    REQUIRE(p_small.weights_within_pd_limit);
    REQUIRE(p_small.fallback_reason.empty());

    // Large 4.2 GiB model on v79 (8 Elite) -> 2 sessions (HTP0:0,HTP0:1)
    HtpPartitionInput large_in{};
    large_in.arch_version = 79;
    large_in.model_weight_bytes = 4300ull * 1024ull * 1024ull;
    large_in.context_tokens = 8192;
    large_in.kv_quant = LINGER_KV_Q8_0;
    const auto p_large = plan_htp_session_partition(large_in);
    REQUIRE(p_large.session_count == 2);
    REQUIRE(p_large.devices_spec == "HTP0:0,HTP0:1");
    REQUIRE(!p_large.enable_hostbuf);
    REQUIRE(p_large.estimated_per_session_bytes <= kHtpPdVaLimitV75PlusBytes);
    REQUIRE(p_large.weights_within_pd_limit);

    // Large 6.8 GiB model + 512 MiB KV (7312 MiB) on v81 -> 3 sessions + DMA64
    HtpPartitionInput xl_in = large_in;
    xl_in.arch_version = 81;
    xl_in.model_weight_bytes = 6800ull * 1024ull * 1024ull;
    xl_in.engram_cpu_offload = true;
    const auto p_xl = plan_htp_session_partition(xl_in);
    REQUIRE(p_xl.session_count == 3);
    REQUIRE(p_xl.devices_spec == "HTP0:0,HTP0:1,HTP0:2");
    REQUIRE(p_xl.enable_dma64);
    REQUIRE(!p_xl.enable_hostbuf);
    REQUIRE(p_xl.estimated_per_session_bytes <= kHtpPdVaLimitV75PlusBytes);
    REQUIRE(p_xl.weights_within_pd_limit);

    // 7.4 GiB model + 512 MiB KV (7912 MiB) on v85 -> 4 sessions + DMA64
    HtpPartitionInput xxl_in = large_in;
    xxl_in.arch_version = 85;
    xxl_in.model_weight_bytes = 7400ull * 1024ull * 1024ull;
    const auto p_xxl = plan_htp_session_partition(xxl_in);
    REQUIRE(p_xxl.session_count == 4);
    REQUIRE(p_xxl.devices_spec == "HTP0:0,HTP0:1,HTP0:2,HTP0:3");
    REQUIRE(p_xxl.enable_dma64);
    REQUIRE(p_xxl.estimated_per_session_bytes <= kHtpPdVaLimitV75PlusBytes);
    REQUIRE(p_xxl.weights_within_pd_limit);

    // 20B/35B-class multi-session scaling BEYOND 4 sessions (up to 16)!
    HtpPartitionInput m20b_in = xl_in;
    m20b_in.model_weight_bytes = 14336ull * 1024ull * 1024ull;  // 14 GiB + 512 MiB KV
    const auto p_20b = plan_htp_session_partition(m20b_in);
    REQUIRE(p_20b.session_count == 6);
    REQUIRE(p_20b.devices_spec == "HTP0:0,HTP0:1,HTP0:2,HTP0:3,HTP0:4,HTP0:5");
    REQUIRE(p_20b.estimated_per_session_bytes <= kHtpPdVaLimitV75PlusBytes);
    REQUIRE(p_20b.weights_within_pd_limit);

    HtpPartitionInput m35b_in = xl_in;
    m35b_in.model_weight_bytes = 22528ull * 1024ull * 1024ull;  // 22 GiB + 512 MiB KV
    const auto p_35b = plan_htp_session_partition(m35b_in);
    REQUIRE(p_35b.session_count == 9);
    REQUIRE(p_35b.estimated_per_session_bytes <= kHtpPdVaLimitV75PlusBytes);
    REQUIRE(p_35b.weights_within_pd_limit);

    // Capped at 4 sessions on 14 GiB overflows 3200 MiB/session -> safe fallback!
    HtpPartitionInput capped4 = m20b_in;
    capped4.max_sessions_cap = 4;
    const auto p_capped4 = plan_htp_session_partition(capped4);
    REQUIRE(p_capped4.session_count == 4);
    REQUIRE(p_capped4.estimated_per_session_bytes > kHtpPdVaLimitV75PlusBytes);
    REQUIRE(!p_capped4.weights_within_pd_limit);
    REQUIRE(!p_capped4.uses_dynamic_vmem_paging);
    REQUIRE(!p_capped4.fallback_reason.empty());

    // Oversized 55 GiB model exceeds even 16 * 3200 MiB -> safe fallback!
    HtpPartitionInput huge_in = xl_in;
    huge_in.model_weight_bytes = 56320ull * 1024ull * 1024ull;
    const auto p_huge = plan_htp_session_partition(huge_in);
    REQUIRE(p_huge.session_count == 16);
    REQUIRE(!p_huge.weights_within_pd_limit);
    REQUIRE(!p_huge.fallback_reason.empty());
    HtpProbeResult ok_probe{};
    ok_probe.htp_available = true;
    ok_probe.skel_present = true;
    ok_probe.arch_version = 81;
    std::string fb_reason;
    REQUIRE(can_use_htp_for_model(ok_probe, p_20b, &fb_reason));
    REQUIRE(!can_use_htp_for_model(ok_probe, p_huge, &fb_reason));
    REQUIRE(fb_reason.find("htp_pd_va_limit_exceeded") != std::string::npos);

    // Android v73 (8 Gen 3): 3000 MiB real single-session ceiling!
    // 2500 MiB + 256 MiB KV (2756 MiB <= 3000 MiB) fits with dynamic vmem paging.
    HtpPartitionInput v73_fit{};
    v73_fit.arch_version = 73;
    v73_fit.is_android = true;
    v73_fit.model_weight_bytes = 2500ull * 1024ull * 1024ull;
    v73_fit.context_tokens = 4096;
    const auto p_v73_fit = plan_htp_session_partition(v73_fit);
    REQUIRE(p_v73_fit.session_count == 1);
    REQUIRE(p_v73_fit.recommended_vmem_mb == 3000);
    REQUIRE(p_v73_fit.per_session_va_limit_bytes == kHtpPdVaLimitV73Bytes);
    REQUIRE(p_v73_fit.weights_within_pd_limit);
    REQUIRE(p_v73_fit.uses_dynamic_vmem_paging);

    // 4.2 GiB + 512 MiB KV on Android v73 exceeds 3000 MiB -> NEVER forced true!
    HtpPartitionInput v73_over = large_in;
    v73_over.arch_version = 73;
    v73_over.is_android = true;
    const auto p_v73_over = plan_htp_session_partition(v73_over);
    REQUIRE(p_v73_over.session_count == 1);
    REQUIRE(p_v73_over.devices_spec == "HTP0:0");
    REQUIRE(!p_v73_over.weights_within_pd_limit);
    REQUIRE(!p_v73_over.uses_dynamic_vmem_paging);
    REQUIRE(!p_v73_over.fallback_reason.empty());
    REQUIRE(!can_use_htp_for_model(ok_probe, p_v73_over, &fb_reason));

    // Native quant support check (Q4_0=2, Q8_0=8, IQ4_NL=20)
    REQUIRE(is_htp_native_weight_ggml_type(2));
    REQUIRE(is_htp_native_weight_ggml_type(8));
    REQUIRE(is_htp_native_weight_ggml_type(20));
    REQUIRE(!is_htp_native_weight_ggml_type(999));

    // Speculative handoff on multi-session HTP keeps external draft off HTP
    const auto handoff =
        plan_htp_speculative_handoff(LINGER_SPECULATIVE_MTP, false, p_large);
    REQUIRE(handoff.effective_mode == LINGER_SPECULATIVE_MTP);
    REQUIRE(handoff.max_draft_tokens == 4);
    REQUIRE(handoff.keep_draft_off_htp);
    const auto df_handoff =
        plan_htp_speculative_handoff(LINGER_SPECULATIVE_NGRAM, true, p_small);
    REQUIRE(df_handoff.dflash2_deferred_to_ngram);
    REQUIRE(!df_handoff.keep_draft_off_htp);
  }

  // 6. DSP 10-second watchdog chunked submission guard + adaptive throttling
  {
    HtpWatchdogConfig wcfg{};
    wcfg.arch_version = 79;
    wcfg.model_weight_bytes = 4300ull * 1024ull * 1024ull;
    wcfg.context_tokens = 16384;
    wcfg.max_batch_tokens = 512;
    const auto plan = plan_htp_watchdog_prefill_chunks(wcfg, 4096);
    REQUIRE(plan.chunk_tokens <= 64);
    REQUIRE(plan.target_chunk_budget_ms == 3500);
    size_t covered = 0;
    for (const auto &ch : plan.chunks) {
      REQUIRE(ch.start_token == covered);
      REQUIRE(ch.token_count > 0 && ch.token_count <= plan.chunk_tokens);
      covered += ch.token_count;
    }
    REQUIRE(covered == 4096);

    HtpWatchdogConfig fast_cfg{};
    fast_cfg.arch_version = 81;
    fast_cfg.context_tokens = 4096;
    fast_cfg.max_batch_tokens = 512;
    HtpWatchdogGuard guard(fast_cfg);
    REQUIRE(guard.current_chunk_tokens() == 256);
    guard.record_chunk_elapsed_ms(800, 256);  // fast -> no throttle
    REQUIRE(guard.current_chunk_tokens() == 256);
    REQUIRE(guard.throttle_events() == 0);
    guard.record_chunk_elapsed_ms(4000, 256);  // exceeds 3.5s budget -> halve
    REQUIRE(guard.current_chunk_tokens() == 128);
    REQUIRE(guard.throttle_events() == 1);
    REQUIRE(!guard.watchdog_trip_risk());
    guard.record_chunk_elapsed_ms(8500, 128);  // >= 80% of 10s kill -> min + risk
    REQUIRE(guard.current_chunk_tokens() == 16);
    REQUIRE(guard.watchdog_trip_risk());
  }

  // 7. C-ABI v1/v2/v3 create + load_model backward compatibility with poisoned
  //    trailing padding on v1/v2 LingerEngineConfig
  {
    alignas(LingerEngineConfig)
        uint8_t raw_v2_cfg[sizeof(LingerEngineConfigV1)];
    std::memset(raw_v2_cfg, 0xCC, sizeof(raw_v2_cfg));
    LingerEngineConfigV1 c_v2{};
    c_v2.struct_size = sizeof(LingerEngineConfigV1);
    c_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
    c_v2.max_context_tokens = 512;
    c_v2.kv_cache_dir = root.c_str();
    c_v2.use_mmap = 1;
    std::memcpy(raw_v2_cfg, &c_v2, LINGER_INFER_ENGINE_CONFIG_V2_MIN_SIZE);
    LingerEngineHandle *hv2 = nullptr;
    char err[256]{};
    REQUIRE(linger_infer_create(
                reinterpret_cast<const LingerEngineConfig *>(raw_v2_cfg), &hv2,
                err, sizeof(err)) == 0 &&
            hv2 != nullptr);
    linger_infer_destroy(hv2);

    // v3 create with explicit htp_runtime_dir
    LingerEngineConfig c_v3{};
    c_v3.struct_size = LINGER_INFER_ENGINE_CONFIG_MIN_SIZE;
    c_v3.abi_version = LINGER_INFER_ABI_VERSION;
    c_v3.max_context_tokens = 512;
    c_v3.kv_cache_dir = root.c_str();
    c_v3.htp_runtime_dir = htp_dir.c_str();
    c_v3.use_mmap = 1;
    LingerEngineHandle *hv3 = nullptr;
    REQUIRE(linger_infer_create(&c_v3, &hv3, err, sizeof(err)) == 0 &&
            hv3 != nullptr);

#if !defined(LINGER_WITH_LLAMA)
    // [P2-3 & P3-4] Verify CPU and Vulkan loads NEVER mutate HTP env vars and
    // perform 0 HTP probes; AUTO load with skel dir probes HTP at most once!
    {
      const fs::path dummy_model = root / "htp_probe_dedup_model.gguf";
      {
        std::ofstream mf(dummy_model, std::ios::binary);
        mf << "GGUFdummy";
      }
      const char *orig_adsp = std::getenv("ADSP_LIBRARY_PATH");
      const std::string saved_adsp = orig_adsp ? orig_adsp : "";
      ::setenv("ADSP_LIBRARY_PATH", "/keep/untouched", 1);

      LingerLoadModelParams lp{};
      lp.struct_size = LINGER_INFER_LOAD_MODEL_PARAMS_MIN_SIZE;
      lp.abi_version = LINGER_INFER_ABI_VERSION;
      lp.primary_path = dummy_model.c_str();
      lp.htp_runtime_dir = htp_dir.c_str();
      lp.max_context_tokens = 512;

      LingerLoadModelResult lr{};
      lr.struct_size = LINGER_INFER_LOAD_MODEL_RESULT_MIN_SIZE;
      lr.abi_version = LINGER_INFER_ABI_VERSION;

      lp.accelerator = LINGER_ACCELERATOR_CPU;
      const uint64_t c0 = htp_probe_invocation_count();
      REQUIRE(linger_infer_load_model(hv3, &lp, &lr, err, sizeof(err)) == 0);
      REQUIRE(htp_probe_invocation_count() == c0);
      REQUIRE(std::string(std::getenv("ADSP_LIBRARY_PATH")) ==
              "/keep/untouched");

      lp.accelerator = LINGER_ACCELERATOR_GPU_VULKAN;
      const uint64_t c1 = htp_probe_invocation_count();
      REQUIRE(linger_infer_load_model(hv3, &lp, &lr, err, sizeof(err)) == 0);
      REQUIRE(htp_probe_invocation_count() == c1);
      REQUIRE(std::string(std::getenv("ADSP_LIBRARY_PATH")) ==
              "/keep/untouched");

      // AUTO with valid skel dir probes HTP AT MOST ONCE (not 2 or 3 times!)
      lp.accelerator = LINGER_ACCELERATOR_AUTO;
      const uint64_t c2 = htp_probe_invocation_count();
      REQUIRE(linger_infer_load_model(hv3, &lp, &lr, err, sizeof(err)) == 0);
      REQUIRE(htp_probe_invocation_count() - c2 == 1u);

      if (orig_adsp)
        ::setenv("ADSP_LIBRARY_PATH", saved_adsp.c_str(), 1);
      else
        ::unsetenv("ADSP_LIBRARY_PATH");
    }
#endif
    linger_infer_destroy(hv3);
  }
}

void test_speculative_p16_p17_p21_and_lossless(const fs::path &root) {
  (void)root;
  using namespace linger::speculative;

  // 1. Mode resolution priority including P1-7 DFlash2 honest fallback
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {true, true, true, false}) ==
          LINGER_SPECULATIVE_MTP);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, true, true, false}) ==
          LINGER_SPECULATIVE_DFLASH2);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, true, true, true}) ==
          LINGER_SPECULATIVE_NGRAM);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_DFLASH2,
                                   {false, true, true, true}) ==
          LINGER_SPECULATIVE_NGRAM);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, true, false, false}) ==
          LINGER_SPECULATIVE_DRAFT);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, false, false, false}) ==
          LINGER_SPECULATIVE_NGRAM);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_MTP,
                                   {false, false, false, false}) ==
          LINGER_SPECULATIVE_NGRAM);

  // 2. P2-1 regression test: SpeculativeDecoder::configure() clears stale
  //    draft_provider_ across model reloads!
  {
    SpeculativeDecoder dec;
    dec.configure(LINGER_SPECULATIVE_DRAFT, {false, true, false, false}, 4);
    int stale_calls = 0;
    dec.set_draft_provider(
        [&](const std::vector<int32_t> &, size_t) -> std::vector<int32_t> {
          ++stale_calls;
          return {99};
        });
    REQUIRE(dec.has_draft_provider());
    // Reconfigure (simulating reload without draft provider)
    dec.configure(LINGER_SPECULATIVE_DRAFT, {false, true, false, false}, 4);
    REQUIRE(!dec.has_draft_provider());
    const auto cand = dec.draft_candidates({1, 2, 3, 1, 2}, 8);
    REQUIRE(stale_calls == 0);
    REQUIRE(!cand.empty() && cand[0] == 3); // Fell back to N-gram, not stale spy!
  }

  // 3. P1-7 regression test: chunked KV sync for history > 512 tokens
  //    (1500 tokens chunked cleanly into 512 + 512 + 476, plus rollback!)
  {
    std::vector<int32_t> empty_cache;
    std::vector<int32_t> long_hist(1500);
    for (size_t i = 0; i < long_hist.size(); ++i)
      long_hist[i] = static_cast<int32_t>(i + 10);

    const auto plan = plan_chunked_kv_sync(empty_cache, long_hist, 512);
    REQUIRE(!plan.needs_rollback);
    REQUIRE(plan.common_prefix == 0);
    REQUIRE(plan.chunks.size() == 3);
    REQUIRE(plan.chunks[0].start_pos == 0 && plan.chunks[0].count == 512);
    REQUIRE(plan.chunks[1].start_pos == 512 && plan.chunks[1].count == 512);
    REQUIRE(plan.chunks[2].start_pos == 1024 && plan.chunks[2].count == 476);

    // Partial rejection rollback: cached 1504 tokens, diverged at index 1501
    std::vector<int32_t> cached = long_hist;
    cached.push_back(77);
    cached.push_back(88);
    cached.push_back(99);
    std::vector<int32_t> updated = long_hist;
    updated.push_back(77);
    updated.push_back(42); // corrected token
    const auto rb_plan = plan_chunked_kv_sync(cached, updated, 512);
    REQUIRE(rb_plan.needs_rollback);
    REQUIRE(rb_plan.common_prefix == 1501);
    REQUIRE(rb_plan.chunks.size() == 1);
    REQUIRE(rb_plan.chunks[0].start_pos == 1501 && rb_plan.chunks[0].count == 1);
  }

  // 4. P1-6 & R3 P1-2 regression test: MtpDraftState non-negative dense row
  //    indices, real per-token target hidden-state pairing across prefix +
  //    partial reject + full accept, and draft-loop mtp_kv_tokens rollback!
  {
    MtpDraftState mtp;
    mtp.reset(4);
    // Explicit non-negative dense row indices (never -1 for non-empty batches)
    REQUIRE(MtpDraftState::last_batch_row_index(1) == 0);
    REQUIRE(MtpDraftState::last_batch_row_index(512) == 511);
    REQUIRE(MtpDraftState::last_batch_row_index(0) == -1);
    // Verify batch [previous, d0, d1, d2] -> rows 0, 1, 2, 3
    REQUIRE(MtpDraftState::accepted_verify_batch_index(0) == 0); // zero accept
    REQUIRE(MtpDraftState::accepted_verify_batch_index(1) == 1); // partial accept
    REQUIRE(MtpDraftState::accepted_verify_batch_index(3) == 3); // full accept

    // Record real non-zero target hidden rows during prefix [10, 20, 30]
    const float h0[4] = {1.0f, 1.1f, 1.2f, 1.3f};
    const float h1[4] = {2.0f, 2.1f, 2.2f, 2.3f};
    const float h2[4] = {3.0f, 3.1f, 3.2f, 3.3f};
    mtp.record_target_hidden(0, 10, h0, 4);
    mtp.record_target_hidden(1, 20, h1, 4);
    mtp.record_target_hidden(2, 30, h2, 4);
    REQUIRE(mtp.has_valid_hidden);
    REQUIRE(mtp.accepted_hidden[0] == 3.0f && mtp.accepted_hidden[3] == 3.3f);
    // MTP pairs (h_{p-1}, token_p) at pos p; pos 0 uses zero fallback (nullptr)
    REQUIRE(mtp.hidden_for_mtp_pos(0) == nullptr);
    REQUIRE(mtp.hidden_for_mtp_pos(1) != nullptr &&
            mtp.hidden_for_mtp_pos(1)[0] == 1.0f);
    REQUIRE(mtp.hidden_for_mtp_pos(2) != nullptr &&
            mtp.hidden_for_mtp_pos(2)[0] == 2.0f);
    REQUIRE(mtp.hidden_for_mtp_pos(3) != nullptr &&
            mtp.hidden_for_mtp_pos(3)[0] == 3.0f);

    // Sync prefix [10, 20, 30] into mtp_ctx KV
    const std::vector<int32_t> prefix0 = {10, 20, 30};
    const auto sync0 = mtp.plan_kv_sync(prefix0, 2);
    REQUIRE(!sync0.needs_rollback);
    REQUIRE(sync0.common_prefix == 0);
    REQUIRE(sync0.chunks.size() == 2);
    mtp.record_synced_kv_tokens(prefix0.data(), prefix0.size());
    REQUIRE(mtp.mtp_kv_tokens == prefix0);

    // Draft loop decodes [40, 50, 60] at pos 3, 4, 5 into mtp_ctx KV
    mtp.record_draft_kv_token(40);
    mtp.record_draft_kv_token(50);
    mtp.record_draft_kv_token(60);
    REQUIRE(mtp.mtp_kv_tokens.size() == 6);

    // Case A: Partial reject (token 40 + draft 50 accepted, draft 60 rejected)
    // Target records real h3 (for 40) and h4 (for 50)
    const float h3[4] = {4.0f, 4.1f, 4.2f, 4.3f};
    const float h4[4] = {5.0f, 5.1f, 5.2f, 5.3f};
    mtp.record_target_hidden(3, 40, h3, 4);
    mtp.record_target_hidden(4, 50, h4, 4);
    const std::vector<int32_t> prefix_partial = {10, 20, 30, 40, 50};
    const auto sync_partial = mtp.plan_kv_sync(prefix_partial, 4);
    // MUST roll back draft-loop cells starting at pos 3 before re-prefill!
    REQUIRE(sync_partial.needs_rollback);
    REQUIRE(sync_partial.common_prefix == 3);
    REQUIRE(sync_partial.chunks.size() == 1);
    REQUIRE(sync_partial.chunks[0].start_pos == 3 &&
            sync_partial.chunks[0].count == 2);
    // Re-prefill pairs pos 3 with real h2 and pos 4 with real h3 (not zeros!)
    REQUIRE(mtp.hidden_for_mtp_pos(3)[0] == 3.0f);
    REQUIRE(mtp.hidden_for_mtp_pos(4)[0] == 4.0f);
    mtp.truncate_kv_to(sync_partial.common_prefix);
    mtp.record_synced_kv_tokens(prefix_partial.data() + 3, 2);
    REQUIRE(mtp.mtp_kv_tokens == prefix_partial);

    // Case B: Full accept of subsequent draft loop [70, 80] at pos 5, 6
    mtp.record_draft_kv_token(70);
    mtp.record_draft_kv_token(80);
    const float h5[4] = {6.0f, 6.1f, 6.2f, 6.3f};
    const float h6[4] = {7.0f, 7.1f, 7.2f, 7.3f};
    mtp.record_target_hidden(5, 70, h5, 4);
    mtp.record_target_hidden(6, 80, h6, 4);
    const std::vector<int32_t> prefix_full = {10, 20, 30, 40, 50, 70, 80};
    const auto sync_full = mtp.plan_kv_sync(prefix_full, 8);
    // Even on full accept, draft-loop KV cells at pos 5..6 MUST be rolled back
    // and re-prefilled with real target h4/h5 so zero duplicate KV cells form!
    REQUIRE(sync_full.needs_rollback);
    REQUIRE(sync_full.common_prefix == 5);
    REQUIRE(sync_full.chunks.size() == 1);
    REQUIRE(sync_full.chunks[0].start_pos == 5 &&
            sync_full.chunks[0].count == 2);
    REQUIRE(mtp.hidden_for_mtp_pos(5)[0] == 5.0f);
    REQUIRE(mtp.hidden_for_mtp_pos(6)[0] == 6.0f);
    REQUIRE(mtp.accepted_hidden[0] == 7.0f);
    REQUIRE(mtp.has_complete_prefix_hiddens(7));

    // R4 P3-1 regression: MTP bypasses KV snapshot restore (so prompt prefill
    // populates real per-position target_hiddens) and disables MTP on
    // multimodal turns (media_evaluated == true), and rejects incomplete/sparse
    // target_hiddens rather than feeding zero-filled states for pos > 0.
    REQUIRE(!MtpDraftState::should_restore_kv_snapshot(LINGER_SPECULATIVE_MTP,
                                                       true));
    REQUIRE(MtpDraftState::should_restore_kv_snapshot(LINGER_SPECULATIVE_MTP,
                                                      false));
    REQUIRE(MtpDraftState::should_restore_kv_snapshot(LINGER_SPECULATIVE_NGRAM,
                                                      true));
    REQUIRE(MtpDraftState::should_restore_kv_snapshot(LINGER_SPECULATIVE_NONE,
                                                      false));

    REQUIRE(MtpDraftState::should_enable_mtp_for_turn(LINGER_SPECULATIVE_MTP,
                                                      true, false));
    REQUIRE(!MtpDraftState::should_enable_mtp_for_turn(LINGER_SPECULATIVE_MTP,
                                                       true, true));
    REQUIRE(!MtpDraftState::should_enable_mtp_for_turn(LINGER_SPECULATIVE_NGRAM,
                                                       true, false));

    // Simulated restored-snapshot sparse state (only last token pos 2 recorded):
    // has_complete_prefix_hiddens(3) MUST be false so MTP never uses zeros!
    MtpDraftState sparse_mtp;
    sparse_mtp.reset(4);
    sparse_mtp.record_target_hidden(2, 30, h2, 4);
    REQUIRE(!sparse_mtp.has_complete_prefix_hiddens(3));
    REQUIRE(sparse_mtp.hidden_for_mtp_pos(1) == nullptr);
    REQUIRE(sparse_mtp.hidden_for_mtp_pos(2) == nullptr);
    // Once full prompt positions 0..2 are populated, prefix is complete:
    sparse_mtp.record_target_hidden(0, 10, h0, 4);
    sparse_mtp.record_target_hidden(1, 20, h1, 4);
    REQUIRE(sparse_mtp.has_complete_prefix_hiddens(3));

    // Simulated multimodal turn (no prompt h_nextn recorded): incomplete!
    MtpDraftState mm_mtp;
    mm_mtp.reset(4);
    REQUIRE(!mm_mtp.has_complete_prefix_hiddens(4));
  }

  // 5. Strict lossless parity across N-gram, MTP, DFlash2, and adversarial draft
  constexpr int32_t kVocab = 32;
  auto target_logits = [&](const std::vector<int32_t> &ctx) {
    std::vector<float> logits(kVocab, -2.0f);
    const int32_t a = ctx.empty() ? 1 : ctx.back();
    const int32_t b = ctx.size() >= 2 ? ctx[ctx.size() - 2] : 3;
    const int32_t winner = ((a * 5 + b * 3 + 7) & 0x1F);
    logits[static_cast<size_t>(winner)] = 5.0f;
    return logits;
  };
  auto target_argmax = [&](const std::vector<int32_t> &ctx) {
    auto l = target_logits(ctx);
    int32_t best = 0;
    for (int32_t i = 1; i < kVocab; ++i)
      if (l[i] > l[best])
        best = i;
    return best;
  };

  const std::vector<int32_t> prompt = {1, 2, 3, 4, 1, 2, 3};
  constexpr size_t kGenLen = 40;
  std::vector<int32_t> baseline = prompt;
  for (size_t i = 0; i < kGenLen; ++i)
    baseline.push_back(target_argmax(baseline));

  auto run_spec_mode = [&](LingerSpeculativeMode mode,
                           SpeculativeCapabilities caps,
                           SpeculativeDecoder::DraftFn provider,
                           float &out_accept_rate) {
    SpeculativeDecoder dec;
    dec.configure(mode, caps, 4);
    REQUIRE(dec.accept_rate() == 0.0f);
    if (provider)
      dec.set_draft_provider(std::move(provider));

    std::vector<int32_t> seq = prompt;
    while (seq.size() < prompt.size() + kGenLen) {
      const size_t remaining = (prompt.size() + kGenLen) - seq.size();
      const auto draft = dec.draft_candidates(seq, remaining);
      if (draft.empty()) {
        seq.push_back(target_argmax(seq));
      } else {
        std::vector<std::vector<float>> logits_rows;
        std::vector<int32_t> sim = seq;
        for (size_t i = 0; i <= draft.size(); ++i) {
          logits_rows.push_back(target_logits(sim));
          if (i < draft.size())
            sim.push_back(draft[i]);
        }
        const auto ver = dec.verify_greedy(draft, logits_rows);
        for (int32_t tok : ver.committed_tokens) {
          if (seq.size() < prompt.size() + kGenLen)
            seq.push_back(tok);
        }
      }
    }
    REQUIRE(seq == baseline);
    out_accept_rate = dec.accept_rate();
  };

  float rate_ngram = -1.0f;
  run_spec_mode(LINGER_SPECULATIVE_NGRAM, {}, nullptr, rate_ngram);
  REQUIRE(rate_ngram >= 0.0f && rate_ngram <= 1.0f);

  float rate_mtp = -1.0f;
  run_spec_mode(
      LINGER_SPECULATIVE_MTP, {true, false, false, false},
      [&](const std::vector<int32_t> &hist, size_t k) {
        std::vector<int32_t> sim = hist;
        std::vector<int32_t> out;
        for (size_t i = 0; i < k; ++i) {
          int32_t t = target_argmax(sim);
          out.push_back(t);
          sim.push_back(t);
        }
        return out;
      },
      rate_mtp);
  REQUIRE(std::fabs(rate_mtp - 1.0f) < 1e-6f);

  float rate_half = -1.0f;
  run_spec_mode(
      LINGER_SPECULATIVE_DFLASH2, {false, true, true, false},
      [&](const std::vector<int32_t> &hist, size_t k) {
        std::vector<int32_t> sim = hist;
        std::vector<int32_t> out;
        for (size_t i = 0; i < k; ++i) {
          int32_t t = target_argmax(sim);
          if (i >= 2)
            t = (t + 1) % kVocab;
          out.push_back(t);
          sim.push_back(t);
        }
        return out;
      },
      rate_half);
  REQUIRE(rate_half > 0.35f && rate_half < 0.75f);

  float rate_zero = -1.0f;
  run_spec_mode(
      LINGER_SPECULATIVE_DRAFT, {false, true, false, false},
      [&](const std::vector<int32_t> &hist, size_t k) {
        return std::vector<int32_t>(k, (target_argmax(hist) + 1) % kVocab);
      },
      rate_zero);
  REQUIRE(rate_zero == 0.0f);

  SpeculativeDecoder rej;
  rej.configure(LINGER_SPECULATIVE_DRAFT, {false, true, false, false}, 2);
  const std::vector<int32_t> d_toks = {0, 1};
  const std::vector<std::vector<float>> q_probs = {{0.8f, 0.2f}, {0.5f, 0.5f}};
  const std::vector<std::vector<float>> p_probs = {
      {0.2f, 0.8f}, {0.5f, 0.5f}, {0.1f, 0.9f}};
  const auto rres = rej.verify_rejection_sampling(d_toks, q_probs, p_probs, 42);
  REQUIRE(!rres.committed_tokens.empty());
  for (int32_t tok : rres.committed_tokens) {
    REQUIRE(tok == 0 || tok == 1);
  }
}

} // namespace

int main() {
  const auto root = fs::temp_directory_path() / "linger-v020-r2-test-root";
  fs::remove_all(root);
  fs::create_directories(root);

  test_v010_foundations_and_model_guards(root);
  test_abi_v1_v2_and_handle_lifetime(root);
#if !defined(LINGER_WITH_LLAMA)
  test_capi_end_to_end_flash_moe_engram_spec_and_park(root);
#endif
  test_lfme_packer_tamper_and_malformed_bounds(root);
  test_block_io_o_direct_preadv_and_iouring(root);
  test_les_strict_lossless_and_p13_async_teardown(root);
  test_elastic_cache_budget_p22_race_and_multithreaded_stress(root);
  test_engram_ple_and_p11_p12_p34_overflows(root);
  test_engram_iq4_nl_and_stress(root);
  test_hexagon_htp_fastrpc_circuit_breaker_and_stability(root);
  test_speculative_p16_p17_p21_and_lossless(root);

  fs::remove_all(root);
  std::puts("ALL LINGER v0.3.0 ENGINE, IQ4_NL & HEXAGON HTP TESTS PASSED");
  return 0;
}
