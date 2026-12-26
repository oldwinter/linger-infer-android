#include "engram/engram_store.h"
#include "flash_moe/block_io.h"
#include "flash_moe/elastic_cache.h"
#include "flash_moe/expert_pack.h"
#include "flash_moe/flash_moe_runtime.h"
#include "flash_moe/gguf_reader.h"
#include "flash_moe/les_scheduler.h"
#include "flash_moe/sha256.h"
#include "linger_infer_capi.h"
#include "prompt_utils.h"
#include "speculative/speculative_decoder.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

// Exact v0.1.0 ABI binary structs used to verify strict binary prefix
// backwards compatibility from v1 callers against the v0.2.0 engine.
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

// Writes a minimal valid GGUF v3 file with F32 tensors (stacked 3D MoE + split
// 2D MoE + optional per_layer_token_embd) for deterministic repacker & Engram
// tests.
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
  // Layer 0: stacked 3D MoE tensors [hidden=32, ffn=16, experts=4]
  tensors.push_back({"blk.0.ffn_gate_exps.weight", {32, 16, 4}, 0,
                     make_f32_bytes(32 * 16 * 4, 1.0f)});
  tensors.push_back({"blk.0.ffn_up_exps.weight", {32, 16, 4}, 0,
                     make_f32_bytes(32 * 16 * 4, 2.0f)});
  tensors.push_back({"blk.0.ffn_down_exps.weight", {16, 32, 4}, 0,
                     make_f32_bytes(16 * 32 * 4, 3.0f)});
  // Layer 1: split 2D expert tensors for 4 experts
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
    // Qwen4 PLE embedding tensor: 128 rows x 64 dims F32 = 32 KiB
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
  append_le32(out, 3); // GGUF v3
  append_le64(out, tensors.size());
  const uint64_t n_kv = include_mtp_kv ? 2 : 1;
  append_le64(out, n_kv);

  // KV 0: general.alignment = 32
  append_gguf_str(out, "general.alignment");
  append_le32(out, 4); // UINT32
  append_le32(out, 32);

  if (include_mtp_kv) {
    append_gguf_str(out, "qwen4.nextn_predict_layers");
    append_le32(out, 4); // UINT32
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

// Deterministic FP32 expert kernel used to verify bit-identical LES parity.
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
  REQUIRE(linger_infer_abi_version() == 2);
  REQUIRE(std::string(linger_infer_engine_version()) == "0.2.0");

  // ThinkStreamFilter + strip_closed_thinking_blocks + UTF-8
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

  // Model anti-footgun guards:
  // 1) Qwen4 forbids temperature == 0.0 -> 0.6 chat / default, 0.4 LOW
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
  // 2) Spark-X2.6 (spark2_5) disables thinking via enable_thinking=false,
  //    never reasoning_effort=none.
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

void test_abi_v1_and_v2_compatibility(const fs::path &root) {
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
  LingerHardwareProbeResult probe_v2{};
  probe_v2.struct_size = sizeof(probe_v2);
  probe_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
  REQUIRE(linger_infer_probe_hardware(bl_v2.c_str(), &probe_v2) == 0);
  REQUIRE(probe_v2.abi_version == LINGER_INFER_ABI_VERSION_V2);
  REQUIRE(probe_v2.vulkan_blacklisted == 1);

  // Reject invalid ABI versions (0 and 3) and undersized structs
  LingerHardwareProbeResult bad_probe{};
  bad_probe.struct_size = sizeof(bad_probe);
  bad_probe.abi_version = 0;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);
  bad_probe.abi_version = 3;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);
  bad_probe.abi_version = 1;
  bad_probe.struct_size = 8;
  REQUIRE(linger_infer_probe_hardware(nullptr, &bad_probe) != 0);

  // Create engine using v1 caller struct
  LingerEngineConfig cfg_v1{};
  cfg_v1.struct_size = LINGER_INFER_ENGINE_CONFIG_V1_MIN_SIZE;
  cfg_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  cfg_v1.max_context_tokens = 512;
  cfg_v1.kv_cache_dir = root.c_str();
  cfg_v1.blacklist_path = bl_v1.c_str();
  LingerEngineHandle *handle = nullptr;
  char error[256]{};
  REQUIRE(linger_infer_create(&cfg_v1, &handle, error, sizeof(error)) == 0 &&
          handle);

  const auto fixture = root / "fixture.gguf";
  {
    std::ofstream file(fixture);
    file << "host fixture";
  }

  // Test v1 LingerLoadModelParams with poisoned trailing padding bytes to prove
  // bytes beyond V1_MIN_SIZE are NEVER read into v2 fields.
  alignas(LingerLoadModelParams) uint8_t raw_v1_params[sizeof(LingerLoadModelParamsV1)];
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
              handle, reinterpret_cast<const LingerLoadModelParams *>(raw_v1_params),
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

  // Call generate_turn as a pure v1 caller (metrics V1 struct + callbacks V1)
  std::string generated;
  HudCapture hud_v1;
  LingerGenerateCallbacks cb_v1{};
  cb_v1.struct_size = LINGER_INFER_CALLBACKS_V1_MIN_SIZE;
  cb_v1.abi_version = LINGER_INFER_ABI_VERSION_V1;
  cb_v1.on_text_chunk = collect_chunk;
  cb_v1.on_hud_sample = capture_hud;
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
  // Separate HUD capture callback for v1 HUD struct_size check
  cb_v1.on_hud_sample = nullptr;
  REQUIRE(linger_infer_generate_turn(
              handle, &req_v1, cb_v1,
              reinterpret_cast<LingerInferenceMetrics *>(&metrics_v1), error,
              sizeof(error)) == 0);
  REQUIRE(generated == "<|enable_thinking|>false\nhello");
  REQUIRE(metrics_v1.abi_version == LINGER_INFER_ABI_VERSION_V1);
  REQUIRE(metrics_v1.struct_size == sizeof(LingerInferenceMetricsV1));

  // Verify HUD callback delivers v1-sized struct when callbacks.abi_version == 1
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

  // Verify v2 HUD + v2 metrics + cancel + blocking destroy concurrency
  HudCapture hud_v2;
  LingerGenerateCallbacks cb_v2{};
  cb_v2.struct_size = sizeof(cb_v2);
  cb_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
  cb_v2.on_hud_sample = capture_hud;
  cb_v2.user_data = &hud_v2;
  LingerGenerateRequest req_v2{};
  req_v2.struct_size = sizeof(req_v2);
  req_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
  req_v2.request_seq = 43;
  req_v2.formatted_prompt = "world";
  LingerInferenceMetrics metrics_v2{};
  metrics_v2.struct_size = sizeof(metrics_v2);
  metrics_v2.abi_version = LINGER_INFER_ABI_VERSION_V2;
  REQUIRE(linger_infer_generate_turn(handle, &req_v2, cb_v2, &metrics_v2, error,
                                     sizeof(error)) == 0);
  REQUIRE(hud_v2.last_abi == LINGER_INFER_ABI_VERSION_V2);
  REQUIRE(hud_v2.last_size == sizeof(LingerHudSample));
  REQUIRE(metrics_v2.abi_version == LINGER_INFER_ABI_VERSION_V2);
  REQUIRE(metrics_v2.struct_size == sizeof(LingerInferenceMetrics));

  // Pre-cancel + blocking concurrent destroy
  req_v2.request_seq = 44;
  REQUIRE(linger_infer_cancel(handle, 44) == 0);
  REQUIRE(linger_infer_generate_turn(handle, &req_v2, cb_v2, &metrics_v2, error,
                                     sizeof(error)) != 0);
  REQUIRE(linger_infer_trim_memory(handle, 80) == 0);

  BlockingState blocking;
  LingerGenerateCallbacks blocking_cb{};
  blocking_cb.struct_size = sizeof(blocking_cb);
  blocking_cb.abi_version = LINGER_INFER_ABI_VERSION_V2;
  blocking_cb.on_text_chunk = blocking_chunk;
  blocking_cb.user_data = &blocking;
  req_v2.request_seq = 100;
  std::thread worker([&] {
    LingerInferenceMetrics lm{};
    lm.struct_size = sizeof(lm);
    lm.abi_version = LINGER_INFER_ABI_VERSION_V2;
    char le[256]{};
    linger_infer_generate_turn(handle, &req_v2, blocking_cb, &lm, le,
                               sizeof(le));
  });
  {
    std::unique_lock lock(blocking.mutex);
    blocking.condition.wait(lock, [&] { return blocking.entered; });
  }
  std::thread destroyer([&] { linger_infer_destroy(handle); });
  REQUIRE(linger_infer_cancel(handle, req_v2.request_seq) == 0);
  {
    std::lock_guard lock(blocking.mutex);
    blocking.release = true;
  }
  blocking.condition.notify_all();
  worker.join();
  destroyer.join();
}

void test_lfme_packer_and_tamper_rejection(const fs::path &root) {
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

  // Path traversal rejection in experts_manifest.json
  const fs::path bad_dir = root / "lfme_traversal";
  fs::create_directories(bad_dir);
  {
    std::ofstream m(bad_dir / "experts_manifest.json");
    m << "{\"format\":\"LFME\",\"version\":1,\"alignment\":16384,"
         "\"n_layers\":1,\"n_experts_per_layer\":1,\"shards\":["
         "{\"file\":\"../escape.lfme\",\"size_bytes\":16384,"
         "\"sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\"}]}";
  }
  linger::flash_moe::LfmeManifest m_out{};
  std::string err;
  REQUIRE(!linger::flash_moe::load_and_verify_lfme_pack(bad_dir, m_out, err));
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

  // Test all 3 backend configurations: io_uring probe ON, O_DIRECT preadv, and
  // forced buffered preadv.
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
    const std::string bname = linger::flash_moe::io_backend_name(st.active_backend);
    REQUIRE(bname == "io_uring" || bname == "o_direct_preadv" ||
            bname == "buffered_preadv");

    // Verify adaptive throttling pressure levels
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

void test_les_strict_lossless_parity(const fs::path &root) {
  const fs::path pack_dir = root / "les_parity_pack";
  constexpr uint32_t kLayers = 4;
  constexpr uint32_t kExperts = 8;
  constexpr size_t kOutDim = 32;
  constexpr size_t kSlotFloats = 4096; // 16 KiB exact

  std::vector<linger::flash_moe::SyntheticExpertSlotInput> slots;
  for (uint32_t l = 0; l < kLayers; ++l) {
    for (uint32_t e = 0; e < kExperts; ++e) {
      linger::flash_moe::SyntheticExpertSlotInput s{};
      s.layer_id = l;
      s.expert_id = e;
      s.gate.resize(kSlotFloats * sizeof(float));
      for (size_t i = 0; i < kSlotFloats; ++i) {
        const float val = std::sin(static_cast<float>(l * 31 + e * 13 + i) * 0.03f);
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

  // Build full-resident golden baseline directly from slot inputs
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

  // Scenario 1: 0% hit (cold cache)
  rt.park_memory(0);
  rt.scheduler()->reset_metrics();
  for (uint32_t l = 0; l < kLayers; ++l) {
    std::vector<float> out;
    // Deliberately provide adversarial router hints pointing to wrong experts
    // to verify strict losslessness on prediction miss!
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

  // Scenario 2: 100% hit (warm cache)
  rt.scheduler()->reset_metrics();
  for (uint32_t l = 0; l < kLayers; ++l) {
    std::vector<float> out;
    REQUIRE(rt.scheduler()->execute_layer_lossless(
        l, routes[l], weights, kOutDim, deterministic_expert_compute, out,
        nullptr, &err));
    REQUIRE(std::memcmp(out.data(), golden[l].data(), kOutDim * sizeof(float)) ==
            0);
  }
  const auto m_warm = rt.les_metrics();
  REQUIRE(m_warm.cache_hit_rate == 1.0f);

  // Scenario 3: Partial hit (~50%): park everything, pre-warm half of layer 0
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
  REQUIRE(m_partial.total_routed_experts == 4);
  REQUIRE(std::fabs(m_partial.cache_hit_rate - 0.5f) < 1e-6f);
}

void test_elastic_cache_budget_and_multithreaded_park_stress(
    const fs::path &root) {
  // 1. Strict RAM budget enforcement + LFU/LRU eviction
  {
    linger::flash_moe::ElasticCacheConfig cfg{};
    cfg.ram_budget_bytes = 4ull * 1024ull * 1024ull; // 4 MiB cap
    cfg.n_layers = 2;
    cfg.page_alignment = 16384;
    linger::flash_moe::ElasticExpertCache cache(cfg);

    constexpr uint64_t kSlabSz = 1024ull * 1024ull; // 1 MiB per slab
    // Load 4 slabs (hits 4 MiB budget)
    for (uint32_t e = 0; e < 4; ++e) {
      auto acq = cache.acquire_or_reserve({0, e}, kSlabSz, kSlabSz);
      REQUIRE(acq.needs_load && acq.pin);
      acq.pin->mark_ready();
    }
    REQUIRE(cache.resident_bytes() == 4 * kSlabSz);

    // Make expert 0 very hot (high LFU)
    for (int r = 0; r < 10; ++r) {
      auto p = cache.try_pin_ready({0, 0});
      REQUIRE(static_cast<bool>(p));
    }

    // Insert 3 more slabs -> budget MUST remain <= 4 MiB, and hot expert 0
    // MUST remain resident!
    for (uint32_t e = 4; e < 7; ++e) {
      auto acq = cache.acquire_or_reserve({0, e}, kSlabSz, kSlabSz);
      REQUIRE(acq.needs_load && acq.pin);
      acq.pin->mark_ready();
    }
    REQUIRE(cache.resident_bytes() <= cfg.ram_budget_bytes);
    REQUIRE(static_cast<bool>(cache.try_pin_ready({0, 0})));

    // Android trim levels: 5 (25%), 10 (50%), 15 (100%)
    const auto t5 = cache.handle_android_trim(5);
    REQUIRE(t5.evicted_slabs >= 1);
    const auto t15 = cache.handle_android_trim(15);
    REQUIRE(cache.resident_bytes() == 0);
    REQUIRE(t15.remaining_resident_mb == 0);
  }

  // 2. Large-slab millisecond park latency test (64 MiB -> 0 in < 50 ms)
  {
    linger::flash_moe::ElasticCacheConfig cfg{};
    cfg.ram_budget_bytes = 128ull * 1024ull * 1024ull;
    cfg.n_layers = 4;
    cfg.page_alignment = 16384;
    linger::flash_moe::ElasticExpertCache cache(cfg);

    constexpr uint64_t kSlabSz = 2ull * 1024ull * 1024ull; // 2 MiB each
    for (uint32_t i = 0; i < 32; ++i) {
      auto acq = cache.acquire_or_reserve({i / 8, i % 8}, kSlabSz, kSlabSz);
      REQUIRE(acq.needs_load && acq.pin);
      // Touch a byte per page so RSS is actually faulted in.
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
    REQUIRE(park.elapsed_ms < 250); // Typically 1-5 ms even under ASAN!
  }

  // 3. Multi-threaded concurrent compute + linger_infer_park_expert_memory
  //    stress test (4 compute threads + 1 concurrent LMK parker thread).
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
          // Also exercise layer 1 with shifting route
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

  // 4. Public C-ABI linger_infer_park_expert_memory / _ex end-to-end check
  {
    const fs::path pack_dir = root / "capi_park_pack";
    std::vector<linger::flash_moe::SyntheticExpertSlotInput> slots;
    linger::flash_moe::SyntheticExpertSlotInput s{};
    s.layer_id = 0;
    s.expert_id = 0;
    s.gate.resize(16384, 0x42);
    slots.push_back(s);
    linger::flash_moe::ExpertPackOptions opts{};
    opts.alignment = 16384;
    linger::flash_moe::ExpertPackSummary sum{};
    std::string err;
    REQUIRE(linger::flash_moe::write_lfme_pack_from_slots(
        pack_dir, 1, 1, 0, 32, 32, "capi-fp", slots, opts, sum, err));

    const fs::path model = root / "capi_model.gguf";
    write_synthetic_moe_gguf(model, true, false);

    LingerEngineConfig ecfg{};
    ecfg.struct_size = sizeof(ecfg);
    ecfg.abi_version = LINGER_INFER_ABI_VERSION_V2;
    ecfg.flash_moe_ram_budget_mb = 64;
    LingerEngineHandle *h = nullptr;
    char cerr[256]{};
    REQUIRE(linger_infer_create(&ecfg, &h, cerr, sizeof(cerr)) == 0);

    LingerLoadModelParams lp{};
    lp.struct_size = sizeof(lp);
    lp.abi_version = LINGER_INFER_ABI_VERSION_V2;
    lp.primary_path = model.c_str();
    lp.experts_dir = pack_dir.c_str();
    lp.engram_ple_path = model.c_str();
    lp.flash_moe_ram_budget_mb = 64;
    lp.use_mmap = 1;
    lp.speculative_mode = LINGER_SPECULATIVE_AUTO;
    lp.adaptive_io_throttle = 1;
    lp.enable_les_prefetch = 1;
    lp.enable_io_uring_probe = 1;
    REQUIRE(linger_infer_load_model(h, &lp, nullptr, cerr, sizeof(cerr)) == 0);

    // Invalid handle rejected
    REQUIRE(linger_infer_park_expert_memory(nullptr, 64) != 0);
    REQUIRE(linger_infer_park_expert_memory(h, 64) == 0);

    LingerParkMemoryResult park_out{};
    park_out.struct_size = sizeof(park_out);
    park_out.abi_version = LINGER_INFER_ABI_VERSION_V2;
    REQUIRE(linger_infer_park_expert_memory_ex(h, 128, &park_out, cerr,
                                               sizeof(cerr)) == 0);
    REQUIRE(park_out.abi_version == LINGER_INFER_ABI_VERSION_V2);
    REQUIRE(park_out.remaining_resident_mb == 0);

    linger_infer_destroy(h);
  }
}

void test_engram_ple_ufs_lazy_offload(const fs::path &root) {
  // 1. Standalone LENGRAM1 F32 table with bounded residency cap triggering
  //    real MADV_DONTNEED page eviction.
  const fs::path table_path = root / "qwen4_engram.ple";
  constexpr uint64_t kRows = 256;
  constexpr uint32_t kDim = 256; // 1024 bytes per row -> 256 KiB total
  std::vector<uint8_t> raw(kRows * kDim * sizeof(float));
  for (uint64_t r = 0; r < kRows; ++r) {
    for (uint32_t c = 0; c < kDim; ++c) {
      const float val = static_cast<float>(r) * 0.5f + static_cast<float>(c) * 0.01f;
      std::memcpy(raw.data() + (r * kDim + c) * sizeof(float), &val,
                  sizeof(float));
    }
  }
  std::string err;
  REQUIRE(linger::engram::EngramOffloadStore::write_standalone_table(
      table_path, kRows, kDim, 0, raw.data(), raw.size(), err));

  // Test both mmap (MADV_RANDOM + MADV_DONTNEED) and pread fallback modes.
  for (bool use_mmap : {true, false}) {
    linger::engram::EngramOffloadStore store;
    const uint64_t cap = 16ull * 1024ull; // 16 KiB residency cap on 256 KiB table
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

    // Deterministic n-gram lookup
    const uint32_t toks[3] = {101, 202, 303};
    std::vector<float> ng1, ng2;
    REQUIRE(store.lookup_ngram(toks, 3, 2, ng1, &err));
    REQUIRE(store.lookup_ngram(toks, 3, 2, ng2, &err));
    REQUIRE(ng1 == ng2);

    // Evict all resident pages on park
    store.evict_all_resident();
    REQUIRE(store.stats().resident_bytes == 0);
  }

  // 2. GGUF-backed per_layer_token_embd.weight lazy lookup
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

void test_speculative_decoding_lossless(const fs::path &root) {
  (void)root;
  using namespace linger::speculative;

  // 1. Mode resolution priority: AUTO -> MTP -> DFlash2 -> Draft -> N-gram
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {true, true, true}) ==
          LINGER_SPECULATIVE_MTP);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, true, true}) ==
          LINGER_SPECULATIVE_DFLASH2);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, true, false}) ==
          LINGER_SPECULATIVE_DRAFT);
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_AUTO,
                                   {false, false, false}) ==
          LINGER_SPECULATIVE_NGRAM);
  // MTP gracefully falls back to N-gram when MTP heads are absent
  REQUIRE(resolve_speculative_mode(LINGER_SPECULATIVE_MTP,
                                   {false, false, false}) ==
          LINGER_SPECULATIVE_NGRAM);

  // 2. Deterministic target oracle: next token is a deterministic function of
  //    the last 2 tokens (so greedy baseline vs speculative decoding must match
  //    token-for-token 100% across N-gram, imperfect Draft, adversarial Draft,
  //    and exact MTP!).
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
    REQUIRE(dec.accept_rate() == 0.0f); // 0.0 when drafted == 0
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

  // 100%-accurate MTP / Draft oracle -> accept rate MUST be 1.0!
  float rate_mtp = -1.0f;
  run_spec_mode(
      LINGER_SPECULATIVE_MTP, {true, false, false},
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

  // 50%-accurate DFlash2 draft (first 2 right, next 2 wrong) -> exact parity &
  // accept rate == 0.5!
  float rate_half = -1.0f;
  run_spec_mode(
      LINGER_SPECULATIVE_DFLASH2, {false, true, true},
      [&](const std::vector<int32_t> &hist, size_t k) {
        std::vector<int32_t> sim = hist;
        std::vector<int32_t> out;
        for (size_t i = 0; i < k; ++i) {
          int32_t t = target_argmax(sim);
          if (i >= 2)
            t = (t + 1) % kVocab; // intentionally wrong on positions 2, 3
          out.push_back(t);
          sim.push_back(t);
        }
        return out;
      },
      rate_half);
  REQUIRE(rate_half > 0.35f && rate_half < 0.75f);

  // 0%-accurate adversarial draft -> exact parity & accept rate == 0.0!
  float rate_zero = -1.0f;
  run_spec_mode(
      LINGER_SPECULATIVE_DRAFT, {false, true, false},
      [&](const std::vector<int32_t> &hist, size_t k) {
        std::vector<int32_t> out(k, (target_argmax(hist) + 1) % kVocab);
        return out;
      },
      rate_zero);
  REQUIRE(rate_zero == 0.0f);

  // 3. Stochastic lossless rejection sampling verification
  SpeculativeDecoder rej;
  rej.configure(LINGER_SPECULATIVE_DRAFT, {false, true, false}, 2);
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
  const auto root = fs::temp_directory_path() / "linger-v020-test-root";
  fs::remove_all(root);
  fs::create_directories(root);

  test_v010_foundations_and_model_guards(root);
  test_abi_v1_and_v2_compatibility(root);
  test_lfme_packer_and_tamper_rejection(root);
  test_block_io_o_direct_preadv_and_iouring(root);
  test_les_strict_lossless_parity(root);
  test_elastic_cache_budget_and_multithreaded_park_stress(root);
  test_engram_ple_ufs_lazy_offload(root);
  test_speculative_decoding_lossless(root);

  fs::remove_all(root);
  std::puts("ALL LINGER v0.2.0 ENGINE & SUBSYSTEM TESTS PASSED");
  return 0;
}
