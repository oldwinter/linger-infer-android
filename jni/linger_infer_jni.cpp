#include "linger_infer_capi.h"

#if defined(__ANDROID__)

#include <jni.h>

#include <atomic>
#include <cmath>
#include <string>
#include <string_view>

namespace {

std::u16string utf8_to_utf16(std::string_view input) {
  std::u16string output;
  for (size_t index = 0; index < input.size();) {
    const unsigned char first = static_cast<unsigned char>(input[index]);
    uint32_t codepoint = 0;
    size_t width = 1;
    if (first < 0x80) {
      codepoint = first;
    } else if (first >= 0xC2 && first <= 0xDF) {
      width = 2;
      codepoint = first & 0x1F;
    } else if (first >= 0xE0 && first <= 0xEF) {
      width = 3;
      codepoint = first & 0x0F;
    } else if (first >= 0xF0 && first <= 0xF4) {
      width = 4;
      codepoint = first & 0x07;
    } else {
      output.push_back(0xFFFD);
      ++index;
      continue;
    }
    if (index + width > input.size()) {
      output.push_back(0xFFFD);
      break;
    }
    bool valid = true;
    for (size_t offset = 1; offset < width; ++offset) {
      const unsigned char byte =
          static_cast<unsigned char>(input[index + offset]);
      if ((byte & 0xC0) != 0x80)
        valid = false;
      codepoint = (codepoint << 6) | (byte & 0x3F);
    }
    if ((width == 3 &&
         (codepoint < 0x800 || (codepoint > 0xD7FF && codepoint < 0xE000))) ||
        (width == 4 && (codepoint < 0x10000 || codepoint > 0x10FFFF)))
      valid = false;
    if (!valid) {
      output.push_back(0xFFFD);
      ++index;
      continue;
    }
    if (codepoint <= 0xFFFF) {
      output.push_back(static_cast<char16_t>(codepoint));
    } else {
      codepoint -= 0x10000;
      output.push_back(static_cast<char16_t>(0xD800 | (codepoint >> 10)));
      output.push_back(static_cast<char16_t>(0xDC00 | (codepoint & 0x3FF)));
    }
    index += width;
  }
  return output;
}

jstring new_java_string(JNIEnv *env, std::string_view value) {
  const std::u16string utf16 = utf8_to_utf16(value);
  return env->NewString(reinterpret_cast<const jchar *>(utf16.data()),
                        static_cast<jsize>(utf16.size()));
}

std::string json_escape(std::string_view value) {
  std::string escaped;
  for (const unsigned char byte : value) {
    switch (byte) {
    case '"':
      escaped += "\\\"";
      break;
    case '\\':
      escaped += "\\\\";
      break;
    case '\n':
      escaped += "\\n";
      break;
    case '\r':
      escaped += "\\r";
      break;
    case '\t':
      escaped += "\\t";
      break;
    default:
      if (byte < 0x20)
        escaped += "?";
      else
        escaped.push_back(static_cast<char>(byte));
      break;
    }
  }
  return escaped;
}

bool finite_double(double value) { return std::isfinite(value); }

std::string finite_number(double value) {
  return finite_double(value) ? std::to_string(value) : "0.0";
}

uint64_t session_key(std::string_view value) {
  uint64_t hash = 1469598103934665603ull;
  for (const unsigned char byte : value) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  return hash;
}

std::string format_probe_json(const LingerHardwareProbeResult &result) {
  return "{\"cpu_isa\":\"" + json_escape(result.cpu_isa) +
         "\",\"vulkan_device\":\"" + json_escape(result.vulkan_device_name) +
         "\",\"vulkan_available\":" +
         std::to_string(result.vulkan_available ? 1 : 0) +
         ",\"vulkan_blacklisted\":" +
         std::to_string(result.vulkan_blacklisted ? 1 : 0) +
         ",\"recommended_cpu_threads\":" +
         std::to_string(result.recommended_cpu_threads) +
         ",\"active_backend\":\"" + json_escape(result.active_backend) +
         "\",\"htp_available\":" +
         std::to_string(result.htp_available ? 1 : 0) +
         ",\"htp_safe_mode_tripped\":" +
         std::string(result.htp_safe_mode_tripped ? "true" : "false") +
         ",\"htp_arch_detected\":\"" +
         json_escape(result.htp_arch_detected) +
         "\",\"htp_soc_name\":\"" + json_escape(result.htp_soc_name) +
         "\",\"htp_vtcm_mb\":" + std::to_string(result.htp_vtcm_mb) +
         ",\"htp_hvx_count\":" + std::to_string(result.htp_hvx_count) +
         ",\"htp_dma64_supported\":" +
         std::string(result.htp_dma64_supported ? "true" : "false") +
         ",\"htp_multi_session_supported\":" +
         std::string(result.htp_multi_session_supported ? "true" : "false") +
         "}";
}

struct CallbackState {
  JavaVM *vm = nullptr;
  jobject callback = nullptr;
  jmethodID text = nullptr;
  jmethodID thought = nullptr;
  jmethodID hud = nullptr;
  LingerEngineHandle *handle = nullptr;
  uint64_t sequence = 0;
  std::atomic<bool> failed{false};
};

bool get_string(JNIEnv *env, jstring value, std::string &output) {
  output.clear();
  if (env->ExceptionCheck()) {
    return false;
  }
  if (value == nullptr) {
    return true;
  }

  const char *chars = env->GetStringUTFChars(value, nullptr);
  if (env->ExceptionCheck() || chars == nullptr) {
    return false;
  }
  output.assign(chars);
  env->ReleaseStringUTFChars(value, chars);
  return !env->ExceptionCheck();
}

void throw_error(JNIEnv *env, const char *message) {
  if (env->ExceptionCheck()) {
    return;
  }
  jclass exception_class = env->FindClass("java/lang/IllegalStateException");
  if (exception_class != nullptr) {
    env->ThrowNew(exception_class,
                  message == nullptr ? "linger inference failed" : message);
    env->DeleteLocalRef(exception_class);
  }
}

JNIEnv *attach(JavaVM *vm, bool &attached) {
  attached = false;
  JNIEnv *env = nullptr;
  if (vm == nullptr ||
      vm->GetEnv(reinterpret_cast<void **>(&env), JNI_VERSION_1_6) == JNI_OK) {
    return env;
  }
  if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
    return nullptr;
  }
  attached = true;
  return env;
}

void detach(JavaVM *vm, bool attached) {
  if (attached && vm != nullptr) {
    vm->DetachCurrentThread();
  }
}

void callback_text(const char *text, size_t length, void *user,
                   jmethodID method) {
  auto *state = static_cast<CallbackState *>(user);
  if (state == nullptr || method == nullptr || state->failed.load()) {
    return;
  }

  bool attached = false;
  JNIEnv *env = attach(state->vm, attached);
  if (env == nullptr) {
    state->failed = true;
    return;
  }
  if (env->PushLocalFrame(4) != JNI_OK) {
    state->failed = true;
    detach(state->vm, attached);
    return;
  }

  const std::string value(text == nullptr ? "" : text, length);
  jstring chunk = new_java_string(env, value);
  if (chunk == nullptr || env->ExceptionCheck()) {
    state->failed = true;
  } else {
    env->CallVoidMethod(state->callback, method, chunk);
    if (env->ExceptionCheck()) {
      state->failed = true;
    }
  }
  env->PopLocalFrame(nullptr);
  if (state->failed.load()) {
    linger_infer_cancel(state->handle, state->sequence);
  }
  detach(state->vm, attached);
}

void on_text(const char *text, size_t length, void *user) {
  auto *state = static_cast<CallbackState *>(user);
  callback_text(text, length, user, state == nullptr ? nullptr : state->text);
}

void on_thought(const char *text, size_t length, void *user) {
  auto *state = static_cast<CallbackState *>(user);
  callback_text(text, length, user,
                state == nullptr ? nullptr : state->thought);
}

void on_hud(const LingerHudSample *sample, void *user) {
  auto *state = static_cast<CallbackState *>(user);
  if (state == nullptr || state->failed.load()) {
    return;
  }

  bool attached = false;
  JNIEnv *env = attach(state->vm, attached);
  if (env == nullptr) {
    state->failed = true;
    return;
  }
  if (env->PushLocalFrame(4) != JNI_OK) {
    state->failed = true;
    detach(state->vm, attached);
    return;
  }

  std::string json = "{}";
  if (sample != nullptr) {
    const bool has_v2 =
        sample->struct_size >= LINGER_INFER_HUD_SAMPLE_V2_MIN_SIZE;
    const float io_stall_ms = has_v2 ? sample->io_stall_ms : 0.0f;
    const uint32_t resident_experts_mb =
        has_v2 ? sample->resident_experts_mb : 0u;
    const float spec_accept_rate = has_v2 ? sample->spec_accept_rate : 0.0f;

    json =
        "{\"phase\":" + std::to_string(sample->phase) +
        ",\"ttft_ms\":" + std::to_string(sample->ttft_ms) +
        ",\"prefill_tok_per_sec\":" +
        finite_number(sample->prefill_tok_per_sec) +
        ",\"decode_tok_per_sec\":" + finite_number(sample->decode_tok_per_sec) +
        ",\"prompt_tokens\":" + std::to_string(sample->prompt_tokens) +
        ",\"generated_tokens\":" + std::to_string(sample->generated_tokens) +
        ",\"context_capacity_tokens\":" +
        std::to_string(sample->context_capacity_tokens) +
        ",\"rss_mb\":" + std::to_string(sample->rss_mb) +
        ",\"kv_cache_mb\":" + std::to_string(sample->kv_cache_mb) +
        ",\"active_backend_detail\":\"" +
        json_escape(sample->active_backend_detail) +
        "\",\"flash_moe_cache_hit_rate\":" +
        finite_number(sample->flash_moe_cache_hit_rate) +
        ",\"io_stall_ms\":" + finite_number(io_stall_ms) +
        ",\"resident_experts_mb\":" + std::to_string(resident_experts_mb) +
        ",\"spec_accept_rate\":" + finite_number(spec_accept_rate) + "}";
  }

  jstring value = new_java_string(env, json);
  if (value == nullptr || env->ExceptionCheck()) {
    state->failed = true;
  } else {
    env->CallVoidMethod(state->callback, state->hud, value);
    if (env->ExceptionCheck()) {
      state->failed = true;
    }
  }
  env->PopLocalFrame(nullptr);
  if (state->failed.load()) {
    linger_infer_cancel(state->handle, state->sequence);
  }
  detach(state->vm, attached);
}

int error_result(JNIEnv *env, int result, const char *error) {
  if (result != 0) {
    throw_error(env, error);
  }
  return result;
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_abiVersion(
    JNIEnv *, jclass) {
  return static_cast<jint>(linger_infer_abi_version());
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_engineVersion(
    JNIEnv *env, jclass) {
  return new_java_string(env, linger_infer_engine_version());
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_probeHardware(
    JNIEnv *env, jclass, jstring blacklist) {
  std::string path;
  if (!get_string(env, blacklist, path)) {
    return nullptr;
  }

  LingerHardwareProbeResult result{};
  result.struct_size = sizeof(result);
  result.abi_version = LINGER_INFER_ABI_VERSION;
  if (linger_infer_probe_hardware(path.empty() ? nullptr : path.c_str(),
                                  &result) != 0) {
    throw_error(env, "hardware probe failed");
    return nullptr;
  }

  return new_java_string(env, format_probe_json(result));
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_probeHardwareV3(
    JNIEnv *env, jclass, jstring blacklist, jstring htp_runtime_dir) {
  std::string path;
  std::string htp_dir;
  if (!get_string(env, blacklist, path) ||
      !get_string(env, htp_runtime_dir, htp_dir)) {
    return nullptr;
  }

  LingerHardwareProbeResult result{};
  result.struct_size = sizeof(result);
  result.abi_version = LINGER_INFER_ABI_VERSION;
  if (linger_infer_probe_hardware_ex(
          path.empty() ? nullptr : path.c_str(),
          htp_dir.empty() ? nullptr : htp_dir.c_str(), &result) != 0) {
    throw_error(env, "hardware probe v3 failed");
    return nullptr;
  }

  return new_java_string(env, format_probe_json(result));
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_resetHtpSafeMode(
    JNIEnv *env, jclass, jstring htp_runtime_dir) {
  std::string htp_dir;
  if (!get_string(env, htp_runtime_dir, htp_dir)) {
    return -1;
  }
  return linger_infer_reset_htp_safe_mode(htp_dir.empty() ? nullptr
                                                          : htp_dir.c_str());
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_create(
    JNIEnv *env, jclass, jstring cache, jstring blacklist) {
  std::string cache_path;
  std::string blacklist_path;
  if (!get_string(env, cache, cache_path) ||
      !get_string(env, blacklist, blacklist_path)) {
    return 0;
  }

  LingerEngineConfig config{};
  config.struct_size = sizeof(config);
  config.abi_version = LINGER_INFER_ABI_VERSION;
  config.kv_cache_dir = cache_path.empty() ? nullptr : cache_path.c_str();
  config.blacklist_path =
      blacklist_path.empty() ? nullptr : blacklist_path.c_str();
  config.kv_cache_quant = LINGER_KV_Q8_0;

  LingerEngineHandle *handle = nullptr;
  char error[512]{};
  const int result =
      linger_infer_create(&config, &handle, error, sizeof(error));
  if (result != 0) {
    throw_error(env, error);
    return 0;
  }
  return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_createV3(
    JNIEnv *env, jclass, jstring cache, jstring blacklist,
    jstring htp_runtime_dir) {
  std::string cache_path;
  std::string blacklist_path;
  std::string htp_dir;
  if (!get_string(env, cache, cache_path) ||
      !get_string(env, blacklist, blacklist_path) ||
      !get_string(env, htp_runtime_dir, htp_dir)) {
    return 0;
  }

  LingerEngineConfig config{};
  config.struct_size = sizeof(config);
  config.abi_version = LINGER_INFER_ABI_VERSION;
  config.kv_cache_dir = cache_path.empty() ? nullptr : cache_path.c_str();
  config.blacklist_path =
      blacklist_path.empty() ? nullptr : blacklist_path.c_str();
  config.kv_cache_quant = LINGER_KV_Q8_0;
  config.htp_runtime_dir = htp_dir.empty() ? nullptr : htp_dir.c_str();

  LingerEngineHandle *handle = nullptr;
  char error[512]{};
  const int result =
      linger_infer_create(&config, &handle, error, sizeof(error));
  if (result != 0) {
    throw_error(env, error);
    return 0;
  }
  return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_loadModel(
    JNIEnv *env, jclass, jlong native_handle, jstring model, jstring mmproj,
    jint context, jint threads, jint accelerator, jint kv_quant,
    jint vision_resolution) {
  std::string model_path;
  std::string mmproj_path;
  if (!get_string(env, model, model_path) ||
      !get_string(env, mmproj, mmproj_path)) {
    return -1;
  }
  if (context < 0 || threads < 0 || accelerator < 0 || kv_quant < 0 ||
      vision_resolution < 0) {
    throw_error(env, "loadModel arguments must be non-negative");
    return -1;
  }

  LingerLoadModelParams params{};
  params.struct_size = sizeof(params);
  params.abi_version = LINGER_INFER_ABI_VERSION;
  params.primary_path = model_path.c_str();
  params.mmproj_path = mmproj_path.empty() ? nullptr : mmproj_path.c_str();
  params.max_context_tokens = static_cast<uint32_t>(context);
  params.cpu_threads = static_cast<uint32_t>(threads);
  params.accelerator = static_cast<LingerAccelerator>(accelerator);
  params.kv_cache_quant = static_cast<LingerKvCacheQuant>(kv_quant);
  params.use_mmap = 1;
  params.vision_resolution = static_cast<uint32_t>(vision_resolution);
  params.speculative_mode = LINGER_SPECULATIVE_NONE;
  params.adaptive_io_throttle = 1;
  params.enable_les_prefetch = 1;
  params.enable_io_uring_probe = 1;

  LingerLoadModelResult loaded{};
  loaded.struct_size = sizeof(loaded);
  loaded.abi_version = LINGER_INFER_ABI_VERSION;
  char error[512]{};
  const int result = linger_infer_load_model(
      reinterpret_cast<LingerEngineHandle *>(native_handle), &params, &loaded,
      error, sizeof(error));
  return error_result(env, result, error);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_loadModelV2(
    JNIEnv *env, jclass, jlong native_handle, jstring model, jstring mmproj,
    jstring engram_ple, jstring draft_model, jstring experts_dir, jint context,
    jint threads, jint accelerator, jint kv_quant,
    jint flash_moe_ram_budget_mb, jboolean use_mmap, jint speculative_mode,
    jstring htp_runtime_dir, jint vision_resolution) {
  std::string model_path;
  std::string mmproj_path;
  std::string engram_ple_path;
  std::string draft_model_path;
  std::string experts_dir_path;
  std::string htp_dir_path;
  if (!get_string(env, model, model_path) ||
      !get_string(env, mmproj, mmproj_path) ||
      !get_string(env, engram_ple, engram_ple_path) ||
      !get_string(env, draft_model, draft_model_path) ||
      !get_string(env, experts_dir, experts_dir_path) ||
      !get_string(env, htp_runtime_dir, htp_dir_path)) {
    return -1;
  }
  if (context < 0 || threads < 0 || accelerator < 0 || kv_quant < 0 ||
      flash_moe_ram_budget_mb < 0 || speculative_mode < 0 ||
      vision_resolution < 0) {
    throw_error(env, "loadModelV2 arguments must be non-negative");
    return -1;
  }

  LingerLoadModelParams params{};
  params.struct_size = sizeof(params);
  params.abi_version = LINGER_INFER_ABI_VERSION;
  params.primary_path = model_path.c_str();
  params.mmproj_path = mmproj_path.empty() ? nullptr : mmproj_path.c_str();
  params.engram_ple_path =
      engram_ple_path.empty() ? nullptr : engram_ple_path.c_str();
  params.draft_path =
      draft_model_path.empty() ? nullptr : draft_model_path.c_str();
  params.experts_dir =
      experts_dir_path.empty() ? nullptr : experts_dir_path.c_str();
  params.accelerator = static_cast<LingerAccelerator>(accelerator);
  params.max_context_tokens = static_cast<uint32_t>(context);
  params.cpu_threads = static_cast<uint32_t>(threads);
  params.kv_cache_quant = static_cast<LingerKvCacheQuant>(kv_quant);
  params.flash_moe_ram_budget_mb =
      static_cast<uint32_t>(flash_moe_ram_budget_mb);
  params.use_mmap = use_mmap == JNI_TRUE ? 1 : 0;
  params.htp_runtime_dir =
      htp_dir_path.empty() ? nullptr : htp_dir_path.c_str();
  params.vision_resolution = static_cast<uint32_t>(vision_resolution);
  params.speculative_mode =
      static_cast<LingerSpeculativeMode>(speculative_mode);
  params.adaptive_io_throttle = 1;
  params.enable_les_prefetch = 1;
  params.enable_io_uring_probe = 1;

  LingerLoadModelResult loaded{};
  loaded.struct_size = sizeof(loaded);
  loaded.abi_version = LINGER_INFER_ABI_VERSION;
  char error[512]{};
  const int result = linger_infer_load_model(
      reinterpret_cast<LingerEngineHandle *>(native_handle), &params, &loaded,
      error, sizeof(error));
  return error_result(env, result, error);
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_parkExpertMemory(
    JNIEnv *env, jclass, jlong native_handle, jint target_free_mb) {
  if (target_free_mb < 0) {
    throw_error(env, "targetFreeMb must be non-negative");
    return nullptr;
  }
  LingerParkMemoryResult park{};
  park.struct_size = sizeof(park);
  park.abi_version = LINGER_INFER_ABI_VERSION;
  char error[512]{};
  const int rc = linger_infer_park_expert_memory_ex(
      reinterpret_cast<LingerEngineHandle *>(native_handle),
      static_cast<uint32_t>(target_free_mb), &park, error, sizeof(error));
  if (rc != 0) {
    const std::string fail_json =
        "{\"ok\":false,\"error\":\"" + json_escape(error) + "\"}";
    return new_java_string(env, fail_json);
  }
  const std::string json =
      "{\"ok\":true,\"freed_mb\":" + std::to_string(park.freed_mb) +
      ",\"remaining_resident_mb\":" +
      std::to_string(park.remaining_resident_mb) +
      ",\"elapsed_ms\":" + std::to_string(park.elapsed_ms) +
      ",\"evicted_slabs\":" + std::to_string(park.evicted_slabs) +
      ",\"deferred_pinned_slabs\":" +
      std::to_string(park.deferred_pinned_slabs) + "}";
  return new_java_string(env, json);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_generateTurn(
    JNIEnv *env, jclass, jlong native_handle, jlong sequence,
    jstring session_id, jstring prompt, jint thinking, jfloat temperature,
    jfloat top_p, jint max_tokens, jstring family, jobject callback) {
  std::string session_text;
  std::string prompt_text;
  std::string model_family;
  if (!get_string(env, session_id, session_text) ||
      !get_string(env, prompt, prompt_text) ||
      !get_string(env, family, model_family)) {
    return -1;
  }
  if (thinking < 0 || max_tokens < 0) {
    throw_error(env, "thinking and maxTokens must be non-negative");
    return -1;
  }
  if (callback == nullptr) {
    throw_error(env, "callback is required");
    return -1;
  }

  CallbackState state{};
  if (env->GetJavaVM(&state.vm) != JNI_OK) {
    throw_error(env, "JavaVM unavailable");
    return -1;
  }
  state.callback = env->NewGlobalRef(callback);
  jclass callback_class = env->GetObjectClass(callback);
  if (callback_class == nullptr || env->ExceptionCheck()) {
    if (state.callback != nullptr) {
      env->DeleteGlobalRef(state.callback);
    }
    throw_error(env, "callback class unavailable");
    return -1;
  }
  state.text =
      env->GetMethodID(callback_class, "onTextChunk", "(Ljava/lang/String;)V");
  state.thought = env->GetMethodID(callback_class, "onThoughtChunk",
                                   "(Ljava/lang/String;)V");
  state.hud =
      env->GetMethodID(callback_class, "onHudSample", "(Ljava/lang/String;)V");
  env->DeleteLocalRef(callback_class);
  if (!state.text || !state.thought || !state.hud || env->ExceptionCheck()) {
    if (state.callback != nullptr) {
      env->DeleteGlobalRef(state.callback);
    }
    throw_error(
        env,
        "callback must implement onTextChunk, onThoughtChunk and onHudSample");
    return -1;
  }

  state.handle = reinterpret_cast<LingerEngineHandle *>(native_handle);
  state.sequence = static_cast<uint64_t>(sequence);

  LingerGenerateCallbacks callbacks{};
  callbacks.struct_size = sizeof(callbacks);
  callbacks.abi_version = LINGER_INFER_ABI_VERSION;
  callbacks.on_text_chunk = on_text;
  callbacks.on_thought_chunk = on_thought;
  callbacks.on_hud_sample = on_hud;
  callbacks.user_data = &state;

  LingerGenerateRequest request{};
  request.struct_size = sizeof(request);
  request.abi_version = LINGER_INFER_ABI_VERSION;
  request.request_seq = static_cast<uint64_t>(sequence);
  request.session_id = session_text.empty() ? 0 : session_key(session_text);
  request.formatted_prompt = prompt_text.c_str();
  request.thinking_effort = static_cast<LingerThinkingEffort>(thinking);
  request.temperature = temperature;
  request.top_p = top_p;
  request.max_tokens = static_cast<uint32_t>(max_tokens);
  request.model_family_hint = model_family.c_str();

  LingerInferenceMetrics metrics{};
  metrics.struct_size = sizeof(metrics);
  metrics.abi_version = LINGER_INFER_ABI_VERSION;
  char error[512]{};
  const int result = linger_infer_generate_turn(
      state.handle, &request, callbacks, &metrics, error, sizeof(error));
  env->DeleteGlobalRef(state.callback);
  return error_result(env, result, error);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_cancel(
    JNIEnv *, jclass, jlong native_handle, jlong sequence) {
  return linger_infer_cancel(
      reinterpret_cast<LingerEngineHandle *>(native_handle),
      static_cast<uint64_t>(sequence));
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_setVisionResolution(
    JNIEnv *env, jclass, jlong native_handle, jint edge) {
  if (edge < 0) {
    throw_error(env, "maxEdge must be non-negative");
    return -1;
  }
  return linger_infer_set_vision_resolution(
      reinterpret_cast<LingerEngineHandle *>(native_handle), edge);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_trimMemory(
    JNIEnv *env, jclass, jlong native_handle, jint level) {
  if (level < 0) {
    throw_error(env, "trim level must be non-negative");
    return -1;
  }
  return linger_infer_trim_memory(
      reinterpret_cast<LingerEngineHandle *>(native_handle), level);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_unload(
    JNIEnv *, jclass, jlong native_handle) {
  linger_infer_unload(reinterpret_cast<LingerEngineHandle *>(native_handle));
}

extern "C" JNIEXPORT void JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_destroy(
    JNIEnv *, jclass, jlong native_handle) {
  linger_infer_destroy(reinterpret_cast<LingerEngineHandle *>(native_handle));
}

#endif
