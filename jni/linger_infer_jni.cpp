#include "linger_infer_capi.h"

#if defined(__ANDROID__)

#include <jni.h>

#include <atomic>
#include <string>

namespace {

struct CallbackState {
    JavaVM * vm = nullptr;
    jobject callback = nullptr;
    jmethodID text = nullptr;
    jmethodID thought = nullptr;
    jmethodID hud = nullptr;
    LingerEngineHandle * handle = nullptr;
    uint64_t sequence = 0;
    std::atomic<bool> failed{false};
};

bool get_string(JNIEnv * env, jstring value, std::string & output) {
    output.clear();
    if (value == nullptr || env->ExceptionCheck()) {
        return value == nullptr;
    }

    const char * chars = env->GetStringUTFChars(value, nullptr);
    if (env->ExceptionCheck() || chars == nullptr) {
        return false;
    }
    output.assign(chars);
    env->ReleaseStringUTFChars(value, chars);
    return !env->ExceptionCheck();
}

void throw_error(JNIEnv * env, const char * message) {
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

JNIEnv * attach(JavaVM * vm, bool & attached) {
    attached = false;
    JNIEnv * env = nullptr;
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

void detach(JavaVM * vm, bool attached) {
    if (attached && vm != nullptr) {
        vm->DetachCurrentThread();
    }
}

void callback_text(const char * text,
                   size_t length,
                   void * user,
                   jmethodID method) {
    auto * state = static_cast<CallbackState *>(user);
    if (state == nullptr || method == nullptr || state->failed.load()) {
        return;
    }

    bool attached = false;
    JNIEnv * env = attach(state->vm, attached);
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
    jstring chunk = env->NewStringUTF(value.c_str());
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

void on_text(const char * text, size_t length, void * user) {
    auto * state = static_cast<CallbackState *>(user);
    callback_text(text, length, user, state == nullptr ? nullptr : state->text);
}

void on_thought(const char * text, size_t length, void * user) {
    auto * state = static_cast<CallbackState *>(user);
    callback_text(text, length, user, state == nullptr ? nullptr : state->thought);
}

void on_hud(const LingerHudSample * sample, void * user) {
    auto * state = static_cast<CallbackState *>(user);
    if (state == nullptr || state->failed.load()) {
        return;
    }

    bool attached = false;
    JNIEnv * env = attach(state->vm, attached);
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
        json = "{\"phase\":" + std::to_string(sample->phase) +
            ",\"ttft_ms\":" + std::to_string(sample->ttft_ms) +
            ",\"prefill_tok_per_sec\":" + std::to_string(sample->prefill_tok_per_sec) +
            ",\"decode_tok_per_sec\":" + std::to_string(sample->decode_tok_per_sec) +
            ",\"prompt_tokens\":" + std::to_string(sample->prompt_tokens) +
            ",\"generated_tokens\":" + std::to_string(sample->generated_tokens) +
            ",\"context_capacity_tokens\":" + std::to_string(sample->context_capacity_tokens) +
            ",\"rss_mb\":" + std::to_string(sample->rss_mb) +
            ",\"kv_cache_mb\":" + std::to_string(sample->kv_cache_mb) +
            ",\"active_backend_detail\":\"" + sample->active_backend_detail +
            "\",\"flash_moe_cache_hit_rate\":" +
            std::to_string(sample->flash_moe_cache_hit_rate) + "}";
    }

    jstring value = env->NewStringUTF(json.c_str());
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

int error_result(JNIEnv * env, int result, const char * error) {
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
    JNIEnv * env, jclass) {
    return env->NewStringUTF(linger_infer_engine_version());
}

extern "C" JNIEXPORT jstring JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_probeHardware(
    JNIEnv * env, jclass, jstring blacklist) {
    std::string path;
    if (!get_string(env, blacklist, path)) {
        return nullptr;
    }

    LingerHardwareProbeResult result{};
    result.struct_size = sizeof(result);
    result.abi_version = LINGER_INFER_ABI_VERSION;
    if (linger_infer_probe_hardware(path.empty() ? nullptr : path.c_str(), &result) != 0) {
        throw_error(env, "hardware probe failed");
        return nullptr;
    }

    const std::string json =
        "{\"cpu_isa\":\"" + std::string(result.cpu_isa) +
        "\",\"vulkan_device\":\"" + std::string(result.vulkan_device_name) +
        "\",\"vulkan_available\":" + std::to_string(result.vulkan_available ? 1 : 0) +
        ",\"vulkan_blacklisted\":" +
        std::to_string(result.vulkan_blacklisted ? 1 : 0) +
        ",\"recommended_cpu_threads\":" +
        std::to_string(result.recommended_cpu_threads) + "}";
    return env->NewStringUTF(json.c_str());
}

extern "C" JNIEXPORT jlong JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_create(
    JNIEnv * env, jclass, jstring cache, jstring blacklist) {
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
    config.blacklist_path = blacklist_path.empty() ? nullptr : blacklist_path.c_str();
    config.kv_cache_quant = LINGER_KV_Q8_0;

    LingerEngineHandle * handle = nullptr;
    char error[512]{};
    const int result = linger_infer_create(&config, &handle, error, sizeof(error));
    if (result != 0) {
        throw_error(env, error);
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_loadModel(
    JNIEnv * env,
    jclass,
    jlong native_handle,
    jstring model,
    jstring mmproj,
    jint context,
    jint threads,
    jint accelerator,
    jint kv_quant,
    jint vision_resolution) {
    std::string model_path;
    std::string mmproj_path;
    if (!get_string(env, model, model_path) ||
        !get_string(env, mmproj, mmproj_path)) {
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
    params.vision_resolution = static_cast<uint32_t>(vision_resolution);

    LingerLoadModelResult loaded{};
    loaded.struct_size = sizeof(loaded);
    loaded.abi_version = LINGER_INFER_ABI_VERSION;
    char error[512]{};
    const int result = linger_infer_load_model(
        reinterpret_cast<LingerEngineHandle *>(native_handle),
        &params,
        &loaded,
        error,
        sizeof(error));
    return error_result(env, result, error);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_generateTurn(
    JNIEnv * env,
    jclass,
    jlong native_handle,
    jlong sequence,
    jstring prompt,
    jint thinking,
    jfloat temperature,
    jfloat top_p,
    jint max_tokens,
    jstring family,
    jobject callback) {
    std::string prompt_text;
    std::string model_family;
    if (!get_string(env, prompt, prompt_text) ||
        !get_string(env, family, model_family)) {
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
    state.text = env->GetMethodID(callback_class, "onTextChunk", "(Ljava/lang/String;)V");
    state.thought = env->GetMethodID(callback_class, "onThoughtChunk", "(Ljava/lang/String;)V");
    state.hud = env->GetMethodID(callback_class, "onHudSample", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(callback_class);
    if (!state.text || !state.thought || !state.hud || env->ExceptionCheck()) {
        if (state.callback != nullptr) {
            env->DeleteGlobalRef(state.callback);
        }
        throw_error(env, "callback must implement onTextChunk, onThoughtChunk and onHudSample");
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
    request.session_id = static_cast<uint64_t>(sequence);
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
    JNIEnv *, jclass, jlong native_handle, jint edge) {
    return linger_infer_set_vision_resolution(
        reinterpret_cast<LingerEngineHandle *>(native_handle), edge);
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_trimMemory(
    JNIEnv *, jclass, jlong native_handle, jint level) {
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
