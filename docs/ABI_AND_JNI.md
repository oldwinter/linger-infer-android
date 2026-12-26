# C ABI and JNI

The public header `include/linger_infer_capi.h` is the sole integration boundary.
Every structure starts with `struct_size` and `abi_version`. Callers set both to
`sizeof(struct)` and `1`. A callee reads only the bytes declared by
`struct_size`, which lets later releases append fields while old callers remain
valid. Return value `0` means success and a nonzero return writes a bounded UTF-8
message to the supplied error buffer.

## Lifecycle

1. Call `linger_infer_create` with private `kv_cache_dir` and an optional
   blacklist sentinel path.
2. Call `linger_infer_probe_hardware` to inspect SME2, i8mm, dotprod, bf16,
   Prime/Big topology, and Vulkan status. The recommended default is
   `KMP_AFFINITY=disabled`.
3. Call `linger_infer_load_model` with the GGUF path. `mmproj_path` is optional
   and is loaded lazily on the first image attachment. Supported vision edges are
   256, 512, and 1024.
4. Submit turns through `linger_infer_generate_turn` and provide callbacks for
   text, thought, and `LingerHudSample` metrics.
5. Use `linger_infer_cancel(handle, request_seq)` to cancel only that request,
   `linger_infer_trim_memory` from Android `onTrimMemory`, then unload and destroy.

Spark `spark2_5` disables thinking through the structured `thinking_effort` field.
Qwen4 requests with zero temperature are clamped to `0.6` for chat and `0.4` when `thinking_effort` is `LOW`.
No natural-language prompt matching is used for policy decisions.

## JNI

The Android shared library exports methods for
`dev.oldwinter.lingerx.ondevice.nativebridge.LingerInferNative`, including
`abiVersion`, `engineVersion`, `probeHardware`, `create`, `loadModel`,
`generateTurn`, `cancel`, `setVisionResolution`, `trimMemory`, `unload`, and
`destroy`. Kotlin declarations are

```kotlin
external fun abiVersion(): Int
external fun engineVersion(): String
external fun probeHardware(blacklistPath: String?): String
external fun create(kvCacheDir: String?, blacklistPath: String?): Long
external fun loadModel(handle: Long, model: String, mmproj: String?, context: Int, threads: Int, accelerator: Int, kvQuant: Int, visionResolution: Int): Int
external fun generateTurn(handle: Long, requestSeq: Long, sessionId: String?, prompt: String, thinking: Int, temperature: Float, topP: Float, maxTokens: Int, modelFamily: String?, callback: Callbacks): Int
external fun cancel(handle: Long, requestSeq: Long): Int
external fun setVisionResolution(handle: Long, maxEdge: Int): Int
external fun trimMemory(handle: Long, level: Int): Int
external fun unload(handle: Long)
external fun destroy(handle: Long)

interface Callbacks {
    fun onTextChunk(chunk: String)
    fun onThoughtChunk(chunk: String)
    fun onHudSample(sampleJson: String)
}
```

Every callback uses a local JNI frame and the native bridge checks and propagates
Java exceptions. API 26 through 28 hosts must gate `System.loadLibrary` behind
`Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q` because the native artifact has
`min_android_api = 29`.

## Native artifacts

The Android build emits `liblinger_infer.so`, `liblinger_infer_jni.so`, and
`linger-infer-bench` for `arm64-v8a`. `scripts/verify_elf_16k.py` checks every
shared object for ELF64 AArch64, 16 KiB-aligned `PT_LOAD` segments, and path-free
`DT_NEEDED` entries.
