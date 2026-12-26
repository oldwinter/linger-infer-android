# C ABI and JNI (v0.3.0 / ABI v3)

The public header `include/linger_infer_capi.h` (also reachable via the
forwarding header `include/linger_infer.h`) is the sole integration boundary.
Every structure starts with `struct_size` and `abi_version`.

## Version Compatibility (ABI v1, v2 & v3)

- `LINGER_INFER_ENGINE_VERSION` is `"0.3.0"` and `LINGER_INFER_ABI_VERSION` is `3u`.
- Every v1 and v2 struct prefix is preserved byte-for-byte with explicit
  `*_V1_MIN_SIZE`, `*_V2_MIN_SIZE`, and `*_V3_MIN_SIZE` macros. Canonical
  `*_MIN_SIZE` macros match ABI v3 (`*_V3_MIN_SIZE`) so callers passing
  `(MIN_SIZE, LINGER_INFER_ABI_VERSION)` always succeed, while binary v1/v2
  callers pass `(*_V1_MIN_SIZE, 1)` or `(*_V2_MIN_SIZE, 2)`.
- The v0.3.0 engine accepts `abi_version` `1`, `2`, and `3` and rejects
  `abi_version == 0`, `abi_version > 3`, or undersized structs.
- All C-ABI entry points guard handle lifetime with a process-registry-backed
  RAII call counter and catch C++ exceptions at the `extern "C"` boundary so no
  exception or UAF can cross into C/JNI callers.
- When a v1 or v2 caller invokes `linger_infer_create`, `linger_infer_load_model`,
  or `linger_infer_probe_hardware`, bytes past the caller's versioned prefix
  (including trailing alignment padding) are never read or overwritten.
- Return value `0` means success and a nonzero return writes a bounded UTF-8
  message to the supplied error buffer.

### Appended v0.3.0 (ABI v3) Fields & Exports

| Surface | Appended / New Symbol | Notes |
| --- | --- | --- |
| `LingerHardwareProbeResult` | `htp_available`, `htp_safe_mode_tripped`, `htp_dma64_supported`, `htp_multi_session_supported`, `htp_vtcm_mb`, `htp_hvx_count`, `htp_arch_detected[16]`, `htp_soc_name[64]` | Appended after `active_backend[32]`; reports Qualcomm Hexagon HTP `v73`–`v85` or `"none"` |
| `LingerEngineConfig` | `htp_runtime_dir` | Appended after `use_mmap`; optional extracted Split APK `cacheDir/htp/` path |
| `LingerLoadModelResult` | `htp_safe_mode_tripped`, `htp_sessions_active`, `htp_arch_detected[16]` | Appended after `backend[32]` |
| C-ABI Exports | `linger_infer_probe_hardware_ex(blacklist_path, htp_runtime_dir, out)` | Hardware probe with explicit `htp_runtime_dir` sentinel/skel resolution |
| C-ABI Exports | `linger_infer_reset_htp_safe_mode(htp_runtime_dir)` | Clears persistent FastRPC crash-loop sentinel so Hexagon probing can retry |

### Preserved v0.2.0 (ABI v2) Fields & Exports

| Surface | Symbol | Notes |
| --- | --- | --- |
| `LingerSpeculativeMode` | `NONE=0, AUTO=1, NGRAM=2, DRAFT=3, MTP=4, DFLASH2=5` | `AUTO` selects `MTP -> Draft/DFlash2 -> N-gram` |
| `LingerLoadModelParams` | `speculative_mode`, `adaptive_io_throttle`, `enable_les_prefetch`, `enable_io_uring_probe` | Appended after `vision_resolution` (`htp_runtime_dir` already present since v1) |
| `LingerHudSample` | `io_stall_ms`, `resident_experts_mb`, `spec_accept_rate` | Appended after `flash_moe_cache_hit_rate` |
| `LingerInferenceMetrics` | `flash_moe_cache_hit_rate`, `io_stall_ms`, `resident_experts_mb`, `spec_accept_rate`, `last_park_elapsed_ms`, `last_park_freed_mb` | Appended after `ppl_kl_check` |
| `LingerParkMemoryResult` | `freed_mb`, `remaining_resident_mb`, `elapsed_ms`, `evicted_slabs`, `deferred_pinned_slabs` | Accepted for ABI v2 and v3 callers |
| C-ABI Exports | `linger_infer_park_expert_memory`, `linger_infer_park_expert_memory_ex` | Millisecond LMK self-protection without dropping KV cache |

## Lifecycle & Hexagon HTP FastRPC Circuit Breaker

1. Extract Split APK `assets/htp/libggml-htp-v*.so` skels into app-private
   `cacheDir/htp/` and pass that path as `htp_runtime_dir`.
2. Call `linger_infer_probe_hardware_ex(blacklist_path, htp_runtime_dir, &probe)`
   (or `linger_infer_probe_hardware` for v1/v2 callers).
   - **Persistent Crash-Loop Sentinel**: Before calling `dlopen("libcdsprpc.so")`
     or querying FastRPC `DSPRPC_GET_DSP_INFO` (`ARCH_VER`), the engine
     atomically writes (`temp + fsync + rename + dir fsync`)
     `.linger_htp_probe.sentinel` in `htp_runtime_dir` (or `<blacklist>.htp.sentinel`).
     On clean completion, the sentinel is removed. If a broken vendor ROM
     triggers `SIGSEGV`/`SIGABRT` during probing, the sentinel remains on disk;
     all subsequent startups immediately latch `htp_safe_mode_tripped = 1`, skip
     `libcdsprpc.so` and `libggml-hexagon.so` completely, and fall back to
     Adreno Vulkan or KleidiAI CPU.
   - Call `linger_infer_reset_htp_safe_mode(htp_runtime_dir)` to clear the
     sentinel and retry Hexagon probing manually.
3. Call `linger_infer_create` with private `kv_cache_dir`, optional
   `blacklist_path`, optional `htp_runtime_dir`, and `flash_moe_ram_budget_mb`.
4. Call `linger_infer_load_model` with the GGUF path plus optional `mmproj_path`,
   `experts_dir` (`LFME` v1), `engram_ple_path` (supports `F32`, `F16`, `Q4_0`,
   `Q8_0`, native `IQ4_NL` `ggml_type=20`, and `BF16` via direct GGUF/split
   shard or `LENGRAM1` v1), `draft_path`, `speculative_mode`, and
   `htp_runtime_dir`.
   - When Hexagon HTP (`v73`–`v85`) is active, the engine configures
     `GGML_HEXAGON_LIBHTP_DIR`, prepends `skel_dir` to `ADSP_LIBRARY_PATH` /
     `CDSP_LIBRARY_PATH` without clobbering existing entries, computes a
     multi-HTP session partition (`HTP0:0,HTP0:1,...`, up to 16 sessions) and
     `GGML_HEXAGON_VMEM` (`3000M` on `v73`, `3200M` on `v75+`) staying safely
     inside the 3.5 GiB Hexagon PD virtual address limit while preserving
     explicit user overrides, falls back to Vulkan/CPU if weights exceed safe
     per-session PD limits, holds the crash-loop sentinel across backend load +
     model load + lazy FastRPC session allocation in context init, sets
     `GGML_HEXAGON_DMA64` on `v81+`, and enables adaptive DSP 10-second
     watchdog prefill chunking.
5. Submit turns through `linger_infer_generate_turn` with callbacks for text,
   thought, and `LingerHudSample` telemetry.
6. Call `linger_infer_park_expert_memory(_ex)` or `linger_infer_trim_memory` on
   memory pressure, `linger_infer_cancel(handle, request_seq)` to cancel a
   single request, then `linger_infer_unload` and `linger_infer_destroy`.

### Model Anti-Footgun Guards

- `Spark-X2.6` (`spark2_5`): disables thinking strictly via `enable_thinking=false`
  when `thinking_effort == LINGER_THINKING_NONE` (never emits `reasoning_effort=none`).
- `Qwen4`: forbids `temperature <= 0.0` — clamped strictly for Qwen4 families to
  `0.6` for chat/default and `0.4` when `thinking_effort == LINGER_THINKING_LOW`.
  Non-Qwen4 models (`MiniCPM5`, `Spark-X2.6`, generic) preserve `temperature == 0.0`
  for deterministic greedy decoding.

## JNI (`dev.oldwinter.lingerx.ondevice.nativebridge.LingerInferNative`)

All v0.1.0 and v0.2.0 JNI methods retain identical signatures. v0.3.0 extends
`probeHardware` JSON additively with HTP fields (`htp_available`,
`htp_safe_mode_tripped`, `htp_arch_detected`, `htp_soc_name`, `htp_vtcm_mb`,
`htp_hvx_count`, `htp_dma64_supported`, `htp_multi_session_supported`,
`active_backend`) and adds `probeHardwareV3`, `createV3`, and `resetHtpSafeMode`:

```kotlin
// v0.1.0 & v0.2.0 (preserved unchanged)
external fun abiVersion(): Int
external fun engineVersion(): String
external fun probeHardware(blacklistPath: String?): String
external fun create(kvCacheDir: String?, blacklistPath: String?): Long
external fun loadModel(handle: Long, model: String, mmproj: String?, context: Int, threads: Int, accelerator: Int, kvQuant: Int, visionResolution: Int): Int
external fun loadModelV2(
    handle: Long, model: String, mmproj: String?, engramPle: String?,
    draftModel: String?, expertsDir: String?, context: Int, threads: Int,
    accelerator: Int, kvQuant: Int, flashMoeRamBudgetMb: Int, useMmap: Boolean,
    speculativeMode: Int, htpRuntimeDir: String?, visionResolution: Int
): Int
external fun parkExpertMemory(handle: Long, targetFreeMb: Int): String
external fun generateTurn(handle: Long, requestSeq: Long, sessionId: String?, prompt: String, thinking: Int, temperature: Float, topP: Float, maxTokens: Int, modelFamily: String?, callback: Callbacks): Int
external fun cancel(handle: Long, requestSeq: Long): Int
external fun setVisionResolution(handle: Long, maxEdge: Int): Int
external fun trimMemory(handle: Long, level: Int): Int
external fun unload(handle: Long)
external fun destroy(handle: Long)

// v0.3.0 additive exports
external fun probeHardwareV3(blacklistPath: String?, htpRuntimeDir: String?): String
external fun createV3(kvCacheDir: String?, blacklistPath: String?, htpRuntimeDir: String?): Long
external fun resetHtpSafeMode(htpRuntimeDir: String?): Int

interface Callbacks {
    fun onTextChunk(chunk: String)
    fun onThoughtChunk(chunk: String)
    fun onHudSample(sampleJson: String)
}
```

Every callback uses a local JNI frame and checks/propagates Java exceptions.
API 26 through 28 hosts must gate `System.loadLibrary` behind
`Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q` because the native artifact has
`min_android_api = 29`.

## Native Artifacts & 16 KiB / QDSP6 Separation

The Android `arm64-v8a` release publishes two cleanly separated packages:
- **`linger-infer-android-0.3.0-arm64-v8a.tar.gz`**:
  - `lib/liblinger_infer.so`, `lib/liblinger_infer_jni.so` (16 KiB `PT_LOAD` aligned AArch64 ELF64)
  - `linger-infer-bench`, `linger-infer-pack-experts` (16 KiB `PT_LOAD` aligned AArch64 ELF64)
  - `include/linger_infer_capi.h`, `include/linger_infer.h`
  - `bench_snapdragon_adb.sh`, `bench_dimensity_adb.sh`, `adb-bench.sh`, `manifest.json`
- **`linger-infer-hexagon-0.3.0-arm64-v8a.tar.gz`**:
  - `lib/libggml-hexagon.so` (16 KiB `PT_LOAD` aligned AArch64 ELF64 dynamic plugin linked against `liblinger_infer.so`)
  - `htp/libggml-htp-v{73,75,79,81,85}.so` (QDSP6 ELF32 DSP skels kept strictly in `htp/`, intended for Split APK `assets/htp/` so they never trip Android's 16 KiB ARM64 ELF validator)
  - `manifest.json`

`scripts/verify_elf_16k.py` enforces 16 KiB `PT_LOAD` alignment, zero absolute
`DT_NEEDED` paths, zero `libomp.so` dependencies on all ARM64 binaries, and
verifies QDSP6 ELF32 separation under `htp/`.
