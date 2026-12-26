# C ABI and JNI (v0.2.0 / ABI v2)

The public header `include/linger_infer_capi.h` is the sole integration boundary.
Every structure starts with `struct_size` and `abi_version`.

## Version Compatibility (ABI v1 & v2)

- `LINGER_INFER_ENGINE_VERSION` is `"0.2.0"` and `LINGER_INFER_ABI_VERSION` is `2u`.
- Every v1 struct prefix is preserved byte-for-byte with explicit `*_V1_MIN_SIZE`
  and `*_V2_MIN_SIZE` macros. Canonical `*_MIN_SIZE` macros match ABI v2
  (`*_V2_MIN_SIZE`) so callers passing `(MIN_SIZE, LINGER_INFER_ABI_VERSION)`
  always succeed, while binary v1 callers pass `(*_V1_MIN_SIZE, 1)`.
- The v0.2.0 engine accepts **both** `abi_version == 1` (`struct_size >= V1_MIN_SIZE`)
  and `abi_version == 2` (`struct_size >= V2_MIN_SIZE`) and rejects `abi_version == 0`,
  `abi_version > 2`, or undersized structs.
- All C-ABI entry points guard handle lifetime with an RAII call counter and
  catch C++ exceptions at the `extern "C"` boundary so no exception or UAF can
  cross into C/JNI callers.
- When a v1 caller invokes `linger_infer_load_model`, bytes past `V1_MIN_SIZE`
  (including v1 trailing alignment padding) are never read into v2 fields; v2
  runtime optimizations (`enable_les_prefetch`, `adaptive_io_throttle`,
  `enable_io_uring_probe`) default ON for v1 callers.
- Return value `0` means success and a nonzero return writes a bounded UTF-8
  message to the supplied error buffer.

### Appended v0.2 Fields & Exports

| Surface | Appended / New Symbol | Notes |
| --- | --- | --- |
| `LingerSpeculativeMode` | `NONE=0, AUTO=1, NGRAM=2, DRAFT=3, MTP=4, DFLASH2=5` | `AUTO` selects `MTP -> Draft/DFlash2 -> N-gram` |
| `LingerLoadModelParams` | `speculative_mode`, `adaptive_io_throttle`, `enable_les_prefetch`, `enable_io_uring_probe` | Appended after `vision_resolution` |
| `LingerHudSample` | `io_stall_ms`, `resident_experts_mb`, `spec_accept_rate` | Appended after `flash_moe_cache_hit_rate` |
| `LingerInferenceMetrics` | `flash_moe_cache_hit_rate`, `io_stall_ms`, `resident_experts_mb`, `spec_accept_rate`, `last_park_elapsed_ms`, `last_park_freed_mb` | Appended after `ppl_kl_check` |
| `LingerParkMemoryResult` | `freed_mb`, `remaining_resident_mb`, `elapsed_ms`, `evicted_slabs`, `deferred_pinned_slabs` | New v2 output struct |
| C-ABI Exports | `linger_infer_park_expert_memory`, `linger_infer_park_expert_memory_ex` | Millisecond LMK self-protection without dropping KV cache |

## Lifecycle

1. Call `linger_infer_create` with private `kv_cache_dir`, optional
   `blacklist_path`, and `flash_moe_ram_budget_mb`.
2. Call `linger_infer_probe_hardware` to inspect SME2, i8mm, dotprod, bf16,
   Prime/Big topology, and Vulkan status. The recommended default is
   `KMP_AFFINITY=disabled`.
3. Call `linger_infer_load_model` with the GGUF path plus optional `mmproj_path`
   (lazy vision load on first image, edges 256/512/1024), `experts_dir` (`LFME`
   v1 page-aligned expert pack; falls back seamlessly to standard single/multi-file
   GGUF when omitted), `engram_ple_path` (Qwen4 20B `--ple` CPU-only lazy UFS
   table), `draft_path` (external draft / `DFlash2 Q4_0`), and `speculative_mode`.
4. Submit turns through `linger_infer_generate_turn` with callbacks for text,
   thought, and `LingerHudSample` telemetry.
5. Call `linger_infer_park_expert_memory` (or `_ex`) on memory pressure or
   backgrounding to release unpinned cold expert slabs (`madvise(MADV_DONTNEED)`
   + `munmap`) and evict resident Engram pages in milliseconds without dropping
   KV cache or active sessions.
6. `linger_infer_trim_memory` rejects negative levels (`-1`) and maps Android
   `ComponentCallbacks2` levels directly to elastic expert slab parking
   (`RUNNING_MODERATE` 5 -> 25%, `RUNNING_LOW` 10 -> 50%, `RUNNING_CRITICAL`
   15 / `UI_HIDDEN` 20 / `COMPLETE` 80 -> 100% unpinned + Engram eviction +
   lazy `mmproj` release), accumulating both Flash-MoE and Engram freed bytes
   into `last_park_freed_mb`.
7. Speculative decoding (`LINGER_SPECULATIVE_*`):
   - **Qwen4 Native MTP**: captures the exact accepted token hidden row from the
     target verify batch (`index = accepted_count`, never `-1` on partial
     rejection) and synchronizes/rolls back `mtp_context` KV in `<= n_batch`
     chunks.
   - **External Autoregressive Draft**: synchronizes draft KV with rollback and
     chunked prefill `<= n_batch` for prompts of any length.
   - **DFlash / DFlash2 Feature-Conditioned Drafts**: explicitly detected via
     `llama_model_dflash_variant` / `llama_model_target_layer_ids_n`; until
     device-verified block-diffusion feature-tap execution is wired, the engine
     falls back honestly to lossless N-gram (`spec:ngram(dflash2_deferred)`)
     rather than feeding unconditioned tokens into a DFlash2 graph.
8. Use `linger_infer_cancel(handle, request_seq)` to cancel only that request,
   then unload and destroy.

### Model Anti-Footgun Guards

- `Spark-X2.6` (`spark2_5`): disables thinking strictly via `enable_thinking=false`
  when `thinking_effort == LINGER_THINKING_NONE` (never emits `reasoning_effort=none`).
- `Qwen4`: forbids `temperature <= 0.0` — clamped strictly for Qwen4 families to
  `0.6` for chat/default and `0.4` when `thinking_effort == LINGER_THINKING_LOW`.
  Non-Qwen4 models (`MiniCPM5`, `Spark-X2.6`, generic) preserve `temperature == 0.0`
  for deterministic greedy decoding.

## JNI (`dev.oldwinter.lingerx.ondevice.nativebridge.LingerInferNative`)

All v0.1.0 JNI methods retain identical signatures. v0.2.0 adds `loadModelV2`
and `parkExpertMemory`, and extends `onHudSample` JSON with `io_stall_ms`,
`resident_experts_mb`, and `spec_accept_rate`:

```kotlin
// v0.1.0 (preserved unchanged)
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

// v0.2.0 additive exports
external fun loadModelV2(
    handle: Long,
    model: String,
    mmproj: String?,
    engramPle: String?,
    draftModel: String?,
    expertsDir: String?,
    context: Int,
    threads: Int,
    accelerator: Int,
    kvQuant: Int,
    flashMoeRamBudgetMb: Int,
    useMmap: Boolean,
    speculativeMode: Int,
    htpRuntimeDir: String?,
    visionResolution: Int
): Int

// Returns JSON:
// {"ok":true,"freed_mb":...,"remaining_resident_mb":...,"elapsed_ms":...,"evicted_slabs":...,"deferred_pinned_slabs":...}
external fun parkExpertMemory(handle: Long, targetFreeMb: Int): String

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

## Native Artifacts & Tools

The Android `arm64-v8a` build emits:
- `liblinger_infer.so`
- `liblinger_infer_jni.so`
- `linger-infer-bench`
- `linger-infer-pack-experts`

`scripts/verify_elf_16k.py` verifies all shared objects and CLI binaries for
ELF64 AArch64, 16 KiB-aligned `PT_LOAD` segments, zero absolute `DT_NEEDED`
paths, and zero `libomp.so` dependencies.
