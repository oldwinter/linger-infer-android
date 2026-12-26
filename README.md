# linger-infer-android

Clean-room MIT C++20 on-device Q4 inference engine for LingerX Android (`v0.2.0`).
Built exclusively on a pinned MIT `ggml-org/llama.cpp` submodule and Khronos
`Vulkan-Headers`, exposing a backwards-compatible versioned C ABI (`v1` & `v2`)
and the Android JNI bridge
`dev.oldwinter.lingerx.ondevice.nativebridge.LingerInferNative`.

## v0.2.0 Capabilities

- **Flash-Streaming MoE (`LFME` v1)**: 4 KiB / 16 KiB page-aligned contiguous
  expert shards with `experts_manifest.json` + SHA-256 fail-closed verification,
  repacker CLI (`linger-infer-pack-experts`), `O_DIRECT` + scatter-gather
  `preadv` + raw Linux `io_uring` syscall probe (zero `liburing` dependency),
  and transparent fallback to standard single/multi-file GGUF models.
- **Strictly Lossless Lookahead Expert Scheduling (LES)**: Cross-layer
  co-activation + router-hint async prefetch, `S_hit`/`S_miss` compute-I/O
  overlap with in-flight deduplication, canonical index accumulation order for
  bit-identical IEEE-754 parity, and exact `io_stall_ms` / `flash_moe_cache_hit_rate`
  telemetry.
- **Elastic Slab Expert Cache + Millisecond LMK Parking**: Bounded
  `flash_moe_ram_budget_mb` LFU+LRU slab cache with RAII refcount pinning
  (`PinGuard`), immediate `madvise(MADV_DONTNEED)` / `munmap` RSS/PSS reclamation
  via `linger_infer_park_expert_memory(_ex)` and Android `onTrimMemory`, plus
  adaptive I/O throttling.
- **Qwen4 20B Engram (`--ple`) UFS Lazy Offloading**: CPU-only demand lookup
  with `MADV_RANDOM` + bounded residency watermark (`MADV_DONTNEED` eviction)
  or bounded `pread` cache.
- **Speculative Decoding**: Qwen4 native MTP, external draft / `DFlash2 Q4_0`,
  and zero-weight N-gram prompt lookup (`AUTO` selects `MTP -> Draft/DFlash2 -> N-gram`)
  with strict lossless greedy and rejection-sampling verification.
- **Zero Regression to v0.1.0**: `Spark-X2.6-4B Q4`, `MiniCPM-V 4.7 1B Q4`,
  KleidiAI/SME2 Prime+Big thread topology (`KMP_AFFINITY=disabled`), Vulkan
  crash blacklist sentinel, Q8_0 KV cache, disk KV prefix snapshots (`<think>`
  stripping), and lazy `mmproj` vision loading remain intact.

## Host Build & Tests

```sh
# Release host build + CTest
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DGGML_CPU_KLEIDIAI=ON -DGGML_VULKAN=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure

# ASAN + UBSAN verification
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=ON \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan -j4
ctest --test-dir build-asan --output-on-failure
```

## Expert Repacking & 12 GB Dimensity ADB Benchmarking

```sh
# Pack MoE GGUF experts into 16 KiB page-aligned LFME shards
./build/linger-infer-pack-experts --input model.gguf --output ./experts_lfme --alignment 16384
./build/linger-infer-pack-experts --verify ./experts_lfme

# One-click ADB benchmark (dry-run or live device)
./scripts/adb-bench.sh --preset minicpm5-15b --model MiniCPM5-15B-A2.5B-Q4.gguf \
  --experts-dir ./experts_lfme --park-test-mb 1536 --json-out report.json
./scripts/adb-bench.sh --preset qwen4-35b-a3b --model Qwen4-35B-A3B-Q4.gguf \
  --engram-ple Qwen4-PLE.gguf --draft DFlash2-Q4_0.gguf --json-out qwen4.json
```

## Android Requirements

Android builds use NDK 27.2.12479018, CMake 3.22.1, API 29, `arm64-v8a`, C++20,
KleidiAI CPU dispatch, Vulkan compute, `-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON`,
`-DGGML_OPENMP=OFF`, and 16 KiB ELF `PT_LOAD` alignment. See
[ABI and JNI](docs/ABI_AND_JNI.md) for C-ABI v1/v2 and Kotlin JNI details.

The release manifest declares `min_android_api: 29` and `abi_version: 2`. A host
app whose `minSdk` is 26 must check `Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q`
before calling `System.loadLibrary("linger_infer_jni")`.
