# linger-infer-android

Clean-room MIT C++20 on-device Q4 inference engine for LingerX Android (`v0.3.0`).
Built exclusively on a pinned MIT `ggml-org/llama.cpp` submodule, Khronos
`Vulkan-Headers`, and the public containerized Qualcomm Snapdragon toolchain
(`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`), exposing a
backwards-compatible versioned C ABI (`v1`, `v2` & `v3`) and the Android JNI
bridge `dev.oldwinter.lingerx.ondevice.nativebridge.LingerInferNative`.

> **Silicon Verification Status**: Completed reproducible container
> cross-compilation, 16 KiB ELF verification, FastRPC protocol &
> circuit-breaker unit tests, `IQ4_NL` bit-exact parity tests against
> `llama.cpp`, and Snapdragon/Dimensity ADB benchmark scripts; physical
> Snapdragon HTP tok/s sign-off pending on-device run.

## v0.3.0 Capabilities

- **Qualcomm Snapdragon Hexagon HTP (`v73–v85`) Pure-MIT Acceleration**:
  - Dynamically loadable ARM64 `libggml-hexagon.so` plugin built from upstream
    MIT `ggml-org/llama.cpp` (`ggml-hexagon`), sharing the single `ggml-base`
    instance inside `liblinger_infer.so`, plus separated QDSP6 DSP skels
    (`htp/libggml-htp-v73.so`, `v75`, `v79`, `v81`, `v85`) covering Snapdragon
    8 Gen 3, 8s Gen 3, 8 Elite, 8 Elite Gen 5, and 8 Elite Gen 6.
  - **Persistent FastRPC Crash-Loop Circuit Breaker**: Atomically writes a
    durable sentinel (`temp + fsync + rename + dir fsync`) before invoking
    `dlopen("libcdsprpc.so")` or `libggml-hexagon.so`; an uncleared crash
    sentinel on broken vendor ROMs trips `htp_safe_mode_tripped = true`, skips
    FastRPC completely on subsequent startups, and falls back to Adreno Vulkan
    or KleidiAI CPU with zero crash loops. Clear manually via
    `linger_infer_reset_htp_safe_mode()` / JNI `resetHtpSafeMode()`.
  - **Dynamic `ADSP_LIBRARY_PATH` / `htp_runtime_dir` Resolution**: Supports
    Android Split APK extraction of `assets/htp/` skels into `cacheDir/htp/`.
  - **Large-Weight & Long-Context HTP Stability**: Multi-HTP session
    partitioning (`HTP0:0,HTP0:1,...`, up to upstream `GGML_HEXAGON_MAX_SESSIONS=16`)
    enforcing upstream per-session VMEM ceilings (`3000 MiB` on `v73`,
    `3200 MiB` `HTP_OP_MAX_VMEM_DEFAULT` on `v75–v85`) inside the 3.5 GiB
    Hexagon PD virtual address ceiling with safe Vulkan/CPU fallback when
    oversized models exceed PD limits, `Q4_0`/`IQ4_NL` + `Q8_0` KV tuning,
    `GGML_HEXAGON_DMA64` on `v81+`, adaptive DSP 10-second watchdog prefill
    chunking, and clean speculative decoding handoff (MTP / Draft / DFlash2
    deferred N-gram).
  - **Strict 16 KiB ELF Alignment & QDSP6 Separation**: Every ARM64 host-side
    `.so` and binary passes 16 KiB `PT_LOAD` (`p_align >= 0x4000`) and zero
    absolute `DT_NEEDED` verification; QDSP6 skels live strictly under `htp/`.
- **Native `ggml_type=20 (IQ4_NL)` Engram UFS Offload**:
  - Bit-accurate `kvalues_iq4nl` (`QK4_NL = 32`, `18 B/block`) dequantization
    matching `llama.cpp`'s `dequantize_row_iq4_nl`, supporting Unsloth
    `Qwen4-35B-A3B` Split-2 (`UD-Q4_K_M` & `UD-Q3_K_XL`)
    `per_layer_token_embd.weight` tensors, direct GGUF & split-shard discovery,
    `LENGRAM1` v1 tables, bounded UFS row prefetch (`MADV_WILLNEED` / bounded
    `pread` cache), and zero-UB bounds-checked byte loads.
- **Full v0.2.0 & v0.1.0 Continuity**: Flash-Streaming MoE (`LFME` v1),
  strictly lossless Lookahead Expert Scheduling (LES), Elastic Slab Cache &
  millisecond LMK parking, Speculative Decoding (MTP / Draft / N-gram),
  KleidiAI/SME2 Prime+Big thread topology, Adreno/Mali Vulkan + crash sentinel,
  Q8_0 KV cache, disk KV snapshots, and lazy `mmproj` vision loading remain
  100% intact.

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

# host-llama build + bit-exact IQ4_NL parity against llama.cpp
cmake -S . -B build-llama -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DLINGER_ENABLE_LLAMA=ON -DGGML_VULKAN=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_OPENMP=OFF
cmake --build build-llama -j4
ctest --test-dir build-llama --output-on-failure
```

## Reproducible Snapdragon Hexagon Container Build

```sh
IMG="$(python3 third_party/llama.cpp/ggml/src/ggml-hexagon/toolchain.py image --target android)"
docker run --rm --platform linux/amd64 -v "$(pwd):/workspace" -w /workspace "$IMG" bash -lc '
  cmake -S . -B build-android-hexagon -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
    -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
    -DVulkan_INCLUDE_DIR=/workspace/third_party/Vulkan-Headers/include \
    -DVulkan_GLSLC_EXECUTABLE="$ANDROID_NDK_ROOT/shader-tools/linux-x86_64/glslc" \
    -DVulkan_LIBRARY="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/29/libvulkan.so" \
    -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
    -DBUILD_TESTING=OFF -DGGML_CPU_KLEIDIAI=ON -DGGML_VULKAN=ON -DGGML_OPENMP=OFF \
    -DLINGER_ENABLE_LLAMA=ON -DLINGER_BUILD_HEXAGON_PLUGIN=ON
  cmake --build build-android-hexagon -j4
  python3 scripts/verify_elf_16k.py build-android-hexagon \
    --exclude-dir htp --exclude-dir hexagon-plugin \
    --verify-qdsp6-dir build-android-hexagon/htp
'
```

## ADB Benchmarking (Snapdragon & Dimensity)

```sh
# Snapdragon Hexagon HTP vs Vulkan vs CPU + FastRPC safe-mode verification
./scripts/bench_snapdragon_adb.sh --preset snapdragon-8-elite \
  --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --engram-ple Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --compare-backends --test-safe-mode --json-out snapdragon_report.json

# Dimensity / general Android arm64-v8a benchmark
./scripts/bench_dimensity_adb.sh --preset minicpm5-15b \
  --model MiniCPM5-15B-A2.5B-Q4.gguf --experts-dir ./experts_lfme \
  --park-test-mb 1536 --json-out dimensity_report.json
```

See [ABI and JNI](docs/ABI_AND_JNI.md) for C-ABI v1/v2/v3 and Kotlin JNI
details. Release manifests declare `min_android_api: 29` and `abi_version: 3`.
A host app whose `minSdk` is 26 must check
`Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q` before calling
`System.loadLibrary("linger_infer_jni")`.
