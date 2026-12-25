# linger-infer-android

Clean-room MIT C++20 on-device Q4 inference foundation for LingerX Android. The
engine uses a fixed MIT `ggml-org/llama.cpp` submodule and exposes a versioned C
ABI plus the Android JNI class
`dev.oldwinter.lingerx.ondevice.nativebridge.LingerInferNative`.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DGGML_CPU_KLEIDIAI=ON -DGGML_VULKAN=ON
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 scripts/verify_elf_16k.py build/liblinger_infer.so
```

Android builds use NDK 27.2.12479018, CMake 3.22.1, API 29, `arm64-v8a`, C++20,
KleidiAI CPU dispatch, Vulkan compute, flexible page sizes, and a 16 KiB linker
page size. API 29 is required because ggml-vulkan uses Vulkan 1.1 feature-query
symbols. Vulkan-Hpp comes from the pinned Khronos Vulkan-Headers 1.4.321
submodule while Vulkan linking remains against the API-29 NDK `libvulkan.so`.
Android builds keep `GGML_OPENMP=OFF` so the native pthread thread pool avoids a
runtime `libomp.so` dependency. See
[ABI and JNI](docs/ABI_AND_JNI.md) for integration details.

The release manifest declares `min_android_api: 29` (Android 10+). A host app
whose own `minSdk` is 26 must check `Build.VERSION.SDK_INT >=
Build.VERSION_CODES.Q` before calling `System.loadLibrary("linger_infer_jni")`,
and should gracefully skip native inference on API 26 through 28.
