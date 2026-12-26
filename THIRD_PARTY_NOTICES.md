# Third-party notices

## Clean-Room MIT Compliance

All `linger-infer-android` v0.1.0, v0.2.0, and v0.3.0 runtime subsystems—including
the `LFME` v1 page-aligned expert pack format, GGUF reader/repacker, SHA-256/CRC32
verification, `O_DIRECT` + `preadv` + raw Linux `io_uring` syscall probe,
Cross-Layer Lookahead Expert Scheduler (LES), Elastic Slab Expert Cache and
millisecond LMK parking, Qwen4 `--ple` Engram UFS offloading store (including
native `IQ4_NL` `ggml_type=20` dequantization), Speculative Decoding coordinator,
and Qualcomm Hexagon HTP FastRPC dynamic probe, persistent crash-loop circuit
breaker, multi-HTP session partitioner, and DSP 10-second watchdog chunking
guard—are 100% clean-room MIT implementations with zero proprietary or
commercial-restriction source code.

## llama.cpp (including `ggml-hexagon`)

This project includes `ggml-org/llama.cpp` as a git submodule pinned at commit
`0376b39f91ade6d482b3a863771cb18114c6fa9e` (verified by `scripts/check_llama_commit.py`).
The upstream project (including its `ggml-hexagon` backend and HTP `v73`–`v85`
kernels) is licensed under the MIT License.

## Reproducible Snapdragon Android Toolchain Container

Hexagon HTP cross-compilation in CI and Release workflows uses the public
digest-pinned container image referenced by upstream `llama.cpp`'s
`ggml/src/ggml-hexagon/toolchain.json`:
`ghcr.io/snapdragon-toolchain/arm64-android:v0.8@sha256:e39e5e9c0957550a92c0de756b7556d81196c7c7f7328ed80de252bfb4878adf`
(Android NDK r29, Hexagon SDK 6.7.0.0, Hexagon Tools 21.0.04).

## KleidiAI and Vulkan

KleidiAI integrations and Vulkan headers used by `llama.cpp` retain their
upstream Apache-2.0 or MIT notices. Khronos `Vulkan-Headers` is pinned at commit
`2cd90f9d20df57eac214c148f3aed885372ddcfe` (Vulkan 1.4.321, verified by
`scripts/check_vulkan_headers.py`) and retains its Apache-2.0 license.
