# Third-party notices

## Clean-Room MIT Compliance

All `linger-infer-android` v0.1.0 and v0.2.0 runtime subsystems—including the
`LFME` v1 page-aligned expert pack format, GGUF reader/repacker, SHA-256/CRC32
verification, `O_DIRECT` + `preadv` + raw Linux `io_uring` syscall probe,
Cross-Layer Lookahead Expert Scheduler (LES), Elastic Slab Expert Cache and
millisecond LMK parking, Qwen4 `--ple` Engram UFS offloading store, and
Speculative Decoding coordinator—are 100% clean-room MIT implementations with
zero proprietary or commercial-restriction source code.

## llama.cpp

This project includes `ggml-org/llama.cpp` as a git submodule pinned at commit
`0376b39f91ade6d482b3a863771cb18114c6fa9e` (verified by `scripts/check_llama_commit.py`).
The upstream project is licensed under the MIT License.

## KleidiAI and Vulkan

KleidiAI integrations and Vulkan headers used by `llama.cpp` retain their
upstream Apache-2.0 or MIT notices. Khronos `Vulkan-Headers` is pinned at commit
`2cd90f9d20df57eac214c148f3aed885372ddcfe` (Vulkan 1.4.321, verified by
`scripts/check_vulkan_headers.py`) and retains its Apache-2.0 license.
