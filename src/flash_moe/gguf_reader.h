#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace linger::flash_moe {

struct GgufTensorInfo {
  std::string name;
  std::uint32_t n_dims = 0;
  std::array<std::uint64_t, 4> ne{1, 1, 1, 1};
  std::uint32_t ggml_type = 0;
  std::uint64_t relative_offset = 0;
  std::uint64_t file_offset = 0;
  std::uint64_t byte_size = 0;
  std::size_t source_file_index = 0;
};

struct GgufFileInfo {
  std::filesystem::path path;
  std::uint32_t version = 0;
  std::uint64_t alignment = 32;
  std::uint64_t data_offset = 0;
  std::uint64_t file_size = 0;
  std::unordered_map<std::string, std::string> string_kv;
  std::unordered_map<std::string, std::uint64_t> uint_kv;
  std::vector<GgufTensorInfo> tensors;
};

bool ggml_type_block_info(std::uint32_t ggml_type, std::uint64_t &block_elems,
                          std::uint64_t &block_bytes);
std::uint64_t ggml_tensor_byte_size(std::uint32_t ggml_type,
                                    const std::array<std::uint64_t, 4> &ne,
                                    std::uint32_t n_dims);

bool parse_gguf_file(const std::filesystem::path &path, GgufFileInfo &out,
                     std::string &error, std::size_t source_file_index = 0);

// Discovers split GGUF files matching `<prefix>-00001-of-0000N.gguf` or returns
// `{primary_path}` for single-file GGUF models.
std::vector<std::filesystem::path>
discover_gguf_splits(const std::filesystem::path &primary_path);

} // namespace linger::flash_moe
