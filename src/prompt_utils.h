#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
namespace linger::internal {
std::string strip_closed_thinking_blocks(const std::string& text);
bool write_kv_snapshot(const std::filesystem::path& path, const std::string& model_hash, uint32_t context_tokens, const std::string& payload);
bool read_kv_snapshot(const std::filesystem::path& path, const std::string& model_hash, uint32_t context_tokens, std::string& payload);
}
