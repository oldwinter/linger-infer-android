#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace linger::flash_moe {

constexpr std::uint32_t kLfmeVersion = 1;
constexpr std::uint32_t kLfmeAlign4K = 4096;
constexpr std::uint32_t kLfmeAlign16K = 16384;
constexpr std::size_t kLfmeHeaderBytes = 128;
constexpr std::size_t kLfmeSlotEntryBytes = 64;
constexpr std::uint32_t kMaxLfmeLayers = 4096;
constexpr std::uint32_t kMaxLfmeExpertsPerLayer = 65536;
constexpr std::uint32_t kMaxLfmeShards = 4096;
constexpr std::uint64_t kMaxLfmeTotalSlots = 2000000ull;

struct LfmeSlotEntry {
  std::uint32_t layer_id = 0;
  std::uint32_t expert_id = 0;
  std::uint64_t file_offset = 0;
  std::uint64_t payload_bytes = 0;
  std::uint64_t aligned_bytes = 0;
  std::uint32_t gate_offset = 0;
  std::uint32_t gate_bytes = 0;
  std::uint32_t up_offset = 0;
  std::uint32_t up_bytes = 0;
  std::uint32_t down_offset = 0;
  std::uint32_t down_bytes = 0;
  std::uint32_t quant_type = 0;
  std::uint32_t crc32 = 0;
};

struct LfmeShardHeader {
  std::uint32_t version = kLfmeVersion;
  std::uint32_t page_alignment = kLfmeAlign16K;
  std::uint32_t n_layers = 0;
  std::uint32_t n_experts_per_layer = 0;
  std::uint64_t n_slots = 0;
  std::uint64_t slot_table_offset = kLfmeHeaderBytes;
  std::uint64_t data_start_offset = kLfmeAlign16K;
  std::uint32_t quant_type = 0;
  std::uint32_t hidden_dim = 0;
  std::uint32_t ffn_dim = 0;
  std::uint32_t flags = 1;
  std::array<std::uint8_t, 32> header_and_table_sha256{};
  std::array<std::uint8_t, 32> payload_sha256{};
};

struct LfmeShardInfo {
  std::string filename;
  std::filesystem::path resolved_path;
  std::uint64_t file_size = 0;
  std::string sha256_hex;
  std::uint32_t layer_begin = 0;
  std::uint32_t layer_end = 0;
  LfmeShardHeader header{};
  std::vector<LfmeSlotEntry> slots;
};

struct LfmeManifest {
  std::uint32_t version = kLfmeVersion;
  std::uint32_t alignment = kLfmeAlign16K;
  std::string model_fingerprint;
  std::uint32_t n_layers = 0;
  std::uint32_t n_experts_per_layer = 0;
  std::uint32_t quant_type = 0;
  std::uint32_t hidden_dim = 0;
  std::uint32_t ffn_dim = 0;
  std::vector<LfmeShardInfo> shards;
};

struct LfmeSlotLocation {
  std::size_t shard_index = 0;
  LfmeSlotEntry slot{};
};

struct ExpertPackOptions {
  std::uint32_t alignment = kLfmeAlign16K;
  std::uint32_t layers_per_shard = 8;
  bool verify_after_write = true;
};

struct ExpertPackSummary {
  std::uint32_t n_layers = 0;
  std::uint32_t n_experts_per_layer = 0;
  std::uint64_t total_slots = 0;
  std::uint64_t total_payload_bytes = 0;
  std::uint64_t total_disk_bytes = 0;
  std::uint32_t alignment = kLfmeAlign16K;
  std::size_t shard_count = 0;
  std::string model_fingerprint;
};

struct SyntheticExpertSlotInput {
  std::uint32_t layer_id = 0;
  std::uint32_t expert_id = 0;
  std::vector<std::uint8_t> gate;
  std::vector<std::uint8_t> up;
  std::vector<std::uint8_t> down;
  std::uint32_t quant_type = 0;
};

// Repacks MoE expert tensors from single or multi-file GGUF inputs into
// page-aligned contiguous LFME shards + experts_manifest.json.
bool repack_gguf_experts_to_lfme(
    const std::vector<std::filesystem::path> &gguf_inputs,
    const std::filesystem::path &output_dir, const ExpertPackOptions &options,
    ExpertPackSummary &summary, std::string &error);

// Writes a valid LFME pack directly from in-memory expert buffers (used by
// tests and custom packers).
bool write_lfme_pack_from_slots(
    const std::filesystem::path &output_dir, std::uint32_t n_layers,
    std::uint32_t n_experts_per_layer, std::uint32_t quant_type,
    std::uint32_t hidden_dim, std::uint32_t ffn_dim,
    const std::string &model_fingerprint,
    const std::vector<SyntheticExpertSlotInput> &slots,
    const ExpertPackOptions &options, ExpertPackSummary &summary,
    std::string &error);

// Verifies experts_manifest.json, every shard SHA-256, LFME header + table
// checksum, payload checksum, and 4 KiB / 16 KiB slot page alignment.
bool load_and_verify_lfme_pack(const std::filesystem::path &pack_dir,
                               LfmeManifest &out_manifest, std::string &error,
                               bool verify_payload_sha256 = true);

class LfmePackIndex {
public:
  bool open(const std::filesystem::path &pack_dir, std::string &error,
            bool verify_payload_sha256 = true);
  bool is_open() const { return open_; }
  const LfmeManifest &manifest() const { return manifest_; }
  const LfmeSlotLocation *find_slot(std::uint32_t layer_id,
                                    std::uint32_t expert_id) const;

private:
  static std::uint64_t pack_key(std::uint32_t layer_id,
                                std::uint32_t expert_id) {
    return (static_cast<std::uint64_t>(layer_id) << 32) | expert_id;
  }

  bool open_ = false;
  LfmeManifest manifest_{};
  std::unordered_map<std::uint64_t, LfmeSlotLocation> index_;
};

} // namespace linger::flash_moe
