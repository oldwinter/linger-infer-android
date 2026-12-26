#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace linger::engram {

// Exact 16-entry non-linear quantization table from upstream MIT llama.cpp
// `ggml/src/ggml-common.h` (`kvalues_iq4nl`, ggml_type=20, QK4_NL=32).
inline constexpr std::uint32_t kGgmlTypeIq4Nl = 20u;
inline constexpr std::uint32_t kQk4Nl = 32u;
inline constexpr std::size_t kBlockIq4NlBytes = 18u;  // 2B fp16 d + 16B qs
inline constexpr std::array<std::int8_t, 16> kValuesIq4Nl = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89,  113};

struct EngramStats {
  std::uint64_t n_rows = 0;
  std::uint32_t row_dim = 0;
  std::uint32_t ggml_type = 0;
  std::uint64_t row_bytes = 0;
  std::uint64_t table_bytes = 0;
  std::uint64_t resident_bytes = 0;
  std::uint64_t max_resident_bytes = 0;
  std::uint64_t lookups = 0;
  std::uint64_t cache_hits = 0;
  std::uint64_t page_evictions = 0;
  std::uint64_t prefetches = 0;
  bool using_mmap = false;
  bool is_gguf_backing = false;
};

// Standalone bounds-checked row dequantizer supporting F32 (0), F16 (1),
// Q4_0 (2), Q8_0 (8), IQ4_NL (20), and BF16 (30) with zero-UB byte loads.
bool dequantize_engram_row(std::uint32_t ggml_type, const std::uint8_t *raw,
                           std::size_t raw_bytes, std::uint32_t row_dim,
                           std::vector<float> &out);

// CPU-only lazy demand lookup store for Qwen4 20B / 35B-A3B Engram
// (`per_layer_token_embd.weight`, including Unsloth Split-2 `IQ4_NL`
// `ggml_type=20`) tables stored on UFS flash. Enforces a strict residency
// watermark using MADV_RANDOM + MADV_DONTNEED page eviction (or bounded pread
// row cache) so large 11-13 GB tables never crowd GPU/HTP VA or MoE/KV RAM.
class EngramOffloadStore {
public:
  EngramOffloadStore() = default;
  ~EngramOffloadStore();

  EngramOffloadStore(const EngramOffloadStore &) = delete;
  EngramOffloadStore &operator=(const EngramOffloadStore &) = delete;

  // Opens either a GGUF file (or auto-discovered split shard) containing a
  // PLE/Engram embedding tensor OR a companion LENGRAM1 binary table file.
  bool open(const std::filesystem::path &path, std::uint64_t max_resident_bytes,
            bool use_mmap, std::string &error);
  void close();

  bool is_open() const { return open_; }

  // Lazily looks up a single embedding row on CPU and dequantizes to F32.
  bool lookup_row(std::uint64_t row_id, std::vector<float> &out_f32,
                  std::string *error = nullptr);

  // Computes a deterministic sparse n-gram hash into the Engram table and
  // performs a lazy CPU row lookup.
  bool lookup_ngram(const std::uint32_t *tokens, std::size_t token_count,
                    std::uint32_t layer_id, std::vector<float> &out_f32,
                    std::string *error = nullptr);

  // Bounded UFS prefetch hint for upcoming rows (MADV_WILLNEED for mmap or
  // bounded cache warmup for pread). Returns number of valid rows prefetched.
  std::size_t prefetch_rows(const std::uint64_t *row_ids, std::size_t count);

  // Prefetches the sparse n-gram row for `(tokens, layer_id)` ahead of use.
  bool prefetch_ngram(const std::uint32_t *tokens, std::size_t token_count,
                      std::uint32_t layer_id);

  // Immediately drops resident mapped pages (MADV_DONTNEED) and clears row
  // cache (called from linger_infer_park_expert_memory / trim_memory).
  std::uint64_t evict_all_resident();

  EngramStats stats() const;

  // Helper to write a standalone LENGRAM1 binary table (for tests/packers).
  static bool write_standalone_table(const std::filesystem::path &path,
                                     std::uint64_t n_rows,
                                     std::uint32_t row_dim,
                                     std::uint32_t ggml_type,
                                     const std::uint8_t *raw_data,
                                     std::size_t raw_bytes, std::string &error);

  static std::uint64_t hash_ngram_row(const std::uint32_t *tokens,
                                      std::size_t token_count,
                                      std::uint32_t layer_id,
                                      std::uint64_t n_rows);

private:
  bool read_raw_row_locked(std::uint64_t row_id,
                           std::vector<std::uint8_t> &raw_out,
                           std::string *error);
  void track_mmap_pages_locked(std::uint64_t byte_begin,
                               std::uint64_t byte_end);

  mutable std::mutex mu_;
  bool open_ = false;
  bool is_gguf_backing_ = false;
  bool using_mmap_ = false;
  int fd_ = -1;
  void *mapped_ptr_ = nullptr;
  std::size_t mapped_len_ = 0;

  std::uint64_t table_offset_ = 0;
  std::uint64_t file_size_ = 0;
  std::uint64_t n_rows_ = 0;
  std::uint32_t row_dim_ = 0;
  std::uint32_t ggml_type_ = 0;
  std::uint64_t row_bytes_ = 0;
  std::uint64_t table_bytes_ = 0;
  std::uint64_t max_resident_bytes_ = 64ull * 1024ull * 1024ull;
  std::size_t os_page_size_ = 4096;

  // Bounded mmap touched-page ring for deterministic MADV_DONTNEED eviction.
  std::deque<std::uint64_t> page_fifo_;
  std::unordered_set<std::uint64_t> resident_pages_;

  // Bounded pread fallback row cache.
  std::deque<std::uint64_t> row_fifo_;
  std::unordered_map<std::uint64_t, std::vector<std::uint8_t>> row_cache_;
  std::uint64_t row_cache_bytes_ = 0;

  std::uint64_t lookups_ = 0;
  std::uint64_t cache_hits_ = 0;
  std::uint64_t page_evictions_ = 0;
  std::uint64_t prefetches_ = 0;
};

} // namespace linger::engram
