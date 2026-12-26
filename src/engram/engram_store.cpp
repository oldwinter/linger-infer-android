#include "engram/engram_store.h"
#include "flash_moe/checked_math.h"
#include "flash_moe/gguf_reader.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace linger::engram {
namespace {

constexpr std::size_t kStandaloneHeaderSize = 64;
constexpr std::uint64_t kMaxEngramRowDim = 1ull << 20;  // 1M elements per row

bool is_supported_engram_ggml_type(std::uint32_t ggml_type) {
  return ggml_type == 0 || ggml_type == 1 || ggml_type == 2 ||
         ggml_type == 8 || ggml_type == kGgmlTypeIq4Nl || ggml_type == 30;
}

float bf16_to_f32(std::uint16_t h) {
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void put_u32(std::uint8_t *dst, std::size_t off, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    dst[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
void put_u64(std::uint8_t *dst, std::size_t off, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    dst[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}
std::uint32_t get_u32(const std::uint8_t *src, std::size_t off) {
  std::uint32_t v = 0;
  for (int i = 3; i >= 0; --i)
    v = (v << 8) | src[off + i];
  return v;
}
std::uint64_t get_u64(const std::uint8_t *src, std::size_t off) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i)
    v = (v << 8) | src[off + i];
  return v;
}

std::uint16_t load_le16(const std::uint8_t *src) {
  return static_cast<std::uint16_t>(src[0]) |
         (static_cast<std::uint16_t>(src[1]) << 8);
}

float fp16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t frac = h & 0x03ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign;
    } else {
      float val = std::ldexp(static_cast<float>(frac), -24);
      return sign ? -val : val;
    }
  } else if (exp == 31) {
    if (frac == 0) {
      bits = sign | 0x7f800000u;
    } else {
      // Quiet FP16 signaling NaNs (bit 22 = 0x00400000) so all 65,536 fp16
      // bit patterns match ggml_fp16_to_fp32 bit-for-bit (0x7c01 -> 0x7fc02000).
      bits = sign | 0x7f800000u | 0x00400000u | (frac << 13);
    }
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

bool pread_exact(int fd, std::uint64_t offset, void *dst, std::size_t length) {
  auto *out = static_cast<std::uint8_t *>(dst);
  std::size_t done = 0;
  while (done < length) {
    ssize_t n = -1;
    do {
      n = ::pread(fd, out + done, length - done,
                  static_cast<off_t>(offset + done));
    } while (n < 0 && errno == EINTR);
    if (n <= 0)
      return false;
    done += static_cast<std::size_t>(n);
  }
  return true;
}

const linger::flash_moe::GgufTensorInfo *
find_engram_tensor(const linger::flash_moe::GgufFileInfo &info,
                   bool allow_token_embd_fallback) {
  for (const auto &t : info.tensors) {
    if (t.name.find("per_layer_token_embd") != std::string::npos ||
        t.name.find("per_layer_tok_embd") != std::string::npos ||
        t.name.find("engram") != std::string::npos) {
      return &t;
    }
  }
  if (allow_token_embd_fallback) {
    for (const auto &t : info.tensors) {
      if (t.name.find("token_embd") != std::string::npos) {
        return &t;
      }
    }
  }
  return nullptr;
}

} // namespace

bool dequantize_engram_row(std::uint32_t ggml_type, const std::uint8_t *raw,
                           std::size_t raw_bytes, std::uint32_t row_dim,
                           std::vector<float> &out) {
  if (raw == nullptr || row_dim == 0 || row_dim > kMaxEngramRowDim ||
      !is_supported_engram_ggml_type(ggml_type)) {
    return false;
  }
  std::uint64_t blk_elems = 0;
  std::uint64_t blk_bytes = 0;
  if (!linger::flash_moe::ggml_type_block_info(ggml_type, blk_elems,
                                               blk_bytes) ||
      blk_elems == 0 || (row_dim % blk_elems) != 0) {
    return false;
  }
  std::uint64_t expected_bytes = 0;
  if (!linger::flash_moe::checked_mul_u64(
          static_cast<std::uint64_t>(row_dim) / blk_elems, blk_bytes,
          &expected_bytes) ||
      raw_bytes < expected_bytes) {
    return false;
  }

  out.resize(row_dim);
  switch (ggml_type) {
  case 0:  // F32
    std::memcpy(out.data(), raw, static_cast<std::size_t>(row_dim) * 4u);
    return true;
  case 1:  // F16
    for (std::uint32_t i = 0; i < row_dim; ++i) {
      out[i] = fp16_to_f32(load_le16(raw + static_cast<std::size_t>(i) * 2u));
    }
    return true;
  case 2: {  // Q4_0 (block=32, 2B f16 scale + 16B nibbles)
    const std::uint32_t blocks = row_dim / 32u;
    for (std::uint32_t b = 0; b < blocks; ++b) {
      const std::uint8_t *blk = raw + static_cast<std::size_t>(b) * 18u;
      const float d = fp16_to_f32(load_le16(blk));
      for (std::uint32_t j = 0; j < 16u; ++j) {
        const std::uint8_t packed = blk[2u + j];
        const int lo = static_cast<int>(packed & 0x0fu) - 8;
        const int hi = static_cast<int>(packed >> 4) - 8;
        out[static_cast<std::size_t>(b) * 32u + j] = d * static_cast<float>(lo);
        out[static_cast<std::size_t>(b) * 32u + j + 16u] =
            d * static_cast<float>(hi);
      }
    }
    return true;
  }
  case 8: {  // Q8_0 (block=32, 2B f16 scale + 32B int8)
    const std::uint32_t blocks = row_dim / 32u;
    for (std::uint32_t b = 0; b < blocks; ++b) {
      const std::uint8_t *blk = raw + static_cast<std::size_t>(b) * 34u;
      const float d = fp16_to_f32(load_le16(blk));
      for (std::uint32_t j = 0; j < 32u; ++j) {
        std::int8_t q = 0;
        std::memcpy(&q, blk + 2u + j, sizeof(q));
        out[static_cast<std::size_t>(b) * 32u + j] = d * static_cast<float>(q);
      }
    }
    return true;
  }
  case kGgmlTypeIq4Nl: {  // IQ4_NL (ggml_type=20, QK4_NL=32, 2B f16 d + 16B qs)
    const std::uint32_t blocks = row_dim / kQk4Nl;
    for (std::uint32_t b = 0; b < blocks; ++b) {
      const std::uint8_t *blk =
          raw + static_cast<std::size_t>(b) * kBlockIq4NlBytes;
      const float d = fp16_to_f32(load_le16(blk));
      for (std::uint32_t j = 0; j < kQk4Nl / 2u; ++j) {
        const std::uint8_t packed = blk[2u + j];
        out[static_cast<std::size_t>(b) * kQk4Nl + j] =
            d * static_cast<float>(kValuesIq4Nl[packed & 0x0fu]);
        out[static_cast<std::size_t>(b) * kQk4Nl + j + (kQk4Nl / 2u)] =
            d * static_cast<float>(kValuesIq4Nl[packed >> 4]);
      }
    }
    return true;
  }
  case 30:  // BF16
    for (std::uint32_t i = 0; i < row_dim; ++i) {
      out[i] = bf16_to_f32(load_le16(raw + static_cast<std::size_t>(i) * 2u));
    }
    return true;
  default:
    return false;
  }
}

EngramOffloadStore::~EngramOffloadStore() { close(); }

bool EngramOffloadStore::open(const std::filesystem::path &path,
                              std::uint64_t max_resident_bytes, bool use_mmap,
                              std::string &error) {
  std::lock_guard lock(mu_);
  close();

  const long pgsz = ::sysconf(_SC_PAGESIZE);
  os_page_size_ = pgsz > 0 ? static_cast<std::size_t>(pgsz) : 4096u;
  max_resident_bytes_ =
      std::max<std::uint64_t>(max_resident_bytes, os_page_size_);

  std::error_code ec;
  auto fsize = std::filesystem::file_size(path, ec);
  if (ec || fsize < 16) {
    error = "engram PLE file missing or too small: " + path.string();
    return false;
  }

  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    error = "failed opening engram PLE file: " + path.string();
    return false;
  }

  char magic[8]{};
  if (!pread_exact(fd, 0, magic, sizeof(magic))) {
    ::close(fd);
    error = "failed reading engram PLE header";
    return false;
  }

  if (std::memcmp(magic, "GGUF", 4) == 0) {
    linger::flash_moe::GgufFileInfo chosen_info{};
    const linger::flash_moe::GgufTensorInfo *chosen = nullptr;
    std::filesystem::path backing_path = path;

    if (!linger::flash_moe::parse_gguf_file(path, chosen_info, error)) {
      ::close(fd);
      return false;
    }
    chosen = find_engram_tensor(chosen_info, false);

    // Support Unsloth multi-split GGUF layouts (e.g. Qwen4-35B-A3B Split-2
    // holding `per_layer_token_embd.weight` with ggml_type=20 IQ4_NL) even
    // when caller passes Split-1 path.
    if (!chosen) {
      const auto splits = linger::flash_moe::discover_gguf_splits(path);
      for (const auto &shard : splits) {
        if (shard == path)
          continue;
        linger::flash_moe::GgufFileInfo shard_info{};
        std::string shard_err;
        if (!linger::flash_moe::parse_gguf_file(shard, shard_info, shard_err)) {
          continue;
        }
        if (find_engram_tensor(shard_info, false) != nullptr) {
          chosen_info = std::move(shard_info);
          chosen = find_engram_tensor(chosen_info, false);
          backing_path = shard;
          break;
        }
      }
    }
    if (!chosen) {
      chosen = find_engram_tensor(chosen_info, true);
    }
    if (!chosen) {
      ::close(fd);
      error = "GGUF contains no PLE/Engram embedding tensor: " + path.string();
      return false;
    }

    if (backing_path != path) {
      ::close(fd);
      fsize = std::filesystem::file_size(backing_path, ec);
      if (ec || fsize < 16) {
        error = "engram split shard missing or too small: " +
                backing_path.string();
        return false;
      }
      fd = ::open(backing_path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        error = "failed opening engram split shard: " + backing_path.string();
        return false;
      }
    }

    if (!is_supported_engram_ggml_type(chosen->ggml_type)) {
      ::close(fd);
      error = "unsupported Engram ggml_type=" +
              std::to_string(chosen->ggml_type);
      return false;
    }
    std::uint64_t blk_elems = 0, blk_bytes = 0;
    if (!linger::flash_moe::ggml_type_block_info(chosen->ggml_type, blk_elems,
                                                 blk_bytes) ||
        chosen->ne[0] == 0 || chosen->ne[0] > kMaxEngramRowDim ||
        chosen->ne[0] % blk_elems != 0) {
      ::close(fd);
      error = "invalid Engram tensor row_dim or quantization block alignment";
      return false;
    }
    std::uint64_t computed_row_bytes = 0;
    if (!linger::flash_moe::checked_mul_u64(chosen->ne[0] / blk_elems,
                                            blk_bytes, &computed_row_bytes) ||
        computed_row_bytes == 0) {
      ::close(fd);
      error = "Engram tensor row_bytes overflow";
      return false;
    }
    std::uint64_t computed_rows = chosen->n_dims >= 2 ? chosen->ne[1] : 1;
    for (std::uint32_t d = 2; d < chosen->n_dims; ++d) {
      if (!linger::flash_moe::checked_mul_u64(computed_rows, chosen->ne[d],
                                              &computed_rows)) {
        ::close(fd);
        error = "Engram tensor row count overflow";
        return false;
      }
    }
    if (computed_rows == 0 || chosen->file_offset > fsize ||
        computed_rows > (static_cast<std::uint64_t>(fsize) - chosen->file_offset) /
                            computed_row_bytes) {
      ::close(fd);
      error = "Engram GGUF tensor bounds exceed file size";
      return false;
    }
    std::uint64_t computed_table_bytes = 0;
    if (!linger::flash_moe::checked_mul_u64(computed_row_bytes, computed_rows,
                                            &computed_table_bytes) ||
        computed_table_bytes != chosen->byte_size ||
        computed_table_bytes >
            static_cast<std::uint64_t>(fsize) - chosen->file_offset) {
      ::close(fd);
      error = "Engram GGUF tensor byte_size mismatch or overflow";
      return false;
    }
    row_dim_ = static_cast<std::uint32_t>(chosen->ne[0]);
    row_bytes_ = computed_row_bytes;
    n_rows_ = computed_rows;
    ggml_type_ = chosen->ggml_type;
    table_offset_ = chosen->file_offset;
    table_bytes_ = computed_table_bytes;
    file_size_ = static_cast<std::uint64_t>(fsize);
    is_gguf_backing_ = true;
  } else if (std::memcmp(magic, "LENGRAM1", 8) == 0) {
    if (fsize < kStandaloneHeaderSize) {
      ::close(fd);
      error = "truncated LENGRAM1 table";
      return false;
    }
    std::array<std::uint8_t, kStandaloneHeaderSize> hdr{};
    if (!pread_exact(fd, 0, hdr.data(), hdr.size())) {
      ::close(fd);
      error = "failed reading LENGRAM1 header";
      return false;
    }
    const std::uint32_t version = get_u32(hdr.data(), 8);
    ggml_type_ = get_u32(hdr.data(), 12);
    row_dim_ = get_u32(hdr.data(), 16);
    n_rows_ = get_u64(hdr.data(), 24);
    table_offset_ = get_u64(hdr.data(), 32);
    std::uint64_t blk_elems = 0, blk_bytes = 0;
    if (version != 1 || !is_supported_engram_ggml_type(ggml_type_) ||
        n_rows_ == 0 || row_dim_ == 0 || row_dim_ > kMaxEngramRowDim ||
        !linger::flash_moe::ggml_type_block_info(ggml_type_, blk_elems,
                                                 blk_bytes) ||
        row_dim_ % blk_elems != 0) {
      ::close(fd);
      error = "invalid or unsupported LENGRAM1 header metadata";
      return false;
    }
    if (!linger::flash_moe::checked_mul_u64(
            static_cast<std::uint64_t>(row_dim_) / blk_elems, blk_bytes,
            &row_bytes_) ||
        row_bytes_ == 0) {
      ::close(fd);
      error = "LENGRAM1 row_bytes overflow";
      return false;
    }
    const std::uint64_t fsize_u64 = static_cast<std::uint64_t>(fsize);
    if (table_offset_ < kStandaloneHeaderSize || table_offset_ > fsize_u64 ||
        n_rows_ > (fsize_u64 - table_offset_) / row_bytes_ ||
        !linger::flash_moe::checked_mul_u64(row_bytes_, n_rows_,
                                            &table_bytes_) ||
        table_bytes_ > fsize_u64 - table_offset_) {
      ::close(fd);
      error = "LENGRAM1 payload out of bounds or overflow";
      return false;
    }
    file_size_ = fsize_u64;
    is_gguf_backing_ = false;
  } else {
    ::close(fd);
    error = "unrecognized Engram PLE format (expected GGUF or LENGRAM1)";
    return false;
  }

  fd_ = fd;
  using_mmap_ = false;
  if (use_mmap) {
    void *ptr = ::mmap(nullptr, static_cast<std::size_t>(fsize), PROT_READ,
                       MAP_PRIVATE, fd_, 0);
    if (ptr != MAP_FAILED) {
      mapped_ptr_ = ptr;
      mapped_len_ = static_cast<std::size_t>(fsize);
      using_mmap_ = true;
#if defined(MADV_RANDOM)
      // Disable OS sequential readahead so sparse lookups never bloat RSS.
      ::madvise(mapped_ptr_, mapped_len_, MADV_RANDOM);
#endif
    }
  }

  open_ = true;
  return true;
}

void EngramOffloadStore::close() {
  if (mapped_ptr_ != nullptr && mapped_len_ > 0) {
#if defined(MADV_DONTNEED)
    ::madvise(mapped_ptr_, mapped_len_, MADV_DONTNEED);
#endif
    ::munmap(mapped_ptr_, mapped_len_);
  }
  mapped_ptr_ = nullptr;
  mapped_len_ = 0;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  page_fifo_.clear();
  resident_pages_.clear();
  row_fifo_.clear();
  row_cache_.clear();
  row_cache_bytes_ = 0;
  file_size_ = 0;
  open_ = false;
  using_mmap_ = false;
}

void EngramOffloadStore::track_mmap_pages_locked(std::uint64_t byte_begin,
                                                 std::uint64_t byte_end) {
  if (!using_mmap_ || mapped_ptr_ == nullptr || byte_end <= byte_begin)
    return;
  const std::uint64_t max_pages =
      std::max<std::uint64_t>(1, max_resident_bytes_ / os_page_size_);
  const std::uint64_t p_first = byte_begin / os_page_size_;
  const std::uint64_t p_last = (byte_end - 1) / os_page_size_;

  for (std::uint64_t p = p_first; p <= p_last; ++p) {
    if (resident_pages_.count(p) != 0) {
      ++cache_hits_;
      continue;
    }
    resident_pages_.insert(p);
    page_fifo_.push_back(p);
  }

  while (resident_pages_.size() > max_pages && !page_fifo_.empty()) {
    const std::uint64_t evict_p = page_fifo_.front();
    page_fifo_.pop_front();
    if (resident_pages_.erase(evict_p) > 0) {
      const std::size_t off = static_cast<std::size_t>(evict_p * os_page_size_);
      if (off < mapped_len_) {
        const std::size_t len =
            std::min<std::size_t>(os_page_size_, mapped_len_ - off);
#if defined(MADV_DONTNEED)
        ::madvise(static_cast<std::uint8_t *>(mapped_ptr_) + off, len,
                  MADV_DONTNEED);
#endif
      }
      ++page_evictions_;
    }
  }
}

bool EngramOffloadStore::read_raw_row_locked(
    std::uint64_t row_id, std::vector<std::uint8_t> &raw_out,
    std::string *error) {
  if (!open_ || row_id >= n_rows_ || row_bytes_ == 0) {
    if (error)
      *error = "engram row_id out of range";
    return false;
  }
  std::uint64_t rel_offset = 0;
  std::uint64_t offset = 0;
  if (!linger::flash_moe::checked_mul_u64(row_id, row_bytes_, &rel_offset) ||
      !linger::flash_moe::checked_add_u64(table_offset_, rel_offset, &offset) ||
      offset > file_size_ || row_bytes_ > file_size_ - offset) {
    if (error)
      *error = "engram row offset overflow or out of bounds";
    return false;
  }
  ++lookups_;

  if (using_mmap_ && mapped_ptr_ != nullptr) {
    if (offset > mapped_len_ || row_bytes_ > mapped_len_ - offset) {
      if (error)
        *error = "engram mmap offset out of range";
      return false;
    }
    raw_out.resize(static_cast<std::size_t>(row_bytes_));
    std::memcpy(raw_out.data(),
                static_cast<const std::uint8_t *>(mapped_ptr_) + offset,
                static_cast<std::size_t>(row_bytes_));
    track_mmap_pages_locked(offset, offset + row_bytes_);
    return true;
  }

  auto it = row_cache_.find(row_id);
  if (it != row_cache_.end()) {
    ++cache_hits_;
    raw_out = it->second;
    return true;
  }

  raw_out.resize(static_cast<std::size_t>(row_bytes_));
  if (!pread_exact(fd_, offset, raw_out.data(),
                   static_cast<std::size_t>(row_bytes_))) {
    if (error)
      *error = "engram pread failed";
    return false;
  }

  // Enforce bounded residency for pread fallback cache too.
  while (row_cache_bytes_ + row_bytes_ > max_resident_bytes_ &&
         !row_fifo_.empty()) {
    const std::uint64_t victim = row_fifo_.front();
    row_fifo_.pop_front();
    auto vit = row_cache_.find(victim);
    if (vit != row_cache_.end()) {
      row_cache_bytes_ = row_cache_bytes_ >= vit->second.size()
                             ? row_cache_bytes_ - vit->second.size()
                             : 0;
      row_cache_.erase(vit);
      ++page_evictions_;
    }
  }
  if (row_bytes_ <= max_resident_bytes_) {
    row_cache_[row_id] = raw_out;
    row_fifo_.push_back(row_id);
    row_cache_bytes_ += row_bytes_;
  }
  return true;
}

bool EngramOffloadStore::lookup_row(std::uint64_t row_id,
                                    std::vector<float> &out_f32,
                                    std::string *error) {
  std::vector<std::uint8_t> raw;
  std::uint32_t gtype = 0;
  std::uint32_t dim = 0;
  {
    std::lock_guard lock(mu_);
    if (!read_raw_row_locked(row_id, raw, error))
      return false;
    gtype = ggml_type_;
    dim = row_dim_;
  }
  if (!dequantize_engram_row(gtype, raw.data(), raw.size(), dim, out_f32)) {
    if (error)
      *error = "failed dequantizing engram row";
    return false;
  }
  return true;
}

std::uint64_t EngramOffloadStore::hash_ngram_row(const std::uint32_t *tokens,
                                                 std::size_t token_count,
                                                 std::uint32_t layer_id,
                                                 std::uint64_t n_rows) {
  if (n_rows == 0 || tokens == nullptr || token_count == 0)
    return 0;
  std::uint64_t h =
      1469598103934665603ull ^
      (static_cast<std::uint64_t>(layer_id) * 0x9e3779b97f4a7c15ull);
  for (std::size_t i = 0; i < token_count; ++i) {
    h ^= static_cast<std::uint64_t>(tokens[i]);
    h *= 1099511628211ull;
  }
  return h % n_rows;
}

bool EngramOffloadStore::lookup_ngram(const std::uint32_t *tokens,
                                      std::size_t token_count,
                                      std::uint32_t layer_id,
                                      std::vector<float> &out_f32,
                                      std::string *error) {
  if (tokens == nullptr || token_count == 0) {
    if (error)
      *error = "engram lookup_ngram requires non-null, non-empty tokens";
    return false;
  }
  std::uint64_t rows = 0;
  {
    std::lock_guard lock(mu_);
    if (!open_ || n_rows_ == 0) {
      if (error)
        *error = "engram store is not open";
      return false;
    }
    rows = n_rows_;
  }
  const std::uint64_t row_id =
      hash_ngram_row(tokens, token_count, layer_id, rows);
  return lookup_row(row_id, out_f32, error);
}

std::size_t EngramOffloadStore::prefetch_rows(const std::uint64_t *row_ids,
                                              std::size_t count) {
  if (row_ids == nullptr || count == 0)
    return 0;
  std::lock_guard lock(mu_);
  if (!open_ || n_rows_ == 0 || row_bytes_ == 0)
    return 0;

  const std::size_t max_budget_rows = static_cast<std::size_t>(
      std::max<std::uint64_t>(1u, max_resident_bytes_ / row_bytes_));
  const std::size_t limit = std::min<std::size_t>(count, max_budget_rows);
  std::size_t done = 0;

  for (std::size_t i = 0; i < limit; ++i) {
    const std::uint64_t row_id = row_ids[i];
    if (row_id >= n_rows_)
      continue;
    std::uint64_t rel_offset = 0;
    std::uint64_t offset = 0;
    if (!linger::flash_moe::checked_mul_u64(row_id, row_bytes_, &rel_offset) ||
        !linger::flash_moe::checked_add_u64(table_offset_, rel_offset,
                                            &offset) ||
        offset > file_size_ || row_bytes_ > file_size_ - offset) {
      continue;
    }
    if (using_mmap_ && mapped_ptr_ != nullptr) {
      if (offset <= mapped_len_ && row_bytes_ <= mapped_len_ - offset) {
#if defined(MADV_WILLNEED)
        const std::size_t page_start =
            static_cast<std::size_t>((offset / os_page_size_) * os_page_size_);
        const std::size_t end_byte =
            static_cast<std::size_t>(offset + row_bytes_);
        const std::size_t advice_len =
            std::min<std::size_t>(mapped_len_ - page_start,
                                  end_byte - page_start);
        ::madvise(static_cast<std::uint8_t *>(mapped_ptr_) + page_start,
                  advice_len, MADV_WILLNEED);
#endif
        track_mmap_pages_locked(offset, offset + row_bytes_);
        ++prefetches_;
        ++done;
      }
    } else {
      if (row_cache_.count(row_id) == 0 && row_bytes_ <= max_resident_bytes_) {
        std::vector<std::uint8_t> raw(static_cast<std::size_t>(row_bytes_));
        if (pread_exact(fd_, offset, raw.data(), raw.size())) {
          while (row_cache_bytes_ + row_bytes_ > max_resident_bytes_ &&
                 !row_fifo_.empty()) {
            const std::uint64_t victim = row_fifo_.front();
            row_fifo_.pop_front();
            auto vit = row_cache_.find(victim);
            if (vit != row_cache_.end()) {
              row_cache_bytes_ = row_cache_bytes_ >= vit->second.size()
                                     ? row_cache_bytes_ - vit->second.size()
                                     : 0;
              row_cache_.erase(vit);
              ++page_evictions_;
            }
          }
          row_cache_[row_id] = std::move(raw);
          row_fifo_.push_back(row_id);
          row_cache_bytes_ += row_bytes_;
          ++prefetches_;
          ++done;
        }
      } else {
        ++prefetches_;
        ++done;
      }
    }
  }
  return done;
}

bool EngramOffloadStore::prefetch_ngram(const std::uint32_t *tokens,
                                        std::size_t token_count,
                                        std::uint32_t layer_id) {
  if (tokens == nullptr || token_count == 0)
    return false;
  std::uint64_t rows = 0;
  {
    std::lock_guard lock(mu_);
    if (!open_ || n_rows_ == 0)
      return false;
    rows = n_rows_;
  }
  const std::uint64_t row_id =
      hash_ngram_row(tokens, token_count, layer_id, rows);
  return prefetch_rows(&row_id, 1u) == 1u;
}

std::uint64_t EngramOffloadStore::evict_all_resident() {
  std::lock_guard lock(mu_);
  if (!open_)
    return 0;
  std::uint64_t freed = 0;
  if (using_mmap_ && mapped_ptr_ != nullptr && mapped_len_ > 0) {
    freed = static_cast<std::uint64_t>(resident_pages_.size()) * os_page_size_;
    page_evictions_ += resident_pages_.size();
#if defined(MADV_DONTNEED)
    ::madvise(mapped_ptr_, mapped_len_, MADV_DONTNEED);
#endif
    resident_pages_.clear();
    page_fifo_.clear();
  }
  if (!row_cache_.empty()) {
    freed += row_cache_bytes_;
    page_evictions_ += row_cache_.size();
    row_cache_.clear();
    row_fifo_.clear();
    row_cache_bytes_ = 0;
  }
  return freed;
}

EngramStats EngramOffloadStore::stats() const {
  std::lock_guard lock(mu_);
  EngramStats s{};
  s.n_rows = n_rows_;
  s.row_dim = row_dim_;
  s.ggml_type = ggml_type_;
  s.row_bytes = row_bytes_;
  s.table_bytes = table_bytes_;
  s.resident_bytes =
      using_mmap_
          ? static_cast<std::uint64_t>(resident_pages_.size()) * os_page_size_
          : row_cache_bytes_;
  s.max_resident_bytes = max_resident_bytes_;
  s.lookups = lookups_;
  s.cache_hits = cache_hits_;
  s.page_evictions = page_evictions_;
  s.prefetches = prefetches_;
  s.using_mmap = using_mmap_;
  s.is_gguf_backing = is_gguf_backing_;
  return s;
}

bool EngramOffloadStore::write_standalone_table(
    const std::filesystem::path &path, std::uint64_t n_rows,
    std::uint32_t row_dim, std::uint32_t ggml_type,
    const std::uint8_t *raw_data, std::size_t raw_bytes, std::string &error) {
  std::uint64_t blk_elems = 0, blk_bytes = 0;
  if (n_rows == 0 || row_dim == 0 || row_dim > kMaxEngramRowDim ||
      !is_supported_engram_ggml_type(ggml_type) ||
      !linger::flash_moe::ggml_type_block_info(ggml_type, blk_elems,
                                               blk_bytes) ||
      row_dim % blk_elems != 0) {
    error = "invalid or unsupported standalone engram parameters";
    return false;
  }
  std::uint64_t row_bytes = 0;
  std::uint64_t expected_bytes = 0;
  if (!linger::flash_moe::checked_mul_u64(
          static_cast<std::uint64_t>(row_dim) / blk_elems, blk_bytes,
          &row_bytes) ||
      !linger::flash_moe::checked_mul_u64(n_rows, row_bytes, &expected_bytes) ||
      raw_bytes != expected_bytes) {
    error = "raw_bytes does not match n_rows * row_bytes";
    return false;
  }
  std::array<std::uint8_t, kStandaloneHeaderSize> hdr{};
  std::memcpy(hdr.data(), "LENGRAM1", 8);
  put_u32(hdr.data(), 8, 1);
  put_u32(hdr.data(), 12, ggml_type);
  put_u32(hdr.data(), 16, row_dim);
  put_u64(hdr.data(), 24, n_rows);
  put_u64(hdr.data(), 32, kStandaloneHeaderSize);

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    error = "failed creating standalone engram file: " + path.string();
    return false;
  }
  out.write(reinterpret_cast<const char *>(hdr.data()), hdr.size());
  out.write(reinterpret_cast<const char *>(raw_data),
            static_cast<std::streamsize>(raw_bytes));
  out.flush();
  if (!out) {
    error = "failed writing standalone engram file";
    return false;
  }
  return true;
}

} // namespace linger::engram
