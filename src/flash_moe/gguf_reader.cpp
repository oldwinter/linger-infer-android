#include "flash_moe/gguf_reader.h"
#include "flash_moe/checked_math.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>

namespace linger::flash_moe {
namespace {

constexpr std::uint32_t kGgufTypeUint8 = 0;
constexpr std::uint32_t kGgufTypeInt8 = 1;
constexpr std::uint32_t kGgufTypeUint16 = 2;
constexpr std::uint32_t kGgufTypeInt16 = 3;
constexpr std::uint32_t kGgufTypeUint32 = 4;
constexpr std::uint32_t kGgufTypeInt32 = 5;
constexpr std::uint32_t kGgufTypeFloat32 = 6;
constexpr std::uint32_t kGgufTypeBool = 7;
constexpr std::uint32_t kGgufTypeString = 8;
constexpr std::uint32_t kGgufTypeArray = 9;
constexpr std::uint32_t kGgufTypeUint64 = 10;
constexpr std::uint32_t kGgufTypeInt64 = 11;
constexpr std::uint32_t kGgufTypeFloat64 = 12;

constexpr std::uint64_t kMaxStringLen = 16ull * 1024ull * 1024ull;
constexpr std::uint64_t kMaxArrayLen = 16ull * 1024ull * 1024ull;
constexpr std::uint64_t kMaxKvCount = 1000000ull;
constexpr std::uint64_t kMaxTensorCount = 1000000ull;

class BinaryCursor {
public:
  BinaryCursor(std::ifstream &stream, std::uint64_t size)
      : stream_(stream), size_(size) {}

  bool read_bytes(void *dst, std::size_t n) {
    if (pos_ > size_ || n > size_ - pos_)
      return false;
    stream_.read(static_cast<char *>(dst), static_cast<std::streamsize>(n));
    if (static_cast<std::size_t>(stream_.gcount()) != n)
      return false;
    pos_ += n;
    return true;
  }

  bool skip(std::uint64_t n) {
    if (pos_ > size_ || n > size_ - pos_)
      return false;
    pos_ += n;
    stream_.seekg(static_cast<std::streamoff>(pos_), std::ios::beg);
    return static_cast<bool>(stream_);
  }

  template <typename T> bool read_le(T &value) {
    std::uint8_t buf[sizeof(T)]{};
    if (!read_bytes(buf, sizeof(T)))
      return false;
    std::uint64_t acc = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) {
      acc |= static_cast<std::uint64_t>(buf[i]) << (8 * i);
    }
    value = static_cast<T>(acc);
    return true;
  }

  bool read_string(std::string &out) {
    std::uint64_t len = 0;
    if (!read_le(len) || len > kMaxStringLen)
      return false;
    out.assign(static_cast<std::size_t>(len), '\0');
    if (len > 0 && !read_bytes(out.data(), static_cast<std::size_t>(len)))
      return false;
    return true;
  }

  std::uint64_t pos() const { return pos_; }

private:
  std::ifstream &stream_;
  std::uint64_t size_ = 0;
  std::uint64_t pos_ = 0;
};

bool skip_gguf_value(BinaryCursor &cur, std::uint32_t vtype, int depth) {
  if (depth > 8)
    return false;
  switch (vtype) {
  case kGgufTypeUint8:
  case kGgufTypeInt8:
  case kGgufTypeBool:
    return cur.skip(1);
  case kGgufTypeUint16:
  case kGgufTypeInt16:
    return cur.skip(2);
  case kGgufTypeUint32:
  case kGgufTypeInt32:
  case kGgufTypeFloat32:
    return cur.skip(4);
  case kGgufTypeUint64:
  case kGgufTypeInt64:
  case kGgufTypeFloat64:
    return cur.skip(8);
  case kGgufTypeString: {
    std::uint64_t len = 0;
    return cur.read_le(len) && len <= kMaxStringLen && cur.skip(len);
  }
  case kGgufTypeArray: {
    std::uint32_t elem_type = 0;
    std::uint64_t count = 0;
    if (!cur.read_le(elem_type) || !cur.read_le(count) || count > kMaxArrayLen)
      return false;
    for (std::uint64_t i = 0; i < count; ++i) {
      if (!skip_gguf_value(cur, elem_type, depth + 1))
        return false;
    }
    return true;
  }
  default:
    return false;
  }
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
  if (alignment == 0)
    return value;
  const std::uint64_t rem = value % alignment;
  return rem == 0 ? value : value + (alignment - rem);
}

} // namespace

bool ggml_type_block_info(std::uint32_t ggml_type, std::uint64_t &block_elems,
                          std::uint64_t &block_bytes) {
  switch (ggml_type) {
  case 0: // F32
    block_elems = 1;
    block_bytes = 4;
    return true;
  case 1: // F16
    block_elems = 1;
    block_bytes = 2;
    return true;
  case 2: // Q4_0
    block_elems = 32;
    block_bytes = 18;
    return true;
  case 3: // Q4_1
    block_elems = 32;
    block_bytes = 20;
    return true;
  case 6: // Q5_0
    block_elems = 32;
    block_bytes = 22;
    return true;
  case 7: // Q5_1
    block_elems = 32;
    block_bytes = 24;
    return true;
  case 8: // Q8_0
    block_elems = 32;
    block_bytes = 34;
    return true;
  case 9: // Q8_1
    block_elems = 32;
    block_bytes = 36;
    return true;
  case 10: // Q2_K
    block_elems = 256;
    block_bytes = 84;
    return true;
  case 11: // Q3_K
    block_elems = 256;
    block_bytes = 110;
    return true;
  case 12: // Q4_K
    block_elems = 256;
    block_bytes = 144;
    return true;
  case 13: // Q5_K
    block_elems = 256;
    block_bytes = 176;
    return true;
  case 14: // Q6_K
    block_elems = 256;
    block_bytes = 210;
    return true;
  case 15: // Q8_K
    block_elems = 256;
    block_bytes = 292;
    return true;
  case 16: // IQ2_XXS
    block_elems = 256;
    block_bytes = 66;
    return true;
  case 17: // IQ2_XS
    block_elems = 256;
    block_bytes = 74;
    return true;
  case 18: // IQ3_XXS
    block_elems = 256;
    block_bytes = 98;
    return true;
  case 19: // IQ1_S
    block_elems = 256;
    block_bytes = 50;
    return true;
  case 20: // IQ4_NL
    block_elems = 32;
    block_bytes = 18;
    return true;
  case 21: // IQ3_S
    block_elems = 256;
    block_bytes = 110;
    return true;
  case 22: // IQ2_S
    block_elems = 256;
    block_bytes = 82;
    return true;
  case 23: // IQ4_XS
    block_elems = 256;
    block_bytes = 136;
    return true;
  case 24: // I8
    block_elems = 1;
    block_bytes = 1;
    return true;
  case 25: // I16
    block_elems = 1;
    block_bytes = 2;
    return true;
  case 26: // I32
    block_elems = 1;
    block_bytes = 4;
    return true;
  case 27: // I64
    block_elems = 1;
    block_bytes = 8;
    return true;
  case 28: // F64
    block_elems = 1;
    block_bytes = 8;
    return true;
  case 29: // IQ1_M
    block_elems = 256;
    block_bytes = 56;
    return true;
  case 30: // BF16
    block_elems = 1;
    block_bytes = 2;
    return true;
  case 39: // MXFP4
    block_elems = 32;
    block_bytes = 17;
    return true;
  default:
    return false;
  }
}

std::uint64_t ggml_tensor_byte_size(std::uint32_t ggml_type,
                                    const std::array<std::uint64_t, 4> &ne,
                                    std::uint32_t n_dims) {
  std::uint64_t block_elems = 0;
  std::uint64_t block_bytes = 0;
  if (!ggml_type_block_info(ggml_type, block_elems, block_bytes) ||
      n_dims == 0 || n_dims > 4 || block_elems == 0 || block_bytes == 0)
    return 0;
  if (ne[0] == 0 || ne[0] % block_elems != 0)
    return 0;
  std::uint64_t row_bytes = 0;
  if (!checked_mul_u64(ne[0] / block_elems, block_bytes, &row_bytes) ||
      row_bytes == 0)
    return 0;
  std::uint64_t total = row_bytes;
  for (std::uint32_t d = 1; d < n_dims; ++d) {
    if (ne[d] == 0)
      return 0;
    if (!checked_mul_u64(total, ne[d], &total))
      return 0;
  }
  return total;
}

bool parse_gguf_file(const std::filesystem::path &path, GgufFileInfo &out,
                     std::string &error, std::size_t source_file_index) {
  out = GgufFileInfo{};
  out.path = path;
  std::error_code ec;
  const auto fsize = std::filesystem::file_size(path, ec);
  if (ec || fsize < 24) {
    error = "GGUF file missing or too small: " + path.string();
    return false;
  }
  out.file_size = static_cast<std::uint64_t>(fsize);

  std::ifstream input(path, std::ios::binary);
  if (!input) {
    error = "failed to open GGUF file: " + path.string();
    return false;
  }
  BinaryCursor cur(input, out.file_size);
  char magic[4]{};
  if (!cur.read_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
    error = "invalid GGUF magic in " + path.string();
    return false;
  }
  std::uint32_t version = 0;
  std::uint64_t n_tensors = 0;
  std::uint64_t n_kv = 0;
  if (!cur.read_le(version) || (version != 2 && version != 3) ||
      !cur.read_le(n_tensors) || !cur.read_le(n_kv)) {
    error = "invalid GGUF header in " + path.string();
    return false;
  }
  if (n_tensors > kMaxTensorCount || n_kv > kMaxKvCount) {
    error = "GGUF header counts exceed limits in " + path.string();
    return false;
  }
  out.version = version;

  for (std::uint64_t i = 0; i < n_kv; ++i) {
    std::string key;
    std::uint32_t vtype = 0;
    if (!cur.read_string(key) || !cur.read_le(vtype)) {
      error = "corrupted GGUF KV entry in " + path.string();
      return false;
    }
    if (vtype == kGgufTypeString) {
      std::string val;
      if (!cur.read_string(val)) {
        error = "corrupted GGUF string KV for " + key;
        return false;
      }
      out.string_kv.emplace(std::move(key), std::move(val));
    } else if (vtype == kGgufTypeUint32) {
      std::uint32_t val = 0;
      if (!cur.read_le(val)) {
        error = "corrupted GGUF uint32 KV for " + key;
        return false;
      }
      out.uint_kv[key] = val;
      if (key == "general.alignment" && val > 0)
        out.alignment = val;
    } else if (vtype == kGgufTypeUint64) {
      std::uint64_t val = 0;
      if (!cur.read_le(val)) {
        error = "corrupted GGUF uint64 KV for " + key;
        return false;
      }
      out.uint_kv[key] = val;
      if (key == "general.alignment" && val > 0)
        out.alignment = val;
    } else if (vtype == kGgufTypeInt32) {
      std::int32_t val = 0;
      if (!cur.read_le(val)) {
        error = "corrupted GGUF int32 KV for " + key;
        return false;
      }
      if (val >= 0)
        out.uint_kv[key] = static_cast<std::uint64_t>(val);
    } else {
      if (!skip_gguf_value(cur, vtype, 0)) {
        error = "failed skipping GGUF KV " + key;
        return false;
      }
    }
  }

  out.tensors.reserve(static_cast<std::size_t>(n_tensors));
  for (std::uint64_t i = 0; i < n_tensors; ++i) {
    GgufTensorInfo info{};
    info.source_file_index = source_file_index;
    if (!cur.read_string(info.name) || !cur.read_le(info.n_dims) ||
        info.n_dims == 0 || info.n_dims > 4) {
      error = "invalid GGUF tensor descriptor in " + path.string();
      return false;
    }
    for (std::uint32_t d = 0; d < info.n_dims; ++d) {
      if (!cur.read_le(info.ne[d])) {
        error = "truncated GGUF tensor dims for " + info.name;
        return false;
      }
    }
    if (!cur.read_le(info.ggml_type) || !cur.read_le(info.relative_offset)) {
      error = "truncated GGUF tensor type/offset for " + info.name;
      return false;
    }
    std::uint64_t block_elems = 0;
    std::uint64_t block_bytes = 0;
    if (!ggml_type_block_info(info.ggml_type, block_elems, block_bytes)) {
      error = "unsupported ggml_type=" + std::to_string(info.ggml_type) +
              " for tensor " + info.name;
      return false;
    }
    info.byte_size =
        ggml_tensor_byte_size(info.ggml_type, info.ne, info.n_dims);
    if (info.byte_size == 0) {
      error = "invalid tensor dimensions or byte-size overflow for tensor " +
              info.name;
      return false;
    }
    out.tensors.push_back(std::move(info));
  }

  out.data_offset = align_up(cur.pos(), out.alignment);
  for (auto &t : out.tensors) {
    if (out.data_offset > out.file_size ||
        t.relative_offset > out.file_size - out.data_offset ||
        t.byte_size > out.file_size - out.data_offset - t.relative_offset) {
      error = "tensor data out of bounds: " + t.name;
      return false;
    }
    t.file_offset = out.data_offset + t.relative_offset;
  }
  return true;
}

std::vector<std::filesystem::path>
discover_gguf_splits(const std::filesystem::path &primary_path) {
  const std::string filename = primary_path.filename().string();
  static const std::regex kSplitPattern(R"(^(.*)-(\d{5})-of-(\d{5})\.gguf$)");
  std::smatch match;
  if (!std::regex_match(filename, match, kSplitPattern)) {
    return {primary_path};
  }
  const std::string prefix = match[1].str();
  const int total = std::atoi(match[3].str().c_str());
  if (total <= 1 || total > 1024) {
    return {primary_path};
  }
  const auto parent = primary_path.parent_path();
  std::vector<std::filesystem::path> result;
  result.reserve(static_cast<std::size_t>(total));
  for (int i = 1; i <= total; ++i) {
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", i, total);
    const auto candidate = parent / (prefix + suffix);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(candidate, ec)) {
      return {primary_path};
    }
    result.push_back(candidate);
  }
  return result;
}

} // namespace linger::flash_moe
