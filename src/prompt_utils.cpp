#include "prompt_utils.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <system_error>
#include <unistd.h>

namespace fs = std::filesystem;
namespace linger::internal {
namespace {
constexpr std::string_view kOpen = "<think>";
constexpr std::string_view kClose = "</think>";
constexpr uint32_t kSnapshotVersion = 1;
constexpr uint32_t kMaxHashSize = 4096;
constexpr uint64_t kMaxPayloadSize = 1ull << 30;
constexpr std::size_t kHeaderSize = 40;

void put_u32(std::array<std::uint8_t, kHeaderSize> &out, std::size_t offset,
             uint32_t value) {
  for (int i = 0; i < 4; ++i)
    out[offset + i] = static_cast<uint8_t>(value >> (8 * i));
}
void put_u64(std::array<std::uint8_t, kHeaderSize> &out, std::size_t offset,
             uint64_t value) {
  for (int i = 0; i < 8; ++i)
    out[offset + i] = static_cast<uint8_t>(value >> (8 * i));
}
uint32_t get_u32(const uint8_t *data, std::size_t offset) {
  uint32_t value = 0;
  for (int i = 3; i >= 0; --i)
    value = (value << 8) | data[offset + i];
  return value;
}
uint64_t get_u64(const uint8_t *data, std::size_t offset) {
  uint64_t value = 0;
  for (int i = 7; i >= 0; --i)
    value = (value << 8) | data[offset + i];
  return value;
}
uint32_t crc32(std::string_view data) {
  uint32_t crc = 0xffffffffu;
  for (unsigned char byte : data) {
    crc ^= byte;
    for (int i = 0; i < 8; ++i)
      crc = (crc >> 1) ^ (0xedb88320u & static_cast<uint32_t>(-(crc & 1)));
  }
  return ~crc;
}
bool within(const fs::path &root, const fs::path &candidate, fs::path &output) {
  std::error_code ec;
  const auto root_abs = fs::weakly_canonical(root, ec);
  if (ec)
    return false;
  if (candidate.is_absolute())
    return false;
  output = fs::weakly_canonical(root_abs / candidate, ec);
  if (ec)
    return false;
  auto root_text = root_abs.lexically_normal().generic_string();
  auto output_text = output.lexically_normal().generic_string();
  if (output_text == root_text)
    return false;
  return output_text.rfind(root_text + '/', 0) == 0;
}
bool sync_file(const fs::path &path) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0)
    return false;
  const bool ok = ::fsync(fd) == 0;
  ::close(fd);
  return ok;
}
bool sync_dir(const fs::path &path) {
  int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0)
    return false;
  const bool ok = ::fsync(fd) == 0;
  ::close(fd);
  return ok;
}
} // namespace

ThinkStreamFilter::ThinkStreamFilter(Callback callback)
    : callback_(std::move(callback)) {}
void ThinkStreamFilter::emit(std::string_view value, bool thought) {
  if (!value.empty() && callback_)
    callback_(value, thought);
}
void ThinkStreamFilter::feed(std::string_view chunk) {
  pending_.append(chunk);
  while (!pending_.empty()) {
    const auto open = pending_.find(kOpen);
    const auto close = pending_.find(kClose);
    const bool has_open = open != std::string::npos,
               has_close = close != std::string::npos;
    if (!has_open && !has_close) {
      const auto keep = std::max(kOpen.size(), kClose.size()) - 1;
      if (pending_.size() > keep) {
        const auto take = pending_.size() - keep;
        emit(pending_.substr(0, take), depth_ != 0);
        pending_.erase(0, take);
      }
      return;
    }
    const bool take_open = has_open && (!has_close || open < close);
    const auto position = take_open ? open : close;
    if (position > 0) {
      emit(pending_.substr(0, position), depth_ != 0);
      pending_.erase(0, position);
      continue;
    }
    if (take_open) {
      pending_.erase(0, kOpen.size());
      ++depth_;
    } else {
      pending_.erase(0, kClose.size());
      if (depth_ > 0)
        --depth_;
    }
  }
}
void ThinkStreamFilter::finish() {
  if (!pending_.empty()) {
    emit(pending_, depth_ != 0);
    pending_.clear();
  }
}

std::string sanitize_utf8(std::string_view text) {
  constexpr std::string_view replacement = "\xEF\xBF\xBD";
  std::string output;
  for (size_t index = 0; index < text.size();) {
    const unsigned char first = static_cast<unsigned char>(text[index]);
    size_t width = 1;
    bool valid = first < 0x80;
    if (first >= 0xC2 && first <= 0xDF) {
      width = 2;
      valid = true;
    } else if (first >= 0xE0 && first <= 0xEF) {
      width = 3;
      valid = true;
    } else if (first >= 0xF0 && first <= 0xF4) {
      width = 4;
      valid = true;
    }
    if (valid && index + width <= text.size()) {
      for (size_t offset = 1; offset < width; ++offset) {
        const unsigned char byte =
            static_cast<unsigned char>(text[index + offset]);
        if ((byte & 0xC0) != 0x80)
          valid = false;
      }
      if (valid && width == 3) {
        const unsigned char second =
            static_cast<unsigned char>(text[index + 1]);
        if ((first == 0xE0 && second < 0xA0) ||
            (first == 0xED && second >= 0xA0))
          valid = false;
      }
      if (valid && width == 4) {
        const unsigned char second =
            static_cast<unsigned char>(text[index + 1]);
        if ((first == 0xF0 && second < 0x90) ||
            (first == 0xF4 && second >= 0x90))
          valid = false;
      }
    } else {
      valid = false;
    }
    if (valid) {
      output.append(text, index, width);
      index += width;
    } else {
      output.append(replacement);
      ++index;
    }
  }
  return output;
}

std::string strip_closed_thinking_blocks(const std::string &text) {
  std::string output;
  size_t cursor = 0;
  while (cursor < text.size()) {
    const auto open = text.find(kOpen, cursor);
    if (open == std::string::npos) {
      output.append(text, cursor, std::string::npos);
      break;
    }
    output.append(text, cursor, open - cursor);
    const auto close = text.find(kClose, open + kOpen.size());
    if (close == std::string::npos) {
      output.append(text, open, std::string::npos);
      break;
    }
    cursor = close + kClose.size();
  }
  return output;
}

bool is_qwen4_family(std::string_view family_hint) {
  return family_hint.find("Qwen4") != std::string_view::npos ||
         family_hint.find("qwen4") != std::string_view::npos;
}

bool is_spark25_family(std::string_view family_hint) {
  return family_hint.find("spark2_5") != std::string_view::npos ||
         family_hint.find("Spark-X2.6") != std::string_view::npos ||
         family_hint.find("spark-x2.6") != std::string_view::npos;
}

float resolve_effective_temperature(std::string_view family_hint,
                                    LingerThinkingEffort thinking_effort,
                                    float requested_temperature) {
  const float safe_temp =
      (std::isfinite(requested_temperature) && requested_temperature >= 0.0f)
          ? requested_temperature
          : 0.0f;
  // Qwen4 anti-collapse guard applies strictly to Qwen4 families; other model
  // families (MiniCPM5, Spark-X2.6, generic) keep 0.0f for greedy decoding.
  if (is_qwen4_family(family_hint) && safe_temp <= 0.0f) {
    return thinking_effort == LINGER_THINKING_LOW ? 0.4f : 0.6f;
  }
  return safe_temp;
}

std::string apply_model_prompt_guards(std::string_view family_hint,
                                      LingerThinkingEffort thinking_effort,
                                      std::string_view prompt) {
  std::string out(prompt);
  if (is_spark25_family(family_hint) &&
      thinking_effort == LINGER_THINKING_NONE) {
    if (out.rfind("<|enable_thinking|>false\n", 0) != 0) {
      out = "<|enable_thinking|>false\n" + out;
    }
  }
  return out;
}

bool write_kv_snapshot(const fs::path &root, const fs::path &relative_path,
                       const std::string &hash, uint32_t context,
                       uint32_t quant, const std::string &payload) {
  if (hash.size() > kMaxHashSize || payload.size() > kMaxPayloadSize)
    return false;
  fs::path path;
  if (!within(root, relative_path, path))
    return false;
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  if (ec)
    return false;
  std::array<uint8_t, kHeaderSize> header{};
  std::memcpy(header.data(), "LINGERKV", 8);
  put_u32(header, 8, kSnapshotVersion);
  put_u32(header, 12, context);
  put_u32(header, 16, quant);
  put_u32(header, 20, static_cast<uint32_t>(hash.size()));
  put_u64(header, 24, payload.size());
  put_u32(header, 32, crc32(payload));
  put_u32(header, 36, 0);
  const auto temp = path.string() + ".tmp." +
                    std::to_string(static_cast<long long>(::getpid()));
  int fd = ::open(temp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  if (fd < 0)
    return false;
  auto write_all = [&](const void *data, size_t size) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    while (size) {
      const auto n = ::write(fd, bytes, size);
      if (n <= 0)
        return false;
      bytes += n;
      size -= static_cast<size_t>(n);
    }
    return true;
  };
  const bool wrote = write_all(header.data(), header.size()) &&
                     write_all(hash.data(), hash.size()) &&
                     write_all(payload.data(), payload.size()) &&
                     ::fsync(fd) == 0;
  ::close(fd);
  if (!wrote) {
    ::unlink(temp.c_str());
    return false;
  }
  if (::rename(temp.c_str(), path.c_str()) != 0 ||
      !sync_dir(path.parent_path())) {
    ::unlink(temp.c_str());
    return false;
  }
  return true;
}

bool read_kv_snapshot(const fs::path &root, const fs::path &relative_path,
                      const std::string &hash, uint32_t context, uint32_t quant,
                      std::string &payload) {
  if (hash.size() > kMaxHashSize)
    return false;
  fs::path path;
  if (!within(root, relative_path, path))
    return false;
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return false;
  input.seekg(0, std::ios::end);
  const auto file_size = input.tellg();
  if (file_size < static_cast<std::streamoff>(kHeaderSize))
    return false;
  input.seekg(0);
  std::array<uint8_t, kHeaderSize> header{};
  if (!input.read(reinterpret_cast<char *>(header.data()), header.size()))
    return false;
  if (std::memcmp(header.data(), "LINGERKV", 8) != 0 ||
      get_u32(header.data(), 8) != kSnapshotVersion ||
      get_u32(header.data(), 12) != context ||
      get_u32(header.data(), 16) != quant)
    return false;
  const auto hash_size = get_u32(header.data(), 20);
  const auto payload_size = get_u64(header.data(), 24);
  const auto expected =
      kHeaderSize + static_cast<uint64_t>(hash_size) + payload_size;
  if (hash_size > kMaxHashSize || payload_size > kMaxPayloadSize ||
      expected != static_cast<uint64_t>(file_size))
    return false;
  std::string stored_hash(hash_size, '\0');
  if (!input.read(stored_hash.data(), stored_hash.size()) ||
      stored_hash != hash)
    return false;
  payload.assign(static_cast<size_t>(payload_size), '\0');
  if (!input.read(payload.data(), payload.size()))
    return false;
  return crc32(payload) == get_u32(header.data(), 32);
}

bool write_kv_snapshot(const fs::path &path, const std::string &hash,
                       uint32_t context, const std::string &payload) {
  return write_kv_snapshot(path.parent_path(), path.filename(), hash, context,
                           1, payload);
}
bool read_kv_snapshot(const fs::path &path, const std::string &hash,
                      uint32_t context, std::string &payload) {
  return read_kv_snapshot(path.parent_path(), path.filename(), hash, context, 1,
                          payload);
}
} // namespace linger::internal
