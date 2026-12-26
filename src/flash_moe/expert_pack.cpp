#include "flash_moe/expert_pack.h"
#include "flash_moe/checked_math.h"
#include "flash_moe/gguf_reader.h"
#include "flash_moe/sha256.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>

namespace fs = std::filesystem;
namespace linger::flash_moe {
namespace {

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

std::uint64_t align_up(std::uint64_t v, std::uint64_t align) {
  const std::uint64_t rem = v % align;
  return rem == 0 ? v : v + (align - rem);
}

bool valid_alignment(std::uint32_t alignment) {
  return alignment == kLfmeAlign4K || alignment == kLfmeAlign16K;
}

std::array<std::uint8_t, kLfmeHeaderBytes>
serialize_header(const LfmeShardHeader &h, bool zero_header_hash) {
  std::array<std::uint8_t, kLfmeHeaderBytes> buf{};
  std::memcpy(buf.data(), "LFME\0\0\0\0", 8);
  put_u32(buf.data(), 8, h.version);
  put_u32(buf.data(), 12, h.page_alignment);
  put_u32(buf.data(), 16, h.n_layers);
  put_u32(buf.data(), 20, h.n_experts_per_layer);
  put_u64(buf.data(), 24, h.n_slots);
  put_u64(buf.data(), 32, h.slot_table_offset);
  put_u64(buf.data(), 40, h.data_start_offset);
  put_u32(buf.data(), 48, h.quant_type);
  put_u32(buf.data(), 52, h.hidden_dim);
  put_u32(buf.data(), 56, h.ffn_dim);
  put_u32(buf.data(), 60, h.flags);
  if (!zero_header_hash) {
    std::memcpy(buf.data() + 64, h.header_and_table_sha256.data(), 32);
  }
  std::memcpy(buf.data() + 96, h.payload_sha256.data(), 32);
  return buf;
}

bool deserialize_header(const std::uint8_t *buf, LfmeShardHeader &h) {
  if (std::memcmp(buf, "LFME\0\0\0\0", 8) != 0)
    return false;
  h.version = get_u32(buf, 8);
  h.page_alignment = get_u32(buf, 12);
  h.n_layers = get_u32(buf, 16);
  h.n_experts_per_layer = get_u32(buf, 20);
  h.n_slots = get_u64(buf, 24);
  h.slot_table_offset = get_u64(buf, 32);
  h.data_start_offset = get_u64(buf, 40);
  h.quant_type = get_u32(buf, 48);
  h.hidden_dim = get_u32(buf, 52);
  h.ffn_dim = get_u32(buf, 56);
  h.flags = get_u32(buf, 60);
  std::memcpy(h.header_and_table_sha256.data(), buf + 64, 32);
  std::memcpy(h.payload_sha256.data(), buf + 96, 32);
  return h.version == kLfmeVersion && valid_alignment(h.page_alignment) &&
         h.slot_table_offset == kLfmeHeaderBytes;
}

std::array<std::uint8_t, kLfmeSlotEntryBytes>
serialize_slot(const LfmeSlotEntry &s) {
  std::array<std::uint8_t, kLfmeSlotEntryBytes> buf{};
  put_u32(buf.data(), 0, s.layer_id);
  put_u32(buf.data(), 4, s.expert_id);
  put_u64(buf.data(), 8, s.file_offset);
  put_u64(buf.data(), 16, s.payload_bytes);
  put_u64(buf.data(), 24, s.aligned_bytes);
  put_u32(buf.data(), 32, s.gate_offset);
  put_u32(buf.data(), 36, s.gate_bytes);
  put_u32(buf.data(), 40, s.up_offset);
  put_u32(buf.data(), 44, s.up_bytes);
  put_u32(buf.data(), 48, s.down_offset);
  put_u32(buf.data(), 52, s.down_bytes);
  put_u32(buf.data(), 56, s.quant_type);
  put_u32(buf.data(), 60, s.crc32);
  return buf;
}

LfmeSlotEntry deserialize_slot(const std::uint8_t *buf) {
  LfmeSlotEntry s{};
  s.layer_id = get_u32(buf, 0);
  s.expert_id = get_u32(buf, 4);
  s.file_offset = get_u64(buf, 8);
  s.payload_bytes = get_u64(buf, 16);
  s.aligned_bytes = get_u64(buf, 24);
  s.gate_offset = get_u32(buf, 32);
  s.gate_bytes = get_u32(buf, 36);
  s.up_offset = get_u32(buf, 40);
  s.up_bytes = get_u32(buf, 44);
  s.down_offset = get_u32(buf, 48);
  s.down_bytes = get_u32(buf, 52);
  s.quant_type = get_u32(buf, 56);
  s.crc32 = get_u32(buf, 60);
  return s;
}

std::string json_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      out.push_back(static_cast<char>(c));
      break;
    }
  }
  return out;
}

bool is_safe_relative_filename(const std::string &name) {
  if (name.empty() || name[0] == '/' || name[0] == '\\')
    return false;
  if (name.find('\0') != std::string::npos ||
      name.find("..") != std::string::npos ||
      name.find('/') != std::string::npos ||
      name.find('\\') != std::string::npos)
    return false;
  return true;
}

bool parse_bounded_u32(const std::string &digits, std::uint32_t max_exclusive,
                       std::uint32_t &out) {
  if (digits.empty())
    return false;
  std::uint64_t parsed = 0;
  const auto *begin = digits.data();
  const auto *end = digits.data() + digits.size();
  const auto res = std::from_chars(begin, end, parsed);
  if (res.ec != std::errc{} || res.ptr != end || parsed >= max_exclusive)
    return false;
  out = static_cast<std::uint32_t>(parsed);
  return true;
}

struct JsonExtract {
  static bool find_string(const std::string &text, const std::string &key,
                          std::string &out) {
    const std::string needle = "\"" + key + "\"";
    auto pos = text.find(needle);
    if (pos == std::string::npos)
      return false;
    pos = text.find(':', pos + needle.size());
    if (pos == std::string::npos)
      return false;
    pos = text.find('"', pos + 1);
    if (pos == std::string::npos)
      return false;
    ++pos;
    std::string val;
    while (pos < text.size() && text[pos] != '"') {
      if (text[pos] == '\\' && pos + 1 < text.size()) {
        ++pos;
      }
      val.push_back(text[pos++]);
    }
    if (pos >= text.size())
      return false;
    out = std::move(val);
    return true;
  }

  static bool find_u64(const std::string &text, const std::string &key,
                       std::uint64_t &out) {
    const std::string needle = "\"" + key + "\"";
    auto pos = text.find(needle);
    if (pos == std::string::npos)
      return false;
    pos = text.find(':', pos + needle.size());
    if (pos == std::string::npos)
      return false;
    ++pos;
    while (pos < text.size() &&
           (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n'))
      ++pos;
    if (pos >= text.size() || !std::isdigit(static_cast<unsigned char>(text[pos])))
      return false;
    char *end = nullptr;
    out = std::strtoull(text.c_str() + pos, &end, 10);
    return end != text.c_str() + pos;
  }
};

struct ShardRecord {
  std::string filename;
  std::uint64_t size_bytes = 0;
  std::string sha256;
  std::uint32_t layer_begin = 0;
  std::uint32_t layer_end = 0;
  std::vector<LfmeSlotEntry> slots;
};

bool write_manifest_json(const fs::path &manifest_path,
                         const LfmeManifest &manifest, std::string &error) {
  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"format\": \"LFME\",\n";
  oss << "  \"version\": " << manifest.version << ",\n";
  oss << "  \"alignment\": " << manifest.alignment << ",\n";
  oss << "  \"model_fingerprint\": \""
      << json_escape(manifest.model_fingerprint) << "\",\n";
  oss << "  \"n_layers\": " << manifest.n_layers << ",\n";
  oss << "  \"n_experts_per_layer\": " << manifest.n_experts_per_layer
      << ",\n";
  oss << "  \"quant_type\": " << manifest.quant_type << ",\n";
  oss << "  \"hidden_dim\": " << manifest.hidden_dim << ",\n";
  oss << "  \"ffn_dim\": " << manifest.ffn_dim << ",\n";
  oss << "  \"shards\": [\n";
  for (std::size_t si = 0; si < manifest.shards.size(); ++si) {
    const auto &sh = manifest.shards[si];
    oss << "    {\n";
    oss << "      \"file\": \"" << json_escape(sh.filename) << "\",\n";
    oss << "      \"size_bytes\": " << sh.file_size << ",\n";
    oss << "      \"sha256\": \"" << json_escape(sh.sha256_hex) << "\",\n";
    oss << "      \"layer_begin\": " << sh.layer_begin << ",\n";
    oss << "      \"layer_end\": " << sh.layer_end << ",\n";
    oss << "      \"slot_count\": " << sh.slots.size() << ",\n";
    oss << "      \"slots\": [\n";
    for (std::size_t k = 0; k < sh.slots.size(); ++k) {
      const auto &s = sh.slots[k];
      oss << "        {\"layer\":" << s.layer_id << ",\"expert\":" << s.expert_id
          << ",\"offset\":" << s.file_offset
          << ",\"payload_bytes\":" << s.payload_bytes
          << ",\"aligned_bytes\":" << s.aligned_bytes
          << ",\"gate_bytes\":" << s.gate_bytes
          << ",\"up_bytes\":" << s.up_bytes
          << ",\"down_bytes\":" << s.down_bytes << ",\"crc32\":" << s.crc32
          << "}";
      if (k + 1 < sh.slots.size())
        oss << ",";
      oss << "\n";
    }
    oss << "      ]\n";
    oss << "    }";
    if (si + 1 < manifest.shards.size())
      oss << ",";
    oss << "\n";
  }
  oss << "  ]\n";
  oss << "}\n";

  const fs::path tmp = manifest_path.string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) {
    error = "failed to write manifest: " + manifest_path.string();
    return false;
  }
  const auto text = oss.str();
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.flush();
  if (!out) {
    out.close();
    std::error_code ec;
    fs::remove(tmp, ec);
    error = "failed flushing manifest: " + manifest_path.string();
    return false;
  }
  out.close();
  std::error_code ec;
  fs::rename(tmp, manifest_path, ec);
  if (ec) {
    fs::remove(tmp, ec);
    error = "failed renaming manifest: " + manifest_path.string();
    return false;
  }
  return true;
}

bool write_single_shard(const fs::path &shard_path, std::uint32_t alignment,
                        std::uint32_t n_layers,
                        std::uint32_t n_experts_per_layer,
                        std::uint32_t quant_type, std::uint32_t hidden_dim,
                        std::uint32_t ffn_dim,
                        const std::vector<SyntheticExpertSlotInput> &shard_slots,
                        LfmeShardInfo &out_info, std::string &error) {
  const std::uint64_t table_bytes =
      static_cast<std::uint64_t>(shard_slots.size()) * kLfmeSlotEntryBytes;
  const std::uint64_t data_start =
      align_up(kLfmeHeaderBytes + table_bytes, alignment);

  std::vector<LfmeSlotEntry> entries;
  entries.reserve(shard_slots.size());
  std::uint64_t cursor = data_start;

  std::uint32_t min_layer = UINT32_MAX;
  std::uint32_t max_layer = 0;

  // First pass: compute exact aligned offsets & per-slot CRC32 + payload hash.
  Sha256 payload_hasher;
  std::vector<std::uint8_t> zeros(alignment, 0);

  for (const auto &in : shard_slots) {
    min_layer = std::min(min_layer, in.layer_id);
    max_layer = std::max(max_layer, in.layer_id);

    LfmeSlotEntry e{};
    e.layer_id = in.layer_id;
    e.expert_id = in.expert_id;
    e.file_offset = cursor;
    e.gate_offset = 0;
    e.gate_bytes = static_cast<std::uint32_t>(in.gate.size());
    e.up_offset = e.gate_offset + e.gate_bytes;
    e.up_bytes = static_cast<std::uint32_t>(in.up.size());
    e.down_offset = e.up_offset + e.up_bytes;
    e.down_bytes = static_cast<std::uint32_t>(in.down.size());
    e.payload_bytes = static_cast<std::uint64_t>(e.gate_bytes) + e.up_bytes +
                      e.down_bytes;
    e.aligned_bytes = align_up(std::max<std::uint64_t>(e.payload_bytes, 1),
                               alignment);
    e.quant_type = in.quant_type ? in.quant_type : quant_type;

    std::vector<std::uint8_t> concat;
    concat.reserve(static_cast<std::size_t>(e.payload_bytes));
    concat.insert(concat.end(), in.gate.begin(), in.gate.end());
    concat.insert(concat.end(), in.up.begin(), in.up.end());
    concat.insert(concat.end(), in.down.begin(), in.down.end());
    e.crc32 = crc32_bytes(concat.data(), concat.size());

    payload_hasher.update(concat.data(), concat.size());
    const std::uint64_t pad = e.aligned_bytes - e.payload_bytes;
    if (pad > 0) {
      payload_hasher.update(zeros.data(), static_cast<std::size_t>(pad));
    }

    cursor += e.aligned_bytes;
    entries.push_back(e);
  }

  LfmeShardHeader header{};
  header.version = kLfmeVersion;
  header.page_alignment = alignment;
  header.n_layers = n_layers;
  header.n_experts_per_layer = n_experts_per_layer;
  header.n_slots = entries.size();
  header.slot_table_offset = kLfmeHeaderBytes;
  header.data_start_offset = data_start;
  header.quant_type = quant_type;
  header.hidden_dim = hidden_dim;
  header.ffn_dim = ffn_dim;
  header.flags = 1;
  header.payload_sha256 = payload_hasher.finalize();

  // Compute header + slot table SHA-256 with header_and_table_sha256 zeroed.
  {
    Sha256 ht_hasher;
    const auto h_zero = serialize_header(header, true);
    ht_hasher.update(h_zero.data(), h_zero.size());
    for (const auto &e : entries) {
      const auto sbuf = serialize_slot(e);
      ht_hasher.update(sbuf.data(), sbuf.size());
    }
    header.header_and_table_sha256 = ht_hasher.finalize();
  }

  const fs::path tmp = shard_path.string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) {
    error = "failed to create shard file: " + shard_path.string();
    return false;
  }

  const auto h_final = serialize_header(header, false);
  out.write(reinterpret_cast<const char *>(h_final.data()),
            static_cast<std::streamsize>(h_final.size()));
  for (const auto &e : entries) {
    const auto sbuf = serialize_slot(e);
    out.write(reinterpret_cast<const char *>(sbuf.data()),
              static_cast<std::streamsize>(sbuf.size()));
  }
  const std::uint64_t header_and_table_end = kLfmeHeaderBytes + table_bytes;
  if (data_start > header_and_table_end) {
    const std::uint64_t pad = data_start - header_and_table_end;
    std::vector<char> pad_buf(static_cast<std::size_t>(pad), 0);
    out.write(pad_buf.data(), static_cast<std::streamsize>(pad_buf.size()));
  }
  for (std::size_t i = 0; i < shard_slots.size(); ++i) {
    const auto &in = shard_slots[i];
    const auto &e = entries[i];
    if (!in.gate.empty())
      out.write(reinterpret_cast<const char *>(in.gate.data()),
                static_cast<std::streamsize>(in.gate.size()));
    if (!in.up.empty())
      out.write(reinterpret_cast<const char *>(in.up.data()),
                static_cast<std::streamsize>(in.up.size()));
    if (!in.down.empty())
      out.write(reinterpret_cast<const char *>(in.down.data()),
                static_cast<std::streamsize>(in.down.size()));
    const std::uint64_t pad = e.aligned_bytes - e.payload_bytes;
    if (pad > 0) {
      out.write(reinterpret_cast<const char *>(zeros.data()),
                static_cast<std::streamsize>(pad));
    }
  }
  out.flush();
  if (!out) {
    out.close();
    std::error_code ec;
    fs::remove(tmp, ec);
    error = "failed writing shard data: " + shard_path.string();
    return false;
  }
  out.close();
  std::error_code ec;
  fs::rename(tmp, shard_path, ec);
  if (ec) {
    fs::remove(tmp, ec);
    error = "failed finalizing shard file: " + shard_path.string();
    return false;
  }

  out_info.filename = shard_path.filename().string();
  out_info.resolved_path = shard_path;
  out_info.file_size = cursor;
  out_info.layer_begin = min_layer == UINT32_MAX ? 0 : min_layer;
  out_info.layer_end = max_layer;
  out_info.header = header;
  out_info.slots = std::move(entries);
  if (!sha256_file_hex(shard_path, out_info.sha256_hex)) {
    error = "failed computing shard SHA-256: " + shard_path.string();
    return false;
  }
  return true;
}

bool read_file_slice(const fs::path &path, std::uint64_t offset,
                     std::uint64_t length, std::vector<std::uint8_t> &out,
                     std::string &error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    error = "failed to open source GGUF: " + path.string();
    return false;
  }
  input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  out.resize(static_cast<std::size_t>(length));
  if (length > 0) {
    input.read(reinterpret_cast<char *>(out.data()),
               static_cast<std::streamsize>(length));
    if (static_cast<std::uint64_t>(input.gcount()) != length) {
      error = "short read from source GGUF: " + path.string();
      return false;
    }
  }
  return true;
}

bool verify_shard_file(const fs::path &shard_path,
                       const std::string &expected_file_sha256,
                       std::uint32_t expected_alignment,
                       std::uint32_t expected_n_layers,
                       std::uint32_t expected_n_experts,
                       LfmeShardInfo &out_shard, std::string &error,
                       bool verify_payload_sha256) {
  std::error_code ec;
  const auto fsize = fs::file_size(shard_path, ec);
  if (ec || fsize < kLfmeHeaderBytes) {
    error = "shard missing or truncated: " + shard_path.string();
    return false;
  }

  if (verify_payload_sha256 && !expected_file_sha256.empty()) {
    std::string actual_hex;
    if (!sha256_file_hex(shard_path, actual_hex) ||
        actual_hex != expected_file_sha256) {
      error = "shard SHA-256 mismatch for " + shard_path.filename().string();
      return false;
    }
  }

  std::ifstream input(shard_path, std::ios::binary);
  if (!input) {
    error = "unable to open shard: " + shard_path.string();
    return false;
  }
  std::array<std::uint8_t, kLfmeHeaderBytes> hbuf{};
  if (!input.read(reinterpret_cast<char *>(hbuf.data()), hbuf.size())) {
    error = "unable to read LFME header: " + shard_path.string();
    return false;
  }
  LfmeShardHeader header{};
  if (!deserialize_header(hbuf.data(), header)) {
    error = "invalid LFME header: " + shard_path.string();
    return false;
  }
  if (expected_alignment != 0 && header.page_alignment != expected_alignment) {
    error = "LFME alignment mismatch in " + shard_path.filename().string();
    return false;
  }
  if (header.n_layers == 0 || header.n_layers > kMaxLfmeLayers ||
      header.n_experts_per_layer == 0 ||
      header.n_experts_per_layer > kMaxLfmeExpertsPerLayer) {
    error = "LFME header dimensions out of bounds in " +
            shard_path.filename().string();
    return false;
  }
  if ((expected_n_layers != 0 && header.n_layers != expected_n_layers) ||
      (expected_n_experts != 0 &&
       header.n_experts_per_layer != expected_n_experts)) {
    error = "LFME shard header disagrees with manifest dimensions in " +
            shard_path.filename().string();
    return false;
  }
  if (header.n_slots > kMaxLfmeTotalSlots ||
      header.data_start_offset % header.page_alignment != 0 ||
      header.data_start_offset > fsize) {
    error = "LFME header bounds invalid in " + shard_path.filename().string();
    return false;
  }
  std::uint64_t table_bytes = 0;
  std::uint64_t table_end = 0;
  if (!checked_mul_u64(header.n_slots, kLfmeSlotEntryBytes, &table_bytes) ||
      !checked_add_u64(kLfmeHeaderBytes, table_bytes, &table_end) ||
      table_end > header.data_start_offset) {
    error = "LFME slot table overlaps data region";
    return false;
  }

  std::vector<std::uint8_t> table_raw(static_cast<std::size_t>(table_bytes));
  if (table_bytes > 0 &&
      !input.read(reinterpret_cast<char *>(table_raw.data()),
                  static_cast<std::streamsize>(table_bytes))) {
    error = "truncated LFME slot table";
    return false;
  }

  // Verify header + slot table SHA-256 unconditionally (fast, small).
  {
    Sha256 ht_hasher;
    const auto h_zero = serialize_header(header, true);
    ht_hasher.update(h_zero.data(), h_zero.size());
    if (!table_raw.empty())
      ht_hasher.update(table_raw.data(), table_raw.size());
    if (ht_hasher.finalize() != header.header_and_table_sha256) {
      error = "LFME header/table SHA-256 mismatch in " +
              shard_path.filename().string();
      return false;
    }
  }

  std::vector<LfmeSlotEntry> slots;
  slots.reserve(static_cast<std::size_t>(header.n_slots));
  for (std::uint64_t i = 0; i < header.n_slots; ++i) {
    const LfmeSlotEntry s =
        deserialize_slot(table_raw.data() + i * kLfmeSlotEntryBytes);
    if (s.layer_id >= header.n_layers ||
        s.expert_id >= header.n_experts_per_layer ||
        s.file_offset < header.data_start_offset ||
        s.file_offset % header.page_alignment != 0 ||
        s.aligned_bytes == 0 || s.aligned_bytes % header.page_alignment != 0 ||
        s.payload_bytes > s.aligned_bytes || s.file_offset > fsize ||
        s.aligned_bytes > fsize - s.file_offset) {
      error = "LFME slot alignment or bounds invalid";
      return false;
    }
    slots.push_back(s);
  }

  if (verify_payload_sha256) {
    input.seekg(static_cast<std::streamoff>(header.data_start_offset),
                std::ios::beg);
    Sha256 payload_hasher;
    std::vector<char> buf(65536);
    std::uint64_t remaining = fsize - header.data_start_offset;
    while (remaining > 0) {
      const std::size_t want = static_cast<std::size_t>(
          std::min<std::uint64_t>(remaining, buf.size()));
      input.read(buf.data(), static_cast<std::streamsize>(want));
      if (static_cast<std::size_t>(input.gcount()) != want) {
        error = "truncated LFME payload";
        return false;
      }
      payload_hasher.update(buf.data(), want);
      remaining -= want;
    }
    if (payload_hasher.finalize() != header.payload_sha256) {
      error = "LFME payload SHA-256 mismatch in " +
              shard_path.filename().string();
      return false;
    }
  }

  out_shard.filename = shard_path.filename().string();
  out_shard.resolved_path = shard_path;
  out_shard.file_size = static_cast<std::uint64_t>(fsize);
  out_shard.sha256_hex = expected_file_sha256;
  out_shard.header = header;
  out_shard.slots = std::move(slots);
  return true;
}

} // namespace

bool write_lfme_pack_from_slots(
    const fs::path &output_dir, std::uint32_t n_layers,
    std::uint32_t n_experts_per_layer, std::uint32_t quant_type,
    std::uint32_t hidden_dim, std::uint32_t ffn_dim,
    const std::string &model_fingerprint,
    const std::vector<SyntheticExpertSlotInput> &slots,
    const ExpertPackOptions &options, ExpertPackSummary &summary,
    std::string &error) {
  if (!valid_alignment(options.alignment)) {
    error = "alignment must be 4096 or 16384";
    return false;
  }
  if (slots.empty() || n_layers == 0 || n_layers > kMaxLfmeLayers ||
      n_experts_per_layer == 0 ||
      n_experts_per_layer > kMaxLfmeExpertsPerLayer ||
      slots.size() > kMaxLfmeTotalSlots) {
    error = "expert slot list or dimensions out of bounds";
    return false;
  }
  std::error_code ec;
  fs::create_directories(output_dir, ec);
  if (ec) {
    error = "failed creating output directory: " + output_dir.string();
    return false;
  }

  // Group slots deterministically by (layer_id, expert_id).
  std::vector<SyntheticExpertSlotInput> sorted = slots;
  std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
    if (a.layer_id != b.layer_id)
      return a.layer_id < b.layer_id;
    return a.expert_id < b.expert_id;
  });

  const std::uint32_t per_shard =
      std::max<std::uint32_t>(1, options.layers_per_shard);
  std::map<std::uint32_t, std::vector<SyntheticExpertSlotInput>> groups;
  for (auto &s : sorted) {
    groups[s.layer_id / per_shard].push_back(std::move(s));
  }

  LfmeManifest manifest{};
  manifest.version = kLfmeVersion;
  manifest.alignment = options.alignment;
  manifest.model_fingerprint = model_fingerprint;
  manifest.n_layers = n_layers;
  manifest.n_experts_per_layer = n_experts_per_layer;
  manifest.quant_type = quant_type;
  manifest.hidden_dim = hidden_dim;
  manifest.ffn_dim = ffn_dim;

  summary = ExpertPackSummary{};
  summary.n_layers = n_layers;
  summary.n_experts_per_layer = n_experts_per_layer;
  summary.alignment = options.alignment;
  summary.model_fingerprint = model_fingerprint;

  std::size_t shard_idx = 0;
  for (const auto &[bucket, bucket_slots] : groups) {
    char name[64];
    std::snprintf(name, sizeof(name), "experts_shard_%03zu.lfme", shard_idx++);
    LfmeShardInfo info{};
    if (!write_single_shard(output_dir / name, options.alignment, n_layers,
                            n_experts_per_layer, quant_type, hidden_dim,
                            ffn_dim, bucket_slots, info, error)) {
      return false;
    }
    summary.total_slots += info.slots.size();
    summary.total_disk_bytes += info.file_size;
    for (const auto &e : info.slots)
      summary.total_payload_bytes += e.payload_bytes;
    manifest.shards.push_back(std::move(info));
  }
  summary.shard_count = manifest.shards.size();

  if (!write_manifest_json(output_dir / "experts_manifest.json", manifest,
                           error)) {
    return false;
  }
  if (options.verify_after_write) {
    LfmeManifest verified{};
    if (!load_and_verify_lfme_pack(output_dir, verified, error, true)) {
      return false;
    }
  }
  return true;
}

bool repack_gguf_experts_to_lfme(const std::vector<fs::path> &gguf_inputs,
                                 const fs::path &output_dir,
                                 const ExpertPackOptions &options,
                                 ExpertPackSummary &summary,
                                 std::string &error) {
  if (gguf_inputs.empty()) {
    error = "no input GGUF files specified";
    return false;
  }

  std::vector<fs::path> files;
  if (gguf_inputs.size() == 1) {
    files = discover_gguf_splits(gguf_inputs[0]);
  } else {
    files = gguf_inputs;
  }

  std::vector<GgufFileInfo> parsed;
  parsed.reserve(files.size());
  Sha256 fp_hasher;
  for (std::size_t i = 0; i < files.size(); ++i) {
    GgufFileInfo info{};
    if (!parse_gguf_file(files[i], info, error, i))
      return false;
    std::array<std::uint8_t, 32> digest{};
    if (!sha256_file(files[i], digest)) {
      error = "failed hashing input GGUF: " + files[i].string();
      return false;
    }
    fp_hasher.update(digest.data(), digest.size());
    parsed.push_back(std::move(info));
  }
  const std::string model_fp = to_hex(fp_hasher.finalize());

  // Recognize both stacked 3D expert tensors (`blk.L.ffn_{gate,up,down}_exps.weight`)
  // and split 2D per-expert tensors (`blk.L.ffn_{gate,up,down}.E.weight`).
  static const std::regex kStackedRe(
      R"(^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$)");
  static const std::regex kSplitRe(
      R"(^blk\.(\d+)\.ffn_(gate|up|down)\.(\d+)\.weight$)");

  struct SlotSource {
    const GgufTensorInfo *gate = nullptr;
    const GgufTensorInfo *up = nullptr;
    const GgufTensorInfo *down = nullptr;
    bool stacked = false;
  };

  std::map<std::uint32_t, SlotSource> stacked_layers;
  std::map<std::pair<std::uint32_t, std::uint32_t>, SlotSource> split_slots;

  std::uint32_t max_layer = 0;
  std::uint32_t max_experts = 0;
  std::uint32_t detected_quant = 0;
  std::uint32_t detected_hidden = 0;
  std::uint32_t detected_ffn = 0;

  for (const auto &g : parsed) {
    for (const auto &t : g.tensors) {
      std::smatch m;
      if (std::regex_match(t.name, m, kStackedRe) && t.n_dims == 3) {
        std::uint32_t layer = 0;
        if (!parse_bounded_u32(m[1].str(), kMaxLfmeLayers, layer)) {
          error = "invalid or out-of-range layer index in tensor: " + t.name;
          return false;
        }
        if (t.ne[2] == 0 || t.ne[2] > kMaxLfmeExpertsPerLayer) {
          error = "expert count out of range in tensor: " + t.name;
          return false;
        }
        const std::string kind = m[2].str();
        auto &entry = stacked_layers[layer];
        entry.stacked = true;
        if (kind == "gate")
          entry.gate = &t;
        else if (kind == "up")
          entry.up = &t;
        else
          entry.down = &t;
        max_layer = std::max(max_layer, layer + 1);
        max_experts = std::max<std::uint32_t>(
            max_experts, static_cast<std::uint32_t>(t.ne[2]));
        if (detected_quant == 0)
          detected_quant = t.ggml_type;
        if (kind == "gate") {
          detected_hidden = static_cast<std::uint32_t>(
              std::min<std::uint64_t>(t.ne[0], UINT32_MAX));
          detected_ffn = static_cast<std::uint32_t>(
              std::min<std::uint64_t>(t.ne[1], UINT32_MAX));
        }
      } else if (std::regex_match(t.name, m, kSplitRe) && t.n_dims == 2) {
        std::uint32_t layer = 0;
        std::uint32_t expert = 0;
        if (!parse_bounded_u32(m[1].str(), kMaxLfmeLayers, layer) ||
            !parse_bounded_u32(m[3].str(), kMaxLfmeExpertsPerLayer, expert)) {
          error =
              "invalid or out-of-range layer/expert index in tensor: " + t.name;
          return false;
        }
        const std::string kind = m[2].str();
        auto &entry = split_slots[{layer, expert}];
        if (kind == "gate")
          entry.gate = &t;
        else if (kind == "up")
          entry.up = &t;
        else
          entry.down = &t;
        max_layer = std::max(max_layer, layer + 1);
        max_experts = std::max(max_experts, expert + 1);
        if (detected_quant == 0)
          detected_quant = t.ggml_type;
        if (kind == "gate") {
          detected_hidden = static_cast<std::uint32_t>(
              std::min<std::uint64_t>(t.ne[0], UINT32_MAX));
          detected_ffn = static_cast<std::uint32_t>(
              std::min<std::uint64_t>(t.ne[1], UINT32_MAX));
        }
      }
    }
  }

  std::vector<SyntheticExpertSlotInput> slot_inputs;
  for (const auto &[layer, src] : stacked_layers) {
    const GgufTensorInfo *ref = src.gate ? src.gate : (src.up ? src.up : src.down);
    if (!ref || ref->ne[2] == 0)
      continue;
    const std::uint64_t n_exp = ref->ne[2];
    for (std::uint64_t e = 0; e < n_exp; ++e) {
      SyntheticExpertSlotInput item{};
      item.layer_id = layer;
      item.expert_id = static_cast<std::uint32_t>(e);
      item.quant_type = ref->ggml_type;
      auto extract_slice = [&](const GgufTensorInfo *t,
                               std::vector<std::uint8_t> &dst) -> bool {
        if (!t)
          return true;
        if (t->ne[2] != n_exp || t->byte_size % n_exp != 0) {
          error = "mismatched expert slice count in " + t->name;
          return false;
        }
        const std::uint64_t slice_bytes = t->byte_size / n_exp;
        return read_file_slice(parsed[t->source_file_index].path,
                               t->file_offset + e * slice_bytes, slice_bytes,
                               dst, error);
      };
      if (!extract_slice(src.gate, item.gate) ||
          !extract_slice(src.up, item.up) ||
          !extract_slice(src.down, item.down)) {
        return false;
      }
      slot_inputs.push_back(std::move(item));
    }
  }

  for (const auto &[key, src] : split_slots) {
    const GgufTensorInfo *ref = src.gate ? src.gate : (src.up ? src.up : src.down);
    if (!ref)
      continue;
    SyntheticExpertSlotInput item{};
    item.layer_id = key.first;
    item.expert_id = key.second;
    item.quant_type = ref->ggml_type;
    auto extract_full = [&](const GgufTensorInfo *t,
                            std::vector<std::uint8_t> &dst) -> bool {
      if (!t)
        return true;
      return read_file_slice(parsed[t->source_file_index].path, t->file_offset,
                             t->byte_size, dst, error);
    };
    if (!extract_full(src.gate, item.gate) || !extract_full(src.up, item.up) ||
        !extract_full(src.down, item.down)) {
      return false;
    }
    slot_inputs.push_back(std::move(item));
  }

  if (slot_inputs.empty()) {
    error = "no MoE expert tensors (ffn_{gate,up,down}_exps or split experts) "
            "found in input GGUF";
    return false;
  }

  return write_lfme_pack_from_slots(output_dir, max_layer, max_experts,
                                    detected_quant, detected_hidden,
                                    detected_ffn, model_fp, slot_inputs,
                                    options, summary, error);
}

bool load_and_verify_lfme_pack(const fs::path &pack_dir,
                               LfmeManifest &out_manifest, std::string &error,
                               bool verify_payload_sha256) {
  out_manifest = LfmeManifest{};
  const fs::path manifest_path = pack_dir / "experts_manifest.json";
  std::ifstream input(manifest_path);
  if (!input) {
    error = "missing experts_manifest.json in " + pack_dir.string();
    return false;
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const std::string text = buffer.str();

  std::string format;
  std::uint64_t version = 0, alignment = 0, n_layers = 0, n_experts = 0,
                quant_type = 0, hidden_dim = 0, ffn_dim = 0;
  if (!JsonExtract::find_string(text, "format", format) || format != "LFME" ||
      !JsonExtract::find_u64(text, "version", version) ||
      version != kLfmeVersion ||
      !JsonExtract::find_u64(text, "alignment", alignment) ||
      !valid_alignment(static_cast<std::uint32_t>(alignment)) ||
      !JsonExtract::find_u64(text, "n_layers", n_layers) || n_layers == 0 ||
      n_layers > kMaxLfmeLayers ||
      !JsonExtract::find_u64(text, "n_experts_per_layer", n_experts) ||
      n_experts == 0 || n_experts > kMaxLfmeExpertsPerLayer) {
    error = "invalid or out-of-bounds experts_manifest.json header";
    return false;
  }
  JsonExtract::find_string(text, "model_fingerprint",
                           out_manifest.model_fingerprint);
  JsonExtract::find_u64(text, "quant_type", quant_type);
  JsonExtract::find_u64(text, "hidden_dim", hidden_dim);
  JsonExtract::find_u64(text, "ffn_dim", ffn_dim);

  out_manifest.version = static_cast<std::uint32_t>(version);
  out_manifest.alignment = static_cast<std::uint32_t>(alignment);
  out_manifest.n_layers = static_cast<std::uint32_t>(n_layers);
  out_manifest.n_experts_per_layer = static_cast<std::uint32_t>(n_experts);
  out_manifest.quant_type = static_cast<std::uint32_t>(quant_type);
  out_manifest.hidden_dim = static_cast<std::uint32_t>(hidden_dim);
  out_manifest.ffn_dim = static_cast<std::uint32_t>(ffn_dim);

  // Extract shard entries from the "shards" array.
  const auto shards_pos = text.find("\"shards\"");
  if (shards_pos == std::string::npos) {
    error = "experts_manifest.json missing shards array";
    return false;
  }
  std::size_t scan = shards_pos;
  std::uint64_t total_slots = 0;
  while (true) {
    const auto file_pos = text.find("\"file\"", scan);
    if (file_pos == std::string::npos)
      break;
    if (out_manifest.shards.size() >= kMaxLfmeShards) {
      error = "experts_manifest.json exceeds maximum shard count";
      return false;
    }
    const auto next_file_pos = text.find("\"file\"", file_pos + 6);
    const std::string slice =
        text.substr(file_pos, next_file_pos == std::string::npos
                                  ? std::string::npos
                                  : next_file_pos - file_pos);
    std::string filename;
    std::string sha_hex;
    std::uint64_t expected_size = 0;
    std::uint64_t layer_begin = 0;
    std::uint64_t layer_end = 0;
    if (!JsonExtract::find_string(slice, "file", filename) ||
        !is_safe_relative_filename(filename) ||
        !JsonExtract::find_string(slice, "sha256", sha_hex) ||
        sha_hex.size() != 64 ||
        !JsonExtract::find_u64(slice, "size_bytes", expected_size)) {
      error = "malformed shard descriptor in experts_manifest.json";
      return false;
    }
    JsonExtract::find_u64(slice, "layer_begin", layer_begin);
    JsonExtract::find_u64(slice, "layer_end", layer_end);

    LfmeShardInfo shard{};
    if (!verify_shard_file(pack_dir / filename, sha_hex,
                           out_manifest.alignment, out_manifest.n_layers,
                           out_manifest.n_experts_per_layer, shard, error,
                           verify_payload_sha256)) {
      return false;
    }
    if (shard.file_size != expected_size) {
      error = "shard size mismatch for " + filename;
      return false;
    }
    if (!checked_add_u64(total_slots, shard.slots.size(), &total_slots) ||
        total_slots > kMaxLfmeTotalSlots) {
      error = "LFME pack exceeds maximum total slot count";
      return false;
    }
    shard.layer_begin = static_cast<std::uint32_t>(layer_begin);
    shard.layer_end = static_cast<std::uint32_t>(layer_end);
    out_manifest.shards.push_back(std::move(shard));

    if (next_file_pos == std::string::npos)
      break;
    scan = next_file_pos;
  }

  if (out_manifest.shards.empty()) {
    error = "experts_manifest.json contains no shards";
    return false;
  }
  return true;
}

bool LfmePackIndex::open(const fs::path &pack_dir, std::string &error,
                         bool verify_payload_sha256) {
  open_ = false;
  index_.clear();
  if (!load_and_verify_lfme_pack(pack_dir, manifest_, error,
                                 verify_payload_sha256)) {
    return false;
  }
  for (std::size_t si = 0; si < manifest_.shards.size(); ++si) {
    for (const auto &slot : manifest_.shards[si].slots) {
      const std::uint64_t k = pack_key(slot.layer_id, slot.expert_id);
      if (index_.count(k) != 0) {
        error = "duplicate (layer, expert) slot in LFME pack";
        index_.clear();
        return false;
      }
      index_.emplace(k, LfmeSlotLocation{si, slot});
    }
  }
  open_ = true;
  return true;
}

const LfmeSlotLocation *LfmePackIndex::find_slot(std::uint32_t layer_id,
                                                 std::uint32_t expert_id) const {
  const auto it = index_.find(pack_key(layer_id, expert_id));
  return it == index_.end() ? nullptr : &it->second;
}

} // namespace linger::flash_moe
