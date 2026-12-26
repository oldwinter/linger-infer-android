#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace linger::flash_moe {

class Sha256 {
public:
  Sha256();
  void update(const void *data, std::size_t len);
  std::array<std::uint8_t, 32> finalize();

private:
  void transform(const std::uint8_t block[64]);

  std::uint32_t state_[8];
  std::uint64_t bit_len_ = 0;
  std::uint8_t buffer_[64]{};
  std::size_t buffer_len_ = 0;
};

std::array<std::uint8_t, 32> sha256_bytes(const void *data, std::size_t len);
std::string to_hex(const std::array<std::uint8_t, 32> &digest);
std::string sha256_hex(const void *data, std::size_t len);
bool sha256_file(const std::filesystem::path &path,
                 std::array<std::uint8_t, 32> &out_digest);
bool sha256_file_hex(const std::filesystem::path &path, std::string &out_hex);
std::uint32_t crc32_bytes(const void *data, std::size_t len);

} // namespace linger::flash_moe
