#pragma once

#include <cstdint>
#include <limits>

namespace linger::flash_moe {

inline bool checked_add_u64(std::uint64_t a, std::uint64_t b,
                            std::uint64_t *out) {
#if defined(__GNUC__) || defined(__clang__)
  return !__builtin_add_overflow(a, b, out);
#else
  if (a > std::numeric_limits<std::uint64_t>::max() - b)
    return false;
  *out = a + b;
  return true;
#endif
}

inline bool checked_mul_u64(std::uint64_t a, std::uint64_t b,
                            std::uint64_t *out) {
#if defined(__GNUC__) || defined(__clang__)
  return !__builtin_mul_overflow(a, b, out);
#else
  if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
    return false;
  *out = a * b;
  return true;
#endif
}

} // namespace linger::flash_moe
