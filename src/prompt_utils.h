#pragma once
#include "linger_infer_capi.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace linger::internal {

class ThinkStreamFilter {
public:
  using Callback = std::function<void(std::string_view, bool)>;
  explicit ThinkStreamFilter(Callback callback);
  void feed(std::string_view chunk);
  void finish();
  bool in_thought() const { return depth_ != 0; }

private:
  void emit(std::string_view value, bool thought);
  std::string pending_;
  std::string visible_;
  std::size_t depth_ = 0;
  Callback callback_;
};

std::string strip_closed_thinking_blocks(const std::string &text);
std::string sanitize_utf8(std::string_view text);

// Model family anti-footgun guards:
// - Qwen4: forbids temperature <= 0.0 (clamps to 0.4 for LOW thinking /
//   structured mode, 0.6 for chat/default).
// - Spark-X2.6 (spark2_5): disables thinking strictly via enable_thinking=false
//   (never emits reasoning_effort=none).
bool is_qwen4_family(std::string_view family_hint);
bool is_spark25_family(std::string_view family_hint);
float resolve_effective_temperature(std::string_view family_hint,
                                    LingerThinkingEffort thinking_effort,
                                    float requested_temperature);
std::string apply_model_prompt_guards(std::string_view family_hint,
                                      LingerThinkingEffort thinking_effort,
                                      std::string_view prompt);

bool write_kv_snapshot(const std::filesystem::path &root,
                       const std::filesystem::path &relative_path,
                       const std::string &model_hash, uint32_t context_tokens,
                       uint32_t kv_cache_quant, const std::string &payload);
bool read_kv_snapshot(const std::filesystem::path &root,
                      const std::filesystem::path &relative_path,
                      const std::string &model_hash, uint32_t context_tokens,
                      uint32_t kv_cache_quant, std::string &payload);

// Compatibility helpers for existing callers. The path's parent is treated as
// the root.
bool write_kv_snapshot(const std::filesystem::path &path,
                       const std::string &model_hash, uint32_t context_tokens,
                       const std::string &payload);
bool read_kv_snapshot(const std::filesystem::path &path,
                      const std::string &model_hash, uint32_t context_tokens,
                      std::string &payload);

} // namespace linger::internal
