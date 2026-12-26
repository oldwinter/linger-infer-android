#pragma once

#include "linger_infer_capi.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace linger::speculative {

struct SpeculativeCapabilities {
  bool has_mtp_heads = false;
  bool has_draft_model = false;
  bool is_dflash2_draft = false;
};

struct SpeculativeStats {
  LingerSpeculativeMode requested_mode = LINGER_SPECULATIVE_NONE;
  LingerSpeculativeMode active_mode = LINGER_SPECULATIVE_NONE;
  std::uint64_t total_drafted = 0;
  std::uint64_t total_accepted = 0;
  std::uint64_t total_steps = 0;
  float accept_rate = 0.0f;
};

struct VerifyStepResult {
  // Emitted verified tokens: [accepted_0 .. accepted_{m-1}, bonus_or_corrected]
  std::vector<std::int32_t> committed_tokens;
  std::size_t drafted_count = 0;
  std::size_t accepted_count = 0;
};

const char *speculative_mode_name(LingerSpeculativeMode mode);

// Resolves requested mode against actual loaded capabilities:
// AUTO selects MTP -> Draft/DFlash2 (if loaded) -> N-gram.
// MTP falls back cleanly to N-gram if MTP heads are absent.
LingerSpeculativeMode
resolve_speculative_mode(LingerSpeculativeMode requested,
                         const SpeculativeCapabilities &caps);

// Zero-weight rolling N-gram / prompt-lookup drafter.
class NgramDrafter {
public:
  explicit NgramDrafter(std::size_t min_n = 2, std::size_t max_n = 4,
                        std::size_t max_draft = 4);

  std::vector<std::int32_t>
  draft(const std::vector<std::int32_t> &history,
        std::size_t max_draft_override = 0) const;

private:
  std::size_t min_n_ = 2;
  std::size_t max_n_ = 4;
  std::size_t max_draft_ = 4;
};

// Clean-room speculative decoding coordinator supporting N-gram prompt lookup,
// external draft / DFlash2 models, and Qwen4 native MTP with strict lossless
// greedy and rejection-sampling verification.
class SpeculativeDecoder {
public:
  using DraftFn = std::function<std::vector<std::int32_t>(
      const std::vector<std::int32_t> &history, std::size_t max_draft)>;

  SpeculativeDecoder() = default;

  void configure(LingerSpeculativeMode requested_mode,
                 const SpeculativeCapabilities &caps,
                 std::size_t max_draft_tokens = 4);

  void set_draft_provider(DraftFn fn) { draft_provider_ = std::move(fn); }

  void reset_stats();

  LingerSpeculativeMode active_mode() const { return active_mode_; }
  std::size_t max_draft_tokens() const { return max_draft_tokens_; }

  std::vector<std::int32_t>
  draft_candidates(const std::vector<std::int32_t> &history,
                   std::size_t remaining_budget);

  // Strict lossless greedy verification: accepts maximal matching prefix and
  // always appends the exact target argmax correction or bonus token.
  // target_logits_rows must have size == draft_tokens.size() + 1.
  VerifyStepResult verify_greedy(
      const std::vector<std::int32_t> &draft_tokens,
      const std::vector<std::vector<float>> &target_logits_rows);

  // Strict lossless greedy verification when caller already extracted target
  // argmax tokens per step (length == draft_tokens.size() + 1).
  VerifyStepResult verify_greedy_tokens(
      const std::vector<std::int32_t> &draft_tokens,
      const std::vector<std::int32_t> &target_argmax_tokens);

  // Strict lossless stochastic rejection sampling (exact target distribution).
  // draft_probs_rows: size K, each length V (probabilities summing to 1).
  // target_probs_rows: size K+1, each length V (probabilities summing to 1).
  VerifyStepResult verify_rejection_sampling(
      const std::vector<std::int32_t> &draft_tokens,
      const std::vector<std::vector<float>> &draft_probs_rows,
      const std::vector<std::vector<float>> &target_probs_rows,
      std::uint64_t rng_seed);

  SpeculativeStats stats() const;
  float accept_rate() const;

private:
  LingerSpeculativeMode requested_mode_ = LINGER_SPECULATIVE_NONE;
  LingerSpeculativeMode active_mode_ = LINGER_SPECULATIVE_NONE;
  std::size_t max_draft_tokens_ = 4;
  NgramDrafter ngram_;
  DraftFn draft_provider_;

  std::uint64_t total_drafted_ = 0;
  std::uint64_t total_accepted_ = 0;
  std::uint64_t total_steps_ = 0;
};

} // namespace linger::speculative
