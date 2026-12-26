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
  // True when a loaded DFlash/DFlash2 draft requires target-layer feature
  // injection that is deferred to lossless N-gram fallback.
  bool dflash2_requires_feature_tap = false;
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

struct KvSyncChunk {
  std::size_t start_pos = 0;
  std::size_t count = 0;
};

struct DraftKvSyncPlan {
  std::size_t common_prefix = 0;
  bool needs_rollback = false;
  std::vector<KvSyncChunk> chunks;
};

// Computes exact KV rollback position and chunked decode slices (each count <=
// max_batch_tokens) to bring a draft/MTP KV cache matching `cached_kv` in sync
// with `target_history` without ever exceeding `n_batch`.
DraftKvSyncPlan
plan_chunked_kv_sync(const std::vector<std::int32_t> &cached_kv,
                     const std::vector<std::int32_t> &target_history,
                     std::size_t max_batch_tokens);

// Tracks per-position target hidden states and MTP KV rollback/seed positions
// for Qwen4/Qwen35/Step35/Gemma4 native MTP drafting so partial rejection never
// reads a rejected draft row and draft-loop KV cells never duplicate.
struct MtpDraftState {
  static constexpr std::size_t kNoDraftTail = static_cast<std::size_t>(-1);

  std::vector<float> accepted_hidden;
  std::vector<std::int32_t> mtp_kv_tokens;
  std::size_t draft_kv_start = kNoDraftTail;

  // Per-position target tokens and real target h_nextn rows captured during
  // target prefill and verify batches. Flat storage: row `pos` lives at
  // `[pos * n_embd_nextn, (pos + 1) * n_embd_nextn)`.
  std::vector<std::int32_t> target_tokens;
  std::vector<std::uint8_t> target_hidden_valid;
  std::vector<float> target_hiddens;

  std::size_t n_embd_nextn = 0;
  bool has_valid_hidden = false;

  void reset(std::size_t embd_dim = 0);

  // Explicit non-negative dense row index for the last token of a batch.
  // Never returns -1 for non-empty batches so unmasked
  // llama_get_embeddings_nextn_ith() never aborts.
  static std::int32_t
  last_batch_row_index(std::size_t batch_token_count) noexcept {
    return batch_token_count > 0
               ? static_cast<std::int32_t>(batch_token_count - 1)
               : -1;
  }

  // For a verify batch [previous, d_0, ..., d_{K-1}], index `accepted_count`
  // is the exact last accepted token (0 if all drafts rejected, K if all
  // drafts accepted). For single-token decode, index is 0.
  static std::int32_t
  accepted_verify_batch_index(std::size_t accepted_count) noexcept {
    return static_cast<std::int32_t>(accepted_count);
  }

  void capture_hidden(const float *hidden_row, std::size_t dim);

  // Records a real target hidden row h_pos for token decoded at `pos` and
  // updates `accepted_hidden`.
  void record_target_hidden(std::size_t pos, std::int32_t token,
                            const float *hidden_row, std::size_t dim);

  // When MTP is active, KV snapshot restore must be bypassed so full prompt
  // prefill populates real per-position target_hiddens instead of zero-filled
  // prompt prefixes.
  static constexpr bool
  should_restore_kv_snapshot(LingerSpeculativeMode active_mode,
                             bool has_mtp_context) noexcept {
    return !(active_mode == LINGER_SPECULATIVE_MTP && has_mtp_context);
  }

  // Multimodal turns evaluate prompts via mtmd_helper_eval_chunks rather than
  // decode_tokens so prompt h_nextn rows are absent; skip MTP drafting for
  // that turn rather than drafting with zero-filled states.
  static constexpr bool
  should_enable_mtp_for_turn(LingerSpeculativeMode active_mode,
                             bool has_mtp_context,
                             bool media_evaluated) noexcept {
    return active_mode == LINGER_SPECULATIVE_MTP && has_mtp_context &&
           !media_evaluated;
  }

  // Returns true iff every prompt/prefix position [0 .. prefix_len) has a
  // recorded real target hidden row (so MTP never feeds zero-filled states for
  // pos > 0).
  bool has_complete_prefix_hiddens(std::size_t prefix_len) const noexcept;

  // Returns real target hidden row h_{mtp_pos - 1} paired with token at
  // `mtp_pos`, or nullptr for mtp_pos == 0 / missing row.
  const float *hidden_for_mtp_pos(std::size_t mtp_pos) const noexcept;

  void truncate_kv_to(std::size_t new_len);
  void record_synced_kv_tokens(const std::int32_t *tokens, std::size_t count);
  void record_draft_kv_token(std::int32_t token);

  DraftKvSyncPlan plan_kv_sync(const std::vector<std::int32_t> &history,
                               std::size_t max_batch_tokens) const;
};

const char *speculative_mode_name(LingerSpeculativeMode mode);

// Resolves requested mode against actual loaded capabilities:
// AUTO selects MTP -> Draft/DFlash2 (if executable) -> N-gram.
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

  // Unconditionally clears any previously attached draft_provider_ so model
  // reloads can never invoke stale pointers.
  void configure(LingerSpeculativeMode requested_mode,
                 const SpeculativeCapabilities &caps,
                 std::size_t max_draft_tokens = 4);

  void reset();
  void set_draft_provider(DraftFn fn) { draft_provider_ = std::move(fn); }
  bool has_draft_provider() const { return static_cast<bool>(draft_provider_); }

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
