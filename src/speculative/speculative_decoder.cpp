#include "speculative/speculative_decoder.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace linger::speculative {
namespace {

std::int32_t argmax_token(const std::vector<float> &logits) {
  if (logits.empty())
    return -1;
  std::size_t best = 0;
  float best_val = logits[0];
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > best_val) {
      best_val = logits[i];
      best = i;
    }
  }
  return static_cast<std::int32_t>(best);
}

std::int32_t sample_categorical(const std::vector<float> &probs,
                                std::mt19937_64 &rng) {
  if (probs.empty())
    return -1;
  double total = 0.0;
  for (float p : probs) {
    if (p > 0.0f && std::isfinite(p))
      total += static_cast<double>(p);
  }
  if (total <= 0.0)
    return argmax_token(probs);
  std::uniform_real_distribution<double> dist(0.0, total);
  const double target = dist(rng);
  double acc = 0.0;
  for (std::size_t i = 0; i < probs.size(); ++i) {
    const double p = (probs[i] > 0.0f && std::isfinite(probs[i]))
                         ? static_cast<double>(probs[i])
                         : 0.0;
    acc += p;
    if (acc >= target)
      return static_cast<std::int32_t>(i);
  }
  return static_cast<std::int32_t>(probs.size() - 1);
}

} // namespace

DraftKvSyncPlan
plan_chunked_kv_sync(const std::vector<std::int32_t> &cached_kv,
                     const std::vector<std::int32_t> &target_history,
                     std::size_t max_batch_tokens) {
  DraftKvSyncPlan plan{};
  const std::size_t batch_cap = std::max<std::size_t>(1, max_batch_tokens);
  std::size_t common = 0;
  while (common < cached_kv.size() && common < target_history.size() &&
         cached_kv[common] == target_history[common]) {
    ++common;
  }
  plan.common_prefix = common;
  plan.needs_rollback = (common < cached_kv.size());
  for (std::size_t pos = common; pos < target_history.size(); pos += batch_cap) {
    const std::size_t count =
        std::min<std::size_t>(batch_cap, target_history.size() - pos);
    plan.chunks.push_back(KvSyncChunk{pos, count});
  }
  return plan;
}

void MtpDraftState::reset(std::size_t embd_dim) {
  accepted_hidden.clear();
  mtp_kv_tokens.clear();
  draft_kv_start = kNoDraftTail;
  target_tokens.clear();
  target_hidden_valid.clear();
  target_hiddens.clear();
  n_embd_nextn = embd_dim;
  has_valid_hidden = false;
}

void MtpDraftState::capture_hidden(const float *hidden_row, std::size_t dim) {
  if (!hidden_row || dim == 0) {
    has_valid_hidden = false;
    return;
  }
  n_embd_nextn = dim;
  accepted_hidden.assign(hidden_row, hidden_row + dim);
  has_valid_hidden = true;
}

void MtpDraftState::record_target_hidden(std::size_t pos, std::int32_t token,
                                         const float *hidden_row,
                                         std::size_t dim) {
  if (!hidden_row || dim == 0)
    return;
  if (n_embd_nextn == 0) {
    n_embd_nextn = dim;
  } else if (n_embd_nextn != dim) {
    return;
  }
  if (pos >= target_tokens.size()) {
    const std::size_t new_n = pos + 1;
    target_tokens.resize(new_n, 0);
    target_hidden_valid.resize(new_n, 0);
    target_hiddens.resize(new_n * n_embd_nextn, 0.0f);
  }
  target_tokens[pos] = token;
  target_hidden_valid[pos] = 1;
  std::copy(hidden_row, hidden_row + dim,
            target_hiddens.begin() +
                static_cast<std::ptrdiff_t>(pos * n_embd_nextn));
  capture_hidden(hidden_row, dim);
}

bool MtpDraftState::has_complete_prefix_hiddens(
    std::size_t prefix_len) const noexcept {
  if (n_embd_nextn == 0)
    return false;
  if (prefix_len == 0)
    return true;
  if (!has_valid_hidden || target_hidden_valid.size() < prefix_len)
    return false;
  for (std::size_t p = 0; p < prefix_len; ++p) {
    if (!target_hidden_valid[p])
      return false;
  }
  return true;
}

const float *
MtpDraftState::hidden_for_mtp_pos(std::size_t mtp_pos) const noexcept {
  if (mtp_pos == 0 || n_embd_nextn == 0)
    return nullptr;
  const std::size_t src_pos = mtp_pos - 1;
  if (src_pos >= target_hidden_valid.size() || !target_hidden_valid[src_pos])
    return nullptr;
  const std::size_t offset = src_pos * n_embd_nextn;
  if (offset + n_embd_nextn > target_hiddens.size())
    return nullptr;
  return target_hiddens.data() + offset;
}

void MtpDraftState::truncate_kv_to(std::size_t new_len) {
  if (new_len < mtp_kv_tokens.size()) {
    mtp_kv_tokens.resize(new_len);
  }
  if (draft_kv_start >= mtp_kv_tokens.size()) {
    draft_kv_start = kNoDraftTail;
  }
}

void MtpDraftState::record_synced_kv_tokens(const std::int32_t *tokens,
                                            std::size_t count) {
  if (!tokens || count == 0)
    return;
  mtp_kv_tokens.insert(mtp_kv_tokens.end(), tokens, tokens + count);
  draft_kv_start = kNoDraftTail;
}

void MtpDraftState::record_draft_kv_token(std::int32_t token) {
  if (draft_kv_start == kNoDraftTail) {
    draft_kv_start = mtp_kv_tokens.size();
  }
  mtp_kv_tokens.push_back(token);
}

DraftKvSyncPlan
MtpDraftState::plan_kv_sync(const std::vector<std::int32_t> &history,
                            std::size_t max_batch_tokens) const {
  const std::size_t verified_len =
      std::min<std::size_t>(mtp_kv_tokens.size(), draft_kv_start);
  const std::size_t batch_cap = std::max<std::size_t>(1, max_batch_tokens);
  std::size_t common = 0;
  while (common < verified_len && common < history.size() &&
         mtp_kv_tokens[common] == history[common]) {
    ++common;
  }
  DraftKvSyncPlan plan{};
  plan.common_prefix = common;
  plan.needs_rollback = (common < mtp_kv_tokens.size());
  for (std::size_t pos = common; pos < history.size(); pos += batch_cap) {
    const std::size_t count =
        std::min<std::size_t>(batch_cap, history.size() - pos);
    plan.chunks.push_back(KvSyncChunk{pos, count});
  }
  return plan;
}

const char *speculative_mode_name(LingerSpeculativeMode mode) {
  switch (mode) {
  case LINGER_SPECULATIVE_NONE:
    return "none";
  case LINGER_SPECULATIVE_AUTO:
    return "auto";
  case LINGER_SPECULATIVE_NGRAM:
    return "ngram";
  case LINGER_SPECULATIVE_DRAFT:
    return "draft";
  case LINGER_SPECULATIVE_MTP:
    return "mtp";
  case LINGER_SPECULATIVE_DFLASH2:
    return "dflash2";
  default:
    return "none";
  }
}

LingerSpeculativeMode
resolve_speculative_mode(LingerSpeculativeMode requested,
                         const SpeculativeCapabilities &caps) {
  const bool draft_executable =
      caps.has_draft_model && !caps.dflash2_requires_feature_tap;
  switch (requested) {
  case LINGER_SPECULATIVE_NONE:
    return LINGER_SPECULATIVE_NONE;
  case LINGER_SPECULATIVE_NGRAM:
    return LINGER_SPECULATIVE_NGRAM;
  case LINGER_SPECULATIVE_MTP:
    return caps.has_mtp_heads ? LINGER_SPECULATIVE_MTP
                              : LINGER_SPECULATIVE_NGRAM;
  case LINGER_SPECULATIVE_DFLASH2:
    if (draft_executable)
      return LINGER_SPECULATIVE_DFLASH2;
    return LINGER_SPECULATIVE_NGRAM;
  case LINGER_SPECULATIVE_DRAFT:
    if (draft_executable)
      return caps.is_dflash2_draft ? LINGER_SPECULATIVE_DFLASH2
                                   : LINGER_SPECULATIVE_DRAFT;
    return LINGER_SPECULATIVE_NGRAM;
  case LINGER_SPECULATIVE_AUTO:
    if (caps.has_mtp_heads)
      return LINGER_SPECULATIVE_MTP;
    if (draft_executable)
      return caps.is_dflash2_draft ? LINGER_SPECULATIVE_DFLASH2
                                   : LINGER_SPECULATIVE_DRAFT;
    return LINGER_SPECULATIVE_NGRAM;
  default:
    return LINGER_SPECULATIVE_NONE;
  }
}

NgramDrafter::NgramDrafter(std::size_t min_n, std::size_t max_n,
                           std::size_t max_draft)
    : min_n_(std::max<std::size_t>(1, min_n)),
      max_n_(std::max<std::size_t>(min_n_, max_n)),
      max_draft_(std::max<std::size_t>(1, max_draft)) {}

std::vector<std::int32_t>
NgramDrafter::draft(const std::vector<std::int32_t> &history,
                    std::size_t max_draft_override) const {
  const std::size_t limit =
      max_draft_override ? max_draft_override : max_draft_;
  if (history.size() <= min_n_ || limit == 0)
    return {};

  const std::size_t upper_n = std::min(max_n_, history.size() - 1);
  // Search longest matching suffix n-gram from most recent occurrence backwards.
  for (std::size_t n = upper_n; n >= min_n_; --n) {
    const std::size_t suffix_start = history.size() - n;
    for (std::size_t pos = suffix_start; pos-- > 0;) {
      bool match = true;
      for (std::size_t k = 0; k < n; ++k) {
        if (history[pos + k] != history[suffix_start + k]) {
          match = false;
          break;
        }
      }
      if (match) {
        const std::size_t cont_start = pos + n;
        const std::size_t avail = history.size() - cont_start;
        const std::size_t take = std::min(limit, avail);
        if (take > 0) {
          return std::vector<std::int32_t>(
              history.begin() + static_cast<std::ptrdiff_t>(cont_start),
              history.begin() + static_cast<std::ptrdiff_t>(cont_start + take));
        }
      }
    }
  }
  return {};
}

void SpeculativeDecoder::configure(LingerSpeculativeMode requested_mode,
                                   const SpeculativeCapabilities &caps,
                                   std::size_t max_draft_tokens) {
  // Always clear stale provider before reconfiguring (prevents dangling
  // callbacks across model reloads).
  draft_provider_ = nullptr;
  requested_mode_ = requested_mode;
  active_mode_ = resolve_speculative_mode(requested_mode, caps);
  max_draft_tokens_ = std::max<std::size_t>(1, max_draft_tokens);
  ngram_ = NgramDrafter(2, 4, max_draft_tokens_);
  reset_stats();
}

void SpeculativeDecoder::reset() {
  draft_provider_ = nullptr;
  requested_mode_ = LINGER_SPECULATIVE_NONE;
  active_mode_ = LINGER_SPECULATIVE_NONE;
  reset_stats();
}

void SpeculativeDecoder::reset_stats() {
  total_drafted_ = 0;
  total_accepted_ = 0;
  total_steps_ = 0;
}

std::vector<std::int32_t>
SpeculativeDecoder::draft_candidates(const std::vector<std::int32_t> &history,
                                     std::size_t remaining_budget) {
  if (active_mode_ == LINGER_SPECULATIVE_NONE || remaining_budget <= 1)
    return {};
  const std::size_t limit = std::min(max_draft_tokens_, remaining_budget - 1);
  if (limit == 0)
    return {};

  if (active_mode_ == LINGER_SPECULATIVE_NGRAM) {
    return ngram_.draft(history, limit);
  }
  if (draft_provider_) {
    auto cand = draft_provider_(history, limit);
    if (cand.size() > limit)
      cand.resize(limit);
    return cand;
  }
  // If no model-backed draft provider is attached, fall back cleanly to N-gram
  // so host/mock paths still exercise speculative verification end-to-end.
  return ngram_.draft(history, limit);
}

VerifyStepResult SpeculativeDecoder::verify_greedy_tokens(
    const std::vector<std::int32_t> &draft_tokens,
    const std::vector<std::int32_t> &target_argmax_tokens) {
  VerifyStepResult result{};
  result.drafted_count = draft_tokens.size();
  if (target_argmax_tokens.size() < draft_tokens.size() + 1)
    return result;

  std::size_t accepted = 0;
  for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
    const std::int32_t target_tok = target_argmax_tokens[i];
    if (draft_tokens[i] == target_tok) {
      result.committed_tokens.push_back(target_tok);
      ++accepted;
    } else {
      // Lossless correction: emit exact target token and discard remaining draft.
      result.committed_tokens.push_back(target_tok);
      result.accepted_count = accepted;
      total_drafted_ += draft_tokens.size();
      total_accepted_ += accepted;
      ++total_steps_;
      return result;
    }
  }
  // All K drafted tokens matched: append exact target bonus token!
  result.committed_tokens.push_back(target_argmax_tokens[draft_tokens.size()]);
  result.accepted_count = accepted;
  total_drafted_ += draft_tokens.size();
  total_accepted_ += accepted;
  ++total_steps_;
  return result;
}

VerifyStepResult SpeculativeDecoder::verify_greedy(
    const std::vector<std::int32_t> &draft_tokens,
    const std::vector<std::vector<float>> &target_logits_rows) {
  std::vector<std::int32_t> argmax_tokens;
  argmax_tokens.reserve(target_logits_rows.size());
  for (const auto &row : target_logits_rows) {
    argmax_tokens.push_back(argmax_token(row));
  }
  return verify_greedy_tokens(draft_tokens, argmax_tokens);
}

VerifyStepResult SpeculativeDecoder::verify_rejection_sampling(
    const std::vector<std::int32_t> &draft_tokens,
    const std::vector<std::vector<float>> &draft_probs_rows,
    const std::vector<std::vector<float>> &target_probs_rows,
    std::uint64_t rng_seed) {
  VerifyStepResult result{};
  result.drafted_count = draft_tokens.size();
  if (draft_probs_rows.size() < draft_tokens.size() ||
      target_probs_rows.size() < draft_tokens.size() + 1) {
    return result;
  }

  std::mt19937_64 rng(rng_seed);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);

  std::size_t accepted = 0;
  for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
    const auto &p_row = target_probs_rows[i];
    const auto &q_row = draft_probs_rows[i];
    const std::int32_t d = draft_tokens[i];
    if (d < 0 || static_cast<std::size_t>(d) >= p_row.size() ||
        static_cast<std::size_t>(d) >= q_row.size()) {
      result.committed_tokens.push_back(sample_categorical(p_row, rng));
      result.accepted_count = accepted;
      total_drafted_ += draft_tokens.size();
      total_accepted_ += accepted;
      ++total_steps_;
      return result;
    }
    const double p = std::max(0.0, static_cast<double>(p_row[d]));
    const double q = std::max(1e-12, static_cast<double>(q_row[d]));
    const double accept_prob = std::min(1.0, p / q);
    if (uniform(rng) <= accept_prob) {
      result.committed_tokens.push_back(d);
      ++accepted;
    } else {
      // Sample corrected token from normalized residual max(0, p - q).
      std::vector<float> residual(p_row.size(), 0.0f);
      double residual_sum = 0.0;
      for (std::size_t v = 0; v < p_row.size(); ++v) {
        const double qv = v < q_row.size() ? static_cast<double>(q_row[v]) : 0.0;
        const double diff = std::max(0.0, static_cast<double>(p_row[v]) - qv);
        residual[v] = static_cast<float>(diff);
        residual_sum += diff;
      }
      const std::int32_t corr =
          residual_sum > 1e-12 ? sample_categorical(residual, rng)
                               : sample_categorical(p_row, rng);
      result.committed_tokens.push_back(corr);
      result.accepted_count = accepted;
      total_drafted_ += draft_tokens.size();
      total_accepted_ += accepted;
      ++total_steps_;
      return result;
    }
  }

  // All K accepted: sample bonus token from p_{K}.
  result.committed_tokens.push_back(
      sample_categorical(target_probs_rows[draft_tokens.size()], rng));
  result.accepted_count = accepted;
  total_drafted_ += draft_tokens.size();
  total_accepted_ += accepted;
  ++total_steps_;
  return result;
}

float SpeculativeDecoder::accept_rate() const {
  if (total_drafted_ == 0)
    return 0.0f;
  return static_cast<float>(total_accepted_) /
         static_cast<float>(total_drafted_);
}

SpeculativeStats SpeculativeDecoder::stats() const {
  SpeculativeStats s{};
  s.requested_mode = requested_mode_;
  s.active_mode = active_mode_;
  s.total_drafted = total_drafted_;
  s.total_accepted = total_accepted_;
  s.total_steps = total_steps_;
  s.accept_rate = accept_rate();
  return s;
}

} // namespace linger::speculative
