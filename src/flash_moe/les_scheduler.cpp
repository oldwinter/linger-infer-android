#include "flash_moe/les_scheduler.h"

#include <algorithm>
#include <chrono>

namespace linger::flash_moe {

LookaheadExpertScheduler::LookaheadExpertScheduler(
    const LfmePackIndex &pack, BlockIoEngine &io, ElasticExpertCache &cache,
    const std::vector<int> &shard_handles, const LesConfig &cfg)
    : pack_(pack), io_(io), cache_(cache), shard_handles_(shard_handles),
      cfg_(cfg) {
  transition_counts_.resize(std::max<std::uint32_t>(1, pack_.manifest().n_layers));
}

std::vector<std::uint32_t> LookaheadExpertScheduler::predict_next_layer(
    std::uint32_t layer_L, const std::vector<std::uint32_t> &active_experts_L,
    std::uint32_t top_k, const std::vector<float> *router_hint_logits) const {
  const std::uint32_t n_experts = pack_.manifest().n_experts_per_layer;
  if (n_experts == 0 || top_k == 0 ||
      layer_L + 1 >= pack_.manifest().n_layers) {
    return {};
  }
  const std::uint32_t k = std::min(top_k, n_experts);
  std::vector<float> scores(n_experts, 0.0f);

  {
    std::lock_guard lock(predictor_mu_);
    if (layer_L < transition_counts_.size()) {
      const auto &table = transition_counts_[layer_L];
      for (std::uint32_t e : active_experts_L) {
        auto it = table.find(e);
        if (it == table.end())
          continue;
        float row_sum = 0.0f;
        for (const auto &[next_e, cnt] : it->second)
          row_sum += static_cast<float>(cnt);
        if (row_sum <= 0.0f)
          continue;
        const float w = 1.0f - (router_hint_logits ? cfg_.router_hint_weight : 0.0f);
        for (const auto &[next_e, cnt] : it->second) {
          if (next_e < n_experts)
            scores[next_e] += w * (static_cast<float>(cnt) / row_sum);
        }
      }
    }
  }

  if (router_hint_logits != nullptr && !router_hint_logits->empty()) {
    const std::size_t n = std::min<std::size_t>(n_experts, router_hint_logits->size());
    for (std::size_t i = 0; i < n; ++i) {
      scores[i] += cfg_.router_hint_weight * (*router_hint_logits)[i];
    }
  }

  std::vector<std::uint32_t> order(n_experts);
  for (std::uint32_t i = 0; i < n_experts; ++i)
    order[i] = i;
  std::partial_sort(order.begin(), order.begin() + k, order.end(),
                    [&](std::uint32_t a, std::uint32_t b) {
                      if (scores[a] != scores[b])
                        return scores[a] > scores[b];
                      return a < b;
                    });
  order.resize(k);
  return order;
}

std::size_t LookaheadExpertScheduler::prefetch_layer(
    std::uint32_t next_layer, const std::vector<std::uint32_t> &predicted) {
  if (!cfg_.enable_les_prefetch || next_layer >= pack_.manifest().n_layers)
    return 0;
  std::size_t enqueued = 0;
  for (std::uint32_t expert_id : predicted) {
    BlockIoEngine::PrefetchSubmitToken submit_token(io_);
    if (!submit_token)
      break;
    const LfmeSlotLocation *loc = pack_.find_slot(next_layer, expert_id);
    if (!loc || loc->shard_index >= shard_handles_.size())
      continue;
    auto acq = cache_.acquire_or_reserve(ExpertKey{next_layer, expert_id},
                                         loc->slot.payload_bytes,
                                         loc->slot.aligned_bytes);
    if (!acq.needs_load || !acq.pin)
      continue; // Already resident or already in-flight!
    auto held_pin = std::make_shared<PinGuard>(std::move(acq.pin));
    ExpertSlab *raw_slab = held_pin->get();
    const int shard_handle = shard_handles_[loc->shard_index];
    io_.read_async(
        shard_handle, loc->slot.file_offset, raw_slab->buffer.data(),
        static_cast<std::size_t>(loc->slot.aligned_bytes), IoPriority::Prefetch,
        [raw_slab, held_pin = std::move(held_pin)](bool ok) {
          if (ok) {
            raw_slab->mark_ready();
          } else {
            raw_slab->mark_failed();
            raw_slab->park_deferred.store(true, std::memory_order_seq_cst);
          }
          held_pin->reset();
        });
    prefetch_enqueued_.fetch_add(1, std::memory_order_relaxed);
    ++enqueued;
  }
  return enqueued;
}

void LookaheadExpertScheduler::cancel_and_drain_prefetches() {
  io_.cancel_and_drain_prefetches();
}

void LookaheadExpertScheduler::record_transition(
    std::uint32_t prev_layer, const std::vector<std::uint32_t> &prev_experts,
    const std::vector<std::uint32_t> &curr_experts) {
  std::lock_guard lock(predictor_mu_);
  if (prev_layer < transition_counts_.size()) {
    auto &table = transition_counts_[prev_layer];
    for (std::uint32_t pe : prev_experts) {
      auto &row = table[pe];
      for (std::uint32_t ce : curr_experts) {
        ++row[ce];
      }
    }
  }
}

bool LookaheadExpertScheduler::execute_layer_lossless(
    std::uint32_t layer_L, const std::vector<std::uint32_t> &routed_experts,
    const std::vector<float> &routing_weights, std::size_t output_dim,
    const ExpertComputeFn &compute_fn, std::vector<float> &output,
    const std::vector<float> *next_layer_router_hint, std::string *error) {
  if (routed_experts.size() != routing_weights.size()) {
    if (error)
      *error = "routed_experts and routing_weights size mismatch";
    return false;
  }
  output.assign(output_dim, 0.0f);
  if (routed_experts.empty())
    return true;

  // Record cross-layer transition statistics when advancing sequentially.
  {
    std::uint32_t prev_layer = UINT32_MAX;
    std::vector<std::uint32_t> prev_exp;
    {
      std::lock_guard lock(predictor_mu_);
      if (last_layer_ + 1 == layer_L && !last_experts_.empty()) {
        prev_layer = last_layer_;
        prev_exp = last_experts_;
      }
      last_layer_ = layer_L;
      last_experts_ = routed_experts;
    }
    if (prev_layer != UINT32_MAX) {
      record_transition(prev_layer, prev_exp, routed_experts);
    }
  }

  // Trigger non-blocking LES prefetch for layer L+1 right away so UFS I/O for
  // L+1 overlaps with layer L compute.
  if (cfg_.enable_les_prefetch && layer_L + 1 < pack_.manifest().n_layers) {
    const std::uint32_t k = std::max<std::uint32_t>(
        cfg_.lookahead_top_k, static_cast<std::uint32_t>(routed_experts.size()));
    const auto predicted = predict_next_layer(layer_L, routed_experts, k,
                                              next_layer_router_hint);
    prefetch_layer(layer_L + 1, predicted);
  }

  struct SlotTask {
    std::size_t canonical_idx = 0;
    std::uint32_t expert_id = 0;
    PinGuard pin;
    bool is_hit = false;
    bool coalesced_in_flight = false;
  };

  std::vector<SlotTask> hits;
  std::vector<SlotTask> misses;
  hits.reserve(routed_experts.size());
  misses.reserve(routed_experts.size());

  // 1. Partition S into S_hit (resident & ready) and S_miss (in-flight or cold).
  for (std::size_t idx = 0; idx < routed_experts.size(); ++idx) {
    const std::uint32_t expert_id = routed_experts[idx];
    const LfmeSlotLocation *loc = pack_.find_slot(layer_L, expert_id);
    if (!loc || loc->shard_index >= shard_handles_.size()) {
      if (error)
        *error = "missing LFME slot for layer=" + std::to_string(layer_L) +
                 " expert=" + std::to_string(expert_id);
      return false;
    }

    auto acq = cache_.acquire_or_reserve(ExpertKey{layer_L, expert_id},
                                         loc->slot.payload_bytes,
                                         loc->slot.aligned_bytes);
    if (!acq.pin) {
      if (error)
        *error = "failed to allocate expert slab for layer=" +
                 std::to_string(layer_L) + " expert=" +
                 std::to_string(expert_id);
      return false;
    }

    total_routed_.fetch_add(1, std::memory_order_relaxed);
    if (acq.cache_hit) {
      resident_hits_.fetch_add(1, std::memory_order_relaxed);
      hits.push_back(SlotTask{idx, expert_id, std::move(acq.pin), true, false});
    } else {
      bool coalesced = false;
      if (acq.in_flight) {
        // Coalesce onto in-flight LES prefetch without issuing duplicate I/O!
        prefetch_coalesced_.fetch_add(1, std::memory_order_relaxed);
        coalesced = true;
      } else if (acq.needs_load) {
        demand_misses_.fetch_add(1, std::memory_order_relaxed);
        auto io_pin = std::make_shared<PinGuard>(acq.pin.clone());
        ExpertSlab *raw_slab = acq.pin.get();
        const int shard_handle = shard_handles_[loc->shard_index];
        io_.read_async(
            shard_handle, loc->slot.file_offset, raw_slab->buffer.data(),
            static_cast<std::size_t>(loc->slot.aligned_bytes),
            IoPriority::Demand,
            [raw_slab, io_pin = std::move(io_pin)](bool ok) {
              if (ok) {
                raw_slab->mark_ready();
              } else {
                raw_slab->mark_failed();
                raw_slab->park_deferred.store(true, std::memory_order_seq_cst);
              }
              io_pin->reset();
            });
      }
      misses.push_back(
          SlotTask{idx, expert_id, std::move(acq.pin), false, coalesced});
    }
  }

  // Per-expert output buffers so reduction always happens in canonical index
  // order (0..K-1) for bit-identical IEEE-754 parity regardless of hit/miss.
  std::vector<std::vector<float>> partial_outputs(routed_experts.size());

  // 2. Compute S_hit FIRST overlapped with S_miss flash reads.
  for (auto &task : hits) {
    auto &buf = partial_outputs[task.canonical_idx];
    buf.assign(output_dim, 0.0f);
    compute_fn(layer_L, task.expert_id, task.pin->buffer.data(),
               static_cast<std::size_t>(task.pin->payload_bytes), buf);
  }

  // 3. Wait for every expert in S_miss (measuring exact I/O stall time) and
  // compute EVERY missed expert — never dropping or substituting any expert!
  for (auto &task : misses) {
    const auto wait_start = std::chrono::steady_clock::now();
    bool ready = task.pin->wait_until_ready();
    const auto wait_end = std::chrono::steady_clock::now();
    const double stall_ms =
        std::chrono::duration<double, std::milli>(wait_end - wait_start).count();
    {
      std::lock_guard lock(metrics_mu_);
      io_stall_ms_ += stall_ms;
    }
    if (!ready && task.coalesced_in_flight) {
      // A coalesced prefetch may have been cancelled by concurrent park_memory
      // / trim. Drop the cancelled slab pin and perform a guaranteed Demand
      // load so execution remains strictly lossless.
      task.pin.reset();
      const LfmeSlotLocation *loc = pack_.find_slot(layer_L, task.expert_id);
      if (loc && loc->shard_index < shard_handles_.size()) {
        for (int attempt = 0; attempt < 4 && !ready; ++attempt) {
          auto racq = cache_.acquire_or_reserve(
              ExpertKey{layer_L, task.expert_id}, loc->slot.payload_bytes,
              loc->slot.aligned_bytes);
          if (!racq.pin)
            break;
          if (racq.cache_hit) {
            task.pin = std::move(racq.pin);
            ready = true;
            break;
          }
          if (racq.needs_load) {
            std::string rerr;
            const bool ok = io_.read_aligned(
                shard_handles_[loc->shard_index], loc->slot.file_offset,
                racq.pin->buffer.data(),
                static_cast<std::size_t>(loc->slot.aligned_bytes), rerr);
            if (ok) {
              racq.pin->mark_ready();
              task.pin = std::move(racq.pin);
              ready = true;
              break;
            }
            racq.pin->mark_failed();
            racq.pin->park_deferred.store(true, std::memory_order_seq_cst);
            break;
          }
          if (racq.pin->wait_until_ready()) {
            task.pin = std::move(racq.pin);
            ready = true;
            break;
          }
        }
      }
    }
    if (!ready) {
      if (error)
        *error = "flash read failed for layer=" + std::to_string(layer_L) +
                 " expert=" + std::to_string(task.expert_id);
      return false;
    }
    auto &buf = partial_outputs[task.canonical_idx];
    buf.assign(output_dim, 0.0f);
    compute_fn(layer_L, task.expert_id, task.pin->buffer.data(),
               static_cast<std::size_t>(task.pin->payload_bytes), buf);
  }

  // 4. Canonical reduction order: guaranteed bit-for-bit identical to resident.
  for (std::size_t idx = 0; idx < routed_experts.size(); ++idx) {
    const float w = routing_weights[idx];
    const auto &buf = partial_outputs[idx];
    for (std::size_t j = 0; j < output_dim; ++j) {
      output[j] += w * buf[j];
    }
  }
  return true;
}

void LookaheadExpertScheduler::reset_metrics() {
  total_routed_.store(0, std::memory_order_relaxed);
  resident_hits_.store(0, std::memory_order_relaxed);
  prefetch_enqueued_.store(0, std::memory_order_relaxed);
  prefetch_coalesced_.store(0, std::memory_order_relaxed);
  demand_misses_.store(0, std::memory_order_relaxed);
  std::lock_guard lock(metrics_mu_);
  io_stall_ms_ = 0.0;
}

LesMetricsSnapshot LookaheadExpertScheduler::metrics() const {
  LesMetricsSnapshot s{};
  s.total_routed_experts = total_routed_.load(std::memory_order_relaxed);
  s.resident_hits = resident_hits_.load(std::memory_order_relaxed);
  s.prefetch_enqueued = prefetch_enqueued_.load(std::memory_order_relaxed);
  s.prefetch_coalesced = prefetch_coalesced_.load(std::memory_order_relaxed);
  s.demand_misses = demand_misses_.load(std::memory_order_relaxed);
  {
    std::lock_guard lock(metrics_mu_);
    s.io_stall_ms = io_stall_ms_;
  }
  s.cache_hit_rate =
      s.total_routed_experts > 0
          ? static_cast<float>(s.resident_hits) /
                static_cast<float>(s.total_routed_experts)
          : 0.0f;
  return s;
}

} // namespace linger::flash_moe
