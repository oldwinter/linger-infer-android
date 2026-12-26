#pragma once

#include "flash_moe/block_io.h"
#include "flash_moe/elastic_cache.h"
#include "flash_moe/expert_pack.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace linger::flash_moe {

struct LesMetricsSnapshot {
  std::uint64_t total_routed_experts = 0;
  std::uint64_t resident_hits = 0;
  std::uint64_t prefetch_enqueued = 0;
  std::uint64_t prefetch_coalesced = 0;
  std::uint64_t demand_misses = 0;
  double io_stall_ms = 0.0;
  float cache_hit_rate = 0.0f;
};

struct LesConfig {
  bool enable_les_prefetch = true;
  std::uint32_t lookahead_top_k = 4;
  float router_hint_weight = 0.7f;
};

// Strictly lossless Cross-Layer Lookahead Expert Scheduler (LES).
// Predicts layer L+1 Top-K experts while layer L runs, issues non-blocking
// async prefetches, overlaps S_hit compute with S_miss flash reads (coalescing
// any in-flight prefetch without duplicate I/O), and accumulates per-expert
// outputs in canonical router index order for bit-identical IEEE-754 parity.
class LookaheadExpertScheduler {
public:
  using ExpertComputeFn = std::function<void(
      std::uint32_t layer_id, std::uint32_t expert_id, const std::uint8_t *data,
      std::size_t payload_bytes, std::vector<float> &expert_out)>;

  LookaheadExpertScheduler(const LfmePackIndex &pack, BlockIoEngine &io,
                           ElasticExpertCache &cache,
                           const std::vector<int> &shard_handles,
                           const LesConfig &cfg = {});

  // Predicts Top-K experts for layer (layer_L + 1) using learned co-activation
  // transitions combined with optional router hint logits.
  std::vector<std::uint32_t>
  predict_next_layer(std::uint32_t layer_L,
                     const std::vector<std::uint32_t> &active_experts_L,
                     std::uint32_t top_k,
                     const std::vector<float> *router_hint_logits = nullptr) const;

  // Enqueues non-blocking async prefetches for predicted experts of next_layer.
  std::size_t prefetch_layer(std::uint32_t next_layer,
                             const std::vector<std::uint32_t> &predicted);

  // Cancels queued prefetches and drains any in-flight prefetch reads so
  // subsequent park_memory calls can synchronously reclaim all prefetch slabs.
  void cancel_and_drain_prefetches();

  // Strictly lossless MoE layer execution:
  // 1. Partitions routed_experts into S_hit (resident) and S_miss (in-flight or cold).
  // 2. Starts missing flash reads immediately (coalescing in-flight prefetches).
  // 3. Computes S_hit FIRST overlapped with S_miss I/O.
  // 4. Waits only for S_miss (tracking exact io_stall_ms), computes all S_miss.
  // 5. Reduces expert outputs in canonical routed_experts order so floating-point
  //    results match full-resident execution bit-for-bit.
  // 6. Updates co-activation transitions and triggers L+1 LES prefetch.
  bool execute_layer_lossless(
      std::uint32_t layer_L, const std::vector<std::uint32_t> &routed_experts,
      const std::vector<float> &routing_weights, std::size_t output_dim,
      const ExpertComputeFn &compute_fn, std::vector<float> &output,
      const std::vector<float> *next_layer_router_hint = nullptr,
      std::string *error = nullptr);

  void reset_metrics();
  LesMetricsSnapshot metrics() const;

private:
  void record_transition(std::uint32_t prev_layer,
                         const std::vector<std::uint32_t> &prev_experts,
                         const std::vector<std::uint32_t> &curr_experts);

  const LfmePackIndex &pack_;
  BlockIoEngine &io_;
  ElasticExpertCache &cache_;
  std::vector<int> shard_handles_;
  LesConfig cfg_{};

  mutable std::mutex predictor_mu_;
  // transition_counts_[layer_L][expert_L][expert_L_plus_1] = count
  std::vector<std::unordered_map<std::uint32_t,
                                 std::unordered_map<std::uint32_t, std::uint32_t>>>
      transition_counts_;
  std::uint32_t last_layer_ = UINT32_MAX;
  std::vector<std::uint32_t> last_experts_;

  std::atomic<std::uint64_t> total_routed_{0};
  std::atomic<std::uint64_t> resident_hits_{0};
  std::atomic<std::uint64_t> prefetch_enqueued_{0};
  std::atomic<std::uint64_t> prefetch_coalesced_{0};
  std::atomic<std::uint64_t> demand_misses_{0};
  mutable std::mutex metrics_mu_;
  double io_stall_ms_ = 0.0;
};

} // namespace linger::flash_moe
