#pragma once

#include "flash_moe/block_io.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace linger::flash_moe {

struct ExpertKey {
  std::uint32_t layer_id = 0;
  std::uint32_t expert_id = 0;

  bool operator==(const ExpertKey &other) const noexcept {
    return layer_id == other.layer_id && expert_id == other.expert_id;
  }
};

struct ExpertKeyHash {
  std::size_t operator()(const ExpertKey &k) const noexcept {
    return static_cast<std::size_t>(
        (static_cast<std::uint64_t>(k.layer_id) << 32) ^ k.expert_id);
  }
};

enum class SlabState : std::uint8_t {
  Loading = 0,
  Ready = 1,
  Failed = 2,
};

struct ExpertSlab {
  ExpertKey key{};
  AlignedMmapBuffer buffer;
  std::uint64_t payload_bytes = 0;
  std::uint64_t aligned_bytes = 0;

  std::atomic<std::uint32_t> pin_count{0};
  std::atomic<bool> park_deferred{false};
  std::atomic<bool> unmapped{false};

  std::mutex ready_mu;
  std::condition_variable ready_cv;
  std::atomic<SlabState> state{SlabState::Loading};

  // Protected by ElasticExpertCache::mu_
  std::uint64_t last_access_tick = 0;
  double decayed_freq = 1.0;

  bool wait_until_ready() {
    if (state.load(std::memory_order_acquire) != SlabState::Loading) {
      return state.load(std::memory_order_acquire) == SlabState::Ready;
    }
    std::unique_lock lock(ready_mu);
    ready_cv.wait(lock, [&] {
      return state.load(std::memory_order_acquire) != SlabState::Loading;
    });
    return state.load(std::memory_order_acquire) == SlabState::Ready;
  }

  void mark_ready() {
    {
      std::lock_guard lock(ready_mu);
      state.store(SlabState::Ready, std::memory_order_release);
    }
    ready_cv.notify_all();
  }

  void mark_failed() {
    {
      std::lock_guard lock(ready_mu);
      state.store(SlabState::Failed, std::memory_order_release);
    }
    ready_cv.notify_all();
  }

  bool is_ready() const noexcept {
    return state.load(std::memory_order_acquire) == SlabState::Ready;
  }
};

class ElasticExpertCache;

class PinGuard {
public:
  PinGuard() = default;
  PinGuard(ElasticExpertCache *cache, std::shared_ptr<ExpertSlab> slab);
  ~PinGuard();

  PinGuard(const PinGuard &) = delete;
  PinGuard &operator=(const PinGuard &) = delete;
  PinGuard(PinGuard &&other) noexcept;
  PinGuard &operator=(PinGuard &&other) noexcept;

  explicit operator bool() const noexcept { return slab_ != nullptr; }
  ExpertSlab *get() const noexcept { return slab_.get(); }
  ExpertSlab *operator->() const noexcept { return slab_.get(); }
  PinGuard clone() const { return slab_ ? PinGuard(cache_, slab_) : PinGuard(); }
  void reset() noexcept;

private:
  ElasticExpertCache *cache_ = nullptr;
  std::shared_ptr<ExpertSlab> slab_;
};

struct AcquireSlabResult {
  PinGuard pin;
  bool cache_hit = false;     // Already resident and Ready
  bool in_flight = false;     // Already Loading (coalesce with existing I/O!)
  bool needs_load = false;    // Caller owns populating slab->buffer then marking Ready/Failed
};

struct ParkMemoryStats {
  std::uint32_t freed_mb = 0;
  std::uint64_t freed_bytes = 0;
  std::uint32_t remaining_resident_mb = 0;
  std::uint64_t remaining_resident_bytes = 0;
  std::uint64_t elapsed_ms = 0;
  std::uint32_t evicted_slabs = 0;
  std::uint32_t deferred_pinned_slabs = 0;
};

struct ElasticCacheConfig {
  std::uint64_t ram_budget_bytes = 512ull * 1024ull * 1024ull;
  std::uint32_t n_layers = 1;
  std::size_t page_alignment = 16384;
  std::uint64_t decay_interval_ticks = 256;
};

class ElasticExpertCache {
public:
  explicit ElasticExpertCache(const ElasticCacheConfig &cfg = {});
  ~ElasticExpertCache();

  ElasticExpertCache(const ElasticExpertCache &) = delete;
  ElasticExpertCache &operator=(const ElasticExpertCache &) = delete;

  // Looks up or reserves an expert slab under pin protection.
  // Never performs disk I/O under mutex.
  AcquireSlabResult acquire_or_reserve(ExpertKey key,
                                       std::uint64_t payload_bytes,
                                       std::uint64_t aligned_bytes);

  // Non-blocking lookup that only succeeds if already resident and Ready.
  PinGuard try_pin_ready(ExpertKey key);

  // Removes a slab whose I/O load failed before reaching Ready.
  void abort_load(const std::shared_ptr<ExpertSlab> &slab);

  // Millisecond LMK self-protection: drops unpinned cold slabs immediately
  // (madvise MADV_DONTNEED + munmap) until target_free_mb is met (or all
  // unpinned slabs are freed when target_free_mb == 0). Active pinned slabs are
  // marked park_deferred so they reclaim immediately upon PinGuard release.
  ParkMemoryStats park_memory(std::uint32_t target_free_mb);

  // Maps Android ComponentCallbacks2 trim levels (5/10/15/20/40/60/80) onto
  // proportional expert slab parking.
  ParkMemoryStats handle_android_trim(std::int32_t android_trim_level);

  std::uint64_t resident_bytes() const;
  std::uint32_t resident_mb() const;
  std::uint64_t budget_bytes() const { return cfg_.ram_budget_bytes; }
  std::size_t resident_slab_count() const;

private:
  friend class PinGuard;
  void on_pin_released(const std::shared_ptr<ExpertSlab> &slab);
  void evict_to_budget_locked(
      std::uint64_t target_max_bytes,
      std::vector<std::shared_ptr<ExpertSlab>> &to_release);
  double eviction_score_locked(const ExpertSlab &slab) const;
  void maybe_decay_frequencies_locked();

  ElasticCacheConfig cfg_{};
  mutable std::mutex mu_;
  std::unordered_map<ExpertKey, std::shared_ptr<ExpertSlab>, ExpertKeyHash>
      slabs_;
  std::unordered_map<std::uint32_t, std::uint64_t> layer_bytes_;
  std::uint64_t resident_bytes_ = 0;
  std::uint64_t tick_ = 0;
  std::uint64_t last_decay_tick_ = 0;
};

} // namespace linger::flash_moe
