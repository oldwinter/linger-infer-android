#include "flash_moe/elastic_cache.h"

#include <algorithm>
#include <chrono>

namespace linger::flash_moe {
namespace {

constexpr std::uint64_t kBytesPerMb = 1024ull * 1024ull;

std::uint32_t bytes_to_mb_ceil_if_nonzero(std::uint64_t bytes) {
  if (bytes == 0)
    return 0;
  return static_cast<std::uint32_t>((bytes + kBytesPerMb - 1) / kBytesPerMb);
}

void release_slabs_outside_lock(
    std::vector<std::shared_ptr<ExpertSlab>> &slabs) {
  for (auto &s : slabs) {
    if (s && !s->unmapped.exchange(true, std::memory_order_acq_rel)) {
      s->buffer.release_pages();
    }
  }
  slabs.clear();
}

} // namespace

PinGuard::PinGuard(ElasticExpertCache *cache, std::shared_ptr<ExpertSlab> slab)
    : cache_(cache), slab_(std::move(slab)) {
  if (slab_) {
    slab_->pin_count.fetch_add(1, std::memory_order_acq_rel);
  }
}

PinGuard::~PinGuard() { reset(); }

PinGuard::PinGuard(PinGuard &&other) noexcept
    : cache_(other.cache_), slab_(std::move(other.slab_)) {
  other.cache_ = nullptr;
}

PinGuard &PinGuard::operator=(PinGuard &&other) noexcept {
  if (this != &other) {
    reset();
    cache_ = other.cache_;
    slab_ = std::move(other.slab_);
    other.cache_ = nullptr;
  }
  return *this;
}

void PinGuard::reset() noexcept {
  if (!slab_)
    return;
  auto local_slab = std::move(slab_);
  ElasticExpertCache *local_cache = cache_;
  cache_ = nullptr;
  const std::uint32_t prev =
      local_slab->pin_count.fetch_sub(1, std::memory_order_seq_cst);
  if (prev == 1 && local_cache != nullptr &&
      local_slab->park_deferred.load(std::memory_order_seq_cst)) {
    local_cache->on_pin_released(local_slab);
  }
}

ElasticExpertCache::ElasticExpertCache(const ElasticCacheConfig &cfg)
    : cfg_(cfg) {
  if (cfg_.n_layers == 0)
    cfg_.n_layers = 1;
  if (cfg_.page_alignment != 4096 && cfg_.page_alignment != 16384)
    cfg_.page_alignment = 16384;
  if (cfg_.decay_interval_ticks == 0)
    cfg_.decay_interval_ticks = 256;
}

ElasticExpertCache::~ElasticExpertCache() {
  std::vector<std::shared_ptr<ExpertSlab>> to_release;
  {
    std::lock_guard lock(mu_);
    for (auto &[k, s] : slabs_) {
      to_release.push_back(std::move(s));
    }
    slabs_.clear();
    layer_bytes_.clear();
    resident_bytes_ = 0;
  }
  release_slabs_outside_lock(to_release);
}

void ElasticExpertCache::maybe_decay_frequencies_locked() {
  if (tick_ - last_decay_tick_ < cfg_.decay_interval_ticks)
    return;
  last_decay_tick_ = tick_;
  for (auto &[k, s] : slabs_) {
    s->decayed_freq *= 0.9;
    if (s->decayed_freq < 0.01)
      s->decayed_freq = 0.01;
  }
}

double ElasticExpertCache::eviction_score_locked(const ExpertSlab &slab) const {
  const double age =
      static_cast<double>(tick_ >= slab.last_access_tick
                              ? (tick_ - slab.last_access_tick)
                              : 0);
  const double recency = 1.0 / (1.0 + age * 0.05);
  return slab.decayed_freq * 0.65 + recency * 0.35;
}

void ElasticExpertCache::evict_to_budget_locked(
    std::uint64_t target_max_bytes,
    std::vector<std::shared_ptr<ExpertSlab>> &to_release) {
  if (resident_bytes_ <= target_max_bytes)
    return;

  struct Candidate {
    ExpertKey key;
    double score;
    std::shared_ptr<ExpertSlab> slab;
  };
  std::vector<Candidate> candidates;
  candidates.reserve(slabs_.size());
  for (const auto &[k, s] : slabs_) {
    if (s->pin_count.load(std::memory_order_acquire) == 0 &&
        s->state.load(std::memory_order_acquire) != SlabState::Loading) {
      candidates.push_back(Candidate{k, eviction_score_locked(*s), s});
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &a, const Candidate &b) {
              return a.score < b.score;
            });

  for (auto &c : candidates) {
    if (resident_bytes_ <= target_max_bytes)
      break;
    // Re-check pin_count under lock before erasing.
    if (c.slab->pin_count.load(std::memory_order_acquire) != 0)
      continue;
    auto it = slabs_.find(c.key);
    if (it == slabs_.end() || it->second.get() != c.slab.get())
      continue;
    const std::uint64_t sz = c.slab->aligned_bytes;
    resident_bytes_ = resident_bytes_ >= sz ? resident_bytes_ - sz : 0;
    auto &lb = layer_bytes_[c.key.layer_id];
    lb = lb >= sz ? lb - sz : 0;
    slabs_.erase(it);
    to_release.push_back(std::move(c.slab));
  }
}

PinGuard ElasticExpertCache::try_pin_ready(ExpertKey key) {
  std::lock_guard lock(mu_);
  auto it = slabs_.find(key);
  if (it == slabs_.end())
    return {};
  auto &slab = it->second;
  if (!slab->is_ready() || slab->unmapped.load(std::memory_order_acquire))
    return {};
  ++tick_;
  slab->last_access_tick = tick_;
  slab->decayed_freq += 1.0;
  maybe_decay_frequencies_locked();
  return PinGuard(this, slab);
}

AcquireSlabResult
ElasticExpertCache::acquire_or_reserve(ExpertKey key,
                                       std::uint64_t payload_bytes,
                                       std::uint64_t aligned_bytes) {
  AcquireSlabResult res{};
  std::vector<std::shared_ptr<ExpertSlab>> to_release;
  std::shared_ptr<ExpertSlab> new_slab;

  {
    std::lock_guard lock(mu_);
    ++tick_;
    maybe_decay_frequencies_locked();

    auto it = slabs_.find(key);
    if (it != slabs_.end()) {
      auto &existing = it->second;
      if (!existing->unmapped.load(std::memory_order_acquire)) {
        const SlabState st = existing->state.load(std::memory_order_acquire);
        if (st == SlabState::Ready) {
          existing->last_access_tick = tick_;
          existing->decayed_freq += 1.0;
          res.pin = PinGuard(this, existing);
          res.cache_hit = true;
          return res;
        }
        if (st == SlabState::Loading) {
          existing->last_access_tick = tick_;
          res.pin = PinGuard(this, existing);
          res.in_flight = true;
          return res;
        }
      }
      // Failed or unmapped stale entry: drop it before creating a fresh slab.
      const std::uint64_t old_sz = existing->aligned_bytes;
      resident_bytes_ = resident_bytes_ >= old_sz ? resident_bytes_ - old_sz : 0;
      auto &lb = layer_bytes_[key.layer_id];
      lb = lb >= old_sz ? lb - old_sz : 0;
      to_release.push_back(existing);
      slabs_.erase(it);
    }

    // Evict cold unpinned slabs first so adding this slab respects RAM budget.
    if (cfg_.ram_budget_bytes > 0) {
      const std::uint64_t target =
          cfg_.ram_budget_bytes > aligned_bytes
              ? (cfg_.ram_budget_bytes - aligned_bytes)
              : 0;
      evict_to_budget_locked(target, to_release);
    }

    new_slab = std::make_shared<ExpertSlab>();
    new_slab->key = key;
    new_slab->payload_bytes = payload_bytes;
    new_slab->aligned_bytes = aligned_bytes;
    new_slab->last_access_tick = tick_;
    new_slab->decayed_freq = 1.0;
    new_slab->state.store(SlabState::Loading, std::memory_order_release);

    slabs_.emplace(key, new_slab);
    resident_bytes_ += aligned_bytes;
    layer_bytes_[key.layer_id] += aligned_bytes;
    res.pin = PinGuard(this, new_slab);
    res.needs_load = true;
  }

  // Release evicted slabs outside the lock so munmap/madvise never stalls other
  // threads.
  release_slabs_outside_lock(to_release);

  // Allocate aligned mmap backing pages outside the lock.
  if (!new_slab->buffer.allocate(static_cast<std::size_t>(aligned_bytes),
                                 cfg_.page_alignment)) {
    abort_load(new_slab);
    res.pin.reset();
    res.needs_load = false;
  }
  return res;
}

void ElasticExpertCache::abort_load(const std::shared_ptr<ExpertSlab> &slab) {
  if (!slab)
    return;
  slab->mark_failed();
  std::vector<std::shared_ptr<ExpertSlab>> to_release;
  {
    std::lock_guard lock(mu_);
    auto it = slabs_.find(slab->key);
    if (it != slabs_.end() && it->second.get() == slab.get()) {
      const std::uint64_t sz = slab->aligned_bytes;
      resident_bytes_ = resident_bytes_ >= sz ? resident_bytes_ - sz : 0;
      auto &lb = layer_bytes_[slab->key.layer_id];
      lb = lb >= sz ? lb - sz : 0;
      slabs_.erase(it);
      if (slab->pin_count.load(std::memory_order_acquire) == 0) {
        to_release.push_back(slab);
      } else {
        slab->park_deferred.store(true, std::memory_order_release);
      }
    }
  }
  release_slabs_outside_lock(to_release);
}

void ElasticExpertCache::on_pin_released(
    const std::shared_ptr<ExpertSlab> &slab) {
  if (!slab)
    return;
  bool should_unmap = false;
  {
    std::lock_guard lock(mu_);
    if (slab->pin_count.load(std::memory_order_acquire) != 0)
      return;
    auto it = slabs_.find(slab->key);
    if (it != slabs_.end() && it->second.get() == slab.get()) {
      const std::uint64_t sz = slab->aligned_bytes;
      resident_bytes_ = resident_bytes_ >= sz ? resident_bytes_ - sz : 0;
      auto &lb = layer_bytes_[slab->key.layer_id];
      lb = lb >= sz ? lb - sz : 0;
      slabs_.erase(it);
      should_unmap = true;
    } else if (slab->park_deferred.load(std::memory_order_acquire)) {
      should_unmap = true;
    }
  }
  if (should_unmap &&
      !slab->unmapped.exchange(true, std::memory_order_acq_rel)) {
    slab->buffer.release_pages();
  }
}

ParkMemoryStats ElasticExpertCache::park_memory(std::uint32_t target_free_mb) {
  const auto started = std::chrono::steady_clock::now();
  ParkMemoryStats stats{};
  std::vector<std::shared_ptr<ExpertSlab>> to_release;

  {
    std::lock_guard lock(mu_);
    const std::uint64_t target_free_bytes =
        target_free_mb == 0
            ? resident_bytes_
            : static_cast<std::uint64_t>(target_free_mb) * kBytesPerMb;

    struct Candidate {
      ExpertKey key;
      double score;
      std::shared_ptr<ExpertSlab> slab;
    };
    std::vector<Candidate> unpinned;
    std::vector<std::shared_ptr<ExpertSlab>> pinned;
    unpinned.reserve(slabs_.size());

    for (const auto &[k, s] : slabs_) {
      if (s->pin_count.load(std::memory_order_seq_cst) == 0 &&
          s->state.load(std::memory_order_acquire) != SlabState::Loading) {
        unpinned.push_back(Candidate{k, eviction_score_locked(*s), s});
      } else {
        pinned.push_back(s);
      }
    }

    // Evict coldest unpinned slabs first.
    std::sort(unpinned.begin(), unpinned.end(),
              [](const Candidate &a, const Candidate &b) {
                return a.score < b.score;
              });

    std::uint64_t freed = 0;
    for (auto &c : unpinned) {
      if (target_free_bytes > 0 && freed >= target_free_bytes)
        break;
      if (c.slab->pin_count.load(std::memory_order_seq_cst) != 0)
        continue;
      auto it = slabs_.find(c.key);
      if (it == slabs_.end() || it->second.get() != c.slab.get())
        continue;
      const std::uint64_t sz = c.slab->aligned_bytes;
      resident_bytes_ = resident_bytes_ >= sz ? resident_bytes_ - sz : 0;
      auto &lb = layer_bytes_[c.key.layer_id];
      lb = lb >= sz ? lb - sz : 0;
      freed += sz;
      ++stats.evicted_slabs;
      slabs_.erase(it);
      to_release.push_back(std::move(c.slab));
    }

    // If still short of target_free_bytes, mark active pinned slabs for
    // immediate post-step reclamation. Using seq_cst store + immediate re-check
    // of pin_count closes the Dekker race with PinGuard::reset().
    if (freed < target_free_bytes) {
      for (auto &s : pinned) {
        if (target_free_bytes > 0 && freed >= target_free_bytes)
          break;
        s->park_deferred.store(true, std::memory_order_seq_cst);
        if (s->pin_count.load(std::memory_order_seq_cst) == 0 &&
            s->state.load(std::memory_order_acquire) != SlabState::Loading) {
          auto it = slabs_.find(s->key);
          if (it != slabs_.end() && it->second.get() == s.get()) {
            const std::uint64_t sz = s->aligned_bytes;
            resident_bytes_ = resident_bytes_ >= sz ? resident_bytes_ - sz : 0;
            auto &lb = layer_bytes_[s->key.layer_id];
            lb = lb >= sz ? lb - sz : 0;
            freed += sz;
            ++stats.evicted_slabs;
            slabs_.erase(it);
            to_release.push_back(s);
          }
          continue;
        }
        ++stats.deferred_pinned_slabs;
      }
    }

    stats.freed_bytes = freed;
    stats.remaining_resident_bytes = resident_bytes_;
  }

  // Drop physical RSS/PSS outside lock via madvise(MADV_DONTNEED) + munmap.
  release_slabs_outside_lock(to_release);

  const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now() - started);
  stats.elapsed_ms = static_cast<std::uint64_t>(elapsed.count());
  stats.freed_mb = bytes_to_mb_ceil_if_nonzero(stats.freed_bytes);
  stats.remaining_resident_mb =
      bytes_to_mb_ceil_if_nonzero(stats.remaining_resident_bytes);
  return stats;
}

ParkMemoryStats
ElasticExpertCache::handle_android_trim(std::int32_t android_trim_level) {
  const std::uint64_t current_bytes = resident_bytes();
  if (current_bytes == 0 || android_trim_level <= 0)
    return ParkMemoryStats{};

  // Android ComponentCallbacks2 levels:
  // TRIM_MEMORY_RUNNING_MODERATE = 5  -> reclaim 25%
  // TRIM_MEMORY_RUNNING_LOW      = 10 -> reclaim 50%
  // TRIM_MEMORY_RUNNING_CRITICAL = 15 / UI_HIDDEN = 20 / COMPLETE = 80 -> 100%
  std::uint64_t target_bytes = current_bytes;
  if (android_trim_level < 10) {
    target_bytes = (current_bytes + 3) / 4;
  } else if (android_trim_level < 15) {
    target_bytes = (current_bytes + 1) / 2;
  } else {
    // 0 means reclaim up to 100% of all unpinned slabs.
    return park_memory(0);
  }
  const std::uint32_t target_mb =
      std::max<std::uint32_t>(1, bytes_to_mb_ceil_if_nonzero(target_bytes));
  return park_memory(target_mb);
}

std::uint64_t ElasticExpertCache::resident_bytes() const {
  std::lock_guard lock(mu_);
  return resident_bytes_;
}

std::uint32_t ElasticExpertCache::resident_mb() const {
  return bytes_to_mb_ceil_if_nonzero(resident_bytes());
}

std::size_t ElasticExpertCache::resident_slab_count() const {
  std::lock_guard lock(mu_);
  return slabs_.size();
}

} // namespace linger::flash_moe
