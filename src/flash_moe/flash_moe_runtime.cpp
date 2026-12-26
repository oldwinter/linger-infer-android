#include "flash_moe/flash_moe_runtime.h"

#include <optional>

namespace linger::flash_moe {

FlashMoeRuntime::~FlashMoeRuntime() { close(); }

bool FlashMoeRuntime::open(const std::filesystem::path &experts_dir,
                           const FlashMoeRuntimeConfig &cfg,
                           std::string &error) {
  close();
  if (!pack_.open(experts_dir, error, cfg.verify_payload_sha256)) {
    return false;
  }

  BlockIoConfig io_cfg{};
  io_cfg.alignment = pack_.manifest().alignment;
  io_cfg.worker_threads = 2;
  io_cfg.enable_o_direct = true;
  io_cfg.enable_io_uring_probe = cfg.enable_io_uring_probe;
  io_cfg.adaptive_throttle = cfg.adaptive_io_throttle;

  auto io = std::make_unique<BlockIoEngine>(io_cfg);
  std::vector<int> handles;
  handles.reserve(pack_.manifest().shards.size());
  for (const auto &shard : pack_.manifest().shards) {
    const int h = io->open_shard(shard.resolved_path, error);
    if (h < 0)
      return false;
    handles.push_back(h);
  }

  ElasticCacheConfig cache_cfg{};
  const std::uint32_t budget_mb =
      cfg.ram_budget_mb ? cfg.ram_budget_mb : 512u;
  cache_cfg.ram_budget_bytes =
      static_cast<std::uint64_t>(budget_mb) * 1024ull * 1024ull;
  cache_cfg.n_layers = pack_.manifest().n_layers;
  cache_cfg.page_alignment = pack_.manifest().alignment;

  auto cache = std::make_unique<ElasticExpertCache>(cache_cfg);
  LesConfig les_cfg{};
  les_cfg.enable_les_prefetch = cfg.enable_les_prefetch;
  les_cfg.lookahead_top_k = 4;

  auto scheduler = std::make_unique<LookaheadExpertScheduler>(
      pack_, *io, *cache, handles, les_cfg);

  io_ = std::move(io);
  cache_ = std::move(cache);
  scheduler_ = std::move(scheduler);
  shard_handles_ = std::move(handles);
  active_ = true;
  return true;
}

void FlashMoeRuntime::close() {
  active_ = false;
  // Drain and join all async I/O worker threads BEFORE destroying scheduler or
  // ElasticExpertCache so no in-flight completion can touch freed slabs/cache.
  if (io_) {
    io_->shutdown();
    io_.reset();
  }
  scheduler_.reset();
  cache_.reset();
  shard_handles_.clear();
}

ParkMemoryStats FlashMoeRuntime::park_memory(std::uint32_t target_free_mb) {
  if (!cache_)
    return ParkMemoryStats{};
  std::optional<BlockIoEngine::PrefetchQuiesceGuard> quiesce;
  if (io_) {
    quiesce.emplace(*io_);
  }
  return cache_->park_memory(target_free_mb);
}

ParkMemoryStats
FlashMoeRuntime::handle_android_trim(std::int32_t android_trim_level) {
  if (!cache_)
    return ParkMemoryStats{};
  std::optional<BlockIoEngine::PrefetchQuiesceGuard> quiesce;
  if (io_) {
    if (android_trim_level >= 15)
      io_->set_pressure_level(3);
    else if (android_trim_level >= 10)
      io_->set_pressure_level(2);
    else if (android_trim_level >= 5)
      io_->set_pressure_level(1);
    else
      io_->set_pressure_level(0);
    if (android_trim_level > 0) {
      quiesce.emplace(*io_);
    }
  }
  return cache_->handle_android_trim(android_trim_level);
}

std::uint32_t FlashMoeRuntime::resident_experts_mb() const {
  return cache_ ? cache_->resident_mb() : 0u;
}

LesMetricsSnapshot FlashMoeRuntime::les_metrics() const {
  return scheduler_ ? scheduler_->metrics() : LesMetricsSnapshot{};
}

BlockIoStats FlashMoeRuntime::io_stats() const {
  return io_ ? io_->stats() : BlockIoStats{};
}

std::string FlashMoeRuntime::backend_detail() const {
  if (!active_ || !io_)
    return {};
  return std::string("flash_moe:") + io_backend_name(io_->active_backend());
}

} // namespace linger::flash_moe
