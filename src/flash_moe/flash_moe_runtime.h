#pragma once

#include "flash_moe/block_io.h"
#include "flash_moe/elastic_cache.h"
#include "flash_moe/expert_pack.h"
#include "flash_moe/les_scheduler.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace linger::flash_moe {

struct FlashMoeRuntimeConfig {
  std::uint32_t ram_budget_mb = 512;
  bool enable_les_prefetch = true;
  bool enable_io_uring_probe = true;
  bool adaptive_io_throttle = true;
  bool verify_payload_sha256 = true;
};

class FlashMoeRuntime {
public:
  FlashMoeRuntime() = default;
  ~FlashMoeRuntime();

  FlashMoeRuntime(const FlashMoeRuntime &) = delete;
  FlashMoeRuntime &operator=(const FlashMoeRuntime &) = delete;

  // Opens and verifies an LFME pack directory. Returns false with error if the
  // directory has a corrupted manifest/shard; caller can decide whether to fall
  // back to standard GGUF loading when experts_dir is absent or empty.
  bool open(const std::filesystem::path &experts_dir,
            const FlashMoeRuntimeConfig &cfg, std::string &error);
  void close();

  bool is_active() const { return active_; }
  const LfmePackIndex &pack() const { return pack_; }
  BlockIoEngine *io() { return io_.get(); }
  ElasticExpertCache *cache() { return cache_.get(); }
  LookaheadExpertScheduler *scheduler() { return scheduler_.get(); }

  ParkMemoryStats park_memory(std::uint32_t target_free_mb);
  ParkMemoryStats handle_android_trim(std::int32_t android_trim_level);

  std::uint32_t resident_experts_mb() const;
  LesMetricsSnapshot les_metrics() const;
  BlockIoStats io_stats() const;
  std::string backend_detail() const;

private:
  bool active_ = false;
  LfmePackIndex pack_;
  std::unique_ptr<BlockIoEngine> io_;
  std::unique_ptr<ElasticExpertCache> cache_;
  std::unique_ptr<LookaheadExpertScheduler> scheduler_;
  std::vector<int> shard_handles_;
};

} // namespace linger::flash_moe
