#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace linger::flash_moe {

enum class IoBackendKind : std::uint8_t {
  BufferedPreadv = 0,
  ODirectPreadv = 1,
  IoUring = 2,
};

const char *io_backend_name(IoBackendKind kind);

// Page-aligned mmap-backed slab buffer that releases physical RSS/PSS pages
// immediately on release_pages() via madvise(MADV_DONTNEED) + munmap.
class AlignedMmapBuffer {
public:
  AlignedMmapBuffer() = default;
  ~AlignedMmapBuffer();

  AlignedMmapBuffer(const AlignedMmapBuffer &) = delete;
  AlignedMmapBuffer &operator=(const AlignedMmapBuffer &) = delete;
  AlignedMmapBuffer(AlignedMmapBuffer &&other) noexcept;
  AlignedMmapBuffer &operator=(AlignedMmapBuffer &&other) noexcept;

  bool allocate(std::size_t size_bytes, std::size_t alignment);
  void release_pages() noexcept;

  std::uint8_t *data() noexcept { return aligned_ptr_; }
  const std::uint8_t *data() const noexcept { return aligned_ptr_; }
  std::size_t size() const noexcept { return requested_size_; }
  std::size_t alignment() const noexcept { return alignment_; }
  std::size_t mapped_bytes() const noexcept { return map_len_; }
  bool valid() const noexcept { return aligned_ptr_ != nullptr; }

private:
  void *raw_ptr_ = nullptr;
  std::size_t map_len_ = 0;
  std::uint8_t *aligned_ptr_ = nullptr;
  std::size_t requested_size_ = 0;
  std::size_t alignment_ = 4096;
};

struct BlockIoConfig {
  std::size_t alignment = 16384;
  std::size_t worker_threads = 2;
  bool enable_o_direct = true;
  bool enable_io_uring_probe = true;
  bool adaptive_throttle = true;
};

struct IoUringProbeResult {
  bool supported = false;
  int probe_errno = 0;
};

struct BlockIoStats {
  IoBackendKind active_backend = IoBackendKind::BufferedPreadv;
  bool o_direct_active = false;
  bool io_uring_probed = false;
  bool io_uring_supported = false;
  int io_uring_errno = 0;
  std::uint64_t bytes_read = 0;
  std::uint64_t read_ops = 0;
  std::uint32_t throttle_level = 0;
  std::size_t max_prefetch_inflight = 4;
};

enum class IoPriority : std::uint8_t {
  Prefetch = 0,
  Demand = 1,
};

// Probes Linux /proc/meminfo MemAvailable (returns 0 if unavailable).
std::uint64_t probe_system_mem_available_mb();

// Raw syscall(__NR_io_uring_setup) capability probe (zero liburing dependency).
IoUringProbeResult probe_io_uring_support();

class BlockIoEngine {
public:
  explicit BlockIoEngine(const BlockIoConfig &cfg = {});
  ~BlockIoEngine();

  BlockIoEngine(const BlockIoEngine &) = delete;
  BlockIoEngine &operator=(const BlockIoEngine &) = delete;

  // Opens a shard file, attempting O_DIRECT when enabled and transparently
  // falling back to buffered preadv if unsupported by filesystem/platform.
  // Returns shard handle id >= 0 or -1 on error.
  int open_shard(const std::filesystem::path &path, std::string &error);
  // Stops accepting new I/O, cancels queued unstarted jobs, joins all worker
  // threads, and then closes all shard descriptors cleanly. Safe to call
  // repeatedly.
  void shutdown();
  void close_all();

  // Synchronous aligned scatter-gather read into dst (must be aligned for
  // O_DIRECT; transparently uses aligned bounce or buffered fd if unaligned).
  bool read_aligned(int shard_handle, std::uint64_t offset, void *dst,
                    std::size_t length, std::string &error);

  // RAII scope that prevents any new Prefetch submissions, cancels all queued
  // Prefetch jobs, and waits until all worker-executed AND caller-cancelled
  // prefetch completions have finished before allowing callers to proceed.
  // Demand I/O remains unaffected throughout the scope.
  class PrefetchQuiesceGuard {
  public:
    explicit PrefetchQuiesceGuard(BlockIoEngine &io);
    ~PrefetchQuiesceGuard();

    PrefetchQuiesceGuard(const PrefetchQuiesceGuard &) = delete;
    PrefetchQuiesceGuard &operator=(const PrefetchQuiesceGuard &) = delete;
    PrefetchQuiesceGuard(PrefetchQuiesceGuard &&other) noexcept;
    PrefetchQuiesceGuard &operator=(PrefetchQuiesceGuard &&other) noexcept;

  private:
    BlockIoEngine *io_ = nullptr;
  };

  // RAII scope acquired by prefetch producers BEFORE reserving a Loading slab
  // so an in-flight prefetch reservation cannot race past an active quiesce.
  class PrefetchSubmitToken {
  public:
    explicit PrefetchSubmitToken(BlockIoEngine &io);
    ~PrefetchSubmitToken();

    PrefetchSubmitToken(const PrefetchSubmitToken &) = delete;
    PrefetchSubmitToken &operator=(const PrefetchSubmitToken &) = delete;

    explicit operator bool() const noexcept { return active_; }

  private:
    BlockIoEngine *io_ = nullptr;
    bool active_ = false;
  };

  // Asynchronous prioritized read executed on the I/O worker pool.
  std::future<bool> read_async(int shard_handle, std::uint64_t offset,
                               void *dst, std::size_t length,
                               IoPriority priority,
                               std::function<void(bool)> completion = nullptr);

  // Acquires an RAII quiesce guard that keeps prefetches quiesced for the full
  // lifetime of the returned guard (e.g. across ElasticExpertCache::park_memory).
  PrefetchQuiesceGuard acquire_prefetch_quiesce() {
    return PrefetchQuiesceGuard(*this);
  }

  // Convenience one-shot cancel + drain of all queued and active prefetches.
  void cancel_and_drain_prefetches();

  // Adaptive throttling controls (0 = normal, 1 = moderate, 2 = high, 3 = critical).
  void set_pressure_level(std::uint32_t level);
  void refresh_system_pressure();
  std::size_t max_prefetch_inflight() const;
  bool allow_prefetch_enqueue() const;

  BlockIoStats stats() const;
  IoBackendKind active_backend() const;

private:
  struct ShardFd {
    int direct_fd = -1;
    int buffered_fd = -1;
    bool use_direct = false;
    std::filesystem::path path;
  };

  struct IoJob {
    IoPriority priority = IoPriority::Prefetch;
    std::uint64_t seq = 0;
    int shard_handle = -1;
    std::uint64_t offset = 0;
    void *dst = nullptr;
    std::size_t length = 0;
    std::shared_ptr<std::promise<bool>> promise;
    std::function<void(bool)> completion;

    bool operator<(const IoJob &other) const {
      if (priority != other.priority)
        return static_cast<int>(priority) < static_cast<int>(other.priority);
      return seq > other.seq;
    }
  };

  struct RawIoUring;

  void begin_prefetch_quiesce();
  void end_prefetch_quiesce() noexcept;
  bool try_begin_prefetch_submit();
  void end_prefetch_submit() noexcept;

  void worker_loop();
  bool read_via_preadv(int fd, std::uint64_t offset, void *dst,
                       std::size_t length, bool direct_mode,
                       std::string &error);
  bool read_via_io_uring(int fd, std::uint64_t offset, void *dst,
                         std::size_t length, std::string &error);

  BlockIoConfig cfg_{};
  mutable std::mutex fd_mu_;
  std::vector<ShardFd> shards_;

  std::unique_ptr<RawIoUring> uring_;
  mutable std::mutex uring_mu_;
  IoUringProbeResult uring_probe_{};
  std::atomic<bool> uring_enabled_{false};
  std::atomic<bool> any_direct_active_{false};

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::condition_variable prefetch_drained_cv_;
  std::priority_queue<IoJob> queue_;
  std::uint64_t next_seq_ = 1;
  bool stop_ = false;
  std::size_t active_prefetch_workers_ = 0;
  std::size_t active_prefetch_completions_ = 0;
  std::atomic<std::size_t> prefetch_quiesce_depth_{0};
  std::vector<std::thread> workers_;

  std::atomic<std::uint64_t> bytes_read_{0};
  std::atomic<std::uint64_t> read_ops_{0};
  std::atomic<std::uint32_t> pressure_level_{0};
  std::atomic<std::size_t> inflight_prefetches_{0};
};

} // namespace linger::flash_moe
