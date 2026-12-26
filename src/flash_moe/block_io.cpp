#include "flash_moe/block_io.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/syscall.h>
#endif

namespace linger::flash_moe {
namespace {

std::size_t os_page_size() {
  const long sz = ::sysconf(_SC_PAGESIZE);
  return sz > 0 ? static_cast<std::size_t>(sz) : 4096u;
}

std::size_t round_up(std::size_t v, std::size_t align) {
  const std::size_t rem = v % align;
  return rem == 0 ? v : v + (align - rem);
}

bool is_aligned_ptr(const void *ptr, std::size_t align) {
  return (reinterpret_cast<std::uintptr_t>(ptr) % align) == 0;
}

#if defined(__linux__) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
// Minimal Linux kernel ABI definitions for io_uring (kernel >= 5.1, zero
// external liburing dependency).
constexpr std::uint64_t kIoUringOffSqRing = 0ull;
constexpr std::uint64_t kIoUringOffCqRing = 0x8000000ull;
constexpr std::uint64_t kIoUringOffSqes = 0x10000000ull;
constexpr std::uint32_t kIoUringFeatSingleMmap = 1u << 0;
constexpr std::uint32_t kIoUringEnterGetEvents = 1u << 0;
constexpr std::uint8_t kIoUringOpReadv = 1u;

struct LingerIoSqringOffsets {
  std::uint32_t head;
  std::uint32_t tail;
  std::uint32_t ring_mask;
  std::uint32_t ring_entries;
  std::uint32_t flags;
  std::uint32_t dropped;
  std::uint32_t array;
  std::uint32_t resv1;
  std::uint64_t user_addr;
};

struct LingerIoCqringOffsets {
  std::uint32_t head;
  std::uint32_t tail;
  std::uint32_t ring_mask;
  std::uint32_t ring_entries;
  std::uint32_t overflow;
  std::uint32_t cqes;
  std::uint32_t flags;
  std::uint32_t resv1;
  std::uint64_t user_addr;
};

struct LingerIoUringParams {
  std::uint32_t sq_entries;
  std::uint32_t cq_entries;
  std::uint32_t flags;
  std::uint32_t sq_thread_cpu;
  std::uint32_t sq_thread_idle;
  std::uint32_t features;
  std::uint32_t wq_fd;
  std::uint32_t resv[3];
  LingerIoSqringOffsets sq_off;
  LingerIoCqringOffsets cq_off;
};

struct LingerIoUringSqe {
  std::uint8_t opcode;
  std::uint8_t flags;
  std::uint16_t ioprio;
  std::int32_t fd;
  std::uint64_t off;
  std::uint64_t addr;
  std::uint32_t len;
  std::uint32_t rw_flags;
  std::uint64_t user_data;
  std::uint8_t pad[24];
};

struct LingerIoUringCqe {
  std::uint64_t user_data;
  std::int32_t res;
  std::uint32_t flags;
};

static_assert(sizeof(LingerIoUringParams) == 120,
              "io_uring_params ABI size mismatch");
static_assert(sizeof(LingerIoUringSqe) == 64, "io_uring_sqe ABI size mismatch");
static_assert(sizeof(LingerIoUringCqe) == 16, "io_uring_cqe ABI size mismatch");
#endif

} // namespace

const char *io_backend_name(IoBackendKind kind) {
  switch (kind) {
  case IoBackendKind::IoUring:
    return "io_uring";
  case IoBackendKind::ODirectPreadv:
    return "o_direct_preadv";
  case IoBackendKind::BufferedPreadv:
  default:
    return "buffered_preadv";
  }
}

AlignedMmapBuffer::~AlignedMmapBuffer() { release_pages(); }

AlignedMmapBuffer::AlignedMmapBuffer(AlignedMmapBuffer &&other) noexcept
    : raw_ptr_(other.raw_ptr_), map_len_(other.map_len_),
      aligned_ptr_(other.aligned_ptr_), requested_size_(other.requested_size_),
      alignment_(other.alignment_) {
  other.raw_ptr_ = nullptr;
  other.map_len_ = 0;
  other.aligned_ptr_ = nullptr;
  other.requested_size_ = 0;
}

AlignedMmapBuffer &
AlignedMmapBuffer::operator=(AlignedMmapBuffer &&other) noexcept {
  if (this != &other) {
    release_pages();
    raw_ptr_ = other.raw_ptr_;
    map_len_ = other.map_len_;
    aligned_ptr_ = other.aligned_ptr_;
    requested_size_ = other.requested_size_;
    alignment_ = other.alignment_;
    other.raw_ptr_ = nullptr;
    other.map_len_ = 0;
    other.aligned_ptr_ = nullptr;
    other.requested_size_ = 0;
  }
  return *this;
}

bool AlignedMmapBuffer::allocate(std::size_t size_bytes,
                                 std::size_t alignment) {
  release_pages();
  if (size_bytes == 0)
    return false;
  const std::size_t page_sz = os_page_size();
  alignment_ = std::max<std::size_t>(alignment ? alignment : page_sz, page_sz);
  const std::size_t aligned_req = round_up(size_bytes, page_sz);
  const std::size_t extra = alignment_ > page_sz ? alignment_ : 0;
  const std::size_t total = aligned_req + extra;

  void *mem = ::mmap(nullptr, total, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED)
    return false;

  const auto addr = reinterpret_cast<std::uintptr_t>(mem);
  const auto aligned_addr =
      extra ? ((addr + alignment_ - 1) & ~(alignment_ - 1)) : addr;

  raw_ptr_ = mem;
  map_len_ = total;
  aligned_ptr_ = reinterpret_cast<std::uint8_t *>(aligned_addr);
  requested_size_ = size_bytes;
  return true;
}

void AlignedMmapBuffer::release_pages() noexcept {
  if (raw_ptr_ != nullptr && map_len_ > 0) {
#if defined(MADV_DONTNEED)
    ::madvise(raw_ptr_, map_len_, MADV_DONTNEED);
#endif
    ::munmap(raw_ptr_, map_len_);
  }
  raw_ptr_ = nullptr;
  map_len_ = 0;
  aligned_ptr_ = nullptr;
  requested_size_ = 0;
}

std::uint64_t probe_system_mem_available_mb() {
  std::ifstream input("/proc/meminfo");
  if (!input)
    return 0;
  std::string line;
  while (std::getline(input, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      std::uint64_t kb = 0;
      if (iss >> kb) {
        return kb / 1024ull;
      }
    }
  }
  return 0;
}

IoUringProbeResult probe_io_uring_support() {
  IoUringProbeResult result{};
#if defined(__linux__) && defined(__NR_io_uring_setup)
  LingerIoUringParams params{};
  const long fd = ::syscall(__NR_io_uring_setup, 8u, &params);
  if (fd >= 0) {
    ::close(static_cast<int>(fd));
    result.supported = true;
    result.probe_errno = 0;
  } else {
    result.supported = false;
    result.probe_errno = errno;
  }
#else
  result.supported = false;
  result.probe_errno = ENOSYS;
#endif
  return result;
}

struct BlockIoEngine::RawIoUring {
#if defined(__linux__) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
  int ring_fd = -1;
  void *sq_ring = MAP_FAILED;
  std::size_t sq_ring_sz = 0;
  void *cq_ring = MAP_FAILED;
  std::size_t cq_ring_sz = 0;
  bool single_mmap = false;
  LingerIoUringSqe *sqes = nullptr;
  std::size_t sqes_sz = 0;

  std::uint32_t *sq_tail = nullptr;
  std::uint32_t *sq_mask = nullptr;
  std::uint32_t *sq_array = nullptr;
  std::uint32_t *cq_head = nullptr;
  std::uint32_t *cq_tail = nullptr;
  std::uint32_t *cq_mask = nullptr;
  LingerIoUringCqe *cqes = nullptr;
  std::uint64_t next_tag = 1;

  bool init(int &out_errno) {
    LingerIoUringParams params{};
    const long fd = ::syscall(__NR_io_uring_setup, 16u, &params);
    if (fd < 0) {
      out_errno = errno;
      return false;
    }
    ring_fd = static_cast<int>(fd);
    sq_ring_sz = params.sq_off.array + params.sq_entries * sizeof(std::uint32_t);
    cq_ring_sz =
        params.cq_off.cqes + params.cq_entries * sizeof(LingerIoUringCqe);
    single_mmap = (params.features & kIoUringFeatSingleMmap) != 0;
    if (single_mmap) {
      if (cq_ring_sz > sq_ring_sz)
        sq_ring_sz = cq_ring_sz;
      cq_ring_sz = sq_ring_sz;
    }
    sq_ring = ::mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE,
                     MAP_SHARED | MAP_POPULATE, ring_fd, kIoUringOffSqRing);
    if (sq_ring == MAP_FAILED) {
      out_errno = errno;
      destroy();
      return false;
    }
    if (single_mmap) {
      cq_ring = sq_ring;
    } else {
      cq_ring = ::mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE,
                       MAP_SHARED | MAP_POPULATE, ring_fd, kIoUringOffCqRing);
      if (cq_ring == MAP_FAILED) {
        out_errno = errno;
        destroy();
        return false;
      }
    }
    sqes_sz = params.sq_entries * sizeof(LingerIoUringSqe);
    void *sqe_mem = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_POPULATE, ring_fd, kIoUringOffSqes);
    if (sqe_mem == MAP_FAILED) {
      out_errno = errno;
      destroy();
      return false;
    }
    sqes = static_cast<LingerIoUringSqe *>(sqe_mem);

    auto *sq_base = static_cast<std::uint8_t *>(sq_ring);
    auto *cq_base = static_cast<std::uint8_t *>(cq_ring);
    sq_tail = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.tail);
    sq_mask =
        reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.ring_mask);
    sq_array = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.array);
    cq_head = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.head);
    cq_tail = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.tail);
    cq_mask =
        reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.ring_mask);
    cqes = reinterpret_cast<LingerIoUringCqe *>(cq_base + params.cq_off.cqes);
    out_errno = 0;
    return true;
  }

  void destroy() {
    if (sqes != nullptr) {
      ::munmap(sqes, sqes_sz);
      sqes = nullptr;
    }
    if (!single_mmap && cq_ring != MAP_FAILED && cq_ring != nullptr) {
      ::munmap(cq_ring, cq_ring_sz);
    }
    if (sq_ring != MAP_FAILED && sq_ring != nullptr) {
      ::munmap(sq_ring, sq_ring_sz);
    }
    sq_ring = MAP_FAILED;
    cq_ring = MAP_FAILED;
    if (ring_fd >= 0) {
      ::close(ring_fd);
      ring_fd = -1;
    }
  }

  ~RawIoUring() { destroy(); }

  int submit_readv_once(int fd, std::uint64_t offset, struct iovec *iov,
                        int iovcnt, std::int32_t &out_res) {
    const std::uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
    const std::uint32_t idx = tail & *sq_mask;
    LingerIoUringSqe &sqe = sqes[idx];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = kIoUringOpReadv;
    sqe.fd = fd;
    sqe.off = offset;
    sqe.addr = reinterpret_cast<std::uintptr_t>(iov);
    sqe.len = static_cast<std::uint32_t>(iovcnt);
    sqe.user_data = next_tag++;
    sq_array[idx] = idx;
    __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);

    long entered = -1;
    do {
      entered = ::syscall(__NR_io_uring_enter, ring_fd, 1u, 1u,
                          kIoUringEnterGetEvents, nullptr, 0);
    } while (entered < 0 && errno == EINTR);
    if (entered < 0)
      return -errno;

    const std::uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
    const std::uint32_t ctail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
    if (head == ctail)
      return -EAGAIN;
    const LingerIoUringCqe cqe = cqes[head & *cq_mask];
    __atomic_store_n(cq_head, head + 1, __ATOMIC_RELEASE);
    out_res = cqe.res;
    return 0;
  }
#endif
};

BlockIoEngine::BlockIoEngine(const BlockIoConfig &cfg) : cfg_(cfg) {
  if (cfg_.alignment != 4096 && cfg_.alignment != 16384)
    cfg_.alignment = 16384;
  if (cfg_.enable_io_uring_probe) {
    uring_probe_ = probe_io_uring_support();
    if (uring_probe_.supported) {
#if defined(__linux__) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
      auto ring = std::make_unique<RawIoUring>();
      int init_err = 0;
      if (ring->init(init_err)) {
        uring_ = std::move(ring);
        uring_enabled_.store(true);
      } else {
        uring_probe_.supported = false;
        uring_probe_.probe_errno = init_err;
      }
#endif
    }
  }
  const std::size_t n_workers = std::max<std::size_t>(1, cfg_.worker_threads);
  workers_.reserve(n_workers);
  for (std::size_t i = 0; i < n_workers; ++i) {
    workers_.emplace_back(&BlockIoEngine::worker_loop, this);
  }
}

BlockIoEngine::~BlockIoEngine() { shutdown(); }

void BlockIoEngine::shutdown() {
  std::vector<IoJob> cancelled;
  std::size_t cancelled_prefetches = 0;
  {
    std::lock_guard lock(queue_mu_);
    stop_ = true;
    while (!queue_.empty()) {
      IoJob job = std::move(const_cast<IoJob &>(queue_.top()));
      queue_.pop();
      if (job.priority == IoPriority::Prefetch) {
        ++cancelled_prefetches;
      }
      cancelled.push_back(std::move(job));
    }
    active_prefetch_completions_ += cancelled_prefetches;
  }
  queue_cv_.notify_all();

  for (auto &job : cancelled) {
    if (job.completion)
      job.completion(false);
    if (job.promise)
      job.promise->set_value(false);
    if (job.priority == IoPriority::Prefetch) {
      inflight_prefetches_.fetch_sub(1, std::memory_order_acq_rel);
    }
  }

  if (cancelled_prefetches > 0) {
    std::lock_guard lock(queue_mu_);
    active_prefetch_completions_ -= cancelled_prefetches;
    if (active_prefetch_workers_ == 0 && active_prefetch_completions_ == 0) {
      prefetch_drained_cv_.notify_all();
    }
  }

  for (auto &t : workers_) {
    if (t.joinable())
      t.join();
  }
  workers_.clear();

  // Only close shard fds AFTER all worker threads have exited.
  std::lock_guard lock(fd_mu_);
  for (auto &s : shards_) {
    if (s.direct_fd >= 0) {
      ::close(s.direct_fd);
      s.direct_fd = -1;
    }
    if (s.buffered_fd >= 0) {
      ::close(s.buffered_fd);
      s.buffered_fd = -1;
    }
  }
  shards_.clear();
  any_direct_active_.store(false);
}

int BlockIoEngine::open_shard(const std::filesystem::path &path,
                              std::string &error) {
  int buffered_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (buffered_fd < 0) {
    error = "failed to open shard " + path.string() + ": " +
            std::strerror(errno);
    return -1;
  }

  int direct_fd = -1;
  bool use_direct = false;
#if defined(O_DIRECT)
  if (cfg_.enable_o_direct) {
    direct_fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (direct_fd >= 0) {
      // Probe a single aligned block read to confirm the underlying filesystem
      // genuinely supports O_DIRECT (e.g., tmpfs/FUSE may reject with EINVAL).
      struct stat st{};
      if (::fstat(direct_fd, &st) == 0 &&
          static_cast<std::size_t>(st.st_size) >= cfg_.alignment) {
        AlignedMmapBuffer probe_buf;
        if (probe_buf.allocate(cfg_.alignment, cfg_.alignment)) {
          const ssize_t n =
              ::pread(direct_fd, probe_buf.data(), cfg_.alignment, 0);
          if (n == static_cast<ssize_t>(cfg_.alignment)) {
            use_direct = true;
          }
        }
      }
      if (!use_direct) {
        ::close(direct_fd);
        direct_fd = -1;
      }
    }
  }
#endif

  if (use_direct)
    any_direct_active_.store(true);

  std::lock_guard lock(fd_mu_);
  const int handle = static_cast<int>(shards_.size());
  shards_.push_back(ShardFd{direct_fd, buffered_fd, use_direct, path});
  return handle;
}

void BlockIoEngine::close_all() { shutdown(); }

bool BlockIoEngine::read_via_preadv(int fd, std::uint64_t offset, void *dst,
                                    std::size_t length, bool direct_mode,
                                    std::string &error) {
  if (!direct_mode) {
#if defined(POSIX_FADV_WILLNEED)
    ::posix_fadvise(fd, static_cast<off_t>(offset),
                    static_cast<off_t>(length), POSIX_FADV_WILLNEED);
#endif
  }

  auto *out = static_cast<std::uint8_t *>(dst);
  std::size_t done = 0;
  // Use scatter-gather preadv splitting large reads into aligned chunks so
  // partial reads and EINTR are handled cleanly.
  constexpr std::size_t kChunk = 256u * 1024u;
  while (done < length) {
    struct iovec iovs[4];
    int iovcnt = 0;
    std::size_t batch = 0;
    while (iovcnt < 4 && done + batch < length) {
      const std::size_t rem = length - (done + batch);
      const std::size_t take = std::min<std::size_t>(rem, kChunk);
      iovs[iovcnt].iov_base = out + done + batch;
      iovs[iovcnt].iov_len = take;
      batch += take;
      ++iovcnt;
    }
    ssize_t n = -1;
    do {
      n = ::preadv(fd, iovs, iovcnt, static_cast<off_t>(offset + done));
    } while (n < 0 && errno == EINTR);
    if (n <= 0) {
      error = n == 0 ? "unexpected EOF in preadv"
                     : std::string("preadv failed: ") + std::strerror(errno);
      return false;
    }
    done += static_cast<std::size_t>(n);
  }

  if (!direct_mode) {
#if defined(POSIX_FADV_DONTNEED)
    // Keep OS page cache pressure low when streaming cold expert shards.
    ::posix_fadvise(fd, static_cast<off_t>(offset),
                    static_cast<off_t>(length), POSIX_FADV_DONTNEED);
#endif
  }
  return true;
}

bool BlockIoEngine::read_via_io_uring(int fd, std::uint64_t offset, void *dst,
                                      std::size_t length, std::string &error) {
#if defined(__linux__) && defined(__NR_io_uring_setup) && \
    defined(__NR_io_uring_enter)
  std::lock_guard lock(uring_mu_);
  if (!uring_ || !uring_enabled_.load()) {
    error = "io_uring unavailable";
    return false;
  }
  auto *out = static_cast<std::uint8_t *>(dst);
  std::size_t done = 0;
  while (done < length) {
    struct iovec iov{};
    iov.iov_base = out + done;
    iov.iov_len = length - done;
    std::int32_t res = 0;
    const int rc = uring_->submit_readv_once(fd, offset + done, &iov, 1, res);
    if (rc < 0) {
      // Permanently disable io_uring on seccomp / kernel failure and let caller
      // fall back cleanly to preadv.
      uring_enabled_.store(false);
      error = "io_uring_enter failed";
      return false;
    }
    if (res <= 0) {
      if (res == -EINTR)
        continue;
      if (res == -EINVAL || res == -EPERM || res == -ENOSYS) {
        uring_enabled_.store(false);
      }
      error = "io_uring readv returned " + std::to_string(res);
      return false;
    }
    done += static_cast<std::size_t>(res);
  }
  return true;
#else
  (void)fd;
  (void)offset;
  (void)dst;
  (void)length;
  error = "io_uring not compiled on this platform";
  return false;
#endif
}

bool BlockIoEngine::read_aligned(int shard_handle, std::uint64_t offset,
                                 void *dst, std::size_t length,
                                 std::string &error) {
  if (!dst || length == 0) {
    error = "invalid read buffer or zero length";
    return false;
  }
  ShardFd shard{};
  {
    std::lock_guard lock(fd_mu_);
    if (shard_handle < 0 ||
        static_cast<std::size_t>(shard_handle) >= shards_.size()) {
      error = "invalid shard handle";
      return false;
    }
    shard = shards_[static_cast<std::size_t>(shard_handle)];
  }

  const bool req_aligned = (offset % cfg_.alignment == 0) &&
                           (length % cfg_.alignment == 0) &&
                           is_aligned_ptr(dst, cfg_.alignment);
  const bool try_direct = shard.use_direct && shard.direct_fd >= 0 && req_aligned;
  const int preferred_fd = try_direct ? shard.direct_fd : shard.buffered_fd;

  bool ok = false;
  if (uring_enabled_.load()) {
    ok = read_via_io_uring(preferred_fd, offset, dst, length, error);
    if (!ok && try_direct) {
      // Fallback from direct+io_uring to direct preadv, then buffered preadv.
      ok = read_via_preadv(shard.direct_fd, offset, dst, length, true, error);
    }
  } else if (try_direct) {
    ok = read_via_preadv(shard.direct_fd, offset, dst, length, true, error);
  }

  if (!ok) {
    ok = read_via_preadv(shard.buffered_fd, offset, dst, length, false, error);
  }
  if (ok) {
    bytes_read_.fetch_add(length, std::memory_order_relaxed);
    read_ops_.fetch_add(1, std::memory_order_relaxed);
  }
  return ok;
}

BlockIoEngine::PrefetchQuiesceGuard::PrefetchQuiesceGuard(BlockIoEngine &io)
    : io_(&io) {
  io_->begin_prefetch_quiesce();
}

BlockIoEngine::PrefetchQuiesceGuard::~PrefetchQuiesceGuard() {
  if (io_) {
    io_->end_prefetch_quiesce();
    io_ = nullptr;
  }
}

BlockIoEngine::PrefetchQuiesceGuard::PrefetchQuiesceGuard(
    PrefetchQuiesceGuard &&other) noexcept
    : io_(other.io_) {
  other.io_ = nullptr;
}

BlockIoEngine::PrefetchQuiesceGuard &
BlockIoEngine::PrefetchQuiesceGuard::operator=(
    PrefetchQuiesceGuard &&other) noexcept {
  if (this != &other) {
    if (io_)
      io_->end_prefetch_quiesce();
    io_ = other.io_;
    other.io_ = nullptr;
  }
  return *this;
}

BlockIoEngine::PrefetchSubmitToken::PrefetchSubmitToken(BlockIoEngine &io)
    : io_(&io), active_(io.try_begin_prefetch_submit()) {}

BlockIoEngine::PrefetchSubmitToken::~PrefetchSubmitToken() {
  if (active_ && io_) {
    io_->end_prefetch_submit();
    active_ = false;
  }
}

bool BlockIoEngine::try_begin_prefetch_submit() {
  std::lock_guard lock(queue_mu_);
  if (stop_ || prefetch_quiesce_depth_.load(std::memory_order_acquire) > 0)
    return false;
  const std::size_t limit = max_prefetch_inflight();
  if (limit == 0 ||
      inflight_prefetches_.load(std::memory_order_acquire) >= limit) {
    return false;
  }
  ++active_prefetch_completions_;
  return true;
}

void BlockIoEngine::end_prefetch_submit() noexcept {
  std::lock_guard lock(queue_mu_);
  if (active_prefetch_completions_ > 0)
    --active_prefetch_completions_;
  if (active_prefetch_workers_ == 0 && active_prefetch_completions_ == 0) {
    prefetch_drained_cv_.notify_all();
  }
}

std::future<bool> BlockIoEngine::read_async(
    int shard_handle, std::uint64_t offset, void *dst, std::size_t length,
    IoPriority priority, std::function<void(bool)> completion) {
  auto prom = std::make_shared<std::promise<bool>>();
  auto fut = prom->get_future();
  bool rejected = false;
  bool tracked_reject = false;
  {
    std::lock_guard lock(queue_mu_);
    if (stop_ || (priority == IoPriority::Prefetch &&
                  prefetch_quiesce_depth_.load(std::memory_order_acquire) > 0)) {
      rejected = true;
      if (priority == IoPriority::Prefetch) {
        ++active_prefetch_completions_;
        tracked_reject = true;
      }
    } else {
      if (priority == IoPriority::Prefetch) {
        inflight_prefetches_.fetch_add(1, std::memory_order_acq_rel);
      }
      queue_.push(IoJob{priority, next_seq_++, shard_handle, offset, dst,
                        length, prom, std::move(completion)});
    }
  }
  if (rejected) {
    if (completion)
      completion(false);
    prom->set_value(false);
    if (tracked_reject) {
      std::lock_guard lock(queue_mu_);
      if (active_prefetch_completions_ > 0)
        --active_prefetch_completions_;
      if (active_prefetch_workers_ == 0 && active_prefetch_completions_ == 0) {
        prefetch_drained_cv_.notify_all();
      }
    }
    return fut;
  }
  queue_cv_.notify_one();
  return fut;
}

void BlockIoEngine::begin_prefetch_quiesce() {
  std::vector<IoJob> cancelled;
  {
    std::lock_guard lock(queue_mu_);
    prefetch_quiesce_depth_.fetch_add(1, std::memory_order_acq_rel);
    std::priority_queue<IoJob> remaining;
    while (!queue_.empty()) {
      IoJob job = std::move(const_cast<IoJob &>(queue_.top()));
      queue_.pop();
      if (job.priority == IoPriority::Prefetch) {
        cancelled.push_back(std::move(job));
      } else {
        remaining.push(std::move(job));
      }
    }
    queue_ = std::move(remaining);
    active_prefetch_completions_ += cancelled.size();
  }

  // Invoke cancellation completions outside queue_mu_ so PinGuard::reset()
  // never nests ElasticExpertCache::mu_ inside queue_mu_.
  for (auto &job : cancelled) {
    if (job.completion)
      job.completion(false);
    if (job.promise)
      job.promise->set_value(false);
    inflight_prefetches_.fetch_sub(1, std::memory_order_acq_rel);
  }

  {
    std::unique_lock lock(queue_mu_);
    if (!cancelled.empty()) {
      active_prefetch_completions_ -= cancelled.size();
      if (active_prefetch_workers_ == 0 && active_prefetch_completions_ == 0) {
        prefetch_drained_cv_.notify_all();
      }
    }
    prefetch_drained_cv_.wait(lock, [&] {
      return active_prefetch_workers_ == 0 &&
             active_prefetch_completions_ == 0;
    });
  }
}

void BlockIoEngine::end_prefetch_quiesce() noexcept {
  std::lock_guard lock(queue_mu_);
  prefetch_quiesce_depth_.fetch_sub(1, std::memory_order_acq_rel);
}

void BlockIoEngine::cancel_and_drain_prefetches() {
  PrefetchQuiesceGuard guard(*this);
}

void BlockIoEngine::worker_loop() {
  while (true) {
    IoJob job{};
    bool is_prefetch = false;
    {
      std::unique_lock lock(queue_mu_);
      queue_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (stop_ && queue_.empty())
        return;
      job = std::move(const_cast<IoJob &>(queue_.top()));
      queue_.pop();
      is_prefetch = (job.priority == IoPriority::Prefetch);
      if (is_prefetch) {
        ++active_prefetch_workers_;
      }
    }

    bool ok = false;
    if (is_prefetch &&
        prefetch_quiesce_depth_.load(std::memory_order_acquire) > 0) {
      ok = false;
    } else {
      // Adaptive micro-pacing for low-priority prefetches under memory/thermal
      // pressure so foreground UI frames avoid I/O saturation jank.
      if (cfg_.adaptive_throttle && is_prefetch) {
        const std::uint32_t level =
            pressure_level_.load(std::memory_order_relaxed);
        if (level >= 2) {
          std::this_thread::sleep_for(std::chrono::microseconds(250 * level));
        }
      }

      std::string err;
      ok = read_aligned(job.shard_handle, job.offset, job.dst, job.length, err);
    }

    if (job.completion)
      job.completion(ok);
    if (job.promise)
      job.promise->set_value(ok);

    if (is_prefetch) {
      inflight_prefetches_.fetch_sub(1, std::memory_order_acq_rel);
      std::lock_guard lock(queue_mu_);
      if (active_prefetch_workers_ > 0)
        --active_prefetch_workers_;
      if (active_prefetch_workers_ == 0 && active_prefetch_completions_ == 0)
        prefetch_drained_cv_.notify_all();
    }
  }
}

void BlockIoEngine::set_pressure_level(std::uint32_t level) {
  pressure_level_.store(std::min<std::uint32_t>(level, 3),
                        std::memory_order_relaxed);
}

void BlockIoEngine::refresh_system_pressure() {
  if (!cfg_.adaptive_throttle)
    return;
  const std::uint64_t avail_mb = probe_system_mem_available_mb();
  if (avail_mb == 0)
    return;
  if (avail_mb < 512)
    pressure_level_.store(3, std::memory_order_relaxed);
  else if (avail_mb < 1024)
    pressure_level_.store(2, std::memory_order_relaxed);
  else if (avail_mb < 2048)
    pressure_level_.store(1, std::memory_order_relaxed);
  else
    pressure_level_.store(0, std::memory_order_relaxed);
}

std::size_t BlockIoEngine::max_prefetch_inflight() const {
  if (!cfg_.adaptive_throttle)
    return 8;
  switch (pressure_level_.load(std::memory_order_relaxed)) {
  case 0:
    return 4;
  case 1:
    return 2;
  case 2:
    return 1;
  default:
    return 0;
  }
}

bool BlockIoEngine::allow_prefetch_enqueue() const {
  if (prefetch_quiesce_depth_.load(std::memory_order_acquire) > 0)
    return false;
  const std::size_t limit = max_prefetch_inflight();
  return limit > 0 &&
         inflight_prefetches_.load(std::memory_order_acquire) < limit;
}

IoBackendKind BlockIoEngine::active_backend() const {
  if (uring_enabled_.load(std::memory_order_relaxed))
    return IoBackendKind::IoUring;
  if (any_direct_active_.load(std::memory_order_relaxed))
    return IoBackendKind::ODirectPreadv;
  return IoBackendKind::BufferedPreadv;
}

BlockIoStats BlockIoEngine::stats() const {
  BlockIoStats s{};
  s.active_backend = active_backend();
  s.o_direct_active = any_direct_active_.load(std::memory_order_relaxed);
  s.io_uring_probed = cfg_.enable_io_uring_probe;
  s.io_uring_supported = uring_probe_.supported;
  s.io_uring_errno = uring_probe_.probe_errno;
  s.bytes_read = bytes_read_.load(std::memory_order_relaxed);
  s.read_ops = read_ops_.load(std::memory_order_relaxed);
  s.throttle_level = pressure_level_.load(std::memory_order_relaxed);
  s.max_prefetch_inflight = max_prefetch_inflight();
  return s;
}

} // namespace linger::flash_moe
