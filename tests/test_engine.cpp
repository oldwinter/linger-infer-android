#include "linger_infer_capi.h"
#include "prompt_utils.h"
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "REQUIRE failed at %s:%d: %s\n", __FILE__,          \
                   __LINE__, #condition);                                      \
      std::abort();                                                            \
    }                                                                          \
  } while (false)

namespace {
void collect_chunk(const char *text, size_t length, void *user) {
  static_cast<std::string *>(user)->append(text, length);
}

struct BlockingState {
  std::mutex mutex;
  std::condition_variable condition;
  bool entered = false;
  bool release = false;
};

void blocking_chunk(const char *, size_t, void *user) {
  auto *state = static_cast<BlockingState *>(user);
  std::unique_lock lock(state->mutex);
  state->entered = true;
  state->condition.notify_all();
  state->condition.wait(lock, [&] { return state->release; });
}
} // namespace

int main() {
  REQUIRE(linger_infer_abi_version() == 1);
  REQUIRE(std::string(linger_infer_engine_version()) == "0.1.0");

  std::string thought;
  std::string visible;
  linger::internal::ThinkStreamFilter filter(
      [&](std::string_view chunk, bool is_thought) {
        (is_thought ? thought : visible).append(chunk);
      });
  filter.feed("pre<thi");
  filter.feed("nk>a<think>b</think>c</think>post");
  filter.finish();
  REQUIRE(thought == "abc");
  REQUIRE(visible == "prepost");
  REQUIRE(linger::internal::strip_closed_thinking_blocks(
              "a<think>x</think>b") == "ab");
  REQUIRE(linger::internal::strip_closed_thinking_blocks("a<think>x") ==
          "a<think>x");

  std::string utf8_visible;
  linger::internal::ThinkStreamFilter utf8_filter(
      [&](std::string_view chunk, bool thought_chunk) {
        if (!thought_chunk)
          utf8_visible.append(chunk);
      });
  utf8_filter.feed("\xE4");
  utf8_filter.feed("\xB8\xAD");
  utf8_filter.feed("\xF0\x9F");
  utf8_filter.feed("\x98\x80");
  utf8_filter.finish();
  REQUIRE(utf8_visible == "中😀");
  REQUIRE(linger::internal::sanitize_utf8(std::string("\x80\xF5", 2)) == "��");

  const auto root =
      std::filesystem::temp_directory_path() / "linger-kv-test-root";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  std::string value = "snapshot";
  REQUIRE(linger::internal::write_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, value));
  std::string got;
  REQUIRE(linger::internal::read_kv_snapshot(root, "session.kv", "model", 128,
                                             LINGER_KV_Q8_0, got));
  REQUIRE(got == value);
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "other", 128,
                                              LINGER_KV_Q8_0, got));
  REQUIRE(!linger::internal::write_kv_snapshot(root, "../escape.kv", "model",
                                               128, LINGER_KV_Q8_0, value));
  REQUIRE(!linger::internal::read_kv_snapshot(root, "../escape.kv", "model",
                                              128, LINGER_KV_Q8_0, got));
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "model", 64,
                                              LINGER_KV_Q8_0, got));
  {
    std::fstream file(root / "session.kv",
                      std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(40);
    char corrupted = 0xff;
    file.write(&corrupted, 1);
  }
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, got));
  REQUIRE(linger::internal::write_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, value));
  std::filesystem::resize_file(root / "session.kv", 10);
  REQUIRE(!linger::internal::read_kv_snapshot(root, "session.kv", "model", 128,
                                              LINGER_KV_Q8_0, got));

  const auto blacklist = root / "vulkan.sentinel";
  {
    std::ofstream pending(blacklist);
    pending << "PENDING:1:test-device\n";
  }
  LingerHardwareProbeResult null_probe{};
  null_probe.struct_size = sizeof(null_probe);
  null_probe.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_probe_hardware(nullptr, &null_probe) == 0);

  LingerHardwareProbeResult probe{};
  probe.struct_size = sizeof(probe);
  probe.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_probe_hardware(blacklist.c_str(), &probe) == 0);
  REQUIRE(probe.vulkan_available == 0 && probe.vulkan_blacklisted == 1);
  REQUIRE(std::ifstream(blacklist).good());
  REQUIRE(std::string(probe.active_backend) == "kleidiai-cpu");
  {
    std::ifstream marker(blacklist);
    std::string marker_text((std::istreambuf_iterator<char>(marker)), {});
    REQUIRE(marker_text == "BLACKLISTED:1:test-device\n");
  }

  LingerEngineConfig cfg{};
  cfg.struct_size = sizeof(cfg);
  cfg.abi_version = LINGER_INFER_ABI_VERSION;
  cfg.max_context_tokens = 512;
  cfg.kv_cache_dir = root.c_str();
  cfg.blacklist_path = blacklist.c_str();
  LingerEngineHandle *handle = nullptr;
  char error[256]{};
  REQUIRE(linger_infer_create(&cfg, &handle, error, sizeof(error)) == 0 &&
          handle);

  LingerLoadModelParams missing{};
  missing.struct_size = sizeof(missing);
  missing.abi_version = LINGER_INFER_ABI_VERSION;
  missing.primary_path = "/tmp/nonexistent-linger-model.gguf";
  REQUIRE(linger_infer_load_model(handle, &missing, nullptr, error,
                                  sizeof(error)) != 0);

  const auto fixture = root / "fixture.gguf";
  {
    std::ofstream file(fixture);
    file << "host fixture";
  }
  LingerLoadModelParams params{};
  params.struct_size = sizeof(params);
  params.abi_version = LINGER_INFER_ABI_VERSION;
  params.primary_path = fixture.c_str();
  params.kv_cache_dir = root.c_str();
  LingerLoadModelResult loaded{};
  loaded.struct_size = sizeof(loaded);
  loaded.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_load_model(handle, &params, &loaded, error,
                                  sizeof(error)) == 0 &&
          loaded.loaded);

  std::string generated;
  LingerGenerateCallbacks callbacks{};
  callbacks.struct_size = sizeof(callbacks);
  callbacks.abi_version = LINGER_INFER_ABI_VERSION;
  callbacks.on_text_chunk = collect_chunk;
  callbacks.user_data = &generated;
  LingerGenerateRequest request{};
  request.struct_size = sizeof(request);
  request.abi_version = LINGER_INFER_ABI_VERSION;
  request.request_seq = 41;
  request.formatted_prompt = "hello";
  LingerInferenceMetrics metrics{};
  metrics.struct_size = sizeof(metrics);
  metrics.abi_version = LINGER_INFER_ABI_VERSION;
  REQUIRE(linger_infer_generate_turn(handle, &request, callbacks, &metrics,
                                     error, sizeof(error)) == 0);
  REQUIRE(generated == "hello");
  request.request_seq = 42;
  REQUIRE(linger_infer_cancel(handle, 42) == 0);
  REQUIRE(linger_infer_generate_turn(handle, &request, callbacks, &metrics,
                                     error, sizeof(error)) != 0);
  request.request_seq = 43;
  REQUIRE(linger_infer_generate_turn(handle, &request, callbacks, &metrics,
                                     error, sizeof(error)) == 0);
  REQUIRE(linger_infer_trim_memory(handle, 80) == 0);

  BlockingState blocking;
  LingerGenerateCallbacks blocking_callbacks = callbacks;
  blocking_callbacks.on_text_chunk = blocking_chunk;
  blocking_callbacks.user_data = &blocking;
  LingerGenerateRequest concurrent = request;
  concurrent.request_seq = 100;
  std::thread worker([&] {
    LingerInferenceMetrics local_metrics{};
    local_metrics.struct_size = sizeof(local_metrics);
    local_metrics.abi_version = LINGER_INFER_ABI_VERSION;
    char local_error[256]{};
    linger_infer_generate_turn(handle, &concurrent, blocking_callbacks,
                               &local_metrics, local_error,
                               sizeof(local_error));
  });
  {
    std::unique_lock lock(blocking.mutex);
    blocking.condition.wait(lock, [&] { return blocking.entered; });
  }
  std::thread destroyer([&] { linger_infer_destroy(handle); });
  REQUIRE(linger_infer_cancel(handle, concurrent.request_seq) == 0);
  {
    std::lock_guard lock(blocking.mutex);
    blocking.release = true;
  }
  blocking.condition.notify_all();
  worker.join();
  destroyer.join();
  std::filesystem::remove_all(root);
  return 0;
}
