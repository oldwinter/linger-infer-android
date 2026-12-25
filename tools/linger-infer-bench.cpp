#include "linger_infer_capi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

uint32_t parse_uint(const char *value, const char *option) {
  if (value == nullptr || *value == '\0' || value[0] == '-') {
    std::fprintf(stderr, "%s requires a non-negative integer\n", option);
    std::exit(64);
  }
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  if (*end != '\0' || parsed > UINT32_MAX) {
    std::fprintf(stderr, "%s has an invalid value\n", option);
    std::exit(64);
  }
  return static_cast<uint32_t>(parsed);
}

const char *require_value(int &index, int argc, char **argv,
                          const char *option) {
  if (++index >= argc) {
    std::fprintf(stderr, "%s requires a value\n", option);
    std::exit(64);
  }
  return argv[index];
}

} // namespace

int main(int argc, char **argv) {
  std::string model;
  std::string prompt = "benchmark";
  std::string mmproj;
  std::string blacklist;
  uint32_t threads = 0;
  uint32_t max_tokens = 128;
  uint32_t context = 4096;
  float temperature = .6f;
  float top_p = .9f;
  LingerAccelerator accelerator = LINGER_ACCELERATOR_AUTO;
  LingerKvCacheQuant kv = LINGER_KV_Q8_0;

  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--model") {
      model = require_value(index, argc, argv, "--model");
    } else if (option == "--prompt") {
      prompt = require_value(index, argc, argv, "--prompt");
    } else if (option == "--threads") {
      threads = parse_uint(require_value(index, argc, argv, "--threads"),
                           "--threads");
    } else if (option == "--backend") {
      const std::string value = require_value(index, argc, argv, "--backend");
      if (value == "auto")
        accelerator = LINGER_ACCELERATOR_AUTO;
      else if (value == "cpu")
        accelerator = LINGER_ACCELERATOR_CPU;
      else if (value == "vulkan" || value == "gpu_vulkan")
        accelerator = LINGER_ACCELERATOR_GPU_VULKAN;
      else {
        std::fprintf(stderr, "unknown --backend: %s\n", value.c_str());
        return 64;
      }
    } else if (option == "--kv-quant") {
      const std::string value = require_value(index, argc, argv, "--kv-quant");
      if (value == "f16")
        kv = LINGER_KV_F16;
      else if (value == "q8_0")
        kv = LINGER_KV_Q8_0;
      else if (value == "q4_0")
        kv = LINGER_KV_Q4_0;
      else {
        std::fprintf(stderr, "unknown --kv-quant: %s\n", value.c_str());
        return 64;
      }
    } else if (option == "--max-tokens") {
      max_tokens = parse_uint(require_value(index, argc, argv, "--max-tokens"),
                              "--max-tokens");
    } else if (option == "--ctx") {
      context = parse_uint(require_value(index, argc, argv, "--ctx"), "--ctx");
    } else if (option == "--mmproj") {
      mmproj = require_value(index, argc, argv, "--mmproj");
    } else if (option == "--blacklist") {
      blacklist = require_value(index, argc, argv, "--blacklist");
    } else if (option == "--temperature") {
      temperature = std::strtof(
          require_value(index, argc, argv, "--temperature"), nullptr);
    } else if (option == "--top-p") {
      top_p = std::strtof(require_value(index, argc, argv, "--top-p"), nullptr);
    } else if (option == "--help") {
      std::puts(
          "usage: linger-infer-bench --model MODEL [--prompt TEXT] [--threads "
          "N] [--backend auto|cpu|vulkan] [--kv-quant f16|q8_0|q4_0] "
          "[--max-tokens N] [--ctx N] [--mmproj PATH] [--blacklist PATH]");
      return 0;
    } else {
      std::fprintf(stderr, "unknown option: %s\n", option.c_str());
      return 64;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "--model is required\n");
    return 64;
  }

  char error[256]{};
  LingerEngineHandle *engine = nullptr;
  LingerEngineConfig config{};
  config.struct_size = sizeof(config);
  config.abi_version = LINGER_INFER_ABI_VERSION;
  config.accelerator = accelerator;
  config.kv_cache_quant = kv;
  config.max_context_tokens = context;
  config.cpu_threads = threads;
  config.blacklist_path = blacklist.empty() ? nullptr : blacklist.c_str();
  if (linger_infer_create(&config, &engine, error, sizeof(error)) != 0) {
    std::fprintf(stderr, "%s\n", error);
    return 2;
  }

  LingerLoadModelParams model_params{};
  model_params.struct_size = sizeof(model_params);
  model_params.abi_version = LINGER_INFER_ABI_VERSION;
  model_params.primary_path = model.c_str();
  model_params.mmproj_path = mmproj.empty() ? nullptr : mmproj.c_str();
  model_params.max_context_tokens = context;
  model_params.cpu_threads = threads;
  model_params.accelerator = accelerator;
  model_params.kv_cache_quant = kv;
  model_params.use_mmap = 1;
  LingerLoadModelResult loaded{};
  loaded.struct_size = sizeof(loaded);
  loaded.abi_version = LINGER_INFER_ABI_VERSION;
  if (linger_infer_load_model(engine, &model_params, &loaded, error,
                              sizeof(error)) != 0) {
    std::fprintf(stderr, "%s\n", error);
    linger_infer_destroy(engine);
    return 2;
  }

  LingerGenerateRequest request{};
  request.struct_size = sizeof(request);
  request.abi_version = LINGER_INFER_ABI_VERSION;
  request.formatted_prompt = prompt.c_str();
  request.max_tokens = max_tokens;
  request.temperature = temperature;
  request.top_p = top_p;
  LingerInferenceMetrics metrics{};
  metrics.struct_size = sizeof(metrics);
  metrics.abi_version = LINGER_INFER_ABI_VERSION;
  if (linger_infer_generate_turn(engine, &request, {}, &metrics, error,
                                 sizeof(error)) != 0) {
    std::fprintf(stderr, "%s\n", error);
    linger_infer_destroy(engine);
    return 2;
  }
  std::printf("{\"ttft_ms\":%llu,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,"
              "\"peak_rss_mb\":%u,\"peak_pss_mb\":%u,\"active_backend\":\"%s\","
              "\"thermal_status\":%d,\"ppl_kl_check\":%.3f}\n",
              static_cast<unsigned long long>(metrics.ttft_ms),
              metrics.prefill_tok_per_sec, metrics.decode_tok_per_sec,
              metrics.peak_rss_mb, metrics.peak_pss_mb, metrics.active_backend,
              metrics.thermal_status, metrics.ppl_kl_check);
  linger_infer_destroy(engine);
  return 0;
}
