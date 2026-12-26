#include "linger_infer_capi.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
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

std::string json_escape(const std::string &value) {
  std::string out;
  for (unsigned char c : value) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      out.push_back(static_cast<char>(c));
      break;
    }
  }
  return out;
}

double finite_or_zero(double v) { return std::isfinite(v) ? v : 0.0; }

const char *spec_name(LingerSpeculativeMode mode) {
  switch (mode) {
  case LINGER_SPECULATIVE_NONE:
    return "none";
  case LINGER_SPECULATIVE_AUTO:
    return "auto";
  case LINGER_SPECULATIVE_NGRAM:
    return "ngram";
  case LINGER_SPECULATIVE_DRAFT:
    return "draft";
  case LINGER_SPECULATIVE_MTP:
    return "mtp";
  case LINGER_SPECULATIVE_DFLASH2:
    return "dflash2";
  default:
    return "none";
  }
}

void print_usage() {
  std::puts(
      "usage: linger-infer-bench --model MODEL [--preset minicpm5-15b|qwen4-35b-a3b|snapdragon-8g3|snapdragon-8-elite|snapdragon-8-elite-gen5]\n"
      "  [--prompt TEXT] [--threads N] [--backend auto|cpu|vulkan|htp]\n"
      "  [--kv-quant f16|q8_0|q4_0] [--max-tokens N] [--ctx N]\n"
      "  [--mmproj PATH] [--blacklist PATH] [--htp-runtime-dir DIR] [--family HINT]\n"
      "  [--thinking none|low|medium|high] [--temperature F] [--top-p F]\n"
      "  [--experts-dir DIR] [--engram-ple PATH] [--draft PATH]\n"
      "  [--ram-budget-mb N] [--speculative auto|none|ngram|draft|mtp|dflash2]\n"
      "  [--park-test-mb N] [--verify-lossless] [--probe-hardware]\n"
      "  [--reset-htp-safe-mode] [--json-out PATH] [--dry-run]");
}

void append_text_chunk(const char *text, size_t length, void *user) {
  static_cast<std::string *>(user)->append(text, length);
}

} // namespace

int main(int argc, char **argv) {
  std::string model;
  std::string preset;
  std::string prompt = "benchmark";
  std::string mmproj;
  std::string blacklist;
  std::string htp_runtime_dir;
  std::string experts_dir;
  std::string engram_ple;
  std::string draft_path;
  std::string family;
  std::string json_out;
  uint32_t threads = 0;
  uint32_t max_tokens = 128;
  uint32_t context = 4096;
  uint32_t ram_budget_mb = 512;
  uint32_t park_test_mb = 0;
  bool run_park_test = false;
  bool verify_lossless = false;
  bool probe_hardware_only = false;
  bool reset_htp_safe_mode_only = false;
  bool dry_run = false;
  bool temperature_set = false;
  bool ram_budget_set = false;
  bool spec_set = false;
  bool backend_set = false;
  float temperature = 0.6f;
  float top_p = 0.9f;
  LingerAccelerator accelerator = LINGER_ACCELERATOR_AUTO;
  LingerKvCacheQuant kv = LINGER_KV_Q8_0;
  LingerThinkingEffort thinking = LINGER_THINKING_NONE;
  LingerSpeculativeMode speculative = LINGER_SPECULATIVE_NONE;

  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--model") {
      model = require_value(index, argc, argv, "--model");
    } else if (option == "--preset") {
      preset = require_value(index, argc, argv, "--preset");
      if (preset != "minicpm5-15b" && preset != "qwen4-35b-a3b" &&
          preset != "snapdragon-8g3" && preset != "snapdragon-8-elite" &&
          preset != "snapdragon-8-elite-gen5") {
        std::fprintf(stderr, "unknown --preset: %s\n", preset.c_str());
        return 64;
      }
    } else if (option == "--prompt") {
      prompt = require_value(index, argc, argv, "--prompt");
    } else if (option == "--threads") {
      threads = parse_uint(require_value(index, argc, argv, "--threads"),
                           "--threads");
    } else if (option == "--backend") {
      const std::string value = require_value(index, argc, argv, "--backend");
      backend_set = true;
      if (value == "auto")
        accelerator = LINGER_ACCELERATOR_AUTO;
      else if (value == "cpu")
        accelerator = LINGER_ACCELERATOR_CPU;
      else if (value == "vulkan" || value == "gpu_vulkan")
        accelerator = LINGER_ACCELERATOR_GPU_VULKAN;
      else if (value == "htp" || value == "npu_htp" || value == "hexagon")
        accelerator = LINGER_ACCELERATOR_NPU_HTP;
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
    } else if (option == "--htp-runtime-dir") {
      htp_runtime_dir = require_value(index, argc, argv, "--htp-runtime-dir");
    } else if (option == "--experts-dir") {
      experts_dir = require_value(index, argc, argv, "--experts-dir");
    } else if (option == "--engram-ple") {
      engram_ple = require_value(index, argc, argv, "--engram-ple");
    } else if (option == "--draft") {
      draft_path = require_value(index, argc, argv, "--draft");
    } else if (option == "--ram-budget-mb") {
      ram_budget_mb =
          parse_uint(require_value(index, argc, argv, "--ram-budget-mb"),
                     "--ram-budget-mb");
      ram_budget_set = true;
    } else if (option == "--speculative") {
      const std::string value =
          require_value(index, argc, argv, "--speculative");
      spec_set = true;
      if (value == "none")
        speculative = LINGER_SPECULATIVE_NONE;
      else if (value == "auto")
        speculative = LINGER_SPECULATIVE_AUTO;
      else if (value == "ngram")
        speculative = LINGER_SPECULATIVE_NGRAM;
      else if (value == "draft")
        speculative = LINGER_SPECULATIVE_DRAFT;
      else if (value == "mtp")
        speculative = LINGER_SPECULATIVE_MTP;
      else if (value == "dflash2")
        speculative = LINGER_SPECULATIVE_DFLASH2;
      else {
        std::fprintf(stderr, "unknown --speculative: %s\n", value.c_str());
        return 64;
      }
    } else if (option == "--park-test-mb") {
      park_test_mb =
          parse_uint(require_value(index, argc, argv, "--park-test-mb"),
                     "--park-test-mb");
      run_park_test = true;
    } else if (option == "--verify-lossless") {
      verify_lossless = true;
    } else if (option == "--probe-hardware") {
      probe_hardware_only = true;
    } else if (option == "--reset-htp-safe-mode") {
      reset_htp_safe_mode_only = true;
    } else if (option == "--family") {
      family = require_value(index, argc, argv, "--family");
    } else if (option == "--thinking") {
      const std::string value = require_value(index, argc, argv, "--thinking");
      if (value == "none")
        thinking = LINGER_THINKING_NONE;
      else if (value == "low")
        thinking = LINGER_THINKING_LOW;
      else if (value == "medium")
        thinking = LINGER_THINKING_MEDIUM;
      else if (value == "high")
        thinking = LINGER_THINKING_HIGH;
      else {
        std::fprintf(stderr, "unknown --thinking: %s\n", value.c_str());
        return 64;
      }
    } else if (option == "--json-out") {
      json_out = require_value(index, argc, argv, "--json-out");
    } else if (option == "--dry-run") {
      dry_run = true;
    } else if (option == "--temperature") {
      temperature = std::strtof(
          require_value(index, argc, argv, "--temperature"), nullptr);
      temperature_set = true;
    } else if (option == "--top-p") {
      top_p = std::strtof(require_value(index, argc, argv, "--top-p"), nullptr);
    } else if (option == "--help" || option == "-h") {
      print_usage();
      return 0;
    } else {
      std::fprintf(stderr, "unknown option: %s\n", option.c_str());
      return 64;
    }
  }

  // Apply mobile preset defaults without overriding explicit flags.
  if (preset == "minicpm5-15b") {
    if (family.empty())
      family = "MiniCPM5-15B-A2.5B";
    if (!ram_budget_set)
      ram_budget_mb = 2560;
    if (!spec_set)
      speculative = LINGER_SPECULATIVE_AUTO;
  } else if (preset == "qwen4-35b-a3b") {
    if (family.empty())
      family = "Qwen4-35B-A3B";
    if (!ram_budget_set)
      ram_budget_mb = 3072;
    if (!spec_set)
      speculative = LINGER_SPECULATIVE_AUTO;
    if (!temperature_set)
      temperature = 0.6f;
  } else if (preset == "snapdragon-8g3" || preset == "snapdragon-8-elite" ||
             preset == "snapdragon-8-elite-gen5") {
    if (!backend_set)
      accelerator = LINGER_ACCELERATOR_NPU_HTP;
    if (!ram_budget_set)
      ram_budget_mb = 2560;
    if (!spec_set)
      speculative = LINGER_SPECULATIVE_AUTO;
  }

  auto emit_json = [&](const std::string &payload) -> int {
    std::printf("%s\n", payload.c_str());
    if (!json_out.empty()) {
      std::ofstream out(json_out, std::ios::trunc);
      if (!out) {
        std::fprintf(stderr, "failed to write --json-out: %s\n",
                     json_out.c_str());
        return 2;
      }
      out << payload << '\n';
    }
    return 0;
  };

  if (reset_htp_safe_mode_only) {
    const char *target =
        !htp_runtime_dir.empty()
            ? htp_runtime_dir.c_str()
            : (!blacklist.empty() ? blacklist.c_str() : nullptr);
    const int rc = linger_infer_reset_htp_safe_mode(target);
    std::ostringstream oss;
    oss << "{\"ok\":" << (rc == 0 ? "true" : "false")
        << ",\"action\":\"reset_htp_safe_mode\""
        << ",\"engine_version\":\"" << linger_infer_engine_version() << "\""
        << ",\"abi_version\":" << linger_infer_abi_version() << "}";
    const int emit_rc = emit_json(oss.str());
    return rc == 0 ? emit_rc : 2;
  }

  if (probe_hardware_only) {
    LingerHardwareProbeResult probe{};
    probe.struct_size = sizeof(probe);
    probe.abi_version = LINGER_INFER_ABI_VERSION;
    const int rc = linger_infer_probe_hardware_ex(
        blacklist.empty() ? nullptr : blacklist.c_str(),
        htp_runtime_dir.empty() ? nullptr : htp_runtime_dir.c_str(), &probe);
    if (rc != 0) {
      std::fprintf(stderr, "hardware probe failed (%d)\n", rc);
      return 2;
    }
    std::ostringstream oss;
    oss << "{\"engine_version\":\"" << linger_infer_engine_version() << "\""
        << ",\"abi_version\":" << linger_infer_abi_version()
        << ",\"cpu_isa\":\"" << json_escape(probe.cpu_isa) << "\""
        << ",\"recommended_cpu_threads\":" << probe.recommended_cpu_threads
        << ",\"vulkan_available\":" << (probe.vulkan_available ? "true" : "false")
        << ",\"vulkan_blacklisted\":"
        << (probe.vulkan_blacklisted ? "true" : "false")
        << ",\"vulkan_device\":\"" << json_escape(probe.vulkan_device_name)
        << "\""
        << ",\"htp_available\":" << (probe.htp_available ? "true" : "false")
        << ",\"htp_safe_mode_tripped\":"
        << (probe.htp_safe_mode_tripped ? "true" : "false")
        << ",\"htp_arch_detected\":\"" << json_escape(probe.htp_arch_detected)
        << "\""
        << ",\"htp_soc_name\":\"" << json_escape(probe.htp_soc_name) << "\""
        << ",\"htp_vtcm_mb\":" << probe.htp_vtcm_mb
        << ",\"htp_hvx_count\":" << probe.htp_hvx_count
        << ",\"htp_dma64_supported\":"
        << (probe.htp_dma64_supported ? "true" : "false")
        << ",\"htp_multi_session_supported\":"
        << (probe.htp_multi_session_supported ? "true" : "false")
        << ",\"active_backend\":\"" << json_escape(probe.active_backend)
        << "\"}";
    return emit_json(oss.str());
  }

  if (model.empty() && !dry_run) {
    std::fprintf(stderr, "--model is required (or pass --dry-run)\n");
    return 64;
  }

  if (dry_run) {
    std::ostringstream oss;
    oss << "{"
        << "\"dry_run\":true"
        << ",\"engine_version\":\"" << linger_infer_engine_version() << "\""
        << ",\"abi_version\":" << linger_infer_abi_version()
        << ",\"preset\":\"" << json_escape(preset) << "\""
        << ",\"model\":\"" << json_escape(model) << "\""
        << ",\"family\":\"" << json_escape(family) << "\""
        << ",\"htp_runtime_dir\":\"" << json_escape(htp_runtime_dir) << "\""
        << ",\"htp_arch_detected\":\"none\""
        << ",\"htp_safe_mode_tripped\":false"
        << ",\"htp_sessions_active\":0"
        << ",\"experts_dir\":\"" << json_escape(experts_dir) << "\""
        << ",\"engram_ple\":\"" << json_escape(engram_ple) << "\""
        << ",\"draft\":\"" << json_escape(draft_path) << "\""
        << ",\"ram_budget_mb\":" << ram_budget_mb
        << ",\"speculative\":\"" << spec_name(speculative) << "\""
        << ",\"ttft_ms\":0"
        << ",\"prefill_tok_per_sec\":0.000"
        << ",\"decode_tok_per_sec\":0.000"
        << ",\"prefill_tok_s\":0.000"
        << ",\"decode_tok_s\":0.000"
        << ",\"flash_moe_cache_hit_rate\":0.000"
        << ",\"io_stall_ms\":0.000"
        << ",\"resident_experts_mb\":0"
        << ",\"spec_accept_rate\":0.000"
        << ",\"park_elapsed_ms\":0"
        << ",\"park_freed_mb\":0"
        << ",\"peak_rss_mb\":0"
        << ",\"peak_pss_mb\":0"
        << ",\"active_backend\":\"dry-run\""
        << ",\"thermal_status\":0"
        << ",\"ppl_kl_check\":0.000"
        << ",\"lossless_check\":\"dry_run\""
        << "}";
    return emit_json(oss.str());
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
  config.flash_moe_ram_budget_mb = ram_budget_mb;
  config.use_mmap = 1;
  config.blacklist_path = blacklist.empty() ? nullptr : blacklist.c_str();
  config.htp_runtime_dir =
      htp_runtime_dir.empty() ? nullptr : htp_runtime_dir.c_str();
  if (linger_infer_create(&config, &engine, error, sizeof(error)) != 0) {
    std::fprintf(stderr, "%s\n", error);
    return 2;
  }

  LingerLoadModelParams model_params{};
  model_params.struct_size = sizeof(model_params);
  model_params.abi_version = LINGER_INFER_ABI_VERSION;
  model_params.primary_path = model.c_str();
  model_params.mmproj_path = mmproj.empty() ? nullptr : mmproj.c_str();
  model_params.engram_ple_path =
      engram_ple.empty() ? nullptr : engram_ple.c_str();
  model_params.draft_path = draft_path.empty() ? nullptr : draft_path.c_str();
  model_params.experts_dir =
      experts_dir.empty() ? nullptr : experts_dir.c_str();
  model_params.max_context_tokens = context;
  model_params.cpu_threads = threads;
  model_params.accelerator = accelerator;
  model_params.kv_cache_quant = kv;
  model_params.flash_moe_ram_budget_mb = ram_budget_mb;
  model_params.use_mmap = 1;
  model_params.htp_runtime_dir =
      htp_runtime_dir.empty() ? nullptr : htp_runtime_dir.c_str();
  model_params.speculative_mode = speculative;
  model_params.adaptive_io_throttle = 1;
  model_params.enable_les_prefetch = 1;
  model_params.enable_io_uring_probe = 1;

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
  request.thinking_effort = thinking;
  request.max_tokens = max_tokens;
  request.temperature = temperature;
  request.top_p = top_p;
  request.model_family_hint = family.empty() ? nullptr : family.c_str();

  std::string primary_output;
  LingerGenerateCallbacks primary_cb{};
  primary_cb.struct_size = sizeof(primary_cb);
  primary_cb.abi_version = LINGER_INFER_ABI_VERSION;
  primary_cb.on_text_chunk = append_text_chunk;
  primary_cb.user_data = &primary_output;

  LingerInferenceMetrics metrics{};
  metrics.struct_size = sizeof(metrics);
  metrics.abi_version = LINGER_INFER_ABI_VERSION;
  if (linger_infer_generate_turn(engine, &request, primary_cb, &metrics, error,
                                 sizeof(error)) != 0) {
    std::fprintf(stderr, "%s\n", error);
    linger_infer_destroy(engine);
    return 2;
  }

  std::string lossless_status = "not_checked";
  if (verify_lossless) {
    LingerLoadModelParams base_params = model_params;
    base_params.experts_dir = nullptr;
    base_params.draft_path = nullptr;
    base_params.speculative_mode = LINGER_SPECULATIVE_NONE;
    if (linger_infer_load_model(engine, &base_params, &loaded, error,
                                sizeof(error)) != 0) {
      std::fprintf(stderr, "baseline reload failed: %s\n", error);
      linger_infer_destroy(engine);
      return 2;
    }
    std::string baseline_output;
    LingerGenerateCallbacks base_cb = primary_cb;
    base_cb.user_data = &baseline_output;
    LingerInferenceMetrics base_metrics{};
    base_metrics.struct_size = sizeof(base_metrics);
    base_metrics.abi_version = LINGER_INFER_ABI_VERSION;
    if (linger_infer_generate_turn(engine, &request, base_cb, &base_metrics,
                                   error, sizeof(error)) != 0) {
      std::fprintf(stderr, "baseline turn failed: %s\n", error);
      linger_infer_destroy(engine);
      return 2;
    }
    lossless_status = (primary_output == baseline_output) ? "pass" : "fail";
    if (run_park_test) {
      linger_infer_load_model(engine, &model_params, &loaded, error,
                              sizeof(error));
      linger_infer_generate_turn(engine, &request, {}, &base_metrics, error,
                                 sizeof(error));
    }
  }

  uint64_t park_elapsed_ms = metrics.last_park_elapsed_ms;
  uint32_t park_freed_mb = metrics.last_park_freed_mb;
  if (run_park_test) {
    LingerParkMemoryResult park{};
    park.struct_size = sizeof(park);
    park.abi_version = LINGER_INFER_ABI_VERSION;
    if (linger_infer_park_expert_memory_ex(engine, park_test_mb, &park, error,
                                           sizeof(error)) != 0) {
      std::fprintf(stderr, "park test failed: %s\n", error);
      linger_infer_destroy(engine);
      return 2;
    }
    park_elapsed_ms = park.elapsed_ms;
    park_freed_mb = park.freed_mb;
  }

  char buf[2560];
  std::snprintf(
      buf, sizeof(buf),
      "{\"engine_version\":\"%s\",\"abi_version\":%u,\"preset\":\"%s\","
      "\"ttft_ms\":%llu,\"prefill_tok_per_sec\":%.3f,\"decode_tok_per_sec\":%.3f,"
      "\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,"
      "\"flash_moe_cache_hit_rate\":%.4f,\"io_stall_ms\":%.3f,"
      "\"resident_experts_mb\":%u,\"spec_accept_rate\":%.4f,"
      "\"park_elapsed_ms\":%llu,\"park_freed_mb\":%u,"
      "\"peak_rss_mb\":%u,\"peak_pss_mb\":%u,\"active_backend\":\"%s\","
      "\"htp_arch_detected\":\"%s\",\"htp_safe_mode_tripped\":%s,"
      "\"htp_sessions_active\":%u,"
      "\"thermal_status\":%d,\"ppl_kl_check\":%.3f,\"lossless_check\":\"%s\"}",
      linger_infer_engine_version(), linger_infer_abi_version(),
      json_escape(preset).c_str(),
      static_cast<unsigned long long>(metrics.ttft_ms),
      finite_or_zero(metrics.prefill_tok_per_sec),
      finite_or_zero(metrics.decode_tok_per_sec),
      finite_or_zero(metrics.prefill_tok_per_sec),
      finite_or_zero(metrics.decode_tok_per_sec),
      finite_or_zero(metrics.flash_moe_cache_hit_rate),
      finite_or_zero(metrics.io_stall_ms), metrics.resident_experts_mb,
      finite_or_zero(metrics.spec_accept_rate),
      static_cast<unsigned long long>(park_elapsed_ms), park_freed_mb,
      metrics.peak_rss_mb, metrics.peak_pss_mb,
      json_escape(metrics.active_backend).c_str(),
      json_escape(loaded.htp_arch_detected).c_str(),
      loaded.htp_safe_mode_tripped ? "true" : "false",
      static_cast<unsigned int>(loaded.htp_sessions_active),
      metrics.thermal_status, finite_or_zero(metrics.ppl_kl_check),
      lossless_status.c_str());

  const int rc = emit_json(buf);
  linger_infer_destroy(engine);
  return rc;
}
