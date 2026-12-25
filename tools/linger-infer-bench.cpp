#include "linger_infer_capi.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
int main(int argc, char** argv) {
  std::string model, prompt = "benchmark", mmproj, blacklist; uint32_t threads = 0, max_tokens = 128, context = 4096; float temperature = .6f, top_p = .9f; LingerAccelerator accelerator = LINGER_ACCELERATOR_AUTO; LingerKvCacheQuant kv = LINGER_KV_Q8_0;
  auto require_value = [&](int & index, const char * option) -> const char * { if (++index >= argc) { std::fprintf(stderr, "%s requires a value\n", option); std::exit(64); } return argv[index]; };
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--model") model = require_value(i, "--model");
    else if (option == "--prompt") prompt = require_value(i, "--prompt");
    else if (option == "--threads") threads = static_cast<uint32_t>(std::strtoul(require_value(i, "--threads"), nullptr, 10));
    else if (option == "--backend") { const std::string value = require_value(i, "--backend"); if (value == "cpu") accelerator = LINGER_ACCELERATOR_CPU; else if (value == "vulkan" || value == "gpu_vulkan") accelerator = LINGER_ACCELERATOR_GPU_VULKAN; }
    else if (option == "--kv-quant") { const std::string value = require_value(i, "--kv-quant"); if (value == "f16") kv = LINGER_KV_F16; else if (value == "q4_0") kv = LINGER_KV_Q4_0; else kv = LINGER_KV_Q8_0; }
    else if (option == "--max-tokens") max_tokens = static_cast<uint32_t>(std::strtoul(require_value(i, "--max-tokens"), nullptr, 10));
    else if (option == "--ctx") context = static_cast<uint32_t>(std::strtoul(require_value(i, "--ctx"), nullptr, 10));
    else if (option == "--mmproj") mmproj = require_value(i, "--mmproj");
    else if (option == "--blacklist") blacklist = require_value(i, "--blacklist");
    else if (option == "--temperature") temperature = std::strtof(require_value(i, "--temperature"), nullptr);
    else if (option == "--top-p") top_p = std::strtof(require_value(i, "--top-p"), nullptr);
    else if (option == "--help") { std::puts("usage: linger-infer-bench --model MODEL [--prompt TEXT] [--threads N] [--backend auto|cpu|vulkan] [--kv-quant f16|q8_0|q4_0] [--max-tokens N] [--ctx N] [--mmproj PATH] [--blacklist PATH]"); return 0; }
    else if (model.empty() && option.rfind("-", 0) != 0) model = option;
    else { std::fprintf(stderr, "unknown option: %s\n", option.c_str()); return 64; }
  }
  if (model.empty()) { std::fprintf(stderr, "--model is required\n"); return 64; }
  char error[256]{}; LingerEngineHandle* engine=nullptr;
  LingerEngineConfig cfg{}; cfg.struct_size=sizeof(cfg); cfg.abi_version=LINGER_INFER_ABI_VERSION; cfg.accelerator=accelerator; cfg.kv_cache_quant=kv; cfg.max_context_tokens=context; cfg.cpu_threads=threads; cfg.blacklist_path=blacklist.empty()?nullptr:blacklist.c_str();
  if (linger_infer_create(&cfg,&engine,error,sizeof(error)) != 0) { std::fprintf(stderr,"%s\n",error); return 2; }
  LingerLoadModelParams model_params{}; model_params.struct_size=sizeof(model_params); model_params.abi_version=LINGER_INFER_ABI_VERSION; model_params.primary_path=model.c_str(); model_params.mmproj_path=mmproj.empty()?nullptr:mmproj.c_str(); model_params.max_context_tokens=context; model_params.cpu_threads=threads; model_params.kv_cache_quant=kv; LingerLoadModelResult loaded{}; loaded.struct_size=sizeof(loaded); loaded.abi_version=LINGER_INFER_ABI_VERSION;
  if (linger_infer_load_model(engine,&model_params,&loaded,error,sizeof(error)) != 0) { std::fprintf(stderr,"%s\n",error); linger_infer_destroy(engine); return 2; }
  LingerGenerateRequest request{}; request.struct_size=sizeof(request); request.abi_version=LINGER_INFER_ABI_VERSION; request.formatted_prompt=prompt.c_str(); request.max_tokens=max_tokens; request.temperature=temperature; request.top_p=top_p; LingerInferenceMetrics metrics{}; metrics.struct_size=sizeof(metrics); metrics.abi_version=LINGER_INFER_ABI_VERSION;
  if (linger_infer_generate_turn(engine,&request,{},&metrics,error,sizeof(error)) != 0) { std::fprintf(stderr,"%s\n",error); linger_infer_destroy(engine); return 2; }
  std::printf("{\"ttft_ms\":%llu,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,\"peak_rss_mb\":%u,\"peak_pss_mb\":%u,\"active_backend\":\"%s\",\"thermal_status\":%d,\"ppl_kl_check\":%.3f}\n",(unsigned long long)metrics.ttft_ms,metrics.prefill_tok_per_sec,metrics.decode_tok_per_sec,metrics.peak_rss_mb,metrics.peak_pss_mb,metrics.active_backend,metrics.thermal_status,metrics.ppl_kl_check);
  linger_infer_destroy(engine); return 0;
}
