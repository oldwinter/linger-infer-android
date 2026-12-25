#include "linger_infer_capi.h"
#include <cstdio>
#include <cstring>
int main(int argc, char** argv) {
  const char* model = argc > 1 ? argv[1] : "model.gguf"; char error[256]{}; LingerEngineHandle* engine=nullptr;
  LingerEngineConfig cfg{}; cfg.struct_size=sizeof(cfg); cfg.abi_version=LINGER_INFER_ABI_VERSION; cfg.accelerator=LINGER_ACCELERATOR_AUTO; cfg.kv_cache_quant=LINGER_KV_Q8_0; cfg.max_context_tokens=4096;
  if (linger_infer_create(&cfg,&engine,error,sizeof(error)) != 0) { std::fprintf(stderr,"%s\n",error); return 2; }
  LingerLoadModelParams model_params{}; model_params.struct_size=sizeof(model_params); model_params.abi_version=LINGER_INFER_ABI_VERSION; model_params.primary_path=model; model_params.max_context_tokens=4096; model_params.kv_cache_quant=LINGER_KV_Q8_0; LingerLoadModelResult loaded{}; loaded.struct_size=sizeof(loaded); loaded.abi_version=LINGER_INFER_ABI_VERSION;
  if (linger_infer_load_model(engine,&model_params,&loaded,error,sizeof(error)) != 0) { std::fprintf(stderr,"%s\n",error); linger_infer_destroy(engine); return 2; }
  LingerGenerateRequest request{}; request.struct_size=sizeof(request); request.abi_version=LINGER_INFER_ABI_VERSION; request.formatted_prompt="benchmark"; request.max_tokens=8; request.temperature=.6f; LingerInferenceMetrics metrics{}; metrics.struct_size=sizeof(metrics); metrics.abi_version=LINGER_INFER_ABI_VERSION;
  if (linger_infer_generate_turn(engine,&request,{},&metrics,error,sizeof(error)) != 0) { std::fprintf(stderr,"%s\n",error); linger_infer_destroy(engine); return 2; }
  std::printf("{\"ttft_ms\":%llu,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,\"peak_rss_mb\":%u,\"peak_pss_mb\":%u,\"active_backend\":\"%s\",\"thermal_status\":%d,\"ppl_kl_check\":%.3f}\n",(unsigned long long)metrics.ttft_ms,metrics.prefill_tok_per_sec,metrics.decode_tok_per_sec,metrics.peak_rss_mb,metrics.peak_pss_mb,metrics.active_backend,metrics.thermal_status,metrics.ppl_kl_check);
  linger_infer_destroy(engine); return 0;
}
