#include "linger_infer_capi.h"
#include "prompt_utils.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <string>
int main() {
  assert(linger_infer_abi_version()==1); assert(std::string(linger_infer_engine_version())=="0.1.0");
  assert(linger::internal::strip_closed_thinking_blocks("a<think>x</think>b") == "ab");
  assert(linger::internal::strip_closed_thinking_blocks("a<think>x") == "a<think>x");
  auto p=std::filesystem::temp_directory_path()/"linger-kv-test.bin"; std::string value="snapshot";
  assert(linger::internal::write_kv_snapshot(p,"model",128,value)); std::string got; assert(linger::internal::read_kv_snapshot(p,"model",128,got)&&got==value); assert(!linger::internal::read_kv_snapshot(p,"other",128,got)); std::filesystem::remove(p);
  LingerEngineConfig cfg{}; cfg.struct_size=sizeof(cfg); cfg.abi_version=1; cfg.max_context_tokens=512; LingerEngineHandle* h=nullptr; char e[128]{}; assert(linger_infer_create(&cfg,&h,e,sizeof(e))==0);
  LingerLoadModelParams lp{}; lp.struct_size=sizeof(lp); lp.abi_version=1; lp.primary_path="fixture.gguf"; LingerLoadModelResult lr{}; lr.struct_size=sizeof(lr); lr.abi_version=1; assert(linger_infer_load_model(h,&lp,&lr,e,sizeof(e))==0 && lr.loaded); linger_infer_trim_memory(h,80); linger_infer_destroy(h); return 0;
}
