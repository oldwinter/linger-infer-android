#include "linger_infer_capi.h"
#if defined(__ANDROID__)
#include <jni.h>
#include <string>
namespace {
std::string jstring_utf(JNIEnv* env,jstring value) { if(!value) return {}; const char* raw=env->GetStringUTFChars(value,nullptr); std::string out=raw?raw:""; if(raw) env->ReleaseStringUTFChars(value,raw); return out; }
}
extern "C" JNIEXPORT jint JNICALL Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_abiVersion(JNIEnv*, jclass) { return (jint)linger_infer_abi_version(); }
extern "C" JNIEXPORT jstring JNICALL Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_engineVersion(JNIEnv* env, jclass) { return env->NewStringUTF(linger_infer_engine_version()); }
extern "C" JNIEXPORT jlong JNICALL Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_create(JNIEnv* env, jclass, jstring cache, jstring blacklist) { std::string c=jstring_utf(env,cache), b=jstring_utf(env,blacklist); LingerEngineConfig cfg{}; cfg.struct_size=sizeof(cfg); cfg.abi_version=LINGER_INFER_ABI_VERSION; cfg.kv_cache_dir=c.c_str(); cfg.blacklist_path=b.c_str(); cfg.kv_cache_quant=LINGER_KV_Q8_0; LingerEngineHandle* h=nullptr; char error[256]{}; return linger_infer_create(&cfg,&h,error,sizeof(error))==0?(jlong)h:0; }
extern "C" JNIEXPORT void JNICALL Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_destroy(JNIEnv*, jclass, jlong handle) { linger_infer_destroy((LingerEngineHandle*)handle); }
extern "C" JNIEXPORT jint JNICALL Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_setVisionResolution(JNIEnv*, jclass, jlong handle, jint edge) { return linger_infer_set_vision_resolution((LingerEngineHandle*)handle,edge); }
extern "C" JNIEXPORT jint JNICALL Java_dev_oldwinter_lingerx_ondevice_nativebridge_LingerInferNative_trimMemory(JNIEnv*, jclass, jlong handle, jint level) { return linger_infer_trim_memory((LingerEngineHandle*)handle,level); }
#endif
