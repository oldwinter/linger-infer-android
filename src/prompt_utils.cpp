#include "prompt_utils.h"
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
namespace linger::internal {
std::string strip_closed_thinking_blocks(const std::string& text) {
  std::string out; size_t cursor=0;
  while (cursor < text.size()) {
    const size_t open=text.find("<think>",cursor); if (open==std::string::npos) { out.append(text,cursor,std::string::npos); break; }
    out.append(text,cursor,open-cursor); const size_t close=text.find("</think>",open+7);
    if (close==std::string::npos) { out.append(text,open,std::string::npos); break; }
    cursor=close+8;
  }
  return out;
}
struct Header { char magic[8]; uint32_t version; uint32_t context; uint32_t model_hash_size; uint64_t payload_size; };
bool write_kv_snapshot(const std::filesystem::path& path,const std::string& hash,uint32_t context,const std::string& payload) {
  std::error_code mkdir_error;
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path(), mkdir_error);
  if (mkdir_error) return false;
  auto tmp=path; tmp += ".tmp"; std::ofstream f(tmp,std::ios::binary|std::ios::trunc); if(!f) return false;
  Header h{{'L','I','N','G','E','R','K','V'},1,context,(uint32_t)hash.size(),(uint64_t)payload.size()}; f.write((char*)&h,sizeof h); f.write(hash.data(),hash.size()); f.write(payload.data(),payload.size()); f.flush(); if(!f) return false; f.close(); std::error_code ec; std::filesystem::rename(tmp,path,ec); if(ec) { std::filesystem::remove(path,ec); std::filesystem::rename(tmp,path,ec); } return !ec;
}
bool read_kv_snapshot(const std::filesystem::path& path,const std::string& hash,uint32_t context,std::string& payload) {
  std::ifstream f(path,std::ios::binary); Header h{}; if(!f.read((char*)&h,sizeof h) || std::memcmp(h.magic,"LINGERKV",8)!=0 || h.version!=1 || h.context!=context || h.model_hash_size>4096 || h.payload_size>(1ull<<30)) return false;
  std::string got(h.model_hash_size,'\0'); if(!f.read(got.data(),got.size()) || got!=hash) return false; payload.assign(h.payload_size,'\0'); return (bool)f.read(payload.data(),payload.size());
}
}
