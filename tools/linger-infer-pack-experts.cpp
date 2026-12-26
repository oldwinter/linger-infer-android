#include "flash_moe/expert_pack.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {

const char *require_arg(int &idx, int argc, char **argv, const char *opt) {
  if (++idx >= argc) {
    std::fprintf(stderr, "%s requires a value\n", opt);
    std::exit(64);
  }
  return argv[idx];
}

void print_usage() {
  std::puts(
      "usage:\n"
      "  linger-infer-pack-experts --input MODEL.gguf [--input SPLIT2.gguf ...] "
      "--output DIR [--alignment 4096|16384] [--layers-per-shard N]\n"
      "  linger-infer-pack-experts --verify DIR");
}

} // namespace

int main(int argc, char **argv) {
  try {
  std::vector<fs::path> inputs;
  fs::path output_dir;
  fs::path verify_dir;
  linger::flash_moe::ExpertPackOptions options{};

  for (int i = 1; i < argc; ++i) {
    const std::string opt = argv[i];
    if (opt == "--input" || opt == "-i") {
      inputs.emplace_back(require_arg(i, argc, argv, opt.c_str()));
    } else if (opt == "--output" || opt == "-o") {
      output_dir = require_arg(i, argc, argv, opt.c_str());
    } else if (opt == "--verify") {
      verify_dir = require_arg(i, argc, argv, "--verify");
    } else if (opt == "--alignment") {
      const unsigned long val =
          std::strtoul(require_arg(i, argc, argv, "--alignment"), nullptr, 10);
      if (val != 4096 && val != 16384) {
        std::fprintf(stderr, "--alignment must be 4096 or 16384\n");
        return 64;
      }
      options.alignment = static_cast<std::uint32_t>(val);
    } else if (opt == "--layers-per-shard") {
      const unsigned long val = std::strtoul(
          require_arg(i, argc, argv, "--layers-per-shard"), nullptr, 10);
      if (val == 0 || val > 1024) {
        std::fprintf(stderr, "--layers-per-shard must be in 1..1024\n");
        return 64;
      }
      options.layers_per_shard = static_cast<std::uint32_t>(val);
    } else if (opt == "--help" || opt == "-h") {
      print_usage();
      return 0;
    } else {
      std::fprintf(stderr, "unknown option: %s\n", opt.c_str());
      return 64;
    }
  }

  if (!verify_dir.empty()) {
    linger::flash_moe::LfmeManifest manifest{};
    std::string error;
    if (!linger::flash_moe::load_and_verify_lfme_pack(verify_dir, manifest,
                                                      error, true)) {
      std::fprintf(stderr, "VERIFY FAILED: %s\n", error.c_str());
      return 2;
    }
    std::uint64_t total_slots = 0;
    for (const auto &sh : manifest.shards)
      total_slots += sh.slots.size();
    std::printf(
        "{\"ok\":true,\"mode\":\"verify\",\"format\":\"LFME\",\"version\":%u,"
        "\"alignment\":%u,\"n_layers\":%u,\"n_experts_per_layer\":%u,"
        "\"shards\":%zu,\"total_slots\":%llu,\"model_fingerprint\":\"%s\"}\n",
        manifest.version, manifest.alignment, manifest.n_layers,
        manifest.n_experts_per_layer, manifest.shards.size(),
        static_cast<unsigned long long>(total_slots),
        manifest.model_fingerprint.c_str());
    return 0;
  }

  if (inputs.empty() || output_dir.empty()) {
    std::fprintf(stderr, "--input and --output (or --verify) are required\n");
    print_usage();
    return 64;
  }

  linger::flash_moe::ExpertPackSummary summary{};
  std::string error;
  if (!linger::flash_moe::repack_gguf_experts_to_lfme(
          inputs, output_dir, options, summary, error)) {
    std::fprintf(stderr, "PACK FAILED: %s\n", error.c_str());
    return 2;
  }

  std::printf(
      "{\"ok\":true,\"mode\":\"pack\",\"format\":\"LFME\",\"version\":1,"
      "\"alignment\":%u,\"n_layers\":%u,\"n_experts_per_layer\":%u,"
      "\"shards\":%zu,\"total_slots\":%llu,\"total_payload_bytes\":%llu,"
      "\"total_disk_bytes\":%llu,\"model_fingerprint\":\"%s\"}\n",
      summary.alignment, summary.n_layers, summary.n_experts_per_layer,
      summary.shard_count, static_cast<unsigned long long>(summary.total_slots),
      static_cast<unsigned long long>(summary.total_payload_bytes),
      static_cast<unsigned long long>(summary.total_disk_bytes),
      summary.model_fingerprint.c_str());
  return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "PACK ERROR: %s\n", ex.what());
    return 2;
  } catch (...) {
    std::fprintf(stderr, "PACK ERROR: unexpected exception\n");
    return 2;
  }
}
