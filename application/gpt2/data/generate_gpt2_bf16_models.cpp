// Generates GPT-2 model checkpoint files compatible with
// application/gpt2/origin/gpt2_train_disk_io.cu::gpt2_build_from_checkpoint()
//
// File format:
//   - 256 x int32 little-endian header
//   - followed by params_memory as contiguous bf16 elements (2 bytes each)
//
// This generator matches the parameter *layout* and the header fields that
// train_gpt2_simple.cu expects for GPT-2 descriptor "dX" models.
//
// Note: it follows the same high-level init strategy:
//   - weights: normal(0, 0.02) and projection weights additionally scaled by 1/sqrt(2*L)
//   - biases: zeros
//   - LayerNorm weights: ones
//   - embedding padding rows: zeros (wte is size padded_vocab_size * C)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>

static inline uint16_t float_to_bf16_rne(float x) {
  // Round-to-nearest-even when truncating float32 -> bf16.
  // BF16 is the top 16 bits of IEEE754 float32 with RNE applied.
  uint32_t u = 0;
  static_assert(sizeof(uint32_t) == sizeof(float), "unexpected float/uint32 sizes");
  std::memcpy(&u, &x, sizeof(u));

  // Add 0x7FFF to implement rounding, and add LSB for tie-to-even.
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounded = u + 0x7FFFu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

static void write_const_u16(std::ofstream& out, uint16_t value, uint64_t count, uint64_t chunk_elems) {
  std::vector<uint16_t> buf;
  buf.resize(static_cast<size_t>(std::min<uint64_t>(chunk_elems, count)), value);
  uint64_t written = 0;
  while (written < count) {
    uint64_t take = std::min(chunk_elems, count - written);
    if (take != buf.size()) buf.resize(static_cast<size_t>(take), value);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(take * sizeof(uint16_t)));
    if (!out) {
      throw std::runtime_error("write_const_u16 failed");
    }
    written += take;
  }
}

static void write_random_bf16(std::ofstream& out,
                               uint64_t count,
                               float stddev,
                               std::mt19937& rng,
                               uint64_t chunk_elems) {
  std::normal_distribution<float> dist(0.0f, stddev);
  std::vector<uint16_t> buf;
  buf.resize(static_cast<size_t>(std::min<uint64_t>(chunk_elems, count)));

  uint64_t written = 0;
  while (written < count) {
    uint64_t take = std::min(chunk_elems, count - written);
    if (take != buf.size()) buf.resize(static_cast<size_t>(take));
    for (uint64_t i = 0; i < take; i++) {
      float v = dist(rng);
      buf[static_cast<size_t>(i)] = float_to_bf16_rne(v);
    }
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(take * sizeof(uint16_t)));
    if (!out) {
      throw std::runtime_error("write_random_bf16 failed");
    }
    written += take;
  }
}

struct GPT2Size {
  int depth;
  int channels;
  int num_heads;
  std::string tag; // for output filename
};

static std::vector<GPT2Size> default_supported_sizes() {
  // Matches train_gpt2_simple.cu: gpt2_set_hyperparameters()
  return {
      {6, 384, 6, "30M"},     {12, 768, 12, "124M"},
      {24, 1024, 16, "350M"}, {36, 1280, 20, "774M"},
      {48, 1600, 25, "1558M"}, {60, 1920, 30, "2700M"},
      {72, 2880, 30, "7300M"}, {84, 3456, 36, "12200M"},
  };
}

static bool parse_csv_ints(const std::string& s, std::vector<int>& out) {
  out.clear();
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    out.push_back(std::stoi(item));
  }
  return !out.empty();
}

int main(int argc, char** argv) {
  try {
    std::string out_dir = ".";
    uint32_t seed = 42;
    std::string depths_csv = "24,36,48";
    uint64_t chunk_elems = 1u << 20; // bf16 elements per write chunk (~2MB)

    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto require_value = [&]() -> char* {
        if (i + 1 >= argc) {
          throw std::runtime_error("missing value for arg: " + a);
        }
        return argv[++i];
      };

      if (a == "--out-dir") out_dir = require_value();
      else if (a == "--seed") seed = static_cast<uint32_t>(std::stoul(require_value()));
      else if (a == "--depths") depths_csv = require_value();
      else if (a == "--chunk-elems") chunk_elems = static_cast<uint64_t>(std::stoull(require_value()));
      else if (a == "--help" || a == "-h") {
        std::cout
            << "Usage:\n"
            << "  " << argv[0] << " --out-dir <dir> --depths 24,36,48 --seed 42\n"
            << "Options:\n"
            << "  --chunk-elems   bf16 elements per write chunk (default 1<<20)\n";
        return 0;
      } else {
        throw std::runtime_error("unknown arg: " + a);
      }
    }

    std::vector<int> depths;
    if (!parse_csv_ints(depths_csv, depths)) {
      throw std::runtime_error("failed parsing --depths: " + depths_csv);
    }

    std::filesystem::create_directories(out_dir);

    constexpr int max_seq_len = 1024;
    constexpr int vocab_size = 50257;
    constexpr int padded_vocab_size = 50304;

    auto sizes = default_supported_sizes();

    for (int depth : depths) {
      auto it = std::find_if(sizes.begin(), sizes.end(), [&](const GPT2Size& s) { return s.depth == depth; });
      if (it == sizes.end()) {
        std::cerr << "Unsupported depth: " << depth << "\n";
        return 1;
      }

      const GPT2Size& sz = *it;
      const int L = sz.depth;
      const int C = sz.channels;
      const int NH = sz.num_heads;

      // Parameter tensors in the exact order train_gpt2_simple.cu expects:
      // wte, wpe, ln1w, ln1b, qkvw, qkvb, attprojw, attprojb, ln2w, ln2b, fcw, fcb, fcprojw, fcprojb, lnfw, lnfb
      const uint64_t V = static_cast<uint64_t>(vocab_size);
      const uint64_t Vp = static_cast<uint64_t>(padded_vocab_size);
      const uint64_t L_u = static_cast<uint64_t>(L);
      const uint64_t C_u = static_cast<uint64_t>(C);

      const uint64_t wte = Vp * C_u;            // (padded_vocab_size * C)
      const uint64_t wte_init = V * C_u;       // only first vocab_size rows initialized
      const uint64_t wpe = static_cast<uint64_t>(max_seq_len) * C_u;
      const uint64_t ln1w = L_u * C_u;
      const uint64_t ln1b = L_u * C_u;
      const uint64_t qkvw = L_u * (3u * C_u) * C_u;
      const uint64_t qkvb = L_u * (3u * C_u);
      const uint64_t attprojw = L_u * C_u * C_u;
      const uint64_t attprojb = L_u * C_u;
      const uint64_t ln2w = L_u * C_u;
      const uint64_t ln2b = L_u * C_u;
      const uint64_t fcw = L_u * (4u * C_u) * C_u;
      const uint64_t fcb = L_u * (4u * C_u);
      const uint64_t fcprojw = L_u * C_u * (4u * C_u);
      const uint64_t fcprojb = L_u * C_u;
      const uint64_t lnfw = C_u;
      const uint64_t lnfb = C_u;

      const long double residual_scale = 1.0L / std::sqrt(2.0L * static_cast<long double>(L));
      const float scale_weight = 0.02f;
      const float scale_proj = 0.02f * static_cast<float>(residual_scale);

      const uint64_t num_parameters =
          wte + wpe + ln1w + ln1b + qkvw + qkvb + attprojw + attprojb + ln2w + ln2b + fcw + fcb +
          fcprojw + fcprojb + lnfw + lnfb;

      const uint64_t header_bytes = 256u * sizeof(int32_t);
      const uint64_t total_bytes = header_bytes + num_parameters * sizeof(uint16_t); // bf16 is 2 bytes

      std::ostringstream path;
      path << out_dir;
      if (!out_dir.empty() && out_dir.back() != '/') path << '/';
      path << "gpt2_" << sz.tag << "_bf16.bin";

      std::cout << "Generating depth=" << depth << " (C=" << C << ", NH=" << NH << ") -> " << path.str()
                << "\n";
      std::cout << "  num_parameters=" << static_cast<unsigned long long>(num_parameters)
                << " => file_bytes=" << static_cast<unsigned long long>(total_bytes) << "\n";

      std::ofstream out(path.str(), std::ios::binary | std::ios::out | std::ios::trunc);
      if (!out) throw std::runtime_error("failed to open output: " + path.str());

      // Header: 256 int32, little-endian.
      int32_t header[256];
      std::memset(header, 0, sizeof(header));
      header[0] = 20240326;
      header[1] = 5; // bf16 version
      header[2] = max_seq_len;
      header[3] = vocab_size;
      header[4] = L;
      header[5] = NH;
      header[6] = C;
      header[7] = padded_vocab_size;
      out.write(reinterpret_cast<const char*>(header), sizeof(header));
      if (!out) throw std::runtime_error("failed writing header");

      std::mt19937 rng(seed);

      // wte: random init for first V*C elements, remaining zeros.
      if (wte_init > 0) write_random_bf16(out, wte_init, scale_weight, rng, chunk_elems);
      if (wte > wte_init) write_const_u16(out, 0u, wte - wte_init, chunk_elems);

      // wpe
      if (wpe > 0) write_random_bf16(out, wpe, scale_weight, rng, chunk_elems);

      // ln1w, ln2w, lnfw
      const uint16_t one_bf16 = float_to_bf16_rne(1.0f);
      if (ln1w > 0) write_const_u16(out, one_bf16, ln1w, chunk_elems);
      if (ln1b > 0) write_const_u16(out, 0u, ln1b, chunk_elems);

      // qkvw
      if (qkvw > 0) write_random_bf16(out, qkvw, scale_weight, rng, chunk_elems);
      if (qkvb > 0) write_const_u16(out, 0u, qkvb, chunk_elems);

      // attprojw
      if (attprojw > 0) write_random_bf16(out, attprojw, scale_proj, rng, chunk_elems);
      if (attprojb > 0) write_const_u16(out, 0u, attprojb, chunk_elems);

      // ln2
      if (ln2w > 0) write_const_u16(out, one_bf16, ln2w, chunk_elems);
      if (ln2b > 0) write_const_u16(out, 0u, ln2b, chunk_elems);

      // fc
      if (fcw > 0) write_random_bf16(out, fcw, scale_weight, rng, chunk_elems);
      if (fcb > 0) write_const_u16(out, 0u, fcb, chunk_elems);

      // fcproj
      if (fcprojw > 0) write_random_bf16(out, fcprojw, scale_proj, rng, chunk_elems);
      if (fcprojb > 0) write_const_u16(out, 0u, fcprojb, chunk_elems);

      // ln_f
      if (lnfw > 0) write_const_u16(out, one_bf16, lnfw, chunk_elems);
      if (lnfb > 0) write_const_u16(out, 0u, lnfb, chunk_elems);

      out.flush();
      if (!out) throw std::runtime_error("flush failed");
      out.close();

      // Basic size check (best-effort).
      std::ifstream check(path.str(), std::ios::binary | std::ios::ate);
      auto sz_bytes = static_cast<uint64_t>(check.tellg());
      if (sz_bytes != total_bytes) {
        std::cerr << "WARNING: size mismatch for " << path.str() << ": got " << sz_bytes
                  << " expected " << total_bytes << "\n";
      }
    }

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

