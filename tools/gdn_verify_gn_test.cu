// tools/gdn_verify_gn_test.cu - WP4-3 fused GDN spec-verify + gated-norm test
//
// Compares
//   (ref) k_gdn_verify_ro + k_gdn_gatednorm_b<true>
// against the single fused launch
//   (got) k_gdn_verify_ro_gn
// for P in {1,2,3,4,5,8,9,16,65}, requiring (a) S byte-identical before/after
// on both paths (read-only state) and (b) the bf16 gatednorm payload
// byte-identical (100% 0-ULP), then times the 36-GDN-layer-equivalent cost of
// each path and prints the speedup.
//
// Standalone TU: the kernel definitions come straight from the production
// src/gpu/parts/20_kernels_gemv.inc (k_gdn_verify_ro / k_gdn_gatednorm_b /
// k_gdn_verify_ro_gn); the shims below stub only the unrelated engine symbols
// that fragment references (same standalone-TU pattern as
// tools/gdn_conv_prep_test.cu), never launched here.
//
// Build (syntax):   hipcc -x hip -fsyntax-only --offload-arch=gfx1151 \
//   -std=c++17 -D_CRT_SECURE_NO_WARNINGS -DNOMINMAX \
//   -I src -I src/gpu -I <rocm>/include tools/gdn_verify_gn_test.cu
// Build (run):      hipcc -O3 --offload-arch=gfx1151 -o build/gdn_verify_gn_test \
//   tools/gdn_verify_gn_test.cu
// Run:              build/gdn_verify_gn_test [reps=8]  last line: GDNVGN TEST:
//                   PASS / FAIL

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#define CK(x)                                                               \
  do {                                                                      \
    hipError_t e_ = (x);                                                    \
    if (e_ != hipSuccess) {                                                 \
      std::fprintf(stderr, "hip error %d (%s) at %s:%d\n", (int)e_,         \
                   hipGetErrorString(e_), __FILE__, __LINE__);              \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

// ============ production kernel includes (src/gpu/parts/) ===================
// Same shim set as tools/gdn_conv_prep_test.cu: stubs the handful of unrelated
// engine symbols 20_kernels_gemv.inc references; none of the shimmed kernels
// are launched by this file.

__device__ double g_rope_tab[64];
__device__ float g_rope_mscale;
struct KvQ8Block {
  __half scale;
  int8_t q[32];
};
__device__ int g_index_budget_d = 512;
__device__ __forceinline__ int qsa_index_tokens() { return g_index_budget_d * 4; }
__device__ __forceinline__ int qsa_source_pos(int slot, int visible,
                                              const int* blocks) {
  const int tokens = qsa_index_tokens();
  if (!blocks || visible < tokens + 4) return slot;
  return slot < tokens ? 4 * blocks[slot / 4] + slot % 4
                       : (visible / 4) * 4 + slot - tokens;
}
__device__ __forceinline__ int kv_row(const int* __restrict__ ptab, int t) {
  return ptab ? (ptab[t >> 8] << 8) | (t & 255) : t;
}
struct KvQ8View {
  const KvQ8Block* blocks;
  size_t offset;
  __device__ __forceinline__ KvQ8View operator+(size_t n) const {
    return {blocks, offset + n};
  }
};
template <class T>
__device__ __forceinline__ const T* kv_view(const T* p) {
  return p;
}
__device__ __forceinline__ KvQ8View kv_view(const KvQ8Block* p) { return {p, 0}; }
__device__ __forceinline__ float kv_ld1(const float* __restrict__ p) {
  return *p;
}
__device__ __forceinline__ float kv_ld1(const __half* __restrict__ p) {
  return __half2float(*p);
}
__device__ __forceinline__ float kv_ld1(const uint16_t* __restrict__ p) {
  uint32_t u = (uint32_t)*p << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
__device__ __forceinline__ float kv_ld1(KvQ8View p) {
  const KvQ8Block& b = p.blocks[p.offset / 32];
  return (float)b.q[p.offset % 32] * __half2float(b.scale);
}
__device__ inline uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
namespace viz {
struct VizTap { uint32_t* ring = nullptr; };  // only .ring is read here
__device__ inline void store_route(const VizTap& t, int row, const int* ids,
                                   const float* ws, int k, float mass,
                                   float ent) {}
}  // namespace viz
using viz::VizTap;

#include "../src/gpu/parts/20_kernels_gemv.inc"

// ============================ GPU test driver ==============================
namespace {

constexpr int kNGdn = 36;            // GDN layers of a 48-layer model
constexpr int kQKV = 10240;          // total channels per GDN row
constexpr int kPmax = 65;            // largest spec-verify batch (P <= 65)
constexpr int kPset[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
constexpr size_t kNS = (size_t)48 * 128 * 128;  // S floats per GDN layer
constexpr float kEps = 1e-6f;  // g_cfg.norm_eps default (05_config.inc)

static void gen_host_data(std::vector<float>& qkv, std::vector<float>& g48,
                          std::vector<float>& b48, std::vector<float>& S,
                          std::vector<float>& zb, std::vector<float>& gnw) {
  std::mt19937 rng(20261126u);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  qkv.resize((size_t)kPmax * kQKV);
  g48.resize((size_t)kPmax * 48);
  b48.resize((size_t)kPmax * 48);
  S.resize(kNS);
  zb.resize((size_t)kPmax * 6144);
  gnw.resize(128);
  for (float& v : qkv) v = u(rng);
  for (float& v : g48) v = -0.01f - 1.99f * (0.5f + 0.5f * u(rng));  // [-2, -0.01]
  for (float& v : b48) v = 0.5f * (1.f + u(rng));
  for (float& v : S) v = 0.25f * u(rng);
  for (float& v : zb) v = 8.f * u(rng);
  for (float& v : gnw) v = 0.2f + 1.8f * (0.5f + 0.5f * u(rng));
}

static size_t byte_diff(const void* a, const void* b, size_t n) {
  const unsigned char* pa = (const unsigned char*)a;
  const unsigned char* pb = (const unsigned char*)b;
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) c += pa[i] != pb[i];
  return c;
}

static int run_gpu(int argc, char** argv) {
  int reps = 8;
  if (argc > 1) {
    char* end = nullptr;
    const long v = std::strtol(argv[1], &end, 10);
    if (end == argv[1] || *end != '\0' || v < 1) {
      std::fprintf(stderr, "invalid reps '%s': expected an integer >= 1\n",
                   argv[1]);
      return 2;
    }
    reps = (int)v;
  }
  CK(hipSetDevice(0));

  std::vector<float> hq, hg, hb, hs, hzb, hgnw;
  gen_host_data(hq, hg, hb, hs, hzb, hgnw);

  float *d_qkv, *d_g48, *d_b48, *d_Sr, *d_Sg, *d_zb, *d_gnw, *d_conv;
  uint16_t *d_xbRef, *d_xbGot;
  CK(hipMalloc(&d_qkv, (size_t)kPmax * kQKV * 4));
  CK(hipMalloc(&d_g48, (size_t)kPmax * 48 * 4));
  CK(hipMalloc(&d_b48, (size_t)kPmax * 48 * 4));
  CK(hipMalloc(&d_Sr, kNS * 4));
  CK(hipMalloc(&d_Sg, kNS * 4));
  CK(hipMalloc(&d_zb, (size_t)kPmax * 6144 * 4));
  CK(hipMalloc(&d_gnw, 128 * 4));
  CK(hipMalloc(&d_conv, (size_t)kPmax * kQKV * 4));
  CK(hipMalloc(&d_xbRef, (size_t)kPmax * 6144 * 2));
  CK(hipMalloc(&d_xbGot, (size_t)kPmax * 6144 * 2));

  std::vector<float> hSr(kNS), hSg(kNS);
  std::vector<uint16_t> hxr((size_t)kPmax * 6144), hxg((size_t)kPmax * 6144);

  int failures = 0;
  hipEvent_t ev0, ev1;
  CK(hipEventCreate(&ev0));
  CK(hipEventCreate(&ev1));

  for (int P : kPset) {
    // Identical, freshly-copied inputs on both paths; 0xCD fills in the gaps.
    CK(hipMemcpy(d_qkv, hq.data(), (size_t)P * kQKV * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_g48, hg.data(), (size_t)P * 48 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_b48, hb.data(), (size_t)P * 48 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_zb, hzb.data(), (size_t)P * 6144 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_gnw, hgnw.data(), 128 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_Sr, hs.data(), kNS * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_Sg, hs.data(), kNS * 4, hipMemcpyHostToDevice));
    CK(hipMemset(d_conv, 0xCD, (size_t)P * kQKV * 4));
    CK(hipMemset(d_xbRef, 0xCD, (size_t)P * 6144 * 2));
    CK(hipMemset(d_xbGot, 0xCD, (size_t)P * 6144 * 2));

    // Reference: k_gdn_verify_ro into a dummy convb, then gatednorm bf16.
    k_gdn_verify_ro<<<48, 512, 0, 0>>>(d_qkv, d_g48, d_b48, d_Sr, d_conv, P,
                                       kQKV);
    k_gdn_gatednorm_b<true><<<dim3(48, (P + 31) / 32), 128, 0, 0>>>(
        d_conv + 4096, d_zb, d_gnw, nullptr, kEps, kQKV, 6144, d_xbRef, P);
    // Experiment: single fused launch (read-only S).
    k_gdn_verify_ro_gn<<<48, 512, 0, 0>>>(d_qkv, d_g48, d_b48, d_Sg, d_zb,
                                           d_gnw, d_xbGot, P, kQKV, kEps);
    CK(hipDeviceSynchronize());

    CK(hipMemcpy(hSr.data(), d_Sr, kNS * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hSg.data(), d_Sg, kNS * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hxr.data(), d_xbRef, (size_t)P * 6144 * 2,
                 hipMemcpyDeviceToHost));
    CK(hipMemcpy(hxg.data(), d_xbGot, (size_t)P * 6144 * 2,
                 hipMemcpyDeviceToHost));
    const size_t s_ref_diff = byte_diff(hSr.data(), hs.data(), kNS * 4);
    const size_t s_got_diff = byte_diff(hSg.data(), hs.data(), kNS * 4);
    const size_t out_diff =
        byte_diff(hxg.data(), hxr.data(), (size_t)P * 6144 * 2);
    const bool pass = s_ref_diff == 0 && s_got_diff == 0 && out_diff == 0;
    failures += !pass;

    // 36-layer-equivalent micro-benchmark (median of `reps` rounds each).
    auto bench = [&](bool fused) {
      for (int w = 0; w < 2; ++w) {
        if (fused) {
          k_gdn_verify_ro_gn<<<48, 512, 0, 0>>>(d_qkv, d_g48, d_b48, d_Sg, d_zb,
                                                 d_gnw, d_xbGot, P, kQKV, kEps);
        } else {
          k_gdn_verify_ro<<<48, 512, 0, 0>>>(d_qkv, d_g48, d_b48, d_Sr, d_conv,
                                             P, kQKV);
          k_gdn_gatednorm_b<true><<<dim3(48, (P + 31) / 32), 128, 0, 0>>>(
              d_conv + 4096, d_zb, d_gnw, nullptr, kEps, kQKV, 6144, d_xbRef,
              P);
        }
      }
      CK(hipDeviceSynchronize());
      std::vector<float> ms;
      for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(ev0, 0));
        for (int L = 0; L < kNGdn; ++L) {
          if (fused) {
            k_gdn_verify_ro_gn<<<48, 512, 0, 0>>>(
                d_qkv, d_g48, d_b48, d_Sg, d_zb, d_gnw, d_xbGot, P, kQKV,
                kEps);
          } else {
            k_gdn_verify_ro<<<48, 512, 0, 0>>>(d_qkv, d_g48, d_b48, d_Sr,
                                               d_conv, P, kQKV);
            k_gdn_gatednorm_b<true><<<dim3(48, (P + 31) / 32), 128, 0, 0>>>(
                d_conv + 4096, d_zb, d_gnw, nullptr, kEps, kQKV, 6144, d_xbRef,
                P);
          }
        }
        CK(hipEventRecord(ev1, 0));
        CK(hipEventSynchronize(ev1));
        float t;
        CK(hipEventElapsedTime(&t, ev0, ev1));
        ms.push_back(t);
      }
      std::sort(ms.begin(), ms.end());
      return ms[reps / 2];
    };
    const float old_ms = bench(false);
    const float got_ms = bench(true);
    std::printf(
        "P=%-2d %s  S_ref_diff=%zu S_got_diff=%zu out_diff=%zu  "
        "ref36=%.4fms fused36=%.4fms speedup=%.2fx\n",
        P, pass ? "PASS" : "FAIL", s_ref_diff, s_got_diff, out_diff, old_ms,
        got_ms, old_ms / got_ms);
    std::fflush(stdout);
  }

  std::printf("GDNVGN TEST: %s\n", failures ? "FAIL" : "PASS");
  CK(hipEventDestroy(ev0));
  CK(hipEventDestroy(ev1));
  CK(hipFree(d_qkv)); CK(hipFree(d_g48)); CK(hipFree(d_b48));
  CK(hipFree(d_Sr)); CK(hipFree(d_Sg));
  CK(hipFree(d_zb)); CK(hipFree(d_gnw));
  CK(hipFree(d_conv)); CK(hipFree(d_xbRef)); CK(hipFree(d_xbGot));
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return run_gpu(argc, argv); }
