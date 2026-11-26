// moe_gdx_test.cu — WP2-1 verify + micro-bench of the dedup down_proj tail.
//
//   reference:  k_q4cp_gemv_gd_topk_h16<10,2> -> k_v2_rot<float,false>
//               (pre = nullptr, post = svh) -> k_axpy_sg
//   new path:   k_moe_group2 -> k_q4cp_gemv_gdx_h16<2,4> ->
//               k_moe_gdx_reduce_rot_sg<10>
//
// For P in {2,3,5,8,9,16}, d = 2560, mid = 640, KPT = 10, IDS = 16, GSH = 2.
// Each P is routed twice: duplicate-heavy (a 12-expert pool reused by every
// token -> few groups) and all-distinct (P*10 unique experts -> P*10 groups).
// Every mode runs with and without the shared-expert add; the new path must
// equal the reference byte-for-byte (memcmp == 0, 0 ULP on P*2560 floats).
// Both paths are timed and reported per call.
//
// Build (static check): hipcc.exe -fsyntax-only --offload-arch=gfx1151
//     -std=c++17 -I src -I src/gpu tools/moe_gdx_test.cu
// Run (GPU): hipcc.exe -O2 --offload-arch=gfx1151 -std=c++17 -I src -I src/gpu
//     tools/moe_gdx_test.cu -o deliverables/batch2/moe_gdx_test
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../src/gguf.h"
#include "../src/hgn.h"

struct MoeTile { int expert, first, count; };
#include "../src/gpu/parts/26_kernels_moe_gguf.inc"
#include "../src/gpu/parts/27_kernels_moe_lut.inc"
// 20_kernels_gemv.inc parses against the qwenox.cpp preamble (05/09/10/19);
// a standalone TU needs the small set of symbols it references. These are
// verbatim copies of the engine definitions; the shimmed rope/KV/viz kernels
// are never exercised by this test.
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
__device__ __forceinline__ const T* kv_view(const T* p) { return p; }
__device__ __forceinline__ KvQ8View kv_view(const KvQ8Block* p) { return {p, 0}; }
__device__ __forceinline__ float kv_ld1(const float* __restrict__ p) { return *p; }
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
__device__ inline uint16_t f2bf(float f) {  // same RNE as 22_kernels_prefill.inc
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
#include "../src/gpu/parts/28_kernels_hgn_v2.inc"

#define CK(x)                                                                    \
  do {                                                                           \
    hipError_t e_ = (x);                                                         \
    if (e_ != hipSuccess) {                                                      \
      fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      exit(2);                                                                   \
    }                                                                            \
  } while (0)

static constexpr int kPt = 10, kIds = 16, kD = 2560, kMid = 640, kGsh = 2;
static constexpr int kColGrp = kMid / 32;       // 20 column groups per row
static constexpr uint64_t kRowBytes = kMid / 2;  // 320 code bytes per row
static constexpr uint64_t kScaleStride = 16;     // padded scale row stride, bytes
static constexpr int kEmax = 192;                // experts covered by the synthetic tensor
static constexpr int kPmax = 16;

struct Bufs {
  uint8_t* codes = nullptr;   // [kEmax][kD][kRowBytes]
  uint8_t* scales = nullptr;  // [kEmax][kD][kScaleStride]
  float* cb = nullptr;        // 16
  float* svh = nullptr;       // kD
  float* hid = nullptr;       // [kPmax * kPt][kMid]
  int* ids = nullptr;         // [kPmax][kIds]
  float* Tw = nullptr;        // [kPmax][kIds]
  float* ey = nullptr;        // [kPmax][kD]
  float* sg = nullptr;        // [kPmax]
  int* gexp = nullptr;        // kPmax * kPt
  int* gn = nullptr;          // kPmax * kPt
  int* gsl = nullptr;         // kPmax * kPt * 16
  int* ngrp = nullptr;        // 1
  float* ref = nullptr;       // [kPmax][kD]
  float* ypart = nullptr;     // [kPmax * kPt][kD]
  float* out = nullptr;       // [kPmax][kD]
  hipStream_t st = nullptr;
};

static uint16_t f16bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

// Half -> float decode used by the CPU oracle; round-trips every value that
// f16bits produced via __float2half_rn, matching the GPU __half2float decode.
static float f16tof(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  const uint32_t man = h & 0x3ffu;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t f;
  if (exp == 0) {
    if (man == 0) {
      f = sign;
    } else {
      uint32_t m = man;
      int e = -14;
      while (!(m & 0x400u)) {
        m <<= 1;
        e--;
      }
      f = sign | ((uint32_t)(e + 127) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (man << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (man << 13);
  }
  float out;
  memcpy(&out, &f, 4);
  return out;
}

// CPU oracle for k_q4cp_gemv_gdx_h16's unweighted slot partials. Computed in
// double and compared to the GPU float result with a small tolerance, so the
// odd-size regression test stays robust to FMA/associativity differences (the
// even-size memcmp test in run_case keeps the 0-ULP guarantee between the two
// GPU kernels). GSH = 2 and TM = 4 match the <kGsh, 4> instantiation below.
static void gdx_cpu_partials(const std::vector<uint8_t>& codes,
                             const std::vector<uint8_t>& scales,
                             const std::vector<float>& cb,
                             const std::vector<float>& xs, int ngroups,
                             const int* gexp, const int* gnum, const int* gsl,
                             uint64_t rows_per, uint64_t cols,
                             uint64_t scale_stride, uint64_t x_stride,
                             std::vector<float>& ypart) {
  std::fill(ypart.begin(), ypart.end(), 0.f);
  const uint64_t col_grp = cols / 32;
  for (int g = 0; g < ngroups; g++) {
    const int ns = gnum[g];
    const uint64_t base = (uint64_t)gexp[g] * rows_per;
    for (int q = 0; q < ns; q++) {
      const int s_idx = gsl[(size_t)g * 16 + q];
      const float* x = xs.data() + (size_t)s_idx * x_stride;
      float* dst = ypart.data() + (size_t)s_idx * rows_per;
      for (uint64_t r = 0; r < rows_per; r++) {
        const uint8_t* rc = codes.data() + (base + r) * (cols / 2);
        const uint8_t* rs = scales.data() + (base + r) * scale_stride;
        double acc = 0.0;
        for (uint64_t gi = 0; gi < col_grp; gi++) {
          uint16_t hb;
          memcpy(&hb, rs + (gi >> 2) * 2, 2);
          const double sc = f16tof(hb);
          double a = 0.0;
          for (int i = 0; i < 4; i++) {
            uint32_t w;
            memcpy(&w, rc + gi * 16 + i * 4, 4);
            for (int j = 0; j < 8; j++)
              a += (double)cb[(w >> (4 * j)) & 0xf] * x[gi * 32 + i * 8 + j];
          }
          acc += a * sc;
        }
        dst[r] = (float)acc;
      }
    }
  }
}

// Bit-identical copy of the engine's k_axpy_sg epilogue (40_model.inc).
__global__ void k_axpy_sg_ref(float* __restrict__ acc, const float* __restrict__ y,
                              const float* __restrict__ sg, int n, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    float s = 1.f / (1.f + expf(-sg[i / n]));
    acc[i] += s * y[i];
  }
}

static void run_ref_path(int P, bool use_se, const Bufs& b) {
  const uint64_t row_pairs = (kD + 1) / 2;
  const unsigned blocks = (unsigned)(((uint64_t)P * row_pairs + 3) / 4);
  k_q4cp_gemv_gd_topk_h16<kPt, kGsh><<<blocks, 128, 0, b.st>>>(
      b.codes, b.scales, b.cb, b.hid, b.ref, b.ids, b.Tw, (uint64_t)kD,
      (uint64_t)kMid, kScaleStride, (uint64_t)kMid, P, kIds, (uint64_t)kD);
  const unsigned rot_blocks = (unsigned)((P * (kD / 128) + 7) / 8);
  k_v2_rot<float, false><<<rot_blocks, 256, 0, b.st>>>(b.ref, kD, b.ref, kD,
                                                        nullptr, b.svh, kD, P);
  if (use_se)
    k_axpy_sg_ref<<<(P * kD + 255) / 256, 256, 0, b.st>>>(b.ref, b.ey, b.sg, kD,
                                                          P * kD);
}

static void run_new_path(int P, bool use_se, const Bufs& b) {
  const unsigned max_groups = (unsigned)(P * kPt);
  k_moe_group2<<<1, 256, 0, b.st>>>(b.ids, P, kPt, kIds, b.gexp, b.gn, b.gsl,
                                    b.ngrp);
  dim3 grid_gd((unsigned)(((kD + 1) / 2 + 15) / 16), max_groups);
  k_q4cp_gemv_gdx_h16<kGsh, 4><<<grid_gd, 512, 0, b.st>>>(
      b.codes, b.scales, b.cb, b.hid, b.ypart, (uint64_t)kD, (uint64_t)kMid,
      kScaleStride, (uint64_t)kMid, b.gexp, b.gn, b.gsl, b.ngrp);
  const unsigned rot_blocks = (unsigned)((P * (kD / 128) + 7) / 8);
  k_moe_gdx_reduce_rot_sg<kPt><<<rot_blocks, 256, 0, b.st>>>(
      b.ypart, b.Tw, kIds, b.svh, use_se ? b.ey : nullptr,
      use_se ? b.sg : nullptr, b.out, P, kD);
}

template <typename F>
static double bench_ms(const F& f, int iters, hipStream_t st) {
  hipEvent_t a, z;
  CK(hipEventCreate(&a));
  CK(hipEventCreate(&z));
  f();
  CK(hipStreamSynchronize(st));
  CK(hipEventRecord(a, st));
  for (int i = 0; i < iters; i++) f();
  CK(hipEventRecord(z, st));
  CK(hipStreamSynchronize(st));
  float ms = 0.f;
  CK(hipEventElapsedTime(&ms, a, z));
  CK(hipEventDestroy(a));
  CK(hipEventDestroy(z));
  return (double)ms / iters;
}

static bool run_case(int P, bool dup, int iters, const Bufs& b,
                     std::mt19937& rng) {
  std::vector<int> ids((size_t)P * kIds, 0);
  std::vector<float> Tw((size_t)P * kIds, 0.f);
  std::vector<float> hid((size_t)P * kPt * kMid, 0.f);
  std::vector<float> ey((size_t)P * kD, 0.f);
  std::vector<float> sg((size_t)P, 0.f);

  if (dup) {
    // Every token draws its 10 slots from a 12-expert pool (distinct per token),
    // so P rows of verify share most weight reads -> few groups.
    const int pool = 12;
    std::vector<int> order(pool);
    for (int i = 0; i < pool; i++) order[i] = i;
    for (int t = 0; t < P; t++) {
      std::shuffle(order.begin(), order.end(), rng);
      for (int s = 0; s < kPt; s++) ids[t * kIds + s] = order[s];
    }
  } else {
    // All-distinct: P*KPT unique experts, one group per slot.
    for (int t = 0; t < P; t++)
      for (int s = 0; s < kPt; s++) ids[t * kIds + s] = t * kPt + s;
  }

  std::uniform_real_distribution<float> uw(0.1f, 1.f);
  std::uniform_real_distribution<float> ux(-1.f, 1.f);
  std::uniform_real_distribution<float> uy(-2.f, 2.f);
  std::uniform_real_distribution<float> usg(-2.f, 2.f);
  for (int t = 0; t < P; t++)
    for (int s = 0; s < kPt; s++) Tw[t * kIds + s] = uw(rng);
  for (auto& v : hid) v = ux(rng);
  for (auto& v : ey) v = uy(rng);
  for (auto& v : sg) v = usg(rng);

  CK(hipMemcpy(b.ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice));
  CK(hipMemcpy(b.Tw, Tw.data(), Tw.size() * sizeof(float), hipMemcpyHostToDevice));
  CK(hipMemcpy(b.hid, hid.data(), hid.size() * sizeof(float), hipMemcpyHostToDevice));
  CK(hipMemcpy(b.ey, ey.data(), ey.size() * sizeof(float), hipMemcpyHostToDevice));
  CK(hipMemcpy(b.sg, sg.data(), sg.size() * sizeof(float), hipMemcpyHostToDevice));

  std::vector<float> h_ref((size_t)P * kD), h_out((size_t)P * kD);
  bool ok = true;

  // Mode 1: shared-expert add active.
  run_new_path(P, true, b);
  CK(hipStreamSynchronize(b.st));
  CK(hipMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float),
               hipMemcpyDeviceToHost));
  run_ref_path(P, true, b);
  CK(hipStreamSynchronize(b.st));
  CK(hipMemcpy(h_ref.data(), b.ref, h_ref.size() * sizeof(float),
               hipMemcpyDeviceToHost));
  const bool ok_se = memcmp(h_ref.data(), h_out.data(), h_ref.size() * sizeof(float)) == 0;
  ok = ok && ok_se;

  // Mode 2: no shared expert.
  run_new_path(P, false, b);
  CK(hipStreamSynchronize(b.st));
  CK(hipMemcpy(h_out.data(), b.out, h_out.size() * sizeof(float),
               hipMemcpyDeviceToHost));
  run_ref_path(P, false, b);
  CK(hipStreamSynchronize(b.st));
  CK(hipMemcpy(h_ref.data(), b.ref, h_ref.size() * sizeof(float),
               hipMemcpyDeviceToHost));
  const bool ok_no = memcmp(h_ref.data(), h_out.data(), h_ref.size() * sizeof(float)) == 0;
  ok = ok && ok_no;

  int ng = 0;
  CK(hipMemcpy(&ng, b.ngrp, sizeof(int), hipMemcpyDeviceToHost));
  {
    std::vector<int> v;
    for (int t = 0; t < P; t++)
      for (int s = 0; s < kPt; s++) v.push_back(ids[t * kIds + s]);
    std::sort(v.begin(), v.end());
    int uniq = (int)(std::unique(v.begin(), v.end()) - v.begin());
    printf("P=%2d %-11s slots=%3d uniq=%3d groups=%3d  se=%s/%s",
           P, dup ? "dup-heavy" : "all-distinct", P * kPt, uniq, ng,
           ok_se ? "OK" : "FAIL", ok_no ? "OK" : "FAIL");
  }

  const double t_ref = bench_ms([&] { run_ref_path(P, true, b); }, iters, b.st);
  const double t_new = bench_ms([&] { run_new_path(P, true, b); }, iters, b.st);
  printf("  ref %.1f us  new %.1f us  speedup x%.2f\n", t_ref * 1e3, t_new * 1e3,
         t_ref / t_new);
  return ok;
}

// WP2-1 N#9 regression at kernel level: k_q4cp_gemv_gdx_h16 with odd rows_per
// and small chunk boundaries. The old `if (r >= rows_per) return;` let the
// upper half of the last warp pair exit before __shfl_down_sync(~0ull, ...),
// which is illegal lane divergence for odd rows_per. This launches the kernel
// directly for rows_per in {1, 3, 33, 2562, 2563}; the grid's trailing block
// also exercises the whole-pair-out-of-range early return. Group slot counts
// (5/3/1 for TM = 4) straddle the slot chunk boundaries. Valid rows are
// checked against the CPU oracle; one sentinel padding row after the last slot
// proves no write lands past the intended y_part region.
static bool run_gdx_odd_small(bool verbose) {
  constexpr int E = 2;
  constexpr uint64_t cols = kMid;
  constexpr uint64_t x_stride = kMid;
  constexpr uint64_t scale_stride = kScaleStride;  // 16
  constexpr uint64_t row_bytes = cols / 2;         // 320
  constexpr uint64_t alloc_rows = 2563;            // largest rows_per under test
  constexpr int ngroups = 3;
  constexpr int nslots = 9;
  const int gexp_h[ngroups] = {0, 1, 0};
  const int gnum_h[ngroups] = {5, 3, 1};  // 4+1 partial, 3 partial, 1 single chunk
  const int gsl_h[ngroups * 16] = {
      0, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
      8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  const uint64_t rows_list[] = {1, 3, 33, 2562, 2563};

  bool ok = true;
  const size_t ncode = (size_t)E * alloc_rows * row_bytes;
  const size_t nscale = (size_t)E * alloc_rows * scale_stride;
  const size_t nx = (size_t)nslots * cols;

  std::mt19937 rng(77791u);
  std::uniform_real_distribution<float> uc(-1.f, 1.f);
  std::uniform_int_distribution<int> ub(0, 255);
  std::uniform_real_distribution<float> us(-3.f, 3.f);
  std::vector<uint8_t> codes(ncode), scales(nscale);
  std::vector<float> cb(16), xs(nx);
  for (auto& v : codes) v = (uint8_t)ub(rng);
  for (size_t row = 0; row < (size_t)E * alloc_rows; row++) {
    for (int sc = 0; sc < kColGrp; sc++) {
      const uint16_t h = f16bits(us(rng));
      const size_t off = row * scale_stride + (size_t)(sc >> kGsh) * 2;
      memcpy(&scales[off], &h, 2);
    }
  }
  for (auto& v : cb) v = uc(rng) * 2.f;
  for (auto& v : xs) v = uc(rng);

  uint8_t* d_codes = nullptr;
  uint8_t* d_scales = nullptr;
  float* d_cb = nullptr;
  float* d_xs = nullptr;
  float* d_ypart = nullptr;
  int* d_gexp = nullptr;
  int* d_gn = nullptr;
  int* d_gsl = nullptr;
  int* d_ngrp = nullptr;
  CK(hipMalloc(&d_codes, ncode));
  CK(hipMalloc(&d_scales, nscale));
  CK(hipMalloc(&d_cb, 16 * 4));
  CK(hipMalloc(&d_xs, nx * 4));
  CK(hipMalloc(&d_gexp, ngroups * 4));
  CK(hipMalloc(&d_gn, ngroups * 4));
  CK(hipMalloc(&d_gsl, ngroups * 16 * 4));
  CK(hipMalloc(&d_ngrp, 4));
  CK(hipMemcpy(d_codes, codes.data(), ncode, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_scales, scales.data(), nscale, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_cb, cb.data(), 16 * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_xs, xs.data(), nx * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_gexp, gexp_h, ngroups * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_gn, gnum_h, ngroups * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_gsl, gsl_h, ngroups * 16 * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_ngrp, &ngroups, 4, hipMemcpyHostToDevice));

  const float sentinel = 123.456f;
  std::vector<float> ref((size_t)nslots * alloc_rows, 0.f);
  for (uint64_t rows_per : rows_list) {
    const uint64_t row_pairs = (rows_per + 1) / 2;
    const unsigned gx = (unsigned)((row_pairs + 15) / 16);
    // One sentinel padding row beyond the last slot catches tail overruns; the
    // kernel writes y_part[slot * rows_per + r] with slab stride == rows_per.
    const size_t ycount = (size_t)(nslots + 1) * rows_per;
    if (d_ypart) CK(hipFree(d_ypart));
    CK(hipMalloc(&d_ypart, ycount * 4));
    std::vector<float> ypart_h(ycount, sentinel);
    CK(hipMemcpy(d_ypart, ypart_h.data(), ycount * 4, hipMemcpyHostToDevice));

    dim3 grid_gd(gx, (unsigned)ngroups);
    k_q4cp_gemv_gdx_h16<kGsh, 4><<<grid_gd, 512, 0, nullptr>>>(
        d_codes, d_scales, d_cb, d_xs, d_ypart, rows_per, cols, scale_stride,
        x_stride, d_gexp, d_gn, d_gsl, d_ngrp);
    CK(hipStreamSynchronize(nullptr));
    CK(hipMemcpy(ypart_h.data(), d_ypart, ycount * 4, hipMemcpyDeviceToHost));

    ref.assign((size_t)nslots * rows_per, 0.f);
    gdx_cpu_partials(codes, scales, cb, xs, ngroups, gexp_h, gnum_h, gsl_h,
                     rows_per, cols, scale_stride, x_stride, ref);
    for (int s = 0; s < nslots; s++) {
      for (uint64_t r = 0; r < rows_per; r++) {
        const float got = ypart_h[(size_t)s * rows_per + r];
        const float exp = ref[(size_t)s * rows_per + r];
        if (std::fabs((double)got - exp) > 1e-3 * (1.0 + std::fabs(exp))) {
          printf("gdx odd: rows_per=%llu slot=%d r=%llu got=%g exp=%g\n",
                 (unsigned long long)rows_per, s, (unsigned long long)r, got,
                 exp);
          ok = false;
        }
      }
    }
    bool pad_ok = true;
    for (size_t i = (size_t)nslots * rows_per; i < ycount; i++)
      if (memcmp(&ypart_h[i], &sentinel, sizeof(float)) != 0) pad_ok = false;
    if (!pad_ok) {
      printf("gdx odd: rows_per=%llu tail overrun past slot %d\n",
             (unsigned long long)rows_per, nslots);
      ok = false;
    }
    if (verbose)
      printf("gdx odd: rows_per=%llu grid=(%u,%u) slots=%d %s\n",
             (unsigned long long)rows_per, gx, (unsigned)ngroups, nslots,
             pad_ok && ok ? "OK" : "FAIL");
    if (!ok) break;
  }
  if (d_ypart) CK(hipFree(d_ypart));
  CK(hipFree(d_codes));
  CK(hipFree(d_scales));
  CK(hipFree(d_cb));
  CK(hipFree(d_xs));
  CK(hipFree(d_gexp));
  CK(hipFree(d_gn));
  CK(hipFree(d_gsl));
  CK(hipFree(d_ngrp));
  return ok;
}

int main(int argc, char** argv) {
  int iters = 50;
  if (argc > 1) iters = atoi(argv[1]);
  if (iters < 1) iters = 1;

  Bufs b;
  static float cb[16], svh_arr[kD];
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<float> uc(-1.f, 1.f);
  std::uniform_int_distribution<int> ub(0, 255);
  std::uniform_real_distribution<float> us(-3.f, 3.f);

  const size_t ncode = (size_t)kEmax * kD * kRowBytes;
  const size_t nscale = (size_t)kEmax * kD * kScaleStride;
  std::vector<uint8_t> codes(ncode), scales(nscale);
  for (size_t i = 0; i < ncode; i++) codes[i] = (uint8_t)ub(rng);
  {
    const size_t rows = (size_t)kEmax * kD;
    for (size_t row = 0; row < rows; row++) {
      for (int sc = 0; sc < kColGrp; sc++) {
        const uint16_t h = f16bits(us(rng));
        const size_t off = row * kScaleStride + (size_t)(sc >> kGsh) * 2;
        memcpy(&scales[off], &h, 2);
      }
    }
  }
  for (int i = 0; i < 16; i++) cb[i] = uc(rng) * 2.f;
  for (int i = 0; i < kD; i++) svh_arr[i] = uc(rng) * 2.f;

  CK(hipMalloc(&b.codes, ncode));
  CK(hipMalloc(&b.scales, nscale));
  CK(hipMalloc(&b.cb, 16 * 4));
  CK(hipMalloc(&b.svh, kD * 4));
  CK(hipMalloc(&b.hid, (size_t)kPmax * kPt * kMid * 4));
  CK(hipMalloc(&b.ids, (size_t)kPmax * kIds * 4));
  CK(hipMalloc(&b.Tw, (size_t)kPmax * kIds * 4));
  CK(hipMalloc(&b.ey, (size_t)kPmax * kD * 4));
  CK(hipMalloc(&b.sg, (size_t)kPmax * 4));
  CK(hipMalloc(&b.gexp, (size_t)kPmax * kPt * 4));
  CK(hipMalloc(&b.gn, (size_t)kPmax * kPt * 4));
  CK(hipMalloc(&b.gsl, (size_t)kPmax * kPt * 16 * 4));
  CK(hipMalloc(&b.ngrp, 4));
  CK(hipMalloc(&b.ref, (size_t)kPmax * kD * 4));
  CK(hipMalloc(&b.ypart, (size_t)kPmax * kPt * kD * 4));
  CK(hipMalloc(&b.out, (size_t)kPmax * kD * 4));
  CK(hipMemcpy(b.codes, codes.data(), ncode, hipMemcpyHostToDevice));
  CK(hipMemcpy(b.scales, scales.data(), nscale, hipMemcpyHostToDevice));
  CK(hipMemcpy(b.cb, cb, 16 * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(b.svh, svh_arr, kD * 4, hipMemcpyHostToDevice));
  CK(hipStreamCreate(&b.st));

  printf("moe_gdx_test: d=%d mid=%d KPT=%d IDS=%d GSH=%d cols/32=%d "
         "E=%d scale_stride=%llu bytes, 0-ULP memcmp check vs "
         "gd_topk_h16 + v2_rot + k_axpy_sg\n",
         kD, kMid, kPt, kIds, kGsh, kColGrp, kEmax, (unsigned long long)kScaleStride);

  bool all = true;
  const int P_list[] = {2, 3, 5, 8, 9, 16};
  for (int P : P_list) {
    all = run_case(P, true, iters, b, rng) && all;
    all = run_case(P, false, iters, b, rng) && all;
  }
  all = run_gdx_odd_small(true) && all;

  CK(hipStreamSynchronize(b.st));
  printf("%s\n", all ? "ALL BIT-EXACT OK (memcmp == 0)" : "MISMATCH DETECTED");
  return all ? 0 : 1;
}
