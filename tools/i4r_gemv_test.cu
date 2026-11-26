// i4r_gemv_test.cu - WP3-1 : arithmetic i4r (LinearI4R) decode vs LDS codebook.
//
// For every one of the five MoE GEMV kernels that the engine routes for dtype
// 23 (i4r) experts, instantiate LinearI4R = false (cb staged in LDS) and
// LinearI4R = true (register decode via q4_i4r_val) on identical inputs and
// assert byte-identical outputs (memcmp == 0, 0 ULP) for the four
// non-atomic kernels (gg, gg2, ggx, gd_topk_h16) and for the cross-CTA
// float-atomicAdd down kernel k_q4cp_gemv_gd at k = 1 (single expert, no
// cross-expert atomic ordering uncertainty). Because multi-expert atomicAdd
// order is nondeterministic, k_q4cp_gemv_gd at k = 10 is checked with a
// tolerance instead (max_abs < 1e-4 && rel_l2 < 1e-6). Shapes follow the real
// hgn v2 calls: d = 2560, mid = 640, P in {1,2,5,9}; gate-up
// (gg/gg2/ggx) rows_per = 2*mid = 1280 cols = d; down (gd/gd_topk_h16)
// rows_per = d cols = mid. Each kernel also reports a micro-benchmark time for
// both variants and the true-vs-false speedup.
//
// Static check: hipcc.exe -fsyntax-only --offload-arch=gfx1151 -std=c++17
//     -I src -I src/gpu tools/i4r_gemv_test.cu
// Run (GPU): hipcc.exe -O2 --offload-arch=gfx1151 -std=c++17 -I src -I src/gpu
//     tools/i4r_gemv_test.cu -o deliverables/batch3/i4r_gemv_test
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../src/gguf.h"
#include "../src/hgn.h"
struct MoeTile { int expert, first, count; };
// 20_kernels_gemv.inc parses against the qwenox.cpp preamble; a standalone TU
// needs the small set of symbols it references. These are verbatim copies of
// the engine definitions; the shimmed rope/KV/viz kernels are never launched.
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

#define CK(x)                                                                    \
  do {                                                                           \
    hipError_t e_ = (x);                                                         \
    if (e_ != hipSuccess) {                                                      \
      fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
      exit(2);                                                                   \
    }                                                                            \
  } while (0)

static constexpr int kKpt = 10, kGsh = 2, kIds = 16, kExpertMax = 48, kPmax = 9;
static constexpr uint64_t kD = 2560, kMid = 640;
static constexpr uint64_t kGuRows = 2 * kMid;        // 1280 gate-up output rows
static constexpr uint64_t kGuCols = kD;              // 2560 gate-up input cols
static constexpr uint64_t kGuRowBytes = kGuCols / 2; // 1280 code bytes / row
static constexpr uint64_t kGuScaleStr = 64;          // 40 scale bytes padded
static constexpr uint64_t kDnRows = kD;              // 2560 down output rows
static constexpr uint64_t kDnCols = kMid;            // 640 down input cols
static constexpr uint64_t kDnRowBytes = kDnCols / 2; // 320 code bytes / row
static constexpr uint64_t kDnScaleStr = 16;          // 10 scale bytes padded

static uint32_t g_rng = 0x9e3779b9u;
static uint32_t rnd32() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}
static float frand(float lo = -1.f, float hi = 1.f) {
  return lo + (hi - lo) * (rnd32() / 4294967296.f);
}
static uint16_t f16bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

struct Ctx {
  uint8_t* gu_codes = nullptr;   // [kExpertMax][kGuRows][kGuRowBytes]
  uint8_t* gu_scales = nullptr;  // [kExpertMax][kGuRows][kGuScaleStr]
  uint8_t* dn_codes = nullptr;   // [kExpertMax][kDnRows][kDnRowBytes]
  uint8_t* dn_scales = nullptr;  // [kExpertMax][kDnRows][kDnScaleStr]
  float* cb = nullptr;           // {-8..7}
  float* x = nullptr;            // [kPmax][kD] gate-up token activations
  float* xs = nullptr;           // [kPmax*kKpt][kMid] down slot activations
  int* ids = nullptr;            // [kPmax][kIds]
  float* ws = nullptr;           // [kPmax][kIds]
  float* y_ref = nullptr;        // [kPmax*kKpt][kGuRows]
  float* y_lin = nullptr;
  float* acc_ref = nullptr;      // [kPmax][kD]
  float* acc_lin = nullptr;
  float* out_ref = nullptr;      // [kPmax][kD]
  float* out_lin = nullptr;
  int* pa = nullptr;             // [kPmax*kKpt]
  int* pb = nullptr;
  int* gexp = nullptr;
  int* gn = nullptr;
  int* gsl = nullptr;            // [kPmax*kKpt][16]
  int* ngrp = nullptr;
  hipStream_t st = nullptr;
};

static void alloc_ctx(Ctx& c) {
  const size_t gu_expert = (size_t)kGuRows * kGuRowBytes;
  const size_t dn_expert = (size_t)kDnRows * kDnRowBytes;
  CK(hipMalloc(&c.gu_codes, (size_t)kExpertMax * gu_expert));
  CK(hipMalloc(&c.gu_scales, (size_t)kExpertMax * (size_t)kGuRows * kGuScaleStr));
  CK(hipMalloc(&c.dn_codes, (size_t)kExpertMax * dn_expert));
  CK(hipMalloc(&c.dn_scales, (size_t)kExpertMax * (size_t)kDnRows * kDnScaleStr));
  CK(hipMalloc(&c.cb, 16 * sizeof(float)));
  CK(hipMalloc(&c.x, (size_t)kPmax * kD * sizeof(float)));
  CK(hipMalloc(&c.xs, (size_t)kPmax * kKpt * kMid * sizeof(float)));
  CK(hipMalloc(&c.ids, (size_t)kPmax * kIds * sizeof(int)));
  CK(hipMalloc(&c.ws, (size_t)kPmax * kIds * sizeof(float)));
  const size_t yb = (size_t)kPmax * kKpt * kGuRows * sizeof(float);
  CK(hipMalloc(&c.y_ref, yb));
  CK(hipMalloc(&c.y_lin, yb));
  const size_t db = (size_t)kPmax * kD * sizeof(float);
  CK(hipMalloc(&c.acc_ref, db));
  CK(hipMalloc(&c.acc_lin, db));
  CK(hipMalloc(&c.out_ref, db));
  CK(hipMalloc(&c.out_lin, db));
  CK(hipMalloc(&c.pa, (size_t)kPmax * kKpt * sizeof(int)));
  CK(hipMalloc(&c.pb, (size_t)kPmax * kKpt * sizeof(int)));
  CK(hipMalloc(&c.gexp, (size_t)kPmax * kKpt * sizeof(int)));
  CK(hipMalloc(&c.gn, (size_t)kPmax * kKpt * sizeof(int)));
  CK(hipMalloc(&c.gsl, (size_t)kPmax * kKpt * 16 * sizeof(int)));
  CK(hipMalloc(&c.ngrp, sizeof(int)));
  CK(hipStreamCreate(&c.st));
  float hcb[16];
  for (int i = 0; i < 16; i++) hcb[i] = (float)(i - 8);
  CK(hipMemcpy(c.cb, hcb, sizeof hcb, hipMemcpyHostToDevice));
  CK(hipMemsetAsync(c.y_ref, 0, yb, c.st));
  CK(hipMemsetAsync(c.y_lin, 0, yb, c.st));
  CK(hipMemsetAsync(c.acc_ref, 0, db, c.st));
  CK(hipMemsetAsync(c.acc_lin, 0, db, c.st));
  CK(hipMemsetAsync(c.out_ref, 0, db, c.st));
  CK(hipMemsetAsync(c.out_lin, 0, db, c.st));
}

static void free_ctx(Ctx& c) {
  (void)hipFree(c.gu_codes); (void)hipFree(c.gu_scales);
  (void)hipFree(c.dn_codes); (void)hipFree(c.dn_scales);
  (void)hipFree(c.cb);
  (void)hipFree(c.x); (void)hipFree(c.xs);
  (void)hipFree(c.ids); (void)hipFree(c.ws);
  (void)hipFree(c.y_ref); (void)hipFree(c.y_lin);
  (void)hipFree(c.acc_ref); (void)hipFree(c.acc_lin);
  (void)hipFree(c.out_ref); (void)hipFree(c.out_lin);
  (void)hipFree(c.pa); (void)hipFree(c.pb);
  (void)hipFree(c.gexp); (void)hipFree(c.gn);
  (void)hipFree(c.gsl); (void)hipFree(c.ngrp);
  (void)hipStreamDestroy(c.st);
}

// Random i4r weight tensor: byte-packed nibbles in codes, fp16 group scales.
static void fill_weights_host(std::vector<uint8_t>& codes, std::vector<uint8_t>& scales,
                              uint64_t rows, uint64_t cols, uint64_t scale_stride) {
  const uint64_t row_bytes = cols / 2;
  const uint64_t nrow = (uint64_t)kExpertMax * rows;
  codes.assign(nrow * row_bytes, 0);
  scales.assign(nrow * scale_stride, 0);
  const uint64_t ng = (cols / 32) >> kGsh;
  for (uint64_t r = 0; r < nrow; r++) {
    for (uint64_t b = 0; b < row_bytes; b++) codes[r * row_bytes + b] = (uint8_t)rnd32();
    for (uint64_t s = 0; s < ng; s++) {
      const uint16_t h = f16bits(frand(0.25f, 2.f));
      memcpy(&scales[r * scale_stride + s * 2], &h, 2);
    }
  }
}

static void upload_weights(Ctx& c) {
  std::vector<uint8_t> codes, scales;
  fill_weights_host(codes, scales, kGuRows, kGuCols, kGuScaleStr);
  CK(hipMemcpy(c.gu_codes, codes.data(), codes.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(c.gu_scales, scales.data(), scales.size(), hipMemcpyHostToDevice));
  fill_weights_host(codes, scales, kDnRows, kDnCols, kDnScaleStr);
  CK(hipMemcpy(c.dn_codes, codes.data(), codes.size(), hipMemcpyHostToDevice));
  CK(hipMemcpy(c.dn_scales, scales.data(), scales.size(), hipMemcpyHostToDevice));
}

static void fill_inputs(int P, Ctx& c) {
  const size_t nslots = (size_t)P * kKpt;
  std::vector<int> ids((size_t)P * kIds);
  std::vector<float> ws((size_t)P * kIds);
  std::vector<float> x((size_t)P * kD);
  std::vector<float> xs(nslots * kMid);
  // Real routing invariant: the kKpt (10) expert IDs per token are distinct.
  // Sample all kIds (16) slots for the token without replacement so the
  // group kernels (k_moe_group2 / k_moe_pair_slots) never see duplicate
  // expert IDs inside one token's top-k.
  int pool[kExpertMax];
  for (int i = 0; i < kExpertMax; i++) pool[i] = i;
  for (int t = 0; t < P; t++) {
    // Fisher-Yates to get a fresh distinct draw for this token.
    for (int i = kExpertMax - 1; i > 0; i--)
      std::swap(pool[i], pool[(int)(rnd32() % (uint32_t)(i + 1))]);
    for (int s = 0; s < kIds; s++) ids[t * kIds + s] = pool[s];
    for (int s = 0; s < kIds; s++) ws[t * kIds + s] = frand(0.1f, 1.f);
    for (uint64_t j = 0; j < kD; j++) x[t * kD + j] = frand();
  }
  for (size_t i = 0; i < nslots; i++)
    for (uint64_t j = 0; j < kMid; j++) xs[i * kMid + j] = frand();
  CK(hipMemcpy(c.ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice));
  CK(hipMemcpy(c.ws, ws.data(), ws.size() * sizeof(float), hipMemcpyHostToDevice));
  CK(hipMemcpy(c.x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  CK(hipMemcpy(c.xs, xs.data(), xs.size() * sizeof(float), hipMemcpyHostToDevice));
}

// -------------------------------- launchers ---------------------------------
template <bool Linear>
static void launch_gg(int P, const Ctx& c) {
  const uint64_t nslots = (uint64_t)P * kKpt;
  const uint64_t warps = nslots * ((kGuRows + 1) / 2);
  const unsigned blocks = (unsigned)((warps + 15) / 16);
  float* y = Linear ? c.y_lin : c.y_ref;
  k_q4cp_gemv_gg<kGsh, Linear><<<blocks, 512, 0, c.st>>>(
      c.gu_codes, c.gu_scales, c.cb, c.x, y, c.ids, kGuRows, kGuCols,
      kGuScaleStr, (int)nslots, kD /*x_stride*/, kIds, kKpt);
}

static void prep_gg2(int P, const Ctx& c) {
  k_moe_pair_slots<<<1, 64, 0, c.st>>>(c.ids, P, kKpt, kIds, c.pa, c.pb, c.ngrp);
}
template <bool Linear>
static void launch_gg2(int P, const Ctx& c) {
  const uint64_t nslots = (uint64_t)P * kKpt;
  const uint64_t warps = nslots * ((kGuRows + 1) / 2);
  const unsigned blocks = (unsigned)((warps + 15) / 16);
  float* y = Linear ? c.y_lin : c.y_ref;
  k_q4cp_gemv_gg2<kGsh, Linear><<<blocks, 512, 0, c.st>>>(
      c.gu_codes, c.gu_scales, c.cb, c.x, y, c.ids, kGuRows, kGuCols,
      kGuScaleStr, kD /*x_stride*/, kIds, kKpt, c.pa, c.pb, c.ngrp);
}

static void prep_ggx(int P, const Ctx& c) {
  k_moe_group2<<<1, 256, 0, c.st>>>(c.ids, P, kKpt, kIds, c.gexp, c.gn, c.gsl,
                                    c.ngrp);
}
template <bool Linear>
static void launch_ggx(int P, const Ctx& c) {
  const uint64_t pps = (kGuRows + 1) / 2;
  dim3 grid((unsigned)((pps + 15) / 16), (unsigned)(P * kKpt));
  float* y = Linear ? c.y_lin : c.y_ref;
  k_q4cp_gemv_ggx<kGsh, 4, Linear><<<grid, 512, 0, c.st>>>(
      c.gu_codes, c.gu_scales, c.cb, c.x, y, kGuRows, kGuCols, kGuScaleStr,
      kD /*x_stride*/, kKpt, c.gexp, c.gn, c.gsl, c.ngrp);
}

template <bool Linear>
static void launch_gd(int P, const Ctx& c, int k) {
  const uint64_t nslots = (uint64_t)P * k;
  const uint64_t warps = nslots * ((kDnRows + 1) / 2);
  const unsigned blocks = (unsigned)((warps + 15) / 16);
  float* acc = Linear ? c.acc_lin : c.acc_ref;
  CK(hipMemsetAsync(acc, 0, (size_t)P * kD * sizeof(float), c.st));
  k_q4cp_gemv_gd<kGsh, Linear><<<blocks, 512, 0, c.st>>>(
      c.dn_codes, c.dn_scales, c.cb, c.xs, acc, c.ids, c.ws, kDnRows, kDnCols,
      kDnScaleStr, kMid /*x_stride*/, (int)nslots, kIds, kD /*acc_stride*/, k);
}

template <bool Linear>
static void launch_gd_topk(int P, const Ctx& c) {
  const uint64_t row_pairs = (kDnRows + 1) / 2;
  constexpr uint64_t warps_per_block = 128 / 32;
  const unsigned blocks = (unsigned)(
      ((uint64_t)P * row_pairs + warps_per_block - 1) / warps_per_block);
  float* out = Linear ? c.out_lin : c.out_ref;
  k_q4cp_gemv_gd_topk_h16<kKpt, kGsh, Linear><<<blocks, 128, 0, c.st>>>(
      c.dn_codes, c.dn_scales, c.cb, c.xs, out, c.ids, c.ws, kDnRows, kDnCols,
      kDnScaleStr, kMid /*x_stride*/, P, kIds, kD /*out_stride*/);
}

using LaunchFn = void (*)(int, const Ctx&);
struct BenchCase {
  const char* name;
  LaunchFn prep;   // grouping prep shared by both variants
  LaunchFn ref;    // LinearI4R = false
  LaunchFn lin;    // LinearI4R = true
  const float* ref_buf;
  const float* lin_buf;
  size_t bytes;
  int iters;
  bool relaxed;    // k_q4cp_gemv_gd k=10: atomic ordering is nondeterministic
};

// Tolerant check for float-atomicAdd accumulation order (k=10): tight abs
// cap plus relative L2 norm vs the reference buffer.
static bool check_relaxed(const std::vector<float>& ref,
                          const std::vector<float>& lin, double* max_abs_out,
                          double* rel_out) {
  double max_abs = 0.0, sq_diff = 0.0, sq_ref = 0.0;
  for (size_t i = 0; i < ref.size(); i++) {
    const double d = (double)lin[i] - (double)ref[i];
    const double ad = fabs(d);
    if (ad > max_abs) max_abs = ad;
    sq_diff += d * d;
    sq_ref += (double)ref[i] * (double)ref[i];
  }
  const double rel =
      sq_ref > 0.0 ? sqrt(sq_diff / sq_ref) : (sq_diff == 0.0 ? 0.0 : 1.0);
  *max_abs_out = max_abs;
  *rel_out = rel;
  return max_abs < 1e-4 && rel < 1e-6;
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

static int g_fails = 0;
static void run_case(const BenchCase& bs, int P, Ctx& c) {
  if (bs.prep) bs.prep(P, c);
  bs.ref(P, c);
  CK(hipStreamSynchronize(c.st));
  std::vector<float> h_ref(bs.bytes / 4), h_lin(bs.bytes / 4);
  CK(hipMemcpy(h_ref.data(), bs.ref_buf, bs.bytes, hipMemcpyDeviceToHost));
  bs.lin(P, c);
  CK(hipStreamSynchronize(c.st));
  CK(hipMemcpy(h_lin.data(), bs.lin_buf, bs.bytes, hipMemcpyDeviceToHost));
  size_t diff = 0;
  double max_abs = 0.0, rel_l2 = 0.0;
  bool ok;
  if (bs.relaxed) {
    ok = check_relaxed(h_ref, h_lin, &max_abs, &rel_l2);
  } else {
    ok = memcmp(h_ref.data(), h_lin.data(), bs.bytes) == 0;
    if (!ok)
      for (size_t i = 0; i < h_ref.size(); i++)
        if (memcmp(&h_ref[i], &h_lin[i], 4) != 0) diff++;
  }
  const double t_ref = bench_ms([&] { bs.ref(P, c); }, bs.iters, c.st);
  const double t_lin = bench_ms([&] { bs.lin(P, c); }, bs.iters, c.st);
  const double t_ref_us = t_ref * 1e3, t_lin_us = t_lin * 1e3;
  const char* tag = bs.relaxed ? "relaxed" : "memcmp";
  printf("%-26s P=%d bytes=%6zu ref=%8.1f us lin=%8.1f us speedup x%.3f  "
         "%s=%s%s\n",
         bs.name, P, bs.bytes, t_ref_us, t_lin_us, t_ref / t_lin, tag,
         ok ? "OK" : "FAIL",
         bs.relaxed ? (ok ? "" : " (tolerance exceeded)")
                    : (ok ? "" : diff ? " (different floats)" : ""));
  if (!ok) {
    if (bs.relaxed) {
      fprintf(stderr, "  %s P=%d relaxed check failed: max_abs=%.3e "
                      "rel_l2=%.3e\n", bs.name, P, max_abs, rel_l2);
    } else {
      fprintf(stderr, "  %s P=%d diverged on %zu/%zu floats\n", bs.name, P,
              diff, h_ref.size());
    }
    g_fails++;
  }
}

int main() {
  Ctx c;
  alloc_ctx(c);
  upload_weights(c);
  CK(hipStreamSynchronize(c.st));
  printf("i4r_gemv_test: d=%llu mid=%llu GSH=%d KPT=%d experts=%d\n",
         (unsigned long long)kD, (unsigned long long)kMid, kGsh, kKpt,
         kExpertMax);
  const int Ps[] = {1, 2, 5, 9};
  for (int P : Ps) {
    fill_inputs(P, c);
    CK(hipStreamSynchronize(c.st));
    const size_t yb = (size_t)P * kKpt * kGuRows * sizeof(float);
    const size_t db = (size_t)P * kD * sizeof(float);
    static const LaunchFn gg_ref = [](int p, const Ctx& cc) { launch_gg<false>(p, cc); };
    static const LaunchFn gg_lin = [](int p, const Ctx& cc) { launch_gg<true>(p, cc); };
    static const LaunchFn gg2_ref = [](int p, const Ctx& cc) { launch_gg2<false>(p, cc); };
    static const LaunchFn gg2_lin = [](int p, const Ctx& cc) { launch_gg2<true>(p, cc); };
    static const LaunchFn ggx_ref = [](int p, const Ctx& cc) { launch_ggx<false>(p, cc); };
    static const LaunchFn ggx_lin = [](int p, const Ctx& cc) { launch_ggx<true>(p, cc); };
    static const LaunchFn gd1_ref = [](int p, const Ctx& cc) { launch_gd<false>(p, cc, 1); };
    static const LaunchFn gd1_lin = [](int p, const Ctx& cc) { launch_gd<true>(p, cc, 1); };
    static const LaunchFn gd10_ref = [](int p, const Ctx& cc) { launch_gd<false>(p, cc, kKpt); };
    static const LaunchFn gd10_lin = [](int p, const Ctx& cc) { launch_gd<true>(p, cc, kKpt); };
    static const LaunchFn topk_ref = [](int p, const Ctx& cc) { launch_gd_topk<false>(p, cc); };
    static const LaunchFn topk_lin = [](int p, const Ctx& cc) { launch_gd_topk<true>(p, cc); };
    run_case({"k_q4cp_gemv_gg<2>", nullptr, gg_ref, gg_lin, c.y_ref, c.y_lin, yb, 100}, P, c);
    run_case({"k_q4cp_gemv_gg2<2>", prep_gg2, gg2_ref, gg2_lin, c.y_ref, c.y_lin, yb, 100}, P, c);
    run_case({"k_q4cp_gemv_ggx<2,4>", prep_ggx, ggx_ref, ggx_lin, c.y_ref, c.y_lin, yb, 100}, P, c);
    run_case({"k_q4cp_gemv_gd<2> k=1", nullptr, gd1_ref, gd1_lin, c.acc_ref, c.acc_lin, db, 100}, P, c);
    run_case({"k_q4cp_gemv_gd<2> k=10", nullptr, gd10_ref, gd10_lin, c.acc_ref, c.acc_lin, db, 100, true}, P, c);
    run_case({"k_q4cp_gemv_gd_topk_h16<10,2>", nullptr, topk_ref, topk_lin, c.out_ref, c.out_lin, db, 200}, P, c);
  }
  free_ctx(c);
  printf("%s\n", g_fails
                     ? "FAIL"
                     : "ALL PASS (4 kernels + gd k=1: memcmp == 0, 0 ULP; gd k=10: tolerance)");
  return g_fails ? 1 : 0;
}
