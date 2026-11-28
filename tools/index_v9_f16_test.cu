// index_v9_f16_test.cu - Batch-8 D3 standalone unit test + microbench for the
// FP16 indexer scorers (k_index_scores_v9_f16 + k_index_scores_comb_gs_f16)
// against their FP32 references (k_index_scores_v9, k_index_scores_comb_gs).
// The f16 kernels read IEEE FP16 twins (unit-RMS-normed Q/K, quantized with
// the same __float2half_rn RNE the production kernels use) through
// __builtin_amdgcn_fdot2 v2f16 pair dots and write plain FP32 score rows, so
// the downstream k_index_select_pos_comb / vg_uni path is unchanged.
//
// Coverage: unpaged + shuffled-64-block-page paged layouts, host base and
// d_vb device-mirrored base, P in {1,5,9} at 65K/204K blocks, max_abs_err and
// top-512 block overlap (asserted >= 99.5%) for both scorers, plus a 100-iter
// hipEventElapsedTime microbench (v9 ctas=1024, comb ctas=2048).
//
//   hipcc -O3 -std=c++17 --offload-arch=gfx1151 -Isrc/gpu -Isrc/gpu/parts \
//         tools/index_v9_f16_test.cu -o build/index_v9_f16_test.exe
// Last line prints "INDEX_V9_F16 TEST: PASS" or "...: FAIL".
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "parts/09_kernels_index.inc"

#define CK(x)                                                                    \
  do {                                                                           \
    hipError_t e_ = (x);                                                         \
    if (e_ != hipSuccess) {                                                      \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, \
              __LINE__);                                                         \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

static int g_fail = 0;

// ---- verbatim helpers from 10_ple_io.inc (KV_PAGE = 64 blocks/page) so the
// comb kernels below compile against the exact production namespace. ----
__device__ __forceinline__ int qsa_index_first() { return g_index_budget_d * 4 + 3; }
__device__ __forceinline__ int ik_blk(const int* __restrict__ ptab, int b) {
  return ptab ? (ptab[b >> 6] << 6) | (b & 63) : b;
}

// Verbatim FP32 reference for the decode/verify combined scorer.
__global__ void k_index_scores_comb_gs(const float* __restrict__ queries,
                                       const float* __restrict__ keys,
                                       float* __restrict__ scores,
                                       const int* __restrict__ pos,
                                       const int* __restrict__ ptab = nullptr) {
  if (*pos < qsa_index_first()) return;
  const int n = (*pos + 1) / 4;
  const int lane = threadIdx.x % warpSize;
  const int wid = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  const int nwarp = gridDim.x * (blockDim.x / warpSize);
  for (int b = wid; b < n; b += nwarp) {
    const float* kb = keys + (size_t)ik_blk(ptab, b) * 128;
    float sum_h[4];
#pragma unroll
    for (int h = 0; h < 4; h++) {
      float sum = 0.f;
      for (int d = lane; d < 128; d += warpSize)
        sum += queries[h * 128 + d] * kb[d];
      for (int s = warpSize / 2; s; s >>= 1) sum += __shfl_down_sync(~0ull, sum, s);
      sum_h[h] = sum;
    }
    if (lane == 0) {
      float s = 0.f;
#pragma unroll
      for (int h = 0; h < 4; h++) s += fmaxf(0.f, sum_h[h]);
      scores[b] = s * 0.08838834764831845f;
    }
  }
}

// Verbatim copy of the Batch-8 D3 FP16 combined scorer (parts/10_ple_io.inc).
__global__ void __launch_bounds__(128)
k_index_scores_comb_gs_f16(const float* __restrict__ queries,
                           const uint16_t* __restrict__ keys16,
                           float* __restrict__ scores,
                           const int* __restrict__ pos,
                           const int* __restrict__ ptab = nullptr) {
  if (*pos < qsa_index_first()) return;
  const int n = (*pos + 1) / 4;
  const int lane = threadIdx.x % warpSize;
  const int wid = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  const int nwarp = gridDim.x * (blockDim.x / warpSize);
  if (warpSize == 32) {
    isel_f16x2 qh0[4], qh1[4];
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const float* qq = queries + h * 128 + lane * 4;
      const uint32_t lo =
          (uint32_t)__half_as_ushort(__float2half_rn(qq[0])) |
          ((uint32_t)__half_as_ushort(__float2half_rn(qq[1])) << 16);
      const uint32_t hi =
          (uint32_t)__half_as_ushort(__float2half_rn(qq[2])) |
          ((uint32_t)__half_as_ushort(__float2half_rn(qq[3])) << 16);
      qh0[h] = isel_u32_to_f16x2(lo);
      qh1[h] = isel_u32_to_f16x2(hi);
    }
    for (int b = wid; b < n; b += nwarp) {
      const uint2 kv = *reinterpret_cast<const uint2*>(
          keys16 + (size_t)ik_blk(ptab, b) * 128 + lane * 4);
      const isel_f16x2 k0 = isel_u32_to_f16x2(kv.x);
      const isel_f16x2 k1 = isel_u32_to_f16x2(kv.y);
      float a0 = __builtin_amdgcn_fdot2(
          qh1[0], k1, __builtin_amdgcn_fdot2(qh0[0], k0, 0.f, false), false);
      float a1 = __builtin_amdgcn_fdot2(
          qh1[1], k1, __builtin_amdgcn_fdot2(qh0[1], k0, 0.f, false), false);
      float a2 = __builtin_amdgcn_fdot2(
          qh1[2], k1, __builtin_amdgcn_fdot2(qh0[2], k0, 0.f, false), false);
      float a3 = __builtin_amdgcn_fdot2(
          qh1[3], k1, __builtin_amdgcn_fdot2(qh0[3], k0, 0.f, false), false);
      for (int s = 16; s; s >>= 1) {
        a0 += __shfl_down_sync(~0ull, a0, s);
        a1 += __shfl_down_sync(~0ull, a1, s);
        a2 += __shfl_down_sync(~0ull, a2, s);
        a3 += __shfl_down_sync(~0ull, a3, s);
      }
      if (lane == 0)
        scores[b] = (fmaxf(0.f, a0) + fmaxf(0.f, a1) + fmaxf(0.f, a2) +
                     fmaxf(0.f, a3)) *
                    0.08838834764831845f;
    }
  } else {
    isel_f16x2 qh0[4];
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const float* qq = queries + h * 128 + lane * 2;
      const uint32_t lo =
          (uint32_t)__half_as_ushort(__float2half_rn(qq[0])) |
          ((uint32_t)__half_as_ushort(__float2half_rn(qq[1])) << 16);
      qh0[h] = isel_u32_to_f16x2(lo);
    }
    for (int b = wid; b < n; b += nwarp) {
      const uint32_t kv = *reinterpret_cast<const uint32_t*>(
          keys16 + (size_t)ik_blk(ptab, b) * 128 + lane * 2);
      const isel_f16x2 k0 = isel_u32_to_f16x2(kv);
      float a0 = __builtin_amdgcn_fdot2(qh0[0], k0, 0.f, false);
      float a1 = __builtin_amdgcn_fdot2(qh0[1], k0, 0.f, false);
      float a2 = __builtin_amdgcn_fdot2(qh0[2], k0, 0.f, false);
      float a3 = __builtin_amdgcn_fdot2(qh0[3], k0, 0.f, false);
      for (int s = 32; s; s >>= 1) {
        a0 += __shfl_down_sync(~0ull, a0, s);
        a1 += __shfl_down_sync(~0ull, a1, s);
        a2 += __shfl_down_sync(~0ull, a2, s);
        a3 += __shfl_down_sync(~0ull, a3, s);
      }
      if (lane == 0)
        scores[b] = (fmaxf(0.f, a0) + fmaxf(0.f, a1) + fmaxf(0.f, a2) +
                     fmaxf(0.f, a3)) *
                    0.08838834764831845f;
    }
  }
}

// f32 -> f16 twin quantization (same RNE the production indexer kernels use).
__global__ void k_f32_copy_f16(const float* __restrict__ src,
                               uint16_t* __restrict__ dst, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = __half_as_ushort(__float2half_rn(src[i]));
}

constexpr int NB_MAX = 65536;   // physical pooled-block capacity
constexpr int P_MAX = 9;
constexpr int BUDGET = 512;     // g_index_budget_d (top-512 target)
constexpr int V9_CTAS = 1024;   // index_v9_ctas_cap() default
constexpr int COMB_CTAS = 2048; // index_score_ctas_cap() default

static float* d_q_f32 = nullptr;
static uint16_t* d_q_f16 = nullptr;
static float* d_keys_f32 = nullptr;
static uint16_t* d_keys_f16 = nullptr;
static float* d_sc_f32 = nullptr;  // P_MAX * NB_MAX FP32 v9 score rows
static float* d_sc_f16 = nullptr;  // P_MAX * NB_MAX FP16 v9 score rows
static int* d_sel_f32 = nullptr;
static int* d_sel_f16 = nullptr;
static int* d_ptab = nullptr;
static int* d_vb = nullptr;
static int* d_pos = nullptr;

template <class F>
static float time_ms(F&& f, int iters) {
  hipEvent_t a, b;
  CK(hipEventCreate(&a));
  CK(hipEventCreate(&b));
  f();  // warmup + first submission
  CK(hipDeviceSynchronize());
  CK(hipEventRecord(a));
  for (int i = 0; i < iters; i++) f();
  CK(hipEventRecord(b));
  CK(hipEventSynchronize(b));
  float ms;
  CK(hipEventElapsedTime(&ms, a, b));
  CK(hipEventDestroy(a));
  CK(hipEventDestroy(b));
  return ms / iters;
}

static void alloc_buffers() {
  const size_t kf = (size_t)NB_MAX * 128;
  CK(hipMalloc(&d_q_f32, (size_t)P_MAX * 512 * 4));
  CK(hipMalloc(&d_q_f16, (size_t)P_MAX * 512 * 2));
  CK(hipMalloc(&d_keys_f32, kf * 4));
  CK(hipMalloc(&d_keys_f16, kf * 2));
  CK(hipMalloc(&d_sc_f32, (size_t)P_MAX * NB_MAX * 4));
  CK(hipMalloc(&d_sc_f16, (size_t)P_MAX * NB_MAX * 4));
  CK(hipMalloc(&d_sel_f32, (size_t)P_MAX * BUDGET * 4));
  CK(hipMalloc(&d_sel_f16, (size_t)P_MAX * BUDGET * 4));
  CK(hipMalloc(&d_ptab, (NB_MAX / 64) * 4));
  CK(hipMalloc(&d_vb, 4));
  CK(hipMalloc(&d_pos, 4));
  int budget = BUDGET;
  CK(hipMemcpyToSymbol(HIP_SYMBOL(g_index_budget_d), &budget, 4));
}

static void free_buffers() {
  CK(hipFree(d_q_f32)); CK(hipFree(d_q_f16));
  CK(hipFree(d_keys_f32)); CK(hipFree(d_keys_f16));
  CK(hipFree(d_sc_f32)); CK(hipFree(d_sc_f16));
  CK(hipFree(d_sel_f32)); CK(hipFree(d_sel_f16));
  CK(hipFree(d_ptab)); CK(hipFree(d_vb)); CK(hipFree(d_pos));
}

// Unit-RMS-norm each 128-wide row (matches the RMSNorm+RoPE indexer vectors,
// whose per-row RMS sits near 1.0 after (1 + weight) scaling).
static void gen_unit_rms(std::vector<float>& v, int rows, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 1.f);
  v.resize((size_t)rows * 128);
  for (int r = 0; r < rows; r++) {
    float acc = 0.f;
    for (int d = 0; d < 128; d++) {
      const float x = nd(rng);
      v[(size_t)r * 128 + d] = x;
      acc += x * x;
    }
    const float rms = std::sqrt(acc / 128.f);
    const float s = rms > 1e-8f ? 1.f / rms : 1.f;
    for (int d = 0; d < 128; d++) v[(size_t)r * 128 + d] *= s;
  }
}

// Top-k descending by (score, block id asc); returns the count of the top-k
// from rowA that also rank in the top-k of rowB.
static int topk_overlap(const std::vector<float>& rowA,
                        const std::vector<float>& rowB, int n, int k) {
  std::vector<int> ia(n), ib(n);
  for (int i = 0; i < n; i++) ia[i] = ib[i] = i;
  std::sort(ia.begin(), ia.end(), [&](int x, int y) {
    const float sx = rowA[x], sy = rowA[y];
    return sx != sy ? sx > sy : x < y;
  });
  std::sort(ib.begin(), ib.end(), [&](int x, int y) {
    const float sx = rowB[x], sy = rowB[y];
    return sx != sy ? sx > sy : x < y;
  });
  std::vector<unsigned char> inB(n, 0);
  for (int j = 0; j < k; j++) inB[ib[j]] = 1;
  int c = 0;
  for (int j = 0; j < k; j++) c += inB[ia[j]];
  return c;
}

// Scatter logical unit-RMS keys into the physical layout for the given page
// table (nullptr -> identity), then upload fp32 + fp16 twins.
static void upload_keys(const std::vector<float>& logkeys, const int* ptab_host) {
  std::vector<float> phys((size_t)NB_MAX * 128, 0.f);
  for (int b = 0; b < NB_MAX; b++) {
    const int pb = ptab_host ? (ptab_host[b >> 6] << 6) | (b & 63) : b;
    std::memcpy(&phys[(size_t)pb * 128], &logkeys[(size_t)b * 128],
                128 * sizeof(float));
  }
  CK(hipMemcpy(d_keys_f32, phys.data(), phys.size() * 4, hipMemcpyHostToDevice));
  k_f32_copy_f16<<<(NB_MAX * 128 + 255) / 256, 256>>>(d_keys_f32, d_keys_f16,
                                                       NB_MAX * 128);
  CK(hipGetLastError());
}

static void upload_queries(const std::vector<float>& q, int P) {
  CK(hipMemcpy(d_q_f32, q.data(), (size_t)P * 512 * 4, hipMemcpyHostToDevice));
  k_f32_copy_f16<<<(P * 512 + 255) / 256, 256>>>(d_q_f32, d_q_f16, P * 512);
  CK(hipGetLastError());
}

static void gen_queries(std::vector<float>& q, int P, int seed) {
  std::mt19937 rng(seed);
  gen_unit_rms(q, P * 4, rng);
}

// ---- v9 correctness: k_index_scores_v9_f16 vs k_index_scores_v9 ----
static bool check_v9(int nb, int P, bool paged, bool dvb) {
  const int base = nb * 4 - P;
  std::vector<float> q;
  gen_queries(q, P, 1000 + 17 * P + 3 * nb);
  upload_queries(q, P);
  const int* ptab = paged ? d_ptab : nullptr;
  const int* vb = dvb ? d_vb : nullptr;
  const int base_arg = dvb ? -999999 : base;
  int vbval = base;
  CK(hipMemcpy(d_vb, &vbval, 4, hipMemcpyHostToDevice));
  const int ctas =
      dvb ? std::min(std::max(1, (NB_MAX + 31) / 32), V9_CTAS)
          : std::min(std::max(1, (nb + 31) / 32), V9_CTAS);
  const int stride = NB_MAX;
  CK(hipMemset(d_sc_f32, 0x7f, (size_t)P * stride * 4));
  CK(hipMemset(d_sc_f16, 0x7f, (size_t)P * stride * 4));
  k_index_scores_v9<<<ctas, 256>>>(d_q_f32, d_keys_f32, d_sc_f32, stride, P,
                                   base_arg, ptab, vb);
  k_index_scores_v9_f16<<<ctas, 256>>>(d_q_f16, d_keys_f16, d_sc_f16, stride, P,
                                        base_arg, ptab, vb);
  CK(hipGetLastError());
  CK(hipMemset(d_sel_f32, 0x7f, (size_t)P * BUDGET * 4));
  CK(hipMemset(d_sel_f16, 0x7f, (size_t)P * BUDGET * 4));
  k_index_select_pos_comb<<<P, 256>>>(d_sc_f32, stride, d_sel_f32, base_arg,
                                      ISEL_CAP, vb);
  k_index_select_pos_comb<<<P, 256>>>(d_sc_f16, stride, d_sel_f16, base_arg,
                                      ISEL_CAP, vb);
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());

  std::vector<float> s32((size_t)P * stride), s16((size_t)P * stride);
  CK(hipMemcpy(s32.data(), d_sc_f32, s32.size() * 4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(s16.data(), d_sc_f16, s16.size() * 4, hipMemcpyDeviceToHost));
  float max_err = 0.f;
  double ov_sum = 0;
  int ov_ok = 1;
  for (int t = 0; t < P; t++) {
    const int lim = std::min(nb, (base + t + 1) / 4);
    for (int b = 0; b < lim; b++) {
      const float e = std::fabs(s32[(size_t)t * stride + b] -
                                s16[(size_t)t * stride + b]);
      if (e > max_err) max_err = e;
    }
    const int k = std::min(BUDGET, lim);
    std::vector<float> ra(s32.begin() + (size_t)t * stride,
                          s32.begin() + (size_t)t * stride + lim);
    std::vector<float> rb(s16.begin() + (size_t)t * stride,
                          s16.begin() + (size_t)t * stride + lim);
    const int ov = topk_overlap(ra, rb, lim, k);
    ov_sum += 100.0 * ov / k;
    if (100.0 * ov / k < 99.5) ov_ok = 0;
  }
  const double ov = ov_sum / P;
  printf("  v9      nb=%-6d P=%d %-5s %-4s: max_abs_err %8.5f  top-512 overlap %6.2f%%\n",
         nb, P, paged ? "paged" : "unpg", dvb ? "dvb" : "host",
         max_err, ov);
  if (ov < 99.5 || !ov_ok) {
    printf("    [FAIL] v9 nb=%d P=%d %s %s\n", nb, P, paged ? "paged" : "unpg",
           dvb ? "dvb" : "host");
    g_fail = 1;
    return false;
  }
  return true;
}

// ---- comb correctness: k_index_scores_comb_gs_f16 vs comb_gs_f32 ----
static bool check_comb(int nb, bool paged) {
  static const int pos_seed = 31;
  std::vector<float> q;
  {
    std::mt19937 rng(pos_seed);
    gen_unit_rms(q, 4, rng);
  }
  upload_queries(q, 1);
  const int* ptab = paged ? d_ptab : nullptr;
  const int pos = nb * 4 - 1;
  CK(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice));
  const int stride = NB_MAX;
  CK(hipMemset(d_sc_f32, 0x7f, (size_t)1 * stride * 4));
  CK(hipMemset(d_sc_f16, 0x7f, (size_t)1 * stride * 4));
  k_index_scores_comb_gs<<<COMB_CTAS, 128>>>(d_q_f32, d_keys_f32, d_sc_f32,
                                             d_pos, ptab);
  k_index_scores_comb_gs_f16<<<COMB_CTAS, 128>>>(d_q_f32, d_keys_f16, d_sc_f16,
                                                 d_pos, ptab);
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  std::vector<float> s32(stride), s16(stride);
  CK(hipMemcpy(s32.data(), d_sc_f32, stride * 4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(s16.data(), d_sc_f16, stride * 4, hipMemcpyDeviceToHost));
  float max_err = 0.f;
  for (int b = 0; b < nb; b++) {
    const float e = std::fabs(s32[b] - s16[b]);
    if (e > max_err) max_err = e;
  }
  const int k = std::min(BUDGET, nb);
  const int ov = topk_overlap(s32, s16, nb, k);
  const double ovp = 100.0 * ov / k;
  printf("  comb_gs nb=%-6d %-5s: max_abs_err %8.5f  top-512 overlap %6.2f%%\n",
         nb, paged ? "paged" : "unpg", max_err, ovp);
  if (ovp < 99.5) {
    printf("    [FAIL] comb_gs nb=%d %s\n", nb, paged ? "paged" : "unpg");
    g_fail = 1;
    return false;
  }
  return true;
}

static void bench_v9(int nb, int P, int iters) {
  const int base = nb * 4 - P;
  std::vector<float> q;
  gen_queries(q, P, 5000 + 7 * P);
  upload_queries(q, P);
  // paged with the same shuffled page table; fixed V9_CTAS grid as specified.
  auto f32 = [&] {
    k_index_scores_v9<<<V9_CTAS, 256>>>(d_q_f32, d_keys_f32, d_sc_f32, nb, P,
                                        base, d_ptab, nullptr);
  };
  auto f16 = [&] {
    k_index_scores_v9_f16<<<V9_CTAS, 256>>>(d_q_f16, d_keys_f16, d_sc_f16, nb,
                                            P, base, d_ptab, nullptr);
  };
  const float m32 = time_ms(f32, iters);
  const float m16 = time_ms(f16, iters);
  printf("  v9      nb=%-6d P=%d paged ctas=%d: fp32 %8.2f us/call  f16 %8.2f us/call  x%.2f\n",
         nb, P, V9_CTAS, m32 * 1000.f, m16 * 1000.f, m32 / m16);
}

static void bench_comb(int nb, int iters) {
  static const int pos_seed = 777;
  std::vector<float> q;
  {
    std::mt19937 rng(pos_seed);
    gen_unit_rms(q, 4, rng);
  }
  upload_queries(q, 1);
  const int pos = nb * 4 - 1;
  CK(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice));
  auto f32 = [&] {
    k_index_scores_comb_gs<<<COMB_CTAS, 128>>>(d_q_f32, d_keys_f32, d_sc_f32,
                                               d_pos, d_ptab);
  };
  auto f16 = [&] {
    k_index_scores_comb_gs_f16<<<COMB_CTAS, 128>>>(d_q_f32, d_keys_f16,
                                                   d_sc_f16, d_pos, d_ptab);
  };
  const float m32 = time_ms(f32, iters);
  const float m16 = time_ms(f16, iters);
  printf("  comb_gs nb=%-6d paged ctas=%d: fp32 %8.2f us/call  f16 %8.2f us/call  x%.2f\n",
         nb, COMB_CTAS, m32 * 1000.f, m16 * 1000.f, m32 / m16);
}

int main(int argc, char** argv) {
  int iters = 100;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
  }
  alloc_buffers();
  std::vector<float> logkeys;
  {
    std::mt19937 rng(4242);
    gen_unit_rms(logkeys, NB_MAX, rng);
  }
  std::vector<int> hptab(NB_MAX / 64);
  for (size_t i = 0; i < hptab.size(); i++) hptab[i] = (int)i;
  {
    std::mt19937 prng(20261128);
    std::shuffle(hptab.begin(), hptab.end(), prng);
  }
  CK(hipMemcpy(d_ptab, hptab.data(), hptab.size() * 4, hipMemcpyHostToDevice));
  const int nbs[] = {16384, 51200};  // 65K, 204K tokens
  const int Ps[] = {1, 5, 9};
  for (int pg = 0; pg < 2; pg++) {
    const bool paged = pg == 1;
    const int* ptab_host = paged ? hptab.data() : nullptr;
    upload_keys(logkeys, ptab_host);
    printf("== correctness: %s\n", paged ? "paged (shuffled 64-block pages)" : "unpaged");
    for (int ni = 0; ni < 2; ni++) {
      const int nb = nbs[ni];
      for (int pj = 0; pj < 3; pj++) {
        for (int db = 0; db < 2; db++) check_v9(nb, Ps[pj], paged, db == 1);
      }
      check_comb(nb, paged);
    }
  }
  // Microbench: paged, warmed up, 100 event-timed iterations each.
  printf("== microbench (paged)\n");
  upload_keys(logkeys, hptab.data());  // restore paged physical layout
  for (int ni = 0; ni < 2; ni++)
    for (int pj = 1; pj < 3; pj++) bench_v9(nbs[ni], Ps[pj], iters);
  for (int ni = 0; ni < 2; ni++) bench_comb(nbs[ni], iters);
  free_buffers();
  printf("INDEX_V9_F16 TEST: %s\n", g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
