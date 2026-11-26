// index_fast_test.cu — bit-exact check + bench of the fast lightning-indexer
// kernels (src/gpu/parts/09_kernels_index.inc) against the production ones:
//   k_index_scores_t64  vs k_index_scores_tiled   (whole score matrix, memcmp)
//   k_index_select_2p   vs k_index_select_stream<true> (and _rs<true>, n<=8192)
// Select inputs: the real score rows from the score test, plus synthetic
// tie-heavy rows (quantized values, many zeros) to exercise the tie path,
// and cap = 0 / 64 to force the streaming fallback.
//   hipcc -O3 --offload-arch=gfx1151 -I src/gpu tools/index_fast_test.cu -o build/index_fast_test
//   build/index_fast_test [--iters N] [--quick]
// Ends with PASS or FAIL.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "parts/09_kernels_index.inc"
#include <rocprim/block/block_radix_sort.hpp>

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

// C1 helpers: host bf16 (RNE) + exact top-512 (score desc, ties -> smaller id;
// same total order as the device selectors), used to measure the selection
// overlap between fp32 and bf16 score paths.
static uint16_t f2bf_host(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1)) >> 16);
}
static float bf2f_host(uint16_t u) {
  uint32_t b = (uint32_t)u << 16;
  float f;
  memcpy(&f, &b, 4);
  return f;
}
// host f32 <-> f16 (RNE; manual bit ops so no device/__half host dependency)
static uint16_t f2h_host(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  int e = (int)((u >> 23) & 0xff) - 127 + 15;
  uint32_t m = u & 0x7fffffu;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    m |= 0x800000u;
    const int sh = 14 - e;
    uint32_t h = m >> sh, rem = m & ((1u << sh) - 1);
    if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1))) h++;
    return (uint16_t)(sign | h);
  }
  uint32_t h = ((uint32_t)e << 10) | (m >> 13), rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
  return (uint16_t)(sign | h);
}
static float h2f_host(uint16_t h) {
  const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
  float v = e ? ldexpf((float)(1024 + m), (int)e - 25) : ldexpf((float)m, -24);
  return (h & 0x8000) ? -v : v;
}
template <class ST>
static void host_top512(const ST* row, int n, int* out) {
  std::vector<int> id(n);
  for (int i = 0; i < n; i++) id[i] = i;
  auto val = [&](int i) {
    if constexpr (std::is_same<ST, uint16_t>::value) return bf2f_host(row[i]);
    else return (float)row[i];
  };
  std::stable_sort(id.begin(), id.end(),
                   [&](int a, int b) { return val(a) > val(b); });
  const int m = std::min(n, 512);
  std::sort(id.begin(), id.begin() + m);
  for (int i = 0; i < 512; i++) out[i] = i < m ? id[i] : -1;
}
struct Case {
  const char* name;
  int nb, first, count;
};

// C1 shared analysis: value error + top-512 overlap of variant scores (hv,
// already converted to float) vs the fp32 reference (h0). Prints one line;
// sets g_fail when the mean overlap is below the 99.5% gate.
static void c1_analyze(const char* tag, const Case& c,
                       const std::vector<float>& h0,
                       const std::vector<float>& hv, bool sdiff) {
  double se = 0, sr = 0, sum_ov = 0, min_ov = 2;
  float maxd = 0;
  int nrows = 0, worst_t = -1;
  std::vector<int> sr_(512), sb_(512);
  for (int t = 0; t < c.count; t++) {
    const int lim = std::min(c.nb, (c.first + t + 1) / 4);
    for (int b = 0; b < lim; b++) {
      const float a = h0[(size_t)t * c.nb + b];
      const float v = hv[(size_t)t * c.nb + b];
      const float d = fabsf(a - v);
      if (d > maxd) maxd = d;
      se += (double)d * d;
      sr += (double)a * a;
    }
    if (lim > 512) {
      host_top512(&h0[(size_t)t * c.nb], lim, sr_.data());
      host_top512(&hv[(size_t)t * c.nb], lim, sb_.data());
      int i = 0, j = 0, ov = 0;  // both ascending: merge-intersect
      while (i < 512 && j < 512) {
        if (sr_[i] == sb_[j]) { ov++; i++; j++; }
        else if (sr_[i] < sb_[j]) i++;
        else j++;
      }
      const double o = ov / 512.0;
      sum_ov += o;
      nrows++;
      if (o < min_ov) { min_ov = o; worst_t = t; }
    }
  }
  printf("  %-10s %-28s maxdiff=%.4g relL2=%.3g  overlap mean=%.5f min=%.4f (rows=%d, worst t=%d)%s\n",
         tag, c.name, maxd, std::sqrt(se / std::max(sr, 1e-30)),
         nrows ? sum_ov / nrows : 1.0, nrows ? min_ov : 1.0, nrows, worst_t,
         sdiff ? "  DEVICE-SELECT-DIFF" : "");
  if (sdiff) g_fail = 1;
  if (nrows && sum_ov / nrows < 0.995) {
    printf("  [%s %s] overlap below the 99.5%% gate\n", tag, c.name);
    g_fail = 1;
  }
}

static double flops_of(const Case& c) {
  double f = 0;
  for (int t = 0; t < c.count; t++) f += std::min(c.nb, (c.first + t + 1) / 4);
  return f * 4 * 128 * 2;
}

template <class F>
static float time_ms(F&& f, int iters) {
  hipEvent_t a, b;
  CK(hipEventCreate(&a));
  CK(hipEventCreate(&b));
  f();
  CK(hipDeviceSynchronize());
  CK(hipEventRecord(a));
  for (int i = 0; i < iters; i++) f();
  CK(hipEventRecord(b));
  CK(hipEventSynchronize(b));
  float ms;
  CK(hipEventElapsedTime(&ms, a, b));
  return ms / iters;
}

// compare the two selectors on a score matrix already on the device
static void check_select(const char* tag, const float* d_sc, int stride, int first, int count,
                         int* d_s0, int* d_s1, bool with_rs) {
  size_t nsel = (size_t)count * 512;
  std::vector<int> h0(nsel), h1(nsel);
  CK(hipMemset(d_s0, 0x7f, nsel * 4));
  k_index_select_stream<true><<<count, 256>>>(d_sc, stride, d_s0, first);
  CK(hipGetLastError());
  CK(hipMemcpy(h0.data(), d_s0, nsel * 4, hipMemcpyDeviceToHost));
  // sanity: ascending, in range
  for (int q = 0; q < count; q++) {
    int n = (first + q + 1) / 4;
    for (int i = 1; i < 512 && i < n; i++)
      if (h0[(size_t)q * 512 + i] <= h0[(size_t)q * 512 + i - 1]) {
        printf("  [%s] reference not ascending at q=%d i=%d\n", tag, q, i);
        g_fail = 1;
        q = count;
        break;
      }
  }
  if (with_rs) {
    CK(hipMemset(d_s1, 0x7f, nsel * 4));
    k_index_select_rs<true><<<count, 256>>>(d_sc, stride, d_s1, first);
    CK(hipMemcpy(h1.data(), d_s1, nsel * 4, hipMemcpyDeviceToHost));
    if (memcmp(h0.data(), h1.data(), nsel * 4)) {
      printf("  [%s] note: old rs != old stream (reference disagreement)\n", tag);
      g_fail = 1;
    }
  }
  const int caps[3] = {ISEL_CAP, 64, 0};
  for (int ci = 0; ci < 3; ci++) {
    CK(hipMemset(d_s1, 0x7f, nsel * 4));
    k_index_select_2p<<<count, 256>>>(d_sc, stride, d_s1, first, caps[ci]);
    CK(hipGetLastError());
    CK(hipMemcpy(h1.data(), d_s1, nsel * 4, hipMemcpyDeviceToHost));
    size_t diff = 0, firstd = 0;
    for (size_t i = 0; i < nsel; i++)
      if (h0[i] != h1[i]) {
        if (!diff) firstd = i;
        diff++;
      }
    printf("  [%s] select_2p cap=%-4d vs stream: %s", tag, caps[ci], diff ? "DIFF" : "identical");
    if (diff)
      printf(" (%zu ids, first q=%zu i=%zu: %d vs %d)", diff, firstd / 512, firstd % 512,
             h0[firstd], h1[firstd]);
    printf("\n");
    if (diff) g_fail = 1;
  }
}

// ---------------------------------------------------------------------------
// WP-1 standalone references: bit-exact mirrors of the production decode path
// (10_ple_io.inc) so the fused combined path can be checked without dragging
// the engine's global state into this standalone TU. ptab == nullptr is the
// identity layout. A non-identity shuffled ptab test below checks the exact
// production page mapping ik_blk == (ptab[b >> 6] << 6) | (b & 63), i.e.
// KV_PAGE_BLOCK_SHIFT = 6 (64 indexer blocks per 256-token KV page).
__device__ __forceinline__ int w1_qsa_first() { return g_index_budget_d * 4 + 3; }
__device__ __forceinline__ int w1_ik_blk(const int* __restrict__ ptab, int b) {
  return ptab ? (ptab[b >> 6] << 6) | (b & 63) : b;
}

__global__ void k_index_scores_ref(const float* queries, const float* keys,
                                   float* scores, int stride, const int* pos,
                                   const int* __restrict__ ptab = nullptr) {
  int b = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  int lane = threadIdx.x % warpSize;
  if (*pos < w1_qsa_first() || b >= (*pos + 1) / 4) return;
  const float* kb = keys + (size_t)w1_ik_blk(ptab, b) * 128;
  for (int h = 0; h < 4; h++) {
    float sum = 0.f;
    for (int d = lane; d < 128; d += warpSize)
      sum += queries[h * 128 + d] * kb[d];
    for (int s = warpSize / 2; s; s >>= 1) sum += __shfl_down_sync(~0ull, sum, s);
    if (!lane) scores[h * stride + b] = sum;
  }
}

// Mirror of k_index_scores_comb_gs (10_ple_io.inc), kept verbatim so the
// standalone test exercises the exact production algorithm bit-for-bit.
__global__ void k_index_scores_comb_gs(const float* __restrict__ queries,
                                       const float* __restrict__ keys,
                                       float* __restrict__ scores,
                                       const int* __restrict__ pos,
                                       const int* __restrict__ ptab = nullptr) {
  if (*pos < w1_qsa_first()) return;
  const int n = (*pos + 1) / 4;
  const int lane = threadIdx.x % warpSize;
  const int wid = blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  const int nwarp = gridDim.x * (blockDim.x / warpSize);
  for (int b = wid; b < n; b += nwarp) {
    const float* kb = keys + (size_t)w1_ik_blk(ptab, b) * 128;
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

// Mirror of the production rocPRIM top-K selector (10_ple_io.inc k_index_select)
// for the old decode reference path.
template <int Items, int IB, bool Combined = false>
__global__ void k_index_select_ref(const float* scores, int stride, int* selected,
                                   int first, const int* pos = nullptr) {
  static_assert(256 * Items > IB, "selector needs new score items");
  constexpr int IdItems = IB / 256;
  using TopSort = rocprim::block_radix_sort<uint64_t, 256, Items>;
  using IdSort = rocprim::block_radix_sort<int, 256, IdItems>;
  __shared__ union { typename TopSort::storage_type top; typename IdSort::storage_type ids; } storage;
  __shared__ uint64_t best[IB];
  int q = blockIdx.x, t = pos ? *pos : first + q, n = (t + 1) / 4;
  int tid = threadIdx.x;
  if (n <= IB) {
    for (int i = tid; i < IB; i += 256)
      selected[(size_t)q * IB + i] = i < n ? i : -1;
    return;
  }
  for (int i = tid; i < IB; i += 256) best[i] = 0;
  __syncthreads();
  for (int base = 0; base < n; base += 256 * Items - IB) {
    uint64_t items[Items];
    for (int i = 0; i < Items; i++) {
      int rank = tid * Items + i;
      if (rank < IB) items[i] = best[rank];
      else {
        int b = base + rank - IB;
        float s = 0.f;
        if constexpr (Combined) {
          if (b < n) s = scores[(size_t)q * stride + b];
        } else {
          if (b < n)
            for (int h = 0; h < 4; h++) s += fmaxf(0.f, scores[((size_t)q * 4 + h) * stride + b]);
          s *= 0.08838834764831845f;
        }
        items[i] = b < n ? ((uint64_t)__float_as_uint(s) << 32) | (0xffffffffu - (uint32_t)b) : 0;
      }
    }
    TopSort().sort_desc(items, storage.top);
    __syncthreads();
    for (int i = 0; i < Items; i++)
      if (tid * Items + i < IB) best[tid * Items + i] = items[i];
    __syncthreads();
  }
  int ids[IdItems];
  for (int i = 0; i < IdItems; i++)
    ids[i] = (int)(0xffffffffu - (uint32_t)best[tid * IdItems + i]);
  __syncthreads();
  IdSort().sort(ids, storage.ids);
  for (int i = 0; i < IdItems; i++)
    selected[(size_t)q * IB + tid * IdItems + i] = ids[i];
}

static void w1_cmp(const char* tag, int n, const char* what, int ib,
                   const int* d_inew, const int* d_ref) {
  std::vector<int> hr(ib), hn(ib);
  CK(hipMemcpy(hr.data(), d_ref, (size_t)ib * 4, hipMemcpyDeviceToHost));
  CK(hipMemcpy(hn.data(), d_inew, (size_t)ib * 4, hipMemcpyDeviceToHost));
  int diff = 0, fd = -1;
  for (int i = 0; i < ib; i++)
    if (hr[i] != hn[i]) {
      if (fd < 0) fd = i;
      diff++;
    }
  printf("  %-32s n=%-7d %-22s %s", tag, n, what, diff ? "DIFF" : "identical");
  if (diff) printf(" (%d, first i=%d: %d vs %d)", diff, fd, hr[fd], hn[fd]);
  printf("\n");
  if (diff) g_fail = 1;
}

int main(int argc, char** argv) {
  int iters = 20;
  bool quick = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
    else if (a == "--quick") quick = true;
  }
  const Case cases[] = {
      {"8K chunk, first batch", 2048, 2051, 1024},
      {"8K chunk, ragged tail", 2048, 7171, 1021},
      {"small count 17", 4099, 16000, 17},
      {"count 16", 4099, 16383, 16},
      {"early batch of a 48K chunk", 12048, 40000, 1024},
      {"n crosses 8192 (32K)", 8704, 32000, 1024},
      {"odd nb 30001", 30001, 119000, 1000},
      {"128K last batch", 32768, 130048, 1024},
      {"256K last batch", 65536, 261120, 1024},
  };
  const int ncases = sizeof(cases) / sizeof(cases[0]);
  size_t max_q = 1024 * 512, max_k = 65536 * 128, max_sc = 1024 * (size_t)65536;
  float *d_q, *d_k, *d_s0, *d_s1;
  uint16_t *d_qb, *d_kb, *d_sb, *d_qh, *d_kh, *d_sh;
  int *d_i0, *d_i1;
  CK(hipMalloc(&d_q, max_q * 4));
  CK(hipMalloc(&d_k, max_k * 4));
  CK(hipMalloc(&d_s0, max_sc * 4));
  CK(hipMalloc(&d_s1, max_sc * 4));
  CK(hipMalloc(&d_qb, max_q * 2));
  CK(hipMalloc(&d_kb, max_k * 2));
  CK(hipMalloc(&d_sb, max_sc * 2));
  CK(hipMalloc(&d_qh, max_q * 2));
  CK(hipMalloc(&d_kh, max_k * 2));
  CK(hipMalloc(&d_sh, max_sc * 2));
  CK(hipMalloc(&d_i0, 1024 * 512 * 4));
  CK(hipMalloc(&d_i1, 1024 * 512 * 4));
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> hq(max_q), hk(max_k);
  {
    // indexer q/k are RMS-normed (+rope) fp32 vectors; unit-normal entries
    // with a per-row scale spread give a realistic, tie-free score spread.
    for (size_t r = 0; r < max_q / 128; r++) {
      float sc = 0.5f + (float)(r % 7) * 0.1f;
      for (int d = 0; d < 128; d++) hq[r * 128 + d] = nd(rng) * sc * 0.25f;
    }
    for (size_t r = 0; r < max_k / 128; r++) {
      float sc = 0.6f + (float)(r % 5) * 0.15f;
      for (int d = 0; d < 128; d++) hk[r * 128 + d] = nd(rng) * sc;
    }
    CK(hipMemcpy(d_q, hq.data(), max_q * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_k, hk.data(), max_k * 4, hipMemcpyHostToDevice));
    std::vector<uint16_t> hqb(max_q), hkb(max_k);
    for (size_t i = 0; i < max_q; i++) hqb[i] = f2bf_host(hq[i]);
    for (size_t i = 0; i < max_k; i++) hkb[i] = f2bf_host(hk[i]);
    CK(hipMemcpy(d_qb, hqb.data(), max_q * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_kb, hkb.data(), max_k * 2, hipMemcpyHostToDevice));
    std::vector<uint16_t> hqh(max_q), hkh(max_k);
    for (size_t i = 0; i < max_q; i++) hqh[i] = f2h_host(hq[i]);
    for (size_t i = 0; i < max_k; i++) hkh[i] = f2h_host(hk[i]);
    CK(hipMemcpy(d_qh, hqh.data(), max_q * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_kh, hkh.data(), max_k * 2, hipMemcpyHostToDevice));
  }
  printf("== scores: k_index_scores_t64 vs k_index_scores_tiled (full matrix, bitwise)\n");
  for (int ci = 0; ci < ncases; ci++) {
    const Case& c = cases[ci];
    if (quick && c.nb > 32768) continue;
    size_t n = (size_t)c.count * c.nb;
    CK(hipMemset(d_s0, 0xff, n * 4));
    CK(hipMemset(d_s1, 0xff, n * 4));
    k_index_scores_tiled<<<dim3((c.nb + 31) / 32, (c.count + 15) / 16), 256>>>(
        d_q, d_k, d_s0, c.nb, c.count, c.first);
    CK(hipGetLastError());
    k_index_scores_t64<<<index_t64_grid(c.nb, c.count), 256>>>(
        d_q, d_k, d_s1, c.nb, c.count, c.first);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    std::vector<uint32_t> h0(n), h1(n);
    CK(hipMemcpy(h0.data(), d_s0, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), d_s1, n * 4, hipMemcpyDeviceToHost));
    size_t diff = 0, fd = 0, written = 0;
    for (size_t i = 0; i < n; i++) {
      if (h0[i] != 0xffffffffu) written++;
      if (h0[i] != h1[i]) {
        if (!diff) fd = i;
        diff++;
      }
    }
    printf("  %-28s nb=%-6d first=%-6d count=%-5d written=%zu  %s", c.name, c.nb, c.first,
           c.count, written, diff ? "DIFF" : "identical");
    if (diff) {
      float a, b;
      memcpy(&a, &h0[fd], 4);
      memcpy(&b, &h1[fd], 4);
      printf(" (%zu, first t=%zu b=%zu: %.9g vs %.9g)", diff, fd / c.nb, fd % c.nb, a, b);
      g_fail = 1;
    }
    printf("\n");
    // selection on these real scores (only meaningful when the rows are long)
    if ((c.first + c.count) / 4 > 512)
      check_select(c.name, d_s0, c.nb, c.first, c.count, d_i0, d_i1,
                   (c.first + c.count) / 4 <= 8192);
  }

  printf("== C1: k_index_scores_bf16 (bf16 WMMA) vs t64 fp32; overlap + device select\n");
  for (int ci = 0; ci < ncases; ci++) {
    const Case& c = cases[ci];
    if (quick && c.nb > 32768) continue;
    size_t n = (size_t)c.count * c.nb;
    CK(hipMemset(d_s0, 0xff, n * 4));
    CK(hipMemset(d_sb, 0xff, n * 2));
    k_index_scores_t64<<<index_t64_grid(c.nb, c.count), 256>>>(
        d_q, d_k, d_s0, c.nb, c.count, c.first);
    CK(hipGetLastError());
    k_index_scores_wmma16<true><<<index_wmma16_grid(c.nb, c.count), 256>>>(
        d_qb, d_kb, d_sb, c.nb, c.count, c.first);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    std::vector<float> h0(n);
    std::vector<uint16_t> hb(n);
    CK(hipMemcpy(h0.data(), d_s0, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hb.data(), d_sb, n * 2, hipMemcpyDeviceToHost));
    // device select on the bf16 scores, exactly as the engine would route it
    const bool use_rs = (c.first + c.count) / 4 <= 8192;
    CK(hipMemset(d_i1, 0x7f, (size_t)c.count * 512 * 4));
    if (use_rs)
      k_index_select_rs<true, uint16_t><<<c.count, 256>>>(d_sb, c.nb, d_i1, c.first);
    else
      k_index_select_2p<uint16_t><<<c.count, 256>>>(d_sb, c.nb, d_i1, c.first);
    CK(hipGetLastError());
    std::vector<int> hid((size_t)c.count * 512);
    CK(hipMemcpy(hid.data(), d_i1, hid.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> hv(n);
    std::vector<int> sb_(512);
    int sdiff = 0;
    for (size_t i = 0; i < n; i++) hv[i] = bf2f_host(hb[i]);
    for (int t = 0; t < c.count; t++) {
      const int lim = std::min(c.nb, (c.first + t + 1) / 4);
      host_top512(&hb[(size_t)t * c.nb], lim, sb_.data());
      for (int i = 0; i < 512; i++)
        if (sb_[i] != hid[(size_t)t * 512 + i]) sdiff = 1;
    }
    c1_analyze("bf16", c, h0, hv, sdiff);
  }

  printf("== C1-f16: k_index_scores_wmma16<false> (f16 WMMA) vs t64 fp32\n");
  for (int ci = 0; ci < ncases; ci++) {
    const Case& c = cases[ci];
    if (quick && c.nb > 32768) continue;
    size_t n = (size_t)c.count * c.nb;
    CK(hipMemset(d_s0, 0xff, n * 4));
    CK(hipMemset(d_sh, 0xff, n * 2));
    k_index_scores_t64<<<index_t64_grid(c.nb, c.count), 256>>>(
        d_q, d_k, d_s0, c.nb, c.count, c.first);
    CK(hipGetLastError());
    k_index_scores_wmma16<false><<<index_wmma16_grid(c.nb, c.count), 256>>>(
        d_qh, d_kh, d_sh, c.nb, c.count, c.first);
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    std::vector<float> h0(n);
    std::vector<uint16_t> hb(n);
    CK(hipMemcpy(h0.data(), d_s0, n * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hb.data(), d_sh, n * 2, hipMemcpyDeviceToHost));
    // device select on the f16 scores, exactly as the engine would route it
    const bool use_rs = (c.first + c.count) / 4 <= 8192;
    CK(hipMemset(d_i1, 0x7f, (size_t)c.count * 512 * 4));
    if (use_rs)
      k_index_select_rs<true, __half><<<c.count, 256>>>((const __half*)d_sh, c.nb,
                                                       d_i1, c.first);
    else
      k_index_select_2p<__half><<<c.count, 256>>>((const __half*)d_sh, c.nb, d_i1,
                                                  c.first);
    CK(hipGetLastError());
    std::vector<int> hid((size_t)c.count * 512);
    CK(hipMemcpy(hid.data(), d_i1, hid.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> hv(n);
    std::vector<int> sb_(512);
    int sdiff = 0;
    for (size_t i = 0; i < n; i++) hv[i] = h2f_host(hb[i]);
    for (int t = 0; t < c.count; t++) {
      const int lim = std::min(c.nb, (c.first + t + 1) / 4);
      host_top512(&hv[(size_t)t * c.nb], lim, sb_.data());
      for (int i = 0; i < 512; i++)
        if (sb_[i] != hid[(size_t)t * 512 + i]) sdiff = 1;
    }
    c1_analyze("f16", c, h0, hv, sdiff);
  }


  printf("== select: synthetic tie-heavy rows\n");
  {
    const int nb = 32768, first = 130048, count = 256;
    std::vector<float> hs((size_t)count * nb);
    for (int q = 0; q < count; q++)
      for (int b = 0; b < nb; b++) {
        float v;
        switch (q % 4) {
          case 0: v = (float)(rng() % 40) * 0.125f; break;           // huge ties
          case 1: v = (rng() % 100 < 99) ? 0.f : (float)(rng() % 7); break;  // mostly 0
          case 2: v = (rng() % 3 == 0) ? 1.5f : 1.5f - 0.001f * (rng() % 5); break;
          default: v = std::fabs(nd(rng)) * 3.f; break;
        }
        hs[(size_t)q * nb + b] = v;
      }
    CK(hipMemcpy(d_s0, hs.data(), hs.size() * 4, hipMemcpyHostToDevice));
    check_select("ties 128K", d_s0, nb, first, count, d_i0, d_i1, false);
    check_select("ties 30K", d_s0, nb, 30000, count, d_i0, d_i1, true);
  }

  printf("== speed (128K / 256K last batch, %d iters)\n", iters);
  for (int ci = 0; ci < ncases; ci++) {
    const Case& c = cases[ci];
    if (c.nb < 32768 || (quick && c.nb > 32768)) continue;
    auto told = [&] {
      k_index_scores_tiled<<<dim3((c.nb + 31) / 32, (c.count + 15) / 16), 256>>>(
          d_q, d_k, d_s0, c.nb, c.count, c.first);
    };
    auto tnew = [&] {
      k_index_scores_t64<<<index_t64_grid(c.nb, c.count), 256>>>(
          d_q, d_k, d_s1, c.nb, c.count, c.first);
    };
    auto tbf = [&] {
      k_index_scores_wmma16<true><<<index_wmma16_grid(c.nb, c.count), 256>>>(
          d_qb, d_kb, d_sb, c.nb, c.count, c.first);
    };
    auto tfh = [&] {
      k_index_scores_wmma16<false><<<index_wmma16_grid(c.nb, c.count), 256>>>(
          d_qh, d_kh, d_sh, c.nb, c.count, c.first);
    };
    float mo = time_ms(told, iters), mn = time_ms(tnew, iters),
          mb = time_ms(tbf, iters), mh = time_ms(tfh, iters);
    double f = flops_of(c);
    printf("  %-18s score  old %7.3f ms (%5.2f TFLOPS)  new %7.3f ms (%5.2f TFLOPS)  x%.2f\n",
           c.name, mo, f / mo / 1e9, mn, f / mn / 1e9, mo / mn);
    printf("  %-18s score  bf16 %6.3f ms (%5.2f TF) x%.2f  f16 %6.3f ms (%5.2f TF) x%.2f vs t64\n",
           c.name, mb, f / mb / 1e9, mn / mb, mh, f / mh / 1e9, mn / mh);
    auto sold = [&] {
      k_index_select_stream<true><<<c.count, 256>>>(d_s0, c.nb, d_i0, c.first);
    };
    auto snew = [&] { k_index_select_2p<<<c.count, 256>>>(d_s0, c.nb, d_i1, c.first); };
    auto sbf = [&] {
      k_index_select_2p<uint16_t><<<c.count, 256>>>(d_sb, c.nb, d_i1, c.first);
    };
    auto sfh = [&] {
      k_index_select_2p<__half><<<c.count, 256>>>((const __half*)d_sh, c.nb, d_i1,
                                                  c.first);
    };
    float so = time_ms(sold, iters), sn = time_ms(snew, iters),
          sb2 = time_ms(sbf, iters), sh2 = time_ms(sfh, iters);
    printf("  %-18s select old %7.3f ms  new %7.3f ms  x%.2f  bf16 %7.3f ms  x%.2f  f16 %7.3f ms  x%.2f\n",
           c.name, so, sn, so / sn, sb2, sn / sb2, sh2, sn / sh2);
  }

  printf("== WP-1: k_index_scores_comb_gs + k_index_select_pos_comb (1M decode hot path)\n");
  {
    const int max_n = 262144;
    const int pos_case_n[] = {-1, -2, 128, 512, 2048, 8192, 8193, 65536, 262144};
    const char* pos_case_name[] = {"pos<first", "first sp-blk", "n=128", "n=512",
                                   "n=2048", "n=8192", "n=8193", "n=65536", "n=262144"};
    float *d_sc, *d_sref;
    int *d_inew, *d_in_c64;
    int *d_nref512, *d_nref1024, *d_tref512, *d_tref1024, *d_pos;
    CK(hipMalloc(&d_sc, (size_t)max_n * 4));
    CK(hipMalloc(&d_sref, (size_t)max_n * 4 * 4));
    CK(hipMalloc(&d_inew, 1024 * 4));
    CK(hipMalloc(&d_in_c64, 1024 * 4));
    CK(hipMalloc(&d_nref512, 512 * 4));
    CK(hipMalloc(&d_nref1024, 1024 * 4));
    CK(hipMalloc(&d_tref512, 512 * 4));
    CK(hipMalloc(&d_tref1024, 1024 * 4));
    CK(hipMalloc(&d_pos, 4));
    // WP-1 covers n up to 262144 blocks (1M context): a dedicated fully-initial
    // 262144x128 key buffer so block b in [65536, 262144) never OOBs the
    // 65536x128 d_k used by the earlier score/select sections.
    const size_t k1m_rows = 262144, k1m_nf = k1m_rows * 128;
    float* d_k1m;
    CK(hipMalloc(&d_k1m, k1m_nf * 4));
    std::vector<float> hk1m(k1m_nf);
    for (size_t r = 0; r < k1m_rows; r++) {
      float sc = 0.6f + (float)(r % 5) * 0.15f;
      for (int d = 0; d < 128; d++) hk1m[r * 128 + d] = nd(rng) * sc;
    }
    CK(hipMemcpy(d_k1m, hk1m.data(), k1m_nf * 4, hipMemcpyHostToDevice));
    int cur_budget = 512;
    auto set_budget = [&](int b) {
      if (b != cur_budget) {
        CK(hipMemcpyToSymbol(g_index_budget_d, &b, 4));
        cur_budget = b;
      }
    };
    const int gsc_cap = 2048;  // mirror of index_score_ctas_cap() default
    // Random-score rows from the real indexer q/k: fused scorer + pos_comb vs
    // the original k_index_scores + rocPRIM selectors, both budgets.
    for (int bi = 0; bi < 2; bi++) {
      const int budget = bi == 0 ? 512 : 1024;
      set_budget(budget);
      printf("  -- budget=%d random rows\n", budget);
      for (int k = 0; k < (int)(sizeof(pos_case_n) / sizeof(pos_case_n[0])); k++) {
        const int pc = pos_case_n[k];
        // -1: pos just below the first eligible block; -2: exactly at the
        // first sparse-block boundary pos = budget * 4 + 3 (n = budget + 1).
        int pos = pc == -1 ? budget * 4 + 2 : (pc == -2 ? budget * 4 + 3 : pc * 4 - 1);
        const int n = (pos + 1) / 4;
        CK(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice));
        k_index_scores_ref<<<(n + 3) / 4, 128>>>(d_q, d_k1m, d_sref, n, d_pos, nullptr);
        CK(hipGetLastError());
        k_index_scores_comb_gs<<<std::min((n + 3) / 4, gsc_cap), 128>>>(
            d_q, d_k1m, d_sc, d_pos, nullptr);
        CK(hipGetLastError());
        CK(hipMemset(d_inew, 0x7f, 1024 * 4));
        k_index_select_pos_comb<<<1, 256>>>(d_sc, n, d_inew, 0, ISEL_CAP, d_pos);
        CK(hipGetLastError());
        if (budget == 512) {
          CK(hipMemset(d_nref512, 0x7f, 512 * 4));
          k_index_select_ref<4, 512, false><<<1, 256>>>(d_sref, n, d_nref512, 0, d_pos);
        } else {
          CK(hipMemset(d_nref1024, 0x7f, 1024 * 4));
          k_index_select_ref<8, 1024, false><<<1, 256>>>(d_sref, n, d_nref1024, 0, d_pos);
        }
        CK(hipMemset(d_tref512, 0x7f, 512 * 4));
        CK(hipMemset(d_tref1024, 0x7f, 1024 * 4));
        k_index_select_ref<4, 512, true><<<1, 256>>>(d_sc, n, d_tref512, 0, d_pos);
        k_index_select_ref<8, 1024, true><<<1, 256>>>(d_sc, n, d_tref1024, 0, d_pos);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        w1_cmp(pos_case_name[k], n, "vs old nc scores", budget,
               d_inew, budget == 512 ? d_nref512 : d_nref1024);
        w1_cmp(pos_case_name[k], n, "vs combined true", budget,
               d_inew, budget == 512 ? d_tref512 : d_tref1024);
      }
    }
    // Non-identity shuffled ptab: logical page -> physical page rotation by
    // 2049 mod 4096 (gcd(2049, 4096) == 1, so a permutation) over d_k1m's 4096
    // pages, covering cross-page boundaries. A small budget lets every n clear
    // the pos >= qsa_first gate (n >= budget + 1) and take the radix paths.
    // Every merged score float is compared bitwise against the production
    // formula (per-head ref scores + ordered ReLU sum * scale), and the
    // pos_comb selection against the production rs / 2p selectors.
    {
      const int ptab_ns[] = {64, 65, 128, 129, 2048, 9000};
      const char* ptab_names[] = {"n=64", "n=65", "n=128", "n=129", "n=2048", "n=9000"};
      const int pbudget = 32;
      constexpr int NPN = 4096;
      int* d_ptab;
      CK(hipMalloc(&d_ptab, NPN * 4));
      std::vector<int> hptab(NPN);
      for (int i = 0; i < NPN; i++) hptab[i] = (i + 2049) % NPN;
      CK(hipMemcpy(d_ptab, hptab.data(), NPN * 4, hipMemcpyHostToDevice));
      set_budget(pbudget);
      printf("  -- budget=%d paged non-identity ptab (cross-page n)\n", pbudget);
      for (int k = 0; k < (int)(sizeof(ptab_ns) / sizeof(ptab_ns[0])); k++) {
        const int n = ptab_ns[k];
        const int pos = n * 4 - 1;
        CK(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice));
        k_index_scores_ref<<<(n + 3) / 4, 128>>>(d_q, d_k1m, d_sref, n, d_pos, d_ptab);
        CK(hipGetLastError());
        k_index_scores_comb_gs<<<std::min((n + 3) / 4, gsc_cap), 128>>>(
            d_q, d_k1m, d_sc, d_pos, d_ptab);
        CK(hipGetLastError());
        CK(hipMemset(d_inew, 0x7f, 1024 * 4));
        k_index_select_pos_comb<<<1, 256>>>(d_sc, n, d_inew, 0, ISEL_CAP, d_pos);
        CK(hipGetLastError());
        CK(hipMemset(d_tref512, 0x7f, 512 * 4));
        if (n <= 8192)
          k_index_select_rs<true><<<1, 256>>>(d_sc, n, d_tref512, 0, d_pos);
        else
          k_index_select_2p<<<1, 256>>>(d_sc, n, d_tref512, 0, ISEL_CAP, d_pos);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        std::vector<float> hsr((size_t)n * 4), hsc(n);
        CK(hipMemcpy(hsr.data(), d_sref, (size_t)n * 4 * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hsc.data(), d_sc, (size_t)n * 4, hipMemcpyDeviceToHost));
        int sdiff = 0;
        size_t sfd = 0;
        for (int b = 0; b < n; b++) {
          float s = 0.f;
          for (int h = 0; h < 4; h++) s += fmaxf(0.f, hsr[(size_t)h * n + b]);
          s *= 0.08838834764831845f;
          if (memcmp(&s, &hsc[b], 4)) {
            if (!sdiff) sfd = (size_t)b;
            sdiff++;
          }
        }
        printf("  %-32s n=%-7d merged scores %s", ptab_names[k], n,
               sdiff ? "DIFF" : "identical");
        if (sdiff) printf(" (%d, first b=%zu)", sdiff, sfd);
        printf("\n");
        if (sdiff) g_fail = 1;
        w1_cmp("paged pos_comb", n, "vs prod rs/2p", pbudget, d_inew, d_tref512);
      }
      set_budget(512);
      CK(hipFree(d_ptab));
    }
    // Synthetic tie-heavy combined rows: heavy score ties exercise the rs and
    // 2p tie paths; cap=64 forces the streaming fallback on n > 8192.
    const int tie_ns[] = {8192, 8193, 65536, 262144};
    for (int bi = 0; bi < 2; bi++) {
      const int budget = bi == 0 ? 512 : 1024;
      set_budget(budget);
      printf("  -- budget=%d tie-heavy & cap fallback\n", budget);
      for (int k = 0; k < (int)(sizeof(tie_ns) / sizeof(tie_ns[0])); k++) {
        const int n = tie_ns[k];
        const int pos = n * 4 - 1;
        std::vector<float> ht(max_n);
        for (int b = 0; b < n; b++) ht[b] = (float)(rng() % 40) * 0.125f;
        if (k == 2)  // mostly-zero: ncand in the threshold bin > ISEL_CAP too
          for (int b = 0; b < n; b++) ht[b] = (rng() % 100 < 99) ? 0.f : (float)(rng() % 7);
        if (k == 3)  // 1M: heavily quantized duplicates everywhere
          for (int b = 0; b < n; b++) ht[b] = (float)(rng() % 16) * 0.5f;
        CK(hipMemcpy(d_sc, ht.data(), (size_t)n * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_pos, &pos, 4, hipMemcpyHostToDevice));
        CK(hipMemset(d_inew, 0x7f, 1024 * 4));
        k_index_select_pos_comb<<<1, 256>>>(d_sc, n, d_inew, 0, ISEL_CAP, d_pos);
        CK(hipGetLastError());
        if (n > 8192) {
          CK(hipMemset(d_in_c64, 0x7f, 1024 * 4));
          k_index_select_pos_comb<<<1, 256>>>(d_sc, n, d_in_c64, 0, 64, d_pos);
          CK(hipGetLastError());
        }
        CK(hipMemset(d_tref512, 0x7f, 512 * 4));
        CK(hipMemset(d_tref1024, 0x7f, 1024 * 4));
        k_index_select_ref<4, 512, true><<<1, 256>>>(d_sc, n, d_tref512, 0, d_pos);
        k_index_select_ref<8, 1024, true><<<1, 256>>>(d_sc, n, d_tref1024, 0, d_pos);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        char tag[48];
        snprintf(tag, sizeof tag, "%s n=%d", k == 2 ? "mostly-zero" : (k == 3 ? "1M quant" : "tie"), n);
        w1_cmp(tag, n, "pos_comb cap=4096", budget,
               d_inew, budget == 512 ? d_tref512 : d_tref1024);
        if (n > 8192)
          w1_cmp(tag, n, "pos_comb cap=64", budget,
                 d_in_c64, budget == 512 ? d_tref512 : d_tref1024);
      }
    }
    set_budget(512);
    CK(hipFree(d_sc));
    CK(hipFree(d_sref));
    CK(hipFree(d_inew));
    CK(hipFree(d_in_c64));
    CK(hipFree(d_nref512));
    CK(hipFree(d_nref1024));
    CK(hipFree(d_tref512));
    CK(hipFree(d_tref1024));
    CK(hipFree(d_pos));
    CK(hipFree(d_k1m));
  }
  CK(hipDeviceSynchronize());
  printf(g_fail ? "FAIL\n" : "PASS\n");
  return g_fail;
}
