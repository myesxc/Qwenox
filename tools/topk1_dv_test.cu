// topk1_dv_test.cu -- unit test for the WP7-4 capture-safe single-pass exact
// top-k (k_sms_topk1_s1 + k_sms_topk1_s2) in src/gpu/parts/21_kernels_ple.inc.
//
// Coverage:
//   * full-vocab style: n = 248320, dv_ids = nullptr, k = 1/20/50/64
//   * sampled-draft style: n = 72253 with an ascending dv_ids subtable map,
//     k = 1/20/64
//   * boundary n = 262144 (64 * 4096, one full 4096-element stage-1 slot)
//   * adversarial ties: long exact-float runs (incl. -0.0f / +0.0f),
//     -INFINITY tails, negative values, every element equal, winners
//     clustered in a single 4096-element block
//   * *d_k = 0 and *d_k = 65 no-op guards (output buffers stay untouched)
//
// Output is asserted 100% 0-ULP bit-identical (id int + float bits) against
// the CPU std::sort reference ordered (value desc, id asc) -- exactly the
// sms_topk_rows host truncation comparator. Compile only (the binary is run
// by the main agent on a GPU machine). Last line: PASS / FAIL.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                              \
  do {                                                                     \
    hipError_t e_ = (x);                                                   \
    if (e_ != hipSuccess) {                                                \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_),    \
              __FILE__, __LINE__);                                         \
      printf("FAIL\n");                                                    \
      exit(1);                                                             \
    }                                                                      \
  } while (0)

#include "21_kernels_ple.inc"

static int fails = 0;
static void bad(const char* what) {
  printf("  FAIL: %s\n", what);
  fails++;
}

// Comparator identical to sms_topk_rows' host truncation sort: (val desc, id
// asc). IEEE rules make -0.0f == +0.0f, so those tie on value (id asc wins).
struct CmpRef {
  const std::vector<float>& x;
  bool operator()(int a, int b) const {
    if (x[(size_t)a] != x[(size_t)b]) return x[(size_t)a] > x[(size_t)b];
    return a < b;
  }
};

// CPU reference: top-k over x, then map each winner's local id through the
// optional ascending subtable map (exactly what stage 2 does on device).
static void cpu_ref(const std::vector<float>& x, int k,
                    const std::vector<int>* map, std::vector<int>& ids,
                    std::vector<float>& vals) {
  std::vector<int> ord((size_t)x.size());
  for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
  std::sort(ord.begin(), ord.end(), CmpRef{x});
  ids.resize((size_t)k);
  vals.resize((size_t)k);
  for (int j = 0; j < k; j++) {
    const int lid = ord[(size_t)j];
    ids[(size_t)j] = map ? (*map)[(size_t)lid] : lid;
    vals[(size_t)j] = x[(size_t)lid];
  }
}

static unsigned fbits(float v) {
  unsigned u = 0;
  std::memcpy(&u, &v, 4);
  return u;
}

// Run one full stage1+stage2 case on device buffers and compare the winner
// (id, val) list against the CPU reference, bit-for-bit.
static bool run_one(const std::vector<float>& x, const std::vector<int>* map,
                    int expect_k) {
  const int n = (int)x.size();
  float* d_x = nullptr;
  int* d_dv = nullptr;
  int* d_k = nullptr;
  float* d_cv = nullptr;
  int* d_ci = nullptr;
  int* d_oids = nullptr;
  float* d_ovals = nullptr;
  std::vector<int> h_oids((size_t)kSmsTk1MaxK, 0x12345678);
  std::vector<float> h_ovals((size_t)kSmsTk1MaxK, 12.25f);
  bool ok = true;
  CK(hipMalloc(&d_x, (size_t)n * 4));
  CK(hipMalloc(&d_k, 4));
  CK(hipMalloc(&d_cv, (size_t)kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ci, (size_t)kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_oids, (size_t)kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ovals, (size_t)kSmsTk1MaxK * 4));
  if (map) CK(hipMalloc(&d_dv, (size_t)map->size() * 4));
  CK(hipMemcpy(d_x, x.data(), (size_t)n * 4, hipMemcpyHostToDevice));
  if (map)
    CK(hipMemcpy(d_dv, map->data(), (size_t)map->size() * 4,
                 hipMemcpyHostToDevice));
  CK(hipMemcpy(d_k, &expect_k, 4, hipMemcpyHostToDevice));
  k_sms_topk1_s1<<<kSmsTk1Blocks, 256, 0, nullptr>>>(d_x, n, d_k, d_cv, d_ci);
  k_sms_topk1_s2<<<1, 256, 0, nullptr>>>(d_cv, d_ci, d_k, d_dv, d_oids,
                                         d_ovals);
  CK(hipDeviceSynchronize());
  std::vector<int> ref_ids;
  std::vector<float> ref_vals;
  cpu_ref(x, expect_k, map, ref_ids, ref_vals);
  CK(hipMemcpy(h_oids.data(), d_oids, (size_t)expect_k * 4,
               hipMemcpyDeviceToHost));
  CK(hipMemcpy(h_ovals.data(), d_ovals, (size_t)expect_k * 4,
               hipMemcpyDeviceToHost));
  for (int j = 0; j < expect_k; j++) {
    if (h_oids[(size_t)j] != ref_ids[(size_t)j] ||
        fbits(h_ovals[(size_t)j]) != fbits(ref_vals[(size_t)j])) {
      printf("    rank %d: got (%d, %g, bits 0x%08x) want (%d, %g, bits 0x%08x)\n",
             j, h_oids[(size_t)j], (double)h_ovals[(size_t)j],
             fbits(h_ovals[(size_t)j]), ref_ids[(size_t)j],
             (double)ref_vals[(size_t)j], fbits(ref_vals[(size_t)j]));
      ok = false;
      break;
    }
  }
  if (d_dv) CK(hipFree(d_dv));
  CK(hipFree(d_x));
  CK(hipFree(d_k));
  CK(hipFree(d_cv));
  CK(hipFree(d_ci));
  CK(hipFree(d_oids));
  CK(hipFree(d_ovals));
  return ok;
}

// No-op guard: with *d_k = 0 (and > 64) both kernels must return on line 1
// without touching the output buffers.
static void test_noop(int n) {
  std::vector<float> x((size_t)n);
  for (int i = 0; i < n; i++) x[(size_t)i] = (float)(i % 3);
  float* d_x = nullptr;
  int* d_k = nullptr;
  float* d_cv = nullptr;
  int* d_ci = nullptr;
  int* d_oids = nullptr;
  float* d_ovals = nullptr;
  CK(hipMalloc(&d_x, (size_t)n * 4));
  CK(hipMalloc(&d_k, 4));
  CK(hipMalloc(&d_cv, (size_t)kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ci, (size_t)kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_oids, 4));
  CK(hipMalloc(&d_ovals, 4));
  CK(hipMemcpy(d_x, x.data(), (size_t)n * 4, hipMemcpyHostToDevice));
  const int sent_i = 0x13579bdf;
  const float sent_f = -3.75f;
  for (int k : {0, 65}) {
    CK(hipMemcpy(d_k, &k, 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_oids, &sent_i, 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_ovals, &sent_f, 4, hipMemcpyHostToDevice));
    k_sms_topk1_s1<<<kSmsTk1Blocks, 256, 0, nullptr>>>(d_x, n, d_k, d_cv, d_ci);
    k_sms_topk1_s2<<<1, 256, 0, nullptr>>>(d_cv, d_ci, d_k, nullptr, d_oids,
                                           d_ovals);
    CK(hipDeviceSynchronize());
    int got_i = 0;
    float got_f = 0.f;
    CK(hipMemcpy(&got_i, d_oids, 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(&got_f, d_ovals, 4, hipMemcpyDeviceToHost));
    char buf[64];
    snprintf(buf, sizeof(buf), "no-op *d_k=%d leaves outputs untouched", k);
    if (got_i != sent_i || fbits(got_f) != fbits(sent_f)) {
      bad(buf);
    } else {
      printf("  ok: %s\n", buf);
    }
  }
  CK(hipFree(d_x));
  CK(hipFree(d_k));
  CK(hipFree(d_cv));
  CK(hipFree(d_ci));
  CK(hipFree(d_oids));
  CK(hipFree(d_ovals));
}

// Pinned-host write path used by production: kernels write straight to
// coherent host-pinned buffers, consumed after one stream sync.
static void test_pinned(int n, int k) {
  std::mt19937 rng((unsigned)n * 7 + (unsigned)k);
  std::normal_distribution<float> nd(0.0f, 4.0f);
  std::vector<float> x((size_t)n);
  for (auto& v : x) v = nd(rng);
  x[(size_t)(n - 1)] = 100.25f;  // guaranteed stable rank-0 winner
  float* d_x = nullptr;
  int* d_k = nullptr;
  float* d_cv = nullptr;
  int* d_ci = nullptr;
  int* p_ids = nullptr;
  float* p_vals = nullptr;
  CK(hipMalloc(&d_x, (size_t)n * 4));
  CK(hipMalloc(&d_k, 4));
  CK(hipMalloc(&d_cv, (size_t)kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ci, (size_t)kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipHostMalloc((void**)&p_ids, (size_t)kSmsTk1MaxK * 4,
                   hipHostMallocCoherent | hipHostMallocMapped));
  CK(hipHostMalloc((void**)&p_vals, (size_t)kSmsTk1MaxK * 4,
                   hipHostMallocCoherent | hipHostMallocMapped));
  CK(hipMemcpy(d_x, x.data(), (size_t)n * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_k, &k, 4, hipMemcpyHostToDevice));
  for (int i = 0; i < kSmsTk1MaxK; i++) {
    p_ids[i] = 0x76543210 + i;
    p_vals[i] = -99.f;
  }
  k_sms_topk1_s1<<<kSmsTk1Blocks, 256, 0, nullptr>>>(d_x, n, d_k, d_cv, d_ci);
  k_sms_topk1_s2<<<1, 256, 0, nullptr>>>(d_cv, d_ci, d_k, nullptr, p_ids,
                                         p_vals);
  CK(hipStreamSynchronize(0));
  std::vector<int> ref_ids;
  std::vector<float> ref_vals;
  cpu_ref(x, k, nullptr, ref_ids, ref_vals);
  bool ok = true;
  for (int j = 0; j < k; j++) {
    if (p_ids[j] != ref_ids[(size_t)j] || fbits(p_vals[j]) != fbits(ref_vals[(size_t)j])) {
      ok = false;
      break;
    }
  }
  printf(ok ? "  ok: pinned-host direct write (n=%d, k=%d)\n"
            : "  FAIL: pinned-host direct write (n=%d, k=%d)\n",
         n, k);
  if (!ok) {
    bad("pinned-host direct write");
    for (int j = 0; j < k && j < 8; j++)
      printf("    rank %d: got (%d, %g) want (%d, %g)\n", j, p_ids[j],
             (double)p_vals[j], ref_ids[(size_t)j], (double)ref_vals[(size_t)j]);
  }
  CK(hipHostFree(p_ids));
  CK(hipHostFree(p_vals));
  CK(hipFree(d_x));
  CK(hipFree(d_k));
  CK(hipFree(d_cv));
  CK(hipFree(d_ci));
}

// Multi-row (Batch-8 D2) CPU reference: per-row top-k over n elements at
// stride, packed row-major k per row, ordered (val desc, id asc) with IEEE
// ties (-0.0f == +0.0f, smaller id wins) -- exactly sms_topk_rows' truncation.
static void cpu_ref_rows(const std::vector<float>& x, int n, int stride,
                         int rows, int k, std::vector<int>& ids,
                         std::vector<float>& vals) {
  std::vector<int> ord((size_t)n);
  ids.assign((size_t)rows * k, 0);
  vals.assign((size_t)rows * k, 0.0f);
  for (int r = 0; r < rows; r++) {
    const float* row = x.data() + (size_t)r * stride;
    for (int i = 0; i < n; i++) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      if (row[(size_t)a] != row[(size_t)b])
        return row[(size_t)a] > row[(size_t)b];
      return a < b;
    });
    for (int j = 0; j < k; j++) {
      ids[(size_t)r * k + (size_t)j] = ord[(size_t)j];
      vals[(size_t)r * k + (size_t)j] = row[(size_t)ord[(size_t)j]];
    }
  }
}

// Batch-8 D2: multi-row fused exact top-k (k_sms_topk_b_s1 + k_sms_topk_b_s2)
// straight into pinned host buffers (stride kSmsTk1MaxK per row). Every row is
// bit-compared (int id + float bits via memcmp) against the per-row CPU
// std::sort reference.
static bool run_multi(const std::vector<float>& x, int n, int stride, int rows,
                      int k) {
  float* d_x = nullptr;
  int* d_k = nullptr;
  float* d_cv = nullptr;
  int* d_ci = nullptr;
  int* p_ids = nullptr;
  float* p_vals = nullptr;
  CK(hipMalloc(&d_x, (size_t)rows * (size_t)stride * 4));
  CK(hipMalloc(&d_k, 4));
  CK(hipMalloc(&d_cv,
               (size_t)kSmsTkbMaxRows * kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ci,
               (size_t)kSmsTkbMaxRows * kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipHostMalloc((void**)&p_ids, (size_t)kSmsTkbMaxRows * kSmsTk1MaxK * 4,
                   hipHostMallocCoherent | hipHostMallocMapped));
  CK(hipHostMalloc((void**)&p_vals, (size_t)kSmsTkbMaxRows * kSmsTk1MaxK * 4,
                   hipHostMallocCoherent | hipHostMallocMapped));
  CK(hipMemcpy(d_x, x.data(), (size_t)rows * (size_t)stride * 4,
               hipMemcpyHostToDevice));
  CK(hipMemcpy(d_k, &k, 4, hipMemcpyHostToDevice));
  k_sms_topk_b_s1<<<dim3(kSmsTk1Blocks, rows), 256, 0, nullptr>>>(
      d_x, n, stride, d_k, d_cv, d_ci);
  k_sms_topk_b_s2<<<dim3(1, rows), 256, 0, nullptr>>>(d_cv, d_ci, d_k, p_ids,
                                                       p_vals);
  CK(hipStreamSynchronize(0));
  std::vector<int> ref_ids;
  std::vector<float> ref_vals;
  cpu_ref_rows(x, n, stride, rows, k, ref_ids, ref_vals);
  bool ok = true;
  for (int r = 0; r < rows && ok; r++) {
    const int* gids = p_ids + (size_t)r * kSmsTk1MaxK;
    const float* gvals = p_vals + (size_t)r * kSmsTk1MaxK;
    const int* rids = ref_ids.data() + (size_t)r * k;
    const float* rvals = ref_vals.data() + (size_t)r * k;
    if (memcmp(gids, rids, (size_t)k * 4) != 0 ||
        memcmp(gvals, rvals, (size_t)k * 4) != 0) {
      printf("    row %d rank 0: got (%d, %g, bits 0x%08x) want (%d, %g, "
             "bits 0x%08x)\n",
             r, gids[0], (double)gvals[0], fbits(gvals[0]), rids[0],
             (double)rvals[0], fbits(rvals[0]));
      ok = false;
    }
  }
  CK(hipHostFree(p_ids));
  CK(hipHostFree(p_vals));
  CK(hipFree(d_x));
  CK(hipFree(d_k));
  CK(hipFree(d_cv));
  CK(hipFree(d_ci));
  return ok;
}

// Multi-row no-op guard: with *d_k = 0 (and > 64) both kernels must return on
// line 1 without touching any row of the pinned output buffers.
static void test_multi_noop(int rows, int n) {
  std::vector<float> x((size_t)rows * (size_t)n);
  for (int r = 0; r < rows; r++)
    for (int i = 0; i < n; i++)
      x[(size_t)r * n + (size_t)i] = (float)((i + r * 7) % 3);
  float* d_x = nullptr;
  int* d_k = nullptr;
  float* d_cv = nullptr;
  int* d_ci = nullptr;
  int* p_ids = nullptr;
  float* p_vals = nullptr;
  CK(hipMalloc(&d_x, (size_t)rows * (size_t)n * 4));
  CK(hipMalloc(&d_k, 4));
  CK(hipMalloc(&d_cv,
               (size_t)kSmsTkbMaxRows * kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ci,
               (size_t)kSmsTkbMaxRows * kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipHostMalloc((void**)&p_ids, (size_t)kSmsTkbMaxRows * kSmsTk1MaxK * 4,
                   hipHostMallocCoherent | hipHostMallocMapped));
  CK(hipHostMalloc((void**)&p_vals, (size_t)kSmsTkbMaxRows * kSmsTk1MaxK * 4,
                   hipHostMallocCoherent | hipHostMallocMapped));
  CK(hipMemcpy(d_x, x.data(), (size_t)rows * (size_t)n * 4,
               hipMemcpyHostToDevice));
  const int sent_i = 0x51a7c0de;
  const float sent_f = -7.125f;
  for (int k : {0, 65}) {
    CK(hipMemcpy(d_k, &k, 4, hipMemcpyHostToDevice));
    for (int r = 0; r < kSmsTkbMaxRows; r++)
      for (int j = 0; j < kSmsTk1MaxK; j++) {
        const int idx = r * kSmsTk1MaxK + j;
        p_ids[idx] = sent_i + r;
        p_vals[idx] = sent_f + (float)r;
      }
    k_sms_topk_b_s1<<<dim3(kSmsTk1Blocks, rows), 256, 0, nullptr>>>(
        d_x, n, n, d_k, d_cv, d_ci);
    k_sms_topk_b_s2<<<dim3(1, rows), 256, 0, nullptr>>>(d_cv, d_ci, d_k, p_ids,
                                                        p_vals);
    CK(hipStreamSynchronize(0));
    bool good = true;
    for (int r = 0; r < kSmsTkbMaxRows && good; r++)
      for (int j = 0; j < kSmsTk1MaxK; j++) {
        const int idx = r * kSmsTk1MaxK + j;
        if (p_ids[idx] != sent_i + r ||
            fbits(p_vals[idx]) != fbits(sent_f + (float)r)) {
          good = false;
          break;
        }
      }
    char buf[80];
    snprintf(buf, sizeof(buf),
             "multi no-op *d_k=%d rows=%d leaves all outputs untouched", k,
             rows);
    if (good)
      printf("  ok: %s\n", buf);
    else
      bad(buf);
  }
  CK(hipHostFree(p_ids));
  CK(hipHostFree(p_vals));
  CK(hipFree(d_x));
  CK(hipFree(d_k));
  CK(hipFree(d_cv));
  CK(hipFree(d_ci));
}

// Batch-8 D2 latency microbenchmark: average GPU latency over `iters` runs for
// the new fused k_sms_topk_b_s1/s2 vs the two-pass radix k_tk_* pipeline on
// n = 248320 gaussian logit rows (real rows take the normal 10-bit radix +
// bitonic path). hipEventElapsedTime brackets the full per-iteration pipeline
// on the default stream, including the radix path's two hist memsets.
static void bench_topk(int n, int rows, int k, int iters) {
  const int tcap = 512;
  std::vector<float> x((size_t)rows * (size_t)n);
  std::mt19937 rng((unsigned)(0xD2B84AFEu ^ (unsigned)rows * 999983u));
  std::normal_distribution<float> nd(0.0f, 3.0f);
  for (auto& v : x) v = nd(rng);
  float* d_x = nullptr;
  int* d_kb = nullptr;
  float* d_cv = nullptr;
  int* d_ci = nullptr;
  int* d_fout_ids = nullptr;
  float* d_fout_vals = nullptr;
  int* d_tkc = nullptr;
  unsigned* d_tkh = nullptr;
  int* d_tkn = nullptr;
  int* d_tkii = nullptr;
  float* d_tkv = nullptr;
  CK(hipMalloc(&d_x, (size_t)rows * (size_t)n * 4));
  CK(hipMalloc(&d_kb, 4));
  CK(hipMalloc(&d_cv,
               (size_t)kSmsTkbMaxRows * kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_ci,
               (size_t)kSmsTkbMaxRows * kSmsTk1Blocks * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_fout_ids, (size_t)kSmsTkbMaxRows * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_fout_vals, (size_t)kSmsTkbMaxRows * kSmsTk1MaxK * 4));
  CK(hipMalloc(&d_tkc, (size_t)rows * 8 * 4));
  CK(hipMalloc(&d_tkh, (size_t)rows * 4096 * 4));
  CK(hipMalloc(&d_tkn, (size_t)rows * 4));
  CK(hipMalloc(&d_tkii, (size_t)rows * tcap * 4));
  CK(hipMalloc(&d_tkv, (size_t)rows * tcap * 4));
  CK(hipMemcpy(d_x, x.data(), (size_t)rows * (size_t)n * 4,
               hipMemcpyHostToDevice));
  CK(hipMemcpy(d_kb, &k, 4, hipMemcpyHostToDevice));

  hipEvent_t e0 = nullptr, e1 = nullptr;
  CK(hipEventCreate(&e0));
  CK(hipEventCreate(&e1));
  const dim3 bgrid(kSmsTk1Blocks, rows), ogrid(1, rows), hgrid(8, rows);
  for (int i = 0; i < 10; i++) {  // warm up both pipelines
    k_sms_topk_b_s1<<<bgrid, 256, 0, nullptr>>>(d_x, n, n, d_kb, d_cv, d_ci);
    k_sms_topk_b_s2<<<ogrid, 256, 0, nullptr>>>(d_cv, d_ci, d_kb, d_fout_ids,
                                                d_fout_vals);
    k_tk_init<<<rows, 32, 0, nullptr>>>(d_tkc, k);
    CK(hipMemsetAsync(d_tkh, 0, (size_t)rows * 4096 * 4, 0));
    k_tk_hist<0><<<hgrid, 256, 0, nullptr>>>(d_x, n, n, d_tkc, d_tkh);
    k_tk_scan<0><<<dim3(1, rows), 256, 0, nullptr>>>(d_tkh, d_tkc, d_tkn);
    CK(hipMemsetAsync(d_tkh, 0, (size_t)rows * 4096 * 4, 0));
    k_tk_hist<1><<<hgrid, 256, 0, nullptr>>>(d_x, n, n, d_tkc, d_tkh);
    k_tk_scan<1><<<dim3(1, rows), 256, 0, nullptr>>>(d_tkh, d_tkc, d_tkn);
    k_tk_collect<<<hgrid, 256, 0, nullptr>>>(d_x, n, n, d_tkc, d_tkii, d_tkv,
                                             d_tkn, tcap);
  }

  double fused = 0.0, radix = 0.0;
  float ms = 0.0f;
  for (int i = 0; i < iters; i++) {
    CK(hipEventRecord(e0, 0));
    k_sms_topk_b_s1<<<bgrid, 256, 0, nullptr>>>(d_x, n, n, d_kb, d_cv, d_ci);
    k_sms_topk_b_s2<<<ogrid, 256, 0, nullptr>>>(d_cv, d_ci, d_kb, d_fout_ids,
                                                d_fout_vals);
    CK(hipEventRecord(e1, 0));
    CK(hipEventSynchronize(e1));
    CK(hipEventElapsedTime(&ms, e0, e1));
    fused += (double)ms * 1e3;
  }
  for (int i = 0; i < iters; i++) {
    CK(hipEventRecord(e0, 0));
    k_tk_init<<<rows, 32, 0, nullptr>>>(d_tkc, k);
    CK(hipMemsetAsync(d_tkh, 0, (size_t)rows * 4096 * 4, 0));
    k_tk_hist<0><<<hgrid, 256, 0, nullptr>>>(d_x, n, n, d_tkc, d_tkh);
    k_tk_scan<0><<<dim3(1, rows), 256, 0, nullptr>>>(d_tkh, d_tkc, d_tkn);
    CK(hipMemsetAsync(d_tkh, 0, (size_t)rows * 4096 * 4, 0));
    k_tk_hist<1><<<hgrid, 256, 0, nullptr>>>(d_x, n, n, d_tkc, d_tkh);
    k_tk_scan<1><<<dim3(1, rows), 256, 0, nullptr>>>(d_tkh, d_tkc, d_tkn);
    k_tk_collect<<<hgrid, 256, 0, nullptr>>>(d_x, n, n, d_tkc, d_tkii, d_tkv,
                                             d_tkn, tcap);
    CK(hipEventRecord(e1, 0));
    CK(hipEventSynchronize(e1));
    CK(hipEventElapsedTime(&ms, e0, e1));
    radix += (double)ms * 1e3;
  }
  printf("  k=%2d rows=%d:  fused=%7.1f us/call  radix2pass=%7.1f us/call  "
         "speedup=%5.1fx\n",
         k, rows, fused / (double)iters, radix / (double)iters,
         fused > 0.0 ? radix / fused : 0.0);

  CK(hipEventDestroy(e0));
  CK(hipEventDestroy(e1));
  CK(hipFree(d_x));
  CK(hipFree(d_kb));
  CK(hipFree(d_cv));
  CK(hipFree(d_ci));
  CK(hipFree(d_fout_ids));
  CK(hipFree(d_fout_vals));
  CK(hipFree(d_tkc));
  CK(hipFree(d_tkh));
  CK(hipFree(d_tkn));
  CK(hipFree(d_tkii));
  CK(hipFree(d_tkv));
}

int main() {
  const int n_full = 248320;  // production full-vocab (dv_ids == nullptr)
  const int n_sam = 72253;    // production sampled-draft subtable size
  const int n_max = 262144;   // 64 * 4096 = one full stage-1 slot per block
  std::mt19937 rng(0x57495150u);
  std::normal_distribution<float> nd(0.0f, 3.0f);

  printf("!= full-vocab (dv_ids=nullptr), n=%d\n", n_full);
  for (int k : {1, 20, 50, 64}) {
    std::vector<float> x((size_t)n_full);
    for (auto& v : x) v = nd(rng);
    x[(size_t)0] = 70.0f;                       // earliest winner
    for (int i = 0; i < 3000; i++) x[(size_t)i] = 30.0f;  // massive tie block
    x[(size_t)(n_full - 1)] = 71.0f;            // last element wins rank 0
    const bool ok = run_one(x, nullptr, k);
    printf(ok ? "  ok: k=%d\n" : "  FAIL: k=%d\n", k);
    if (!ok) bad("full-vocab");
  }

  printf("!= sampled-draft subtable (ascending dv_ids), n=%d\n", n_sam);
  std::vector<int> map((size_t)n_sam);
  for (size_t i = 0; i < map.size(); i++) map[i] = (int)(500000 + i);
  for (int k : {1, 20, 64}) {
    std::vector<float> x((size_t)n_sam);
    for (auto& v : x) v = nd(rng);
    x[(size_t)100] = 50.0f;
    for (int i = 0; i < 400; i++) x[(size_t)i] = 20.0f;
    for (int i = 0; i < 200; i++) x[(size_t)(n_sam - 1 - i)] = 33.0f;
    const bool ok = run_one(x, &map, k);
    printf(ok ? "  ok: k=%d\n" : "  FAIL: k=%d\n", k);
    if (!ok) bad("sampled-draft subtable");
  }

  printf("!= boundary n=%d (one full 4096-element stage-1 slot/block)\n", n_max);
  for (int k : {1, 40, 64}) {
    std::vector<float> x((size_t)n_max);
    for (auto& v : x) v = nd(rng);
    for (int i = 0; i < 2500; i++) x[(size_t)i] = 12.0f;  // block-0 cluster
    for (int i = 0; i < 300; i++) x[(size_t)(n_max - 1 - i)] = -0.0f;
    for (int i = n_max - 4000; i < n_max - 3800; i++) x[(size_t)i] = -INFINITY;
    const bool ok = run_one(x, nullptr, k);
    printf(ok ? "  ok: k=%d\n" : "  FAIL: k=%d\n", k);
    if (!ok) bad("boundary");
  }

  printf("!= adversarial ties (equal floats, -0.0f/+0.0f, -inf, negatives)\n");
  {
    const int n = 65536;
    std::vector<float> x((size_t)n);
    for (int i = 0; i < n; i++) x[(size_t)i] = -(float)(i % 37) - 0.25f;
    for (int i = 0; i < 5000; i++) x[(size_t)i] = -0.0f;  // IEEE == +0.0f
    for (int i = 5000; i < 9000; i++) x[(size_t)i] = 0.0f;
    for (int i = 0; i < 600; i++) x[(size_t)(n - 1 - i)] = -INFINITY;
    const bool ok = run_one(x, nullptr, 16);
    printf(ok ? "  ok: mixed -0.0f/+0.0f/-inf ties\n"
              : "  FAIL: mixed -0.0f/+0.0f/-inf ties\n");
    if (!ok) bad("adversarial ties");
  }
  {
    const int n = 65536;
    std::vector<float> x((size_t)n, 1.0f);  // every element exactly equal
    const bool ok = run_one(x, nullptr, 8);
    printf(ok ? "  ok: all-equal row picks smallest ids\n"
              : "  FAIL: all-equal row picks smallest ids\n");
    if (!ok) bad("all-equal");
  }
  {
    const int n = 65536;
    std::vector<float> x((size_t)n);
    for (int i = 0; i < n; i++)
      x[(size_t)i] = (float)((int)((i * 2654435761u) % 10000u) - 5000);
    for (int i = 0; i < 63; i++) x[(size_t)(63 - i)] = 5000.0f;  // top in slot 0
    const bool ok = run_one(x, nullptr, 64);
    printf(ok ? "  ok: winners clustered inside one 4096 block\n"
              : "  FAIL: winners clustered inside one 4096 block\n");
    if (!ok) bad("clustered winners");
  }

  printf("!= no-op guards\n");
  test_noop(72253);

  printf("!= pinned-host direct write\n");
  test_pinned(248320, 20);

  printf("!= multi-row fused verify top-k (k_sms_topk_b_s1/s2), n=%d stride=%d\n",
         n_full, n_full);
  for (int rows : {2, 5, 9}) {
    for (int k : {1, 20, 64}) {
      std::vector<float> x((size_t)rows * n_full);
      std::mt19937 rng((unsigned)(0xB8D2u + (unsigned)rows * 131u + (unsigned)k * 7u));
      std::normal_distribution<float> mnd(0.0f, 3.0f);
      for (int r = 0; r < rows; r++) {
        float* row = x.data() + (size_t)r * n_full;
        for (int i = 0; i < n_full; i++) row[i] = mnd(rng);
        if (r == 0) {
          for (int i = 0; i < 3000; i++) row[i] = 30.0f;     // massive tie block
          row[n_full - 1] = 71.0f;                           // last wins rank 0
        } else if (r == 1) {
          for (int i = 0; i < 63; i++) row[63 - i] = 5000.0f;  // slot-0 cluster
          for (int i = n_full - 600; i < n_full; i++) row[i] = -INFINITY;
        } else if (r == rows - 1 && rows >= 5) {
          for (int i = 0; i < 5000; i++) row[i] = -0.0f;     // IEEE tie mix
          for (int i = 5000; i < 9000; i++) row[i] = 0.0f;
        } else {
          for (int i = 0; i < 1500; i++)
            row[(size_t)(n_full - 1 - i)] = 44.0f;           // clustered block
        }
      }
      const bool ok = run_multi(x, n_full, n_full, rows, k);
      printf(ok ? "  ok: rows=%d k=%d\n" : "  FAIL: rows=%d k=%d\n", rows, k);
      if (!ok) bad("multi-row fused verify");
    }
  }
  printf("!= multi-row no-op guards\n");
  for (int rows : {2, 5, 9}) test_multi_noop(rows, n_sam);

  printf("!= 10-bit bin boundary (240-tie bitonic path vs 300-tie fallback)\n");
  {
    const int n = 65536;
    const int rows = 2;
    const int k = 20;
    std::vector<float> x((size_t)rows * (size_t)n);
    std::mt19937 rng(0x7B1A0D11u);
    std::normal_distribution<float> mnd(0.0f, 1.0f);
    for (int r = 0; r < rows; r++) {
      float* row = x.data() + (size_t)r * n;
      for (int i = 0; i < n; i++) row[i] = mnd(rng);
      const int ties = r == 0 ? 240 : 300;  // 240 <= 256 normal, 300 > 256
                                            // adversarial fallback
      for (int i = 0; i < ties; i++) row[i] = r == 0 ? 5000.0f : 7000.0f;
    }
    const bool ok = run_multi(x, n, n, rows, k);
    printf(ok ? "  ok: 240-tie normal + 300-tie fallback (n=%d, k=%d)\n"
              : "  FAIL: 240-tie + 300-tie boundary (n=%d, k=%d)\n", n, k);
    if (!ok) bad("10-bit bin boundary");
  }

  printf("!= microbenchmark n=%d (200 iterations, hipEventElapsedTime)\n",
         n_full);
  for (int rows : {5, 9})
    for (int k : {1, 20, 64}) bench_topk(n_full, rows, k, 200);

  if (fails) {
    printf("FAIL (%d failures)\n", fails);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
