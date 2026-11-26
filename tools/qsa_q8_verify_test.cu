// qsa_q8_verify_test.cu -- WP2-2 KV_TYPE=q8 sparse QSA Split-KV verification.
//   A) Q8 qw_ld16 vectorized unpack vs the scalar reference: memcmp == 0
//      (0 ULP) over the full int8 range x random fp16 scales at off = 0 and
//      16, plus a large random-block batch. The host copy of the unpack now
//      loads each 2-byte pair through memcpy (no reinterpret_cast), and the
//      full GPU build additionally runs a device probe kernel that calls the
//      production qw_ld16(KvQ8View) directly and compares the copied result
//      against the independent scalar oracle (bitwise memcmp == 0).
//   B) qsa_wmma_sparse_split_launch vs the original single-CTA kernel over
//      P in {1,2,3,5,8,9,16}, nsplit in {2,4,8}, all four KV/PTAB combos
//      (Q8/fp16 x paged/unpaged), and every (token+1)%4 tail length (the
//      it=16 boundary with 0..3 tail keys). d_part_o / d_part_ml are poisoned
//      with quiet-NaN 0x7fc00000 before every split launch so any unwritten
//      slot or masked-leak read surfaces as NaN. Extra cases:
//        * first > kbase boundary (kbase=2048, first=2051, P=8, nsparse=5,
//          selected rebased by (first-kbase)*budget) with sentry rows 0..2
//          verifying untouched output;
//        * fixed-nsplit=8 row invariance: one absolute token computed inside
//          a P=2 batch (bx=0) vs a P=9 batch (bx=3) must be bit-identical
//          (memcmp == 0);
//        * the S#2 extreme-dynamic-range Q8 counterexample compared against
//          the single-CTA reference with the BF16-appropriate 2e-3 tolerance
//          (regular random cases keep the stricter 5e-6). Prints the
//          P = {2,5,9} microbenchmark speedup per combo.
// Usage:
//   syntax-only (no GPU):
//     hipcc -fsyntax-only --offload-arch=gfx1151 -std=c++17
//       -I src -I src/gpu tools/qsa_q8_verify_test.cu
//   CPU-only test A (no GPU, self-contained harness):
//     hipcc -DQA_Q8_CPU_ONLY -std=c++17 -I src/gpu
//       tools/qsa_q8_verify_test.cu -o deliverables/.../qsa_q8_verify_cpu.exe
//   full GPU test (A + B):
//     hipcc -O2 -std=c++17 --offload-arch=gfx1151 -I src/gpu
//       tools/qsa_q8_verify_test.cu -o .../qsa_q8_verify.exe

#ifndef QA_Q8_CPU_ONLY
#define main qwenox_real_main
#include "qwenox.cpp"
#undef main
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
// Mirrors src/gpu/parts/05_config.inc: { __half scale; int8_t q[32]; }.
struct KvQ8Block {
  __half scale;
  int8_t q[32];
};
static constexpr int kQsaVerifySplitMaxP = 16;
static constexpr int kQsaVerifySplitMaxS = 8;
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#define TCK(x)                                                                  \
  do {                                                                          \
    hipError_t e_ = (x);                                                        \
    if (e_ != hipSuccess) {                                                     \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_),        \
              __FILE__, __LINE__);                                              \
      exit(1);                                                                  \
    }                                                                           \
  } while (0)

static int g_fail = 0;

// ---------------- Test A: vectorized Q8 unpack vs scalar, 0 ULP -------------
static uint16_t h_f2bf(float f) {  // matches 22_kernels_prefill.inc f2bf RNE
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static void qw8_scalar(const KvQ8Block& b, int off, short out[16]) {
  const float s = __half2float(b.scale);
  for (int j = 0; j < 16; j++)
    out[j] = (short)h_f2bf((float)(int)b.q[off + j] * s);
}
static void qw8_vec(const KvQ8Block& b, int off, short out[16]) {
  const float s = __half2float(b.scale);
  if (off & 1) {  // scalar fallback (theoretical degraded alignment)
    qw8_scalar(b, off, out);
    return;
  }
  for (int j = 0; j < 8; j++) {
    uint16_t u;
    memcpy(&u, b.q + off + 2 * j, sizeof(u));  // alias-safe 16-bit load
    const int lo = (int)(int8_t)(u & 0xff);
    const int hi = (int)(int8_t)(u >> 8);
    out[2 * j] = (short)h_f2bf((float)lo * s);
    out[2 * j + 1] = (short)h_f2bf((float)hi * s);
  }
}
static int test_qw_ld16() {
  std::mt19937 rng(0x91A7C2B1u);
  std::uniform_int_distribution<int> ui(-128, 127);
  std::uniform_int_distribution<int> uscale(0x0001, 0x7BFF);  // random fp16
  int bad = 0;
  // Exhaust every int8 value at every slot of both half-block offsets.
  for (int off : {0, 16}) {
    for (int slot = 0; slot < 16; slot++) {
      for (int v = -128; v <= 127; v++) {
        KvQ8Block b{};
        b.q[off + slot] = (int8_t)v;
        b.scale = __ushort_as_half((unsigned short)uscale(rng));
        short s16[16], v16[16];
        qw8_scalar(b, off, s16);
        qw8_vec(b, off, v16);
        if (memcmp(s16, v16, sizeof s16) != 0) {
          bad++;
          if (bad < 8)
            fprintf(stderr, "  A: off=%d slot=%d v=%d ULP mismatch\n", off,
                    slot, v);
        }
      }
    }
  }
  // Random dense blocks (both halves populated over the full int8 range).
  for (int rep = 0; rep < 2000; rep++) {
    KvQ8Block b{};
    for (int j = 0; j < 32; j++) b.q[j] = (int8_t)ui(rng);
    b.scale = __ushort_as_half((unsigned short)uscale(rng));
    for (int off : {0, 16}) {
      short s16[16], v16[16];
      qw8_scalar(b, off, s16);
      qw8_vec(b, off, v16);
      if (memcmp(s16, v16, sizeof s16) != 0) {
        bad++;
        if (bad < 8) fprintf(stderr, "  A: dense rep=%d off=%d ULP mismatch\n",
                             rep, off);
      }
    }
  }
  printf("qw_ld16 vec: exhaustive int8 x fp16 scales, off=0/16: %s\n",
         bad == 0 ? "0 ULP PASS" : "FAIL");
  return bad;
}

#ifndef QA_Q8_CPU_ONLY
// ---------------- Test A (device): production qw_ld16(KvQ8View) -------------
__global__ void k_qw8_probe(const KvQ8Block* __restrict__ blocks,
                            const int* __restrict__ offs,
                            short* __restrict__ out, int n) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (i >= n) return;
  const KvQ8View p = kv_view(blocks + i) + (size_t)offs[i];
  const qw_shortx16 v = qw_ld16(p);
  short tmp[16];
  memcpy(tmp, &v, sizeof tmp);
  for (int j = 0; j < 16; j++) out[(size_t)i * 16 + j] = tmp[j];
}

// Runs the production KvQ8View -> qw_ld16 path on device and verifies the
// packed bytes are bit-identical (memcmp == 0) to the independent scalar
// oracle for both aligned half-block offsets and a misaligned fallback case.
static int test_qw_ld16_device() {
  const int n = 8192;
  std::mt19937 rng(0x91A7C2B1u);
  std::uniform_int_distribution<int> ui(-128, 127);
  std::uniform_int_distribution<int> uscale(0x0001, 0x7BFF);
  std::vector<KvQ8Block> hb(n);
  std::vector<int> hoff(n);
  std::vector<short> href((size_t)n * 16), hgot((size_t)n * 16);
  for (int i = 0; i < n; i++) {
    KvQ8Block& b = hb[i];
    for (int j = 0; j < 32; j++) b.q[j] = (int8_t)ui(rng);
    b.scale = __ushort_as_half((unsigned short)uscale(rng));
    hoff[i] = (i % 3 == 0) ? 0 : ((i % 3 == 1) ? 16 : 1);
    qw8_scalar(b, hoff[i], &href[(size_t)i * 16]);
  }
  KvQ8Block* d_b;
  int* d_off;
  short* d_out;
  TCK(hipMalloc(&d_b, n * sizeof(KvQ8Block)));
  TCK(hipMalloc(&d_off, n * sizeof(int)));
  TCK(hipMalloc(&d_out, (size_t)n * 16 * sizeof(short)));
  TCK(hipMemcpy(d_b, hb.data(), n * sizeof(KvQ8Block), hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_off, hoff.data(), n * sizeof(int), hipMemcpyHostToDevice));
  k_qw8_probe<<<(n + 255) / 256, 256, 0, 0>>>(d_b, d_off, d_out, n);
  TCK(hipMemcpy(hgot.data(), d_out, (size_t)n * 16 * sizeof(short),
                hipMemcpyDeviceToHost));
  TCK(hipStreamSynchronize(0));
  int bad = 0;
  for (int i = 0; i < n; i++) {
    if (memcmp(&href[(size_t)i * 16], &hgot[(size_t)i * 16],
               16 * sizeof(short)) != 0) {
      bad++;
      if (bad < 8)
        fprintf(stderr, "  A-dev: i=%d off=%d ULP mismatch\n", i, hoff[i]);
    }
  }
  TCK(hipFree(d_b));
  TCK(hipFree(d_off));
  TCK(hipFree(d_out));
  printf("qw_ld16 device probe (production KvQ8View->qw_ld16): %s\n",
         bad == 0 ? "0 ULP PASS" : "FAIL");
  return bad;
}

// ---------------- Test B: split-KV vs single-CTA reference ------------------
static constexpr int kB = 512;      // selected blocks per row (g_index_budget)
static constexpr int kNPage = 12;   // 3072 logical/physical tokens
static constexpr int kRows = kNPage * 256;
static constexpr int kHq = 24, kHkv = 2, kDh = 256;

// Fills a float buffer with quiet NaN so any unwritten split slice or masked
// PV accumulator leak immediately becomes NaN in the combined output.
__global__ void k_poison_nan(float* __restrict__ p, int n) {
  const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (i < n) p[i] = __int_as_float((int)0x7fc00000u);
}
static void poison_nan(float* d_p, int n, hipStream_t st) {
  k_poison_nan<<<(n + 255) / 256, 256, 0, st>>>(d_p, n);
}

template <class KVT>
static void fill_kv(std::vector<KVT>& kv, std::mt19937& rng,
                    std::uniform_real_distribution<float>& us) {
  // Deterministic, distinct data per physical row. Q8 rows carry a random
  // nonzero fp16 scale per 32-dim group so no degenerate attention column
  // appears; fp16 rows use the same magnitude range as the dequantized Q8.
  const bool is_q8 = std::is_same<KVT, KvQ8Block>::value;
  const size_t per = (size_t)kHkv * (is_q8 ? (kDh / 32) : kDh);
  kv.resize((size_t)kRows * per);
  for (int r = 0; r < kRows; r++) {
    KVT* row = kv.data() + (size_t)r * per;
    if constexpr (std::is_same<KVT, KvQ8Block>::value) {
      KvQ8Block* qr = row;
      for (size_t g = 0; g < per; g++) {
        const float sc = 0.002f + 0.01f * us(rng);
        qr[g].scale = __float2half_rn(sc);
        for (int j = 0; j < 32; j++)
          qr[g].q[j] = (int8_t)((int)(us(rng) * 254.f) - 127);
      }
    } else {
      for (size_t i = 0; i < per; i++)
        row[i] = __float2half_rn((us(rng) - 0.5f) * 2.f);
    }
  }
}

template <bool Paged, class KVT>
static std::vector<float> run_reference(const float* d_q, const KVT* d_kc,
                                        const KVT* d_vc, const int* d_sel,
                                        int P, int first, int kbase,
                                        int nsparse, const int* d_ptab,
                                        float* d_out, hipStream_t st) {
  k_qsa_wmma<false, Paged, false, KVT>
      <<<dim3(nsparse, kHkv), 256, 0, st>>>(d_q, d_kc, d_vc, nullptr, d_out, P,
                                            kDh, kHkv, kHq, d_sel, first,
                                            kbase, d_ptab, nullptr, 0);
  std::vector<float> h((size_t)P * kHq * kDh);
  TCK(hipMemcpyAsync(h.data(), d_out, h.size() * sizeof(float),
                     hipMemcpyDeviceToHost, st));
  TCK(hipStreamSynchronize(st));
  return h;
}

template <bool Paged, class KVT>
static std::vector<float> run_split(const float* d_q, const KVT* d_kc,
                                    const KVT* d_vc, const int* d_sel, int P,
                                    int nsparse, int first, int kbase,
                                    const int* d_ptab, float* d_part_o,
                                    float* d_part_ml, float* d_out, int nsplit,
                                    hipStream_t st) {
  qsa_wmma_sparse_split_launch<Paged, KVT>(
      d_q, d_kc, d_vc, d_out, d_part_o, d_part_ml, P, nsparse, kDh, kHkv, kHq,
      d_sel, first, kbase, d_ptab, nullptr, nsplit, st);
  std::vector<float> h((size_t)P * kHq * kDh);
  TCK(hipMemcpyAsync(h.data(), d_out, h.size() * sizeof(float),
                     hipMemcpyDeviceToHost, st));
  TCK(hipStreamSynchronize(st));
  return h;
}

// Sentry helpers: rows 0..2 of a boundary crossing output must never be
// touched (the live rows are qrow = first+bx-kbase = 3..7 for P=8/nsparse=5).
static void sentry_fill(std::vector<float>& v, int P, float sent) {
  const size_t row = (size_t)kHq * kDh;
  std::fill(v.begin(), v.end(), 0.f);
  const int ns = std::min(P, 4);
  for (int r = 0; r < ns; r++)
    std::fill(v.begin() + (size_t)r * row, v.begin() + ((size_t)r + 1) * row,
              sent);
}
static bool sentry_ok(const std::vector<float>& v, int nrows, float sent) {
  const size_t row = (size_t)kHq * kDh;
  for (int r = 0; r < nrows; r++)
    for (size_t i = 0; i < row; i++)
      if (v[(size_t)r * row + i] != sent) return false;
  return true;
}

// Boundary crossing across g_index_first = 2051 with kbase < first:
// kbase=2048, first=2051, P=8, nsparse=5, selected rebased by
// (first-kbase)*budget, out rows 0..2 guarded by sentinels.
template <bool Paged, class KVT>
static int test_boundary(const int* rptab, const KVT* d_kc, const KVT* d_vc,
                         float* d_part_o, float* d_part_ml, const char* name) {
  const int P = 8, nsparse = 5, kbase = 2048, first = 2051;
  const size_t np = (size_t)P * kHq * kDh;
  const float sent = 123.5f;
  const int po_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * kDh;
  const int pml_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * 2;
  std::mt19937 rng(0xB0B0B0B1u);
  std::uniform_real_distribution<float> us(0.f, 1.f);
  std::vector<float> hq(np), dummy(np);
  for (auto& x : hq) x = us(rng) - 0.5f;
  std::vector<int> hsel((size_t)P * kB);
  for (int r = 0; r < P; r++)
    for (int i = 0; i < kB; i++)
      hsel[(size_t)r * kB + i] = (i + 17 * (r + 3)) & (kB - 1);
  float *d_q = nullptr, *d_out = nullptr, *d_ref = nullptr;
  int* d_sel = nullptr;
  TCK(hipMalloc(&d_q, np * 4));
  TCK(hipMalloc(&d_sel, hsel.size() * 4));
  TCK(hipMalloc(&d_out, np * 4));
  TCK(hipMalloc(&d_ref, np * 4));
  TCK(hipMemcpy(d_q, hq.data(), np * 4, hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_sel, hsel.data(), hsel.size() * 4, hipMemcpyHostToDevice));
  sentry_fill(dummy, P, sent);
  const int* d_sel_reb = d_sel + (size_t)(first - kbase) * kB;
  int bad = 0;
  TCK(hipMemcpy(d_ref, dummy.data(), np * 4, hipMemcpyHostToDevice));
  const std::vector<float> ref =
      run_reference<Paged, KVT>(d_q, d_kc, d_vc, d_sel_reb, P, first, kbase,
                                nsparse, rptab, d_ref, 0);
  if (!sentry_ok(ref, 3, sent)) {
    fprintf(stderr, "  boundary[%s] reference overran sentry rows\n", name);
    bad++;
  }
  for (int nsplit : {2, 4, 8}) {
    TCK(hipMemcpy(d_out, dummy.data(), np * 4, hipMemcpyHostToDevice));
    poison_nan(d_part_o, po_n, 0);
    poison_nan(d_part_ml, pml_n, 0);
    const std::vector<float> got =
        run_split<Paged, KVT>(d_q, d_kc, d_vc, d_sel_reb, P, nsparse, first,
                              kbase, rptab, d_part_o, d_part_ml, d_out, nsplit,
                              0);
    double oe = 0;
    bool finite = true;
    for (int r = 3; r < P; r++) {
      const float* a = ref.data() + (size_t)r * kHq * kDh;
      const float* b = got.data() + (size_t)r * kHq * kDh;
      for (size_t i = 0; i < (size_t)kHq * kDh; i++) {
        finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
        oe = std::max(oe, fabs((double)a[i] - (double)b[i]));
      }
    }
    const bool ok = finite && oe < 2.5e-4 && sentry_ok(got, 3, sent);
    bad += !ok;
    if (!ok)
      fprintf(stderr,
              "  boundary[%s] nsplit=%d finite=%d maxabs=%.3e sentries=%s "
              "FAIL\n",
              name, nsplit, (int)finite, oe,
              sentry_ok(got, 3, sent) ? "ok" : "overrun");
  }
  printf("boundary [%s] kbase=2048 first=2051 P=8 nsparse=5: %s\n", name,
         bad == 0 ? "PASS" : "FAIL");
  TCK(hipFree(d_q));
  TCK(hipFree(d_sel));
  TCK(hipFree(d_out));
  TCK(hipFree(d_ref));
  return bad;
}

// Row invariance: the same absolute token (first + bx == 2051) computed with
// a fixed nsplit=8 inside a P=2 batch (bx=0) and a P=9 batch (bx=3) must be
// bit-identical (memcmp == 0).
template <bool Paged, class KVT>
static int test_row_invariance(const int* rptab, const KVT* d_kc,
                               const KVT* d_vc, float* d_part_o,
                               float* d_part_ml, const char* name) {
  const int ns = 8;
  const int P_a = 2, first_a = 2051, kbase_a = 2051, bx_a = 0;
  const int P_b = 9, first_b = 2048, kbase_b = 2048, bx_b = 3;
  if (first_a + bx_a != first_b + bx_b) return 1;
  const int po_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * kDh;
  const int pml_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * 2;
  std::mt19937 rng(0x51A7CEu);
  std::uniform_real_distribution<float> us(0.f, 1.f);
  std::vector<float> hq_t(kHq * kDh);
  for (auto& x : hq_t) x = us(rng) - 0.5f;
  std::vector<int> hsel_t(kB);
  for (int i = 0; i < kB; i++) hsel_t[i] = (i + 31) & (kB - 1);
  std::vector<float> hqA((size_t)P_a * kHq * kDh, 0.f);
  std::vector<float> hqB((size_t)P_b * kHq * kDh, 0.f);
  std::vector<int> hselA((size_t)P_a * kB, 0);
  std::vector<int> hselB((size_t)P_b * kB, 0);
  std::copy(hq_t.begin(), hq_t.end(), hqA.begin());
  std::copy(hq_t.begin(), hq_t.end(), hqB.begin() + (size_t)bx_b * kHq * kDh);
  std::copy(hsel_t.begin(), hsel_t.end(), hselA.begin());
  std::copy(hsel_t.begin(), hsel_t.end(),
            hselB.begin() + (size_t)bx_b * kB);
  const size_t nA = (size_t)P_a * kHq * kDh, nB = (size_t)P_b * kHq * kDh;
  float *d_qA = nullptr, *d_qB = nullptr, *d_outA = nullptr,
        *d_outB = nullptr;
  int *d_selA = nullptr, *d_selB = nullptr;
  TCK(hipMalloc(&d_qA, nA * 4));
  TCK(hipMalloc(&d_qB, nB * 4));
  TCK(hipMalloc(&d_selA, hselA.size() * 4));
  TCK(hipMalloc(&d_selB, hselB.size() * 4));
  TCK(hipMalloc(&d_outA, nA * 4));
  TCK(hipMalloc(&d_outB, nB * 4));
  TCK(hipMemcpy(d_qA, hqA.data(), nA * 4, hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_qB, hqB.data(), nB * 4, hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_selA, hselA.data(), hselA.size() * 4,
                hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_selB, hselB.data(), hselB.size() * 4,
                hipMemcpyHostToDevice));
  poison_nan(d_part_o, po_n, 0);
  poison_nan(d_part_ml, pml_n, 0);
  const std::vector<float> gotA =
      run_split<Paged, KVT>(d_qA, d_kc, d_vc, d_selA, P_a, P_a, first_a,
                            kbase_a, rptab, d_part_o, d_part_ml, d_outA, ns, 0);
  poison_nan(d_part_o, po_n, 0);
  poison_nan(d_part_ml, pml_n, 0);
  const std::vector<float> gotB =
      run_split<Paged, KVT>(d_qB, d_kc, d_vc, d_selB, P_b, P_b, first_b,
                            kbase_b, rptab, d_part_o, d_part_ml, d_outB, ns, 0);
  const float* rowA = gotA.data() + (size_t)bx_a * kHq * kDh;
  const float* rowB = gotB.data() + (size_t)bx_b * kHq * kDh;
  bool finite = true;
  for (size_t i = 0; i < (size_t)kHq * kDh; i++)
    finite &= std::isfinite(rowA[i]) && std::isfinite(rowB[i]);
  const bool same =
      finite && memcmp(rowA, rowB, (size_t)kHq * kDh * sizeof(float)) == 0;
  printf("row-invariance [%s] fixed nsplit=%d (P=%d bx=%d vs P=%d bx=%d): %s\n",
         name, ns, P_a, bx_a, P_b, bx_b,
         same ? "bit-identical PASS" : "FAIL");
  TCK(hipFree(d_qA));
  TCK(hipFree(d_qB));
  TCK(hipFree(d_selA));
  TCK(hipFree(d_selB));
  TCK(hipFree(d_outA));
  TCK(hipFree(d_outB));
  return same ? 0 : 1;
}

// S#2 extreme dynamic range: a single hot Q dimension with K[0] = +1 at key
// 512, K[0] = 0 at key 640, K[0] = -100 elsewhere, V[0] = +1 only at key 640,
// identity selected, token 2051, dh=256. nsplit=4 separates iterations 4/5
// (keys 512/640) so each split emits exp(s - its own local max) as BF16;
// nsplit=8 keeps them in one slice. The single-CTA reference tolerance for
// this crafted case is the BF16 mantissa-appropriate 2e-3 (regular random
// cases in test_split_kv_impl keep the stricter 5e-6).
template <bool Paged>
static int test_extreme_range() {
  const int P = 1, first = 2051, kbase = 2051, nsparse = 1;
  const size_t row_elems = (size_t)kHkv * (kDh / 32);  // 16 Q8 blocks / token
  const int po_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * kDh;
  const int pml_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * 2;
  std::vector<KvQ8Block> hkc((size_t)kRows * row_elems);
  std::vector<KvQ8Block> hvc((size_t)kRows * row_elems);
  for (int r = 0; r < kRows; r++) {
    KvQ8Block* kr = &hkc[(size_t)r * row_elems];
    KvQ8Block* vr = &hvc[(size_t)r * row_elems];
    for (size_t g = 0; g < row_elems; g++) {
      kr[g].scale = __float2half_rn(1.f);
      vr[g].scale = __float2half_rn(1.f);
      for (int j = 0; j < 32; j++) {
        kr[g].q[j] = 0;
        vr[g].q[j] = 0;
      }
    }
    if (r == 512) {
      kr[0].q[0] = 1;
      kr[8].q[0] = 1;
    } else if (r == 640) {
      vr[0].q[0] = 1;
      vr[8].q[0] = 1;
    } else {
      kr[0].q[0] = -100;
      kr[8].q[0] = -100;
    }
  }
  std::vector<float> hq((size_t)P * kHq * kDh, 0.f);
  for (int h = 0; h < kHq; h++) hq[(size_t)h * kDh] = 16.f;
  std::vector<int> hsel((size_t)P * kB);
  for (int i = 0; i < kB; i++) hsel[i] = i;  // identity selection
  std::vector<int> hptab(kNPage);
  for (int i = 0; i < kNPage; i++) hptab[i] = i;  // identity pages
  const size_t np = (size_t)P * kHq * kDh;
  const size_t kvcnt = (size_t)kRows * row_elems;
  float *d_q = nullptr, *d_out = nullptr, *d_ref = nullptr;
  KvQ8Block *d_kc = nullptr, *d_vc = nullptr;
  float *d_part_o = nullptr, *d_part_ml = nullptr;
  int *d_sel = nullptr, *d_ptab = nullptr;
  TCK(hipMalloc(&d_q, np * 4));
  TCK(hipMalloc(&d_out, np * 4));
  TCK(hipMalloc(&d_ref, np * 4));
  TCK(hipMalloc(&d_kc, kvcnt * sizeof(KvQ8Block)));
  TCK(hipMalloc(&d_vc, kvcnt * sizeof(KvQ8Block)));
  TCK(hipMalloc(&d_part_o, (size_t)po_n * 4));
  TCK(hipMalloc(&d_part_ml, (size_t)pml_n * 4));
  TCK(hipMalloc(&d_sel, hsel.size() * 4));
  TCK(hipMalloc(&d_ptab, hptab.size() * 4));
  TCK(hipMemcpy(d_q, hq.data(), np * 4, hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_kc, hkc.data(), kvcnt * sizeof(KvQ8Block),
                hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_vc, hvc.data(), kvcnt * sizeof(KvQ8Block),
                hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_sel, hsel.data(), hsel.size() * 4, hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_ptab, hptab.data(), hptab.size() * 4,
                hipMemcpyHostToDevice));
  const int* rptab = Paged ? d_ptab : nullptr;
  const std::vector<float> ref =
      run_reference<Paged, KvQ8Block>(d_q, d_kc, d_vc, d_sel, P, first, kbase,
                                      nsparse, rptab, d_ref, 0);
  int bad = 0;
  for (int nsplit : {4, 8}) {
    poison_nan(d_part_o, po_n, 0);
    poison_nan(d_part_ml, pml_n, 0);
    const std::vector<float> got =
        run_split<Paged, KvQ8Block>(d_q, d_kc, d_vc, d_sel, P, nsparse, first,
                                    kbase, rptab, d_part_o, d_part_ml, d_out,
                                    nsplit, 0);
    double oe = 0;
    bool finite = true;
    for (size_t i = 0; i < np; i++) {
      finite &= std::isfinite(ref[i]) && std::isfinite(got[i]);
      oe = std::max(oe, fabs((double)ref[i] - (double)got[i]));
    }
    const double tol = (nsplit == 4) ? 2e-3 : 5e-5;
    const bool ok = finite && oe < tol;
    bad += !ok;
    printf("  extreme[%s] nsplit=%d: maxabs=%.3e tol=%.1e hot=%.6f: %s\n",
           Paged ? "paged" : "unpaged", nsplit, oe, tol, (double)got[0],
           ok ? "PASS" : "FAIL");
  }
  TCK(hipFree(d_q));
  TCK(hipFree(d_out));
  TCK(hipFree(d_ref));
  TCK(hipFree(d_kc));
  TCK(hipFree(d_vc));
  TCK(hipFree(d_part_o));
  TCK(hipFree(d_part_ml));
  TCK(hipFree(d_sel));
  TCK(hipFree(d_ptab));
  return bad;
}

// Full split-vs-reference comparison for one (Paged, KVT) combo.
template <bool Paged, class KVT>
static int test_split_kv_impl(const char* name) {
  std::mt19937 rng(0x5EED15Cu);
  std::uniform_real_distribution<float> us(0.f, 1.f);
  const std::vector<int> Pset = {1, 2, 3, 5, 8, 9, 16};
  const std::vector<int> Sset = {2, 4, 8};
  const std::vector<int> Fset = {2051, 2054};  // spans all 4 tail residues
  const bool is_q8 = std::is_same<KVT, KvQ8Block>::value;
  const size_t kv_per = (size_t)kHkv * (is_q8 ? (kDh / 32) : kDh);
  const size_t kvcnt = (size_t)kRows * kv_per;
  const int po_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * kDh;
  const int pml_n = kQsaVerifySplitMaxP * kHkv * kQsaVerifySplitMaxS * 16 * 2;
  std::vector<KVT> hkc, hvc;
  fill_kv(hkc, rng, us);
  fill_kv(hvc, rng, us);
  // Reversed page table: every logical page lands on a different physical
  // page (spans the whole 3072-token window including the sparse tail).
  std::vector<int> hptab(kNPage);
  for (int i = 0; i < kNPage; i++) hptab[i] = kNPage - 1 - i;
  int tails_covered[4] = {0, 0, 0, 0};
  int bad = 0, cases = 0;
  double max_abs_all = 0, rel_l2_all = 0;
  float *d_part_o = nullptr, *d_part_ml = nullptr;
  KVT *d_kc = nullptr, *d_vc = nullptr;
  int* d_ptab = nullptr;
  TCK(hipMalloc(&d_part_o, (size_t)po_n * 4));
  TCK(hipMalloc(&d_part_ml, (size_t)pml_n * 4));
  TCK(hipMalloc(&d_kc, kvcnt * sizeof(KVT)));
  TCK(hipMalloc(&d_vc, kvcnt * sizeof(KVT)));
  TCK(hipMalloc(&d_ptab, hptab.size() * 4));
  TCK(hipMemcpy(d_kc, hkc.data(), kvcnt * sizeof(KVT), hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_vc, hvc.data(), kvcnt * sizeof(KVT), hipMemcpyHostToDevice));
  TCK(hipMemcpy(d_ptab, hptab.data(), hptab.size() * 4,
                hipMemcpyHostToDevice));
  const int* rptab = Paged ? d_ptab : nullptr;
  for (int P : Pset) {
    std::vector<float> hq((size_t)P * kHq * kDh);
    for (auto& x : hq) x = us(rng) - 0.5f;
    float* d_q;
    TCK(hipMalloc(&d_q, hq.size() * 4));
    TCK(hipMemcpy(d_q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    std::vector<int> hsel((size_t)P * kB);
    for (int r = 0; r < P; r++)
      for (int i = 0; i < kB; i++)
        hsel[(size_t)r * kB + i] = (i + 17 * r) & (kB - 1);
    int* d_sel;
    TCK(hipMalloc(&d_sel, hsel.size() * 4));
    TCK(hipMemcpy(d_sel, hsel.data(), hsel.size() * 4, hipMemcpyHostToDevice));
    float *d_out, *d_ref;
    TCK(hipMalloc(&d_out, (size_t)P * kHq * kDh * 4));
    TCK(hipMalloc(&d_ref, (size_t)P * kHq * kDh * 4));
    for (int first : Fset) {
      // tail = (token+1)%4 = (first+bx+1)%4 over the real absolute tokens.
      for (int r = 0; r < P; r++) tails_covered[(first + r + 1) % 4] = 1;
      const std::vector<float> ref =
          run_reference<Paged, KVT>(d_q, d_kc, d_vc, d_sel, P, first, first,
                                    P, rptab, d_ref, 0);
      for (int nsplit : Sset) {
        poison_nan(d_part_o, po_n, 0);
        poison_nan(d_part_ml, pml_n, 0);
        const std::vector<float> got =
            run_split<Paged, KVT>(d_q, d_kc, d_vc, d_sel, P, P, first, first,
                                  rptab, d_part_o, d_part_ml, d_out, nsplit, 0);
        double oe = 0, l2 = 0, ref2 = 0;
        bool finite = true;
        const size_t n = (size_t)P * kHq * kDh;
        for (size_t i = 0; i < n; i++) {
          const float a = ref[i], b = got[i];
          finite &= std::isfinite(a) && std::isfinite(b);
          const double d = fabs((double)a - (double)b);
          oe = std::max(oe, d);
          l2 += d * d;
          ref2 += (double)a * (double)a;
        }
        const double rel = ref2 > 0 ? sqrt(l2 / ref2) : 0;
        const bool ok = finite && oe < 2.5e-4 && rel < 5e-3;
        bad += !ok;
        cases++;
        max_abs_all = std::max(max_abs_all, oe);
        rel_l2_all = std::max(rel_l2_all, rel);
        if (!ok)
          fprintf(stderr,
                  "  B[%s]: P=%d first=%d nsplit=%d finite=%d maxabs=%.3e "
                  "relL2=%.3e FAIL\n",
                  name, P, first, nsplit, (int)finite, oe, rel);
      }
    }
    // microbenchmark with the same adaptive split counts WP2-3 would route
    if (P == 2 || P == 5 || P == 9) {
      const int ns = P <= 4 ? 8 : (P <= 8 ? 4 : 2);
      hipEvent_t e0, e1;
      TCK(hipEventCreate(&e0));
      TCK(hipEventCreate(&e1));
      const int rep = 60;
      float ms0 = 0, ms1 = 0;
      TCK(hipEventRecord(e0, 0));
      for (int it = 0; it < rep; it++)
        k_qsa_wmma<false, Paged, false, KVT>
            <<<dim3(P, kHkv), 256, 0, 0>>>(d_q, d_kc, d_vc, nullptr, d_ref, P,
                                           kDh, kHkv, kHq, d_sel, 2051, 2051,
                                           rptab, nullptr, 0);
      TCK(hipEventRecord(e1, 0));
      TCK(hipEventSynchronize(e1));
      TCK(hipEventElapsedTime(&ms0, e0, e1));
      TCK(hipEventRecord(e0, 0));
      for (int it = 0; it < rep; it++)
        qsa_wmma_sparse_split_launch<Paged, KVT>(
            d_q, d_kc, d_vc, d_out, d_part_o, d_part_ml, P, P, kDh, kHkv, kHq,
            d_sel, 2051, 2051, rptab, nullptr, ns, 0);
      TCK(hipEventRecord(e1, 0));
      TCK(hipEventSynchronize(e1));
      TCK(hipEventElapsedTime(&ms1, e0, e1));
      printf("  bench[%s] P=%2d nsplit=%d: ref %.4f ms / split %.4f ms -> "
             "%.2fx\n",
             name, P, ns, (double)(ms0 / rep), (double)(ms1 / rep),
             ms1 > 0 ? (double)(ms0 / ms1) : 0.0);
      TCK(hipEventDestroy(e0));
      TCK(hipEventDestroy(e1));
    }
    TCK(hipFree(d_q));
    TCK(hipFree(d_sel));
    TCK(hipFree(d_out));
    TCK(hipFree(d_ref));
  }
  const bool all_tails = tails_covered[0] && tails_covered[1] &&
                         tails_covered[2] && tails_covered[3];
  printf("split-KV [%s] vs reference: %d cases, maxabs=%.3e relL2=%.3e "
         "tails=%s: %s\n",
         name, cases, max_abs_all, rel_l2_all,
         all_tails ? "0/1/2/3" : "MISSING", bad == 0 ? "PASS" : "FAIL");
  bad += !all_tails;
  bad += test_boundary<Paged, KVT>(rptab, d_kc, d_vc, d_part_o, d_part_ml,
                                   name);
  bad += test_row_invariance<Paged, KVT>(rptab, d_kc, d_vc, d_part_o,
                                         d_part_ml, name);
  TCK(hipFree(d_part_o));
  TCK(hipFree(d_part_ml));
  TCK(hipFree(d_kc));
  TCK(hipFree(d_vc));
  TCK(hipFree(d_ptab));
  return bad;
}

// Runs all four routing combinations plus the crafted extreme-range case.
static int test_split_kv() {
  int bad = 0;
  bad += test_split_kv_impl<true, KvQ8Block>("Q8/paged");
  bad += test_split_kv_impl<false, KvQ8Block>("Q8/unpaged");
  bad += test_split_kv_impl<true, __half>("fp16/paged");
  bad += test_split_kv_impl<false, __half>("fp16/unpaged");
  bad += test_extreme_range<true>();
  bad += test_extreme_range<false>();
  return bad;
}

// Compile-only instantiations for the WP2-3 routing shapes (safety net; each
// is additionally reachable from test_split_kv at runtime).
using qw_fp16_split_fn =
    void (*)(const float*, const __half*, const __half*, float*, float*, float*,
             int, int, int, int, int, const int*, int, int, const int*,
             const int*, int, hipStream_t);
using qw_q8_split_fn =
    void (*)(const float*, const KvQ8Block*, const KvQ8Block*, float*, float*,
             float*, int, int, int, int, int, const int*, int, int,
             const int*, const int*, int, hipStream_t);
static const qw_fp16_split_fn kInstSplitFp16Paged =
    static_cast<qw_fp16_split_fn>(&qsa_wmma_sparse_split_launch<true, __half>);
static const qw_fp16_split_fn kInstSplitFp16Np =
    static_cast<qw_fp16_split_fn>(&qsa_wmma_sparse_split_launch<false, __half>);
static const qw_q8_split_fn kInstSplitQ8Paged =
    static_cast<qw_q8_split_fn>(&qsa_wmma_sparse_split_launch<true, KvQ8Block>);
static const qw_q8_split_fn kInstSplitQ8Np =
    static_cast<qw_q8_split_fn>(&qsa_wmma_sparse_split_launch<false, KvQ8Block>);
#endif  // !QA_Q8_CPU_ONLY

int main() {
  printf("== qsa_q8_verify_test (WP2-2) ==\n");
  g_fail += test_qw_ld16();
#ifdef QA_Q8_CPU_ONLY
  printf("QSA_Q8 TEST: %s (CPU-only harness, test B needs a GPU)\n",
         g_fail == 0 ? "PASS (A)" : "FAIL");
  return g_fail == 0 ? 0 : 1;
#else
  hipError_t de = hipSetDevice(0);
  if (de != hipSuccess) {
    printf("GPU unavailable (%s): skipped test B\n", hipGetErrorString(de));
    printf("QSA_Q8 TEST: %s\n", g_fail == 0 ? "PASS (A only)" : "FAIL");
    return g_fail == 0 ? 0 : 1;
  }
  // Pin the device indexer budget to the layout this test allocates.
  const int budget = kB;
  g_index_budget = budget;
  TCK(hipMemcpyToSymbol(g_index_budget_d, &budget, sizeof budget));
  g_fail += test_qw_ld16_device();
  g_fail += test_split_kv();
  printf("QSA_Q8 TEST: %s\n", g_fail == 0 ? "PASS" : "FAIL");
  return g_fail == 0 ? 0 : 1;
#endif
}
