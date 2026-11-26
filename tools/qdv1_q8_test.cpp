// qdv1_q8_test.cpp - Pure-CPU unit test for the WP3-3 q8g32 draft-vocab
// re-quantization (QWENOX_QDV1_DTYPE=q8) and the QWENOX_SPEC_MAX_GAMMA gate.
//
// The quantization math below is a verbatim host mirror of the q8 branch in
// src/gpu/parts/40_model.inc (setup_draft_vocab_list): per-32-col group scale
// sh = f32_to_f16_ieee_rne(mx / 127.0f), codes = lrint(w * inv) clamped to
// [-127, 127], with the exact same f32<->f16 helpers. Beyond the synthetic
// low-rank accuracy smoke test, it also asserts the strict IEEE fp16 oracle
// (subnormals, ties-to-even, saturating overflow), the 32x1/256 subnormal
// group regression, and the flat dual-plane [n*K int8][n*(K/32) fp16] byte
// layout as consumed by k_q8g32_gemv_lpr.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// --- exact copies of the engine host helpers --------------------------------
static uint16_t f32_to_f16_host(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int e = (int)((x >> 23) & 0xff) - 112;  // f16 域内的指数（127-15）
  uint32_t m = x & 0x7fffffu;
  if (e <= 0) return (uint16_t)sign;             // 次正规/零：截断
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);  // 上溢：inf
  m += 0x1000u + ((m >> 13) & 1u);               // RNE
  if (m & 0x800000u) { m = 0; e++; }
  return (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
}

// Strict IEEE-754 binary32 -> binary16 RNE (ties-to-even). Supports FP16
// subnormals (incl. carry into the smallest normal 0x0400), zero, normal RNE,
// and saturating overflow to inf. This is the helper the q8 branch uses for
// scale = mx/127; the legacy f32_to_f16_host() zeroes every subnormal scale.
static uint16_t f32_to_f16_ieee_rne(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
  const uint32_t absx = x & 0x7fffffffu;
  const uint32_t e32 = (absx >> 23) & 0xffu;
  const uint32_t m32 = absx & 0x7fffffu;

  if (e32 == 0xffu) {  // inf / nan
    return (uint16_t)(sign | 0x7c00u | (m32 ? 0x0200u : 0u));
  }
  if (absx == 0) return sign;

  // Normalize to a 24-bit significand s24 and a candidate fp16 exponent field
  // bf16; subnormal f32 inputs are shifted left until bit 23 is set.
  uint32_t s24;
  int bf16 = (int)e32 - 112;
  if (e32 != 0) {
    s24 = 0x800000u | m32;
  } else {
    unsigned sh0 = 0;
    uint32_t t = m32;
    while (!(t & 0x800000u)) { t <<= 1; sh0++; }
    s24 = t;
    bf16 = (int)(sh0 + 1) - 112;
  }

  if (bf16 <= 0) {  // |f| < 2^-14: fp16 subnormal/zero range, RNE to 2^-24
    const int sh_ = 14 - bf16;
    uint32_t q = 0;
    if (sh_ < 24) {
      const uint32_t half = 1u << (sh_ - 1);
      const uint32_t hi = s24 >> sh_;
      const uint32_t lo = s24 & ((1u << sh_) - 1u);
      q = hi;
      if (lo > half) q += 1u;
      else if (lo == half) q += (hi & 1u);  // ties-to-even
    } else if (sh_ == 24) {
      q = (s24 > 0x800000u) ? 1u : 0u;  // == half is the 0-vs-1 mid, even -> 0
    }
    if (q == 0) return sign;                        // underflow to +/-0
    if (q == 0x400u) return (uint16_t)(sign | 0x0400u);  // carry to smallest normal
    return (uint16_t)(sign | (uint16_t)q);          // subnormal: e16=0, s10=q
  }

  // Normal fp16: 13-bit tail RNE (ties-to-even) with binade carry and overflow.
  const uint32_t bias = 0x0fffu + ((s24 >> 13) & 1u);
  uint32_t r = (s24 + bias) >> 13;
  uint32_t s10 = r & 0x3ffu;
  int e16 = bf16;
  if (r == 0x800u) { e16 = bf16 + 1; s10 = 0; }
  if (e16 >= 31) return (uint16_t)(sign | 0x7c00u);  // saturate to inf
  return (uint16_t)(sign | ((uint32_t)e16 << 10) | s10);
}

static float f16_to_f32_host(uint16_t h) {
  const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
  uint32_t u;
  if (e == 0) {
    if (!m) {
      u = s;
    } else {  // subnormal
      int k = -1;
      uint32_t mm = m;
      do { k++; mm <<= 1; } while (!(mm & 1024));
      u = s | ((uint32_t)(127 - 15 - k) << 23) | ((mm & 1023) << 13);
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | (m << 13);
  } else {
    u = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// bf16 round-to-nearest-even -> f32 (the ht lm_head rows are stored as bf16).
static uint16_t f32_to_bf16(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t lsb = (x >> 16) & 1u;
  x += 0x7fffu + lsb;
  return (uint16_t)(x >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// --- q8g32 row quantization, mirroring 40_model.inc -------------------------
static void quantize_q8g32_row(const float* wrow, int K, int8_t* qrow,
                               uint16_t* srow) {
  const int gs = K / 32;
  for (int g = 0; g < gs; g++) {
    float mx = 0.f;
    for (int c = 0; c < 32; c++) mx = std::max(mx, std::fabs(wrow[g * 32 + c]));
    const uint16_t sh = f32_to_f16_ieee_rne(mx / 127.0f);
    const float sc = f16_to_f32_host(sh);
    const float inv = sc > 0.f ? 1.0f / sc : 0.0f;
    srow[g] = sh;
    for (int c = 0; c < 32; c++)
      qrow[g * 32 + c] = (int8_t)std::max(
          -127, std::min(127, (int)std::lrint(wrow[g * 32 + c] * inv)));
  }
}

// Simulate k_q8g32_gemv_lpr's per-group float32 accumulation for one row:
// within each 32-col group the dot is accumulated in float (same contiguous
// lane order as the kernel), then acc += __half2float(scale) * d in float.
static float sim_q8g32_gemv_lpr_row(const int8_t* qplane, const uint16_t* splane,
                                    int K, const float* x, int row) {
  const int gpr = K / 32;
  const int8_t* qr = qplane + (size_t)row * K;
  const uint16_t* sr = splane + (size_t)row * gpr;
  float acc = 0.0f;
  for (int g = 0; g < gpr; g++) {
    float d = 0.0f;
    for (int i = 0; i < 32; i++) d += (float)qr[g * 32 + i] * x[g * 32 + i];
    acc += f16_to_f32_host(sr[g]) * d;
  }
  return acc;
}

// Dequantized weight value (exactly how k_q8g32_gemv_lpr computes it).
static float q8g32_deq(int8_t q, uint16_t sh) { return (float)q * f16_to_f32_host(sh); }

static float dot(const std::vector<float>& w, const std::vector<float>& x) {
  double acc = 0.0;
  for (size_t i = 0; i < w.size(); i++) acc += (double)w[i] * (double)x[i];
  return (float)acc;
}

// --- QWENOX_SPEC_MAX_GAMMA parse (mirrors spec_max_gamma_cap()) -------------
static int parse_spec_max_gamma(const char* e) {
  if (!e || !*e) return 8;
  int v = std::atoi(e);
  return v >= 1 && v <= 8 ? v : 8;
}

}  // namespace

int main() {
  int failures = 0;
  const int K = 2560;       // rows x dims of the compact draft table
  const int N = 4096;       // selected vocab rows (sub-vocab) 
  const int nq = 64;        // query (hidden-state) vectors
  const int topk = 20;

  // Justify deterministic, realistic weights: low-rank structure (rows live in
  // a few principal directions, like real lm_head rows) plus independent noise.
  std::mt19937 rng(0x9e3779b9u ^ (uint32_t)K);
  std::normal_distribution<float> gauss(0.f, 1.f);
  const int rank = 16;
  std::vector<float> pc((size_t)rank * K);
  for (auto& v : pc) v = gauss(rng);
  std::vector<float> row_c((size_t)N * rank);
  for (auto& v : row_c) v = gauss(rng) * 1.2f;
  std::vector<std::vector<float>> w_ref(N, std::vector<float>((size_t)K));
  for (int r = 0; r < N; r++) {
    for (int d = 0; d < K; d++) {
      float v = 0.f;
      for (int j = 0; j < rank; j++) v += row_c[(size_t)r * rank + j] * pc[(size_t)j * K + d];
      w_ref[r][d] = v + gauss(rng) * 0.35f;
    }
  }
  // Store rows in bf16 (engine layout) and dequantize back to f32 references.
  std::vector<std::vector<float>> w_bf(N, std::vector<float>((size_t)K));
  std::vector<int8_t> codes((size_t)N * K);
  std::vector<uint16_t> scales((size_t)N * (K / 32));
  for (int r = 0; r < N; r++)
    for (int d = 0; d < K; d++)
      w_bf[r][d] = bf16_to_f32(f32_to_bf16(w_ref[r][d]));
  for (int r = 0; r < N; r++)
    quantize_q8g32_row(w_bf[r].data(), K, codes.data() + (size_t)r * K,
                       scales.data() + (size_t)r * (K / 32));

  // Dequantized weight matrix (q8g32), used for the logits.
  std::vector<std::vector<float>> w_q(N, std::vector<float>((size_t)K));
  for (int r = 0; r < N; r++)
    for (int d = 0; d < K; d++)
      w_q[r][d] = q8g32_deq(codes[(size_t)r * K + d],
                            scales[(size_t)r * (K / 32) + d / 32]);

  // Hidden-state-like queries: a few concept directions plus noise so the
  // dot products are dominated by real structure rather than pure noise.
  std::vector<std::vector<float>> xs(nq, std::vector<float>((size_t)K));
  std::vector<float> hc((size_t)nq * rank);
  for (auto& v : hc) v = gauss(rng) * 2.5f;
  for (int p = 0; p < nq; p++) {
    for (int d = 0; d < K; d++) {
      float v = 0.f;
      for (int j = 0; j < rank; j++) v += hc[(size_t)p * rank + j] * pc[(size_t)j * K + d];
      xs[p][d] = v + gauss(rng) * 0.25f;
    }
  }

  std::vector<std::vector<float>> L_ref(nq, std::vector<float>((size_t)N));
  std::vector<std::vector<float>> L_q(nq, std::vector<float>((size_t)N));
  for (int p = 0; p < nq; p++) {
    for (int r = 0; r < N; r++) {
      L_ref[p][r] = dot(w_bf[r], xs[p]);
      L_q[p][r] = dot(w_q[r], xs[p]);
    }
  }

  // Relative dot-product error: Frobenius norm of the error matrix over the
  // logits, plus the worst per-entry relative error on the top-20 candidates.
  float max_abs_ref = 0.f;
  for (int p = 0; p < nq; p++)
    for (int r = 0; r < N; r++) max_abs_ref = std::max(max_abs_ref, std::fabs(L_ref[p][r]));
  double err2 = 0.0, ref2 = 0.0;
  double max_rel = 0.0, mean_rel = 0.0;
  size_t gated_pairs = 0;
  const float floor_rel = 1e-2f * max_abs_ref;  // 丢弃近零对消的孤立分母
  for (int p = 0; p < nq; p++) {
    for (int r = 0; r < N; r++) {
      const float e = L_q[p][r] - L_ref[p][r];
      const double ref = std::fabs((double)L_ref[p][r]) + 1e-12;
      err2 += (double)e * (double)e;
      ref2 += (double)L_ref[p][r] * (double)L_ref[p][r];
      const double rel = std::fabs((double)e) / ref;
      if (std::fabs(L_ref[p][r]) >= floor_rel) {
        max_rel = std::max(max_rel, rel);
        mean_rel += rel;
        gated_pairs++;
      }
    }
  }
  if (gated_pairs) mean_rel /= (double)gated_pairs;
  const double fro_rel = std::sqrt(err2 / std::max(ref2, 1e-12));

  // Top-20 rank overlap across all queries (draft argmax quality proxy).
  double overlap_sum = 0.0;
  int min_overlap = topk;
  struct Cand { float v; int idx; };
  std::vector<Cand> cand(N);
  for (int p = 0; p < nq; p++) {
    for (int r = 0; r < N; r++) cand[r] = {L_ref[p][r], r};
    std::stable_sort(cand.begin(), cand.end(),
                     [](const Cand& a, const Cand& b) { return a.v > b.v; });
    int isect = 0;
    for (int i = 0; i < topk; i++) {
      const int gr = cand[i].idx;
      // rank of gr under q8g32 logits: count ref rows with larger q8 logits.
      int cnt = 0;
      for (int s = 0; s < N; s++)
        if (L_q[p][s] > L_q[p][gr] || (L_q[p][s] == L_q[p][gr] && s <= gr)) cnt++;
      if (cnt <= topk) isect++;
    }
    const int ov = isect;
    overlap_sum += (double)ov / (double)topk;
    min_overlap = std::min(min_overlap, ov);
  }
  const double overlap = overlap_sum / (double)nq;

  std::printf("q8g32 draft-vocab CPU test (K=%d, rows=%d, queries=%d):\n", K, N, nq);
  std::printf("  frobenius rel. dot error : %.4f %%\n", fro_rel * 100.0);
  std::printf("  mean per-entry rel. error: %.4f %%\n", mean_rel * 100.0);
  std::printf("  max per-entry rel. error : %.4f %%\n", max_rel * 100.0);
  std::printf("  top-%d rank overlap       : %.4f %% (min %d/%d)\n", topk,
              overlap * 100.0, min_overlap, topk);

  if (!(fro_rel < 0.005)) {
    std::printf("FAIL: q8g32 dot relative error %.4f%% >= 0.5%%\n", fro_rel * 100.0);
    failures++;
  }
  if (!(overlap > 0.99)) {
    std::printf("FAIL: top-%d overlap %.4f%% <= 99%%\n", topk, overlap * 100.0);
    failures++;
  }

  // ---- strict IEEE-754 fp16 oracle (independent of the synthetic logits) ---
  struct F16Case { float v; uint16_t want; const char* name; };
  const F16Case f16_cases[] = {
      {0.0f, 0x0000u, "zero"},
      {-0.0f, 0x8000u, "-zero"},
      {1.0f, 0x3c00u, "one"},
      {-1.0f, 0xbc00u, "-one"},
      {0.5f, 0x3800u, "half"},
      {2.0f, 0x4000u, "two"},
      {3.0f, 0x4200u, "three"},
      {1.00048828125f, 0x3c00u, "normal midpoint ties-to-even down"},
      {1.0009765625f, 0x3c01u, "exact next representable"},
      {1.9990234375f, 0x3fffu, "largest fp16 in [1,2)"},
      {0x1p-24f, 0x0001u, "smallest subnormal"},
      {0x1p-25f, 0x0000u, "half smallest subnormal tie -> zero"},
      {0x1p-14f - 0x1p-24f, 0x03ffu, "largest subnormal"},
      {0x1p-14f, 0x0400u, "smallest normal"},
      {0x1p-14f - 0x1p-25f, 0x0400u, "subnormal/normal tie -> carry"},
      {0x1p-14f + 0x1p-25f, 0x0400u, "normal tie 0x400/0x401 -> even"},
      {1.0f / 256.0f / 127.0f, 0x0204u, "q8 scale subnormal (mx=1/256)"},
      {-(1.0f / 256.0f / 127.0f), 0x8204u, "negative q8 scale subnormal"},
      {65504.0f, 0x7bffu, "max finite fp16"},
      {65519.0f, 0x7bffu, "just below overflow midpoint"},
      {65520.0f, 0x7c00u, "overflow midpoint -> inf"},
      {-65520.0f, 0xfc00u, "negative overflow -> -inf"},
      {INFINITY, 0x7c00u, "+inf"},
      {-INFINITY, 0xfc00u, "-inf"},
  };
  int f16_fail = 0;
  for (const auto& c : f16_cases) {
    const uint16_t got = f32_to_f16_ieee_rne(c.v);
    if (got != c.want) {
      std::printf("FAIL: f32_to_f16_ieee_rne(%s) = 0x%04x (want 0x%04x)\n",
                  c.name, got, c.want);
      f16_fail++;
    }
  }
  {
    const uint16_t nan16 = f32_to_f16_ieee_rne(NAN);
    if ((nan16 & 0x7c00u) != 0x7c00u || (nan16 & 0x03ffu) == 0) {
      std::printf("FAIL: f32_to_f16_ieee_rne(NaN) = 0x%04x (want NaN shape)\n", nan16);
      f16_fail++;
    }
  }
  if (f16_fail) {
    std::printf("FAIL: %d f32_to_f16_ieee_rne oracle cases\n", f16_fail);
    failures += f16_fail;
  }

  // ---- 32x1/256 subnormal-scale group regression --------------------------
  // mx/127 for a group of 32 identical 1/256 weights lands in the fp16
  // subnormal range (0x0204). The legacy helper returned 0 there (sc=0 ->
  // inv=0 -> codes all 0), silently wiping the whole group; the IEEE helper
  // must keep it alive with all codes == 127 and a non-zero group dot.
  {
    std::vector<float> w(32, 1.0f / 256.0f);
    std::vector<int8_t> q(32);
    uint16_t sh = 0;
    quantize_q8g32_row(w.data(), 32, q.data(), &sh);
    const float sc = f16_to_f32_host(sh);
    bool bad = false;
    if (sh != 0x0204u || !(sc > 0.0f)) {
      std::printf("FAIL: 32x1/256 group scale = 0x%04x (want 0x0204, sc>0)\n", sh);
      bad = true;
    }
    // The legacy helper truncates this subnormal to 0x0000 - exactly the defect
    // this fix works around by routing the q8 branch through the IEEE helper.
    if (f32_to_f16_host(1.0f / 256.0f / 127.0f) != 0x0000u) {
      std::printf("FAIL: legacy f32_to_f16_host no longer truncates subnormals\n");
      bad = true;
    }
    for (int c : q) bad = bad || (c != 127);
    if (bad) {
      std::printf("FAIL: 32x1/256 group codes not all 127 (group likely zeroed)\n");
      failures++;
    }
    std::vector<float> x(32, 1.0f);
    const float d = sim_q8g32_gemv_lpr_row(q.data(), &sh, 32, x.data(), 0);
    if (!(d > 0.0f) || !std::isfinite(d)) {
      std::printf("FAIL: 32x1/256 group dot %g zeroed or non-finite\n", d);
      failures++;
    }
  }

  // ---- dual-plane byte layout + simulated k_q8g32_gemv_lpr accumulation ----
  {
    const int n = 3, K = 64, gs = K / 32;
    // row0: two groups of 1/256 (subnormal 0x0204) - the regression under test;
    // row1: all zeros (scale -> 0, codes -> 0); row2: mixed-sign normal weights.
    std::vector<std::vector<float>> w(n, std::vector<float>(K, 0.0f));
    for (int d = 0; d < K; d++) w[0][d] = 1.0f / 256.0f;
    for (int d = 0; d < K; d++)
      w[2][d] = (d % 5 == 0 ? 0.75f : -0.5f) * (d & 1 ? 1.0f : 0.5f);
    std::vector<int8_t> codes((size_t)n * K);
    std::vector<uint16_t> scales((size_t)n * gs);
    for (int r = 0; r < n; r++)
      quantize_q8g32_row(w[r].data(), K, codes.data() + (size_t)r * K,
                         scales.data() + (size_t)r * gs);

    // Pack exactly like setup_draft_vocab_list: codes at 0, scales at byte n*K.
    std::vector<uint8_t> p((size_t)n * K + (size_t)n * gs * 2);
    std::memcpy(p.data(), codes.data(), (size_t)n * K);
    std::memcpy(p.data() + (size_t)n * K, scales.data(), (size_t)n * gs * 2);
    const int8_t* qplane = reinterpret_cast<const int8_t*>(p.data());
    const uint16_t* splane =
        reinterpret_cast<const uint16_t*>(p.data() + (size_t)n * K);
    bool layout_ok = true;
    for (int r = 0; r < n; r++)
      for (int g = 0; g < gs; g++)
        layout_ok = layout_ok && (splane[r * gs + g] == scales[(size_t)r * gs + g]);
    if (!layout_ok) {
      std::printf("FAIL: dual-plane scales byte offset or byte order mismatch\n");
      failures++;
    }
    if (scales[gs * 1 + 0] != 0u || scales[gs * 1 + 1] != 0u) {
      std::printf("FAIL: zero-weight group scale should be 0\n");
      failures++;
    }

    // FP32 in-group accumulation precision vs a double reference (per row).
    std::vector<float> x(K);
    for (int d = 0; d < K; d++) x[d] = 0.25f + 0.05f * (float)(d % 7);
    for (int r = 0; r < n; r++) {
      const float got = sim_q8g32_gemv_lpr_row(qplane, splane, K, x.data(), r);
      double ref = 0.0;
      for (int d = 0; d < K; d++)
        ref += (double)q8g32_deq(qplane[(size_t)r * K + d], splane[r * gs + d / 32]) *
               (double)x[d];
      const float rel = std::fabs(got - (float)ref) / (std::fabs((float)ref) + 1e-12f);
      if (rel > 1e-4f) {
        std::printf("FAIL: lpr-sim row %d rel err %.3e (%g vs %g)\n", r, rel, got,
                    (float)ref);
        failures++;
      }
    }
    std::vector<float> xones(K, 1.0f);
    const float d0 = sim_q8g32_gemv_lpr_row(qplane, splane, K, xones.data(), 0);
    if (!(d0 > 0.0f) || !std::isfinite(d0)) {
      std::printf("FAIL: dual-plane row0 (all 1/256) dot %g zeroed\n", d0);
      failures++;
    }
  }

  // QWENOX_SPEC_MAX_GAMMA boundary parsing (mirrors spec_max_gamma_cap()).
  struct CapCase { const char* val; int want; };
  const CapCase cap_cases[] = {
      {"", 8}, {"1", 1}, {"4", 4}, {"5", 5}, {"8", 8},
      {"0", 8}, {"9", 8}, {"-3", 8}, {"100", 8}, {"4x", 4},
  };
  int cap_fail = 0;
  for (const auto& c : cap_cases) {
    const int got = parse_spec_max_gamma(c.val);
    if (got != c.want) {
      std::printf("FAIL: QWENOX_SPEC_MAX_GAMMA=\"%s\" -> %d (want %d)\n", c.val, got, c.want);
      cap_fail++;
    }
  }
  // The unset default is parse_spec_max_gamma(nullptr) == 8. This must not
  // depend on the runner process's live environment, which may legitimately
  // set a non-default QWENOX_SPEC_MAX_GAMMA for the engine under test.
  if (parse_spec_max_gamma(nullptr) != 8) {
    std::printf("FAIL: parse_spec_max_gamma(nullptr) != 8\n");
    cap_fail++;
  }
  if (cap_fail) {
    std::printf("FAIL: %d spec_max_gamma_cap boundary cases\n", cap_fail);
    failures += cap_fail;
  }

  if (failures == 0) {
    std::printf("PASS: q8g32 accuracy and spec_max_gamma_cap boundaries\n");
    return 0;
  }
  std::printf("FAILED: %d checks\n", failures);
  return 1;
}
