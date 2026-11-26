// Pure host-side CPU unit test for the QDV1 draft-subword-vocab sampling path
// added in 40_model.inc (WP2-3).  No HIP dependency; compiled with MSVC.
//
// Part (a) - subtable binary mapping:
//   Apply logit bias + hist penalties to the full-vocab logits and slice to
//   h_dv_ids; that must be bit-identical to slicing first and applying the
//   same corrections by mapped subtable indices (std::lower_bound), with and
//   without repeat penalties, and with no out-of-bounds access.
//
// Part (b) - speculative acceptance identity:
//   Target p over the full vocab has substantial mass outside the subtable.
//   Proposal q is nonzero only on the subword subtable V_sub.  After the
//   standard acceptance min(1, p(y)/q(y)) and a residual draw from
//   norm(max(0, p - q)), the exact marginal equals p (analytic, < 1e-7) and a
//   Monte Carlo estimate matches within sampling noise.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

using std::min;
using std::max;

// Mirrors k_corr_apply's per-element repeat scaling (llama repeat).
inline float scale_repeat(float v, float repeat) {
  return repeat != 1.0f ? (v <= 0.0f ? v * repeat : v / repeat) : v;
}

// Correction lists as uploaded by sms_round_shared: bias first (additive),
// then hist penalties (repeat-scaled then subtract).
struct Corr {
  std::vector<int> b_ids;
  std::vector<float> b_vals;
  std::vector<int> h_ids;
  std::vector<float> h_vals;
  float repeat = 1.0f;
};

// Apply corrections to a full-vocab row (k_corr_apply order).
void apply_full(std::vector<float>& x, const Corr& c) {
  for (size_t i = 0; i < c.b_ids.size(); i++)
    x[(size_t)c.b_ids[i]] += c.b_vals[i];
  for (size_t i = 0; i < c.h_ids.size(); i++) {
    float& v = x[(size_t)c.h_ids[i]];
    v = scale_repeat(v, c.repeat);
    v -= c.h_vals[i];
  }
}

// Apply the same corrections to a subtable row, mapping global ids to subtable
// indices via lower_bound (identical to the QDV1 draft path). Any corr entry
// whose global id is not in the subtable is simply skipped.
void apply_sub(std::vector<float>& x, const std::vector<int>& h_dv_ids,
               const Corr& c, bool* oob) {
  *oob = false;
  for (size_t i = 0; i < c.b_ids.size(); i++) {
    auto it = std::lower_bound(h_dv_ids.begin(), h_dv_ids.end(), c.b_ids[i]);
    if (it != h_dv_ids.end() && *it == c.b_ids[i]) {
      const ptrdiff_t sidx = it - h_dv_ids.begin();
      if (sidx < 0 || sidx >= (ptrdiff_t)x.size()) {
        *oob = true;
        return;
      }
      x[(size_t)sidx] += c.b_vals[i];
    }
  }
  for (size_t i = 0; i < c.h_ids.size(); i++) {
    auto it = std::lower_bound(h_dv_ids.begin(), h_dv_ids.end(), c.h_ids[i]);
    if (it != h_dv_ids.end() && *it == c.h_ids[i]) {
      const ptrdiff_t sidx = it - h_dv_ids.begin();
      if (sidx < 0 || sidx >= (ptrdiff_t)x.size()) {
        *oob = true;
        return;
      }
      float& v = x[(size_t)sidx];
      v = scale_repeat(v, c.repeat);
      v -= c.h_vals[i];
    }
  }
}

int fail_test(const char* what) {
  std::fprintf(stderr, "FAIL: %s\n", what);
  return 1;
}

// Strict-aliasing-safe float bit pattern (mirrors the production bit-exact
// compare); replacing the old reinterpret_cast<const uint32_t*> pun.
uint32_t fbits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

// Faithful host mirror of the QDV1 subtable route's decisions (WP2-3 fix):
// sms_round_shared's global-id -> subtable-id mapping (lower_bound, silent
// drop for out-of-subtable ids), k_corr_apply's bias-then-penalty order, and
// sms_topk_rows_dv's capacity + top-k early exits.  bias_cap/hist_cap are
// parameterized so the production SMS_BIAS_CAP (=20480) / SMS_HIST_CAP
// (=120000) guard logic can be exercised at small scale.
bool qdv1_probe(const std::vector<int>& h_dv_ids, const std::vector<float>& sub,
                const Corr& c, int top_k, int bias_cap, int hist_cap,
                std::vector<std::pair<int, float>>* sel = nullptr,
                bool* oob = nullptr) {
  const int n_dv = (int)h_dv_ids.size();
  if (n_dv < top_k || top_k <= 0) return false;  // sms_topk_rows_dv early gate
  Corr m;
  m.repeat = c.repeat;
  int dv_nb = 0, dv_nh = 0;
  for (size_t i = 0; i < c.b_ids.size(); i++) {
    auto it = std::lower_bound(h_dv_ids.begin(), h_dv_ids.end(), c.b_ids[i]);
    if (it != h_dv_ids.end() && *it == c.b_ids[i]) {
      const ptrdiff_t sidx = it - h_dv_ids.begin();
      if (sidx < 0 || sidx >= n_dv) {
        if (oob) *oob = true;
        return false;
      }
      m.b_ids.push_back(c.b_ids[i]);
      m.b_vals.push_back(c.b_vals[i]);
      dv_nb++;
    }
  }
  for (size_t i = 0; i < c.h_ids.size(); i++) {
    auto it = std::lower_bound(h_dv_ids.begin(), h_dv_ids.end(), c.h_ids[i]);
    if (it != h_dv_ids.end() && *it == c.h_ids[i]) {
      const ptrdiff_t sidx = it - h_dv_ids.begin();
      if (sidx < 0 || sidx >= n_dv) {
        if (oob) *oob = true;
        return false;
      }
      m.h_ids.push_back(c.h_ids[i]);
      m.h_vals.push_back(c.h_vals[i]);
      dv_nh++;
    }
  }
  // sms_topk_rows_dv capacity guard over the mapped (subtable) counts.
  if (dv_nb > bias_cap || dv_nh > hist_cap) return false;
  std::vector<float> x = sub;
  bool bo = false;
  apply_sub(x, h_dv_ids, m, &bo);  // all m ids are in-subtable by construction
  if (bo) {
    if (oob) *oob = true;
    return false;
  }
  // Distinct corrected subtable logits = n_dv; cn < k -> the route bails out.
  if (n_dv < top_k) return false;
  if (sel) {
    sel->clear();
    std::vector<int> ord((size_t)n_dv);
    for (int i = 0; i < n_dv; i++) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
      if (x[(size_t)a] != x[(size_t)b]) return x[(size_t)a] > x[(size_t)b];
      return h_dv_ids[(size_t)a] < h_dv_ids[(size_t)b];
    });
    for (int i = 0; i < top_k; i++)
      sel->push_back(std::make_pair(h_dv_ids[(size_t)ord[(size_t)i]],
                                    x[(size_t)ord[(size_t)i]]));
  }
  return true;
}

}  // namespace

int main() {
  const int V = 5000;
  std::mt19937 rng(0x31564451u);  // 'QDV1'
  std::uniform_int_distribution<int> uid(0, 99);

  // Build a strictly increasing subtable covering ~55% of the vocab.
  std::vector<int> h_dv_ids;
  h_dv_ids.reserve(V);
  for (int i = 0; i < V; i++)
    if (uid(rng) < 55) h_dv_ids.push_back(i);
  const int n_dv = (int)h_dv_ids.size();
  if (n_dv < V / 2) return fail_test("subtable coverage below floor");
  for (size_t i = 1; i < h_dv_ids.size(); i++)
    if (h_dv_ids[i] <= h_dv_ids[i - 1])
      return fail_test("h_dv_ids not strictly increasing");

  std::vector<float> rfull(V);
  std::normal_distribution<float> nd(0.0f, 2.2f);
  for (int i = 0; i < V; i++) rfull[i] = nd(rng);

  // Corr scenarios: (1) none, (2) bias only, (3) hist penalty repeat=1,
  // (4) bias + hist with llama repeat != 1.
  Corr scen[4];
  const int b_in = h_dv_ids[n_dv / 2];
  int b_out = -1;
  for (int i = 0; i < V; i++)
    if (!std::binary_search(h_dv_ids.begin(), h_dv_ids.end(), i)) {
      b_out = i;
      break;
    }
  scen[1].b_ids = {b_in, b_out, V - 1};
  scen[1].b_vals = {0.7f, -0.4f, 1.2f};
  scen[2].h_ids = {b_in, b_out};
  scen[2].h_vals = {0.9f, 1.7f};
  scen[2].repeat = 1.0f;
  scen[3].b_ids = {b_in, b_out};
  scen[3].b_vals = {0.3f, -0.2f};
  scen[3].h_ids = {h_dv_ids[0], h_dv_ids[3], b_out, V - 1};
  scen[3].h_vals = {0.6f, 1.1f, 0.5f, 2.0f};
  scen[3].repeat = 1.18f;

  for (int s = 0; s < 4; s++) {
    std::vector<float> full = rfull;
    apply_full(full, scen[s]);
    std::vector<float> ref(n_dv);
    for (int i = 0; i < n_dv; i++) ref[i] = full[(size_t)h_dv_ids[i]];

    std::vector<float> sub(n_dv);
    for (int i = 0; i < n_dv; i++) sub[i] = rfull[(size_t)h_dv_ids[i]];
    bool oob = false;
    apply_sub(sub, h_dv_ids, scen[s], &oob);
    if (oob) return fail_test("subtable mapping out of bounds");
    for (int i = 0; i < n_dv; i++) {
      // Same per-element op order on identical operands => bit-exact equality.
      if (fbits(ref[i]) != fbits(sub[i]))
        return fail_test("sliced correction != full-then-slice");
    }
  }
  std::printf("qdv1 subtable mapping (bias/repeat): PASS (identical, no OOB)\n");

  // ---- Part (b): exact analytic + Monte Carlo speculative acceptance ----
  const int V2 = 2048;
  std::mt19937 rng2(0x5EEDC0DEu);
  // Subtable: low ids 0..639 plus some sparser high ids (sorted, unique).
  std::vector<int> sub2;
  for (int i = 0; i < 640; i++) sub2.push_back(i);
  std::uniform_int_distribution<int> usub(640, V2 - 1);
  while ((int)sub2.size() < 1600) sub2.push_back(usub(rng2));
  std::sort(sub2.begin(), sub2.end());
  sub2.erase(std::unique(sub2.begin(), sub2.end()), sub2.end());

  // Target p over the full vocab.  Give the out-of-subtable tail a large share
  // so the residual really matters.
  std::vector<double> p(V2, 0.0), q(V2, 0.0);
  double pz = 0.0;
  for (int i = 0; i < V2; i++) {
    double w = std::fabs(nd(rng2)) + 1e-3;
    if (!std::binary_search(sub2.begin(), sub2.end(), i)) w *= 2.5;
    p[i] = w;
    pz += w;
  }
  for (int i = 0; i < V2; i++) p[i] /= pz;

  // Proposal q: random weights nonzero only on the subtable.
  double qz = 0.0;
  for (int i : sub2) {
    q[i] = std::fabs(nd(rng2)) + 1e-3;
    qz += q[i];
  }
  for (int i : sub2) q[i] /= qz;

  double out_mass = 0.0;
  for (int i = 0; i < V2; i++)
    if (!std::binary_search(sub2.begin(), sub2.end(), i)) out_mass += p[i];
  if (out_mass < 0.1) return fail_test("target mass outside subtable too low");

  // Residual support / normalization.
  std::vector<double> res(V2, 0.0);
  double Z = 0.0;
  for (int x = 0; x < V2; x++) {
    res[x] = max(0.0, p[x] - q[x]);
    Z += res[x];
  }
  if (Z <= 0.0) return fail_test("residual mass zero (p misconfigured)");

  // A = sum_y q(y) min(1, p(y)/q(y)); the residual mass equals 1 - A.
  double A = 0.0;
  for (int y : sub2) A += q[y] * min(1.0, p[y] / q[y]);
  const double Z2 = max(0.0, 1.0 - A);
  if (std::fabs(Z - Z2) > 1e-9)
    return fail_test("residual mass != total variation (inconsistent setup)");

  // Exact marginal: sum_y q(y)[I(y=x) ac(y) + (1-ac(y)) res(x)/Z].
  std::vector<double> marg(V2, 0.0);
  for (int x = 0; x < V2; x++) {
    if (q[x] > 0.0) marg[x] = q[x] * min(1.0, p[x] / q[x]);
    marg[x] += res[x] / Z * Z2;
  }
  double maxerr = 0.0;
  for (int x = 0; x < V2; x++) maxerr = max(maxerr, std::fabs(marg[x] - p[x]));
  double msum = 0.0;
  for (int x = 0; x < V2; x++) msum += marg[x];
  if (maxerr >= 1e-7)
    return fail_test("exact marginal does not equal p (< 1e-7)");
  if (std::fabs(msum - 1.0) > 1e-9)
    return fail_test("exact marginal does not normalize to 1");
  std::printf("qdv1 exact marginal identity: PASS (max err %.3e < 1e-7)\n",
              maxerr);

  // Monte Carlo estimate of the same procedure (including the real residual
  // draw used by sample_residual_sparse / sample_residual).
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const int N = 4000000;
  std::vector<double> mc(V2, 0.0);
  for (int it = 0; it < N; it++) {
    double u = u01(rng2);
    int y = sub2.back();
    for (int s : sub2) {
      u -= q[s];
      if (u <= 0.0) {
        y = s;
        break;
      }
    }
    const double th = min(1.0, p[y] / q[y]);
    if (u01(rng2) < th) {
      mc[y] += 1.0;
    } else {
      double u2 = u01(rng2) * Z;
      int x = -1;
      for (int t = 0; t < V2; t++) {
        if (res[t] <= 0.0) continue;
        u2 -= res[t];
        if (u2 <= 0.0) {
          x = t;
          break;
        }
      }
      if (x < 0) x = V2 - 1;  // numeric tail guard (u2 <= Z)
      mc[x] += 1.0;
    }
  }
  double mcdev = 0.0;
  for (int x = 0; x < V2; x++) {
    mc[x] /= (double)N;
    mcdev = max(mcdev, std::fabs(mc[x] - p[x]));
  }
  if (mcdev >= 0.004)
    return fail_test("monte carlo marginal deviates beyond sampling noise");
  std::printf("qdv1 monte carlo marginal: PASS (max dev %.3e)\n", mcdev);

  // ---- Part (c): mixed repeat/penalty/bias boundary + capacity limits ----
  // Folds llama repeat + presence/frequency into the hist list exactly like
  // sms_round_shared (h_vals = frequency * count + presence, repeat != 1),
  // combines with logit_bias, and mixes in-subtable with out-of-subtable ids.
  {
    std::vector<int> ids_in, ids_out;
    for (size_t i = 0; i < h_dv_ids.size(); i += 7) ids_in.push_back(h_dv_ids[i]);
    for (int i = 0; i < V && (int)ids_out.size() < 64; i++)
      if (!std::binary_search(h_dv_ids.begin(), h_dv_ids.end(), i))
        ids_out.push_back(i);
    if (ids_in.empty() || ids_out.empty())
      return fail_test("mixed corr id split malformed");
    Corr c;
    c.repeat = 1.21f;
    for (size_t i = 0; i < ids_in.size(); i++) {
      c.b_ids.push_back(ids_in[i]);
      c.b_vals.push_back(i % 2 ? 0.4f : -0.6f);
      const int cnt = (int)((i * 7) % 5) + 1;
      c.h_ids.push_back(ids_in[i]);
      c.h_vals.push_back(0.3f * (float)cnt + 0.25f);  // frequency*count + presence
    }
    for (size_t i = 0; i < ids_out.size(); i++) {
      c.b_ids.push_back(ids_out[i]);
      c.b_vals.push_back(0.8f);
      const int cnt = (int)((i * 3) % 4) + 1;
      c.h_ids.push_back(ids_out[i]);
      c.h_vals.push_back(0.5f * (float)cnt + 0.1f);   // frequency*count + presence
    }
    // Boundary: bias and penalty may both address the same token (different
    // k_corr_apply phases, applied deterministically bias-then-penalty).
    c.b_ids.push_back(ids_in.front());
    c.b_vals.push_back(1.7f);
    c.h_ids.push_back(ids_in.front());
    c.h_vals.push_back(0.9f);
    std::vector<float> full = rfull;
    apply_full(full, c);
    std::vector<float> ref((size_t)n_dv);
    for (int i = 0; i < n_dv; i++) ref[(size_t)i] = full[(size_t)h_dv_ids[i]];
    std::vector<float> rsub((size_t)n_dv);
    for (int i = 0; i < n_dv; i++) rsub[(size_t)i] = rfull[(size_t)h_dv_ids[i]];
    bool oob = false;
    std::vector<float> sub = rsub;
    apply_sub(sub, h_dv_ids, c, &oob);
    if (oob) return fail_test("mixed corr subtable mapping out of bounds");
    for (int i = 0; i < n_dv; i++)
      if (fbits(ref[(size_t)i]) != fbits(sub[(size_t)i]))
        return fail_test("mixed corr full-then-slice != slice-then-map");
    std::printf("qdv1 mixed repeat/presence/frequency/bias: PASS (bit-identical)\n");

    // Within both capacity limits -> the subtable route stays live.
    {
      Corr small;
      small.repeat = 1.15f;
      for (size_t i = 0; i < 40 && i < ids_in.size(); i++) {
        small.b_ids.push_back(ids_in[i]);
        small.b_vals.push_back(0.25f);
        small.h_ids.push_back(ids_in[i]);
        small.h_vals.push_back(0.4f);
      }
      std::vector<std::pair<int, float>> sel;
      if (!qdv1_probe(h_dv_ids, rsub, small, 8, 64, 128, &sel))
        return fail_test("within-cap QDV1 probe unexpectedly rejected");
      if ((int)sel.size() != 8) return fail_test("top_k selection size != 8");
    }
    // Over a capacity limit -> the subtable route bails to the dense path.
    {
      Corr big;
      big.repeat = 1.0f;
      for (size_t i = 0; i < h_dv_ids.size(); i += 3) {
        big.h_ids.push_back(h_dv_ids[i]);
        big.h_vals.push_back(0.5f);
      }
      if (qdv1_probe(h_dv_ids, rsub, big, 8, 64, 128))
        return fail_test("over-hist-cap QDV1 probe not rejected");
    }
    std::printf("qdv1 capacity limits (bias/hist caps): PASS\n");
  }

  // ---- Part (d): n_dv < top_k early exit + dense fallback still covers k ----
  {
    std::vector<int> tiny;
    for (int i = 0; i < 24; i++) tiny.push_back(i);
    std::vector<float> tiny_sub(24);
    for (int i = 0; i < 24; i++) tiny_sub[(size_t)i] = rfull[(size_t)i];
    if (qdv1_probe(tiny, tiny_sub, Corr{}, 64, 64, 128))  // top_k 64 > n_dv 24
      return fail_test("n_dv < top_k probe not rejected");
    std::vector<int> ord_full((size_t)V);
    for (int i = 0; i < V; i++) ord_full[(size_t)i] = i;
    std::sort(ord_full.begin(), ord_full.end(), [&](int a, int b) {
      return rfull[(size_t)a] > rfull[(size_t)b];
    });
    for (int i = 1; i < 64; i++)
      if (ord_full[(size_t)i] == ord_full[(size_t)(i - 1)])
        return fail_test("dense fallback top-k not distinct");
    std::printf("qdv1 n_dv < top_k early exit + dense fallback: PASS\n");
  }

  // ---- Part (e): -INFINITY scatter full-vocab prepare == subtable prepare ----
  // sms_prep(QWENOX_SMS_CHECK) rebuilds a full-vocab row from the n_dv packed
  // subtable logits via h_dv_ids (tail = -INFINITY).  Preparing that scattered
  // row (which must skip -inf exactly) must match the subtable-only prepare.
  {
    std::vector<float> fv((size_t)V, -INFINITY);  // actual scattered row
    for (int i = 0; i < n_dv; i++)
      fv[(size_t)h_dv_ids[i]] = rfull[(size_t)h_dv_ids[i]];
    // Full-vocab prepare over the scattered vector: -INFINITY tail entries are
    // skipped (probability exactly 0); subtable ids are visited in ascending
    // (global) id order, matching the subtable-only prepare bit for bit.
    auto prepare_full = [&](const std::vector<float>& v) {
      float mx = -1e30f;
      for (int i = 0; i < V; i++)
        if (!(std::isinf(v[(size_t)i]) && v[(size_t)i] < 0.0f))
          mx = max(mx, v[(size_t)i]);
      double s2 = 0.0;
      for (int i = 0; i < V; i++) {
        if (std::isinf(v[(size_t)i]) && v[(size_t)i] < 0.0f) continue;
        s2 += (double)std::exp((double)(v[(size_t)i] - mx));
      }
      std::vector<float> p((size_t)V, 0.0f);
      for (int i = 0; i < V; i++) {
        if (std::isinf(v[(size_t)i]) && v[(size_t)i] < 0.0f) continue;
        p[(size_t)i] = (float)((double)std::exp((double)(v[(size_t)i] - mx)) / s2);
      }
      return p;
    };
    auto prepare_sub = [&](const std::vector<float>& subv) {
      float mx = -1e30f;
      for (int i = 0; i < n_dv; i++) mx = max(mx, subv[(size_t)i]);
      double s2 = 0.0;
      for (int i = 0; i < n_dv; i++)
        s2 += (double)std::exp((double)(subv[(size_t)i] - mx));
      std::vector<float> p((size_t)V, 0.0f);
      for (int i = 0; i < n_dv; i++)
        p[(size_t)h_dv_ids[i]] =
            (float)((double)std::exp((double)(subv[(size_t)i] - mx)) / s2);
      return p;
    };
    std::vector<float> subv((size_t)n_dv);
    for (int i = 0; i < n_dv; i++) subv[(size_t)i] = rfull[(size_t)h_dv_ids[i]];
    const std::vector<float> p_full = prepare_full(fv);
    const std::vector<float> p_sub = prepare_sub(subv);
    for (int i = 0; i < V; i++)
      if (fbits(p_sub[(size_t)i]) != fbits(p_full[(size_t)i]))
        return fail_test("-INFINITY scatter prepare != subtable prepare");
    double psum = 0.0;
    for (int i = 0; i < n_dv; i++) psum += (double)p_full[(size_t)h_dv_ids[i]];
    // p_full entries are float-rounded; summing ~2750 of them drifts by a few
    // ulp, so use a float-scale tolerance instead of the double 1e-9 bound.
    if (std::fabs(psum - 1.0) > 1e-6)
      return fail_test("scattered prepare probability does not normalize");
    std::printf("qdv1 -INFINITY scatter full-vocab prepare: PASS (bit-identical)\n");
  }

  std::printf("qdv1_sample_test: ALL PASS\n");
  return 0;
}
