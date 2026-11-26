// index_batch_dev_test.cu — bit-exact check + microbench of the WP5-1
// zero-gather multi-query indexer (k_index_scores_v9 + a P-wide
// k_index_select_pos_comb<<<P>>>) against the production summed path
// (k_index_pool + k_ik_gather + k_index_scores_t64 + k_index_select_rs/2p).
//
// Standalone (includes only parts/09_kernels_index.inc); the pooled-key and
// gather kernels are kept as verbatim mirrors of 10_ple_io.inc so the whole
// pool -> score -> select chain is exercised without dragging in the engine.
//
// Coverage: budgets 512/1024, P in {1,2,4,5,8,9}, bases crossing
// {< first, base%4 residues, n<=8192/n>8192}, paged/unpaged, d_vb==nullptr
// (host base) and d_vb (device-mirrored base), plus a tie-heavy score mode.
//   hipcc -O3 --offload-arch=gfx1151 -I src/gpu tools/index_batch_dev_test.cu \
//         -o build/index_batch_dev_test
// Last line prints "INDEX_BATCH_DEV TEST: PASS" or "...: FAIL".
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

// ---- verbatim mirrors of 10_ple_io.inc (KV_PAGE=256 tokens, 64 blocks/page) --
__device__ __forceinline__ int w5_ik_blk(const int* __restrict__ ptab, int b) {
  return ptab ? (ptab[b >> 6] << 6) | (b & 63) : b;
}
__device__ double g_rope_tab5[64];
__device__ void index_norm_rope5(float value, const float* weight, float* out,
                                 int position, float eps, double theta) {
  __shared__ float values[128], sums[128];
  int d = threadIdx.x;
  sums[d] = value * value;
  __syncthreads();
  for (int s = 64; s; s >>= 1) {
    if (d < s) sums[d] += sums[d + s];
    __syncthreads();
  }
  values[d] = value * rsqrtf(sums[0] / 128.f + eps) * (1.f + weight[d]);
  __syncthreads();
  float v = values[d];
  if (d < 64) {
    int i = d % 32;
    double angle = position * g_rope_tab5[i];
    float cs = (float)cos(angle), sn = (float)sin(angle);
    v = d < 32 ? values[d] * cs - values[d + 32] * sn
               : values[d] * cs + values[d - 32] * sn;
  }
  out[d] = v;
  (void)theta;
}

// Production k_index_pool mirror: same trailing P guard so both the old
// <<<nb - b0, 128>>> grid and the fixed <<<3, 128>>> capture grid work.
__global__ void k_index_pool_ref(const float* proj, const float* norm,
                                 float* keys, float eps, double theta,
                                 int base = 0, const float* ring = nullptr,
                                 const int* __restrict__ ptab = nullptr,
                                 const int* __restrict__ d_vb = nullptr,
                                 int P = 0) {
  if (d_vb) base = *d_vb;  // P3-A: device-mirrored base (graph-replayable)
  int b = blockIdx.x + (base / 4), d = threadIdx.x;
  if (P > 0 && b >= (base + P) / 4) return;  // fixed-grid guard
  float v = 0.f;
  for (int j = 0; j < 4; j++) {
    int lt = b * 4 + j - base;
    v += lt >= 0 ? proj[(size_t)lt * 640 + 512 + d]
                 : ring[(size_t)((b * 4 + j) % 4) * 128 + d];
  }
  const size_t blk = (size_t)w5_ik_blk(ptab, b) * 128;
  index_norm_rope5(v * 0.25f, norm, keys + blk, b * 4, eps, theta);
}

// Production k_ik_gather mirror.
__global__ void k_ik_gather_ref(const float* __restrict__ src,
                                const int* __restrict__ ptab,
                                float* __restrict__ dst, int nb) {
  int b = blockIdx.x;
  if (b >= nb) return;
  dst[(size_t)b * 128 + threadIdx.x] =
      src[(size_t)w5_ik_blk(ptab, b) * 128 + threadIdx.x];
}

constexpr int NB_MAX = 65536;  // 256K-token pool capacity (physical rows)
constexpr int STRIDE = NB_MAX;  // index_blocks stand-in for the score rows
constexpr int V9_CTAS_CAP = 1024;  // index_v9_ctas_cap() default
constexpr float NORM_EPS = 1e-6f;
constexpr double ROPE_THETA = 1e7;

struct DCase {
  const char* name;
  int P, base;
  bool paged, dvb, tie;
};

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
  CK(hipEventDestroy(a));
  CK(hipEventDestroy(b));
  return ms / iters;
}

static float* d_proj = nullptr, *d_norm = nullptr, *d_ring = nullptr, *d_q = nullptr;
static float* d_kg = nullptr;  // contiguous gather scratch
static float* d_keys_con = nullptr, *d_keys_exp = nullptr;
static float* d_sc_con = nullptr, *d_sc_v9 = nullptr;
static int* d_sel_con = nullptr, *d_sel_exp = nullptr;
static int* d_ptab = nullptr;
static int* d_vb = nullptr;

static void alloc_buffers() {
  const size_t kf = (size_t)NB_MAX * 128;
  CK(hipMalloc(&d_proj, (size_t)9 * 640 * 4));
  CK(hipMalloc(&d_norm, 128 * 4));
  CK(hipMalloc(&d_ring, 4 * 128 * 4));
  CK(hipMalloc(&d_q, (size_t)9 * 512 * 4));
  CK(hipMalloc(&d_kg, kf * 4));
  CK(hipMalloc(&d_keys_con, kf * 4));
  CK(hipMalloc(&d_keys_exp, kf * 4));
  CK(hipMalloc(&d_sc_con, (size_t)9 * STRIDE * 4));
  CK(hipMalloc(&d_sc_v9, (size_t)9 * STRIDE * 4));
  CK(hipMalloc(&d_sel_con, (size_t)9 * INDEX_BUDGET * 4));
  CK(hipMalloc(&d_sel_exp, (size_t)9 * INDEX_BUDGET * 4));
  CK(hipMalloc(&d_ptab, (NB_MAX / 64) * 4));
  CK(hipMalloc(&d_vb, 4));
  double tab[32];
  for (int i = 0; i < 32; i++) tab[i] = pow(ROPE_THETA, -2.0 * i / 64.0);
  CK(hipMemcpyToSymbol(HIP_SYMBOL(g_rope_tab5), tab, 32 * sizeof(double)));
  std::vector<int> hptab(NB_MAX / 64);
  for (size_t i = 0; i < hptab.size(); i++) hptab[i] = (int)i;
  std::mt19937 prng(20261126);
  std::shuffle(hptab.begin(), hptab.end(), prng);
  CK(hipMemcpy(d_ptab, hptab.data(), hptab.size() * 4, hipMemcpyHostToDevice));
}

static void free_buffers() {
  CK(hipFree(d_proj)); CK(hipFree(d_norm)); CK(hipFree(d_ring)); CK(hipFree(d_q));
  CK(hipFree(d_kg)); CK(hipFree(d_keys_con)); CK(hipFree(d_keys_exp));
  CK(hipFree(d_sc_con)); CK(hipFree(d_sc_v9));
  CK(hipFree(d_sel_con)); CK(hipFree(d_sel_exp));
  CK(hipFree(d_ptab)); CK(hipFree(d_vb));
}

// Fill host state that mirrors the engine's pooled-key inputs: proj rows
// (only the [512, 640) K-half is consumed), a deterministic raw ring for the
// straddling history rows, norm weights and the P query vectors.
static void fill_case(const DCase& c, int seed, std::vector<float>& proj,
                      std::vector<float>& ring, std::vector<float>& norm,
                      std::vector<float>& q) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  proj.assign((size_t)c.P * 640, 0.f);
  ring.assign(4 * 128, 0.f);
  q.assign((size_t)c.P * 512, 0.f);
  for (int t = 0; t < c.P; t++) {
    float qs = 0.5f + (float)(t % 5) * 0.2f;
    const float kkbase = 0.7f + 0.15f * (t % 3);
    for (int d = 0; d < 128; d++) {
      // tie mode: all-zero queries -> every combined score is exactly 0 -> the
      // selectors see a full row of equal scores (hardest tie path).
      const float qv = c.tie ? 0.f : nd(rng) * qs * 0.25f;
      proj[(size_t)t * 640 + 512 + d] = c.tie ? 1.5f : nd(rng) * kkbase;
      q[(size_t)t * 512 + d] = qv;
      q[(size_t)t * 512 + 128 + d] = c.tie ? 0.f : nd(rng) * qs * 0.25f;
      q[(size_t)t * 512 + 256 + d] = c.tie ? 0.f : nd(rng) * qs * 0.25f;
      q[(size_t)t * 512 + 384 + d] = c.tie ? 0.f : nd(rng) * qs * 0.25f;
    }
  }
  for (int t = 0; t < 4; t++)
    for (int d = 0; d < 128; d++)
      ring[(size_t)t * 128 + d] = c.tie ? 1.5f : nd(rng) * 0.8f;
  norm.assign(128, 0.f);
  for (int d = 0; d < 128; d++) norm[d] = c.tie ? 0.f : nd(rng) * 0.02f;
}

// Deterministic "history" fill of the whole physical key buffer so blocks
// below base/4 (already pooled by earlier batches in production) stay finite
// and identical on both paths.
static void fill_history(std::vector<float>& hk, bool tie) {
  std::mt19937 rng(777 ^ (tie ? 12345u : 0u));
  std::normal_distribution<float> nd(0.f, 1.f);
  hk.assign((size_t)NB_MAX * 128, 0.f);
  if (tie) {
    for (auto& v : hk) v = 1.4f;
  } else {
    for (auto& v : hk) v = nd(rng) * 0.6f;
  }
}

static bool run_case(const DCase& c, int budget, int seed) {
  std::vector<float> proj, ring, norm, q, hk;
  fill_case(c, seed, proj, ring, norm, q);
  fill_history(hk, c.tie);
  CK(hipMemcpy(d_proj, proj.data(), proj.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_ring, ring.data(), ring.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_norm, norm.data(), norm.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_keys_con, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_keys_exp, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
  const int* ptab = c.paged ? d_ptab : nullptr;
  const int* dvb = c.dvb ? d_vb : nullptr;
  const int base = c.base;
  int base_v = base;
  CK(hipMemcpy(d_vb, &base_v, 4, hipMemcpyHostToDevice));
  const int nb = (base + c.P) / 4, b0 = base / 4;
  {
    // ---- control: pool (old grid) + gather + t64 + rs/2p select ----
    if (nb > b0)
      k_index_pool_ref<<<nb - b0, 128>>>(
          d_proj, d_norm, d_keys_con, NORM_EPS, ROPE_THETA, base, d_ring, ptab,
          dvb, 0);
    CK(hipGetLastError());
    if (nb > 0) {
      k_ik_gather_ref<<<nb, 128>>>(d_keys_con, ptab, d_kg, nb);
      CK(hipGetLastError());
    }
    CK(hipMemset(d_sc_con, 0x7f, (size_t)c.P * STRIDE * 4));
    k_index_scores_t64<<<index_t64_grid(nb > 0 ? nb : 1, c.P), 256>>>(
        d_q, d_kg, d_sc_con, nb > 0 ? nb : 1, c.P, base);
    CK(hipGetLastError());
    CK(hipMemset(d_sel_con, 0x7f, (size_t)c.P * INDEX_BUDGET * 4));
    if (nb <= 8192)
      k_index_select_rs<true><<<c.P, 256>>>(d_sc_con, nb > 0 ? nb : 1,
                                            d_sel_con, base);
    else
      k_index_select_2p<<<c.P, 256>>>(d_sc_con, nb > 0 ? nb : 1, d_sel_con,
                                      base, ISEL_CAP);
    CK(hipGetLastError());
  }
  {
    // ---- experiment: pool (fixed <<<3>>>) + v9 + pos_comb<<<P>>> ----
    // When dvb != nullptr, pass bogus scalar base (-999999) + full V9_CTAS_CAP
    // grid to prove capture-mode launches ignore host base and skip idle CTAs.
    const int host_base_arg = dvb ? -999999 : base;
    k_index_pool_ref<<<3, 128>>>(d_proj, d_norm, d_keys_exp, NORM_EPS,
                                 ROPE_THETA, host_base_arg, d_ring, ptab, dvb, c.P);
    CK(hipGetLastError());
    CK(hipMemset(d_sc_v9, 0x7f, (size_t)c.P * STRIDE * 4));
    const int ctas = dvb ? V9_CTAS_CAP : std::min(std::max(1, (nb + 31) / 32), V9_CTAS_CAP);
    k_index_scores_v9<<<ctas, 256>>>(d_q, d_keys_exp, d_sc_v9, STRIDE, c.P,
                                     host_base_arg, ptab, dvb);
    CK(hipGetLastError());
    CK(hipMemset(d_sel_exp, 0x7f, (size_t)c.P * INDEX_BUDGET * 4));
    k_index_select_pos_comb<<<c.P, 256>>>(d_sc_v9, STRIDE, d_sel_exp, host_base_arg,
                                          ISEL_CAP, dvb);
    CK(hipGetLastError());
  }
  CK(hipDeviceSynchronize());
  bool ok = true;
  // pooled keys: whole physical buffer byte-equal (valid writes + history +
  // no extra writes from the fixed grid)
  {
    std::vector<unsigned> h0((size_t)NB_MAX * 128), h1((size_t)NB_MAX * 128);
    CK(hipMemcpy(h0.data(), d_keys_con, h0.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), d_keys_exp, h1.size() * 4, hipMemcpyDeviceToHost));
    if (memcmp(h0.data(), h1.data(), h0.size() * 4)) ok = false;
  }
  // scores: valid region only when v9 actually writes (nb > budget)
  if (nb > budget) {
    std::vector<unsigned> h0((size_t)c.P * STRIDE), h1((size_t)c.P * STRIDE);
    CK(hipMemcpy(h0.data(), d_sc_con, h0.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), d_sc_v9, h1.size() * 4, hipMemcpyDeviceToHost));
    for (int t = 0; t < c.P && ok; t++) {
      const int lim = std::min(nb, (base + t + 1) / 4);
      for (int b = 0; b < lim; b++)
        if (h0[(size_t)t * nb + b] != h1[(size_t)t * STRIDE + b]) {
          fprintf(stderr,
                  "  [score] %s P=%d base=%d budget=%d t=%d b=%d: %08x vs %08x\n",
                  c.name, c.P, base, budget, t, b, h0[(size_t)t * nb + b],
                  h1[(size_t)t * STRIDE + b]);
          ok = false;
          break;
        }
    }
  }
  // selections: all P * budget indices byte-equal
  {
    std::vector<int> h0((size_t)c.P * INDEX_BUDGET), h1((size_t)c.P * INDEX_BUDGET);
    CK(hipMemcpy(h0.data(), d_sel_con, h0.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(h1.data(), d_sel_exp, h1.size() * 4, hipMemcpyDeviceToHost));
    if (memcmp(h0.data(), h1.data(), h0.size() * 4)) ok = false;
  }
  return ok;
}

static void bench_case(const char* name, int nb, int iters) {
  const int P = 5, base = nb * 4 - P;
  const int budget = 512;
  CK(hipMemcpyToSymbol(HIP_SYMBOL(g_index_budget_d), &budget, 4));
  std::vector<float> proj, ring, norm, q, hk;
  DCase dc{name, P, base, true, false, false};
  fill_case(dc, 4321, proj, ring, norm, q);
  fill_history(hk, false);
  CK(hipMemcpy(d_proj, proj.data(), proj.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_ring, ring.data(), ring.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_norm, norm.data(), norm.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_keys_con, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(d_keys_exp, hk.data(), hk.size() * 4, hipMemcpyHostToDevice));
  std::mt19937 rng(99);
  std::vector<int> hptab(NB_MAX / 64);
  for (size_t i = 0; i < hptab.size(); i++) hptab[i] = (int)((i + 1025) % hptab.size());
  CK(hipMemcpy(d_ptab, hptab.data(), hptab.size() * 4, hipMemcpyHostToDevice));
  const int b0 = base / 4;
  auto control = [&] {
    k_index_pool_ref<<<nb - b0, 128>>>(d_proj, d_norm, d_keys_con, NORM_EPS,
                                       ROPE_THETA, base, d_ring, d_ptab, nullptr, 0);
    k_ik_gather_ref<<<nb, 128>>>(d_keys_con, d_ptab, d_kg, nb);
    k_index_scores_t64<<<index_t64_grid(nb, P), 256>>>(d_q, d_kg, d_sc_con, nb, P, base);
    k_index_select_2p<<<P, 256>>>(d_sc_con, nb, d_sel_con, base, ISEL_CAP);
  };
  auto experiment = [&] {
    k_index_pool_ref<<<3, 128>>>(d_proj, d_norm, d_keys_exp, NORM_EPS,
                                 ROPE_THETA, base, d_ring, d_ptab, nullptr, P);
    const int ctas = std::min(std::max(1, (nb + 31) / 32), V9_CTAS_CAP);
    k_index_scores_v9<<<ctas, 256>>>(d_q, d_keys_exp, d_sc_v9, STRIDE, P, base,
                                     d_ptab, nullptr);
    k_index_select_pos_comb<<<P, 256>>>(d_sc_v9, STRIDE, d_sel_exp, base,
                                        ISEL_CAP, nullptr);
  };
  const float mo = time_ms(control, iters), mn = time_ms(experiment, iters);
  printf("  %-10s nb=%-6d P=%d: control %7.3f ms/layer  v9 %7.3f ms/layer  x%.2f  (12 layers: %.2f vs %.2f ms)\n",
         name, nb, P, mo, mn, mo / mn, mo * 12, mn * 12);
}

int main(int argc, char** argv) {
  int iters = 12;
  bool quick = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = atoi(argv[++i]);
    else if (a == "--quick") quick = true;
  }
  alloc_buffers();
  const int bases[] = {100, 2046, 2047, 2048, 8190, 32765, 65533, 262135};
  const int Ps[] = {1, 2, 4, 5, 8, 9};
  const int nbase = (int)(sizeof(bases) / sizeof(bases[0]));
  const int nP = (int)(sizeof(Ps) / sizeof(Ps[0]));
  int total = 0, passed = 0;
  for (int bi = 0; bi < 2; bi++) {
    const int budget = bi == 0 ? 512 : 1024;
    CK(hipMemcpyToSymbol(HIP_SYMBOL(g_index_budget_d), &budget, 4));
    printf("== budgets: %d\n", budget);
    for (int pj = 0; pj < nP; pj++) {
      const int P = Ps[pj];
      for (int k = 0; k < nbase; k++) {
        const int base = bases[k];
        if (quick && base > 32765) continue;
        for (int pg = 0; pg < 2; pg++) {
          for (int db = 0; db < 2; db++) {
            DCase c{"sweep", P, base, pg == 1, db == 1, false};
            char tag[160];
            snprintf(tag, sizeof tag, "b=%d P=%d base=%d %s %s",
                     budget, P, base, pg ? "paged" : "unpg",
                     db ? "dvb" : "host");
            total++;
            const bool ok = run_case(c, budget, 1000 * bi + 13 * pj + 7 * k + 3 * pg + db);
            passed += ok;
            if (!ok) {
              printf("  [FAIL] %s\n", tag);
              g_fail = 1;
            }
          }
        }
      }
    }
  }
  // tie-heavy rows across the n <= 8192 / n > 8192 boundary
  {
    const int budget = 512;
    CK(hipMemcpyToSymbol(HIP_SYMBOL(g_index_budget_d), &budget, 4));
    const int tbase[] = {32760, 32765, 65533};
    printf("== tie-heavy\n");
    for (int k = 0; k < 3; k++) {
      DCase c{"ties", 9, tbase[k], true, true, true};
      char tag[80];
      snprintf(tag, sizeof tag, "ties P=9 base=%d paged dvb", tbase[k]);
      total++;
      const bool ok = run_case(c, budget, 9000 + k);
      passed += ok;
      if (!ok) { printf("  [FAIL] %s\n", tag); g_fail = 1; }
    }
  }
  printf("== bench (paged P=5, %d-layer equivalence)\n", iters);
  bench_case("65K", 16384, iters);
  bench_case("256K", 65536, iters);
  free_buffers();
  printf("INDEX_BATCH_DEV TEST: %s (%d/%d cases passed)\n",
         g_fail ? "FAIL" : "PASS", passed, total);
  return g_fail;
}
