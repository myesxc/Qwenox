// tools/gdn_conv_prep_test.cu - WP3-2 GDN small-batch verify-prep fusion test
//
// Compares the spec-verify 5-kernel sequence
//   k_gdn_conv_l2n_b -> k_convst_snap -> k_convst_update -> k_gdn_gates
//   -> k_gdn_rowsave
// against the single fused k_gdn_verify_prep / gdn_verify_prep_launch for
// P in {1,2,3,4,5,8,9,16}, requiring 100% 0-ULP bit equality on all five
// output buffers (convb, csnap, updated convst, in-place g48b/beta48b, grow),
// then times the 36-GDN-layer cumulative cost and prints the speedup.
//
// The GPU path #includes the production sources (20_kernels_gemv.inc and
// 25_kernels_gdn.inc) and calls the real gdn_verify_prep_launch and the real
// 5-kernel sequence directly instead of carrying kernel copies in this file.
// The CPU path (GDNPREP_CPU) keeps its own scalar mirrors so it can run with
// a plain C++17 host compiler and no HIP toolchain.
//
// Build (GPU):   hipcc -O3 --offload-arch=gfx1151 -o build/gdn_conv_prep_test \
//                  tools/gdn_conv_prep_test.cu
// Run (GPU):     build/gdn_conv_prep_test [reps=10]   last line: GDNPREP TEST:
//                  PASS / FAIL
// Build (CPU):   <c++17 compiler> -O2 -DGDNPREP_CPU -ffp-contract=off \
//                  -o build/gdn_conv_prep_test_cpu tools/gdn_conv_prep_test.cu
// Run (CPU):     build/gdn_conv_prep_test_cpu        last line: GDNPREP CPU:
//                  PASS / FAIL   (host-only mirror; no HIP/GPU required)

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kQKV = 10240;   // total channels per GDN row
constexpr int kPmax = 16;     // kGdnPrepFuseMaxP
constexpr int kNGdn = 36;     // GDN layers (48-layer model: layers - layers/4)
constexpr int kPset[] = {1, 2, 3, 4, 5, 8, 9, 16};
constexpr size_t kCSnapRS = (size_t)3 * kQKV * 8;  // padded t-stride for csnap
constexpr size_t kGrowRS = (size_t)4 * 8288;       // padded t-stride for grow

static void gen_host_data(std::vector<float>& hq, std::vector<float>& hw,
                          std::vector<float>& hcon, std::vector<float>& hg,
                          std::vector<float>& hb, std::vector<float>& hA,
                          std::vector<float>& hdt) {
  std::mt19937 rng(20261125u);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  hq.resize((size_t)kPmax * kQKV);
  hw.resize((size_t)kQKV * 4);
  hcon.resize((size_t)3 * kQKV);
  hg.resize((size_t)kPmax * 48);
  hb.resize((size_t)kPmax * 48);
  hA.resize(48);
  hdt.resize(48);
  for (size_t i = 0; i < hq.size(); ++i) hq[i] = 2.5f * u(rng);
  for (int t : {4, 11})  // a couple of extreme rows
    for (int c = 0; c < kQKV; ++c)
      hq[(size_t)t * kQKV + c] *= (t == 11 ? 300.f : 1e-4f);
  for (size_t i = 0; i < hw.size(); ++i) hw[i] = 0.6f * u(rng);
  for (size_t i = 0; i < hcon.size(); ++i) hcon[i] = 2.f * u(rng);
  for (size_t i = 0; i < hg.size(); ++i) hg[i] = 0.8f * u(rng);
  hg[0] = 30.f;  // force the softplus sp > 20 clamp branch
  for (size_t i = 0; i < hb.size(); ++i) hb[i] = 1.5f * u(rng);
  for (size_t i = 0; i < hA.size(); ++i) hA[i] = -3.f - 1.5f * fabsf(u(rng));
  for (size_t i = 0; i < hdt.size(); ++i) hdt[i] = 1.5f * u(rng);
}

// Report per-buffer byte mismatch counts on a buffer pair.
static bool check_bytes(const void* a, const void* b, size_t bytes,
                        const char* name, size_t* out) {
  const unsigned char* pa = (const unsigned char*)a;
  const unsigned char* pb = (const unsigned char*)b;
  size_t n = 0;
  for (size_t i = 0; i < bytes; ++i) n += pa[i] != pb[i];
  if (out) *out = n;
  if (n) std::fprintf(stderr, "  %s byte mismatch = %zu\n", name, n);
  return n == 0;
}

}  // namespace

#ifdef GDNPREP_CPU

// ========================= CPU-only mirror harness ==========================
// Scalar float mirrors of the exact kernel FP order. Both mirrors run through
// the same libm, so any divergence immediately means the fused reordering
// lost an input or changed an op sequence. rsqrtf is not guaranteed on host
// libm; define one local helper used by both mirrors.
namespace {

static float crsqrtf(float x) { return 1.f / sqrtf(x); }

// Mirror of the 5-kernel sequence (k_gdn_conv_l2n_b -> snap -> update ->
// gates -> rowsave).
static void cpu_seq_all(const float* qkvb, const float* cw, float* convst,
                        float* convb, float* csnap, size_t csnap_rs, float* g48,
                        float* beta, const float* Alog, const float* dtb,
                        float* grow, size_t grow_rs, int P, float qscale) {
  const int QKV = kQKV;
  // [1] conv + silu + q/k l2norm (mirror gdn_conv_l2n_body)
  float o[32][4];
  int ch[32];
  for (int t = 0; t < P; t++) {
    for (int b = 0; b < 10; b++) {
      for (int w = 0; w < 8; w++) {
        const int slice = b * 8 + w;
        for (int lane = 0; lane < 32; lane++) ch[lane] = slice * 128 + lane * 4;
        for (int lane = 0; lane < 32; lane++) {
          const int base = ch[lane];
          float a[4];
          for (int k = 0; k < 4; k++)
            a[k] = cw[(base + k) * 4 + 3] * qkvb[(size_t)t * QKV + base + k];
          for (int j = 0; j < 3; j++) {
            const int tt = t - 3 + j;
            const float* src = tt >= 0 ? qkvb + (size_t)tt * QKV + base
                                       : convst + (size_t)(tt + 3) * QKV + base;
            for (int k = 0; k < 4; k++) a[k] += cw[(base + k) * 4 + j] * src[k];
          }
          for (int k = 0; k < 4; k++) o[lane][k] = a[k] / (1.f + expf(-a[k]));
        }
        if (slice < 32) {  // q/k heads: same 32-lane shfl-down tree
          float s[4][32];
          for (int lane = 0; lane < 32; lane++)
            for (int k = 0; k < 4; k++) s[k][lane] = o[lane][k] * o[lane][k];
          for (int d = 16; d >= 1; d >>= 1) {
            for (int lane = 0; lane < 32; lane++)
              for (int k = 0; k < 4; k++)
                s[k][lane] += s[k][lane + (lane + d < 32 ? d : 0)];
          }
          const float tot = (s[0][0] + s[2][0]) + (s[1][0] + s[3][0]);
          const float inv = crsqrtf(tot + 1e-6f);
          for (int lane = 0; lane < 32; lane++)
            for (int k = 0; k < 4; k++)
              o[lane][k] = (slice < 16) ? o[lane][k] * inv * qscale
                                        : o[lane][k] * inv;
        }
        for (int lane = 0; lane < 32; lane++)
          for (int k = 0; k < 4; k++)
            convb[(size_t)t * QKV + ch[lane] + k] = o[lane][k];
      }
    }
  }
  // [2] conv state snapshot (mirror convst_snap_body; NEW state after row t)
  for (int t = 0; t < P; t++) {
    for (int c = 0; c < QKV; c++) {
      float* out = csnap + (size_t)t * csnap_rs + c;
      out[0] = t >= 2   ? qkvb[(size_t)(t - 2) * QKV + c]
               : t == 1 ? convst[2 * QKV + c]
                        : convst[QKV + c];
      out[QKV] = t >= 1 ? qkvb[(size_t)(t - 1) * QKV + c] : convst[2 * QKV + c];
      out[2 * QKV] = qkvb[(size_t)t * QKV + c];
    }
  }
  // [3] convstate update (mirror convst_update_body)
  for (int c = 0; c < QKV; c++) {
    const float o1 = convst[QKV + c], o2 = convst[2 * QKV + c];
    const float n2 = qkvb[(size_t)(P - 1) * QKV + c];
    const float n1 = P >= 2 ? qkvb[(size_t)(P - 2) * QKV + c] : o2;
    const float n0 = P >= 3 ? qkvb[(size_t)(P - 3) * QKV + c]
                            : (P == 2 ? o2 : o1);
    convst[c] = n0;
    convst[QKV + c] = n1;
    convst[2 * QKV + c] = n2;
  }
  // [4] gates (mirror k_gdn_gates, in place)
  for (int t = 0; t < P; t++) {
    for (int h = 0; h < 48; h++) {
      float sp = g48[(size_t)t * 48 + h] + dtb[h];
      sp = sp > 20.f ? sp : log1pf(expf(sp));
      const float g = -expf(Alog[h]) * sp;
      const float bv = 1.f / (1.f + expf(-beta[(size_t)t * 48 + h]));
      g48[(size_t)t * 48 + h] = g;
      beta[(size_t)t * 48 + h] = bv;
    }
  }
  // [5] rowsave (mirror k_gdn_rowsave)
  for (int t = 0; t < P; t++) {
    float* d = grow + (size_t)t * grow_rs;
    for (int c = 0; c < 2048; c++)
      for (int k = 0; k < 4; k++)
        d[c * 4 + k] = convb[(size_t)t * QKV + 2048 + c * 4 + k];
    for (int h = 0; h < 48; h++) {
      d[8192 + h] = g48[(size_t)t * 48 + h];
      d[8240 + h] = beta[(size_t)t * 48 + h];
    }
  }
}

// Mirror of the fused kernel: blocks 0..9 hold the channel slices (each thread
// = 4 channels with a rolling 3-row history + a 32-lane warp per 128-dim head),
// block 10 does the gates and grow gate rows.
static void cpu_fused_all(const float* qkvb, const float* cw, float* convst,
                          float* convb, float* csnap, size_t csnap_rs, float* g48,
                          float* beta, const float* Alog, const float* dtb,
                          float* grow, size_t grow_rs, int P, float qscale) {
  const int QKV = kQKV;
  // block 10: gates + rowsave gate rows
  for (int h = 0; h < 48; h++) {
    for (int t = 0; t < P; t++) {
      const float a0 = g48[(size_t)t * 48 + h];
      const float b0 = beta[(size_t)t * 48 + h];
      float sp = a0 + dtb[h];
      sp = sp > 20.f ? sp : log1pf(expf(sp));
      const float g = -expf(Alog[h]) * sp;
      const float bv = 1.f / (1.f + expf(-b0));
      g48[(size_t)t * 48 + h] = g;
      beta[(size_t)t * 48 + h] = bv;
      grow[(size_t)t * grow_rs + 8192 + h] = g;
      grow[(size_t)t * grow_rs + 8240 + h] = bv;
    }
  }
  // blocks 0..9: per (block, warp) pass with a 32-lane rolling history
  float o[32][4];
  float h0[32][4], h1[32][4], h2[32][4], xv[32][4];
  for (int b = 0; b < 10; b++) {
    for (int w = 0; w < 8; w++) {
      const int tid0 = w * 32;
      for (int lane = 0; lane < 32; lane++) {
        const int c4 = b * 1024 + (tid0 + lane) * 4;
        for (int k = 0; k < 4; k++) {
          h0[lane][k] = convst[c4 + k];
          h1[lane][k] = convst[QKV + c4 + k];
          h2[lane][k] = convst[2 * QKV + c4 + k];
        }
      }
      for (int t = 0; t < P; t++) {
        for (int lane = 0; lane < 32; lane++) {
          const int c4 = b * 1024 + (tid0 + lane) * 4;
          for (int k = 0; k < 4; k++)
            xv[lane][k] = qkvb[(size_t)t * QKV + c4 + k];
        }
        for (int lane = 0; lane < 32; lane++) {
          const int c4 = b * 1024 + (tid0 + lane) * 4;
          float a[4];
          for (int k = 0; k < 4; k++) a[k] = cw[(c4 + k) * 4 + 3] * xv[lane][k];
          for (int k = 0; k < 4; k++) a[k] += cw[(c4 + k) * 4 + 0] * h0[lane][k];
          for (int k = 0; k < 4; k++) a[k] += cw[(c4 + k) * 4 + 1] * h1[lane][k];
          for (int k = 0; k < 4; k++) a[k] += cw[(c4 + k) * 4 + 2] * h2[lane][k];
          for (int k = 0; k < 4; k++) o[lane][k] = a[k] / (1.f + expf(-a[k]));
        }
        if (b < 4) {
          float s[4][32];
          for (int lane = 0; lane < 32; lane++)
            for (int k = 0; k < 4; k++) s[k][lane] = o[lane][k] * o[lane][k];
          for (int d = 16; d >= 1; d >>= 1)
            for (int lane = 0; lane < 32; lane++)
              for (int k = 0; k < 4; k++)
                s[k][lane] += s[k][lane + (lane + d < 32 ? d : 0)];
          const float tot = (s[0][0] + s[2][0]) + (s[1][0] + s[3][0]);
          const float inv = crsqrtf(tot + 1e-6f);
          for (int lane = 0; lane < 32; lane++)
            for (int k = 0; k < 4; k++)
              o[lane][k] = (b < 2) ? o[lane][k] * inv * qscale : o[lane][k] * inv;
        }
        for (int lane = 0; lane < 32; lane++) {
          const int c4 = b * 1024 + (tid0 + lane) * 4;
          for (int k = 0; k < 4; k++) {
            convb[(size_t)t * QKV + c4 + k] = o[lane][k];
            if (b >= 2)
              grow[(size_t)t * grow_rs + (c4 - 2048) + k] = o[lane][k];
            // csnap new-state rows == (h1, h2, xv) before the history shift
            csnap[(size_t)t * csnap_rs + c4 + k] = h1[lane][k];
            csnap[(size_t)t * csnap_rs + QKV + c4 + k] = h2[lane][k];
            csnap[(size_t)t * csnap_rs + 2 * QKV + c4 + k] = xv[lane][k];
            h0[lane][k] = h1[lane][k];
            h1[lane][k] = h2[lane][k];
            h2[lane][k] = xv[lane][k];
          }
        }
      }
      // convst write-back (mirror convst_update_body); old rows 1,2 are still
      // intact here because convst is only written at the end of this pass.
      for (int lane = 0; lane < 32; lane++) {
        const int c4 = b * 1024 + (tid0 + lane) * 4;
        for (int k = 0; k < 4; k++) {
          const float o1 = convst[QKV + c4 + k], o2 = convst[2 * QKV + c4 + k];
          const float n0 = (P >= 3) ? h0[lane][k] : (P == 2 ? o2 : o1);
          const float n1 = (P >= 2) ? h1[lane][k] : o2;
          const float n2 = h2[lane][k];
          convst[c4 + k] = n0;
          convst[QKV + c4 + k] = n1;
          convst[2 * QKV + c4 + k] = n2;
        }
      }
    }
  }
}

static int run_cpu() {
  const float qscale = 1.f / sqrtf(128.f);
  std::vector<float> hq, hw, hcon, hg, hb, hA, hdt;
  gen_host_data(hq, hw, hcon, hg, hb, hA, hdt);
  bool ok = true;
  for (int P : kPset) {
    std::vector<float> cbR((size_t)P * kQKV), cbG((size_t)P * kQKV);
    std::vector<float> snR((size_t)P * kCSnapRS), snG((size_t)P * kCSnapRS);
    std::vector<float> stR(3 * kQKV), stG(3 * kQKV);
    std::vector<float> gR((size_t)P * 48), gG((size_t)P * 48);
    std::vector<float> bR((size_t)P * 48), bG((size_t)P * 48);
    std::vector<float> grR((size_t)P * kGrowRS), grG((size_t)P * kGrowRS);
    const auto init = [&](std::vector<float>& cb, std::vector<float>& sn,
                          std::vector<float>& st, std::vector<float>& g,
                          std::vector<float>& b, std::vector<float>& gr) {
      std::fill(cb.begin(), cb.end(), 0xCD);
      std::fill(sn.begin(), sn.end(), 0xCD);
      std::fill(gr.begin(), gr.end(), 0xCD);
      std::copy(hcon.begin(), hcon.end(), st.begin());
      std::copy(hg.begin(), hg.begin() + (size_t)P * 48, g.begin());
      std::copy(hb.begin(), hb.begin() + (size_t)P * 48, b.begin());
    };
    init(cbR, snR, stR, gR, bR, grR);
    init(cbG, snG, stG, gG, bG, grG);
    cpu_seq_all(hq.data(), hw.data(), stR.data(), cbR.data(), snR.data(),
                kCSnapRS, gR.data(), bR.data(), hA.data(), hdt.data(),
                grR.data(), kGrowRS, P, qscale);
    cpu_fused_all(hq.data(), hw.data(), stG.data(), cbG.data(), snG.data(),
                  kCSnapRS, gG.data(), bG.data(), hA.data(), hdt.data(),
                  grG.data(), kGrowRS, P, qscale);
    size_t cb = ~0u, sn = ~0u, st = ~0u, g = ~0u, b = ~0u, gr = ~0u;
    const bool o =
        check_bytes(cbR.data(), cbG.data(), cbR.size() * 4, "convb", &cb) &
        check_bytes(snR.data(), snG.data(), snR.size() * 4, "csnap", &sn) &
        check_bytes(stR.data(), stG.data(), stR.size() * 4, "convst", &st) &
        check_bytes(gR.data(), gG.data(), gR.size() * 4, "g48", &g) &
        check_bytes(bR.data(), bG.data(), bR.size() * 4, "beta48", &b) &
        check_bytes(grR.data(), grG.data(), grR.size() * 4, "grow", &gr);
    ok &= o;
    std::printf("P=%-2d %s  convb=%zu csnap=%zu convst=%zu g48=%zu beta48=%zu "
                "grow=%zu\n",
                P, o ? "PASS" : "FAIL", cb, sn, st, g, b, gr);
  }
  std::printf("GDNPREP CPU: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

#else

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
// The reference 5-kernel sequence and the fused k_gdn_verify_prep /
// gdn_verify_prep_launch come straight from the production sources, not from
// copies kept in this file: 20_kernels_gemv.inc supplies k_gdn_rowsave,
// convst_snap_body / k_convst_snap and k_gdn_gates; 25_kernels_gdn.inc
// supplies convst_update_body / k_convst_update, gdn_conv_l2n_body /
// k_gdn_conv_l2n_b and the fused gdn_verify_prep_launch. The shims below only
// stub the handful of unrelated engine symbols those two fragments reference
// (same standalone-TU pattern as tools/i4r_gemv_test.cu); the shimmed
// rope/KV/viz kernels are never launched in this file.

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
#include "../src/gpu/parts/25_kernels_gdn.inc"

// ============================ GPU test driver ==============================
namespace {

static int run_gpu(int argc, char** argv) {
  int reps = 10;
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
  const float qscale = 1.f / sqrtf(128.f);
  CK(hipSetDevice(0));

  std::vector<float> hq, hw, hcon, hg, hb, hA, hdt;
  gen_host_data(hq, hw, hcon, hg, hb, hA, hdt);

  float *dqkvb, *dcw, *dAlog, *ddtb;
  float *dCsR, *dCsG;  // convst [3][10240]
  float *dCbR, *dCbG;  // convb  [P][10240]
  float *dSnR, *dSnG;  // csnap  [P][CSNAP_RS]
  float *dGR, *dGG;    // g48    [P][48]
  float *dBR, *dBG;    // beta48 [P][48]
  float *dGrR, *dGrG;  // grow   [P][GROW_RS]
  CK(hipMalloc(&dqkvb, (size_t)kPmax * kQKV * 4));
  CK(hipMalloc(&dcw, (size_t)kQKV * 4 * 4));
  CK(hipMalloc(&dAlog, 48 * 4));
  CK(hipMalloc(&ddtb, 48 * 4));
  CK(hipMalloc(&dCsR, (size_t)3 * kQKV * 4));
  CK(hipMalloc(&dCsG, (size_t)3 * kQKV * 4));
  CK(hipMalloc(&dCbR, (size_t)kPmax * kQKV * 4));
  CK(hipMalloc(&dCbG, (size_t)kPmax * kQKV * 4));
  CK(hipMalloc(&dSnR, (size_t)kPmax * kCSnapRS * 4));
  CK(hipMalloc(&dSnG, (size_t)kPmax * kCSnapRS * 4));
  CK(hipMalloc(&dGR, (size_t)kPmax * 48 * 4));
  CK(hipMalloc(&dGG, (size_t)kPmax * 48 * 4));
  CK(hipMalloc(&dBR, (size_t)kPmax * 48 * 4));
  CK(hipMalloc(&dBG, (size_t)kPmax * 48 * 4));
  CK(hipMalloc(&dGrR, (size_t)kPmax * kGrowRS * 4));
  CK(hipMalloc(&dGrG, (size_t)kPmax * kGrowRS * 4));
  CK(hipMemcpy(dqkvb, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dcw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dAlog, hA.data(), hA.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(ddtb, hdt.data(), hdt.size() * 4, hipMemcpyHostToDevice));

  std::vector<uint32_t> cbR((size_t)kPmax * kQKV), cbG((size_t)kPmax * kQKV);
  std::vector<uint32_t> snR((size_t)kPmax * kCSnapRS), snG((size_t)kPmax * kCSnapRS);
  std::vector<uint32_t> stR(3 * kQKV), stG(3 * kQKV);
  std::vector<uint32_t> gR((size_t)kPmax * 48), gG((size_t)kPmax * 48);
  std::vector<uint32_t> bR((size_t)kPmax * 48), bG((size_t)kPmax * 48);
  std::vector<uint32_t> grR((size_t)kPmax * kGrowRS), grG((size_t)kPmax * kGrowRS);

  bool ok = true;
  hipEvent_t te0, te1;
  CK(hipEventCreate(&te0));
  CK(hipEventCreate(&te1));

  for (int P : kPset) {
    // fresh, identical input state for both paths; identical filler in gaps
    CK(hipMemcpy(dCsR, hcon.data(), (size_t)3 * kQKV * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dCsG, hcon.data(), (size_t)3 * kQKV * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dGR, hg.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dGG, hg.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dBR, hb.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dBG, hb.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
    CK(hipMemset(dCbR, 0xCD, (size_t)kPmax * kQKV * 4));
    CK(hipMemset(dCbG, 0xCD, (size_t)kPmax * kQKV * 4));
    CK(hipMemset(dSnR, 0xCD, (size_t)kPmax * kCSnapRS * 4));
    CK(hipMemset(dSnG, 0xCD, (size_t)kPmax * kCSnapRS * 4));
    CK(hipMemset(dGrR, 0xCD, (size_t)kPmax * kGrowRS * 4));
    CK(hipMemset(dGrG, 0xCD, (size_t)kPmax * kGrowRS * 4));

    // reference: the 5-kernel sequence
    k_gdn_conv_l2n_b<<<dim3(10, P), 256, 0, 0>>>(dqkvb, dcw, dCsR, dCbR, P, kQKV, 16, qscale);
    k_convst_snap<<<P, 512, 0, 0>>>(dqkvb, dCsR, dSnR, P, kQKV, kCSnapRS);
    k_convst_update<<<(kQKV + 255) / 256, 256, 0, 0>>>(dCsR, dqkvb, P, kQKV);
    k_gdn_gates<<<P, 64, 0, 0>>>(dGR, dBR, dAlog, ddtb, dGR, dBR, 48, 48);
    k_gdn_rowsave<<<P, 256, 0, 0>>>(dCbR, dGR, dBR, dGrR, kGrowRS, P);
    // fused: one launch
    gdn_verify_prep_launch(dqkvb, dcw, dCsG, dCbG, dSnG, kCSnapRS, dGG, dBG, dAlog,
                           ddtb, dGrG, kGrowRS, P, qscale, 0);
    CK(hipDeviceSynchronize());

    CK(hipMemcpy(cbR.data(), dCbR, (size_t)P * kQKV * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(cbG.data(), dCbG, (size_t)P * kQKV * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(snR.data(), dSnR, (size_t)P * kCSnapRS * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(snG.data(), dSnG, (size_t)P * kCSnapRS * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(stR.data(), dCsR, (size_t)3 * kQKV * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(stG.data(), dCsG, (size_t)3 * kQKV * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(gR.data(), dGR, (size_t)P * 48 * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(gG.data(), dGG, (size_t)P * 48 * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(bR.data(), dBR, (size_t)P * 48 * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(bG.data(), dBG, (size_t)P * 48 * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(grR.data(), dGrR, (size_t)P * kGrowRS * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(grG.data(), dGrG, (size_t)P * kGrowRS * 4, hipMemcpyDeviceToHost));

    size_t cb = 0, sn = 0, st = 0, g = 0, b = 0, gr = 0;
    const bool c_ok =
        check_bytes(cbR.data(), cbG.data(), (size_t)P * kQKV * 4, "convb", &cb) &
        check_bytes(snR.data(), snG.data(), (size_t)P * kCSnapRS * 4, "csnap", &sn) &
        check_bytes(stR.data(), stG.data(), (size_t)3 * kQKV * 4, "convst", &st) &
        check_bytes(gR.data(), gG.data(), (size_t)P * 48 * 4, "g48", &g) &
        check_bytes(bR.data(), bG.data(), (size_t)P * 48 * 4, "beta48", &b) &
        check_bytes(grR.data(), grG.data(), (size_t)P * kGrowRS * 4, "grow", &gr);
    ok &= c_ok;

    // micro-benchmark: 36-layer cumulative (median of `reps` rounds)
    std::vector<float> to, tf;
    for (int r = 0; r < reps; ++r) {
      float m;
      // Per-iteration stable gating inputs: the in-place k_gdn_gates (and the
      // fused gate rows) would otherwise re-overwrite the same g48/beta rows
      // 36*reps times, letting softplus overflow toward inf/NaN and distort
      // the timings. Reset both paths from the host seeds before each round.
      CK(hipMemcpy(dGR, hg.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
      CK(hipMemcpy(dBR, hb.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
      CK(hipEventRecord(te0, 0));
      for (int L = 0; L < kNGdn; L++) {
        k_gdn_conv_l2n_b<<<dim3(10, P), 256, 0, 0>>>(dqkvb, dcw, dCsR, dCbR, P, kQKV, 16, qscale);
        k_convst_snap<<<P, 512, 0, 0>>>(dqkvb, dCsR, dSnR, P, kQKV, kCSnapRS);
        k_convst_update<<<(kQKV + 255) / 256, 256, 0, 0>>>(dCsR, dqkvb, P, kQKV);
        k_gdn_gates<<<P, 64, 0, 0>>>(dGR, dBR, dAlog, ddtb, dGR, dBR, 48, 48);
        k_gdn_rowsave<<<P, 256, 0, 0>>>(dCbR, dGR, dBR, dGrR, kGrowRS, P);
      }
      CK(hipEventRecord(te1, 0));
      CK(hipEventSynchronize(te1));
      CK(hipEventElapsedTime(&m, te0, te1));
      to.push_back(m);
      CK(hipMemcpy(dGG, hg.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
      CK(hipMemcpy(dBG, hb.data(), (size_t)kPmax * 48 * 4, hipMemcpyHostToDevice));
      CK(hipEventRecord(te0, 0));
      for (int L = 0; L < kNGdn; L++)
        gdn_verify_prep_launch(dqkvb, dcw, dCsG, dCbG, dSnG, kCSnapRS, dGG, dBG,
                               dAlog, ddtb, dGrG, kGrowRS, P, qscale, 0);
      CK(hipEventRecord(te1, 0));
      CK(hipEventSynchronize(te1));
      CK(hipEventElapsedTime(&m, te0, te1));
      tf.push_back(m);
    }
    std::sort(to.begin(), to.end());
    std::sort(tf.begin(), tf.end());
    const float mo = to[reps / 2], mf = tf[reps / 2];
    std::printf("P=%-2d %s  old36=%.4f ms  fuse36=%.4f ms  x%.2f  "
                "(convb=%zu csnap=%zu convst=%zu g48=%zu beta48=%zu grow=%zu)\n",
                P, c_ok ? "PASS" : "FAIL", mo, mf, mo / mf, cb, sn, st, g, b, gr);
    std::fflush(stdout);
  }
  std::printf("GDNPREP TEST: %s\n", ok ? "PASS" : "FAIL");
  CK(hipEventDestroy(te0));
  CK(hipEventDestroy(te1));
  CK(hipFree(dqkvb)); CK(hipFree(dcw)); CK(hipFree(dAlog)); CK(hipFree(ddtb));
  CK(hipFree(dCsR)); CK(hipFree(dCsG));
  CK(hipFree(dCbR)); CK(hipFree(dCbG));
  CK(hipFree(dSnR)); CK(hipFree(dSnG));
  CK(hipFree(dGR)); CK(hipFree(dGG));
  CK(hipFree(dBR)); CK(hipFree(dBG));
  CK(hipFree(dGrR)); CK(hipFree(dGrG));
  return ok ? 0 : 1;
}

}  // namespace
#endif  // GDNPREP_CPU

int main(int argc, char** argv) {
#ifdef GDNPREP_CPU
  (void)argc;
  (void)argv;
  return run_cpu();
#else
  return run_gpu(argc, argv);
#endif
}
