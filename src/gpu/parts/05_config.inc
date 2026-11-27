// ---------------- config (matches ref.cpp / config.json) --------------------
#include "../../rope.h"

__device__ double g_rope_tab[64];
__device__ float g_rope_mscale;

struct Cfg {
  int d = 2560;
  int layers = 48;
  int branches = 4;
  int gdn_hk = 16, gdn_dk = 128;
  int gdn_hv = 48, gdn_dv = 128;
  int gdn_conv = 4;
  int qsa_hq = 24, qsa_dh = 256;
  int qsa_hkv = 2;
  int rotary_dim = 64;
  int gr_rank = 320;
  int experts = 512, topk = 10, moe_mid = 640;
  float norm_eps = 1e-6f;
  double rope_theta = 1e7;
  RopeConfig rope;
  int vocab = 248320;
};
static Cfg g_cfg;

enum class KvType { F32, BF16, F16, Q8 };
static KvType kv_type_env() {
  const char* e = getenv("QWENOX_KV_TYPE");
  if (!e || !*e)
    return getenv("QWENOX_QSA_KV_BF16") ? KvType::BF16 : KvType::F32;
  if (!strcmp(e, "bf16")) return KvType::BF16;
  if (!strcmp(e, "fp16") || !strcmp(e, "f16")) return KvType::F16;
  if (!strcmp(e, "fp32") || !strcmp(e, "f32")) return KvType::F32;
  if (!strcmp(e, "q8") || !strcmp(e, "q8_0")) return KvType::Q8;
  throw std::runtime_error("QWENOX_KV_TYPE must be bf16, fp16, fp32, or q8");
}

// Native KV format: symmetric int8, 32 consecutive dimensions per group,
// independent K/V scales. Every token owns all its scales: appending or
// rejecting a draft cannot change the quantization of an accepted prefix.
struct KvQ8Block {
  __half scale;
  int8_t q[32];
};
static_assert(sizeof(KvQ8Block) == 34, "Q8 KV block layout");
static constexpr size_t KV_Q8_ROW_BYTES = 16 * sizeof(KvQ8Block);
// One layer's logical BF16 K + transposed V workspace, reused across layers.
// Keep this gate shared with the Windows arena estimate.
static bool q8_prefill_expand_env() {
  const char* e = getenv("QWENOX_Q8_PREFILL_EXPAND");
  return kv_type_env() == KvType::Q8 && !(e && !strcmp(e, "0")) &&
         getenv("QWENOX_QSA_WMMA") && getenv("QWENOX_QSA_WMMA_BTV") &&
         !getenv("QWENOX_QSA_DENSE") && !getenv("QWENOX_QSA_LOOP") &&
         !getenv("QWENOX_QSA_GLOBAL_V");
}
static int q8_prefill_min_env() {
  const char* e = getenv("QWENOX_Q8_PREFILL_MIN");
  return e ? std::max(1, atoi(e)) : 256;
}
static int parse_nonneg_int_env(const char* name, int defval) {
  const char* e = getenv(name);
  if (!e || !*e) return defval;
  errno = 0;
  char* end = nullptr;
  long long v = strtoll(e, &end, 10);
  if (end == e) return defval;
  while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
  if (*end != '\0') return defval;
  if (errno == ERANGE) return v < 0 ? 0 : INT_MAX;
  if (v <= 0) return 0;
  return v > INT_MAX ? INT_MAX : (int)v;
}
static int q8_prefill_ratio_env() {
  return parse_nonneg_int_env("QWENOX_Q8_PREFILL_RATIO", 72);  // 0 = legacy fixed min only
}
// Tight upper bound on base+P where P >= (base+P)/ratio can hold for P <= bc.
// Integer division (base+P)/ratio <= bc  <=>  base+P <= (bc+1)*ratio - 1.
static size_t q8_prefill_expand_rows(size_t mc, size_t bc, int ratio) {
  const size_t full = (mc + 3) & ~(size_t)3;
  if (ratio <= 0 || bc == 0) return full;
  const uint64_t r = (uint64_t)ratio;
  const uint64_t b1 = (uint64_t)bc + 1;
  if (b1 > UINT64_MAX / r) return full;
  const uint64_t max_n = b1 * r - 1;
  const uint64_t aligned = (max_n + 3) & ~(uint64_t)3;
  if (aligned >= (uint64_t)full) return full;
  return std::max<size_t>(4, (size_t)aligned);
}
static int ckpt_min_gap_env() {
  return parse_nonneg_int_env("QWENOX_CKPT_MIN_GAP", 64);  // 0 = legacy no debounce
}
static size_t kv_format_row_bytes(int format) {
  // Snapshot tags are encodings, not element sizes: 16 distinguishes FP16
  // from the established BF16 tag 2 while retaining the same row size.
  return format == 8 ? KV_Q8_ROW_BYTES : (size_t)512 * (format == 16 ? 2 : format);
}
static int g_index_budget = 512;
static int g_index_tokens = 2048;
static int g_index_first = 2051;
static int g_index_sparse = 2052;
static hipStream_t g_str = nullptr;  // capture stream during graph build, else default
// D1b: >0 while the GPU is lent out mid-prefill-chunk; during the window only
// light rounds (chunks of at most QWENOX_CONC_RMAX rows) may start on it.
static std::atomic<int> g_borrow_light{0};

static bool is_qsa(int layer) { return layer % 4 == 3; }
// QWENOX_TURN_PROF diagnostics fed by the batched verify (40_model.inc
// prefill_chunk_vseg), printed with the [turnprof] line (51_host_cfg.inc).
static double g_vseg_ple_ms = 0;  // host time in the per-segment PLE gathers
static double g_vseg_pleh_ms = 0;  // PLE gather spawn -> done (batched verify)
static long g_vseg_rows = 0, g_vseg_calls = 0;
static double g_vseg_enq_ms = 0;  // host enqueue time of batched verifies

