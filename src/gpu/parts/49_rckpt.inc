// parts/49_rckpt.inc — RAM checkpoint tier for KV/state reuse.
//
// Imported by the engine TU (parts/40_model.inc includes it first): pure-CPU
// retention/cadence decision helpers shared with tools/ unit tests.
#include "../prefill_resume_policy.h"
//
// llama.cpp-style PARTIAL_ONLY checkpoints: only the non-rollbackable
// recurrent (GDN) state is stored. The QSA KV/indexer caches are addressed
// by absolute position and stay valid while the checkpoint's tokens remain
// a prefix of the live token stream (m.chist) — that prefix check is the
// validity guard. kvsnap (51_host_cfg.inc) is the self-contained SSD tier:
// slower and sparse, but survives restarts and KV clobbering.
//
// A3 (QWENOX_KV_PAGED): a checkpoint also pins the physical KV pages of its
// prefix (refcount), so it stays valid after the live stream diverges —
// switching back to an earlier conversation remaps its pages instead of
// re-prefilling. Live writes into a shared page copy it first (kv_cow).
// When the page pool runs dry the LRU checkpoint is evicted (evict_one).
//
// B0: the MTP KV/keys are pool layer nqsa, so the pinned pages carry them
// too. A checkpoint taken while the MTP layer is in lockstep (mtp_pos ==
// pos-1, rows [0, pos-1) ingested) also stores the MTP stream state (d_R =
// h_{pos-1}, d_miraw, mtp_pos); restoring it keeps speculation available
// (the cont boundary step pairs d_R with the first new token).

// Image placeholder ids present? A prefix without them is plain text KV:
// set_mrope gives the text before the first image positions {p,p,p}, which
// ensure_rope_cs turns into exactly the plain-RoPE table, so such a prefix
// is reusable by text and vision requests alike, whatever the images.
template <class T>
static bool has_image_tok(const T* t, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (t[i] == 248056 || t[i] == 248057) return true;
  return false;
}

namespace rckpt {

// aggr 10-05: checkpoint state lives in pooled pinned host buffers and is
// captured with hipMemcpyAsync on g_str (stream-ordered: the next segment's
// kernels that overwrite d_S run after the DMA). The old pageable
// std::vector path (resize = 113 MB zero-fill + page faults, then a bounced
// synchronous D2H) cost ~38 ms per save, twice per request on the TTFT path
// (snapshot cut + prompt end). QWENOX_RCKPT_SYNC=1 restores synchronous saves.
struct PinBuf {
  float* p = nullptr;
  size_t n = 0;
  PinBuf() = default;
  PinBuf(const PinBuf&) = delete;
  PinBuf& operator=(const PinBuf&) = delete;
  PinBuf(PinBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  PinBuf& operator=(PinBuf&& o) noexcept {
    if (this != &o) {
      put();
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  ~PinBuf() { put(); }
  bool get(size_t cnt);
  void put();
  float* data() const { return p; }
  size_t size() const { return n; }
  bool empty() const { return n == 0; }
};
// Pool of free pinned buffers. hipHostMalloc of the 113 MB S buffer costs
// ~20 ms (plus first-touch), the DMA itself 1.4 ms, so prewarm() fills the
// pool from a background thread at serve start.
static std::mutex g_pool_mu;
static std::vector<std::pair<float*, size_t>>& pin_pool() {
  static std::vector<std::pair<float*, size_t>> v;
  return v;
}
static size_t g_pool_per_size = 10;
bool PinBuf::get(size_t cnt) {
  put();
  {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    auto& pool = pin_pool();
    for (size_t i = 0; i < pool.size(); i++)
      if (pool[i].second == cnt) {
        p = pool[i].first;
        n = cnt;
        pool.erase(pool.begin() + (long)i);
        return true;
      }
  }
  void* q = nullptr;
  if (hipHostMalloc(&q, cnt * 4, hipHostMallocDefault) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  p = (float*)q;
  n = cnt;
  return true;
}
void PinBuf::put() {
  if (!p) return;
  {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    auto& pool = pin_pool();
    size_t same = 0;
    for (auto& e : pool) same += e.second == n;
    if (same < g_pool_per_size) {
      pool.push_back({p, n});
      p = nullptr;
    }
  }
  if (p) (void)hipHostFree(p);
  p = nullptr;
  n = 0;
}
static bool d2h(PinBuf& b, const void* src, size_t cnt) {
  static const bool sync = getenv("QWENOX_RCKPT_SYNC") != nullptr;
  if (!b.get(cnt)) return false;
  if (sync) return hipMemcpy(b.p, src, cnt * 4, hipMemcpyDeviceToHost) == hipSuccess;
  return hipMemcpyAsync(b.p, src, cnt * 4, hipMemcpyDeviceToHost, g_str) == hipSuccess;
}

struct Ck {
  std::vector<int> toks;  // tokens covered; restore sets hist/chist to this
  int pos = 0, ringpos = 0;
  PinBuf s, convst, ring, iraw;  // pinned host copies, ~118 MB total
  std::vector<int> pages;  // A3: pinned KV pages for rows [0, pos) (paged only)
  bool prot = false;       // B2: the single protected long-prefix/retry point.
                           // Survives LRU churn first; KV-pool pressure may
                           // still evict it as the last resort.
  bool mtp_ok = false;     // B0: MTP state below is valid (lockstep at save)
  int mtp_pos = 0;
  PinBuf mR, miraw;  // d_R (h_{pos-1}), d_miraw
  // M-RoPE guard (KVS2 meta semantics): placeholder ids are pixel-agnostic,
  // so a vision checkpoint only matches the same grids and patch hash. A
  // checkpoint without image tokens is saved as text (mrope false) and
  // matches any request.
  bool mrope = false;
  int rope_delta = 0;
  uint64_t img_hash = 0;
  std::vector<std::array<int, 3>> grids;
};

static const size_t g_cap = [] {
  const char* v = getenv("QWENOX_RCKPT_MAX");
  return v ? (size_t)std::max(0, atoi(v)) : 8;
}();
static const bool g_on = [] {
  const char* v = getenv("QWENOX_RCKPT");
  return g_cap != 0 && (!v || atoi(v) != 0);
}();
static const size_t g_min_tokens = [] {
  const char* v = getenv("QWENOX_RCKPT_MIN");
  return v ? (size_t)atol(v) : 4096;
}();
// B2: a checkpoint covering at least this many tokens is a long-prefix/retry
// candidate and claims the single protected slot (long threshold, default
// 65536). QWENOX_RCKPT_RESUME_MIN, matching the cadence default.
static const size_t g_long_min = [] {
  const char* v = getenv("QWENOX_RCKPT_RESUME_MIN");
  return v ? (size_t)std::max<long long>(0, atoll(v)) : 65536;
}();
static std::deque<Ck> g_list;  // front = oldest
static GpuModel* g_m = nullptr;  // set on the first save
static bool g_pin = false;       // A3: checkpoints own their KV pages

static void release(Ck& ck) {
  if (g_m && !ck.pages.empty()) g_m->kv_unpin(ck.pages);
  if (ck.prot)
    fprintf(stderr, "[rckpt] released protected %zu-token checkpoint (%zu pages)\n",
            ck.toks.size(), ck.pages.size());
  ck.pages.clear();
}
// Drop the entry at `i` (releases its pinned KV pages, then erases).
static void release_drop_at(size_t i) {
  release(g_list[i]);
  g_list.erase(g_list.begin() + (long)i);
}
// prot flags as a dense char array for the pure-CPU policy helpers.
static std::vector<char> prot_flags() {
  std::vector<char> v(g_list.size(), 0);
  for (size_t i = 0; i < g_list.size(); i++) v[i] = (char)(g_list[i].prot ? 1 : 0);
  return v;
}
// Shrink below g_cap: LRU normal checkpoints first; the protected long-prefix
// point is a last resort only (it cannot normally exceed the cap on its own).
static void shrink_cap() {
  while (g_list.size() > g_cap) {
    const std::vector<char> prot = prot_flags();
    bool fb = false;
    const size_t i = qwenox::resume_policy::evict_lru_index(prot.data(),
                                                            prot.size(), &fb);
    if (i == (size_t)-1) break;  // empty (only reachable when g_cap == 0)
    fprintf(stderr,
            "[rckpt] cap evicted %s%zu-token checkpoint (total %zu/%zu)\n",
            g_list[i].prot ? "protected " : "", g_list[i].toks.size(),
            g_list.size(), g_cap);
    release_drop_at(i);
  }
}
// Pool pressure (called from GpuModel::kv_reserve / kv_cow): drop the LRU
// checkpoint. Its GDN state goes too — a checkpoint without KV is useless.
// LRU normal points go first; only under real pressure does the protected
// long-prefix point fall back, and even then as the last resort, with the
// eviction reason logged.
static bool evict_one(GpuModel&) {
  if (g_list.empty()) return false;
  const std::vector<char> prot = prot_flags();
  bool fb = false;
  const size_t i = qwenox::resume_policy::evict_lru_index(prot.data(),
                                                          prot.size(), &fb);
  if (i == (size_t)-1) return false;
  fprintf(stderr,
          "[kvpage] rckpt evicted (%zu tokens, %zu pages) for pool space%s\n",
          g_list[i].toks.size(), g_list[i].pages.size(),
          g_list[i].prot
              ? " — protected long-prefix checkpoint (last resort)"
              : " — LRU normal checkpoint first");
  release_drop_at(i);
  return true;
}

static uint64_t hash_toks(const std::vector<int>& t) {
  uint64_t h = 1469598103934665603ULL;
  for (int v : t) {
    h ^= (uint32_t)v;
    h *= 1099511628211ULL;
  }
  return h;
}

static bool prefix_of(const std::vector<int>& t,
                      const std::vector<int64_t>& full) {
  if (t.size() > full.size()) return false;
  for (size_t i = 0; i < t.size(); i++)
    if (full[i] != t[i]) return false;
  return true;
}
static bool prefix_of(const std::vector<int>& t,
                      const std::vector<int>& full) {
  if (t.size() > full.size()) return false;
  for (size_t i = 0; i < t.size(); i++)
    if (full[i] != t[i]) return false;
  return true;
}

// Publish only after capture succeeded. This also runs for a deduplicated
// checkpoint: a former full-prompt save may now be a retry prefix of a longer
// request and must acquire the same retention priority as a newly captured one.
static bool retain_and_push(Ck&& ck, bool retry) {
  const std::vector<int> saved_toks = ck.toks;
  const bool saved_mrope = ck.mrope;
  const uint64_t saved_img = ck.img_hash;
  if (retry) {
    const std::vector<char> prot = prot_flags();
    bool old_prefix = false;
    bool old_superset = false;
    for (size_t i = 0; i < g_list.size(); ++i)
      if (g_list[i].prot) {
        old_prefix = g_list[i].toks.size() < ck.toks.size() &&
                     prefix_of(g_list[i].toks, ck.toks);
        old_superset = ck.toks.size() < g_list[i].toks.size() &&
                       prefix_of(ck.toks, g_list[i].toks);
        break;
      }
    if (!old_superset) {
      const qwenox::resume_policy::ProtectAction act =
          qwenox::resume_policy::protect_slot(prot.data(), prot.size(),
                                             g_long_min, ck.toks.size(), old_prefix);
      if (act.drop >= 0) release_drop_at((size_t)act.drop);
      if (act.demote >= 0) g_list[(size_t)act.demote].prot = false;
      ck.prot = act.protect_new;
      if (ck.prot)
        fprintf(stderr, "[rckpt] protected %zu-token long-prefix checkpoint\n",
                ck.toks.size());
    }
  }
  g_list.push_back(std::move(ck));
  shrink_cap();
  for (const auto& e : g_list) {
    if (e.toks == saved_toks && e.mrope == saved_mrope && e.img_hash == saved_img)
      return true;
  }
  return false;
}

bool enabled() { return g_on; }
size_t min_tokens() { return g_min_tokens; }

// Background-fill the pinned pool with g_cap + 2 buffer sets (the LRU keeps at
// most g_cap checkpoints; +2 covers a save before the evicted one is freed).
void prewarm(bool with_mtp) {
  if (!g_on || getenv("QWENOX_RCKPT_SYNC")) return;
  const int nqsa = g_cfg.layers / 4, ngdn = g_cfg.layers - nqsa;
  std::vector<size_t> sizes = {(size_t)ngdn * 48 * 128 * 128, (size_t)ngdn * 3 * 10240,
                               9 * 10240, (size_t)nqsa * 512};
  if (with_mtp) {
    sizes.push_back((size_t)g_cfg.branches * g_cfg.d);
    sizes.push_back(4 * 128);
  }
  const size_t sets = g_cap + 2;
  g_pool_per_size = sets;
  std::thread([sizes, sets] {
    hip_use_selected_device();
    for (size_t s = 0; s < sets; s++)
      for (size_t cnt : sizes) {
        void* q = nullptr;
        if (hipHostMalloc(&q, cnt * 4, hipHostMallocDefault) != hipSuccess) {
          (void)hipGetLastError();
          return;
        }
        memset(q, 0, cnt * 4);  // first touch off the request path
        std::lock_guard<std::mutex> lk(g_pool_mu);
        pin_pool().push_back({(float*)q, cnt});
      }
  }).detach();
}

// Drop checkpoints whose KV prefix the live state no longer holds. A3: pinned
// checkpoints own their KV, so nothing to prune.
void prune(const std::vector<int64_t>& chist) {
  if (g_pin) return;
  for (auto it = g_list.begin(); it != g_list.end();)
    it = prefix_of(it->toks, chist) ? std::next(it) : g_list.erase(it);
}

// `mtp`: the caller ingested the MTP layer in lockstep with this prefix.
// `retry`: this checkpoint is a retry point for its own request — strictly
// shorter than the request's full prompt, so a same-length retry can match it
// (rckpt::match requires a strict prefix). Only retry points may claim the
// single protected long-prefix slot: the final full-prompt checkpoint (== the
// prompt length) cannot be matched by a same-length retry, and must not evict
// the last usable boundary (B2 requirement 3). Input cut saves default to
// true. Prompt-end and decode-time saves pass false: they may be prefixes of
// a future turn, but cannot resume an exact retry of the current input.
// Returns true when a checkpoint for exactly these tokens is cached after
// the call (stored now, or already present).
bool save(GpuModel& m, const std::vector<int>& toks, bool mtp = false,
          bool retry = true) {
  if (!g_on || toks.size() < g_min_tokens || toks.size() != (size_t)m.pos)
    return false;
  crashdiag::note("rckpt save %zu tokens (mtp %d)", toks.size(), (int)mtp);
  if (!g_m) {
    g_m = &m;
    g_pin = m.kv_paged;
    if (g_pin) m.kv_evict_fn = &evict_one;
  }
  const int nqsa = g_cfg.layers / 4, ngdn = g_cfg.layers - nqsa;
  const bool mtp_ok = mtp && m.kv_nl > nqsa && m.mtp_pos == m.pos - 1;
  const uint64_t h = hash_toks(toks);
  for (auto it = g_list.begin(); it != g_list.end(); ++it)
    if (it->toks.size() == toks.size() && hash_toks(it->toks) == h &&
        it->toks == toks) {
      if (it->mtp_ok || !mtp_ok) {  // same state already cached: bump LRU
        Ck mv = std::move(*it);
        g_list.erase(it);
        return retain_and_push(std::move(mv), retry);
      }
      // Capture the MTP-capable replacement before releasing the old copy.
      // Allocation/copy failure must leave the previously published point usable.
      break;
    }
  Ck ck;
  ck.toks = toks;
  ck.pos = m.pos;
  ck.ringpos = m.ple_ringpos;
  const bool ok = d2h(ck.s, m.d_S, (size_t)ngdn * 48 * 128 * 128) &&
                  d2h(ck.convst, m.d_convst, (size_t)ngdn * 3 * 10240) &&
                  d2h(ck.ring, m.d_ring, 9 * 10240) &&
                  d2h(ck.iraw, m.d_iraw, (size_t)nqsa * 512);
  if (!ok) return false;
  if (mtp_ok) {
    ck.mtp_ok = d2h(ck.mR, m.d_R, (size_t)g_cfg.branches * g_cfg.d);
    if (ck.mtp_ok && m.d_miraw) ck.mtp_ok = d2h(ck.miraw, m.d_miraw, 4 * 128);
    ck.mtp_pos = m.mtp_pos;
    if (!ck.mtp_ok) return false;
  }
  if (m.mrope_active_ && has_image_tok(ck.toks.data(), ck.toks.size())) {
    ck.mrope = true;
    ck.rope_delta = m.rope_delta_;
    ck.img_hash = m.img_hash_;
    ck.grids = m.mrope_grids_;
  }
  if (getenv("QWENOX_RCKPT_HASH")) {  // debug: hash the saved state (after the async D2H)
    CK(hipStreamSynchronize(g_str));
    auto fnv = [](const PinBuf& b) {
      uint64_t h = 1469598103934665603ULL;
      const uint8_t* p = (const uint8_t*)b.data();
      for (size_t i = 0; i < b.size() * 4; i++) h = (h ^ p[i]) * 1099511628211ULL;
      return (unsigned long long)h;
    };
    fprintf(stderr,
            "[rckpt-hash] n=%zu pos=%d ring=%d S=%016llx conv=%016llx ring=%016llx iraw=%016llx "
            "mR=%016llx miraw=%016llx mtp=%d mpos=%d\n",
            toks.size(), ck.pos, ck.ringpos, fnv(ck.s), fnv(ck.convst), fnv(ck.ring),
            fnv(ck.iraw), ck.mtp_ok ? fnv(ck.mR) : 0ULL, ck.mtp_ok ? fnv(ck.miraw) : 0ULL,
            (int)ck.mtp_ok, ck.mtp_pos);
  }
  prune(m.chist);
  if (g_pin) ck.pages = m.kv_pin(m.pos);
  for (auto it = g_list.begin(); it != g_list.end(); ++it)
    if (it->toks == toks) {
      ck.prot = it->prot;
      release(*it);
      g_list.erase(it);
      break;
    }
  // B2: a long-prefix retry point (>= g_long_min tokens) claims the single
  // protected slot. An older protected point that is a strict prefix of it is
  // superseded and dropped (its pages released); a different-prefix protected
  // point is demoted to a normal checkpoint (kept, LRU-evictable). Short
  // checkpoints never touch the slot, so interleaved roughly-45K requests
  // cannot evict a protected long point. Non-retry checkpoints (a full-prompt
  // save at the prompt length) skip the slot entirely.
  return retain_and_push(std::move(ck), retry);
}

// Longest checkpoint whose tokens are a strict prefix of `prompt` (strictly
// shorter: a full-length match has no logits to resume generation from).
// chist-prefix validity is enforced by prune() inside.
int match(const std::vector<int>& prompt, const std::vector<int64_t>& chist,
          bool req_mrope, const std::vector<std::array<int, 3>>* req_grids,
          uint64_t req_img_hash) {
  if (!g_on) return -1;
  prune(chist);
  int best = -1;
  size_t bestn = 0;
  for (size_t i = 0; i < g_list.size(); i++) {
    const Ck& ck = g_list[i];
    const size_t n = ck.toks.size();
    if (n >= prompt.size() || n <= bestn) continue;
    if (ck.mrope && (!req_mrope || ck.grids != *req_grids ||
                     ck.img_hash != req_img_hash))
      continue;
    if (!std::equal(ck.toks.begin(), ck.toks.end(), prompt.begin())) continue;
    best = (int)i;
    bestn = n;
  }
  return best;
}

// Tokens covered by / MTP state carried by match() result `idx`.
size_t length(int idx) { return g_list[(size_t)idx].toks.size(); }
bool has_mtp(int idx) { return g_list[(size_t)idx].mtp_ok; }

// The checkpoint of exactly hist[0, n), or nullptr. The pointer is valid
// until the next save/restore/eviction (GPU owner thread only).
const Ck* find(const std::vector<int>& hist, size_t n) {
  if (!g_on || n == 0 || n > hist.size()) return nullptr;
  for (const Ck& ck : g_list)
    if (ck.toks.size() == n && std::equal(ck.toks.begin(), ck.toks.end(), hist.begin()))
      return &ck;
  return nullptr;
}

// Longest common prefix of `prompt` with any checkpoint's tokens: how far an
// earlier sequence shared this prompt (fork detection, see fork_cut).
size_t lcp(const std::vector<int>& prompt) {
  size_t best = 0;
  for (const Ck& ck : g_list) {
    const size_t n = std::min(ck.toks.size(), prompt.size());
    size_t l = 0;
    while (l < n && ck.toks[l] == prompt[l]) l++;
    best = std::max(best, l);
  }
  return best;
}

// *mtp_out: the MTP layer is back in lockstep (speculation may continue).
bool restore(GpuModel& m, int idx, std::vector<int>* toks_out,
             bool* mtp_out) {
  Ck& ck = g_list[(size_t)idx];
  crashdiag::note("rckpt restore #%d", idx);
  *mtp_out = false;
  bool ok =
      hipMemcpy(m.d_S, ck.s.data(), ck.s.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMemcpy(m.d_convst, ck.convst.data(), ck.convst.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMemcpy(m.d_ring, ck.ring.data(), ck.ring.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMemcpy(m.d_iraw, ck.iraw.data(), ck.iraw.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess;
  if (!ok) return false;
  if (ck.mtp_ok) {
    ok = hipMemcpy(m.d_R, ck.mR.data(), ck.mR.size() * 4,
                   hipMemcpyHostToDevice) == hipSuccess &&
         (ck.miraw.empty() ||
          hipMemcpy(m.d_miraw, ck.miraw.data(), ck.miraw.size() * 4,
                    hipMemcpyHostToDevice) == hipSuccess);
    if (ok) {
      m.mtp_pos = ck.mtp_pos;
      CK(hipMemcpy(m.d_mpos, &m.mtp_pos, 4, hipMemcpyHostToDevice));
      *mtp_out = true;
    }
  }
  m.pos = ck.pos;
  m.ple_ringpos = ck.ringpos;
  if (g_pin) {
    // A3: map the checkpoint's own pages; the live pages not shared with it
    // return to the pool. The shared partial tail page is copied on the
    // first write past ck.pos (kv_prepare).
    m.kv_adopt(ck.pages);
  } else {
    // A2: the KV prefix [0, ck.pos) is still mapped (prefix_of(chist) guard);
    // pages past it return to the pool and the continuation maps fresh ones.
    m.kv_trim(ck.pos);
  }
  CK(hipMemcpy(m.d_pos, &m.pos, 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(m.d_ringpos, &m.ple_ringpos, 4, hipMemcpyHostToDevice));
  m.chist.assign(ck.toks.begin(), ck.toks.end());
  *toks_out = ck.toks;
  // bump LRU
  Ck mv = std::move(ck);
  g_list.erase(g_list.begin() + idx);
  g_list.push_back(std::move(mv));
  return true;
}

}  // namespace rckpt
