// jx_ngram tail-slice equivalence test (pure host CPU, no HIP).
//
// WP-3: spec_loop_chain / spec_loop_sample used to build the joint-ngram
// extension as a per-round full copy of chist (std::vector<int64_t> ext =
// chist.begin()..end()), copying 4-8 MB every round at 516K-1M context. The
// NgramMod::draft(h, pending, want) function only reads the last n-1 elements
// of h (and only decides "empty" from h.size()+1 < n), so a tail slice of
// min(chist.size(), max(jx_n, 64)) + cur + drafts[0..g-2] is element-for-
// element equivalent to the full copy for every jx_n in [2,64], chist size in
// [0, 1M] and g in [1,8]. This test proves that property on the real ngram
// table logic, with the query history + cur + drafts forming a contiguous
// slice of a periodically trained stream so the draft chains real hits (the
// live path would otherwise return empty on both sides).
//
// NgramMod below is mirrored verbatim from src/gpu/parts/00_platform.inc
// (struct NgramMod, terminal ~L201-218); build_jx_ext_tail mirrors
// build_jx_ext in src/gpu/parts/40_model.inc.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct NgramMod {
  using token_t = int32_t;
  static constexpr token_t EMPTY = -1;
  int n = 8, n_min = 8, n_max = 64;
  size_t learned = 0;
  std::vector<token_t> table;
  NgramMod() { init(0); }
  explicit NgramMod(int nn) { init(nn); }
  void init(int nn) {
    if (nn > 0) {
      n = nn;
      n_min = 1;
    }
    const char* em = getenv(nn > 0 ? "QWENOX_JOINT_N" : "QWENOX_NGRAM_MATCH");
    if (em) n = std::max(nn > 0 ? 2 : 4, std::min(64, atoi(em)));
    if (nn == 0) {
      if (const char* e = getenv("QWENOX_NGRAM_MIN"))
        n_min = std::max(1, std::min(64, atoi(e)));
      if (const char* e = getenv("QWENOX_NGRAM_MAX"))
        n_max = std::max(1, std::min(64, atoi(e)));
    }
    table.resize((size_t)4 * 1024 * 1024, EMPTY);
  }
  void set_n(int nn) {
    if (learned == 0) n = nn;
  }
  size_t slot(const std::vector<int64_t>& h, size_t off) const {
    uint64_t z = 0;
    for (int i = 0; i < n; i++)
      z = z * 6364136223846793005ULL + (uint32_t)h[off + i];
    return (size_t)(z % table.size());
  }
  void reset() {
    std::fill(table.begin(), table.end(), EMPTY);
    learned = 0;
  }
  void observe(const std::vector<int64_t>& h) {
    if (h.size() <= (size_t)n) return;
    size_t lim = h.size() - n;
    if (learned > lim) learned = lim;
    for (size_t i = learned; i < lim; i++) table[slot(h, i)] = (token_t)h[i + n];
    learned = lim;
  }
  std::vector<int> draft(const std::vector<int64_t>& h, int pending,
                         int want) const {
    std::vector<int> o;
    if (h.size() + 1 < (size_t)n) return o;
    std::vector<int64_t> c((size_t)n);
    for (int i = 0; i < n - 1; i++) c[i] = h[h.size() - (size_t)(n - 1) + i];
    c[n - 1] = pending;
    for (int i = 0; i < std::min(want, n_max); i++) {
      token_t t = table[slot(c, 0)];
      if (t == EMPTY) {
        if (i < n_min) o.clear();
        break;
      }
      o.push_back((int)t);
      for (int j = 0; j < n - 1; j++) c[j] = c[j + 1];
      c[n - 1] = (int)t;
    }
    return o;
  }
};

// The old per-round full copy (what spec_loop_chain/spec_loop_sample did).
static std::vector<int64_t> build_jx_ext_full(const std::vector<int64_t>& chist,
                                              int cur, const int* drafts, int g) {
  std::vector<int64_t> ext(chist.begin(), chist.end());
  ext.push_back(cur);
  for (int j = 0; j + 1 < g; j++) ext.push_back(drafts[j]);
  return ext;
}

// Mirrors build_jx_ext in src/gpu/parts/40_model.inc (tail path).
static std::vector<int64_t> build_jx_ext_tail(const std::vector<int64_t>& chist,
                                              int cur, const int* drafts, int g,
                                              int jx_n) {
  const size_t keep = std::min(chist.size(), (size_t)std::max(jx_n, 64));
  std::vector<int64_t> ext;
  ext.reserve(keep + (size_t)std::max(g, 1));
  ext.insert(ext.end(), chist.end() - (ptrdiff_t)keep, chist.end());
  ext.push_back(cur);
  for (int j = 0; j + 1 < g; j++) ext.push_back(drafts[j]);
  return ext;
}

// Period-32 token stream (values 100..131). The ngram table learns this whole
// stream, so any contiguous window maps to its cyclic successor and draft
// chains real hits for every jx_n in [2,64].
static const size_t kPeriod = 32;
static int64_t stream_tok(size_t i) { return (int64_t)(100 + (i % kPeriod)); }

static std::vector<int64_t> make_train(size_t sz) {
  std::vector<int64_t> v;
  v.reserve(sz);
  for (size_t i = 0; i < sz; i++) v.push_back(stream_tok(i));
  return v;
}

static bool vec_eq(const std::vector<int>& a, const std::vector<int>& b) {
  return a == b;
}

int main() {
  const size_t chist_sizes[] = {0, 1, 2, 3, 7, 63, 64, 65, 10000, 1048576};
  const int wants[] = {1, 2, 3, 5, 8};
  // Long enough for cs + g - 1 + 1 tokens (the final lookup window) to exist.
  const size_t kTrain = 1100000;
  const std::vector<int64_t> train = make_train(kTrain);

  long long checks = 0;
  long long hits = 0;
  int bad = 0;
  for (int jx_n = 2; jx_n <= 64; jx_n++) {
    NgramMod m(jx_n);
    m.set_n(jx_n);  // pin n regardless of any QWENOX_JOINT_N env
    m.observe(train);
    for (size_t cs : chist_sizes) {
      // chist + cur + drafts = one contiguous slice stream[0..cs+g-1], exactly
      // how the live verify path's window would appear in the learned history.
      std::vector<int64_t> chist;
      chist.reserve(cs);
      for (size_t i = 0; i < cs; i++) chist.push_back(stream_tok(i));
      const int cur = (int)stream_tok(cs);
      for (int g = 1; g <= 8; g++) {
        int drafts[8];
        for (int j = 0; j < g; j++) drafts[j] = (int)stream_tok(cs + 1 + (size_t)j);
        for (int i = g; i < 8; i++) drafts[i] = (int)(i * 3 + (int)(cs % 5));
        const std::vector<int64_t> full_ext =
            build_jx_ext_full(chist, cur, drafts, g);
        const std::vector<int64_t> tail_ext =
            build_jx_ext_tail(chist, cur, drafts, g, jx_n);
        for (int want : wants) {
          const int pending = drafts[g - 1];
          const std::vector<int> r_full = m.draft(full_ext, pending, want);
          const std::vector<int> r_tail = m.draft(tail_ext, pending, want);
          checks++;
          if (!r_tail.empty()) hits++;
          // 1) gate decision identical: ext.size()+1 < jx_n
          const bool gate = (full_ext.size() + 1 < (size_t)jx_n);
          if ((tail_ext.size() + 1 < (size_t)jx_n) != gate) {
            bad++;
            fprintf(stderr, "GATE jx_n=%d cs=%zu g=%d full=%zu tail=%zu\n",
                    jx_n, cs, g, full_ext.size(), tail_ext.size());
          }
          // 2) last jx_n-1 elements identical whenever a window exists
          if (full_ext.size() + 1 >= (size_t)jx_n) {
            if (tail_ext.size() < (size_t)jx_n - 1 ||
                memcmp(&full_ext[full_ext.size() - ((size_t)jx_n - 1)],
                       &tail_ext[tail_ext.size() - ((size_t)jx_n - 1)],
                       ((size_t)jx_n - 1) * sizeof(int64_t)) != 0) {
              bad++;
              fprintf(stderr, "TAILWINDOW jx_n=%d cs=%zu g=%d\n", jx_n, cs, g);
            }
          }
          // 3) below the 64-token threshold the two vectors are identical
          if (cs <= (size_t)std::max(jx_n, 64) && full_ext != tail_ext) {
            bad++;
            fprintf(stderr, "VECEDIT jx_n=%d cs=%zu g=%d\n", jx_n, cs, g);
          }
          // 4) draft outputs 100% identical
          if (!vec_eq(r_full, r_tail)) {
            bad++;
            fprintf(stderr,
                    "DRAFT jx_n=%d cs=%zu g=%d want=%d full=%zu tail=%zu\n",
                    jx_n, cs, g, want, r_full.size(), r_tail.size());
          }
          if (bad > 20) {
            fprintf(stderr, "too many failures, aborting\n");
            return 2;
          }
        }
      }
    }
  }
  if (bad == 0) {
    printf("jx_ngram tail test PASS: %lld checks, %lld non-empty draft results, "
           "jx_n=2..64, chist.size={0,1,2,3,7,63,64,65,10000,1048576}, "
           "g=1..8 (full copy vs tail slice 100%% equal)\n",
           checks, hits);
    return 0;
  }
  printf("jx_ngram tail test FAIL: %d discrepancies\n", bad);
  return 1;
}
