// cut_coalesce_policy_test.cpp - CPU-only verification for cut_coalesce_policy.h.
//
// The retention rule is cross-checked against an independent spec-driven oracle
// and an exhaustive enumeration of small inputs, plus targeted edge cases.
// No HIP or GPU code is involved.
#include "../src/gpu/cut_coalesce_policy.h"

#include <cstddef>
#include <cstdio>
#include <vector>

namespace {

std::size_t g_checks = 0;
std::size_t g_failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failures;                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
    }                                                                          \
  } while (0)

// Independent oracle. Unlike the library (which tracks one running boundary),
// this recomputes the anchor on every step as "base, else the most recent kept
// cut" directly from the output-so-far, so the two implementations do not share
// a bug-prone data flow. Same spec: keep protected cuts, the final cut, every
// cut when min_span == 0, and any cut whose span from the current boundary is
// >= min_span; a position at or before the boundary is defined as zero-span.
std::vector<std::size_t> oracle(const std::vector<std::size_t>& cuts,
                                std::size_t base, std::size_t min_span,
                                const std::vector<std::size_t>& protected_cuts) {
  std::vector<std::size_t> kept;
  for (std::size_t i = 0; i < cuts.size(); ++i) {
    const std::size_t pos = cuts[i];
    const bool is_final = (i + 1 == cuts.size());
    bool is_protected = false;
    for (std::size_t p : protected_cuts) {
      if (p == pos) {
        is_protected = true;
        break;
      }
    }
    const std::size_t boundary = kept.empty() ? base : kept.back();
    const bool far_enough =
        (min_span == 0) || (pos > boundary && pos - boundary >= min_span);
    if (is_final || is_protected || far_enough) kept.push_back(pos);
  }
  return kept;
}

// Direct business-invariant check, derived from the spec alone (never calls the
// implementation). It applies to valid inputs only: strictly ascending cuts with
// cuts[0] > base (malformed or empty input returns true and is left to the
// zero-span defined behavior verified elsewhere). For every valid case:
//   - the final cut is always retained and the result is non-empty;
//   - every protected position that appears in cuts is retained;
//   - min_span == 0 keeps every cut element-for-element;
//   - each dropped cut must fall back to its nearest retained boundary (base or
//     the latest kept cut) within min_span-1 tokens, so the restore cost of a
//     dropped point is bounded;
//   - a kept non-final, non-protected cut must be at least min_span from that
//     same retained boundary, i.e. dropped points never move the boundary that
//     later spans are measured from.
bool business_invariants(const std::vector<std::size_t>& cuts, std::size_t base,
                         std::size_t min_span,
                         const std::vector<std::size_t>& protected_cuts,
                         const std::vector<std::size_t>& got) {
  if (cuts.empty()) return got.empty();
  if (cuts[0] <= base) return true;  // outside the valid-input contract
  if (got.empty()) return false;     // final cut must always be kept
  if (got.back() != cuts.back()) return false;  // final always retained
  for (std::size_t p : protected_cuts) {
    for (std::size_t c : cuts) {
      if (c != p) continue;
      bool found = false;
      for (std::size_t g : got) {
        if (g == p) {
          found = true;
          break;
        }
      }
      if (!found) return false;
      break;
    }
  }
  if (min_span == 0) return got == cuts;  // element-wise identity
  std::size_t gi = 0;
  std::size_t boundary = base;
  for (std::size_t i = 0; i < cuts.size(); ++i) {
    const std::size_t c = cuts[i];
    if (gi < got.size() && got[gi] == c) {
      const bool is_final = (i + 1 == cuts.size());
      bool is_protected = false;
      for (std::size_t p : protected_cuts) {
        if (p == c) {
          is_protected = true;
          break;
        }
      }
      // Valid inputs make c > boundary, so this subtraction cannot underflow.
      if (!is_final && !is_protected && c - boundary < min_span) return false;
      boundary = c;
      ++gi;
    } else {
      // Dropped: must sit strictly inside min_span of the last retained boundary.
      if (!(c > boundary && c - boundary < min_span)) return false;
    }
  }
  return gi == got.size();
}

// Property: the result must be an ascending subsequence of the inputs (no new
// boundary is ever invented, so base or any other range edge must not leak in).
bool is_subsequence(const std::vector<std::size_t>& cuts,
                    const std::vector<std::size_t>& got) {
  std::size_t j = 0;
  for (std::size_t c : cuts) {
    if (j < got.size() && got[j] == c) ++j;
  }
  if (j != got.size()) return false;
  for (std::size_t i = 1; i < got.size(); ++i) {
    if (got[i] <= got[i - 1]) return false;
  }
  return true;
}

void show(const char* label, const std::vector<std::size_t>& v) {
  std::printf("%-34s [", label);
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i) std::printf(" ");
    std::printf("%llu", (unsigned long long)v[i]);
  }
  std::printf("]\n");
}

void check_case(const char* label, const std::vector<std::size_t>& cuts,
                std::size_t base, std::size_t min_span,
                const std::vector<std::size_t>& protected_cuts) {
  const std::vector<std::size_t> want = oracle(cuts, base, min_span, protected_cuts);
  std::size_t dropped = 0;
  const std::vector<std::size_t> got =
      qwenox::cut_policy::filter(cuts, base, min_span, protected_cuts, &dropped);
  CHECK(got == want);
  CHECK(dropped == cuts.size() - want.size());
  CHECK(is_subsequence(cuts, got));
  CHECK(business_invariants(cuts, base, min_span, protected_cuts, got));
  // Stable, repeatable result.
  CHECK(qwenox::cut_policy::filter(cuts, base, min_span, protected_cuts) == got);
  (void)label;
}

void test_exhaustive() {
  const std::size_t universe[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::size_t universe_n = sizeof(universe) / sizeof(universe[0]);
  const std::size_t bases[] = {0, 2, 5, 9, 30};
  const std::size_t spans[] = {0, 1, 2, 3, 8, 64};
  std::size_t combos = 0;
  for (std::size_t cm = 0; cm < (std::size_t(1) << universe_n); ++cm) {
    std::vector<std::size_t> cuts;
    for (std::size_t b = 0; b < universe_n; ++b) {
      if ((cm >> b) & 1u) cuts.push_back(universe[b]);
    }
    const std::size_t k = cuts.size();
    for (std::size_t pm = 0; pm < (std::size_t(1) << k); ++pm) {
      std::vector<std::size_t> prot;  // protected entries are drawn from the cuts
      for (std::size_t b = 0; b < k; ++b) {
        if ((pm >> b) & 1u) prot.push_back(cuts[b]);
      }
      prot.push_back(7);  // also probe a protected position that may be absent
      for (std::size_t base : bases) {
        for (std::size_t span : spans) {
          const std::vector<std::size_t> want = oracle(cuts, base, span, prot);
          std::size_t dropped = 0;
          const std::vector<std::size_t> got =
              qwenox::cut_policy::filter(cuts, base, span, prot, &dropped);
          CHECK(got == want);
          CHECK(dropped == cuts.size() - want.size());
          CHECK(is_subsequence(cuts, got));
          if (!cuts.empty() && cuts[0] > base) {
            CHECK(business_invariants(cuts, base, span, prot, got));
          }
          ++combos;
        }
      }
    }
  }
  std::printf("exhaustive sweep: %llu (cuts x protected x base x min_span) combinations\n",
              (unsigned long long)combos);
}

void test_scenarios() {
  {
    // Fresh prefill (base 0) keeps the first SNAPS cut; a continuation that
    // resumes at mcp=2 drops the short spans and keeps only the final cut.
    const std::vector<std::size_t> cuts = {3, 4, 5};
    check_case("fresh base=0 min_span=3", cuts, 0, 3, {});
    check_case("continuation base=2 min_span=3", cuts, 2, 3, {});
    show("fresh keeps", qwenox::cut_policy::filter(cuts, 0, 3, {}));
    show("continuation keeps", qwenox::cut_policy::filter(cuts, 2, 3, {}));
  }
  {
    // min_span 0 keeps every cut; min_span 1 keeps everything for unique cuts
    // beyond base; min_span 64 on short cuts keeps only the final cut.
    const std::vector<std::size_t> cuts = {3, 4, 5};
    check_case("min_span=0 keep all", cuts, 2, 0, {});
    check_case("min_span=1 unique", {10, 11, 12}, 0, 1, {});
    check_case("min_span=64 short", cuts, 2, 64, {});
    show("min_span=0", qwenox::cut_policy::filter(cuts, 2, 0, {}));
    show("min_span=64", qwenox::cut_policy::filter(cuts, 2, 64, {}));
  }
  {
    // Exact threshold: span == min_span is kept, span == min_span-1 is dropped.
    // A dropped cut never becomes the boundary, so 18 keeps its far span from 10.
    const std::vector<std::size_t> cuts = {14, 18, 22};
    check_case("exact threshold 4", cuts, 10, 4, {});
    check_case("sub-threshold 5", cuts, 10, 5, {});
    check_case("deep threshold 9", cuts, 10, 9, {});
    show("min_span=4", qwenox::cut_policy::filter(cuts, 10, 4, {}));
    show("min_span=5", qwenox::cut_policy::filter(cuts, 10, 5, {}));
    show("min_span=9", qwenox::cut_policy::filter(cuts, 10, 9, {}));
  }
  {
    // The final cut is always retained, even when well within min_span.
    check_case("final within span", {100}, 99, 64, {});
    check_case("final after short span", {10, 73}, 0, 64, {});
    show("final within span", qwenox::cut_policy::filter({100}, 99, 64, {}));
  }
  {
    // Protected cuts are always retained regardless of span, even adjacent to
    // base; duplicates and positions absent from cuts are tolerated.
    const std::vector<std::size_t> cuts = {10, 20, 30, 40};
    check_case("protected mid", cuts, 0, 64, {20});
    check_case("protected not in cuts", cuts, 0, 64, {15});
    check_case("protected duplicate", cuts, 0, 64, {20, 20, 15});
    check_case("protected at base", cuts, 20, 64, {20});
    check_case("protected final", cuts, 0, 64, {40});
    check_case("protected adjacent to base", {21, 60}, 20, 64, {21});
    show("protected mid", qwenox::cut_policy::filter(cuts, 0, 64, {20}));
    show("protected at base", qwenox::cut_policy::filter(cuts, 20, 64, {20}));
  }
  {
    // Empty input: no cuts, no protection, nothing kept.
    check_case("empty cuts", {}, 0, 64, {});
    check_case("empty cuts w/ protected", {}, 0, 64, {5});
  }
  {
    // Large size_t values: spans near SIZE_MAX must not wrap, and a position at
    // or before the boundary (zero-span guard) is dropped unless final.
    const std::size_t kMax = (std::size_t)-1;
    check_case("near-max spans", {kMax - 200, kMax - 150, kMax - 100, kMax - 50, kMax - 1},
               kMax - 250, 64, {});
    check_case("boundary guard", {kMax - 10, kMax - 5}, kMax, 64, {});
    check_case("exact threshold large", {kMax / 2 + 63, kMax / 2 + 64, kMax / 2 + 200},
               kMax / 2, 64, {});
    check_case("protected near max", {kMax / 2 + 1, kMax / 2 + 2}, kMax / 2, 64,
               {kMax / 2 + 1});
    show("near-max keeps",
         qwenox::cut_policy::filter({kMax - 200, kMax - 150, kMax - 100, kMax - 50, kMax - 1},
                                    kMax - 250, 64, {}));
  }
  {
    // In-place coalesce: out may alias cuts.
    std::vector<std::size_t> buf = {10, 20, 30, 40};
    const std::size_t prot20[] = {20};
    std::size_t dropped = 0;
    const std::size_t kept = qwenox::cut_policy::coalesce(
        buf.data(), buf.size(), 0, 64, prot20, 1, buf.data(), &dropped);
    buf.resize(kept);
    CHECK(buf == (std::vector<std::size_t>{20, 40}));
    CHECK(dropped == 2);
  }
  {
    // Out-of-order protected input with absent entries is still safe.
    check_case("unsorted-ish protected", {10, 20, 30}, 0, 64, {30, 15, 10});
  }
}

}  // namespace

int main() {
  test_exhaustive();
  test_scenarios();
  std::printf("checks=%llu failures=%llu\n", (unsigned long long)g_checks,
              (unsigned long long)g_failures);
  return g_failures == 0 ? 0 : 1;
}
