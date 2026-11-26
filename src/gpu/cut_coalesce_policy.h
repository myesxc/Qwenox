// cut_coalesce_policy.h - host-side cut-point coalescing for incremental prefill.
//
// Independent re-derivation of the fork "min-span" cut optimization (fork commit
// 4a0a2b9) as a pure, HIP-free host helper. It only filters a caller-provided
// set of cut positions; it never materializes, merges or rebuilds cached ranges,
// and it never adds boundaries of its own.
#pragma once

#include <cstddef>
#include <vector>

namespace qwenox::cut_policy {

// Coalesce sorted, unique cut positions against a min-span rule.
//
// cuts:           ascending, unique cut positions (the caller sorts and uniques,
//                 mirroring the engine's std::sort + unique before this call).
// n:              number of cuts.
// base:           left anchor of the uncached range: 0 for a fresh prefill,
//                 mcp for a continuation. base is a boundary, not a cut, and is
//                 never emitted into out.
// min_span:       minimum distance from the previous retained boundary at which
//                 an intermediate cut earns its own segment. 0 keeps every cut.
// protected_cuts: positions that are always kept regardless of span (explicit
//                 SNAP/SNAP2 boundaries and fork_cut). A protected point is
//                 kept even when it sits right at base. Order does not matter
//                 and duplicates are tolerated; entries not present in cuts are
//                 ignored. The list is small (a handful of positions), so a
//                 linear membership scan is intentional.
// protected_n:    number of protected positions.
// out:            destination; caller provides room for n entries. May alias
//                 cuts for an in-place coalesce.
// dropped:        optional out-param receiving how many cuts were coalesced away.
//
// Returns the number of kept cuts written to out.
//
// A cut is kept when it is protected, is the final cut, min_span == 0, or its
// distance from the previous retained boundary (base, then the latest kept cut)
// is at least min_span. Dropped cuts never become a boundary, so later spans
// keep measuring from the last retained one; the engine simply skips those
// prefill segments. Spans are computed with size_t guards: a position at or
// before the current boundary is treated as zero-span and dropped unless it is
// protected or final, so unsigned underflow is impossible even on malformed
// input (callers normally guarantee cuts > base).
inline std::size_t coalesce(const std::size_t* cuts, std::size_t n,
                            std::size_t base, std::size_t min_span,
                            const std::size_t* protected_cuts,
                            std::size_t protected_n, std::size_t* out,
                            std::size_t* dropped = nullptr) {
  std::size_t kept = 0;
  std::size_t dropped_n = 0;
  std::size_t bound = base;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t pos = cuts[i];
    bool is_protected = false;
    for (std::size_t j = 0; j < protected_n; ++j) {
      if (protected_cuts[j] == pos) {
        is_protected = true;
        break;
      }
    }
    const bool is_final = (i + 1 == n);
    const bool far_enough =
        (min_span == 0) || (pos > bound && pos - bound >= min_span);
    if (is_protected || is_final || far_enough) {
      out[kept++] = pos;
      bound = pos;
    } else {
      ++dropped_n;
    }
  }
  if (dropped) *dropped = dropped_n;
  return kept;
}

// Primary API: filter(cuts, base, min_span, protected_cuts) returns the kept
// cut positions as a vector. protected_cuts may be empty. dropped, when given,
// receives how many cuts were coalesced away.
inline std::vector<std::size_t> filter(
    const std::vector<std::size_t>& cuts, std::size_t base,
    std::size_t min_span, const std::vector<std::size_t>& protected_cuts,
    std::size_t* dropped = nullptr) {
  std::vector<std::size_t> out(cuts.size());
  const std::size_t k = coalesce(cuts.data(), cuts.size(), base, min_span,
                                 protected_cuts.data(), protected_cuts.size(),
                                 out.data(), dropped);
  out.resize(k);
  return out;
}

}  // namespace qwenox::cut_policy
