// rckpt_resume_test.cpp - CPU-only verification of the RAM checkpoint
// retention policy that parts/49_rckpt.inc drives: one protected long-prefix /
// retry slot inside the RCKPT_MAX cap, LRU-first eviction of normal points,
// and the protected point as the KV-pool-pressure last resort. It also walks
// the engine's MTP save timetable / late-cancel gate with a small simulation
// to confirm checkpoints are only published at lockstep (MTP pos-1) boundaries.
#include "../src/gpu/prefill_resume_policy.h"

#include <algorithm>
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

using qwenox::resume_policy::protect_slot;
using qwenox::resume_policy::evict_lru_index;
using qwenox::resume_policy::mtp_save_timetable;
using qwenox::resume_policy::cancel_saveable;

bool prefix_of(const std::vector<int>& t, const std::vector<int>& full) {
  if (t.size() > full.size()) return false;
  return std::equal(t.begin(), t.end(), full.begin());
}

// Deterministic synthetic token vectors: `run` selects the prefix family,
// `n` the length, so same-run/longer vectors model one advancing prompt and
// different runs model distinct conversations.
std::vector<int> make_toks(int run, std::size_t n) {
  std::vector<int> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = run * 1000000 + (int)(i % 997);
  return v;
}

// Faithful model of the rckpt::g_list tails (parts/49_rckpt.inc): exact
// prefix supersession check, protect_slot(), LRU-cap shrink. The harness and
// the engine call the same policy functions, so the CPU tests exercise the
// retention logic the engine will actually run.
struct RckptModel {
  struct Entry {
    std::vector<int> toks;
    bool prot;
  };
  std::vector<Entry> list;          // oldest first (LRU)
  std::vector<std::size_t> dropped; // tokens of entries released on the way
  std::size_t cap;
  std::size_t long_min;

  RckptModel(std::size_t c, std::size_t lm) : cap(c), long_min(lm) {}

  std::vector<char> flags() const {
    std::vector<char> v(list.size(), 0);
    for (std::size_t i = 0; i < list.size(); ++i) v[i] = list[i].prot ? 1 : 0;
    return v;
  }

  void drop_at(std::size_t i) {
    dropped.push_back(list[i].toks.size());
    list.erase(list.begin() + (long)i);
  }

  void shrink() {
    while (list.size() > cap) {
      const std::vector<char> f = flags();
      bool fb = false;
      const std::size_t i = evict_lru_index(f.data(), f.size(), &fb);
      if (i == (std::size_t)-1) break;
      drop_at(i);
    }
  }

  // `retry` mirrors parts/49_rckpt.inc save(toks, mtp, retry): a checkpoint
  // that is strictly shorter than its request's full prompt may own the
  // protected slot; a full-prompt-length checkpoint (== the prompt) is stored
  // but never protected, and can never demote or supersede a protected point.
  void publish(const std::vector<int>& toks, bool retry = true) {
    bool was_protected = false;
    for (auto it = list.begin(); it != list.end(); ++it)
      if (it->toks == toks) {
        was_protected = it->prot;
        list.erase(it);  // dedup moves the existing snapshot; no page unpin
        break;
      }
    const std::vector<char> f = flags();
    bool old_prefix = false;
    if (retry) {
      for (std::size_t i = 0; i < list.size(); ++i)
        if (list[i].prot) {
          old_prefix = prefix_of(list[i].toks, toks);
          break;
        }
      const qwenox::resume_policy::ProtectAction act =
          protect_slot(f.data(), f.size(), long_min, toks.size(), old_prefix);
      if (act.drop >= 0) drop_at((std::size_t)act.drop);
      if (act.demote >= 0) list[(std::size_t)act.demote].prot = false;
      list.push_back({toks, act.protect_new});
    } else {
      list.push_back({toks, was_protected});
    }
    shrink();
  }

  std::size_t protected_count() const {
    std::size_t n = 0;
    for (const Entry& e : list) n += e.prot ? 1 : 0;
    return n;
  }

  bool has(const std::vector<int>& t) const {
    for (const Entry& e : list)
      if (e.toks == t) return true;
    return false;
  }
};

void test_progressive_update() {
  // The same long prefix advancing updates the single protected slot; the
  // superseded shorter point is dropped and its pages released.
  RckptModel m(8, 65536);
  const std::vector<int> a65 = make_toks(1, 65536);
  const std::vector<int> a80 = make_toks(1, 80000);
  const std::vector<int> a131 = make_toks(1, 131072);
  m.publish(a65);
  CHECK(m.protected_count() == 1);
  CHECK(m.has(a65));
  m.publish(a80);
  CHECK(m.protected_count() == 1);   // exactly one protected point
  CHECK(!m.has(a65));                // superseded -> dropped
  CHECK(m.has(a80));
  m.publish(a131);
  CHECK(m.protected_count() == 1);
  CHECK(!m.has(a80));
  CHECK(m.has(a131));
}

void test_short_interleave() {
  // Interleaved ~45K requests never replace or demote the protected point and
  // the total never exceeds the cap.
  RckptModel m(8, 65536);
  const std::vector<int> prot = make_toks(2, 70000);
  m.publish(prot);
  CHECK(m.protected_count() == 1);
  for (int i = 0; i < 12; ++i) {
    const std::vector<int> s = make_toks(100 + i, 45000);
    m.publish(s);
    CHECK(m.list.size() <= m.cap);
    CHECK(m.protected_count() == 1);
    CHECK(m.has(prot));
  }
}

void test_different_long_prefix_demotes() {
  RckptModel m(8, 65536);
  const std::vector<int> big = make_toks(1, 90000);
  const std::vector<int> other = make_toks(2, 70000);  // different prefix
  m.publish(big);
  m.publish(other);
  CHECK(m.protected_count() == 1);
  CHECK(m.has(big));    // demoted, kept (LRU-evictable)
  CHECK(m.has(other));  // now the single protected point
}

void test_total_cap() {
  for (std::size_t cap = 1; cap <= 8; ++cap) {
    RckptModel m(cap, 5);
    for (int i = 0; i < 40; ++i) {
      const std::vector<int> t = make_toks(50 + i, (std::size_t)(i % 9 + 1));
      m.publish(t);
      CHECK(m.list.size() <= cap);
      CHECK(m.protected_count() <= 1);
    }
    CHECK(m.list.size() <= cap);
  }
}

void test_long_min_zero_fallback() {
  // QWENOX_RCKPT_RESUME_MIN=0: protection off entirely, plain LRU tier.
  RckptModel m(3, 0);
  for (int i = 0; i < 10; ++i) {
    const std::vector<int> t = make_toks(200 + i, 100000 + (std::size_t)i);
    m.publish(t);
    CHECK(m.protected_count() == 0);
  }
  CHECK(m.list.size() <= 3);
}

void test_pressure_fallback() {
  // Normal entries are evicted first; only when nothing normal remains does
  // the protected long-prefix point go, flagged as the pool-pressure last
  // resort (the engine logs that eviction reason in evict_one).
  RckptModel m(8, 65536);
  const std::vector<int> prot = make_toks(1, 70000);
  m.publish(prot);                    // protected (first published = oldest)
  m.publish(make_toks(2, 12000));     // normal
  {
    const std::vector<char> f = m.flags();
    bool fb = true;
    const std::size_t i = evict_lru_index(f.data(), f.size(), &fb);
    CHECK(i != (std::size_t)-1);
    CHECK(!m.list[i].prot);
    CHECK(!fb);
  }
  // Strip the normal entries, leaving only the protected point (it is at the
  // front: published first = oldest), then a forced eviction must fall back on
  // it and flag the pool-pressure reason.
  m.list.erase(std::remove_if(m.list.begin(), m.list.end(),
                              [](const RckptModel::Entry& e) {
                                return !e.prot;
                              }),
               m.list.end());
  CHECK(m.list.size() == 1);
  CHECK(m.list[0].prot);
  {
    const std::vector<char> f = m.flags();
    bool fb = false;
    const std::size_t i = evict_lru_index(f.data(), f.size(), &fb);
    CHECK(i == 0);
    CHECK(m.list[i].prot);
    CHECK(fb);  // protected fallback is flagged for the reason log
  }
}

void test_mtp_save_and_late_cancel() {
  // MTP-active prefill: periodic save happens only at a lockstep boundary
  // (mtp_pos == pos-1); a late cancel at a mid-chunk MTP state is NOT
  // published, so the retry falls back to the prior published point.
  RckptModel m(8, 65536);
  const std::vector<int> prompt = make_toks(7, 90000);
  {
    const int pos = 65536;
    const int count = 4096;               // this chunk's normal MTP rows
    const bool last = pos >= 90000;       // mid prompt
    const qwenox::resume_policy::MtpTimetable tt =
        mtp_save_timetable(true, count, last);
    CHECK(tt.before == count - 1);        // ingest n-1, publish, then append
    CHECK(tt.append);
    CHECK(cancel_saveable(true, pos - 1, pos));  // lockstep at the publish
    m.publish(std::vector<int>(prompt.begin(), prompt.begin() + pos));
    CHECK(m.protected_count() == 1);
  }
  // Late cancel after a mid-chunk ingest (mtp_pos == pos): not saveable, the
  // published 65536 point remains as the resume fallback.
  CHECK(!cancel_saveable(true, 70000, 70000));
  CHECK(m.has(std::vector<int>(prompt.begin(), prompt.begin() + 65536)));
  // A lockstep late cancel (final chunk, mtp_pos == pos-1) may still publish.
  CHECK(cancel_saveable(true, 69999, 70000));
  CHECK(m.protected_count() == 1);
  CHECK(m.list.size() <= m.cap);
}

void test_full_prompt_never_protects() {
  // The final full-prompt checkpoint (== the request's prompt length) cannot
  // be matched by a same-length retry, so it must not claim the protected slot
  // or evict the last usable boundary (parts/51_host_cfg.inc saves it with
  // retry=false after prefill; the resume hook does the same at pos == P).
  RckptModel m(8, 65536);
  const std::vector<int> mid = make_toks(3, 65536);    // last usable boundary
  const std::vector<int> full = make_toks(3, 90000);   // the full prompt
  m.publish(mid);                                       // retry point, protected
  CHECK(m.protected_count() == 1);
  CHECK(m.has(mid));
  m.publish(full, /*retry=*/false);                     // full-prompt save
  CHECK(m.protected_count() == 1);                      // slot untouched
  CHECK(m.has(mid));                                    // still the retry point
  CHECK(m.has(full));                                   // full stored, normal
  // A longer prompt that reaches the same 90000 boundary as a strict-prefix
  // retry point may then take over the slot (same-prefix supersession).
  m.publish(full, /*retry=*/true);
  CHECK(m.protected_count() == 1);
  CHECK(!m.has(mid));                                   // superseded + dropped
  CHECK(m.has(full));
  CHECK(m.list.size() == 1);                            // promoted without duplication
  m.publish(full, /*retry=*/false);
  CHECK(m.protected_count() == 1);                      // dedup does not demote it
  CHECK(m.list.size() == 1);
}

void test_decode_cut_keeps_retry_point() {
  RckptModel m(8, 65536);
  const std::vector<int> mid = make_toks(8, 196608);
  m.publish(mid);
  for (int i = 0; i < 12; ++i) {
    // Prompt end / generated tool boundaries are longer than an exact retry
    // of the current input. Store them normally without superseding its point.
    m.publish(make_toks(8, 262144 + (std::size_t)i * 8), false);
    CHECK(m.has(mid));
    CHECK(m.protected_count() == 1);
    CHECK(m.list.size() <= 8);
  }
}

}  // namespace

int main() {
  test_progressive_update();
  test_short_interleave();
  test_different_long_prefix_demotes();
  test_total_cap();
  test_long_min_zero_fallback();
  test_pressure_fallback();
  test_mtp_save_and_late_cancel();
  test_full_prompt_never_protects();
  test_decode_cut_keeps_retry_point();
  std::printf("rckpt_resume_test: %llu checks, %llu failures\n",
              (unsigned long long)g_checks, (unsigned long long)g_failures);
  return g_failures == 0 ? 0 : 1;
}
