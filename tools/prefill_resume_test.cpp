// prefill_resume_test.cpp - CPU-only verification of the mid-prefill resume
// cadence, the MTP save timetable and the late-cancel salvage gate that
// parts/40_model.inc and parts/51_host_cfg.inc drive.
//
// These functions decide WHEN a resume checkpoint is published and HOW the
// MTP ingest is split around it; the retention/eviction half lives in
// rckpt_resume_test.cpp. No HIP or GPU code is involved.
#include "../src/gpu/prefill_resume_policy.h"

#include <cstdio>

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

using qwenox::resume_policy::ResumeCadence;

void test_token_cadence() {
  ResumeCadence::Cfg cfg;
  cfg.step = 65536;
  cfg.ms = 0;  // only the token leg
  ResumeCadence c(cfg);
  c.arm(0, 1000);
  CHECK(!c.should_save(4096, 2000));     // below the first target
  CHECK(!c.should_save(65535, 3000));
  CHECK(c.should_save(65536, 3000));     // first boundary >= target
  CHECK(c.should_save(69632, 3000));     // a chunk boundary past it
  c.on_saved(69632, 3000);               // advance from where we saved
  CHECK(!c.should_save(69632, 4000));
  CHECK(!c.should_save(135167, 4000));
  CHECK(c.should_save(135168, 4000));    // 69632 + 65536
  // The time leg is disabled (ms == 0): a long wait alone never triggers.
  CHECK(!c.should_save(60000, 999999999));
}

void test_token_cadence_relative() {
  // A continuation restores at mcp and cadence measures NEW progress.
  ResumeCadence::Cfg cfg;
  cfg.step = 4096;
  cfg.ms = 0;
  ResumeCadence c(cfg);
  c.arm(100000, 0);  // cached prefix 100000
  CHECK(!c.should_save(104095, 1));   // 100000 + 4096 - 1
  CHECK(c.should_save(104096, 1));    // 100000 + 4096
  c.on_saved(104096, 1);
  CHECK(c.should_save(108192, 2));    // next +4096
}

void test_time_cadence() {
  ResumeCadence::Cfg cfg;
  cfg.step = 0;   // only the time leg
  cfg.ms = 60000;
  ResumeCadence c(cfg);
  c.arm(0, 1000);
  CHECK(!c.should_save(4000, 60999));
  CHECK(c.should_save(4000, 61000));  // time leg fires regardless of position
  c.on_saved(4000, 61000);            // token leg disabled: no next target
  CHECK(c.should_save(8000, 61000 + 60000));
}

void test_leg_override() {
  ResumeCadence::Cfg cfg;
  cfg.step = 4096;
  cfg.ms = 60000;
  ResumeCadence c(cfg);
  c.arm(0, 0);
  // Token leg not reached, time leg not elapsed -> no save.
  CHECK(!c.should_save(4000, 30000));
  // Either leg firing independently is enough.
  CHECK(c.should_save(4000, 61000));   // time elapsed, no token
  CHECK(c.should_save(4096, 5000));    // token reached
  c.on_saved(4096, 5000);
  // After save both legs reset.
  CHECK(!c.should_save(4096, 5000));
  CHECK(c.should_save(4096, 5000 + 61000));  // time elapsed again
}

void test_disabled_legs() {
  ResumeCadence::Cfg cfg;
  cfg.step = 0;
  cfg.ms = 0;
  ResumeCadence c(cfg);
  c.arm(0, 0);
  CHECK(!c.should_save(100000000, 100000000));
  c.on_saved(100000000, 1);  // must not crash or reset to something odd
  CHECK(!c.should_save(100000001, 2));
}

void test_overflow_guard() {
  ResumeCadence::Cfg cfg;
  cfg.step = 65536;
  cfg.ms = 0;
  ResumeCadence c(cfg);
  const std::size_t huge = (std::size_t)-1 - 1000;
  c.arm(huge, 0);
  // arm() saturates instead of wrapping: no token save is ever due again.
  // (size_t)-1 is the unreachable sentinel; engine positions are bounded far
  // below it by maxctx, so every real position stays strictly under next_ and
  // the token leg never fires.)
  CHECK(!c.should_save(huge, 1));
  CHECK(!c.should_save((std::size_t)-2, 2));  // one below the sentinel
  c.on_saved(huge, 3);
  CHECK(!c.should_save((std::size_t)-2, 4));  // still saturated after a save
}

void test_mtp_save_timetable() {
  using qwenox::resume_policy::mtp_save_timetable;
  // No save wanted: engine keeps its normal single ingest (before == 0 tells
  // the caller not to split; the caller then ingests all `count` rows).
  {
    const auto t = mtp_save_timetable(false, 4096, false);
    CHECK(t.before == 0);
    CHECK(!t.append);
  }
  {
    const auto t = mtp_save_timetable(false, 4095, true);
    CHECK(t.before == 0);
    CHECK(!t.append);
  }
  // Mid chunk, save wanted: ingest count-1, publish, append the final row.
  {
    const auto t = mtp_save_timetable(true, 4096, false);
    CHECK(t.before == 4095);
    CHECK(t.append);
  }
  {
    const auto t = mtp_save_timetable(true, 1, false);
    CHECK(t.before == 0);   // 1-token mid chunk: publish, then append
    CHECK(t.append);
  }
  // Final chunk, save wanted: normal count already leaves mtp_pos == pos-1.
  {
    const auto t = mtp_save_timetable(true, 4095, true);
    CHECK(t.before == 4095);
    CHECK(!t.append);
  }
  // 1-token final tail: no MTP row at all, already lockstep, publish only.
  {
    const auto t = mtp_save_timetable(true, 0, true);
    CHECK(t.before == 0);
    CHECK(!t.append);
  }
}

void test_cancel_saveable() {
  using qwenox::resume_policy::cancel_saveable;
  // Serial prefill (no MTP layer) is always a consistent boundary.
  CHECK(cancel_saveable(false, 0, 4096));
  // MTP active: only lockstep (mtp_pos == pos-1) boundaries may be published.
  CHECK(cancel_saveable(true, 4095, 4096));
  CHECK(!cancel_saveable(true, 4096, 4096));  // mid-chunk, never saved as-is
  CHECK(cancel_saveable(true, 0, 1));         // 1-token tail
}

}  // namespace

int main() {
  test_token_cadence();
  test_token_cadence_relative();
  test_time_cadence();
  test_leg_override();
  test_disabled_legs();
  test_overflow_guard();
  test_mtp_save_timetable();
  test_cancel_saveable();
  std::printf("prefill_resume_test: %llu checks, %llu failures\n",
              (unsigned long long)g_checks, (unsigned long long)g_failures);
  return g_failures == 0 ? 0 : 1;
}
