// prefill_resume_policy.h - pure-CPU decision logic for long-prefix RAM
// checkpoint protection and mid-prefill resume cadence.
//
// The engine (parts/40_model.inc, parts/49_rckpt.inc, parts/51_host_cfg.inc)
// calls these helpers; they never look at token vectors, KV pages, the GPU or
// the checkpoint contents, so tools/ can unit-test the exact decisions the
// engine makes and the engine cannot drift from the tested policy.
//
// Retention model (rckpt tier):
//   - Within the RCKPT_MAX total, at most one "long prefix / retry" point is
//     protected (a checkpoint covering >= long_min tokens, default 65536).
//   - Normal checkpoints are LRU-evicted first; real KV-pool pressure may
//     still evict the protected one as the last resort.
//   - A new long checkpoint claims the slot: an older protected point that is
//     a strict token prefix of it is superseded and dropped (the same long
//     prefix progressively advancing); an older protected point with a
//     different footprint is demoted to a normal (kept, evictable). Short
//     requests never touch the slot.
// Cadence model (prefill resume):
//   - Every <step> tokens of new progress (moved from the uncached start) or
//     every <ms> milliseconds, publish an exact [0, pos) resume checkpoint at
//     a complete prefill chunk boundary.
//   - The engine only saves MTP state at a lockstep boundary (mtp_pos ==
//     pos-1); the helper below maps a save-worthy boundary onto the ingest
//     split (rows before the save, plus one appended row after it).
#pragma once

#include <cstddef>
#include <cstdint>

namespace qwenox {
namespace resume_policy {

// ---------------------------------------------------------------------------
// Retention / eviction
// ---------------------------------------------------------------------------

// Which checkpoint to drop when the caller must shrink one slot. The list is
// oldest-first (LRU). Non-protected entries are evicted in LRU order first;
// the protected long-prefix point is only chosen as a last resort (genuine
// KV-pool pressure). Returns the index, or (size_t)-1 for an empty list.
// `protected_fallback` (optional) is set when the chosen entry is the
// protected last resort, so the caller can log the eviction reason.
inline std::size_t evict_lru_index(const char* prot, std::size_t n,
                                   bool* protected_fallback = nullptr) {
  if (protected_fallback) *protected_fallback = false;
  for (std::size_t i = 0; i < n; ++i)
    if (!prot[i]) return i;
  if (n == 0) return (std::size_t)-1;
  if (protected_fallback) *protected_fallback = true;
  return 0;
}

// Bookkeeping when a `tokens`-token checkpoint has just been captured and is
// about to enter the list (prot flags, oldest-first). If tokens >= long_min it
// claims the single protected slot: the older protected entry is either
// superseded (drop: release its KV pages and erase) when it is a strict token
// prefix of the new one, or demoted to a normal (kept) otherwise. A non-long
// checkpoint never alters the slot. Returns:
//   protect_new : caller must mark the new entry protected;
//   drop        : index of an existing protected entry to release + erase;
//   demote      : index of an existing protected entry to clear its flag.
struct ProtectAction {
  bool protect_new = false;
  int drop = -1;
  int demote = -1;
};
inline ProtectAction protect_slot(const char* prot, std::size_t n,
                                  std::size_t long_min, std::size_t tokens,
                                  bool old_prefix_of_new) {
  ProtectAction a;
  // long_min == 0 is the fallback switch: nothing is ever protected, so the
  // tier keeps its plain LRU behavior.
  a.protect_new = long_min != 0 && tokens >= long_min;
  if (!a.protect_new) return a;
  for (std::size_t i = 0; i < n; ++i) {
    if (!prot[i]) continue;
    if (old_prefix_of_new)
      a.drop = (int)i;
    else
      a.demote = (int)i;
    break;
  }
  return a;
}

// ---------------------------------------------------------------------------
// MTP ingest split around a save (parts/40_model.inc prefill_batch)
// ---------------------------------------------------------------------------

// How a save-worthy chunk boundary is mapped onto the chunk's MTP ingest so a
// checkpoint is always published with the MTP layer in lockstep (mtp_pos ==
// pos-1, d_R == h_{pos-1}):
//   before : rows ingested from the chunk BEFORE publishing the checkpoint;
//   append : ingest one more row (MTP row pos-1 with the token at `pos`)
//            AFTER publishing so the live MTP stream stays contiguous for the
//            next chunk.
// `count` is the number of MTP rows a normal ingest of this chunk would take
// (>= 0; 0 = the last row of a one-token tail that leaves the layer lockstep).
// `last_chunk` is true when this chunk ends at the prompt end (a normal ingest
// of its `count` rows already leaves mtp_pos == pos-1). When `want_save` is
// false the engine keeps its normal single ingest of all `count` rows, so this
// helper only changes the prefill shape at boundaries that actually save.
struct MtpTimetable {
  int before = 0;
  bool append = false;
};
inline MtpTimetable mtp_save_timetable(bool want_save, int count,
                                       bool last_chunk) {
  MtpTimetable t;
  if (!want_save || count <= 0) return t;
  if (last_chunk) {
    t.before = count;  // normal count already leaves mtp_pos == pos-1
  } else {
    t.before = count - 1;  // leave row pos-1 for after the save
    t.append = true;
  }
  return t;
}

// A cancellation that arrives after the chunk's MTP ingest may only publish a
// consistent boundary: with the MTP layer active it must be lockstep (mtp_pos
// == pos-1); a serial (non-MTP) prefill has no MTP state and is always fine.
inline bool cancel_saveable(bool mtp_active, int mtp_pos, int pos) {
  return !mtp_active || mtp_pos == pos - 1;
}

// ---------------------------------------------------------------------------
// Cadence
// ---------------------------------------------------------------------------

// Token cadence counts new progress from the uncached start of a prompt
// (absolute prompt positions); the time leg is monotonic milliseconds. Both
// legs reset after a successful publication.
class ResumeCadence {
 public:
  struct Cfg {
    std::size_t step = 65536;   // token step; 0 disables the token leg
    std::uint64_t ms = 60000;   // time step (ms); 0 disables the time leg
  };

  ResumeCadence() = default;
  explicit ResumeCadence(const Cfg& c) : cfg_(c) {}

  // Arm for an uncached range starting at `start` (0, or a restored/cached
  // prefix length). The first token save is due once progress from there
  // reaches cfg_.step. `now_ms` seeds the time leg.
  void arm(std::size_t start, std::uint64_t now_ms) {
    arm_ = true;
    if (cfg_.step) {
      next_token_ = (start > max_step() - cfg_.step)
                        ? max_step()
                        : start + cfg_.step;
    } else {
      next_token_ = max_step();
    }
    last_ms_ = now_ms;
  }

  bool should_save(std::size_t pos, std::uint64_t now_ms) const {
    if (!arm_) return false;
    if (cfg_.step && pos >= next_token_) return true;
    if (cfg_.ms && now_ms >= last_ms_ && now_ms - last_ms_ >= cfg_.ms)
      return true;
    return false;
  }

  void on_saved(std::size_t pos, std::uint64_t now_ms) {
    if (!arm_) return;
    last_ms_ = now_ms;
    if (cfg_.step)
      next_token_ = (pos > max_step() - cfg_.step)
                        ? max_step()
                        : pos + cfg_.step;
  }

  const Cfg& cfg() const { return cfg_; }

 private:
  // Upper sentinel for positions: any real prompt position stays below this.
  static std::size_t max_step() { return (std::size_t)-1; }

  Cfg cfg_;
  bool arm_ = false;
  std::size_t next_token_ = 0;  // next absolute position for the token leg
  std::uint64_t last_ms_ = 0;   // monotonic ms of the last successful save
};

}  // namespace resume_policy
}  // namespace qwenox
