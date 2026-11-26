#define _CRT_SECURE_NO_WARNINGS
#ifndef QWENOX_PLE_PREFETCH_TEST
#define QWENOX_PLE_PREFETCH_TEST 1
#endif
#include "../src/gpu/os_win32.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr size_t kPage = 4096;
constexpr size_t kFileSize = 64 * 1024 * 1024;  // 64 MiB
constexpr size_t kRb = 320;                     // max PLE row bytes (bf16: 160 * 2)

struct WsExRef {
  PVOID VirtualAddress;
  ULONG_PTR Flags;
};
using PfnQueryWsExRef = BOOL(WINAPI*)(HANDLE, PVOID, DWORD);
using PfnEmptyWs = BOOL(WINAPI*)(HANDLE);

PfnQueryWsExRef load_qws() {
  HMODULE k32 = GetModuleHandleA("kernel32.dll");
  PfnQueryWsExRef p = k32 ? (PfnQueryWsExRef)GetProcAddress(k32, "K32QueryWorkingSetEx") : nullptr;
  if (!p) {
    HMODULE ps = LoadLibraryA("psapi.dll");
    if (ps) p = (PfnQueryWsExRef)GetProcAddress(ps, "QueryWorkingSetEx");
  }
  return p;
}

bool empty_ws() {
  HMODULE k32 = GetModuleHandleA("kernel32.dll");
  PfnEmptyWs fn = k32 ? (PfnEmptyWs)GetProcAddress(k32, "K32EmptyWorkingSet") : nullptr;
  if (!fn) {
    HMODULE ps = LoadLibraryA("psapi.dll");
    if (ps) fn = (PfnEmptyWs)GetProcAddress(ps, "EmptyWorkingSet");
  }
  return fn && fn(GetCurrentProcess()) != 0;
}

// Returns 1 if valid, 0 if nonresident, -1 if QueryWorkingSetEx failed.
int ref_page_valid(const void* ptr) {
  static const PfnQueryWsExRef fn = load_qws();
  if (!fn) return -1;
  WsExRef info{(PVOID)((uintptr_t)ptr & ~(kPage - 1)), 0};
  if (!fn(GetCurrentProcess(), &info, (DWORD)sizeof(info))) return -1;
  return (info.Flags & 1u) ? 1 : 0;
}

void reset_counters() {
  qwenox_ple_ws_calls = 0;
  qwenox_ple_pages_checked = 0;
  qwenox_ple_cold_pages = 0;
  qwenox_ple_pf_calls = 0;
  qwenox_ple_pf_ok = 0;
  qwenox_ple_pf_ranges = 0;
  qwenox_ple_qpc_fallbacks = 0;
}

struct OwnedTempFile {
  std::string path;
  ~OwnedTempFile() {
    if (!path.empty()) DeleteFileA(path.c_str());
  }
};

bool make_temp_path(const char* prefix, std::string& out) {
  char dir[MAX_PATH] = {};
  DWORD dlen = GetTempPathA(MAX_PATH, dir);
  if (dlen == 0 || dlen >= MAX_PATH) return false;
  char tmp[MAX_PATH] = {};
  if (GetTempFileNameA(dir, prefix, 0, tmp) == 0) return false;
  out = tmp;
  return true;
}

bool create_temp_data_file(size_t sz, OwnedTempFile& out) {
  if (!make_temp_path("qwple", out.path)) return false;
  HANDLE fh = CreateFileA(out.path.c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, CREATE_ALWAYS,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) return false;
  LARGE_INTEGER li{};
  li.QuadPart = (LONGLONG)sz;
  bool ok = SetFilePointerEx(fh, li, nullptr, FILE_BEGIN) && SetEndOfFile(fh);
  CloseHandle(fh);
  return ok;
}

// Read-only mapping without file deletion ownership (caller owns temp file).
struct ReadOnlyMapping {
  HANDLE fh = INVALID_HANDLE_VALUE;
  HANDLE mh = nullptr;
  const uint8_t* base = nullptr;
  size_t size = 0;

  bool open(const char* path, size_t min_size) {
    fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                     nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(fh, &fsz) || (uint64_t)fsz.QuadPart < (uint64_t)min_size) {
      close();
      return false;
    }
    size = (size_t)fsz.QuadPart;
    mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) { close(); return false; }
    base = (const uint8_t*)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, size);
    if (!base) { close(); return false; }
    return true;
  }

  void close() {
    if (base) { UnmapViewOfFile(base); base = nullptr; }
    if (mh) { CloseHandle(mh); mh = nullptr; }
    if (fh != INVALID_HANDLE_VALUE) { CloseHandle(fh); fh = INVALID_HANDLE_VALUE; }
    size = 0;
  }

  ~ReadOnlyMapping() { close(); }
};

bool check_in_bounds(const ReadOnlyMapping& m, const uint8_t* const* addrs, size_t n, size_t rb) {
  const uintptr_t lo = (uintptr_t)m.base;
  const uintptr_t hi = lo + m.size;
  for (size_t i = 0; i < n; i++) {
    if (!addrs[i]) continue;
    uintptr_t a = (uintptr_t)addrs[i];
    if (a < lo || a + rb > hi) return false;
  }
  return true;
}

// S1: Cross-page boundary + adjacent cold-page coalescing + API success check
bool test_s1_cross_page_coalesce(const ReadOnlyMapping& m) {
  if (!empty_ws()) { std::printf("[S1] EmptyWorkingSet failed\n"); return false; }
  const uint8_t* addrs[1] = {m.base + 1 * 1024 * 1024 + 4000};
  if (!check_in_bounds(m, addrs, 1, kRb)) return false;
  if (ref_page_valid(addrs[0]) != 0 || ref_page_valid(addrs[0] + kRb - 1) != 0) {
    std::printf("[S1] setup expected cold pages\n");
    return false;
  }
  reset_counters();
  os_prefetch_ple(addrs, 1, kRb);
  const bool ok = qwenox_ple_ws_calls == 1 && qwenox_ple_pages_checked == 2 &&
                  qwenox_ple_cold_pages == 2 && qwenox_ple_pf_calls == 1 &&
                  qwenox_ple_pf_ok == 1 && qwenox_ple_pf_ranges == 1 &&
                  qwenox_ple_qpc_fallbacks == 0;
  std::printf("[S1] cross-page+coalesce ws=%llu pages=%llu cold=%llu pf=%llu/%llu ranges=%llu -> %s\n",
              qwenox_ple_ws_calls, qwenox_ple_pages_checked, qwenox_ple_cold_pages,
              qwenox_ple_pf_ok, qwenox_ple_pf_calls, qwenox_ple_pf_ranges, ok ? "PASS" : "FAIL");
  return ok;
}

// S2: All-hot fast skip & latency check (n=16 and n=144)
bool test_s2_all_hot(const ReadOnlyMapping& m) {
  constexpr size_t N = 144;
  const uint8_t* addrs[N];
  volatile uint8_t sink = 0;
  for (size_t i = 0; i < N; i++) {
    addrs[i] = m.base + 4 * 1024 * 1024 + i * kPage;
    sink ^= *addrs[i];
  }
  (void)sink;
  if (!check_in_bounds(m, addrs, N, kRb)) return false;
  for (size_t i = 0; i < N; i++) {
    if (ref_page_valid(addrs[i]) != 1) {
      std::printf("[S2] setup failed: page %zu not resident\n", i);
      return false;
    }
  }
  LARGE_INTEGER fr, t0, t1, t2;
  QueryPerformanceFrequency(&fr);
  constexpr int kIters = 200;
  reset_counters();
  QueryPerformanceCounter(&t0);
  for (int it = 0; it < kIters; it++) os_prefetch_ple(addrs, 16, kRb);
  QueryPerformanceCounter(&t1);
  for (int it = 0; it < kIters; it++) os_prefetch_ple(addrs, N, kRb);
  QueryPerformanceCounter(&t2);
  double us16 = (double)(t1.QuadPart - t0.QuadPart) * 1e6 / (double)fr.QuadPart / kIters;
  double us144 = (double)(t2.QuadPart - t1.QuadPart) * 1e6 / (double)fr.QuadPart / kIters;
  const bool ok = qwenox_ple_ws_calls == (unsigned long long)(kIters * 2) &&
                  qwenox_ple_pages_checked == (unsigned long long)(kIters * (16 + N)) &&
                  qwenox_ple_cold_pages == 0 && qwenox_ple_pf_calls == 0 &&
                  qwenox_ple_qpc_fallbacks == 0 && us144 < 100.0;
  std::printf("[S2] all-hot n=16 avg %.2f us, n=144 avg %.2f us, cold=%llu pf=%llu -> %s\n",
              us16, us144, qwenox_ple_cold_pages, qwenox_ple_pf_calls, ok ? "PASS" : "FAIL");
  return ok;
}

// S3: Hot addrs[0] + 143 cold tail pages (all strictly inside 64 MiB mapping: 12 MiB + 144*256 KiB = 48 MiB)
bool test_s3_hot_first_cold_tail_wsex(const ReadOnlyMapping& m) {
  if (!empty_ws()) { std::printf("[S3] EmptyWorkingSet failed\n"); return false; }
  constexpr size_t N = 144;
  constexpr size_t kStride = 256 * 1024;  // 256 KiB -> 144 * 256 KiB = 36 MiB
  const uint8_t* addrs[N];
  for (size_t i = 0; i < N; i++) addrs[i] = m.base + 12 * 1024 * 1024 + i * kStride;
  if (!check_in_bounds(m, addrs, N, kRb)) { std::printf("[S3] OOB fixture!\n"); return false; }
  volatile uint8_t sink = *addrs[0];
  (void)sink;
  if (ref_page_valid(addrs[0]) != 1 || ref_page_valid(addrs[1]) != 0 || ref_page_valid(addrs[N - 1]) != 0) {
    std::printf("[S3] unexpected initial residency\n");
    return false;
  }
  reset_counters();
  os_prefetch_ple(addrs, N, kRb);
  const bool ok = qwenox_ple_ws_calls == 1 && qwenox_ple_pages_checked == N &&
                  qwenox_ple_cold_pages == N - 1 && qwenox_ple_pf_calls == 1 &&
                  qwenox_ple_pf_ok == 1 && qwenox_ple_pf_ranges == N - 1 &&
                  qwenox_ple_qpc_fallbacks == 0;
  std::printf("[S3] hot-first+cold-tail(wsex) ws=%llu pages=%llu cold=%llu pf=%llu/%llu ranges=%llu -> %s\n",
              qwenox_ple_ws_calls, qwenox_ple_pages_checked, qwenox_ple_cold_pages,
              qwenox_ple_pf_ok, qwenox_ple_pf_calls, qwenox_ple_pf_ranges, ok ? "PASS" : "FAIL");
  return ok;
}

// S4: Exact kBatch=512 boundary, >512 multi-chunk (520 pages), hot-split coalescing, null/zero guards
bool test_s4_boundaries_and_guards(const ReadOnlyMapping& m) {
  // 4a: n=0, rb=0, all-null
  const uint8_t* nulls[3] = {nullptr, nullptr, nullptr};
  reset_counters();
  os_prefetch_ple(nulls, 0, kRb);
  os_prefetch_ple(nulls, 3, 0);
  os_prefetch_ple(nulls, 3, kRb);
  bool ok_guard = (qwenox_ple_ws_calls == 0 && qwenox_ple_pf_calls == 0);

  // 4b: cold-hot-cold separation (3 adjacent pages, middle hot -> 2 ranges!)
  if (!empty_ws()) return false;
  const uint8_t* sep[3] = {
      m.base + 50 * 1024 * 1024 + 0 * kPage,
      m.base + 50 * 1024 * 1024 + 1 * kPage,
      m.base + 50 * 1024 * 1024 + 2 * kPage,
  };
  volatile uint8_t s = *sep[1]; (void)s;
  reset_counters();
  os_prefetch_ple(sep, 3, kRb);
  bool ok_sep = (qwenox_ple_pages_checked == 3 && qwenox_ple_cold_pages == 2 &&
                 qwenox_ple_pf_calls == 1 && qwenox_ple_pf_ok == 1 && qwenox_ple_pf_ranges == 2);

  // 4c: Exact 512 unique cold pages -> 1 ws call, 1 coalesced range
  if (!empty_ws()) return false;
  std::vector<const uint8_t*> p512(512);
  for (size_t i = 0; i < 512; i++) p512[i] = m.base + 52 * 1024 * 1024 + i * kPage;
  if (!check_in_bounds(m, p512.data(), 512, kRb)) return false;
  reset_counters();
  os_prefetch_ple(p512.data(), 512, kRb);
  bool ok_512 = (qwenox_ple_ws_calls == 1 && qwenox_ple_pages_checked == 512 &&
                 qwenox_ple_cold_pages == 512 && qwenox_ple_pf_calls == 1 &&
                 qwenox_ple_pf_ok == 1 && qwenox_ple_pf_ranges == 1);

  // 4d: 520 unique cold pages -> 2 ws calls (512 + 8), both succeed
  if (!empty_ws()) return false;
  std::vector<const uint8_t*> p520(520);
  for (size_t i = 0; i < 520; i++) p520[i] = m.base + 56 * 1024 * 1024 + i * kPage;
  if (!check_in_bounds(m, p520.data(), 520, kRb)) return false;
  reset_counters();
  os_prefetch_ple(p520.data(), 520, kRb);
  bool ok_520 = (qwenox_ple_ws_calls == 2 && qwenox_ple_pages_checked == 520 &&
                 qwenox_ple_cold_pages == 520 && qwenox_ple_pf_calls == 2 &&
                 qwenox_ple_pf_ok == 2);

  const bool ok = ok_guard && ok_sep && ok_512 && ok_520;
  std::printf("[S4] guards=%d cold-hot-cold=%d exact512=%d multi520=%d -> %s\n",
              (int)ok_guard, (int)ok_sep, (int)ok_512, (int)ok_520, ok ? "PASS" : "FAIL");
  return ok;
}

bool test_legacy_child_body(const ReadOnlyMapping& m, const char* report_path) {
  // Verify null-row safety in legacy mode too!
  const uint8_t* nulls[2] = {nullptr, nullptr};
  reset_counters();
  os_prefetch_ple(nulls, 2, kRb);
  const bool null_ok = (qwenox_ple_qpc_fallbacks == 1 && qwenox_ple_pf_calls == 0);

  // Verify hot-first + cold-tail misses prefetch under legacy QPC probe
  if (!empty_ws()) return false;
  constexpr size_t N = 144;
  constexpr size_t kStride = 256 * 1024;
  const uint8_t* addrs[N];
  for (size_t i = 0; i < N; i++) addrs[i] = m.base + 12 * 1024 * 1024 + i * kStride;
  if (!check_in_bounds(m, addrs, N, kRb)) return false;
  volatile uint8_t sink = *addrs[0];
  (void)sink;
  int a0v = ref_page_valid(addrs[0]);
  int a1v = ref_page_valid(addrs[1]);
  reset_counters();
  os_prefetch_ple(addrs, N, kRb);

  const bool ok = null_ok && qwenox_ple_qpc_fallbacks == 1 && qwenox_ple_ws_calls == 0 &&
                  qwenox_ple_pf_calls == 0 && a0v == 1 && a1v == 0;
  FILE* f = fopen(report_path, "w");
  if (f) {
    std::fprintf(f, "ok=%d qpc=%llu ws=%llu pf=%llu a0=%d a1=%d null_ok=%d\n",
                 (int)ok, qwenox_ple_qpc_fallbacks, qwenox_ple_ws_calls,
                 qwenox_ple_pf_calls, a0v, a1v, (int)null_ok);
    fclose(f);
  }
  return ok;
}

std::string quote_win_arg(const std::string& a) {
  std::string out = "\"";
  for (size_t i = 0; i < a.size(); i++) {
    size_t bs = 0;
    while (i < a.size() && a[i] == '\\') { ++bs; ++i; }
    if (i == a.size()) {
      out.append(bs * 2, '\\');
      break;
    } else if (a[i] == '"') {
      out.append(bs * 2 + 1, '\\');
      out.push_back('"');
    } else {
      out.append(bs, '\\');
      out.push_back(a[i]);
    }
  }
  out.push_back('"');
  return out;
}

bool run_legacy_child(const std::string& exe, const std::string& file, const std::string& rep) {
  std::string cmd = quote_win_arg(exe) + " --legacy-child " +
                    quote_win_arg("--file=" + file) + " " +
                    quote_win_arg("--report=" + rep);
  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::vector<char> mutable_cmd(cmd.begin(), cmd.end());
  mutable_cmd.push_back('\0');
  if (!CreateProcessA(exe.c_str(), mutable_cmd.data(), nullptr, nullptr, FALSE,
                      0, nullptr, nullptr, &si, &pi)) {
    std::printf("[S3-legacy] CreateProcessA failed (%lu)\n", (unsigned long)GetLastError());
    return false;
  }
  WaitForSingleObject(pi.hProcess, 30000);
  DWORD code = 1;
  GetExitCodeProcess(pi.hProcess, &code);
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  FILE* f = fopen(rep.c_str(), "r");
  char buf[256] = {};
  if (f) { (void)fgets(buf, sizeof buf, f); fclose(f); }
  bool ok = (code == 0 && std::strncmp(buf, "ok=1", 4) == 0);
  std::printf("[S3-legacy] child_exit=%lu %s -> %s\n", (unsigned long)code, buf, ok ? "PASS" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string file_path, report_path;
  bool legacy_child = false;
  for (int i = 1; i < argc; i++) {
    if (std::strcmp(argv[i], "--legacy-child") == 0) legacy_child = true;
    else if (std::strncmp(argv[i], "--file=", 7) == 0) file_path = argv[i] + 7;
    else if (std::strncmp(argv[i], "--report=", 9) == 0) report_path = argv[i] + 9;
  }

  if (legacy_child) {
    _putenv("QWENOX_WIN_PLE_WSEX=0");
    _putenv("QWENOX_WIN_PLE_PREFETCH=1");
    ReadOnlyMapping m;
    if (file_path.empty() || report_path.empty() || !m.open(file_path.c_str(), kFileSize))
      return 2;
    return test_legacy_child_body(m, report_path.c_str()) ? 0 : 1;
  }

  OwnedTempFile data_file;
  if (!create_temp_data_file(kFileSize, data_file)) {
    std::printf("temp file creation failed\n");
    return 2;
  }
  ReadOnlyMapping m;
  if (!m.open(data_file.path.c_str(), kFileSize)) {
    std::printf("mapping failed\n");
    return 2;
  }

  bool all = true;
  all &= test_s1_cross_page_coalesce(m);
  all &= test_s2_all_hot(m);
  all &= test_s3_hot_first_cold_tail_wsex(m);
  all &= test_s4_boundaries_and_guards(m);

  char exe[MAX_PATH] = {};
  DWORD elen = GetModuleFileNameA(nullptr, exe, MAX_PATH);
  OwnedTempFile rep_file;
  if (elen == 0 || elen >= MAX_PATH || !make_temp_path("qwrep", rep_file.path)) {
    std::printf("failed to prepare legacy child paths\n");
    all = false;
  } else {
    all &= run_legacy_child(exe, data_file.path, rep_file.path);
  }

  m.close();  // unmap before OwnedTempFile destructor removes file
  std::puts(all ? "ALL PASS" : "FAILURES DETECTED");
  return all ? 0 : 1;
}