// os_win32.h — Windows 兼容层：为 qwenox.cpp / hgn.h 提供 POSIX 等价物。
// 仅 _WIN32 下包含。设计原则：qwenox.cpp 主体代码基本不动，差异全部收敛到这里。
#pragma once
#ifndef _WIN32
#error "os_win32.h 仅供 Windows 构建包含"
#endif

#ifndef NOMINMAX
#define NOMINMAX  // 屏蔽 windows.h 的 min/max 宏（std::min/size_t> 会被污染）
#endif
#include <winsock2.h>  // 必须先于 windows.h
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <string>
#include <sys/stat.h>
#include <time.h>

#pragma comment(lib, "ws2_32")

// ---------- madvise（纯提示，Windows 降级为 no-op；快路径走 IOCP 批量读） ----------
#ifndef MADV_WILLNEED
#define MADV_WILLNEED 0
#endif
static inline int madvise(void*, size_t, int) { return 0; }
#ifdef QWENOX_PLE_PREFETCH_TEST
// 仅测试构建编译的计数钩子；生产不定义 QWENOX_PLE_PREFETCH_TEST，零开销
static unsigned long long qwenox_ple_ws_calls = 0;     // QueryWorkingSetEx 批量调用次数
static unsigned long long qwenox_ple_pages_checked = 0; // 去重后检查的页数
static unsigned long long qwenox_ple_cold_pages = 0;   // 判为冷页的总数
static unsigned long long qwenox_ple_pf_calls = 0;     // PrefetchVirtualMemory 调用次数
static unsigned long long qwenox_ple_pf_ok = 0;        // PrefetchVirtualMemory 返回 TRUE 次数
static unsigned long long qwenox_ple_pf_ranges = 0;    // 累计下发的 range 数
static unsigned long long qwenox_ple_qpc_fallbacks = 0; // 走 legacy QPC 探测的次数
#endif
// 批量异步预取映射冷页。默认用 QueryWorkingSetEx 精确过滤出 working set 之外
// 的整页冷区，再一次性 PrefetchVirtualMemory（消除 QD=1 串行硬缺页）；只有
// QueryWorkingSetEx 不可用、QWENOX_WIN_PLE_WSEX=0 或 pfn_ws 失败时才回退旧
// QPC 首行探测（热则整批跳过——即"首行热、尾部冷"漏预取的旧缺陷来源）。
static inline void os_prefetch_ple(const uint8_t* const* addrs, size_t n, size_t rb) {
  struct Win32VmRange {
    void* VirtualAddress;
    SIZE_T NumberOfBytes;
  };
  struct Win32WsExInfo {
    PVOID VirtualAddress;
    ULONG_PTR Flags;
  };
  static_assert(sizeof(Win32WsExInfo) == sizeof(void*) * 2,
                "Win32WsExInfo ABI mismatch: PVOID+ULONG_PTR != 2 pointers");
  using PfnPrefetchVm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Win32VmRange*, ULONG);
  using PfnQueryWsEx = BOOL(WINAPI*)(HANDLE, PVOID, DWORD);

  struct PleEnv {
    PfnPrefetchVm pfn;
    PfnQueryWsEx pfn_ws;
    bool use_wsex;
  };
  // 一次解析并缓存：生产路径只付一次 getenv/GetProcAddress 成本
  static const PleEnv env = []() -> PleEnv {
    const char* e = getenv("QWENOX_WIN_PLE_PREFETCH");
    if (e && !strcmp(e, "0")) return {nullptr, nullptr, false};
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    PfnPrefetchVm pf = k32 ? (PfnPrefetchVm)GetProcAddress(k32, "PrefetchVirtualMemory") : nullptr;
    PfnQueryWsEx qw = nullptr;
    if (k32) qw = (PfnQueryWsEx)GetProcAddress(k32, "K32QueryWorkingSetEx");
    if (!qw) {
      HMODULE ps = LoadLibraryA("psapi.dll");
      if (ps) qw = (PfnQueryWsEx)GetProcAddress(ps, "QueryWorkingSetEx");
    }
    const char* w = getenv("QWENOX_WIN_PLE_WSEX");
    return {pf, qw, !(w && !strcmp(w, "0"))};
  }();

  if (!env.pfn || !n || !rb) return;  // QWENOX_WIN_PLE_PREFETCH=0 完全禁用

  static constexpr uintptr_t kPage = 4096;
  static constexpr size_t kBatch = 512;        // 栈上 chunk：P<=16 -> n<=256 -> <=512 页
  static constexpr size_t kLegacyRanges = 256; // legacy 回退的栈上 range 上限

  // legacy 路径：首个非空行 QPC 探测 -> 热则整批跳过；冷则对全部非空行建 range 并分块
  auto legacy_prefetch = [&]() {
#ifdef QWENOX_PLE_PREFETCH_TEST
    ++qwenox_ple_qpc_fallbacks;
#endif
    const uint8_t* first = nullptr;
    for (size_t i = 0; i < n; i++) {
      if (addrs[i]) { first = addrs[i]; break; }
    }
    if (!first) return;
    LARGE_INTEGER pt0, pt1, fr;
    QueryPerformanceCounter(&pt0);
    (void)*(const volatile uint8_t*)first;
    QueryPerformanceCounter(&pt1);
    QueryPerformanceFrequency(&fr);
    if ((double)(pt1.QuadPart - pt0.QuadPart) * 1e6 / (double)fr.QuadPart < 100.0)
      return;
    Win32VmRange vr[kLegacyRanges];
    ULONG_PTR cnt = 0;
    auto flush = [&]() {
      if (cnt) {
        BOOL ok = env.pfn(GetCurrentProcess(), cnt, vr, 0);
#ifdef QWENOX_PLE_PREFETCH_TEST
        ++qwenox_ple_pf_calls;
        if (ok) ++qwenox_ple_pf_ok;
        qwenox_ple_pf_ranges += cnt;
#else
        (void)ok;
#endif
        cnt = 0;
      }
    };
    for (size_t i = 0; i < n; i++) {
      if (!addrs[i]) continue;
      const uintptr_t p0 = (uintptr_t)addrs[i] & ~(kPage - 1);
      const uintptr_t p1 = ((uintptr_t)addrs[i] + rb - 1) & ~(kPage - 1);
      const uintptr_t bytes = p1 - p0 + kPage;
      bool covered = false;
      for (ULONG_PTR j = 0; j < cnt; j++) {
        if ((uintptr_t)vr[j].VirtualAddress == p0 && (uintptr_t)vr[j].NumberOfBytes >= bytes) {
          covered = true;
          break;
        }
      }
      if (covered) continue;
      if (cnt && (uintptr_t)vr[cnt - 1].VirtualAddress + (uintptr_t)vr[cnt - 1].NumberOfBytes == p0) {
        vr[cnt - 1].NumberOfBytes += bytes;
        continue;
      }
      if (cnt == kLegacyRanges) flush();
      vr[cnt] = {(void*)p0, (SIZE_T)bytes};
      ++cnt;
    }
    flush();
  };

  if (env.use_wsex && env.pfn_ws) {
    // QueryWorkingSetEx 精确冷页路径：逐行展开到 4 KiB 页 -> 栈上按 512 页分批
    // -> 去重排序 -> 查询 -> 只收集冷页并合并相邻 -> 一次 PrefetchVirtualMemory
    Win32WsExInfo ws[kBatch];
    Win32VmRange cold[kBatch];
    HANDLE proc = GetCurrentProcess();
    size_t i = 0;
    size_t cnt = 0;
    bool lost = false;  // pfn_ws 某批失败 -> 整体回退 legacy

    auto flush = [&]() {
      if (!cnt) return;
      std::sort(ws, ws + cnt, [](const Win32WsExInfo& a, const Win32WsExInfo& b) {
        return (uintptr_t)a.VirtualAddress < (uintptr_t)b.VirtualAddress;
      });
      size_t uniq = 0;
      for (size_t k = 0; k < cnt; k++) {
        if (k == 0 ||
            (uintptr_t)ws[k].VirtualAddress != (uintptr_t)ws[uniq - 1].VirtualAddress)
          ws[uniq++] = ws[k];
      }
      cnt = uniq;
      if (!cnt) return;
#ifdef QWENOX_PLE_PREFETCH_TEST
      ++qwenox_ple_ws_calls;
      qwenox_ple_pages_checked += cnt;
#endif
      if (!env.pfn_ws(proc, ws, (DWORD)(cnt * sizeof(Win32WsExInfo)))) {
        lost = true;
        cnt = 0;
        return;
      }
      size_t cold_cnt = 0;
      for (size_t k = 0; k < cnt; k++) {
        if ((ws[k].Flags & 1u) != 0) continue;  // 热页跳过
#ifdef QWENOX_PLE_PREFETCH_TEST
        ++qwenox_ple_cold_pages;
#endif
        if (cold_cnt &&
            (uintptr_t)cold[cold_cnt - 1].VirtualAddress + cold[cold_cnt - 1].NumberOfBytes ==
                (uintptr_t)ws[k].VirtualAddress) {
          cold[cold_cnt - 1].NumberOfBytes += kPage;  // 相邻冷页合并
        } else {
          cold[cold_cnt++] = {ws[k].VirtualAddress, kPage};
        }
      }
      if (cold_cnt) {  // 全热则完全跳过 PrefetchVirtualMemory
        BOOL ok = env.pfn(proc, cold_cnt, cold, 0);
#ifdef QWENOX_PLE_PREFETCH_TEST
        ++qwenox_ple_pf_calls;
        if (ok) ++qwenox_ple_pf_ok;
        qwenox_ple_pf_ranges += cold_cnt;
#else
        (void)ok;
#endif
      }
      cnt = 0;
    };

    while (i < n && !lost) {
      if (!addrs[i]) { ++i; continue; }
      const uintptr_t p0 = (uintptr_t)addrs[i] & ~(kPage - 1);
      const uintptr_t pe = ((uintptr_t)addrs[i] + rb - 1) & ~(kPage - 1);
      uintptr_t page = p0;
      for (;;) {
        if (cnt == kBatch) flush();
        if (lost) break;
        ws[cnt++] = {(void*)page, 0};
        if (page == pe) break;
        page += kPage;
      }
      ++i;
    }
    if (!lost) flush();
    if (lost) legacy_prefetch();
  } else {
    legacy_prefetch();
  }
}

// PleWin::run's mapped fast path passes row addresses as uint64 VA values.
// Same WSEX cold-page prefetch core as os_prefetch_ple (QueryWorkingSetEx +
// std::sort/dedup + cold-page coalescing + PrefetchVirtualMemory, kBatch=512
// on the stack, zero heap allocs, thread-safe), but reports success instead of
// absorbing a WSEX failure into the legacy QPC probe: a false return tells the
// caller to hand the remaining rows to its locked IOCP path.
static inline bool os_prefetch_ple_u64(const uint64_t* addrs, size_t n, size_t rb) {
  struct Win32VmRange {
    void* VirtualAddress;
    SIZE_T NumberOfBytes;
  };
  struct Win32WsExInfo {
    PVOID VirtualAddress;
    ULONG_PTR Flags;
  };
  static_assert(sizeof(Win32WsExInfo) == sizeof(void*) * 2,
                "Win32WsExInfo ABI mismatch: PVOID+ULONG_PTR != 2 pointers");
  using PfnPrefetchVm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Win32VmRange*, ULONG);
  using PfnQueryWsEx = BOOL(WINAPI*)(HANDLE, PVOID, DWORD);
  struct PleEnv {
    PfnPrefetchVm pfn;
    PfnQueryWsEx pfn_ws;
    bool use_wsex;
  };
  // 一次解析并缓存：生产路径只付一次 getenv/GetProcAddress 成本
  static const PleEnv env = []() -> PleEnv {
    const char* e = getenv("QWENOX_WIN_PLE_PREFETCH");
    if (e && !strcmp(e, "0")) return {nullptr, nullptr, false};
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    PfnPrefetchVm pf = k32 ? (PfnPrefetchVm)GetProcAddress(k32, "PrefetchVirtualMemory") : nullptr;
    PfnQueryWsEx qw = nullptr;
    if (k32) qw = (PfnQueryWsEx)GetProcAddress(k32, "K32QueryWorkingSetEx");
    if (!qw) {
      HMODULE ps = LoadLibraryA("psapi.dll");
      if (ps) qw = (PfnQueryWsEx)GetProcAddress(ps, "QueryWorkingSetEx");
    }
    const char* w = getenv("QWENOX_WIN_PLE_WSEX");
    return {pf, qw, !(w && !strcmp(w, "0"))};
  }();

  if (!n || !rb) return true;  // nothing to prefetch is a clean success
  if (!env.pfn || !env.use_wsex || !env.pfn_ws) return false;  // caller falls back

  static constexpr uintptr_t kPage = 4096;
  static constexpr size_t kBatch = 512;  // stack chunk (PleWin::run uses 256-row batches)
  Win32WsExInfo ws[kBatch];
  Win32VmRange cold[kBatch];
  HANDLE proc = GetCurrentProcess();
  size_t i = 0;
  size_t cnt = 0;
  bool lost = false;  // pfn_ws 某批失败 -> 整体回退（调用方走 IOCP）

  auto flush = [&]() {
    if (!cnt) return;
    std::sort(ws, ws + cnt, [](const Win32WsExInfo& a, const Win32WsExInfo& b) {
      return (uintptr_t)a.VirtualAddress < (uintptr_t)b.VirtualAddress;
    });
    size_t uniq = 0;
    for (size_t k = 0; k < cnt; k++) {
      if (k == 0 ||
          (uintptr_t)ws[k].VirtualAddress != (uintptr_t)ws[uniq - 1].VirtualAddress)
        ws[uniq++] = ws[k];
    }
    cnt = uniq;
    if (!cnt) return;
#ifdef QWENOX_PLE_PREFETCH_TEST
    ++qwenox_ple_ws_calls;
    qwenox_ple_pages_checked += cnt;
#endif
    if (!env.pfn_ws(proc, ws, (DWORD)(cnt * sizeof(Win32WsExInfo)))) {
      lost = true;
      cnt = 0;
      return;
    }
    size_t cold_cnt = 0;
    for (size_t k = 0; k < cnt; k++) {
      if ((ws[k].Flags & 1u) != 0) continue;  // 热页跳过
#ifdef QWENOX_PLE_PREFETCH_TEST
      ++qwenox_ple_cold_pages;
#endif
      if (cold_cnt &&
          (uintptr_t)cold[cold_cnt - 1].VirtualAddress + cold[cold_cnt - 1].NumberOfBytes ==
              (uintptr_t)ws[k].VirtualAddress) {
        cold[cold_cnt - 1].NumberOfBytes += kPage;  // 相邻冷页合并
      } else {
        cold[cold_cnt++] = {ws[k].VirtualAddress, kPage};
      }
    }
    if (cold_cnt) {  // 全热则完全跳过 PrefetchVirtualMemory
      BOOL ok = env.pfn(proc, cold_cnt, cold, 0);
#ifdef QWENOX_PLE_PREFETCH_TEST
      ++qwenox_ple_pf_calls;
      if (ok) ++qwenox_ple_pf_ok;
      qwenox_ple_pf_ranges += cold_cnt;
#else
      (void)ok;
#endif
    }
    cnt = 0;
  };

  while (i < n && !lost) {
    const uintptr_t row = (uintptr_t)addrs[i];
    if (!row) { ++i; continue; }
    const uintptr_t p0 = row & ~(kPage - 1);
    const uintptr_t pe = (row + rb - 1) & ~(kPage - 1);
    uintptr_t page = p0;
    for (;;) {
      if (cnt == kBatch) flush();
      if (lost) break;
      ws[cnt++] = {(void*)page, 0};
      if (page == pe) break;
      page += kPage;
    }
    ++i;
  }
  if (!lost) flush();
  return !lost;
}
#define isatty _isatty
#define mkdir(p, m) _mkdir(p)

// ---------- 杂项 ----------
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
typedef SSIZE_T ssize_t;
typedef intptr_t sockfd_t;  // SOCKET 在 Win64 是 64 位，不能截断成 int

static inline size_t strnlen_(const char* s, size_t n) {
  size_t i = 0;
  while (i < n && s[i]) i++;
  return i;
}
#define strnlen strnlen_

// clock_gettime(CLOCK_REALTIME) / localtime_r
#ifndef CLOCK_REALTIME
#define CLOCK_REALTIME 0
#endif
static inline int clock_gettime(int, timespec* ts) {
  FILETIME ft;
  GetSystemTimePreciseAsFileTime(&ft);
  uint64_t t = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
  t -= 116444736000000000ull;  // 1601 -> 1970
  ts->tv_sec = (time_t)(t / 10000000ull);
  ts->tv_nsec = (long)((t % 10000000ull) * 100);
  return 0;
}
static inline struct tm* localtime_r(const time_t* t, struct tm* out) {
  return localtime_s(out, t) == 0 ? out : nullptr;
}

// ---------- Winsock ----------
static inline bool wsa_init() {
  WSADATA w;
  return WSAStartup(MAKEWORD(2, 2), &w) == 0;
}
static inline sockfd_t sock_tcp() {
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  return s == INVALID_SOCKET ? (sockfd_t)-1 : (sockfd_t)s;
}
static inline int sock_close(sockfd_t fd) { return closesocket((SOCKET)fd); }
static inline int sock_shutdown(sockfd_t fd) { return shutdown((SOCKET)fd, SD_BOTH); }
// flags 仅支持 0 与 MSG_DONTWAIT（后者通过临时切换非阻塞模式实现）
static inline ssize_t sock_recv(sockfd_t fd, void* buf, size_t n, bool dontwait) {
  SOCKET s = (SOCKET)fd;
  if (dontwait) {
    u_long nb = 1;
    ioctlsocket(s, FIONBIO, &nb);
    int r = recv(s, (char*)buf, (int)n, 0);
    nb = 0;
    ioctlsocket(s, FIONBIO, &nb);
    if (r == SOCKET_ERROR) return WSAGetLastError() == WSAEWOULDBLOCK ? 0 : -1;
    return r == 0 ? 0 : (ssize_t)r;  // 对端关闭按"此刻无数据"处理,下次阻塞读给出 EOF
  }
  int r = recv(s, (char*)buf, (int)n, 0);
  return r == SOCKET_ERROR ? -1 : (ssize_t)r;
}
static inline ssize_t sock_send(sockfd_t fd, const void* buf, size_t n) {
  int r = send((SOCKET)fd, (const char*)buf, (int)n, 0);
  return r == SOCKET_ERROR ? -1 : (ssize_t)r;
}
static inline int sock_errno() { return WSAGetLastError(); }
static inline const char* sock_strerror(int e) {
  static thread_local char b[96];
  snprintf(b, sizeof b, "WSA error %d", e);
  return b;
}

// ---------- 文件 ----------
// 二进制模式（MSVC 默认文本模式会改写 \n，必须显式 _O_BINARY）
static inline int os_open_rd(const char* path) {
  return _open(path, _O_RDONLY | _O_BINARY);
}
static inline int os_open_wr(const char* path) {  // create+truncate
  return _open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, 0644);
}
static inline int os_close(int fd) { return _close(fd); }
static inline ssize_t os_write(int fd, const void* p, size_t n) {
  // _write 单次限 4 GiB（int 返回值），调用方本就有循环
  return _write(fd, p, (unsigned int)n);
}
static inline int64_t os_fsize(int fd) { return _filelengthi64(fd); }
static inline ssize_t os_read(int fd, void* p, size_t n) {
  return _read(fd, p, (unsigned int)n);  // 同 _write：单次 < 4 GiB，调用方循环
}
static inline int os_sync(int fd) { return _commit(fd); }
static inline void os_drop_cache(int) {}  // Windows 无 posix_fadvise 等价物，跳过

// 只读映射整个文件（mmap PROT_READ 等价物），返回 nullptr 失败
static inline void* os_map_ro(const char* path, size_t len) {
  HANDLE fh = CreateFileA(path, GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fh == INVALID_HANDLE_VALUE) return nullptr;
  HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mh) {
    CloseHandle(fh);
    return nullptr;
  }
  void* p = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, len);
  CloseHandle(mh);
  CloseHandle(fh);
  return p;
}
static inline void os_unmap_ro(void* p, size_t) { UnmapViewOfFile(p); }

// 目录在网络位置上（UNC \\server\share 或映射的网络盘符）：kvsnap 用多个写线程
// （网络盘上每个文件的打开/落盘/改名往返占大头）
static inline bool os_path_is_remote(const char* path) {
  char full[MAX_PATH];
  const DWORD n = GetFullPathNameA(path, MAX_PATH, full, nullptr);
  if (!n || n >= MAX_PATH) return false;
  const auto sep = [](char c) { return c == '\\' || c == '/'; };
  if (sep(full[0]) && sep(full[1])) return true;  // UNC
  if (full[0] && full[1] == ':') {
    const char root[4] = {full[0], ':', '\\', 0};
    return GetDriveTypeA(root) == DRIVE_REMOTE;
  }
  return false;
}

// 直通（绕过系统文件缓存）整文件读写，供 kvsnap 用；语义与 00_platform.inc 的
// POSIX 版一致：缓冲按 OS_DIO_ALIGN 对齐且容得下 n 向上取整的长度；写按补齐长度
// 写入再把文件截回 n，读按补齐长度请求、到 EOF 为止。返回 1 成功、0 IO 错误、
// -1 此处不支持直通 IO（调用方退回普通 IO）。
static const size_t OS_DIO_ALIGN = 4096;
static inline size_t os_dio_round(size_t n) { return (n + OS_DIO_ALIGN - 1) & ~(OS_DIO_ALIGN - 1); }
static inline int os_write_direct(const char* path, const char* p, size_t n) {
  HANDLE h = CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
  if (h == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_INVALID_PARAMETER ? -1 : 0;
  const size_t cap = os_dio_round(n);
  size_t off = 0;
  int rc = 1;
  while (off < cap) {
    const DWORD want = (DWORD)(cap - off < ((size_t)1 << 30) ? cap - off : (size_t)1 << 30);
    DWORD got = 0;
    if (!WriteFile(h, p + off, want, &got, nullptr) || !got) {
      rc = off == 0 && GetLastError() == ERROR_INVALID_PARAMETER ? -1 : 0;
      break;
    }
    off += got;
  }
  if (rc == 1) {
    FILE_END_OF_FILE_INFO eof;  // 文件大小可设为任意值，只有 IO 要对齐
    eof.EndOfFile.QuadPart = (LONGLONG)n;
    if (!SetFileInformationByHandle(h, FileEndOfFileInfo, &eof, sizeof eof) ||
        !FlushFileBuffers(h))
      rc = 0;
  }
  if (!CloseHandle(h)) rc = 0;
  return rc;
}
// 读恰好 n 字节的整个文件（大小不符返回 0）
static inline int os_read_direct(const char* path, char* p, size_t n) {
  HANDLE h = CreateFileA(path, GENERIC_READ,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
                             FILE_FLAG_SEQUENTIAL_SCAN,
                         nullptr);
  if (h == INVALID_HANDLE_VALUE) return GetLastError() == ERROR_INVALID_PARAMETER ? -1 : 0;
  LARGE_INTEGER sz;
  int rc = GetFileSizeEx(h, &sz) && (uint64_t)sz.QuadPart == n ? 1 : 0;
  const size_t cap = os_dio_round(n);
  size_t off = 0;
  while (rc == 1 && off < n) {
    const DWORD want = (DWORD)(cap - off < ((size_t)1 << 30) ? cap - off : (size_t)1 << 30);
    DWORD got = 0;
    if (!ReadFile(h, p + off, want, &got, nullptr)) {
      rc = off == 0 && GetLastError() == ERROR_INVALID_PARAMETER ? -1 : 0;
      break;
    }
    if (!got) {
      rc = 0;
      break;
    }
    off += got;
    if (off < n && (off & (OS_DIO_ALIGN - 1))) rc = 0;  // 文件中段短读
  }
  CloseHandle(h);
  return rc;
}

static inline std::string os_last_error(const char* what) {
  DWORD e = GetLastError();
  char buf[512];
  DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, e, 0, buf,
                           sizeof buf, nullptr);
  std::string s = what;
  s += ": ";
  s += n ? buf : "unknown error";
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  return s;
}

// ---------- Windows 电源与推理活性 ----------
// QWENOX_WIN_POWER_BOOST=0 关闭；其它值或未设置一律开启（首调后缓存）。
static inline bool os_win_power_boost_on() {
  static const bool on = [] {
    const char* e = getenv("QWENOX_WIN_POWER_BOOST");
    return !(e && !strcmp(e, "0"));
  }();
  return on;
}

struct Win32PowerThrottlingState {
  ULONG Version;
  ULONG ControlMask;
  ULONG StateMask;
};

// 关闭 Windows 11 24H2 的 EcoQoS / 后台执行节流，避免推理被降频；再用运行时
// 加载的 SetProcessInformation（旧 SDK 可能没有该 API 或结构体，动态加载更稳）。
// 仅显式开启时执行一次，普通推理路径零开销。
static inline void os_win_power_boost_init() {
  if (!os_win_power_boost_on()) return;
  using PfnSetProcInfo = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
  static const PfnSetProcInfo fn = [] {
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    return k32 ? (PfnSetProcInfo)GetProcAddress(k32, "SetProcessInformation") : nullptr;
  }();
  if (fn) {
    Win32PowerThrottlingState st;
    st.Version = 1;
    st.ControlMask = 1;  // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    st.StateMask = 0;    // 0 -> 关闭 execution-speed 节流
    fn(GetCurrentProcess(), 4 /*ProcessPowerThrottling*/, &st, (DWORD)sizeof st);
  }
  const DWORD cls = GetPriorityClass(GetCurrentProcess());
  if (cls == IDLE_PRIORITY_CLASS || cls == BELOW_NORMAL_PRIORITY_CLASS ||
      cls == NORMAL_PRIORITY_CLASS)
    SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
}

// 逐线程 RAII 守卫：Win32 的 SetThreadExecutionState 是逐线程状态（内核自动跨全系统
// 线程引用计数），因此必须由同一工作线程成对设置与清除；同时关闭该工作线程的
// ThreadPowerThrottling（EcoQoS），且永不使用 ES_DISPLAY_REQUIRED（避免亮屏）。
struct OsActiveInferenceGuard {
  bool armed = false;
  OsActiveInferenceGuard() {
    if (!os_win_power_boost_on()) return;
    using PfnSetThreadInfo = BOOL(WINAPI*)(HANDLE, int, LPVOID, DWORD);
    static const PfnSetThreadInfo fn_thr = [] {
      HMODULE k32 = GetModuleHandleA("kernel32.dll");
      return k32 ? (PfnSetThreadInfo)GetProcAddress(k32, "SetThreadInformation") : nullptr;
    }();
    if (fn_thr) {
      Win32PowerThrottlingState st{1, 1 /*THREAD_POWER_THROTTLING_EXECUTION_SPEED*/, 0};
      fn_thr(GetCurrentThread(), 1 /*ThreadPowerThrottling*/, &st, (DWORD)sizeof st);
    }
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    armed = true;
  }
  ~OsActiveInferenceGuard() {
    if (armed) SetThreadExecutionState(ES_CONTINUOUS);
  }
  OsActiveInferenceGuard(const OsActiveInferenceGuard&) = delete;
  OsActiveInferenceGuard& operator=(const OsActiveInferenceGuard&) = delete;
};
