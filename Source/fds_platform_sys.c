/*
 * Source/fds_platform_sys.c
 *
 * Portable Cross-Platform OS Performance Runtime Helpers for FDS:
 *   - macOS (__APPLE__):
 *       * pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) called from
 *         every OpenMP worker thread so XNU never throttles libgomp threads onto
 *         E-cores (M1-M4) and prioritizes Super cores (M5 Pro/Max).
 *       * sysctlbyname topology discovery (perflevel0/perflevel1 core counts & L2).
 *   - Linux (__linux__):
 *       * madvise(MADV_HUGEPAGE) for large (>= 4 MiB) 3D/4D mesh arrays under
 *         standard transparent_hugepage=madvise policy (no root required).
 *       * /sys/kernel/mm/transparent_hugepage/enabled + CPU count diagnostics.
 *   - Windows (_WIN32):
 *       * Large-page availability check (GetLargePageMinimum / SeLockMemoryPrivilege).
 *       * Cross-platform 64-byte aligned / Windows 2 MiB Large-Page allocator
 *         (fds_sys_alloc_large_or_aligned / fds_sys_free_large_or_aligned).
 *       * Win32 sequential-scan file open helper (FILE_FLAG_SEQUENTIAL_SCAN).
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#endif

/*
 * Elevate current thread QoS on macOS so OpenMP workers (especially GNU libgomp
 * pthreads launched via MPI/terminal/batch) stay on P-cores / Super cores.
 * Must be invoked inside an !$OMP PARALLEL region from Fortran.
 */
void fds_sys_pin_thread_qos(void) {
#if defined(__APPLE__)
    const char *disable = getenv("FDS_DISABLE_MACOS_QOS");
    if (disable && (strcmp(disable, "1") == 0 || strcmp(disable, "true") == 0)) {
        return;
    }
    qos_class_t target = QOS_CLASS_USER_INITIATED;
    const char *env = getenv("FDS_MACOS_QOS");
    if (env && strcmp(env, "interactive") == 0) {
        target = QOS_CLASS_USER_INTERACTIVE;
    }
    (void)pthread_set_qos_class_self_np(target, 0);
#endif
}

/*
 * Request Transparent Huge Pages on Linux for large contiguous Fortran arrays.
 * Safe no-op on macOS/Windows or arrays smaller than 4 MiB.
 */
void fds_sys_advise_hugepages(void *ptr, size_t nbytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const char *disable = getenv("FDS_DISABLE_THP");
    if (disable && (strcmp(disable, "1") == 0 || strcmp(disable, "true") == 0)) {
        return;
    }
    if (!ptr || nbytes < (4UL << 20)) return;
    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) page_sz = 4096L;
    uintptr_t mask = (uintptr_t)page_sz - 1UL;
    uintptr_t base = (uintptr_t)ptr & ~mask;
    size_t len = nbytes + ((uintptr_t)ptr - base);
    (void)madvise((void *)base, len, MADV_HUGEPAGE);
#else
    (void)ptr;
    (void)nbytes;
#endif
}

/*
 * Query whether Windows Large Pages (SeLockMemoryPrivilege) are enabled,
 * or return 0 on non-Windows.
 */
int fds_sys_win_large_pages_available(void) {
#if defined(_WIN32)
    SIZE_T min_lp = GetLargePageMinimum();
    if (min_lp == 0) return 0;
    HANDLE htok = NULL;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &htok)) return 0;
    LUID luid;
    int has_priv = 0;
    if (LookupPrivilegeValueA(NULL, "SeLockMemoryPrivilege", &luid)) {
        PRIVILEGE_SET ps;
        ps.PrivilegeCount = 1;
        ps.Control = PRIVILEGE_SET_ALL_NECESSARY;
        ps.Privilege[0].Luid = luid;
        ps.Privilege[0].Attributes = SE_PRIVILEGE_ENABLED;
        BOOL res = FALSE;
        if (PrivilegeCheck(htok, &ps, &res) && res) {
            has_priv = 1;
        }
    }
    CloseHandle(htok);
    return has_priv;
#else
    return 0;
#endif
}

/*
 * Allocate 64-byte aligned memory, or Windows 2 MiB Large Pages when
 * FDS_WIN_LARGE_PAGES=1, SeLockMemoryPrivilege is enabled, and nbytes is at
 * least GetLargePageMinimum(). On Linux, also advises Transparent Huge Pages
 * (MADV_HUGEPAGE) for buffers >= 4 MiB.
 *
 * Sets *used_large_pages = 1 iff Windows MEM_LARGE_PAGES VirtualAlloc succeeded;
 * caller must pass the returned flag to fds_sys_free_large_or_aligned().
 */
void *fds_sys_alloc_large_or_aligned(size_t nbytes, int *used_large_pages) {
    if (used_large_pages) *used_large_pages = 0;
    if (nbytes == 0) return NULL;
#if defined(_WIN32)
    const char *env = getenv("FDS_WIN_LARGE_PAGES");
    if (used_large_pages && env && (strcmp(env, "1") == 0 || strcmp(env, "true") == 0)) {
        if (fds_sys_win_large_pages_available()) {
            SIZE_T min_lp = GetLargePageMinimum();
            if (min_lp > 0 && nbytes >= (size_t)min_lp) {
                size_t rem = nbytes % (size_t)min_lp;
                size_t rounded = (rem == 0) ? nbytes : (nbytes + ((size_t)min_lp - rem));
                if (rounded >= nbytes) {
                    void *p = VirtualAlloc(
                        NULL,
                        (SIZE_T)rounded,
                        MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES,
                        PAGE_READWRITE);
                    if (p != NULL) {
                        *used_large_pages = 1;
                        return p;
                    }
                }
            }
        }
    }
    return _aligned_malloc(nbytes, 64);
#elif defined(__linux__)
    void *p = NULL;
    if (posix_memalign(&p, 64, nbytes) != 0) {
        return NULL;
    }
    fds_sys_advise_hugepages(p, nbytes);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, nbytes) != 0) {
        return NULL;
    }
    return p;
#endif
}

/*
 * Free a buffer allocated by fds_sys_alloc_large_or_aligned().
 */
void fds_sys_free_large_or_aligned(void *ptr, int used_large_pages) {
    if (!ptr) return;
#if defined(_WIN32)
    if (used_large_pages) {
        (void)VirtualFree(ptr, 0, MEM_RELEASE);
    } else {
        _aligned_free(ptr);
    }
#else
    (void)used_large_pages;
    free(ptr);
#endif
}

/*
 * Optional Win32 sequential-scan file helper (returns native HANDLE cast to
 * void* on Windows, NULL elsewhere) for high-throughput unbuffered/sequential
 * binary writes.
 */
void *fds_sys_win_open_seq_write(const char *path) {
#if defined(_WIN32)
    if (!path || !path[0]) return NULL;
    HANDLE h = CreateFileA(
        path,
        GENERIC_WRITE,
        FILE_SHARE_READ,
        NULL,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        NULL);
    return (h == INVALID_HANDLE_VALUE) ? NULL : (void *)h;
#else
    (void)path;
    return NULL;
#endif
}

void fds_sys_win_close_handle(void *h) {
#if defined(_WIN32)
    if (h) CloseHandle((HANDLE)h);
#else
    (void)h;
#endif
}

/*
 * Log concise one-line host platform/topology summary on MPI rank 0.
 * Set FDS_QUIET_PLATFORM_INFO=1 to suppress.
 */
void fds_sys_log_topology(int my_rank, int fft_backend_kind) {
    if (my_rank != 0) return;
    const char *quiet = getenv("FDS_QUIET_PLATFORM_INFO");
    if (quiet && (strcmp(quiet, "1") == 0 || strcmp(quiet, "true") == 0)) return;

    const char *fft_name = "Crayfishpak";
    if (fft_backend_kind == 1) fft_name = "FFTW3-r2r (FP64 O(N log N))";
    else if (fft_backend_kind == 2) fft_name = "oneMKL-FFTW3 (FP64 O(N log N))";

#if defined(__APPLE__)
    char brand[128] = "Apple Silicon";
    size_t blen = sizeof(brand);
    (void)sysctlbyname("machdep.cpu.brand_string", brand, &blen, NULL, 0);

    int ncpu = 0, p0 = 0, p1 = 0;
    size_t ilen = sizeof(int);
    (void)sysctlbyname("hw.physicalcpu", &ncpu, &ilen, NULL, 0);
    ilen = sizeof(int);
    (void)sysctlbyname("hw.perflevel0.physicalcpu", &p0, &ilen, NULL, 0);
    ilen = sizeof(int);
    (void)sysctlbyname("hw.perflevel1.physicalcpu", &p1, &ilen, NULL, 0);

    char p0_name[64] = "Perf0", p1_name[64] = "Perf1";
    size_t nlen = sizeof(p0_name);
    (void)sysctlbyname("hw.perflevel0.name", p0_name, &nlen, NULL, 0);
    nlen = sizeof(p1_name);
    (void)sysctlbyname("hw.perflevel1.name", p1_name, &nlen, NULL, 0);

    uint64_t l2_0 = 0, l2_1 = 0;
    size_t ulen = sizeof(l2_0);
    (void)sysctlbyname("hw.perflevel0.l2cachesize", &l2_0, &ulen, NULL, 0);
    ulen = sizeof(l2_1);
    (void)sysctlbyname("hw.perflevel1.l2cachesize", &l2_1, &ulen, NULL, 0);

    if (p0 > 0 && p1 > 0) {
        fprintf(stderr,
                " Platform Accel   : %s (%d cores: %d %s [%.0fMB L2] + %d %s [%.0fMB L2]), QoS=USER_INITIATED, FFT=%s\n",
                brand, ncpu, p0, p0_name, (double)l2_0 / (1024.0 * 1024.0),
                p1, p1_name, (double)l2_1 / (1024.0 * 1024.0), fft_name);
    } else {
        fprintf(stderr,
                " Platform Accel   : %s (%d cores), QoS=USER_INITIATED, FFT=%s\n",
                brand, ncpu, fft_name);
    }
#elif defined(__linux__)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    char thp_buf[64] = "unknown";
    FILE *fp = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    if (fp) {
        if (fgets(thp_buf, (int)sizeof(thp_buf), fp)) {
            char *nl = strchr(thp_buf, '\n');
            if (nl) *nl = '\0';
        }
        fclose(fp);
    }
    fprintf(stderr,
            " Platform Accel   : Linux (%ld CPUs, THP=%s), FFT=%s\n",
            ncpu, thp_buf, fft_name);
#elif defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int lp_ok = fds_sys_win_large_pages_available();
    fprintf(stderr,
            " Platform Accel   : Windows (%lu logical CPUs, LargePages=%s), FFT=%s\n",
            (unsigned long)si.dwNumberOfProcessors, lp_ok ? "enabled" : "off", fft_name);
#else
    fprintf(stderr, " Platform Accel   : Generic, FFT=%s\n", fft_name);
#endif
}

/*
 * Lock-free point-to-point release/acquire helpers for MPI-3 shared-memory halo slots.
 * Each counter occupies its own 128-byte cache line inside MPI_WIN_ALLOCATE_SHARED.
 */
void fds_shm_atomic_store_rel(void *ptr, int64_t val) {
#if defined(_MSC_VER)
    InterlockedExchange64((volatile LONG64 *)ptr, (LONG64)val);
#else
    __atomic_store_n((int64_t *)ptr, val, __ATOMIC_RELEASE);
#endif
}

void fds_shm_atomic_wait_ge(void *ptr, int64_t target) {
    unsigned int spins = 0;
    for (;;) {
#if defined(_MSC_VER)
        int64_t cur = (int64_t)InterlockedCompareExchange64((volatile LONG64 *)ptr, 0, 0);
#else
        int64_t cur = __atomic_load_n((const int64_t *)ptr, __ATOMIC_ACQUIRE);
#endif
        if (cur >= target) return;
        if (spins < 2000000U) {
            spins++;
#if defined(__aarch64__) || defined(_M_ARM64)
            __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ __volatile__("pause" ::: "memory");
#endif
        } else {
#if defined(_WIN32)
            SwitchToThread();
#else
            (void)sched_yield();
#endif
        }
    }
}
