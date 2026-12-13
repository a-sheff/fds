/*
 * Lock-free point-to-point release/acquire atomic helpers for MPI-3
 * shared-memory halo channels (Source/m_mpi_shm.f90).
 * Each generation counter occupies its own 128-byte cache line inside
 * MPI_Win_allocate_shared to avoid false sharing across ranks.
 */

#include <stdint.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sched.h>
#endif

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
