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
 *       * sysfs physical core & hybrid P-core discovery (/sys/devices/system/cpu
 *         + /sys/devices/cpu_core/cpus + cpuinfo_max_freq) with opt-in P-core
 *         pinning via sched_setaffinity (FDS_PIN_PCORES=1).
 *   - Windows (_WIN32):
 *       * Multi-Processor-Group (>64 logical CPU) & hybrid EfficiencyClass P-core
 *         discovery via GetLogicalProcessorInformationEx(RelationProcessorCore)
 *         and GetActiveProcessorGroupCount() / GetActiveProcessorCount().
 *       * Opt-in physical P-core / Processor Group pinning via SetThreadGroupAffinity
 *         (FDS_PIN_PCORES=1).
 *       * Large-page availability check (GetLargePageMinimum / SeLockMemoryPrivilege).
 *       * Cross-platform 64-byte aligned / Windows 2 MiB Large-Page allocator
 *         (fds_sys_alloc_large_or_aligned / fds_sys_free_large_or_aligned).
 *       * Win32 sequential-scan file open helper (FILE_FLAG_SEQUENTIAL_SCAN).
 *   - All Platforms:
 *       * Accurate topology reporting and physical/P-core oversubscription guard
 *         on MPI rank 0.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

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
#include <ctype.h>
#include <dirent.h>
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#if !defined(_WIN32_WINNT) || (_WIN32_WINNT < 0x0601)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#include <windows.h>
#endif

static int fds_env_is_true(const char *name) {
    const char *v = getenv(name);
    if (!v || !v[0]) return 0;
    return (strcmp(v, "1") == 0 ||
            strcmp(v, "true") == 0 ||
            strcmp(v, "TRUE") == 0);
}

/* --------------------------------------------------------------------------
 * Cached Host CPU Topology & Physical P-Core Slot Table
 * -------------------------------------------------------------------------- */

#if defined(_WIN32)
typedef struct {
    WORD group;
    KAFFINITY mask;
} FdsWinCoreSlot;
#endif

typedef struct {
    int pcores;
    int phys_cores;
    int logical_cpus;
    int n_proc_groups;
#if defined(_WIN32)
    FdsWinCoreSlot *win_pcores;
    int win_pcore_count;
#elif defined(__linux__)
    int *linux_pcore_cpus;
    int linux_pcore_count;
#endif
} FdsHostTopology;

static FdsHostTopology g_topo;

#if defined(_WIN32)

static INIT_ONCE g_topo_once = INIT_ONCE_STATIC_INIT;

static int fds_win_popcount(KAFFINITY mask) {
    int count = 0;
    while (mask != 0) {
        mask &= (mask - (KAFFINITY)1);
        count++;
    }
    return count;
}

static int fds_win_slot_cmp(const void *a, const void *b) {
    const FdsWinCoreSlot *sa = (const FdsWinCoreSlot *)a;
    const FdsWinCoreSlot *sb = (const FdsWinCoreSlot *)b;
    if (sa->group != sb->group) return (sa->group < sb->group) ? -1 : 1;
    if (sa->mask != sb->mask)   return (sa->mask < sb->mask) ? -1 : 1;
    return 0;
}

static BOOL CALLBACK fds_topo_init_win_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once;
    (void)param;
    (void)ctx;

    WORD groups = GetActiveProcessorGroupCount();
    g_topo.n_proc_groups = (groups > 0) ? (int)groups : 1;

    DWORD active_logical = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    g_topo.logical_cpus = (int)active_logical;

    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len) &&
        GetLastError() == ERROR_INSUFFICIENT_BUFFER && len > 0) {
        unsigned char *buf = (unsigned char *)malloc((size_t)len);
        if (buf && GetLogicalProcessorInformationEx(
                       RelationProcessorCore,
                       (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf,
                       &len)) {
            const DWORD hdr_sz = (DWORD)offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
            int max_eff = -1;
            int total_phys = 0;
            int total_log_scan = 0;
            DWORD offset = 0;

            /* Pass 1: count all physical cores across all Processor Groups & find max EfficiencyClass */
            while (offset + hdr_sz <= len) {
                const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *info =
                    (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + offset);
                if (info->Size < hdr_sz || offset + info->Size > len) break;
                if (info->Relationship == RelationProcessorCore) {
                    const PROCESSOR_RELATIONSHIP *pr = &info->Processor;
                    int core_bits = 0;
                    for (WORD g = 0; g < pr->GroupCount; ++g) {
                        core_bits += fds_win_popcount(pr->GroupMask[g].Mask);
                    }
                    if (core_bits > 0) {
                        total_phys++;
                        total_log_scan += core_bits;
                        if ((int)pr->EfficiencyClass > max_eff) {
                            max_eff = (int)pr->EfficiencyClass;
                        }
                    }
                }
                offset += info->Size;
            }

            /* Pass 2: count P-cores matching max EfficiencyClass */
            int n_pcores = 0;
            offset = 0;
            while (offset + hdr_sz <= len) {
                const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *info =
                    (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + offset);
                if (info->Size < hdr_sz || offset + info->Size > len) break;
                if (info->Relationship == RelationProcessorCore) {
                    const PROCESSOR_RELATIONSHIP *pr = &info->Processor;
                    int has_mask = 0;
                    for (WORD g = 0; g < pr->GroupCount; ++g) {
                        if (pr->GroupMask[g].Mask != 0) {
                            has_mask = 1;
                            break;
                        }
                    }
                    if (has_mask && (int)pr->EfficiencyClass == max_eff) {
                        n_pcores++;
                    }
                }
                offset += info->Size;
            }

            /* Pass 3: collect per-P-core (Group, lowest_logical_bit_mask) pairs */
            if (n_pcores > 0) {
                FdsWinCoreSlot *slots = (FdsWinCoreSlot *)malloc((size_t)n_pcores * sizeof(FdsWinCoreSlot));
                if (slots) {
                    int idx = 0;
                    offset = 0;
                    while (offset + hdr_sz <= len && idx < n_pcores) {
                        const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *info =
                            (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *)(buf + offset);
                        if (info->Size < hdr_sz || offset + info->Size > len) break;
                        if (info->Relationship == RelationProcessorCore) {
                            const PROCESSOR_RELATIONSHIP *pr = &info->Processor;
                            if ((int)pr->EfficiencyClass == max_eff) {
                                for (WORD g = 0; g < pr->GroupCount; ++g) {
                                    KAFFINITY m = pr->GroupMask[g].Mask;
                                    if (m != 0) {
                                        slots[idx].group = pr->GroupMask[g].Group;
                                        slots[idx].mask  = m & (~m + (KAFFINITY)1);
                                        idx++;
                                        break;
                                    }
                                }
                            }
                        }
                        offset += info->Size;
                    }
                    if (idx > 1) {
                        qsort(slots, (size_t)idx, sizeof(FdsWinCoreSlot), fds_win_slot_cmp);
                    }
                    g_topo.win_pcores = slots;
                    g_topo.win_pcore_count = idx;
                    g_topo.pcores = idx;
                } else {
                    g_topo.pcores = n_pcores;
                }
            }

            g_topo.phys_cores = total_phys;
            if (g_topo.logical_cpus <= 0) {
                g_topo.logical_cpus = total_log_scan;
            }
        }
        free(buf);
    }

    if (g_topo.logical_cpus <= 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        g_topo.logical_cpus = (si.dwNumberOfProcessors > 0) ? (int)si.dwNumberOfProcessors : 1;
    }
    if (g_topo.phys_cores <= 0) {
        g_topo.phys_cores = g_topo.logical_cpus;
    }
    if (g_topo.pcores <= 0) {
        g_topo.pcores = g_topo.phys_cores;
    }
    return TRUE;
}

static void fds_topo_ensure_init(void) {
    (void)InitOnceExecuteOnce(&g_topo_once, fds_topo_init_win_cb, NULL, NULL);
}

#elif defined(__linux__)

static pthread_once_t g_topo_once = PTHREAD_ONCE_INIT;

typedef struct {
    int lo;
    int hi;
} FdsCpuRange;

typedef struct {
    int cpu_id;
    long pkg_id;
    long die_id;
    long core_id;
    long max_freq;
    int in_cpu_core;
} FdsLinuxCpuInfo;

typedef struct {
    int primary_cpu;
    long max_freq;
    int in_cpu_core;
} FdsLinuxPhysCore;

static int fds_linux_read_long(const char *path, long *out_val) {
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    long val = 0;
    int ok = (fscanf(fp, "%ld", &val) == 1);
    fclose(fp);
    if (ok) *out_val = val;
    return ok;
}

static int fds_linux_parse_cpulist(const char *path, FdsCpuRange **out_ranges) {
    *out_ranges = NULL;
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    char buf[4096];
    if (!fgets(buf, (int)sizeof(buf), fp)) {
        fclose(fp);
        return 0;
    }
    fclose(fp);

    int cap = 32;
    int n = 0;
    FdsCpuRange *ranges = (FdsCpuRange *)malloc((size_t)cap * sizeof(FdsCpuRange));
    if (!ranges) return 0;

    const char *p = buf;
    while (*p) {
        while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
        if (!*p) break;
        char *end = NULL;
        long lo = strtol(p, &end, 10);
        if (end == p) break;
        long hi = lo;
        if (*end == '-') {
            char *end2 = NULL;
            long v2 = strtol(end + 1, &end2, 10);
            if (end2 != end + 1) {
                hi = v2;
                end = end2;
            }
        }
        if (lo >= 0 && hi >= lo && hi <= INT_MAX) {
            if (n == cap) {
                int new_cap = cap * 2;
                FdsCpuRange *tmp = (FdsCpuRange *)realloc(ranges, (size_t)new_cap * sizeof(FdsCpuRange));
                if (!tmp) break;
                ranges = tmp;
                cap = new_cap;
            }
            ranges[n].lo = (int)lo;
            ranges[n].hi = (int)hi;
            n++;
        }
        p = end;
    }

    if (n == 0) {
        free(ranges);
        return 0;
    }
    *out_ranges = ranges;
    return n;
}

static int fds_linux_cpu_in_ranges(int cpu_id, const FdsCpuRange *ranges, int n_ranges) {
    for (int i = 0; i < n_ranges; ++i) {
        if (cpu_id >= ranges[i].lo && cpu_id <= ranges[i].hi) return 1;
    }
    return 0;
}

static int fds_linux_cpu_cmp(const void *a, const void *b) {
    const FdsLinuxCpuInfo *ca = (const FdsLinuxCpuInfo *)a;
    const FdsLinuxCpuInfo *cb = (const FdsLinuxCpuInfo *)b;
    if (ca->pkg_id != cb->pkg_id)   return (ca->pkg_id < cb->pkg_id) ? -1 : 1;
    if (ca->die_id != cb->die_id)   return (ca->die_id < cb->die_id) ? -1 : 1;
    if (ca->core_id != cb->core_id) return (ca->core_id < cb->core_id) ? -1 : 1;
    return (ca->cpu_id > cb->cpu_id) - (ca->cpu_id < cb->cpu_id);
}

static int fds_int_cmp(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return (ia > ib) - (ia < ib);
}

static void fds_topo_init_once(void) {
    g_topo.n_proc_groups = 1;

    FdsCpuRange *pcore_ranges = NULL;
    int n_pcore_ranges = fds_linux_parse_cpulist("/sys/devices/cpu_core/cpus", &pcore_ranges);

    DIR *dir = opendir("/sys/devices/system/cpu");
    FdsLinuxCpuInfo *cpus = NULL;
    int n_cpus = 0;
    int cap_cpus = 0;
    int have_topology = 0;

    if (dir) {
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strncmp(ent->d_name, "cpu", 3) != 0) continue;
            if (!isdigit((unsigned char)ent->d_name[3])) continue;
            char *endptr = NULL;
            long id = strtol(ent->d_name + 3, &endptr, 10);
            if (!endptr || *endptr != '\0' || id < 0 || id > INT_MAX) continue;
            int cpu_id = (int)id;

            char path[160];
            long online = 1;
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/online", cpu_id);
            if (fds_linux_read_long(path, &online) && online == 0) {
                continue;
            }

            long pkg_id = 0, die_id = 0, core_id = -1, max_freq = 0;
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu_id);
            int got_core = fds_linux_read_long(path, &core_id);
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu_id);
            int got_pkg = fds_linux_read_long(path, &pkg_id);
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/die_id", cpu_id);
            (void)fds_linux_read_long(path, &die_id);
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu_id);
            (void)fds_linux_read_long(path, &max_freq);

            if (got_core) {
                have_topology = 1;
                if (!got_pkg) pkg_id = 0;
            } else {
                core_id = cpu_id;
                pkg_id = 0;
            }

            if (n_cpus == cap_cpus) {
                int new_cap = (cap_cpus == 0) ? 64 : (cap_cpus * 2);
                FdsLinuxCpuInfo *tmp = (FdsLinuxCpuInfo *)realloc(cpus, (size_t)new_cap * sizeof(FdsLinuxCpuInfo));
                if (!tmp) break;
                cpus = tmp;
                cap_cpus = new_cap;
            }

            cpus[n_cpus].cpu_id = cpu_id;
            cpus[n_cpus].pkg_id = pkg_id;
            cpus[n_cpus].die_id = die_id;
            cpus[n_cpus].core_id = core_id;
            cpus[n_cpus].max_freq = max_freq;
            cpus[n_cpus].in_cpu_core = (n_pcore_ranges > 0)
                                           ? fds_linux_cpu_in_ranges(cpu_id, pcore_ranges, n_pcore_ranges)
                                           : 0;
            n_cpus++;
        }
        closedir(dir);
    }

    free(pcore_ranges);

    if (n_cpus > 0) {
        g_topo.logical_cpus = n_cpus;
        if (have_topology) {
            qsort(cpus, (size_t)n_cpus, sizeof(FdsLinuxCpuInfo), fds_linux_cpu_cmp);
        }

        FdsLinuxPhysCore *cores = (FdsLinuxPhysCore *)malloc((size_t)n_cpus * sizeof(FdsLinuxPhysCore));
        int n_phys = 0;
        long global_max_freq = 0;
        int n_intel_pcores = 0;

        if (cores) {
            for (int i = 0; i < n_cpus; ) {
                int j = i + 1;
                long c_freq = cpus[i].max_freq;
                int c_pcore = cpus[i].in_cpu_core;
                if (have_topology) {
                    while (j < n_cpus &&
                           cpus[j].pkg_id == cpus[i].pkg_id &&
                           cpus[j].die_id == cpus[i].die_id &&
                           cpus[j].core_id == cpus[i].core_id) {
                        if (cpus[j].max_freq > c_freq) c_freq = cpus[j].max_freq;
                        if (cpus[j].in_cpu_core) c_pcore = 1;
                        j++;
                    }
                }
                cores[n_phys].primary_cpu = cpus[i].cpu_id;
                cores[n_phys].max_freq = c_freq;
                cores[n_phys].in_cpu_core = c_pcore;
                if (c_freq > global_max_freq) global_max_freq = c_freq;
                if (c_pcore) n_intel_pcores++;
                n_phys++;
                i = j;
            }

            g_topo.phys_cores = n_phys;

            int *pcore_cpus = (int *)malloc((size_t)n_phys * sizeof(int));
            int n_pcores = 0;
            if (pcore_cpus) {
                for (int c = 0; c < n_phys; ++c) {
                    int is_p = 1;
                    if (n_intel_pcores > 0) {
                        is_p = cores[c].in_cpu_core;
                    } else if (global_max_freq > 0 && cores[c].max_freq > 0) {
                        /*
                         * Distinguish hybrid P-cores vs E-cores (~20-35% freq gap)
                         * without excluding symmetric cores with minor boost bins.
                         */
                        is_p = (cores[c].max_freq * 10L >= global_max_freq * 9L);
                    }
                    if (is_p) {
                        pcore_cpus[n_pcores++] = cores[c].primary_cpu;
                    }
                }
                if (n_pcores == 0) {
                    for (int c = 0; c < n_phys; ++c) {
                        pcore_cpus[n_pcores++] = cores[c].primary_cpu;
                    }
                }
                if (n_pcores > 1) {
                    qsort(pcore_cpus, (size_t)n_pcores, sizeof(int), fds_int_cmp);
                }
                g_topo.linux_pcore_cpus = pcore_cpus;
                g_topo.linux_pcore_count = n_pcores;
                g_topo.pcores = n_pcores;
            } else {
                g_topo.pcores = (n_intel_pcores > 0) ? n_intel_pcores : n_phys;
            }
            free(cores);
        }
    }

    free(cpus);

    if (g_topo.logical_cpus <= 0) {
        long onln = sysconf(_SC_NPROCESSORS_ONLN);
        if (onln < 1L) onln = 1L;
        if (onln > (long)INT_MAX) onln = (long)INT_MAX;
        g_topo.logical_cpus = (int)onln;
    }
    if (g_topo.phys_cores <= 0) {
        g_topo.phys_cores = g_topo.logical_cpus;
    }
    if (g_topo.pcores <= 0) {
        g_topo.pcores = g_topo.phys_cores;
    }
    if (!g_topo.linux_pcore_cpus && g_topo.pcores > 0) {
        int *fallback = (int *)malloc((size_t)g_topo.pcores * sizeof(int));
        if (fallback) {
            for (int i = 0; i < g_topo.pcores; ++i) fallback[i] = i;
            g_topo.linux_pcore_cpus = fallback;
            g_topo.linux_pcore_count = g_topo.pcores;
        }
    }
}

static void fds_topo_ensure_init(void) {
    (void)pthread_once(&g_topo_once, fds_topo_init_once);
}

#elif defined(__APPLE__)

static pthread_once_t g_topo_once = PTHREAD_ONCE_INIT;

static void fds_topo_init_once(void) {
    int phys = 0, logical = 0, p0 = 0;
    size_t ilen = sizeof(int);
    if (sysctlbyname("hw.physicalcpu", &phys, &ilen, NULL, 0) != 0) phys = 0;
    ilen = sizeof(int);
    if (sysctlbyname("hw.logicalcpu", &logical, &ilen, NULL, 0) != 0) logical = 0;
    ilen = sizeof(int);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p0, &ilen, NULL, 0) != 0) p0 = 0;

    if (phys <= 0 && logical > 0) phys = logical;
    if (logical <= 0 && phys > 0) logical = phys;
    if (phys <= 0) phys = 1;
    if (logical <= 0) logical = phys;

    g_topo.phys_cores = phys;
    g_topo.logical_cpus = logical;
    g_topo.pcores = (p0 > 0) ? p0 : phys;
    g_topo.n_proc_groups = 1;
}

static void fds_topo_ensure_init(void) {
    (void)pthread_once(&g_topo_once, fds_topo_init_once);
}

#else

static int g_topo_inited = 0;

static void fds_topo_ensure_init(void) {
    if (!g_topo_inited) {
        g_topo.pcores = 0;
        g_topo.phys_cores = 0;
        g_topo.logical_cpus = 0;
        g_topo.n_proc_groups = 1;
        g_topo_inited = 1;
    }
}

#endif

/*
 * Query host physical P-core count (return value) plus total physical cores,
 * total logical CPUs across all Processor Groups, and Processor Group count.
 */
int fds_sys_get_physical_pcores(int *total_phys_cores, int *total_logical_cpus, int *n_proc_groups) {
    fds_topo_ensure_init();
    if (total_phys_cores)   *total_phys_cores   = g_topo.phys_cores;
    if (total_logical_cpus) *total_logical_cpus = g_topo.logical_cpus;
    if (n_proc_groups)      *n_proc_groups      = g_topo.n_proc_groups;
    return g_topo.pcores;
}

/*
 * Opt-in physical P-core & multi-Processor-Group worker pinning.
 * Active ONLY when FDS_PIN_PCORES=1 so batch schedulers (Slurm/PBS) and
 * explicit MPI pinning policies are never overridden unless requested.
 * Must be invoked inside an !$OMP PARALLEL region from Fortran.
 */
void fds_sys_pin_pcore_worker(int mpi_rank, int omp_tid, int omp_nthreads) {
#if defined(_WIN32) || defined(__linux__)
    if (!fds_env_is_true("FDS_PIN_PCORES")) {
        return;
    }
    fds_topo_ensure_init();
    if (mpi_rank < 0) mpi_rank = 0;
    if (omp_tid < 0) omp_tid = 0;
    if (omp_nthreads <= 0) omp_nthreads = 1;

#if defined(_WIN32)
    if (g_topo.win_pcore_count <= 0 || !g_topo.win_pcores) return;
    int idx = (int)(((long long)mpi_rank * (long long)omp_nthreads + (long long)omp_tid) %
                    (long long)g_topo.win_pcore_count);
    GROUP_AFFINITY ga;
    memset(&ga, 0, sizeof(ga));
    ga.Group = g_topo.win_pcores[idx].group;
    ga.Mask  = g_topo.win_pcores[idx].mask;
    (void)SetThreadGroupAffinity(GetCurrentThread(), &ga, NULL);
#elif defined(__linux__)
    if (g_topo.linux_pcore_count <= 0 || !g_topo.linux_pcore_cpus) return;
    int idx = (int)(((long long)mpi_rank * (long long)omp_nthreads + (long long)omp_tid) %
                    (long long)g_topo.linux_pcore_count);
    int target_cpu = g_topo.linux_pcore_cpus[idx];
    if (target_cpu < 0) return;
#ifdef CPU_ALLOC
    if (target_cpu >= CPU_SETSIZE) {
        size_t ncpus = (size_t)target_cpu + 1U;
        cpu_set_t *dyn = CPU_ALLOC(ncpus);
        if (dyn) {
            size_t sz = CPU_ALLOC_SIZE(ncpus);
            CPU_ZERO_S(sz, dyn);
            CPU_SET_S((size_t)target_cpu, sz, dyn);
            (void)sched_setaffinity(0, sz, dyn);
            CPU_FREE(dyn);
        }
        return;
    }
#endif
    if (target_cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(target_cpu, &set);
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &set);
    }
#endif
#else
    (void)mpi_rank;
    (void)omp_tid;
    (void)omp_nthreads;
#endif
}

/*
 * Elevate current thread QoS on macOS so OpenMP workers (especially GNU libgomp
 * pthreads launched via MPI/terminal/batch) stay on P-cores / Super cores.
 * Must be invoked inside an !$OMP PARALLEL region from Fortran.
 */
void fds_sys_pin_thread_qos(void) {
#if defined(__APPLE__)
    if (fds_env_is_true("FDS_DISABLE_MACOS_QOS")) {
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
    if (fds_env_is_true("FDS_DISABLE_THP")) {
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
    if (fds_env_is_true("FDS_QUIET_PLATFORM_INFO")) return;

    const char *fft_name = "Crayfishpak";
    if (fft_backend_kind == 1) fft_name = "FFTW3-r2r (FP64 O(N log N))";
    else if (fft_backend_kind == 2) fft_name = "oneMKL-FFTW3 (FP64 O(N log N))";

    int phys_cores = 0, logical_cpus = 0, n_groups = 1;
    int pcores = fds_sys_get_physical_pcores(&phys_cores, &logical_cpus, &n_groups);

#if defined(__APPLE__)
    (void)n_groups;
    char brand[128] = "Apple Silicon";
    size_t blen = sizeof(brand);
    (void)sysctlbyname("machdep.cpu.brand_string", brand, &blen, NULL, 0);

    int p0 = 0, p1 = 0;
    size_t ilen = sizeof(int);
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
                " Platform Accel   : %s (%d physical cores, %d P-cores: %d %s [%.0fMB L2] + %d %s [%.0fMB L2]), QoS=USER_INITIATED, FFT=%s\n",
                brand, phys_cores, pcores, p0, p0_name, (double)l2_0 / (1024.0 * 1024.0),
                p1, p1_name, (double)l2_1 / (1024.0 * 1024.0), fft_name);
    } else {
        fprintf(stderr,
                " Platform Accel   : %s (%d physical / %d logical CPUs, %d P-cores), QoS=USER_INITIATED, FFT=%s\n",
                brand, phys_cores, logical_cpus, pcores, fft_name);
    }
#elif defined(__linux__)
    (void)n_groups;
    char thp_buf[64] = "unknown";
    FILE *fp = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    if (fp) {
        if (fgets(thp_buf, (int)sizeof(thp_buf), fp)) {
            char *nl = strchr(thp_buf, '\n');
            if (nl) *nl = '\0';
        }
        fclose(fp);
    }
    int pin_on = fds_env_is_true("FDS_PIN_PCORES");
    fprintf(stderr,
            " Platform Accel   : Linux (%d physical cores, %d P-cores, %d logical CPUs, PinPCores=%s, THP=%s), FFT=%s\n",
            phys_cores, pcores, logical_cpus, pin_on ? "on" : "off", thp_buf, fft_name);
#elif defined(_WIN32)
    int lp_ok = fds_sys_win_large_pages_available();
    int pin_on = fds_env_is_true("FDS_PIN_PCORES");
    fprintf(stderr,
            " Platform Accel   : Windows (%d physical cores, %d P-cores, %d logical CPUs, %d ProcGroup%s, PinPCores=%s, LargePages=%s), FFT=%s\n",
            phys_cores, pcores, logical_cpus, n_groups, (n_groups == 1) ? "" : "s",
            pin_on ? "on" : "off", lp_ok ? "enabled" : "off", fft_name);
#else
    (void)phys_cores;
    (void)logical_cpus;
    (void)n_groups;
    (void)pcores;
    fprintf(stderr, " Platform Accel   : Generic, FFT=%s\n", fft_name);
#endif
    fflush(stderr);
}

/*
 * Emit an actionable oversubscription warning on MPI rank 0 whenever
 * total active workers (n_mpi_ranks * omp_threads) exceed available P-cores.
 */
void fds_sys_check_oversubscription(int my_rank, int n_mpi_ranks, int omp_threads) {
    if (my_rank != 0) return;
    if (n_mpi_ranks <= 0) n_mpi_ranks = 1;
    if (omp_threads <= 0) omp_threads = 1;

    int phys_cores = 0, logical_cpus = 0, n_groups = 1;
    int pcores = fds_sys_get_physical_pcores(&phys_cores, &logical_cpus, &n_groups);
    long long total_workers = (long long)n_mpi_ranks * (long long)omp_threads;

    if (pcores > 0 && total_workers > (long long)pcores) {
        if (phys_cores > pcores) {
            fprintf(stderr,
                    " WARNING [Platform Topology]: %lld workers (%d MPI ranks x %d OpenMP threads) exceed %d P-cores (%d physical / %d logical CPUs).\n",
                    total_workers, n_mpi_ranks, omp_threads, pcores, phys_cores, logical_cpus);
        } else {
            fprintf(stderr,
                    " WARNING [Platform Topology]: %lld workers (%d MPI ranks x %d OpenMP threads) exceed %d physical cores (%d logical CPUs).\n",
                    total_workers, n_mpi_ranks, omp_threads, pcores, logical_cpus);
        }
#if defined(_WIN32)
        fprintf(stderr,
                " WARNING [Platform Topology]: Size MPI ranks x OpenMP threads <= %d physical P-cores for best scaling; on Windows, set I_MPI_WAIT_MODE=1 and I_MPI_FABRICS=shm to avoid Intel MPI spin-wait stalls (#8445).\n",
                pcores);
        if (logical_cpus > 64 && n_groups > 1) {
            fprintf(stderr,
                    " WARNING [Platform Topology]: Host spans %d Windows Processor Groups (%d logical CPUs); set KMP_AFFINITY=scatter,granularity=fine or FDS_PIN_PCORES=1 to span groups cleanly.\n",
                    n_groups, logical_cpus);
        }
#else
        (void)n_groups;
        fprintf(stderr,
                " WARNING [Platform Topology]: Size MPI ranks x OpenMP threads <= %d physical P-cores for best scaling (avoids SMT/E-core contention and MPI barrier skew).\n",
                pcores);
#endif
        fflush(stderr);
    }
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
