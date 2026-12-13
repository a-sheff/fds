/*
 * Cross-platform zero-copy asynchronous background-thread binary I/O writer for FDS.
 *
 * Supports:
 *   - POSIX (Linux & macOS): pthreads worker + RLIMIT_NOFILE-bounded open-FD
 *     LRU cache (strictly <= 64-128 FDs/rank, closing all cached FDs on flush,
 *     restart, and shutdown) + optional Linux io_uring write acceleration
 *     when compiled with -DWITH_IO_URING.
 *   - Windows (#ifdef _WIN32): native Win32 CreateThread + CRITICAL_SECTION +
 *     CONDITION_VARIABLE + CreateFileA(FILE_FLAG_SEQUENTIAL_SCAN) + WriteFile
 *     with bounded HANDLE LRU cache (<= 64 handles/rank).
 *   - Zero-copy staging handoff: Fortran allocates staging buffers via
 *     fds_aio_alloc/fds_aio_realloc, fills directly via fds_aio_memcpy, and
 *     transfers pointer ownership via fds_aio_submit_owned with zero malloc/copy
 *     on submit.
 */

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Common zero-copy heap helpers callable from Fortran ISO_C_BINDING. */

void *fds_aio_alloc(size_t nbytes)
{
    return malloc(nbytes > 0 ? nbytes : (size_t)1);
}

void *fds_aio_realloc(void *ptr, size_t nbytes)
{
    return realloc(ptr, nbytes > 0 ? nbytes : (size_t)1);
}

void fds_aio_free(void *ptr)
{
    free(ptr);
}

void fds_aio_memcpy(void *dst, size_t dst_off, const void *src, size_t nbytes)
{
    if (nbytes > 0 && dst != NULL && src != NULL) {
        memcpy((uint8_t *)dst + dst_off, src, nbytes);
    }
}

typedef struct fds_aio_job {
    char *path;
    uint8_t *data;
    size_t nbytes;
    int append_mode;
    struct fds_aio_job *next;
} fds_aio_job_t;

#define FDS_AIO_FD_CACHE_MAX 128

#if !defined(_WIN32)

#include <fcntl.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

/* Optional Linux io_uring backend (Source/fds_io_uring.c). */
extern int  fds_io_uring_available(void);
extern int  fds_io_uring_init(unsigned queue_depth);
extern int  fds_io_uring_write_fd(int fd, const uint8_t *buf, size_t nbytes, int append_mode);
extern void fds_io_uring_shutdown(void);

typedef struct fds_aio_fd_entry {
    char    *path;
    int      fd;
    uint64_t last_tick;
} fds_aio_fd_entry_t;

static pthread_mutex_t g_mutex      = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cond_work  = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_cond_space = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_cond_empty = PTHREAD_COND_INITIALIZER;

static pthread_t      g_worker;
static int            g_initialized      = 0;
static int            g_shutdown         = 0;
static int            g_worker_busy      = 0;
static int            g_sticky_errno     = 0;
static int            g_use_io_uring     = 0;
static uint64_t       g_flush_close_req  = 0;
static uint64_t       g_flush_close_done = 0;
static size_t         g_max_bytes        = (size_t)256 * 1024 * 1024;
static size_t         g_queued_bytes     = 0;
static fds_aio_job_t *g_head             = NULL;
static fds_aio_job_t *g_tail             = NULL;

/* Worker-thread-exclusive open-FD LRU cache (zero lock contention). */
static fds_aio_fd_entry_t g_fd_cache[FDS_AIO_FD_CACHE_MAX];
static size_t             g_fd_cache_cap  = 64;
static size_t             g_fd_cache_len  = 0;
static uint64_t           g_fd_cache_tick = 0;

static size_t compute_fd_cache_cap(void)
{
    struct rlimit rl;
    size_t cap = 64;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
        size_t soft_limit = (size_t)rl.rlim_cur;
        cap = soft_limit / 4;
    }
    if (cap < 16) {
        cap = 16;
    }
    if (cap > FDS_AIO_FD_CACHE_MAX) {
        cap = FDS_AIO_FD_CACHE_MAX;
    }
    return cap;
}

static int fd_cache_close_entry(size_t idx)
{
    int err = 0;
    if (g_fd_cache[idx].fd >= 0) {
        if (close(g_fd_cache[idx].fd) != 0) {
            err = (errno != 0) ? errno : EIO;
        }
        g_fd_cache[idx].fd = -1;
    }
    free(g_fd_cache[idx].path);
    g_fd_cache[idx].path = NULL;
    g_fd_cache[idx].last_tick = 0;
    if (idx + 1 < g_fd_cache_len) {
        g_fd_cache[idx] = g_fd_cache[g_fd_cache_len - 1];
        g_fd_cache[g_fd_cache_len - 1].path = NULL;
        g_fd_cache[g_fd_cache_len - 1].fd = -1;
        g_fd_cache[g_fd_cache_len - 1].last_tick = 0;
    }
    g_fd_cache_len--;
    return err;
}

static int fd_cache_close_all(void)
{
    int first_err = 0;
    while (g_fd_cache_len > 0) {
        int err = fd_cache_close_entry(g_fd_cache_len - 1);
        if (err != 0 && first_err == 0) {
            first_err = err;
        }
    }
    return first_err;
}

static int fd_cache_evict_path(const char *path)
{
    for (size_t i = 0; i < g_fd_cache_len; i++) {
        if (strcmp(g_fd_cache[i].path, path) == 0) {
            return fd_cache_close_entry(i);
        }
    }
    return 0;
}

static int fd_cache_evict_lru(void)
{
    if (g_fd_cache_len == 0) {
        return 0;
    }
    size_t victim = 0;
    uint64_t min_tick = g_fd_cache[0].last_tick;
    for (size_t i = 1; i < g_fd_cache_len; i++) {
        if (g_fd_cache[i].last_tick < min_tick) {
            min_tick = g_fd_cache[i].last_tick;
            victim = i;
        }
    }
    return fd_cache_close_entry(victim);
}

static int open_with_retry(const char *path, int flags, int *out_fd, int *evict_err)
{
    int fd;
    do {
        fd = open(path, flags, (mode_t)0666);
    } while (fd < 0 && errno == EINTR);

    if (fd < 0 && (errno == EMFILE || errno == ENFILE) && g_fd_cache_len > 0) {
        int cerr = fd_cache_close_all();
        if (cerr != 0 && *evict_err == 0) {
            *evict_err = cerr;
        }
        do {
            fd = open(path, flags, (mode_t)0666);
        } while (fd < 0 && errno == EINTR);
    }

    if (fd < 0) {
        return (errno != 0) ? errno : EIO;
    }
    *out_fd = fd;
    return 0;
}

static int fd_cache_get_append_fd(const char *path, int *out_fd, int *close_after_write)
{
    *out_fd = -1;
    *close_after_write = 0;

    for (size_t i = 0; i < g_fd_cache_len; i++) {
        if (strcmp(g_fd_cache[i].path, path) == 0) {
            g_fd_cache[i].last_tick = ++g_fd_cache_tick;
            *out_fd = g_fd_cache[i].fd;
            return 0;
        }
    }

    int err = 0;
    if (g_fd_cache_len >= g_fd_cache_cap) {
        int eerr = fd_cache_evict_lru();
        if (eerr != 0 && err == 0) {
            err = eerr;
        }
    }

    int fd = -1;
    int oerr = open_with_retry(path, O_WRONLY | O_APPEND, &fd, &err);
    if (oerr != 0) {
        return (err != 0) ? err : oerr;
    }

    size_t plen = strlen(path);
    char *pcopy = (char *)malloc(plen + 1);
    if (pcopy == NULL || g_fd_cache_len >= g_fd_cache_cap) {
        free(pcopy);
        *out_fd = fd;
        *close_after_write = 1;
        return err;
    }
    memcpy(pcopy, path, plen + 1);
    g_fd_cache[g_fd_cache_len].path = pcopy;
    g_fd_cache[g_fd_cache_len].fd = fd;
    g_fd_cache[g_fd_cache_len].last_tick = ++g_fd_cache_tick;
    g_fd_cache_len++;
    *out_fd = fd;
    return err;
}

static int write_all_fd(int fd, const uint8_t *buf, size_t nbytes, int append_mode)
{
    if (nbytes == 0) {
        return 0;
    }
    if (g_use_io_uring) {
        int urc = fds_io_uring_write_fd(fd, buf, nbytes, append_mode);
        if (urc != ENOTSUP) {
            return urc;
        }
    }
    const size_t max_chunk = (size_t)0x40000000U;
    size_t offset = 0;
    while (offset < nbytes) {
        size_t remaining = nbytes - offset;
        size_t to_write = (remaining > max_chunk) ? max_chunk : remaining;
        ssize_t n = write(fd, buf + offset, to_write);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return (errno != 0) ? errno : EIO;
        }
        if (n == 0) {
            return EIO;
        }
        offset += (size_t)n;
    }
    return 0;
}

static void *fds_aio_worker_main(void *arg)
{
    (void)arg;
    for (;;) {
        fds_aio_job_t *job = NULL;
        int do_flush_close = 0;
        uint64_t flush_target = 0;
        int err = 0;

        pthread_mutex_lock(&g_mutex);
        while (g_head == NULL && !g_shutdown && g_flush_close_done >= g_flush_close_req) {
            pthread_cond_wait(&g_cond_work, &g_mutex);
        }
        if (g_head != NULL) {
            job = g_head;
            g_head = job->next;
            if (g_head == NULL) {
                g_tail = NULL;
            }
            g_worker_busy = 1;
        } else if (g_flush_close_done < g_flush_close_req) {
            do_flush_close = 1;
            flush_target = g_flush_close_req;
            g_worker_busy = 1;
        } else if (g_shutdown) {
            pthread_mutex_unlock(&g_mutex);
            break;
        }
        pthread_mutex_unlock(&g_mutex);

        if (do_flush_close) {
            err = fd_cache_close_all();
            pthread_mutex_lock(&g_mutex);
            if (err != 0 && g_sticky_errno == 0) {
                g_sticky_errno = err;
            }
            g_flush_close_done = flush_target;
            g_worker_busy = 0;
            if (g_head == NULL) {
                pthread_cond_broadcast(&g_cond_empty);
            }
            pthread_mutex_unlock(&g_mutex);
            continue;
        }

        /* Execute blocking POSIX (or io_uring) write off the Fortran compute thread. */
        if (job->append_mode) {
            int fd = -1;
            int close_after = 0;
            err = fd_cache_get_append_fd(job->path, &fd, &close_after);
            if (fd >= 0) {
                if (job->nbytes > 0) {
                    int werr = write_all_fd(fd, job->data, job->nbytes, 1);
                    if (werr != 0 && err == 0) {
                        err = werr;
                    }
                    if (werr != 0 && !close_after) {
                        (void)fd_cache_evict_path(job->path);
                    }
                }
                if (close_after) {
                    if (close(fd) != 0 && err == 0) {
                        err = (errno != 0) ? errno : EIO;
                    }
                }
            }
        } else {
            int eerr = fd_cache_evict_path(job->path);
            if (eerr != 0 && err == 0) {
                err = eerr;
            }
            int fd = -1;
            int oerr = open_with_retry(job->path, O_WRONLY | O_CREAT | O_TRUNC, &fd, &err);
            if (oerr != 0) {
                if (err == 0) {
                    err = oerr;
                }
            } else {
                if (job->nbytes > 0) {
                    int werr = write_all_fd(fd, job->data, job->nbytes, 0);
                    if (werr != 0 && err == 0) {
                        err = werr;
                    }
                }
                if (close(fd) != 0 && err == 0) {
                    err = (errno != 0) ? errno : EIO;
                }
            }
        }

        size_t job_bytes = job->nbytes;
        free(job->path);
        free(job->data);
        free(job);

        pthread_mutex_lock(&g_mutex);
        if (err != 0 && g_sticky_errno == 0) {
            g_sticky_errno = err;
        }
        if (g_queued_bytes >= job_bytes) {
            g_queued_bytes -= job_bytes;
        } else {
            g_queued_bytes = 0;
        }
        g_worker_busy = 0;
        pthread_cond_broadcast(&g_cond_space);
        if (g_head == NULL && g_flush_close_done >= g_flush_close_req) {
            pthread_cond_broadcast(&g_cond_empty);
        }
        pthread_mutex_unlock(&g_mutex);
    }

    int cerr = fd_cache_close_all();
    if (cerr != 0) {
        pthread_mutex_lock(&g_mutex);
        if (g_sticky_errno == 0) {
            g_sticky_errno = cerr;
        }
        pthread_mutex_unlock(&g_mutex);
    }
    return NULL;
}

int fds_aio_posix_available(void)
{
    return 1;
}

int fds_aio_fd_cache_cap(void)
{
    return (int)g_fd_cache_cap;
}

int fds_aio_init(size_t max_queue_bytes)
{
    int rc = 0;
    pthread_mutex_lock(&g_mutex);
    if (g_initialized) {
        if (max_queue_bytes > 0) {
            g_max_bytes = max_queue_bytes;
        }
        pthread_mutex_unlock(&g_mutex);
        return 0;
    }
    g_shutdown         = 0;
    g_worker_busy      = 0;
    g_sticky_errno     = 0;
    g_flush_close_req  = 0;
    g_flush_close_done = 0;
    g_queued_bytes     = 0;
    g_head             = NULL;
    g_tail             = NULL;
    g_fd_cache_cap     = compute_fd_cache_cap();
    g_fd_cache_len     = 0;
    g_fd_cache_tick    = 0;
    g_use_io_uring     = 0;
    if (fds_io_uring_available() && fds_io_uring_init(64U) == 0) {
        g_use_io_uring = 1;
    }
    if (max_queue_bytes > 0) {
        g_max_bytes = max_queue_bytes;
    }
    rc = pthread_create(&g_worker, NULL, fds_aio_worker_main, NULL);
    if (rc == 0) {
        g_initialized = 1;
    } else if (g_use_io_uring) {
        fds_io_uring_shutdown();
        g_use_io_uring = 0;
    }
    pthread_mutex_unlock(&g_mutex);
    return rc;
}

/*
 * Zero-copy submission: transfers ownership of owned_data (allocated via
 * fds_aio_alloc/fds_aio_realloc) to the worker queue.  On any error, this
 * function frees owned_data so callers never leak.
 */
int fds_aio_submit_owned(const char *path, int append_mode, uint8_t *owned_data, size_t nbytes)
{
    if (path == NULL) {
        free(owned_data);
        return EINVAL;
    }
    if (nbytes > 0 && owned_data == NULL) {
        return EINVAL;
    }

    size_t path_len = strlen(path);
    char *path_copy = (char *)malloc(path_len + 1);
    if (path_copy == NULL) {
        free(owned_data);
        return ENOMEM;
    }
    memcpy(path_copy, path, path_len + 1);

    fds_aio_job_t *job = (fds_aio_job_t *)malloc(sizeof(fds_aio_job_t));
    if (job == NULL) {
        free(path_copy);
        free(owned_data);
        return ENOMEM;
    }
    job->path        = path_copy;
    job->data        = owned_data;
    job->nbytes      = nbytes;
    job->append_mode = append_mode;
    job->next        = NULL;

    pthread_mutex_lock(&g_mutex);
    if (!g_initialized || g_shutdown) {
        pthread_mutex_unlock(&g_mutex);
        free(job->path);
        free(job->data);
        free(job);
        return EINVAL;
    }
    if (g_sticky_errno != 0) {
        int err = g_sticky_errno;
        pthread_mutex_unlock(&g_mutex);
        free(job->path);
        free(job->data);
        free(job);
        return err;
    }

    /*
     * Bounded memory backpressure: wait if adding this frame would exceed
     * g_max_bytes, EXCEPT when the queue is completely empty so a single
     * oversized frame can never deadlock.
     */
    while (g_queued_bytes > 0 && (nbytes > g_max_bytes || g_queued_bytes > g_max_bytes - nbytes) &&
           !g_shutdown && g_sticky_errno == 0) {
        pthread_cond_wait(&g_cond_space, &g_mutex);
    }

    if (g_sticky_errno != 0 || g_shutdown) {
        int err = (g_sticky_errno != 0) ? g_sticky_errno : ECANCELED;
        pthread_mutex_unlock(&g_mutex);
        free(job->path);
        free(job->data);
        free(job);
        return err;
    }

    if (g_tail != NULL) {
        g_tail->next = job;
    } else {
        g_head = job;
    }
    g_tail = job;
    g_queued_bytes += nbytes;
    pthread_cond_signal(&g_cond_work);
    pthread_mutex_unlock(&g_mutex);
    return 0;
}

int fds_aio_submit(const char *path, int append_mode, const uint8_t *data, size_t nbytes)
{
    if (path == NULL) {
        return EINVAL;
    }
    if (nbytes > 0 && data == NULL) {
        return EINVAL;
    }
    uint8_t *data_copy = NULL;
    if (nbytes > 0) {
        data_copy = (uint8_t *)malloc(nbytes);
        if (data_copy == NULL) {
            return ENOMEM;
        }
        memcpy(data_copy, data, nbytes);
    }
    return fds_aio_submit_owned(path, append_mode, data_copy, nbytes);
}

/*
 * Drain all queued writes AND close every cached open file descriptor cleanly.
 * Called on DT_FLUSH, before DUMP_RESTART, and on STOP_STATUS / shutdown.
 */
int fds_aio_flush(void)
{
    int err = 0;
    pthread_mutex_lock(&g_mutex);
    if (g_initialized) {
        uint64_t target = ++g_flush_close_req;
        pthread_cond_signal(&g_cond_work);
        while (g_head != NULL || g_worker_busy || g_flush_close_done < target) {
            pthread_cond_wait(&g_cond_empty, &g_mutex);
        }
        err = g_sticky_errno;
    }
    pthread_mutex_unlock(&g_mutex);
    return err;
}

int fds_aio_get_error(void)
{
    int err = 0;
    pthread_mutex_lock(&g_mutex);
    err = g_sticky_errno;
    pthread_mutex_unlock(&g_mutex);
    return err;
}

int fds_aio_shutdown(void)
{
    int err = 0;
    int need_join = 0;
    pthread_mutex_lock(&g_mutex);
    if (g_initialized) {
        uint64_t target = ++g_flush_close_req;
        pthread_cond_signal(&g_cond_work);
        while (g_head != NULL || g_worker_busy || g_flush_close_done < target) {
            pthread_cond_wait(&g_cond_empty, &g_mutex);
        }
        g_shutdown = 1;
        pthread_cond_broadcast(&g_cond_work);
        pthread_cond_broadcast(&g_cond_space);
        need_join = 1;
    }
    pthread_mutex_unlock(&g_mutex);

    if (need_join) {
        (void)pthread_join(g_worker, NULL);
        pthread_mutex_lock(&g_mutex);
        err = g_sticky_errno;
        if (g_use_io_uring) {
            fds_io_uring_shutdown();
            g_use_io_uring = 0;
        }
        g_initialized = 0;
        g_shutdown    = 0;
        pthread_mutex_unlock(&g_mutex);
    }
    return err;
}

#else /* _WIN32 native Win32 backend */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

typedef struct fds_aio_handle_entry {
    char    *path;
    HANDLE   handle;
    uint64_t last_tick;
} fds_aio_handle_entry_t;

static INIT_ONCE          g_init_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION   g_cs;
static CONDITION_VARIABLE g_cv_work;
static CONDITION_VARIABLE g_cv_space;
static CONDITION_VARIABLE g_cv_empty;

static HANDLE         g_worker           = NULL;
static int            g_initialized      = 0;
static int            g_shutdown         = 0;
static int            g_worker_busy      = 0;
static int            g_sticky_errno     = 0;
static uint64_t       g_flush_close_req  = 0;
static uint64_t       g_flush_close_done = 0;
static size_t         g_max_bytes        = (size_t)256 * 1024 * 1024;
static size_t         g_queued_bytes     = 0;
static fds_aio_job_t *g_head             = NULL;
static fds_aio_job_t *g_tail             = NULL;

static fds_aio_handle_entry_t g_h_cache[FDS_AIO_FD_CACHE_MAX];
static const size_t           g_h_cache_cap  = 64;
static size_t                 g_h_cache_len  = 0;
static uint64_t               g_h_cache_tick = 0;

static BOOL CALLBACK init_sync_once(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
    (void)once;
    (void)param;
    (void)ctx;
    InitializeCriticalSection(&g_cs);
    InitializeConditionVariable(&g_cv_work);
    InitializeConditionVariable(&g_cv_space);
    InitializeConditionVariable(&g_cv_empty);
    return TRUE;
}

static void ensure_sync_init(void)
{
    (void)InitOnceExecuteOnce(&g_init_once, init_sync_once, NULL, NULL);
}

static int win_err_to_errno(DWORD werr)
{
    return (werr != 0) ? (int)werr : EIO;
}

static int h_cache_close_entry(size_t idx)
{
    int err = 0;
    if (g_h_cache[idx].handle != INVALID_HANDLE_VALUE) {
        if (!CloseHandle(g_h_cache[idx].handle)) {
            err = win_err_to_errno(GetLastError());
        }
        g_h_cache[idx].handle = INVALID_HANDLE_VALUE;
    }
    free(g_h_cache[idx].path);
    g_h_cache[idx].path = NULL;
    g_h_cache[idx].last_tick = 0;
    if (idx + 1 < g_h_cache_len) {
        g_h_cache[idx] = g_h_cache[g_h_cache_len - 1];
        g_h_cache[g_h_cache_len - 1].path = NULL;
        g_h_cache[g_h_cache_len - 1].handle = INVALID_HANDLE_VALUE;
        g_h_cache[g_h_cache_len - 1].last_tick = 0;
    }
    g_h_cache_len--;
    return err;
}

static int h_cache_close_all(void)
{
    int first_err = 0;
    while (g_h_cache_len > 0) {
        int err = h_cache_close_entry(g_h_cache_len - 1);
        if (err != 0 && first_err == 0) {
            first_err = err;
        }
    }
    return first_err;
}

static int h_cache_evict_path(const char *path)
{
    for (size_t i = 0; i < g_h_cache_len; i++) {
        if (strcmp(g_h_cache[i].path, path) == 0) {
            return h_cache_close_entry(i);
        }
    }
    return 0;
}

static int h_cache_evict_lru(void)
{
    if (g_h_cache_len == 0) {
        return 0;
    }
    size_t victim = 0;
    uint64_t min_tick = g_h_cache[0].last_tick;
    for (size_t i = 1; i < g_h_cache_len; i++) {
        if (g_h_cache[i].last_tick < min_tick) {
            min_tick = g_h_cache[i].last_tick;
            victim = i;
        }
    }
    return h_cache_close_entry(victim);
}

static int h_cache_get_append_handle(const char *path, HANDLE *out_h, int *close_after)
{
    *out_h = INVALID_HANDLE_VALUE;
    *close_after = 0;

    for (size_t i = 0; i < g_h_cache_len; i++) {
        if (strcmp(g_h_cache[i].path, path) == 0) {
            g_h_cache[i].last_tick = ++g_h_cache_tick;
            *out_h = g_h_cache[i].handle;
            return 0;
        }
    }

    int err = 0;
    if (g_h_cache_len >= g_h_cache_cap) {
        int eerr = h_cache_evict_lru();
        if (eerr != 0 && err == 0) {
            err = eerr;
        }
    }

    HANDLE h = CreateFileA(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h == INVALID_HANDLE_VALUE && GetLastError() == ERROR_TOO_MANY_OPEN_FILES && g_h_cache_len > 0) {
        int cerr = h_cache_close_all();
        if (cerr != 0 && err == 0) {
            err = cerr;
        }
        h = CreateFileA(path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        NULL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    }
    if (h == INVALID_HANDLE_VALUE) {
        return (err != 0) ? err : win_err_to_errno(GetLastError());
    }

    size_t plen = strlen(path);
    char *pcopy = (char *)malloc(plen + 1);
    if (pcopy == NULL || g_h_cache_len >= g_h_cache_cap) {
        free(pcopy);
        *out_h = h;
        *close_after = 1;
        return err;
    }
    memcpy(pcopy, path, plen + 1);
    g_h_cache[g_h_cache_len].path = pcopy;
    g_h_cache[g_h_cache_len].handle = h;
    g_h_cache[g_h_cache_len].last_tick = ++g_h_cache_tick;
    g_h_cache_len++;
    *out_h = h;
    return err;
}

static int write_all_handle(HANDLE h, const uint8_t *buf, size_t nbytes)
{
    const size_t max_chunk = (size_t)0x40000000U;
    size_t offset = 0;
    while (offset < nbytes) {
        size_t rem = nbytes - offset;
        DWORD to_write = (DWORD)((rem > max_chunk) ? max_chunk : rem);
        DWORD written = 0;
        if (!WriteFile(h, buf + offset, to_write, &written, NULL)) {
            return win_err_to_errno(GetLastError());
        }
        if (written == 0) {
            return EIO;
        }
        offset += (size_t)written;
    }
    return 0;
}

static DWORD WINAPI fds_aio_win_worker_main(LPVOID arg)
{
    (void)arg;
    for (;;) {
        fds_aio_job_t *job = NULL;
        int do_flush_close = 0;
        uint64_t flush_target = 0;
        int err = 0;

        EnterCriticalSection(&g_cs);
        while (g_head == NULL && !g_shutdown && g_flush_close_done >= g_flush_close_req) {
            SleepConditionVariableCS(&g_cv_work, &g_cs, INFINITE);
        }
        if (g_head != NULL) {
            job = g_head;
            g_head = job->next;
            if (g_head == NULL) {
                g_tail = NULL;
            }
            g_worker_busy = 1;
        } else if (g_flush_close_done < g_flush_close_req) {
            do_flush_close = 1;
            flush_target = g_flush_close_req;
            g_worker_busy = 1;
        } else if (g_shutdown) {
            LeaveCriticalSection(&g_cs);
            break;
        }
        LeaveCriticalSection(&g_cs);

        if (do_flush_close) {
            err = h_cache_close_all();
            EnterCriticalSection(&g_cs);
            if (err != 0 && g_sticky_errno == 0) {
                g_sticky_errno = err;
            }
            g_flush_close_done = flush_target;
            g_worker_busy = 0;
            if (g_head == NULL) {
                WakeAllConditionVariable(&g_cv_empty);
            }
            LeaveCriticalSection(&g_cs);
            continue;
        }

        if (job->append_mode) {
            HANDLE h = INVALID_HANDLE_VALUE;
            int close_after = 0;
            err = h_cache_get_append_handle(job->path, &h, &close_after);
            if (h != INVALID_HANDLE_VALUE) {
                if (job->nbytes > 0) {
                    int werr = write_all_handle(h, job->data, job->nbytes);
                    if (werr != 0 && err == 0) {
                        err = werr;
                    }
                    if (werr != 0 && !close_after) {
                        (void)h_cache_evict_path(job->path);
                    }
                }
                if (close_after) {
                    if (!CloseHandle(h) && err == 0) {
                        err = win_err_to_errno(GetLastError());
                    }
                }
            }
        } else {
            int eerr = h_cache_evict_path(job->path);
            if (eerr != 0 && err == 0) {
                err = eerr;
            }
            HANDLE h = CreateFileA(job->path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
            if (h == INVALID_HANDLE_VALUE) {
                if (err == 0) {
                    err = win_err_to_errno(GetLastError());
                }
            } else {
                if (job->nbytes > 0) {
                    int werr = write_all_handle(h, job->data, job->nbytes);
                    if (werr != 0 && err == 0) {
                        err = werr;
                    }
                }
                if (!CloseHandle(h) && err == 0) {
                    err = win_err_to_errno(GetLastError());
                }
            }
        }

        size_t job_bytes = job->nbytes;
        free(job->path);
        free(job->data);
        free(job);

        EnterCriticalSection(&g_cs);
        if (err != 0 && g_sticky_errno == 0) {
            g_sticky_errno = err;
        }
        if (g_queued_bytes >= job_bytes) {
            g_queued_bytes -= job_bytes;
        } else {
            g_queued_bytes = 0;
        }
        g_worker_busy = 0;
        WakeAllConditionVariable(&g_cv_space);
        if (g_head == NULL && g_flush_close_done >= g_flush_close_req) {
            WakeAllConditionVariable(&g_cv_empty);
        }
        LeaveCriticalSection(&g_cs);
    }

    int cerr = h_cache_close_all();
    if (cerr != 0) {
        EnterCriticalSection(&g_cs);
        if (g_sticky_errno == 0) {
            g_sticky_errno = cerr;
        }
        LeaveCriticalSection(&g_cs);
    }
    return 0;
}

int fds_aio_posix_available(void)
{
    return 1;
}

int fds_aio_fd_cache_cap(void)
{
    return (int)g_h_cache_cap;
}

int fds_aio_init(size_t max_queue_bytes)
{
    ensure_sync_init();
    EnterCriticalSection(&g_cs);
    if (g_initialized) {
        if (max_queue_bytes > 0) {
            g_max_bytes = max_queue_bytes;
        }
        LeaveCriticalSection(&g_cs);
        return 0;
    }
    g_shutdown         = 0;
    g_worker_busy      = 0;
    g_sticky_errno     = 0;
    g_flush_close_req  = 0;
    g_flush_close_done = 0;
    g_queued_bytes     = 0;
    g_head             = NULL;
    g_tail             = NULL;
    g_h_cache_len      = 0;
    g_h_cache_tick     = 0;
    if (max_queue_bytes > 0) {
        g_max_bytes = max_queue_bytes;
    }
    g_worker = CreateThread(NULL, 0, fds_aio_win_worker_main, NULL, 0, NULL);
    int rc = 0;
    if (g_worker != NULL) {
        g_initialized = 1;
    } else {
        rc = win_err_to_errno(GetLastError());
    }
    LeaveCriticalSection(&g_cs);
    return rc;
}

int fds_aio_submit_owned(const char *path, int append_mode, uint8_t *owned_data, size_t nbytes)
{
    if (path == NULL) {
        free(owned_data);
        return EINVAL;
    }
    if (nbytes > 0 && owned_data == NULL) {
        return EINVAL;
    }

    size_t path_len = strlen(path);
    char *path_copy = (char *)malloc(path_len + 1);
    if (path_copy == NULL) {
        free(owned_data);
        return ENOMEM;
    }
    memcpy(path_copy, path, path_len + 1);

    fds_aio_job_t *job = (fds_aio_job_t *)malloc(sizeof(fds_aio_job_t));
    if (job == NULL) {
        free(path_copy);
        free(owned_data);
        return ENOMEM;
    }
    job->path        = path_copy;
    job->data        = owned_data;
    job->nbytes      = nbytes;
    job->append_mode = append_mode;
    job->next        = NULL;

    ensure_sync_init();
    EnterCriticalSection(&g_cs);
    if (!g_initialized || g_shutdown) {
        LeaveCriticalSection(&g_cs);
        free(job->path);
        free(job->data);
        free(job);
        return EINVAL;
    }
    if (g_sticky_errno != 0) {
        int err = g_sticky_errno;
        LeaveCriticalSection(&g_cs);
        free(job->path);
        free(job->data);
        free(job);
        return err;
    }

    while (g_queued_bytes > 0 && (nbytes > g_max_bytes || g_queued_bytes > g_max_bytes - nbytes) &&
           !g_shutdown && g_sticky_errno == 0) {
        SleepConditionVariableCS(&g_cv_space, &g_cs, INFINITE);
    }

    if (g_sticky_errno != 0 || g_shutdown) {
        int err = (g_sticky_errno != 0) ? g_sticky_errno : EIO;
        LeaveCriticalSection(&g_cs);
        free(job->path);
        free(job->data);
        free(job);
        return err;
    }

    if (g_tail != NULL) {
        g_tail->next = job;
    } else {
        g_head = job;
    }
    g_tail = job;
    g_queued_bytes += nbytes;
    WakeConditionVariable(&g_cv_work);
    LeaveCriticalSection(&g_cs);
    return 0;
}

int fds_aio_submit(const char *path, int append_mode, const uint8_t *data, size_t nbytes)
{
    if (path == NULL) {
        return EINVAL;
    }
    if (nbytes > 0 && data == NULL) {
        return EINVAL;
    }
    uint8_t *data_copy = NULL;
    if (nbytes > 0) {
        data_copy = (uint8_t *)malloc(nbytes);
        if (data_copy == NULL) {
            return ENOMEM;
        }
        memcpy(data_copy, data, nbytes);
    }
    return fds_aio_submit_owned(path, append_mode, data_copy, nbytes);
}

int fds_aio_flush(void)
{
    int err = 0;
    ensure_sync_init();
    EnterCriticalSection(&g_cs);
    if (g_initialized) {
        uint64_t target = ++g_flush_close_req;
        WakeConditionVariable(&g_cv_work);
        while (g_head != NULL || g_worker_busy || g_flush_close_done < target) {
            SleepConditionVariableCS(&g_cv_empty, &g_cs, INFINITE);
        }
        err = g_sticky_errno;
    }
    LeaveCriticalSection(&g_cs);
    return err;
}

int fds_aio_get_error(void)
{
    int err = 0;
    ensure_sync_init();
    EnterCriticalSection(&g_cs);
    err = g_sticky_errno;
    LeaveCriticalSection(&g_cs);
    return err;
}

int fds_aio_shutdown(void)
{
    int err = 0;
    HANDLE worker_to_join = NULL;
    ensure_sync_init();
    EnterCriticalSection(&g_cs);
    if (g_initialized) {
        uint64_t target = ++g_flush_close_req;
        WakeConditionVariable(&g_cv_work);
        while (g_head != NULL || g_worker_busy || g_flush_close_done < target) {
            SleepConditionVariableCS(&g_cv_empty, &g_cs, INFINITE);
        }
        g_shutdown = 1;
        WakeAllConditionVariable(&g_cv_work);
        WakeAllConditionVariable(&g_cv_space);
        worker_to_join = g_worker;
        g_worker = NULL;
    }
    LeaveCriticalSection(&g_cs);

    if (worker_to_join != NULL) {
        (void)WaitForSingleObject(worker_to_join, INFINITE);
        CloseHandle(worker_to_join);
        EnterCriticalSection(&g_cs);
        err = g_sticky_errno;
        g_initialized = 0;
        g_shutdown    = 0;
        LeaveCriticalSection(&g_cs);
    }
    return err;
}

#endif
