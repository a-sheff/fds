/*
 * Asynchronous POSIX background-thread binary I/O writer for FDS.
 *
 * Activated only when FDS is compiled with -DWITH_POSIX_AIO and the user
 * selects &DUMP ASYNC_IO=.TRUE. with ASYNC_IO_MODE='POSIX' (or 'AUTO' on
 * POSIX systems).  Each MPI rank owns at most one FIFO worker pthread that
 * drains queued pre-framed byte buffers to disk while Fortran continues
 * advancing the simulation.
 */

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)

#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct fds_aio_job {
    char *path;
    uint8_t *data;
    size_t nbytes;
    int append_mode;
    struct fds_aio_job *next;
} fds_aio_job_t;

static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cond_work  = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_cond_space = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_cond_empty = PTHREAD_COND_INITIALIZER;

static pthread_t      g_worker;
static int            g_initialized    = 0;
static int            g_shutdown       = 0;
static int            g_worker_busy    = 0;
static int            g_sticky_errno   = 0;
static size_t         g_max_bytes      = (size_t)256 * 1024 * 1024;
static size_t         g_queued_bytes   = 0;
static fds_aio_job_t *g_head           = NULL;
static fds_aio_job_t *g_tail           = NULL;

static int write_all_fd(int fd, const uint8_t *buf, size_t nbytes)
{
    size_t offset = 0;
    while (offset < nbytes) {
        ssize_t n = write(fd, buf + offset, nbytes - offset);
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
        int err = 0;

        pthread_mutex_lock(&g_mutex);
        while (g_head == NULL && !g_shutdown) {
            pthread_cond_wait(&g_cond_work, &g_mutex);
        }
        if (g_head == NULL && g_shutdown) {
            pthread_mutex_unlock(&g_mutex);
            break;
        }
        job = g_head;
        g_head = job->next;
        if (g_head == NULL) {
            g_tail = NULL;
        }
        g_worker_busy = 1;
        pthread_mutex_unlock(&g_mutex);

        /* Execute blocking POSIX file I/O off the Fortran compute thread. */
        int flags = O_WRONLY | O_CREAT | (job->append_mode ? O_APPEND : O_TRUNC);
        int fd = open(job->path, flags, (mode_t)0666);
        if (fd < 0) {
            err = (errno != 0) ? errno : EIO;
        } else {
            if (job->nbytes > 0) {
                err = write_all_fd(fd, job->data, job->nbytes);
            }
            if (close(fd) != 0 && err == 0) {
                err = (errno != 0) ? errno : EIO;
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
        if (g_head == NULL) {
            pthread_cond_broadcast(&g_cond_empty);
        }
        pthread_mutex_unlock(&g_mutex);
    }
    return NULL;
}

int fds_aio_posix_available(void)
{
    return 1;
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
    g_shutdown     = 0;
    g_worker_busy  = 0;
    g_sticky_errno = 0;
    g_queued_bytes = 0;
    g_head         = NULL;
    g_tail         = NULL;
    if (max_queue_bytes > 0) {
        g_max_bytes = max_queue_bytes;
    }
    rc = pthread_create(&g_worker, NULL, fds_aio_worker_main, NULL);
    if (rc == 0) {
        g_initialized = 1;
    }
    pthread_mutex_unlock(&g_mutex);
    return rc;
}

int fds_aio_submit(const char *path, int append_mode, const uint8_t *data, size_t nbytes)
{
    if (path == NULL) {
        return EINVAL;
    }

    size_t path_len = strlen(path);
    char *path_copy = (char *)malloc(path_len + 1);
    if (path_copy == NULL) {
        return ENOMEM;
    }
    memcpy(path_copy, path, path_len + 1);

    uint8_t *data_copy = NULL;
    if (nbytes > 0) {
        data_copy = (uint8_t *)malloc(nbytes);
        if (data_copy == NULL) {
            free(path_copy);
            return ENOMEM;
        }
        memcpy(data_copy, data, nbytes);
    }

    fds_aio_job_t *job = (fds_aio_job_t *)malloc(sizeof(fds_aio_job_t));
    if (job == NULL) {
        free(path_copy);
        free(data_copy);
        return ENOMEM;
    }
    job->path        = path_copy;
    job->data        = data_copy;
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
    while (g_queued_bytes > 0 && (g_queued_bytes + nbytes) > g_max_bytes && !g_shutdown && g_sticky_errno == 0) {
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

int fds_aio_flush(void)
{
    int err = 0;
    pthread_mutex_lock(&g_mutex);
    if (g_initialized) {
        while (g_head != NULL || g_worker_busy) {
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
        while (g_head != NULL || g_worker_busy) {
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
        g_initialized = 0;
        g_shutdown    = 0;
        pthread_mutex_unlock(&g_mutex);
    }
    return err;
}

#else

int fds_aio_posix_available(void)
{
    return 0;
}

int fds_aio_init(size_t max_queue_bytes)
{
    (void)max_queue_bytes;
    return ENOTSUP;
}

int fds_aio_submit(const char *path, int append_mode, const uint8_t *data, size_t nbytes)
{
    (void)path;
    (void)append_mode;
    (void)data;
    (void)nbytes;
    return ENOTSUP;
}

int fds_aio_flush(void)
{
    return 0;
}

int fds_aio_get_error(void)
{
    return 0;
}

int fds_aio_shutdown(void)
{
    return 0;
}

#endif
