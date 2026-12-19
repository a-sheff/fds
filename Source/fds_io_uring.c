/*
 * Optional Linux io_uring write helper for FDS asynchronous binary output (D2-L3).
 *
 * Guarded strictly by #if defined(WITH_IO_URING) && defined(__linux__).
 * Requires Linux kernel >= 5.10 (for IOSQE_IO_LINK / offset=-1 append writes)
 * and liburing (-DWITH_IO_URING -luring).  When WITH_IO_URING is not defined
 * (default on macOS, Windows, and standard Linux builds), this translation unit
 * compiles to clean C99 stubs with zero external dependencies.
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <stddef.h>
#include <stdint.h>

#if defined(WITH_IO_URING) && defined(__linux__)

#include <liburing.h>

static struct io_uring g_ring;
static int g_ring_ready = 0;
static unsigned g_ring_depth = 0;

int fds_io_uring_available(void)
{
    if (g_ring_ready) {
        return 1;
    }
    struct io_uring probe_ring;
    int rc = io_uring_queue_init(8, &probe_ring, 0);
    if (rc < 0) {
        return 0;
    }
    io_uring_queue_exit(&probe_ring);
    return 1;
}

int fds_io_uring_init(unsigned queue_depth)
{
    if (g_ring_ready) {
        return 0;
    }
    unsigned qd = (queue_depth >= 8U) ? queue_depth : 32U;
    if (qd > 256U) {
        qd = 256U;
    }
    int rc = io_uring_queue_init(qd, &g_ring, 0);
    if (rc < 0) {
        return -rc;
    }
    g_ring_depth = qd;
    g_ring_ready = 1;
    return 0;
}

/*
 * Write nbytes from buf to fd using io_uring SQE submission.
 * For append_mode != 0, offset is passed as (uint64_t)-1 so Linux >= 5.10
 * honors O_APPEND atomically; for append_mode == 0 (one-shot replace files),
 * explicit sequential byte offsets are batched across up to 8 SQEs per submit.
 */
int fds_io_uring_write_fd(int fd, const uint8_t *buf, size_t nbytes, int append_mode)
{
    if (!g_ring_ready) {
        return ENOTSUP;
    }
    if (nbytes == 0) {
        return 0;
    }
    if (buf == NULL || fd < 0) {
        return EINVAL;
    }

    const size_t max_chunk = (size_t)0x04000000U; /* 64 MiB per SQE */
    size_t offset = 0;

    if (append_mode) {
        while (offset < nbytes) {
            size_t rem = nbytes - offset;
            size_t to_write = (rem > max_chunk) ? max_chunk : rem;
            struct io_uring_sqe *sqe = io_uring_get_sqe(&g_ring);
            if (sqe == NULL) {
                int sret = io_uring_submit(&g_ring);
                if (sret < 0) {
                    return -sret;
                }
                sqe = io_uring_get_sqe(&g_ring);
                if (sqe == NULL) {
                    return EIO;
                }
            }
            io_uring_prep_write(sqe, fd, buf + offset, (unsigned)to_write, (uint64_t)-1);
            int sret = io_uring_submit(&g_ring);
            if (sret < 0) {
                if (-sret == EINTR) {
                    continue;
                }
                return -sret;
            }
            struct io_uring_cqe *cqe = NULL;
            int wret;
            do {
                wret = io_uring_wait_cqe(&g_ring, &cqe);
            } while (wret == -EINTR);
            if (wret < 0) {
                return -wret;
            }
            int res = cqe->res;
            io_uring_cqe_seen(&g_ring, cqe);
            if (res < 0) {
                if (-res == EINTR || -res == EAGAIN) {
                    continue;
                }
                return -res;
            }
            if (res == 0) {
                return EIO;
            }
            offset += (size_t)res;
        }
        return 0;
    }

    /* Non-append replace file: batch double/multi-buffered SQEs at explicit offsets. */
    const unsigned max_batch = (g_ring_depth >= 16U) ? 8U : 4U;
    while (offset < nbytes) {
        size_t chunk_off[8];
        size_t chunk_len[8];
        unsigned n_sub = 0;
        size_t cursor = offset;

        while (n_sub < max_batch && cursor < nbytes) {
            size_t rem = nbytes - cursor;
            size_t to_write = (rem > max_chunk) ? max_chunk : rem;
            struct io_uring_sqe *sqe = io_uring_get_sqe(&g_ring);
            if (sqe == NULL) {
                break;
            }
            chunk_off[n_sub] = cursor;
            chunk_len[n_sub] = to_write;
            io_uring_prep_write(sqe, fd, buf + cursor, (unsigned)to_write, (uint64_t)cursor);
            io_uring_sqe_set_data64(sqe, (uint64_t)n_sub);
            cursor += to_write;
            n_sub++;
        }

        if (n_sub == 0) {
            return EIO;
        }

        int sret;
        do {
            sret = io_uring_submit(&g_ring);
        } while (sret == -EINTR);
        if (sret < 0) {
            return -sret;
        }

        int batch_err = 0;
        size_t short_off = cursor;
        for (unsigned k = 0; k < n_sub; k++) {
            struct io_uring_cqe *cqe = NULL;
            int wret;
            do {
                wret = io_uring_wait_cqe(&g_ring, &cqe);
            } while (wret == -EINTR);
            if (wret < 0) {
                if (batch_err == 0) {
                    batch_err = -wret;
                }
                continue;
            }
            unsigned idx = (unsigned)io_uring_cqe_get_data64(cqe);
            int res = cqe->res;
            io_uring_cqe_seen(&g_ring, cqe);
            if (res < 0) {
                if (batch_err == 0) {
                    batch_err = -res;
                }
            } else if ((size_t)res < chunk_len[idx]) {
                size_t done_end = chunk_off[idx] + (size_t)res;
                if (done_end < short_off) {
                    short_off = done_end;
                }
            }
        }
        if (batch_err != 0) {
            return batch_err;
        }
        if (short_off < cursor) {
            /* Finish any short-written tail sequentially from short_off. */
            offset = short_off;
            while (offset < cursor) {
                size_t rem = cursor - offset;
                size_t to_write = (rem > max_chunk) ? max_chunk : rem;
                struct io_uring_sqe *sqe = io_uring_get_sqe(&g_ring);
                if (sqe == NULL) {
                    return EIO;
                }
                io_uring_prep_write(sqe, fd, buf + offset, (unsigned)to_write, (uint64_t)offset);
                do {
                    sret = io_uring_submit(&g_ring);
                } while (sret == -EINTR);
                if (sret < 0) {
                    return -sret;
                }
                struct io_uring_cqe *cqe = NULL;
                int wret;
                do {
                    wret = io_uring_wait_cqe(&g_ring, &cqe);
                } while (wret == -EINTR);
                if (wret < 0) {
                    return -wret;
                }
                int res = cqe->res;
                io_uring_cqe_seen(&g_ring, cqe);
                if (res < 0) {
                    if (-res == EINTR || -res == EAGAIN) {
                        continue;
                    }
                    return -res;
                }
                if (res == 0) {
                    return EIO;
                }
                offset += (size_t)res;
            }
        } else {
            offset = cursor;
        }
    }

    return 0;
}

int fds_io_uring_flush(void)
{
    return 0;
}

void fds_io_uring_shutdown(void)
{
    if (g_ring_ready) {
        io_uring_queue_exit(&g_ring);
        g_ring_ready = 0;
        g_ring_depth = 0;
    }
}

#else

int fds_io_uring_available(void)
{
    return 0;
}

int fds_io_uring_init(unsigned queue_depth)
{
    (void)queue_depth;
    return ENOTSUP;
}

int fds_io_uring_write_fd(int fd, const uint8_t *buf, size_t nbytes, int append_mode)
{
    (void)fd;
    (void)buf;
    (void)nbytes;
    (void)append_mode;
    return ENOTSUP;
}

int fds_io_uring_flush(void)
{
    return 0;
}

void fds_io_uring_shutdown(void)
{
}

#endif
