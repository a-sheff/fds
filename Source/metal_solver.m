// Source/metal_solver.m
// Apple Silicon Unified-Memory Metal 4 GPU & Accelerate AMX Backend for FDS
// Provides zero-copy MTLResourceStorageModeShared GPU compute pipelines and
// hardware AMX (Accelerate BLAS) solvers via ISO_C_BINDING.

#ifdef WITH_APPLE_SILICON

#include "metal_solver_shared.h"
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <fenv.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#define APPLE_PAGE_ALIGN FDS_APPLE_PAGE_ALIGN
#define MAX_OCT_ANGLES   32

static int g_backend_mode = FDS_BACKEND_METAL;
static int g_backend_explicit = 0;
static const char *g_backend_source = "default";
static int g_metal_checked = 0;
static int g_metal_ok = 0;
static pthread_mutex_t g_init_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_force_metal_pois = 0;
static size_t g_min_metal_pois_cells = 1000000UL;
static int g_metal_fast_math = 0;
static const char *g_shader_cache_status = "OFF";

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;

// ============================================================================
// Persistent MTLBinaryArchive Disk Shader Pipeline Cache (D1-4)
// ============================================================================
@interface FdsMetalArchiveObj : NSObject
@property (nonatomic, strong) id<MTLBinaryArchive> archive;
@property (nonatomic, copy)   NSString *finalPath;
@property (nonatomic, assign) int loadedFromDisk;
@property (nonatomic, assign) int dirty;
@end
@implementation FdsMetalArchiveObj
@end

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

id fds_metal_archive_open(id<MTLDevice> dev, const char *tag,
                          const char *const *srcs, int n_srcs, int math_mode)
{
    if (!dev || !tag) return nil;
    const char *env_sc = getenv("FDS_METAL_SHADER_CACHE");
    if (env_sc && atoi(env_sc) == 0) {
        if (strcmp(tag, "solver") == 0) g_shader_cache_status = "OFF";
        return nil;
    }

    uint64_t h = 14695981039346656037ULL;
    const char *schema = "fds_mtlbin_v1";
    h = fnv1a_update(h, schema, strlen(schema));
    h = fnv1a_update(h, tag, strlen(tag));
    const char *dev_name = [[dev name] UTF8String];
    if (dev_name) h = fnv1a_update(h, dev_name, strlen(dev_name));
    char osv[128] = {0};
    size_t osv_len = sizeof(osv) - 1;
    if (sysctlbyname("kern.osversion", osv, &osv_len, NULL, 0) == 0) {
        h = fnv1a_update(h, osv, strlen(osv));
    }
    const char *os_str = [[[NSProcessInfo processInfo] operatingSystemVersionString] UTF8String];
    if (os_str) h = fnv1a_update(h, os_str, strlen(os_str));
    uint32_t mm = (uint32_t)math_mode;
    h = fnv1a_update(h, &mm, sizeof(mm));
    for (int i = 0; i < n_srcs; ++i) {
        if (srcs && srcs[i]) h = fnv1a_update(h, srcs[i], strlen(srcs[i]));
    }

    const char *cache_root = getenv("FDS_METAL_CACHE_DIR");
    char dir_buf[1024];
    if (cache_root && cache_root[0] != '\0') {
        snprintf(dir_buf, sizeof(dir_buf), "%s", cache_root);
    } else {
        const char *tmp = getenv("TMPDIR");
        if (!tmp || tmp[0] == '\0') tmp = "/tmp";
        size_t tlen = strlen(tmp);
        if (tlen > 0 && tmp[tlen - 1] == '/') {
            snprintf(dir_buf, sizeof(dir_buf), "%sfds_metal_cache", tmp);
        } else {
            snprintf(dir_buf, sizeof(dir_buf), "%s/fds_metal_cache", tmp);
        }
    }
    mkdir(dir_buf, 0755);

    char path_buf[1200];
    snprintf(path_buf, sizeof(path_buf), "%s/fds_%s_%016llx.metallib",
             dir_buf, tag, (unsigned long long)h);
    NSString *finalPath = [NSString stringWithUTF8String:path_buf];

    FdsMetalArchiveObj *ctx = [[FdsMetalArchiveObj alloc] init];
    ctx.finalPath = finalPath;
    ctx.loadedFromDisk = 0;
    ctx.dirty = 0;

    NSError *err = nil;
    MTLBinaryArchiveDescriptor *bad = [[MTLBinaryArchiveDescriptor alloc] init];
    struct stat st;
    if (stat(path_buf, &st) == 0 && st.st_size > 0) {
        bad.url = [NSURL fileURLWithPath:finalPath];
        ctx.archive = [dev newBinaryArchiveWithDescriptor:bad error:&err];
        if (ctx.archive) {
            ctx.loadedFromDisk = 1;
        }
    }
    if (!ctx.archive) {
        bad.url = nil;
        err = nil;
        ctx.archive = [dev newBinaryArchiveWithDescriptor:bad error:&err];
        ctx.loadedFromDisk = 0;
    }
    return ctx;
}

id<MTLComputePipelineState> fds_metal_make_pso_cached(id<MTLDevice> dev,
                                                      id<MTLLibrary> lib,
                                                      NSString *fn_name,
                                                      id archive_ctx,
                                                      NSError *__autoreleasing *err_out)
{
    if (!dev || !lib || !fn_name) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) return nil;

    FdsMetalArchiveObj *ctx = (FdsMetalArchiveObj *)archive_ctx;
    MTLComputePipelineDescriptor *desc = [[MTLComputePipelineDescriptor alloc] init];
    desc.computeFunction = fn;

    NSError *err = nil;
    id<MTLComputePipelineState> pso = nil;
    if (ctx && ctx.archive && ctx.loadedFromDisk) {
        desc.binaryArchives = @[ctx.archive];
        pso = [dev newComputePipelineStateWithDescriptor:desc
                                                 options:MTLPipelineOptionNone
                                              reflection:nil
                                                   error:&err];
        if (!pso) {
            // Archive existed but did not contain this kernel (or driver changed): compile & add
            desc.binaryArchives = nil;
            err = nil;
            pso = [dev newComputePipelineStateWithDescriptor:desc
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil
                                                       error:&err];
            if (pso) {
                NSError *aerr = nil;
                if ([ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                    ctx.dirty = 1;
                }
            }
        }
    } else {
        pso = [dev newComputePipelineStateWithDescriptor:desc
                                                 options:MTLPipelineOptionNone
                                              reflection:nil
                                                   error:&err];
        if (pso && ctx && ctx.archive) {
            NSError *aerr = nil;
            if ([ctx.archive addComputePipelineFunctionsWithDescriptor:desc error:&aerr]) {
                ctx.dirty = 1;
            }
        }
    }
    if (err_out) *err_out = err;
    return pso;
}

void fds_metal_archive_finish(id archive_ctx) {
    FdsMetalArchiveObj *ctx = (FdsMetalArchiveObj *)archive_ctx;
    if (!ctx) return;
    int saved_ok = 0;
    if (ctx.archive && ctx.dirty && ctx.finalPath) {
        NSString *tmpPath = [NSString stringWithFormat:@"%@.tmp.%d.%llu",
                             ctx.finalPath, (int)getpid(), (unsigned long long)(uintptr_t)pthread_self()];
        NSError *err = nil;
        if ([ctx.archive serializeToURL:[NSURL fileURLWithPath:tmpPath] error:&err]) {
            if (rename([tmpPath UTF8String], [ctx.finalPath UTF8String]) == 0) {
                saved_ok = 1;
            } else {
                unlink([tmpPath UTF8String]);
            }
        } else {
            unlink([tmpPath UTF8String]);
        }
    }
    if (ctx.finalPath && [ctx.finalPath containsString:@"/fds_solver_"]) {
        if (ctx.loadedFromDisk && !ctx.dirty) g_shader_cache_status = "HIT";
        else if (saved_ok)                    g_shader_cache_status = "MISS->SAVED";
        else if (ctx.loadedFromDisk)          g_shader_cache_status = "HIT";
        else                                  g_shader_cache_status = "MISS";
    }
    ctx.archive = nil;
}

// ============================================================================
// Guarded Metal 4 (macOS 26+) Reusable Command Queue / Argument-Table Engine
// ============================================================================
#define FDS_M4_ARENA_BYTES   (1024UL * 1024UL)
#define FDS_M4_MAX_TRANSIENT 64

static pthread_mutex_t g_m4_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_m4_ready = 0;

#if defined(__MAC_26_0)
API_AVAILABLE(macos(26.0)) static id<MTL4CommandQueue>         g_m4_queue = nil;
API_AVAILABLE(macos(26.0)) static id<MTL4CommandAllocator>     g_m4_alloc = nil;
API_AVAILABLE(macos(26.0)) static id<MTL4CommandBuffer>        g_m4_cb    = nil;
API_AVAILABLE(macos(26.0)) static id<MTL4ComputeCommandEncoder> g_m4_enc  = nil;
API_AVAILABLE(macos(26.0)) static id<MTL4ArgumentTable>        g_m4_arg   = nil;
API_AVAILABLE(macos(26.0)) static id<MTLResidencySet>          g_m4_arena_res = nil;
API_AVAILABLE(macos(26.0)) static id<MTLResidencySet>          g_m4_trans_res = nil;
static id<MTLSharedEvent>  g_m4_event = nil;
static uint64_t            g_m4_signal_val = 0;
static id<MTLBuffer>       g_m4_arena = nil;
static uint8_t            *g_m4_arena_ptr = NULL;
static MTLGPUAddress       g_m4_arena_gpu = 0;
static size_t              g_m4_arena_off = 0;
static id<MTLAllocation>   g_m4_trans_list[FDS_M4_MAX_TRANSIENT];
static int                 g_m4_trans_cnt = 0;
#endif

static void init_metal4_engine_locked(void) {
    g_m4_ready = 0;
#if defined(__MAC_26_0)
    const char *env_m4 = getenv("FDS_METAL4");
    if (env_m4 && atoi(env_m4) == 0) {
        return;
    }
    if (@available(macOS 26.0, *)) {
        if (!g_device) return;
        NSError *err = nil;
        id<MTL4CommandQueue> q4 = [g_device newMTL4CommandQueue];
        id<MTL4CommandAllocator> a4 = [g_device newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [g_device newCommandBuffer];
        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 31;
        atd.maxTextureBindCount = 0;
        atd.maxSamplerStateBindCount = 0;
        atd.initializeBindings = YES;
        id<MTL4ArgumentTable> arg4 = [g_device newArgumentTableWithDescriptor:atd error:&err];
        id<MTLSharedEvent> ev = [g_device newSharedEvent];
        id<MTLBuffer> arena = [g_device newBufferWithLength:FDS_M4_ARENA_BYTES
                                                    options:MTLResourceStorageModeShared];
        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 4;
        id<MTLResidencySet> arena_res = [g_device newResidencySetWithDescriptor:rsd error:&err];
        MTLResidencySetDescriptor *trsd = [[MTLResidencySetDescriptor alloc] init];
        trsd.initialCapacity = FDS_M4_MAX_TRANSIENT;
        id<MTLResidencySet> trans_res = [g_device newResidencySetWithDescriptor:trsd error:&err];

        if (q4 && a4 && cb4 && arg4 && ev && arena && arena_res && trans_res) {
            [arena_res addAllocation:arena];
            [arena_res commit];
            [q4 addResidencySet:arena_res];
            g_m4_queue     = q4;
            g_m4_alloc     = a4;
            g_m4_cb        = cb4;
            g_m4_arg       = arg4;
            g_m4_event     = ev;
            g_m4_signal_val = 0;
            g_m4_arena     = arena;
            g_m4_arena_ptr = (uint8_t *)[arena contents];
            g_m4_arena_gpu = arena.gpuAddress;
            g_m4_arena_off = 0;
            g_m4_arena_res = arena_res;
            g_m4_trans_res = trans_res;
            g_m4_ready     = 1;
        }
    }
#endif
}

static void shutdown_metal4_engine(void) {
    pthread_mutex_lock(&g_m4_lock);
    g_m4_ready = 0;
#if defined(__MAC_26_0)
    if (@available(macOS 26.0, *)) {
        for (int i = 0; i < FDS_M4_MAX_TRANSIENT; ++i) g_m4_trans_list[i] = nil;
        g_m4_trans_cnt = 0;
        g_m4_enc = nil;
        g_m4_cb = nil;
        g_m4_alloc = nil;
        g_m4_arg = nil;
        if (g_m4_trans_res) { [g_m4_trans_res removeAllAllocations]; [g_m4_trans_res commit]; g_m4_trans_res = nil; }
        if (g_m4_arena_res) { [g_m4_arena_res removeAllAllocations]; [g_m4_arena_res commit]; g_m4_arena_res = nil; }
        g_m4_queue = nil;
        g_m4_event = nil;
        g_m4_arena = nil;
        g_m4_arena_ptr = NULL;
        g_m4_arena_gpu = 0;
        g_m4_arena_off = 0;
    }
#endif
    pthread_mutex_unlock(&g_m4_lock);
}

int fds_metal4_available(void) {
    return g_m4_ready;
}

id fds_metal4_make_residency_set(id<MTLBuffer> const *bufs, int count, const char *label) {
#if defined(__MAC_26_0)
    if (!g_m4_ready || !g_device || !bufs || count <= 0) return nil;
    if (@available(macOS 26.0, *)) {
        NSError *err = nil;
        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = (NSUInteger)count;
        if (label) rsd.label = [NSString stringWithUTF8String:label];
        id<MTLResidencySet> rs = [g_device newResidencySetWithDescriptor:rsd error:&err];
        if (!rs) return nil;
        for (int i = 0; i < count; ++i) {
            if (bufs[i]) [rs addAllocation:bufs[i]];
        }
        [rs commit];
        return rs;
    }
#else
    (void)bufs; (void)count; (void)label;
#endif
    return nil;
}

int fds_metal4_begin(FdsMetal4Session *sess, id extra_res_set) {
    if (!sess) return 0;
    sess->active = 0;
    sess->has_slot_res = 0;
    sess->overflow = 0;
#if defined(__MAC_26_0)
    if (!g_m4_ready) return 0;
    if (@available(macOS 26.0, *)) {
        pthread_mutex_lock(&g_m4_lock);
        if (!g_m4_ready || !g_m4_queue || !g_m4_alloc || !g_m4_cb || !g_m4_arg) {
            pthread_mutex_unlock(&g_m4_lock);
            return 0;
        }
        [g_m4_alloc reset];
        g_m4_arena_off = 0;
        g_m4_trans_cnt = 0;
        [g_m4_cb beginCommandBufferWithAllocator:g_m4_alloc];
        if (extra_res_set) {
            [g_m4_cb useResidencySet:(id<MTLResidencySet>)extra_res_set];
            sess->has_slot_res = 1;
        }
        g_m4_enc = [g_m4_cb computeCommandEncoder];
        if (!g_m4_enc) {
            [g_m4_cb endCommandBuffer];
            pthread_mutex_unlock(&g_m4_lock);
            return 0;
        }
        [g_m4_enc setArgumentTable:g_m4_arg];
        sess->active = 1;
        return 1;
    }
#else
    (void)extra_res_set;
#endif
    return 0;
}

void fds_metal4_bind_buf(FdsMetal4Session *sess, id<MTLBuffer> buf, NSUInteger offset, NSUInteger idx) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active || !buf) return;
    if (@available(macOS 26.0, *)) {
        [g_m4_arg setAddress:(buf.gpuAddress + (MTLGPUAddress)offset) atIndex:idx];
        if (!sess->has_slot_res) {
            for (int i = 0; i < g_m4_trans_cnt; ++i) {
                if (g_m4_trans_list[i] == buf) return;
            }
            if (g_m4_trans_cnt < FDS_M4_MAX_TRANSIENT) {
                g_m4_trans_list[g_m4_trans_cnt++] = buf;
            } else {
                sess->overflow = 1;
            }
        }
    }
#else
    (void)sess; (void)buf; (void)offset; (void)idx;
#endif
}

void fds_metal4_bind_bytes(FdsMetal4Session *sess, const void *data, size_t len, NSUInteger idx) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active || !data || len == 0) return;
    if (@available(macOS 26.0, *)) {
        size_t aligned = (len + 255UL) & ~255UL;
        if (g_m4_arena_off + aligned > FDS_M4_ARENA_BYTES) {
            sess->overflow = 1;
            return;
        }
        memcpy(g_m4_arena_ptr + g_m4_arena_off, data, len);
        [g_m4_arg setAddress:(g_m4_arena_gpu + (MTLGPUAddress)g_m4_arena_off) atIndex:idx];
        g_m4_arena_off += aligned;
    }
#else
    (void)sess; (void)data; (void)len; (void)idx;
#endif
}

void fds_metal4_set_tg_mem(FdsMetal4Session *sess, NSUInteger len, NSUInteger idx) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active) return;
    if (@available(macOS 26.0, *)) {
        [g_m4_enc setThreadgroupMemoryLength:len atIndex:idx];
    }
#else
    (void)sess; (void)len; (void)idx;
#endif
}

void fds_metal4_dispatch_1d(FdsMetal4Session *sess, id<MTLComputePipelineState> pso, uint32_t n) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active || !pso || n == 0u || sess->overflow) return;
    if (@available(macOS 26.0, *)) {
        NSUInteger tgs = fds_metal_clamp_tgs_1d(pso, 256);
        if ((NSUInteger)n < tgs) tgs = (NSUInteger)n;
        if (tgs == 0) tgs = 1;
        [g_m4_enc setComputePipelineState:pso];
        [g_m4_enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
    }
#else
    (void)sess; (void)pso; (void)n;
#endif
}

void fds_metal4_dispatch_threads(FdsMetal4Session *sess, id<MTLComputePipelineState> pso,
                                 MTLSize grid, MTLSize tg) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active || !pso || sess->overflow) return;
    if (@available(macOS 26.0, *)) {
        [g_m4_enc setComputePipelineState:pso];
        [g_m4_enc dispatchThreads:grid threadsPerThreadgroup:tg];
    }
#else
    (void)sess; (void)pso; (void)grid; (void)tg;
#endif
}

void fds_metal4_barrier(FdsMetal4Session *sess) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active || sess->overflow) return;
    if (@available(macOS 26.0, *)) {
        [g_m4_enc barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
    }
#else
    (void)sess;
#endif
}

int fds_metal4_commit_and_wait(FdsMetal4Session *sess, const char *label) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active) return 0;
    int ok = 0;
    if (@available(macOS 26.0, *)) {
        [g_m4_enc endEncoding];
        g_m4_enc = nil;
        if (!sess->overflow) {
            if (!sess->has_slot_res && g_m4_trans_cnt > 0) {
                [g_m4_trans_res removeAllAllocations];
                [g_m4_trans_res addAllocations:g_m4_trans_list count:(NSUInteger)g_m4_trans_cnt];
                [g_m4_trans_res commit];
                [g_m4_cb useResidencySet:g_m4_trans_res];
            }
            [g_m4_cb endCommandBuffer];
            uint64_t sig = ++g_m4_signal_val;
            id<MTL4CommandBuffer> cbs[1] = { g_m4_cb };
            [g_m4_queue commit:cbs count:1];
            [g_m4_queue signalEvent:g_m4_event value:sig];
            BOOL done = [g_m4_event waitUntilSignaledValue:sig timeoutMS:30000];
            ok = done ? 1 : 0;
            if (!ok) {
                fprintf(stderr, " WARNING(metal4): %s timed out waiting on GPU event.\n",
                        label ? label : "compute");
            }
            if (!sess->has_slot_res && g_m4_trans_cnt > 0) {
                for (int i = 0; i < g_m4_trans_cnt; ++i) g_m4_trans_list[i] = nil;
                g_m4_trans_cnt = 0;
                [g_m4_trans_res removeAllAllocations];
                [g_m4_trans_res commit];
            }
        } else {
            [g_m4_cb endCommandBuffer];
            for (int i = 0; i < g_m4_trans_cnt; ++i) g_m4_trans_list[i] = nil;
            g_m4_trans_cnt = 0;
        }
        sess->active = 0;
        pthread_mutex_unlock(&g_m4_lock);
    }
    return ok;
#else
    (void)sess; (void)label;
    return 0;
#endif
}

void fds_metal4_abort(FdsMetal4Session *sess) {
#if defined(__MAC_26_0)
    if (!sess || !sess->active) return;
    if (@available(macOS 26.0, *)) {
        if (g_m4_enc) { [g_m4_enc endEncoding]; g_m4_enc = nil; }
        [g_m4_cb endCommandBuffer];
        for (int i = 0; i < g_m4_trans_cnt; ++i) g_m4_trans_list[i] = nil;
        g_m4_trans_cnt = 0;
        sess->active = 0;
        pthread_mutex_unlock(&g_m4_lock);
    }
#else
    (void)sess;
#endif
}

// Step-batching state hooks (D1-4): marks an active substep batch for deferred GPU syncs
static int g_step_batch_depth = 0;
static int g_step_batch_nm = -1;

void fds_apple_begin_step_batch(int nm) {
    g_step_batch_depth++;
    g_step_batch_nm = nm;
}

void fds_apple_flush_step_batch(int nm) {
    (void)nm;
    if (g_step_batch_depth > 0) g_step_batch_depth--;
    if (g_step_batch_depth == 0) g_step_batch_nm = -1;
}

// Metal compute pipelines (Phase 1: Poisson + DOM Radiation)
static id<MTLComputePipelineState> g_pso_pois_z_fwd = nil;
static id<MTLComputePipelineState> g_pso_pois_y_fwd_T = nil;
static id<MTLComputePipelineState> g_pso_pois_x_trid = nil;
static id<MTLComputePipelineState> g_pso_pois_x_trid_per = nil;
static id<MTLComputePipelineState> g_pso_pois_y_inv_T = nil;
static id<MTLComputePipelineState> g_pso_pois_z_inv = nil;

static id<MTLComputePipelineState> g_pso_radi_init_oct = nil;
static id<MTLComputePipelineState> g_pso_radi_wall_out = nil;
static id<MTLComputePipelineState> g_pso_radi_slice = nil;
static id<MTLComputePipelineState> g_pso_radi_accum_uiid = nil;
static id<MTLComputePipelineState> g_pso_radi_wall_in = nil;

// Metal compute pipelines (Phase 2: Batched HT1D + Explicit 3D Transport)
static id<MTLComputePipelineState> g_pso_ht1d_cn = nil;
static id<MTLComputePipelineState> g_pso_trans_build_rhoz = nil;
static id<MTLComputePipelineState> g_pso_trans_flux_lim = nil;
static id<MTLComputePipelineState> g_pso_trans_mw_corr = nil;
static id<MTLComputePipelineState> g_pso_divg_diff_props = nil;
static id<MTLComputePipelineState> g_pso_divg_kp_bc = nil;
static id<MTLComputePipelineState> g_pso_divg_fluxes = nil;
static id<MTLComputePipelineState> g_pso_divg_enthalpy_div = nil;
static id<MTLComputePipelineState> g_pso_divg_species_adv_dp = nil;
static id<MTLComputePipelineState> g_pso_divg_fused_int = nil;
static id<MTLComputePipelineState> g_pso_velo_mudns_uc = nil;
static id<MTLComputePipelineState> g_pso_velo_uc_bc = nil;
static id<MTLComputePipelineState> g_pso_velo_uc_edges = nil;
static id<MTLComputePipelineState> g_pso_velo_tf_x = nil;
static id<MTLComputePipelineState> g_pso_velo_tf_y = nil;
static id<MTLComputePipelineState> g_pso_velo_tf_z_deardorff = nil;
static id<MTLComputePipelineState> g_pso_velo_vort_stress = nil;
static id<MTLComputePipelineState> g_pso_velo_flux_xyz = nil;

// Metal compute pipelines (Phase 3A: Compacted Active-Cell Combustion)
static id<MTLComputePipelineState> g_pso_fire_compact = nil;
static id<MTLComputePipelineState> g_pso_fire_prep_indirect = nil;
static id<MTLComputePipelineState> g_pso_fire_edc = nil;

// Metal compute pipelines (Phase 3B: Pyrolyzing & Charring HT1D)
static id<MTLComputePipelineState> g_pso_ht1d_pyro_16 = nil;
static id<MTLComputePipelineState> g_pso_ht1d_pyro_64 = nil;

// Metal compute pipelines (Phase 3C: Lagrangian Sprinkler & Suppression Droplets)
static id<MTLComputePipelineState> g_pso_part_move_gas = nil;
static id<MTLComputePipelineState> g_pso_part_evap_cell = nil;

// Embedded Metal Shading Language (MSL) compute kernels compiled at runtime
static NSString *const kFdsMetalShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct PoisParams {\n"
"    uint L;\n"
"    uint M;\n"
"    uint N;\n"
"    uint MN;\n"
"};\n"
"\n"
"// W1(i, j, pz) = sum_k RHS(i, j, k) * UZ(k, pz)\n"
"// Column-major: RHS is (LM x N), UZ is (N x N), W1 is (LM x N)\n"
"kernel void pois_z_fwd(\n"
"    device const float *rhs [[buffer(0)]],\n"
"    device float *w1        [[buffer(1)]],\n"
"    device const float *uz  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint2 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint LM = p.L * p.M;\n"
"    uint ij = gid.x;\n"
"    uint pz = gid.y;\n"
"    if (ij >= LM || pz >= p.N) return;\n"
"    float acc = 0.0f;\n"
"    uint uz_col = pz * p.N;\n"
"    for (uint k = 0; k < p.N; ++k) {\n"
"        acc = fma(rhs[ij + k * LM], uz[uz_col + k], acc);\n"
"    }\n"
"    w1[ij + pz * LM] = acc;\n"
"}\n"
"\n"
"// Forward Y transform + transpose into coalesced line layout:\n"
"// FT(line, i) = sum_j W1(i, j, pz) * UY(j, py), where line = py + pz * M\n"
"kernel void pois_y_fwd_T(\n"
"    device const float *w1  [[buffer(0)]],\n"
"    device float *ft        [[buffer(1)]],\n"
"    device const float *uy  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint3 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint py = gid.x;\n"
"    uint pz = gid.y;\n"
"    uint i  = gid.z;\n"
"    if (py >= p.M || pz >= p.N || i >= p.L) return;\n"
"    uint L = p.L;\n"
"    uint LM = L * p.M;\n"
"    uint base = i + pz * LM;\n"
"    uint uy_col = py * p.M;\n"
"    float acc = 0.0f;\n"
"    for (uint j = 0; j < p.M; ++j) {\n"
"        acc = fma(w1[base + j * L], uy[uy_col + j], acc);\n"
"    }\n"
"    uint line = py + pz * p.M;\n"
"    ft[line + i * p.MN] = acc;\n"
"}\n"
"\n"
"// Coalesced Batched Prefactored Thomas Solver (non-periodic X)\n"
"// Adjacent threads solve adjacent (py, pz) lines at unit stride!\n"
"kernel void pois_x_trid(\n"
"    device float *ft           [[buffer(0)]],\n"
"    device const float *ax     [[buffer(1)]],\n"
"    device const float *cx     [[buffer(2)]],\n"
"    device const float *fctrdT [[buffer(3)]],\n"
"    constant PoisParams &p     [[buffer(4)]],\n"
"    uint line                  [[thread_position_in_grid]])\n"
"{\n"
"    uint MN = p.MN;\n"
"    if (line >= MN) return;\n"
"    uint L = p.L;\n"
"    float prev = ft[line] * fctrdT[line];\n"
"    ft[line] = prev;\n"
"    for (uint i = 1; i < L; ++i) {\n"
"        uint idx = line + i * MN;\n"
"        prev = (ft[idx] - ax[i] * prev) * fctrdT[idx];\n"
"        ft[idx] = prev;\n"
"    }\n"
"    for (int i = (int)L - 2; i >= 0; --i) {\n"
"        uint idx = line + (uint)i * MN;\n"
"        prev = ft[idx] - cx[i] * fctrdT[idx] * prev;\n"
"        ft[idx] = prev;\n"
"    }\n"
"}\n"
"\n"
"// Coalesced Batched Prefactored Periodic X Solver (LBC == 0)\n"
"kernel void pois_x_trid_per(\n"
"    device float *ft           [[buffer(0)]],\n"
"    device const float *ax     [[buffer(1)]],\n"
"    device const float *cx     [[buffer(2)]],\n"
"    device const float *fctrdT [[buffer(3)]],\n"
"    constant PoisParams &p     [[buffer(4)]],\n"
"    uint line                  [[thread_position_in_grid]])\n"
"{\n"
"    uint MN = p.MN;\n"
"    if (line >= MN) return;\n"
"    int L = (int)p.L;\n"
"    int lh = (L + 1) / 2;\n"
"    int lq = (lh - 1) / 2;\n"
"    for (int i = 1; i <= lq; ++i) {\n"
"        uint idx_i    = line + (uint)(i - 1) * MN;\n"
"        uint idx_2lhi = line + (uint)(2 * lh - i - 1) * MN;\n"
"        uint idx_lhi  = line + (uint)(lh - i - 1) * MN;\n"
"        uint idx_lhpi = line + (uint)(lh + i - 1) * MN;\n"
"        float wi    = ft[idx_i]   - ft[idx_2lhi];\n"
"        float wlhi  = ft[idx_lhi] - ft[idx_lhpi];\n"
"        float wlhpi = wlhi + 2.0f * ft[idx_lhpi];\n"
"        float w2lhi = wi   + 2.0f * ft[idx_2lhi];\n"
"        ft[idx_i]    = wlhi;\n"
"        ft[idx_lhi]  = wi;\n"
"        ft[idx_lhpi] = wlhpi;\n"
"        ft[idx_2lhi] = w2lhi;\n"
"    }\n"
"    ft[line + (uint)(lh - 1) * MN] *= 2.0f;\n"
"    if ((L & 1) == 0) ft[line + (uint)(L - 1) * MN] *= 2.0f;\n"
"    if ((lh & 1) == 0) {\n"
"        uint idx1 = line + (uint)(lh / 2 - 1) * MN;\n"
"        uint idx2 = line + (uint)((3 * lh) / 2 - 1) * MN;\n"
"        float t1 = ft[idx1];\n"
"        float t2 = ft[idx2];\n"
"        ft[idx1] = t1 - t2;\n"
"        ft[idx2] = t1 + t2;\n"
"    }\n"
"    float prev = 0.5f * ft[line] * fctrdT[line];\n"
"    ft[line] = prev;\n"
"    for (int i = 1; i < L; ++i) {\n"
"        uint idx = line + (uint)i * MN;\n"
"        prev = (0.5f * ft[idx] - ax[i] * prev) * fctrdT[idx];\n"
"        ft[idx] = prev;\n"
"    }\n"
"    for (int i = L - 2; i >= 0; --i) {\n"
"        uint idx = line + (uint)i * MN;\n"
"        prev = ft[idx] - cx[i] * fctrdT[idx] * prev;\n"
"        ft[idx] = prev;\n"
"    }\n"
"    for (int i = 1; i <= lq; ++i) {\n"
"        uint idx_i    = line + (uint)(i - 1) * MN;\n"
"        uint idx_2lhi = line + (uint)(2 * lh - i - 1) * MN;\n"
"        uint idx_lhi  = line + (uint)(lh - i - 1) * MN;\n"
"        uint idx_lhpi = line + (uint)(lh + i - 1) * MN;\n"
"        float fi    = ft[idx_lhpi] + ft[idx_i];\n"
"        float flhi  = ft[idx_2lhi] + ft[idx_lhi];\n"
"        float f2lhi = 2.0f * ft[idx_2lhi] - flhi;\n"
"        float flhpi = 2.0f * ft[idx_lhpi] - fi;\n"
"        ft[idx_i]    = flhi;\n"
"        ft[idx_lhi]  = fi;\n"
"        ft[idx_lhpi] = flhpi;\n"
"        ft[idx_2lhi] = f2lhi;\n"
"    }\n"
"    if ((lh & 1) == 0) {\n"
"        uint idx1 = line + (uint)(lh / 2 - 1) * MN;\n"
"        uint idx2 = line + (uint)((3 * lh) / 2 - 1) * MN;\n"
"        float t1 = ft[idx1];\n"
"        float t2 = ft[idx2];\n"
"        float v1 = t2 + t1;\n"
"        ft[idx1] = v1;\n"
"        ft[idx2] = 2.0f * t2 - v1;\n"
"    }\n"
"}\n"
"\n"
"// Inverse Y transform from transposed FT(line, i) -> W1(i, j, pz)\n"
"// W1(i, j, pz) = sum_py FT(py + pz*M, i) * UY(j, py)\n"
"kernel void pois_y_inv_T(\n"
"    device const float *ft  [[buffer(0)]],\n"
"    device float *w1        [[buffer(1)]],\n"
"    device const float *uy  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint3 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint i  = gid.x;\n"
"    uint j  = gid.y;\n"
"    uint pz = gid.z;\n"
"    if (i >= p.L || j >= p.M || pz >= p.N) return;\n"
"    uint M = p.M;\n"
"    uint ft_base = pz * M + i * p.MN;\n"
"    float acc = 0.0f;\n"
"    for (uint py = 0; py < M; ++py) {\n"
"        acc = fma(ft[ft_base + py], uy[j + py * M], acc);\n"
"    }\n"
"    w1[i + j * p.L + pz * (p.L * M)] = acc;\n"
"}\n"
"\n"
"// Inverse Z transform: OUT(i, j, k) = sum_pz W1(i, j, pz) * UZ(k, pz)\n"
"kernel void pois_z_inv(\n"
"    device const float *w1  [[buffer(0)]],\n"
"    device float *out_u     [[buffer(1)]],\n"
"    device const float *uz  [[buffer(2)]],\n"
"    constant PoisParams &p  [[buffer(3)]],\n"
"    uint2 gid               [[thread_position_in_grid]])\n"
"{\n"
"    uint LM = p.L * p.M;\n"
"    uint ij = gid.x;\n"
"    uint k  = gid.y;\n"
"    if (ij >= LM || k >= p.N) return;\n"
"    float acc = 0.0f;\n"
"    for (uint pz = 0; pz < p.N; ++pz) {\n"
"        acc = fma(w1[ij + pz * LM], uz[k + pz * p.N], acc);\n"
"    }\n"
"    out_u[ij + k * LM] = acc;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// Metal 4 Octant-Fused Wavefront DOM Radiation Kernels (3D Cartesian)\n"
"// =========================================================================\n"
"struct RadiOctParams {\n"
"    uint ibar;\n"
"    uint jbar;\n"
"    uint kbar;\n"
"    uint nx_g;     // ibp1 + 1\n"
"    uint ny_g;     // jbp1 + 1\n"
"    uint nz_g;     // kbp1 + 1\n"
"    uint k_o;      // angles in this octant\n"
"    uint n_walls;\n"
"    uint n_cells_ic;\n"
"    int  istep;\n"
"    int  jstep;\n"
"    int  kstep;\n"
"    float amb_il;\n"
"    float rfpi;\n"
"    float rpi;\n"
"    float weigh_cyl;\n"
"};\n"
"\n"
"struct RadiSliceParams {\n"
"    uint slice_offset;\n"
"    uint slice_len;\n"
"};\n"
"\n"
"kernel void radi_init_oct(\n"
"    device float *il_oct        [[buffer(0)]],\n"
"    device float *cell_ilw_oct  [[buffer(1)]],\n"
"    constant RadiOctParams &p   [[buffer(2)]],\n"
"    uint gid                    [[thread_position_in_grid]])\n"
"{\n"
"    ulong total_il = (ulong)p.nx_g * (ulong)p.ny_g * (ulong)p.nz_g * (ulong)p.k_o;\n"
"    ulong total_cw = (ulong)p.n_cells_ic * 3ul * (ulong)p.k_o;\n"
"    if ((ulong)gid < total_il) il_oct[gid] = p.amb_il;\n"
"    if ((ulong)gid < total_cw) cell_ilw_oct[gid] = -1.0e30f;\n"
"}\n"
"\n"
"// Pre-populated boundary intensity injection for all K_O angles in octant\n"
"kernel void radi_wall_out(\n"
"    device float *il_oct              [[buffer(0)]],\n"
"    device float *cell_ilw_oct        [[buffer(1)]],\n"
"    device const int *wall_info       [[buffer(2)]], // 9 ints/wall: btype, ior, ii, jj, kk, iig, jjg, kkg, ic_gas\n"
"    device const float *wall_rad_out  [[buffer(3)]], // k_o floats/wall (precomputed leaving intensity if dln>=0, else -1)\n"
"    constant RadiOctParams &p         [[buffer(4)]],\n"
"    uint2 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint a  = gid.x;\n"
"    uint iw = gid.y;\n"
"    if (a >= p.k_o || iw >= p.n_walls) return;\n"
"    float val = wall_rad_out[iw * p.k_o + a];\n"
"    if (val < -0.5f) return;\n"
"    int bbase = (int)(iw * 9u);\n"
"    int btype = wall_info[bbase + 0];\n"
"    int ior   = wall_info[bbase + 1];\n"
"    int ii    = wall_info[bbase + 2];\n"
"    int jj    = wall_info[bbase + 3];\n"
"    int kk    = wall_info[bbase + 4];\n"
"    int ic    = wall_info[bbase + 8];\n"
"    // btype: 1=OPEN, 2=MIRROR, 3=INTERPOLATED, 4=SOLID\n"
"    if (btype == 4) {\n"
"        if (ic > 0) {\n"
"            uint aior = (uint)(abs(ior) - 1);\n"
"            cell_ilw_oct[((uint)(ic - 1) * 3u + aior) * p.k_o + a] = val;\n"
"        }\n"
"    } else {\n"
"        uint c_idx = (uint)ii + (uint)jj * p.nx_g + (uint)kk * (p.nx_g * p.ny_g);\n"
"        il_oct[c_idx * p.k_o + a] = val;\n"
"    }\n"
"}\n"
"\n"
"// Coalesced diagonal hyperplane wavefront kernel:\n"
"// gid = c_local * k_o + a, so adjacent threads sweep angles a = 0..k_o-1\n"
"// of the same cell at unit stride while sharing cell geometry & extinction!\n"
"kernel void radi_wavefront_slice(\n"
"    device float *il_oct              [[buffer(0)]],\n"
"    device const float *cell_ilw_oct  [[buffer(1)]],\n"
"    device const int *slice_ijk       [[buffer(2)]], // 3 ints per interior cell\n"
"    device const int *cell_index      [[buffer(3)]],\n"
"    device const uchar *cell_solid    [[buffer(4)]],\n"
"    device const float *dx            [[buffer(5)]],\n"
"    device const float *dy            [[buffer(6)]],\n"
"    device const float *dz            [[buffer(7)]],\n"
"    device const float *extcoe        [[buffer(8)]],\n"
"    device const float *rte_src       [[buffer(9)]],\n"
"    device const float4 *ang_params   [[buffer(10)]], // (|dlx|, |dly|, |dlz|, rsa)\n"
"    constant RadiOctParams &p         [[buffer(11)]],\n"
"    constant RadiSliceParams &sp      [[buffer(12)]],\n"
"    uint gid                          [[thread_position_in_grid]])\n"
"{\n"
"    uint total = sp.slice_len * p.k_o;\n"
"    if (gid >= total) return;\n"
"    uint a = gid % p.k_o;\n"
"    uint c = sp.slice_offset + (gid / p.k_o);\n"
"    int i_f = slice_ijk[c * 3u + 0];\n"
"    int j_f = slice_ijk[c * 3u + 1];\n"
"    int k_f = slice_ijk[c * 3u + 2];\n"
"    int I = (p.istep > 0) ? i_f : ((int)p.ibar + 1 - i_f);\n"
"    int J = (p.jstep > 0) ? j_f : ((int)p.jbar + 1 - j_f);\n"
"    int K = (p.kstep > 0) ? k_f : ((int)p.kbar + 1 - k_f);\n"
"\n"
"    uint stride_j = p.nx_g;\n"
"    uint stride_k = p.nx_g * p.ny_g;\n"
"    uint cell_g   = (uint)I + (uint)J * stride_j + (uint)K * stride_k;\n"
"    int ic = cell_index[cell_g];\n"
"    if (ic > 0 && cell_solid[ic] != 0) return;\n"
"\n"
"    uint up_x = (uint)(I - p.istep) + (uint)J * stride_j + (uint)K * stride_k;\n"
"    uint up_y = (uint)I + (uint)(J - p.jstep) * stride_j + (uint)K * stride_k;\n"
"    uint up_z = (uint)I + (uint)J * stride_j + (uint)(K - p.kstep) * stride_k;\n"
"\n"
"    float ilxu = il_oct[up_x * p.k_o + a];\n"
"    float ilyu = il_oct[up_y * p.k_o + a];\n"
"    float ilzu = il_oct[up_z * p.k_o + a];\n"
"    if (ic > 0) {\n"
"        uint cw_base = (uint)(ic - 1) * 3u * p.k_o + a;\n"
"        float wx = cell_ilw_oct[cw_base];\n"
"        float wy = cell_ilw_oct[cw_base + p.k_o];\n"
"        float wz = cell_ilw_oct[cw_base + 2u * p.k_o];\n"
"        if (wx > -1.0e6f) ilxu = wx;\n"
"        if (wy > -1.0e6f) ilyu = wy;\n"
"        if (wz > -1.0e6f) ilzu = wz;\n"
"    }\n"
"\n"
"    float dxi = dx[I];\n"
"    float dyj = dy[J];\n"
"    float dzk = dz[K];\n"
"    float vc  = dxi * dyj * dzk;\n"
"    float4 ap = ang_params[a];\n"
"    float ax  = dyj * dzk * ap.x;\n"
"    float ay  = dxi * dzk * ap.y;\n"
"    float az  = dxi * dyj * ap.z;\n"
"    float rsa = ap.w;\n"
"\n"
"    float a_sum   = ax + ay + az;\n"
"    float aiu_sum = fma(ax, ilxu, fma(ay, ilyu, az * ilzu));\n"
"    float denom   = fma(extcoe[cell_g], vc * rsa, a_sum);\n"
"    float numer   = fma(vc * rsa * p.rfpi, rte_src[cell_g], aiu_sum);\n"
"    float il_new  = max(0.0f, numer / denom);\n"
"    il_oct[cell_g * p.k_o + a] = il_new;\n"
"}\n"
"\n"
"// Race-free accumulation of octant intensities into UIID\n"
"kernel void radi_accum_uiid(\n"
"    device const float *il_oct   [[buffer(0)]],\n"
"    device float *uiid           [[buffer(1)]],\n"
"    device const float4 *ang_p   [[buffer(2)]],\n"
"    constant RadiOctParams &p    [[buffer(3)]],\n"
"    uint cell_g                  [[thread_position_in_grid]])\n"
"{\n"
"    uint total_cells = p.nx_g * p.ny_g * p.nz_g;\n"
"    if (cell_g >= total_cells) return;\n"
"    uint base = cell_g * p.k_o;\n"
"    float sum_u = 0.0f;\n"
"    for (uint a = 0; a < p.k_o; ++a) {\n"
"        sum_u = fma(p.weigh_cyl * ang_p[a].w, il_oct[base + a], sum_u);\n"
"    }\n"
"    uiid[cell_g] += sum_u;\n"
"}\n"
"\n"
"// Gather gas-cell intensities adjacent to walls for incoming flux update\n"
"kernel void radi_wall_in(\n"
"    device const float *il_oct   [[buffer(0)]],\n"
"    device const int *wall_info  [[buffer(1)]],\n"
"    device float *wall_il_gas    [[buffer(2)]], // k_o floats per wall\n"
"    constant RadiOctParams &p    [[buffer(3)]],\n"
"    uint2 gid                    [[thread_position_in_grid]])\n"
"{\n"
"    uint a  = gid.x;\n"
"    uint iw = gid.y;\n"
"    if (a >= p.k_o || iw >= p.n_walls) return;\n"
"    int bbase = (int)(iw * 9u);\n"
"    int iig = wall_info[bbase + 5];\n"
"    int jjg = wall_info[bbase + 6];\n"
"    int kkg = wall_info[bbase + 7];\n"
"    uint c_idx = (uint)iig + (uint)jjg * p.nx_g + (uint)kkg * (p.nx_g * p.ny_g);\n"
"    wall_il_gas[iw * p.k_o + a] = il_oct[c_idx * p.k_o + a];\n"
"}\n";

// Embedded Metal Shading Language (MSL) compute kernels for Phase 2:
// Batched 1D Solid Conduction (HT1D) & Explicit 3D Transport (MASS, DIVG, VELO)
static NSString *const kFdsPhase2ShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"// =========================================================================\n"
"// 1. Batched 1D Solid Wall Conduction (Crank-Nicolson Tridiagonal Solver)\n"
"// =========================================================================\n"
"struct Ht1dParams {\n"
"    uint  n_lines;\n"
"    uint  mat_stride;   // I_MAX_TEMP + 1\n"
"    uint  i_max_temp;\n"
"    uint  radiation;\n"
"    uint  check_substep;\n"
"    uint  wall_inc;\n"
"    float dt_bc;\n"
"    float sigma;\n"
"    float tmp_min;\n"
"    float tmp_max;\n"
"};\n"
"\n"
"kernel void ht1d_crank_nicolson(\n"
"    device float *tmp_all             [[buffer(0)]],\n"
"    device float *dtmp_all            [[buffer(1)]],\n"
"    device float *line_dyn            [[buffer(2)]],  // 16 floats/line\n"
"    device const uint *line_meta      [[buffer(3)]],  // 3 uints/line: surf_slot, tmp_off, backing\n"
"    device const uint *surf_uint      [[buffer(4)]],  // 4 uints/surf: nwp, rdx_off, rdxn_off, node_off\n"
"    device const float *surf_flt      [[buffer(5)]],  // 4 floats/surf: dxf, dxb, delta_tmp_max, time_step_factor\n"
"    device const float *surf_rdx      [[buffer(6)]],\n"
"    device const float *surf_rdxn     [[buffer(7)]],\n"
"    device const float *surf_dxwgt    [[buffer(8)]],\n"
"    device const uint *node_mat_ptr   [[buffer(9)]],\n"
"    device const uint *mat_idx_arr    [[buffer(10)]],\n"
"    device const float *mat_rho_arr   [[buffer(11)]],\n"
"    device const float *mat_vfrac_arr [[buffer(12)]],\n"
"    device const float *mat_k_s       [[buffer(13)]],\n"
"    device const float *mat_c_s       [[buffer(14)]],\n"
"    constant Ht1dParams &p            [[buffer(15)]],\n"
"    uint lid                          [[thread_position_in_grid]])\n"
"{\n"
"    if (lid >= p.n_lines) return;\n"
"    uint surf_slot = line_meta[lid * 3u + 0u];\n"
"    uint tmp_off   = line_meta[lid * 3u + 1u];\n"
"    uint backing   = line_meta[lid * 3u + 2u]; // 0=INSULATED, 1=VOID, 2=EXPOSED\n"
"\n"
"    uint nwp      = surf_uint[surf_slot * 4u + 0u];\n"
"    uint rdx_off  = surf_uint[surf_slot * 4u + 1u];\n"
"    uint rdxn_off = surf_uint[surf_slot * 4u + 2u];\n"
"    uint node_off = surf_uint[surf_slot * 4u + 3u];\n"
"    if (nwp == 0u || nwp > 64u) return;\n"
"\n"
"    float dxf         = surf_flt[surf_slot * 4u + 0u];\n"
"    float dxb         = surf_flt[surf_slot * 4u + 1u];\n"
"    float dtmp_max_sf = surf_flt[surf_slot * 4u + 2u];\n"
"    float ts_factor   = surf_flt[surf_slot * 4u + 3u];\n"
"\n"
"    uint db = lid * 16u;\n"
"    float tmp_g      = line_dyn[db + 0u];\n"
"    float htcf       = line_dyn[db + 1u];\n"
"    float q_rad_in   = line_dyn[db + 2u];\n"
"    float emiss_f    = line_dyn[db + 3u];\n"
"    float q_liq_f    = line_dyn[db + 4u];\n"
"    float tmp_gas_b  = line_dyn[db + 5u];\n"
"    float htcb_in    = line_dyn[db + 6u];\n"
"    float q_rad_in_b = line_dyn[db + 7u];\n"
"    float emiss_b    = line_dyn[db + 8u];\n"
"    float q_liq_b    = line_dyn[db + 9u];\n"
"    float tmp_f      = line_dyn[db + 10u];\n"
"    float tmp_b      = line_dyn[db + 11u];\n"
"    float tmp_f_old  = tmp_f;\n"
"\n"
"    float tmp_l[66];\n"
"    float dtmp_acc[66];\n"
"    float ks[66];\n"
"    float rcs[64];\n"
"    float aas[64];\n"
"    float bbs[64];\n"
"    float ccs[64];\n"
"    float ddt[64];\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_l[i] = tmp_all[tmp_off + i];\n"
"        dtmp_acc[i] = 0.0f;\n"
"    }\n"
"\n"
"    float t_sub = 0.0f;\n"
"    float dt_sub = p.dt_bc;\n"
"    uint  n_sub = 1u;\n"
"    uint  max_sub = (uint)max(1, (int)rint(ts_factor * (float)p.wall_inc));\n"
"    float q_con_acc = 0.0f;\n"
"    float q_rad_acc = 0.0f;\n"
"\n"
"    for (uint iter = 0u; iter < max_sub + 4u; ++iter) {\n"
"        // 1. Evaluate temperature-dependent K_S and RHO_C_S\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            int itmp = clamp((int)tmp_l[i], 0, (int)p.i_max_temp - 1);\n"
"            uint m0 = node_mat_ptr[node_off + (i - 1u)];\n"
"            uint m1 = node_mat_ptr[node_off + i];\n"
"            float volsum = 0.0f;\n"
"            float k_val = 0.0f;\n"
"            float rc_val = 0.0f;\n"
"            for (uint m = m0; m < m1; ++m) {\n"
"                uint midx = mat_idx_arr[m];\n"
"                float vf = mat_vfrac_arr[m];\n"
"                float rv = mat_rho_arr[m];\n"
"                uint tidx = midx * p.mat_stride + (uint)itmp;\n"
"                volsum += vf;\n"
"                k_val  = fma(vf, mat_k_s[tidx], k_val);\n"
"                rc_val = fma(rv, mat_c_s[tidx], rc_val);\n"
"            }\n"
"            if (volsum > 0.0f) k_val /= volsum;\n"
"            if (k_val  <= 1.0e-12f) k_val  = 10000.0f;\n"
"            if (rc_val <= 1.0e-12f) rc_val = 0.001f;\n"
"            ks[i] = k_val;\n"
"            rcs[i - 1u] = rc_val;\n"
"        }\n"
"        ks[0] = ks[1];\n"
"        ks[nwp + 1u] = ks[nwp];\n"
"        for (uint i = 1u; i < nwp; ++i) {\n"
"            float w = surf_dxwgt[rdxn_off + i];\n"
"            ks[i] = 1.0f / (w / ks[i] + (1.0f - w) / ks[i + 1u]);\n"
"        }\n"
"\n"
"        // 2. Backside HTC\n"
"        float htcb = 0.0f;\n"
"        float tgb  = tmp_gas_b;\n"
"        float qrib = q_rad_in_b;\n"
"        float em_b = emiss_b;\n"
"        float qlb  = q_liq_b;\n"
"        if (backing == 0u) {\n"
"            htcb = 0.0f; qrib = 0.0f; em_b = 0.0f; qlb = 0.0f; tgb = tmp_b;\n"
"        } else if (htcb_in >= 0.0f) {\n"
"            htcb = htcb_in;\n"
"        } else {\n"
"            htcb = 1.31f * pow(fabs(tgb - tmp_b), 1.0f / 3.0f);\n"
"        }\n"
"\n"
"        // 3. Adaptive substep check matching wall.f90:2337-2356\n"
"        if (p.check_substep != 0u) {\n"
"            float q_con_f_cur = htcf * (tmp_g - tmp_f);\n"
"            float q_con_b_cur = htcb * (tgb - tmp_b);\n"
"            float q_net_f = q_con_f_cur;\n"
"            float q_net_b = q_con_b_cur;\n"
"            if (p.radiation != 0u) {\n"
"                float tf2 = tmp_f * tmp_f;\n"
"                float tb2 = tmp_b * tmp_b;\n"
"                q_net_f += q_rad_in - (emiss_f * p.sigma) * tf2 * tf2;\n"
"                q_net_b += qrib     - (em_b    * p.sigma) * tb2 * tb2;\n"
"            }\n"
"            float max_dtmp = 0.0f;\n"
"            if (nwp == 1u) {\n"
"                float d1 = (p.dt_bc / rcs[0]) * (surf_rdx[rdx_off + 1u] * (q_net_f - q_net_b));\n"
"                max_dtmp = fabs(d1);\n"
"            } else {\n"
"                float d1 = (p.dt_bc / rcs[0]) * (surf_rdx[rdx_off + 1u] * (ks[1] * surf_rdxn[rdxn_off + 1u] * (tmp_l[2] - tmp_l[1]) + q_net_f));\n"
"                max_dtmp = max(max_dtmp, fabs(d1));\n"
"                for (uint i = 2u; i < nwp; ++i) {\n"
"                    float di = (p.dt_bc / rcs[i - 1u]) * (surf_rdx[rdx_off + i] * (\n"
"                        ks[i]      * surf_rdxn[rdxn_off + i]      * (tmp_l[i + 1u] - tmp_l[i]) -\n"
"                        ks[i - 1u] * surf_rdxn[rdxn_off + i - 1u] * (tmp_l[i] - tmp_l[i - 1u])));\n"
"                    max_dtmp = max(max_dtmp, fabs(di));\n"
"                }\n"
"                float dn = (p.dt_bc / rcs[nwp - 1u]) * (surf_rdx[rdx_off + nwp] * (\n"
"                    -q_net_b - ks[nwp - 1u] * surf_rdxn[rdxn_off + nwp - 1u] * (tmp_l[nwp] - tmp_l[nwp - 1u])));\n"
"                max_dtmp = max(max_dtmp, fabs(dn));\n"
"            }\n"
"            float ratio = max(1.0e-12f, max_dtmp / dtmp_max_sf);\n"
"            uint n_div = min(max_sub, (uint)max(1, (int)rint(ratio)));\n"
"            dt_sub = min(p.dt_bc - t_sub, p.dt_bc / (float)n_div);\n"
"            dt_sub = max(dt_sub, 1.0e-6f * p.dt_bc);\n"
"        }\n"
"        t_sub += dt_sub;\n"
"\n"
"        // 4. Assemble exact Delta-Form Crank-Nicolson tridiagonal matrix (zero FP32 stagnation)\n"
"        float kodxf = ks[0] / dxf;\n"
"        float kodxb = ks[nwp] / dxb;\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float inv_rc = 1.0f / rcs[i - 1u];\n"
"            float rdx_i  = surf_rdx[rdx_off + i];\n"
"            float bb = -0.5f * dt_sub * ks[i - 1u] * surf_rdxn[rdxn_off + i - 1u] * rdx_i * inv_rc;\n"
"            float aa = -0.5f * dt_sub * ks[i]      * surf_rdxn[rdxn_off + i]      * rdx_i * inv_rc;\n"
"            float dtp = (tmp_all[tmp_off + i + 1u] - tmp_all[tmp_off + i]) + (dtmp_acc[i + 1u] - dtmp_acc[i]);\n"
"            float dtm = (tmp_all[tmp_off + i]      - tmp_all[tmp_off + i - 1u]) + (dtmp_acc[i] - dtmp_acc[i - 1u]);\n"
"            bbs[i - 1u] = bb;\n"
"            aas[i - 1u] = aa;\n"
"            ddt[i - 1u] = 1.0f - aa - bb;\n"
"            ccs[i - 1u] = -2.0f * aa * dtp + 2.0f * bb * dtm;\n"
"        }\n"
"\n"
"        float rfacf, rfacf2, g_f;\n"
"        float dt10 = (tmp_all[tmp_off + 1u] - tmp_all[tmp_off + 0u]) + (dtmp_acc[1u] - dtmp_acc[0u]);\n"
"        if (p.radiation == 0u) {\n"
"            rfacf  = 0.5f * htcf;\n"
"            rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            g_f    = (kodxf * dt10 + htcf * (tmp_g - tmp_f) + q_liq_f - rfacf * ((tmp_l[0] + tmp_l[1]) - 2.0f * tmp_f)) / (kodxf + rfacf);\n"
"        } else {\n"
"            float tf2 = tmp_f * tmp_f;\n"
"            float em_sig_tf3 = (emiss_f * p.sigma) * tf2 * tmp_f;\n"
"            rfacf  = 0.5f * htcf + 2.0f * em_sig_tf3;\n"
"            rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            g_f    = (kodxf * dt10 + htcf * (tmp_g - tmp_f) + q_liq_f + (q_rad_in - em_sig_tf3 * tmp_f) - rfacf * ((tmp_l[0] + tmp_l[1]) - 2.0f * tmp_f)) / (kodxf + rfacf);\n"
"        }\n"
"\n"
"        float rfacb, rfacb2, g_b;\n"
"        float dtnb = (tmp_all[tmp_off + nwp] - tmp_all[tmp_off + nwp + 1u]) + (dtmp_acc[nwp] - dtmp_acc[nwp + 1u]);\n"
"        if (p.radiation == 0u) {\n"
"            rfacb  = 0.5f * htcb;\n"
"            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            g_b    = (kodxb * dtnb + htcb * (tgb - tmp_b) + qlb - rfacb * ((tmp_l[nwp] + tmp_l[nwp + 1u]) - 2.0f * tmp_b)) / (kodxb + rfacb);\n"
"        } else {\n"
"            float tb2 = tmp_b * tmp_b;\n"
"            float em_sig_tb3 = (em_b * p.sigma) * tb2 * tmp_b;\n"
"            rfacb  = 0.5f * htcb + 2.0f * em_sig_tb3;\n"
"            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            g_b    = (kodxb * dtnb + htcb * (tgb - tmp_b) + qlb + (qrib - em_sig_tb3 * tmp_b) - rfacb * ((tmp_l[nwp] + tmp_l[nwp + 1u]) - 2.0f * tmp_b)) / (kodxb + rfacb);\n"
"        }\n"
"\n"
"        ccs[0]        -= bbs[0] * g_f;\n"
"        ccs[nwp - 1u] -= aas[nwp - 1u] * g_b;\n"
"        ddt[0]        += bbs[0] * rfacf2;\n"
"        ddt[nwp - 1u] += aas[nwp - 1u] * rfacb2;\n"
"\n"
"        // 5. Thomas Tridiagonal Forward + Backward Sweep for delta_T\n"
"        for (uint i = 1u; i < nwp; ++i) {\n"
"            float rr = bbs[i] / ddt[i - 1u];\n"
"            ddt[i] -= rr * aas[i - 1u];\n"
"            ccs[i] -= rr * ccs[i - 1u];\n"
"        }\n"
"        ccs[nwp - 1u] /= ddt[nwp - 1u];\n"
"        for (int i = (int)nwp - 2; i >= 0; --i) {\n"
"            ccs[i] = (ccs[i] - aas[i] * ccs[i + 1]) / ddt[i];\n"
"        }\n"
"\n"
"        // 6. Accumulate sub-ULP-preserving delta_T & update fluxes\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float di = ccs[i - 1u];\n"
"            float t_cand = tmp_all[tmp_off + i] + (dtmp_acc[i] + di);\n"
"            if (t_cand < p.tmp_min) { di = p.tmp_min - tmp_l[i]; t_cand = p.tmp_min; }\n"
"            else if (t_cand > p.tmp_max) { di = p.tmp_max - tmp_l[i]; t_cand = p.tmp_max; }\n"
"            dtmp_acc[i] += di;\n"
"            tmp_l[i] = t_cand;\n"
"        }\n"
"        float d0 = rfacf2 * ccs[0] + g_f;\n"
"        float t0_cand = tmp_all[tmp_off + 0u] + (dtmp_acc[0] + d0);\n"
"        if (t0_cand < p.tmp_min) { d0 = p.tmp_min - tmp_l[0]; t0_cand = p.tmp_min; }\n"
"        dtmp_acc[0] += d0;\n"
"        tmp_l[0] = t0_cand;\n"
"        float dn = rfacb2 * ccs[nwp - 1u] + g_b;\n"
"        float tn_cand = tmp_all[tmp_off + nwp + 1u] + (dtmp_acc[nwp + 1u] + dn);\n"
"        if (tn_cand < p.tmp_min) { dn = p.tmp_min - tmp_l[nwp + 1u]; tn_cand = p.tmp_min; }\n"
"        dtmp_acc[nwp + 1u] += dn;\n"
"        tmp_l[nwp + 1u] = tn_cand;\n"
"\n"
"        q_con_acc += htcf * dt_sub * (tmp_g - 0.5f * tmp_f);\n"
"        tmp_f_old = tmp_f;\n"
"        float dtf_step = 0.5f * (d0 + ccs[0]);\n"
"        tmp_f = 0.5f * (tmp_l[0] + tmp_l[1]);\n"
"        tmp_b = 0.5f * (tmp_l[nwp] + tmp_l[nwp + 1u]);\n"
"        q_con_acc -= 0.5f * htcf * dt_sub * tmp_f;\n"
"        if (p.radiation != 0u) {\n"
"            float tf2 = tmp_f_old * tmp_f_old;\n"
"            float tf3 = tf2 * tmp_f_old;\n"
"            q_rad_acc += dt_sub * (tf3 * tmp_f_old + 2.0f * tf3 * dtf_step);\n"
"        }\n"
"        tmp_f = clamp(tmp_f, p.tmp_min, p.tmp_max);\n"
"        tmp_b = clamp(tmp_b, p.tmp_min, p.tmp_max);\n"
"        if (tmp_f == p.tmp_min || tmp_f == p.tmp_max) {\n"
"            float t0_cl = 2.0f * tmp_f - tmp_l[1];\n"
"            dtmp_acc[0] += t0_cl - tmp_l[0];\n"
"            tmp_l[0] = t0_cl;\n"
"        }\n"
"        if (tmp_b == p.tmp_min || tmp_b == p.tmp_max) {\n"
"            float tn_cl = 2.0f * tmp_b - tmp_l[nwp];\n"
"            dtmp_acc[nwp + 1u] += tn_cl - tmp_l[nwp + 1u];\n"
"            tmp_l[nwp + 1u] = tn_cl;\n"
"        }\n"
"\n"
"        if (t_sub >= p.dt_bc * (1.0f - 1.0e-5f)) break;\n"
"        n_sub += 1u;\n"
"    }\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_all[tmp_off + i]  = tmp_l[i];\n"
"        dtmp_all[tmp_off + i] = dtmp_acc[i];\n"
"    }\n"
"    line_dyn[db + 10u] = tmp_f;\n"
"    line_dyn[db + 11u] = tmp_b;\n"
"    line_dyn[db + 12u] = tmp_f_old;\n"
"    line_dyn[db + 13u] = q_con_acc / p.dt_bc;\n"
"    line_dyn[db + 14u] = (p.radiation != 0u) ? ((q_rad_acc / p.dt_bc) * p.sigma * emiss_f) : 0.0f;\n"
"    line_dyn[db + 15u] = (float)n_sub;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 2. Fused 3-Axis Flux Limiter & Species Scalar Builder (MASS + DIVG)\n"
"// =========================================================================\n"
"struct TransParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;   // ibar+2, jbar+2, kbar+2\n"
"    uint nx_p, ny_p, nz_p;   // ibar+4, jbar+4, kbar+4\n"
"    uint nx_u, ny_v, nz_w;   // ibar+3, jbar+3, kbar+3\n"
"    uint n_total_scalars;\n"
"    uint n_tracked_species;\n"
"    uint n_fields;           // fields to flux-limit\n"
"    uint mw_corr;            // 1 if slot n_total_scalars holds RHO/MW\n"
"    uint limiter;            // 0=CENTRAL, 1=GODUNOV, 2=MINMOD, 3=SUPERBEE, 4=CHARM\n"
"    uint i_max_temp;\n"
"    uint tab_stride;         // I_MAX_TEMP + 1\n"
"    uint sim_mode;           // 0=DNS, 1=LES, 2=VLES/SVLES\n"
"    uint const_gamma;\n"
"    uint check_vn;\n"
"    uint compute_enthalpy;\n"
"    uint do_diff_zerosum;\n"
"    uint n_ext_walls;\n"
"    uint n_cells_ic;\n"
"    uint n_edges;\n"
"    float rsc_t;\n"
"    float rpr_t;\n"
"    float cpopr;\n"
"    float c_deardorff;\n"
"    float tf_w0;\n"
"    float tf_w1;\n"
"    float foth;\n"
"};\n"
"\n"
"inline float eval_flux_limiter(float a, float um1, float u0, float up1, float up2, uint lim) {\n"
"    if (lim == 0u) return 0.5f * (u0 + up1);\n"
"    if (lim == 1u) return (a > 0.0f) ? u0 : up1;\n"
"    float du_loc = up1 - u0;\n"
"    float du_up  = (a > 0.0f) ? (u0 - um1) : (up2 - up1);\n"
"    float b = 0.0f;\n"
"    if (lim == 2u) { // MINMOD\n"
"        float r = clamp(du_up / (du_loc + copysign(1.0e-12f, du_loc)), -1.0e6f, 1.0e6f);\n"
"        b = max(0.0f, min(r, 1.0f));\n"
"        return (a > 0.0f) ? fma(0.5f * b, du_loc, u0) : fma(-0.5f * b, du_loc, up1);\n"
"    } else if (lim == 3u) { // SUPERBEE\n"
"        float r = clamp(du_up / (du_loc + copysign(1.0e-12f, du_loc)), -1.0e6f, 1.0e6f);\n"
"        b = max(0.0f, max(min(2.0f * r, 1.0f), min(r, 2.0f)));\n"
"        return (a > 0.0f) ? fma(0.5f * b, du_loc, u0) : fma(-0.5f * b, du_loc, up1);\n"
"    } else { // CHARM (lim == 4)\n"
"        if (fabs(du_up) > 1.0e-12f) {\n"
"            float r = du_loc / du_up;\n"
"            if (r > 0.0f) {\n"
"                if (r > 1.0e6f) {\n"
"                    b = 3.0f;\n"
"                } else {\n"
"                    float rp1 = r + 1.0f;\n"
"                    b = (r * (3.0f * r + 1.0f)) / (rp1 * rp1);\n"
"                }\n"
"            }\n"
"        }\n"
"        return (a > 0.0f) ? fma(0.5f * b, du_up, u0) : fma(-0.5f * b, du_up, up1);\n"
"    }\n"
"}\n"
"\n"
"// Build RHO*ZZ(:,:,:,0..n_total_scalars-1) and optional RHO/MW in slot n_total_scalars\n"
"kernel void trans_build_rhoz(\n"
"    device const float *rho     [[buffer(0)]],\n"
"    device const float *zz      [[buffer(1)]],\n"
"    device const float *mwr_z   [[buffer(2)]],\n"
"    device float *scalar_pad    [[buffer(3)]],\n"
"    constant TransParams &p     [[buffer(4)]],\n"
"    uint idx                    [[thread_position_in_grid]])\n"
"{\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    if (idx >= n_pad) return;\n"
"    float r = rho[idx];\n"
"    float rmw = 0.0f;\n"
"    for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"        float z = zz[n * n_pad + idx];\n"
"        scalar_pad[n * n_pad + idx] = r * z;\n"
"        if (p.mw_corr != 0u && n < p.n_tracked_species) {\n"
"            rmw = fma(mwr_z[n], z, rmw);\n"
"        }\n"
"    }\n"
"    if (p.mw_corr != 0u) {\n"
"        scalar_pad[p.n_total_scalars * n_pad + idx] = r * rmw;\n"
"    }\n"
"}\n"
"\n"
"// Fused X+Y+Z Flux Limiter across all n_fields in a single GPU pass (with off-wall clamp!)\n"
"kernel void trans_flux_limiter_3d(\n"
"    device const float *u_vel         [[buffer(0)]],\n"
"    device const float *v_vel         [[buffer(1)]],\n"
"    device const float *w_vel         [[buffer(2)]],\n"
"    device const float *sc_pad        [[buffer(3)]],\n"
"    device float *fx                  [[buffer(4)]],\n"
"    device float *fy                  [[buffer(5)]],\n"
"    device float *fz                  [[buffer(6)]],\n"
"    device const uchar *offwall_mask  [[buffer(7)]],\n"
"    constant TransParams &p           [[buffer(8)]],\n"
"    uint3 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint i = gid.x;\n"
"    uint j = gid.y;\n"
"    uint k_tot = p.kbar + 1u;\n"
"    uint s = gid.z / k_tot;\n"
"    uint k = gid.z - s * k_tot;\n"
"    if (i > p.ibar || j > p.jbar || s >= p.n_fields) return;\n"
"\n"
"    uint sJ_p = p.nx_p;\n"
"    uint sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint sJ_g = p.nx_g;\n"
"    uint sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"\n"
"    uint p_base = s * n_pad + (i + 1u) + (j + 1u) * sJ_p + (k + 1u) * sK_p;\n"
"    uint g_cell = i + j * sJ_g + k * sK_g;\n"
"    uint g_idx  = s * n_reg + g_cell;\n"
"    float u0 = sc_pad[p_base];\n"
"    uchar ow_c = offwall_mask[g_cell];\n"
"\n"
"    if (j >= 1u && k >= 1u) {\n"
"        float a = u_vel[(i + 1u) + j * p.nx_u + k * (p.nx_u * p.ny_g)];\n"
"        float up1 = sc_pad[p_base + 1u];\n"
"        float um1 = (a > 0.0f && (ow_c & 1u) != 0u) ? u0 : sc_pad[p_base - 1u];\n"
"        float up2 = (a < 0.0f && (offwall_mask[g_cell + 1u] & 2u) != 0u) ? up1 : sc_pad[p_base + 2u];\n"
"        fx[g_idx] = eval_flux_limiter(a, um1, u0, up1, up2, p.limiter);\n"
"    }\n"
"    if (i >= 1u && k >= 1u) {\n"
"        float a = v_vel[i + (j + 1u) * p.nx_g + k * (p.nx_g * p.ny_v)];\n"
"        float up1 = sc_pad[p_base + sJ_p];\n"
"        float um1 = (a > 0.0f && (ow_c & 4u) != 0u) ? u0 : sc_pad[p_base - sJ_p];\n"
"        float up2 = (a < 0.0f && (offwall_mask[g_cell + sJ_g] & 8u) != 0u) ? up1 : sc_pad[p_base + 2u * sJ_p];\n"
"        fy[g_idx] = eval_flux_limiter(a, um1, u0, up1, up2, p.limiter);\n"
"    }\n"
"    if (i >= 1u && j >= 1u) {\n"
"        float a = w_vel[i + j * p.nx_g + (k + 1u) * sK_g];\n"
"        float up1 = sc_pad[p_base + sK_p];\n"
"        float um1 = (a > 0.0f && (ow_c & 16u) != 0u) ? u0 : sc_pad[p_base - sK_p];\n"
"        float up2 = (a < 0.0f && (offwall_mask[g_cell + sK_g] & 32u) != 0u) ? up1 : sc_pad[p_base + 2u * sK_p];\n"
"        fz[g_idx] = eval_flux_limiter(a, um1, u0, up1, up2, p.limiter);\n"
"    }\n"
"}\n"
"\n"
"// In-place GPU MAXLOC MW correction so SUM(RHO*ZZ/MW)_face == (RHO/MW)_face\n"
"kernel void trans_mw_corr_3d(\n"
"    device float *fx            [[buffer(0)]],\n"
"    device float *fy            [[buffer(1)]],\n"
"    device float *fz            [[buffer(2)]],\n"
"    device const float *mwr_z   [[buffer(3)]],\n"
"    constant TransParams &p     [[buffer(4)]],\n"
"    uint3 gid                   [[thread_position_in_grid]])\n"
"{\n"
"    uint i = gid.x, j = gid.y, k = gid.z;\n"
"    if (i > p.ibar || j > p.jbar || k > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = i + j * sJ_g + k * sK_g;\n"
"    uint slot0 = p.n_total_scalars * n_reg + gi;\n"
"    if (j >= 1u && k >= 1u) {\n"
"        uint nm = 0u; float vm = fx[gi];\n"
"        for (uint m = 1u; m < p.n_tracked_species; ++m) {\n"
"            float v = fx[m * n_reg + gi]; if (v > vm) { vm = v; nm = m; }\n"
"        }\n"
"        float smw = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            if (m != nm) smw = fma(fx[m * n_reg + gi], mwr_z[m], smw);\n"
"        }\n"
"        fx[nm * n_reg + gi] = max(0.0f, fx[slot0] - smw) / mwr_z[nm];\n"
"    }\n"
"    if (i >= 1u && k >= 1u) {\n"
"        uint nm = 0u; float vm = fy[gi];\n"
"        for (uint m = 1u; m < p.n_tracked_species; ++m) {\n"
"            float v = fy[m * n_reg + gi]; if (v > vm) { vm = v; nm = m; }\n"
"        }\n"
"        float smw = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            if (m != nm) smw = fma(fy[m * n_reg + gi], mwr_z[m], smw);\n"
"        }\n"
"        fy[nm * n_reg + gi] = max(0.0f, fy[slot0] - smw) / mwr_z[nm];\n"
"    }\n"
"    if (i >= 1u && j >= 1u) {\n"
"        uint nm = 0u; float vm = fz[gi];\n"
"        for (uint m = 1u; m < p.n_tracked_species; ++m) {\n"
"            float v = fz[m * n_reg + gi]; if (v > vm) { vm = v; nm = m; }\n"
"        }\n"
"        float smw = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            if (m != nm) smw = fma(fz[m * n_reg + gi], mwr_z[m], smw);\n"
"        }\n"
"        fz[nm * n_reg + gi] = max(0.0f, fz[slot0] - smw) / mwr_z[nm];\n"
"    }\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 3. Fused 3D DIVG Diffusion, Thermal Conductivity & Sensible Enthalpy\n"
"// =========================================================================\n"
"kernel void divg_diff_and_props(\n"
"    device const float *rho        [[buffer(0)]],\n"
"    device const float *tmp        [[buffer(1)]],\n"
"    device const float *zz         [[buffer(2)]],\n"
"    device const float *mu         [[buffer(3)]],\n"
"    device const float *mu_dns     [[buffer(4)]],\n"
"    device const int *cell_index   [[buffer(5)]],\n"
"    device const uchar *cell_solid [[buffer(6)]],\n"
"    device const float *dz_tab     [[buffer(7)]],\n"
"    device const float *hsens_tab  [[buffer(8)]],\n"
"    device const float *cpz_tab    [[buffer(9)]],\n"
"    device const float *krsqmw_tab [[buffer(10)]],\n"
"    device const float *rsq_mw     [[buffer(11)]],\n"
"    device const float *sct_fac    [[buffer(12)]],\n"
"    device float *rho_d            [[buffer(13)]],\n"
"    device float *cp_out           [[buffer(14)]],\n"
"    device float *rhg_out          [[buffer(15)]],\n"
"    device float *kp_out           [[buffer(16)]],\n"
"    device float *dzmax_out        [[buffer(17)]],\n"
"    device float *rho_hs_pad       [[buffer(18)]],\n"
"    constant TransParams &p        [[buffer(19)]],\n"
"    uint3 gid                      [[thread_position_in_grid]])\n"
"{\n"
"    uint ix = gid.x, iy = gid.y, iz = gid.z;\n"
"    if (ix >= p.nx_p || iy >= p.ny_p || iz >= p.nz_p) return;\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    uint idx_p = ix + iy * p.nx_p + iz * (p.nx_p * p.ny_p);\n"
"    float r = rho[idx_p];\n"
"    float T = tmp[idx_p];\n"
"\n"
"    // A) Precompute RHO_H_S_P over full -1:IBP1+1 for ENTHALPY_ADVECTION_NEW\n"
"    if (p.compute_enthalpy != 0u) {\n"
"        int it_fl = clamp((int)T, 0, (int)p.i_max_temp - 1);\n"
"        float frac = T - (float)it_fl;\n"
"        float hs = 0.0f;\n"
"        for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"            float z = zz[m * n_pad + idx_p];\n"
"            uint off = m * p.tab_stride + (uint)it_fl;\n"
"            float h0 = hsens_tab[off];\n"
"            float h1 = hsens_tab[off + 1u];\n"
"            hs = fma(z, fma(frac, h1 - h0, h0), hs);\n"
"        }\n"
"        rho_hs_pad[idx_p] = r * hs;\n"
"    }\n"
"\n"
"    // B) Regular grid (0..IBP1, 0..JBP1, 0..KBP1)\n"
"    if (ix < 1u || ix > p.nx_g || iy < 1u || iy > p.ny_g || iz < 1u || iz > p.nz_g) return;\n"
"    uint I = ix - 1u, J = iy - 1u, K = iz - 1u;\n"
"    uint n_reg = p.nx_g * p.ny_g * p.nz_g;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    float mu_v = mu[gi];\n"
"    float mud_v = mu_dns[gi];\n"
"    float mu_turb = max(0.0f, mu_v - mud_v);\n"
"    float dzm = 0.0f;\n"
"\n"
"    // Species diffusivity RHO_D\n"
"    if (p.n_total_scalars > 1u) {\n"
"        int it_fl = clamp((int)T, 0, (int)p.i_max_temp - 1);\n"
"        float frac = T - (float)it_fl;\n"
"        for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"            float rd;\n"
"            if (p.sim_mode == 0u || p.sim_mode == 1u) {\n"
"                uint off = n * p.tab_stride + (uint)it_fl;\n"
"                float d0 = dz_tab[off];\n"
"                float d1 = dz_tab[off + 1u];\n"
"                rd = r * fma(frac, d1 - d0, d0);\n"
"                if (p.sim_mode == 1u) rd = fma(mu_turb, sct_fac[n], rd);\n"
"            } else {\n"
"                rd = max(0.0f, mu_v) * p.rsc_t;\n"
"            }\n"
"            rho_d[n * n_reg + gi] = rd;\n"
"            if (p.check_vn != 0u) dzm = max(dzm, rd / (r + 1.0e-12f));\n"
"        }\n"
"    }\n"
"\n"
"    // Interior CP, R_H_G, KP\n"
"    bool interior = (I >= 1u && I <= p.ibar && J >= 1u && J <= p.jbar && K >= 1u && K <= p.kbar);\n"
"    float kp = 0.0f;\n"
"    if (p.sim_mode == 2u) {\n"
"        kp = mu_v * p.cpopr;\n"
"    }\n"
"    if (interior) {\n"
"        int it_ni = clamp((int)rint(T), 0, (int)p.i_max_temp);\n"
"        float cp_v = 1.0f;\n"
"        if (p.const_gamma == 0u) {\n"
"            cp_v = 0.0f;\n"
"            for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"                cp_v = fma(cpz_tab[m * p.tab_stride + (uint)it_ni], zz[m * n_pad + idx_p], cp_v);\n"
"            }\n"
"            cp_out[gi]  = cp_v;\n"
"            rhg_out[gi] = 1.0f / (cp_v * T);\n"
"        }\n"
"        if (p.sim_mode == 0u || p.sim_mode == 1u) {\n"
"            int ic = cell_index[gi];\n"
"            bool is_solid = (ic > 0 && cell_solid[ic] != 0);\n"
"            if (!is_solid) {\n"
"                float num = 0.0f, den = 0.0f;\n"
"                for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"                    float z = zz[m * n_pad + idx_p];\n"
"                    num = fma(krsqmw_tab[m * p.tab_stride + (uint)it_ni], z, num);\n"
"                    den = fma(rsq_mw[m], z, den);\n"
"                }\n"
"                kp = (den > 1.0e-12f) ? (num / den) : 0.0f;\n"
"            }\n"
"            if (p.sim_mode == 1u) {\n"
"                kp += mu_turb * ((p.const_gamma == 0u) ? (cp_v * p.rpr_t) : p.cpopr);\n"
"            }\n"
"        }\n"
"        if (p.check_vn != 0u && p.const_gamma == 0u) {\n"
"            dzm = max(dzm, kp / (cp_v * r));\n"
"        }\n"
"    }\n"
"    kp_out[gi] = kp;\n"
"    if (p.check_vn != 0u) dzmax_out[gi] = dzm;\n"
"}\n"
"\n"
"kernel void divg_kp_ext_bc(\n"
"    device float *kp             [[buffer(0)]],\n"
"    device const uint *ext_pairs [[buffer(1)]], // 2 uints/ext_wall: ghost_gi, gas_gi\n"
"    constant TransParams &p      [[buffer(2)]],\n"
"    uint iw                      [[thread_position_in_grid]])\n"
"{\n"
"    if (iw >= p.n_ext_walls) return;\n"
"    kp[ext_pairs[iw * 2u + 0u]] = kp[ext_pairs[iw * 2u + 1u]];\n"
"}\n"
"\n"
"kernel void divg_diff_and_kdtd_flux(\n"
"    device const float *tmp     [[buffer(0)]],\n"
"    device const float *zz      [[buffer(1)]],\n"
"    device const float *rho_d   [[buffer(2)]],\n"
"    device const float *kp      [[buffer(3)]],\n"
"    device const float *rdxn    [[buffer(4)]],\n"
"    device const float *rdyn    [[buffer(5)]],\n"
"    device const float *rdzn    [[buffer(6)]],\n"
"    device float *rd_dzdx       [[buffer(7)]],\n"
"    device float *rd_dzdy       [[buffer(8)]],\n"
"    device float *rd_dzdz       [[buffer(9)]],\n"
"    device float *kdtdx         [[buffer(10)]],\n"
"    device float *kdtdy         [[buffer(11)]],\n"
"    device float *kdtdz         [[buffer(12)]],\n"
"    constant TransParams &p     [[buffer(13)]],\n"
"    uint3 gid                   [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"\n"
"    float rxn = rdxn[I], ryn = rdyn[J], rzn = rdzn[K];\n"
"    float t0 = tmp[pi];\n"
"    float k0 = kp[gi];\n"
"    kdtdx[gi] = 0.5f * (kp[gi + 1u]   + k0) * ((tmp[pi + 1u]   - t0) * rxn);\n"
"    kdtdy[gi] = 0.5f * (kp[gi + sJ_g] + k0) * ((tmp[pi + sJ_p] - t0) * ryn);\n"
"    kdtdz[gi] = 0.5f * (kp[gi + sK_g] + k0) * ((tmp[pi + sK_p] - t0) * rzn);\n"
"\n"
"    if (p.n_total_scalars > 1u) {\n"
"        uint nx_m = 0u, ny_m = 0u, nz_m = 0u;\n"
"        float zx_m = -1.0e30f, zy_m = -1.0e30f, zz_m = -1.0e30f;\n"
"        float dx_at_m = 0.0f, dy_at_m = 0.0f, dz_at_m = 0.0f;\n"
"        float sum_dx = 0.0f, sum_dy = 0.0f, sum_dz = 0.0f;\n"
"        for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"            uint gb = n * n_reg + gi;\n"
"            uint pb = n * n_pad + pi;\n"
"            float z0 = zz[pb];\n"
"            float zx = zz[pb + 1u];\n"
"            float zy = zz[pb + sJ_p];\n"
"            float zz1 = zz[pb + sK_p];\n"
"            float r0 = rho_d[gb];\n"
"            float fxv = 0.5f * (rho_d[gb + 1u]   + r0) * ((zx  - z0) * rxn);\n"
"            float fyv = 0.5f * (rho_d[gb + sJ_g] + r0) * ((zy  - z0) * ryn);\n"
"            float fzv = 0.5f * (rho_d[gb + sK_g] + r0) * ((zz1 - z0) * rzn);\n"
"            rd_dzdx[gb] = fxv;\n"
"            rd_dzdy[gb] = fyv;\n"
"            rd_dzdz[gb] = fzv;\n"
"            if (p.do_diff_zerosum != 0u && n < p.n_tracked_species) {\n"
"                sum_dx += fxv; sum_dy += fyv; sum_dz += fzv;\n"
"                float sx = z0 + zx;  if (sx > zx_m) { zx_m = sx; nx_m = n; dx_at_m = fxv; }\n"
"                float sy = z0 + zy;  if (sy > zy_m) { zy_m = sy; ny_m = n; dy_at_m = fyv; }\n"
"                float sz = z0 + zz1; if (sz > zz_m) { zz_m = sz; nz_m = n; dz_at_m = fzv; }\n"
"            }\n"
"        }\n"
"        if (p.do_diff_zerosum != 0u && p.n_tracked_species > 0u) {\n"
"            rd_dzdx[nx_m * n_reg + gi] = -(sum_dx - dx_at_m);\n"
"            rd_dzdy[ny_m * n_reg + gi] = -(sum_dy - dy_at_m);\n"
"            rd_dzdz[nz_m * n_reg + gi] = -(sum_dz - dz_at_m);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// Fused interior enthalpy advection divergence U_DOT_DEL_RHO_H_S (eliminates 3D FX/FY/FZ readback!)\n"
"kernel void divg_enthalpy_div(\n"
"    device const float *u_vel         [[buffer(0)]],\n"
"    device const float *v_vel         [[buffer(1)]],\n"
"    device const float *w_vel         [[buffer(2)]],\n"
"    device const float *rho_hs_pad    [[buffer(3)]],\n"
"    device const float *fx            [[buffer(4)]],\n"
"    device const float *fy            [[buffer(5)]],\n"
"    device const float *fz            [[buffer(6)]],\n"
"    device const uchar *wall_mask     [[buffer(7)]],\n"
"    device const float *geom_1d       [[buffer(8)]],\n"
"    device float *u_dot_del_hs        [[buffer(9)]],\n"
"    constant TransParams &p           [[buffer(10)]],\n"
"    uint3 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uchar wm = wall_mask[gi];\n"
"    if ((wm & 64u) != 0u) { u_dot_del_hs[gi] = 0.0f; return; }\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    float hs0 = rho_hs_pad[(I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p];\n"
"    uint sK_u = p.nx_u * p.ny_g;\n"
"    uint sK_v = p.nx_g * p.ny_v;\n"
"    float du_p = ((wm &  1u) == 0u) ? (fx[gi]        - hs0) * u_vel[(I + 1u) + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float du_m = ((wm &  2u) == 0u) ? (fx[gi - 1u]   - hs0) * u_vel[ I       + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float dv_p = ((wm &  4u) == 0u) ? (fy[gi]        - hs0) * v_vel[I + (J + 1u) * p.nx_g + K * sK_v] : 0.0f;\n"
"    float dv_m = ((wm &  8u) == 0u) ? (fy[gi - sJ_g] - hs0) * v_vel[I +  J       * p.nx_g + K * sK_v] : 0.0f;\n"
"    float dw_p = ((wm & 16u) == 0u) ? (fz[gi]        - hs0) * w_vel[I + J * p.nx_g + (K + 1u) * sK_g] : 0.0f;\n"
"    float dw_m = ((wm & 32u) == 0u) ? (fz[gi - sK_g] - hs0) * w_vel[I + J * p.nx_g +  K       * sK_g] : 0.0f;\n"
"    float rx = geom_1d[I];\n"
"    float ry = geom_1d[p.nx_g + J];\n"
"    float rz = geom_1d[p.nx_g + p.ny_g + K];\n"
"    u_dot_del_hs[gi] = fma(du_p - du_m, rx, fma(dv_p - dv_m, ry, (dw_p - dw_m) * rz));\n"
"}\n"
"\n"
"// Fused interior species advection divergence contribution to DP across ALL tracked species!\n"
"// Eliminates 12x 3D FX/FY/FZ readbacks AND N_TRACKED_SPECIES CPU passes in SPECIES_ADVECTION_PART_2.\n"
"kernel void divg_species_adv_dp(\n"
"    device const float *u_vel         [[buffer(0)]],\n"
"    device const float *v_vel         [[buffer(1)]],\n"
"    device const float *w_vel         [[buffer(2)]],\n"
"    device const float *rho           [[buffer(3)]],\n"
"    device const float *tmp           [[buffer(4)]],\n"
"    device const float *zz            [[buffer(5)]],\n"
"    device const float *rhg           [[buffer(6)]],\n"
"    device const float *fx            [[buffer(7)]],\n"
"    device const float *fy            [[buffer(8)]],\n"
"    device const float *fz            [[buffer(9)]],\n"
"    device const uchar *wall_mask     [[buffer(10)]],\n"
"    device const float *geom_1d       [[buffer(11)]],\n"
"    device const float *hsens_tab     [[buffer(12)]],\n"
"    device const float *mwr_z         [[buffer(13)]],\n"
"    device float *dp_spec_adv         [[buffer(14)]],\n"
"    constant TransParams &p           [[buffer(15)]],\n"
"    uint3 gid                         [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uchar wm = wall_mask[gi];\n"
"    if ((wm & 64u) != 0u) { dp_spec_adv[gi] = 0.0f; return; }\n"
"\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"    float r = rho[pi];\n"
"    float T = tmp[pi];\n"
"    float rhg_v = rhg[gi];\n"
"    int it_fl = clamp((int)T, 0, (int)p.i_max_temp - 1);\n"
"    float frac = T - (float)it_fl;\n"
"\n"
"    float rmw_sum = 0.0f;\n"
"    for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"        rmw_sum = fma(zz[m * n_pad + pi], mwr_z[m], rmw_sum);\n"
"    }\n"
"    float inv_rmw = (rmw_sum > 1.0e-12f) ? (1.0f / rmw_sum) : 0.0f;\n"
"\n"
"    uint sK_u = p.nx_u * p.ny_g;\n"
"    uint sK_v = p.nx_g * p.ny_v;\n"
"    float u_p = ((wm &  1u) == 0u) ? u_vel[(I + 1u) + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float u_m = ((wm &  2u) == 0u) ? u_vel[ I       + J * p.nx_u + K * sK_u] : 0.0f;\n"
"    float v_p = ((wm &  4u) == 0u) ? v_vel[I + (J + 1u) * p.nx_g + K * sK_v] : 0.0f;\n"
"    float v_m = ((wm &  8u) == 0u) ? v_vel[I +  J       * p.nx_g + K * sK_v] : 0.0f;\n"
"    float w_p = ((wm & 16u) == 0u) ? w_vel[I + J * p.nx_g + (K + 1u) * sK_g] : 0.0f;\n"
"    float w_m = ((wm & 32u) == 0u) ? w_vel[I + J * p.nx_g +  K       * sK_g] : 0.0f;\n"
"    float rx = geom_1d[I];\n"
"    float ry = geom_1d[p.nx_g + J];\n"
"    float rz = geom_1d[p.nx_g + p.ny_g + K];\n"
"\n"
"    float dp_acc = 0.0f;\n"
"    for (uint n = 0u; n < p.n_tracked_species; ++n) {\n"
"        float rz0 = r * zz[n * n_pad + pi];\n"
"        uint fn = n * n_reg + gi;\n"
"        float du_p = (fx[fn]        - rz0) * u_p;\n"
"        float du_m = (fx[fn - 1u]   - rz0) * u_m;\n"
"        float dv_p = (fy[fn]        - rz0) * v_p;\n"
"        float dv_m = (fy[fn - sJ_g] - rz0) * v_m;\n"
"        float dw_p = (fz[fn]        - rz0) * w_p;\n"
"        float dw_m = (fz[fn - sK_g] - rz0) * w_m;\n"
"        float u_dot_del = fma(du_p - du_m, rx, fma(dv_p - dv_m, ry, (dw_p - dw_m) * rz));\n"
"        uint hoff = n * p.tab_stride + (uint)it_fl;\n"
"        float h0 = hsens_tab[hoff];\n"
"        float hs_n = fma(frac, hsens_tab[hoff + 1u] - h0, h0);\n"
"        float coeff = fma(-hs_n, rhg_v, mwr_z[n] * inv_rmw);\n"
"        dp_acc = fma(coeff, -u_dot_del, dp_acc);\n"
"    }\n"
"    dp_spec_adv[gi] = dp_acc / r;\n"
"}\n"
"\n"
"// Phase 4B: Fused interior DEL_RHO_D_DEL_Z + DIV_DIFF_HEAT_FLUX + DELKDELT - U_DOT_DEL_RHO_H_S\n"
"kernel void divg_fused_interior_div(\n"
"    device const float *tmp             [[buffer(0)]],\n"
"    device const float *rd_dzdx         [[buffer(1)]],\n"
"    device const float *rd_dzdy         [[buffer(2)]],\n"
"    device const float *rd_dzdz         [[buffer(3)]],\n"
"    device const float *kdtdx           [[buffer(4)]],\n"
"    device const float *kdtdy           [[buffer(5)]],\n"
"    device const float *kdtdz           [[buffer(6)]],\n"
"    device const float *u_dot_del_hs    [[buffer(7)]],\n"
"    device const uchar *divg_zero_mask  [[buffer(8)]],\n"
"    device const float *geom_1d         [[buffer(9)]],\n"
"    device const float *hsens_tab       [[buffer(10)]],\n"
"    device float *del_rho_d_del_z       [[buffer(11)]],\n"
"    device float *dp_heat_comb          [[buffer(12)]],\n"
"    constant TransParams &p             [[buffer(13)]],\n"
"    uint3 gid                           [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint n_reg = sK_g * p.nz_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uchar zm = divg_zero_mask[gi];\n"
"\n"
"    float rx = geom_1d[I];\n"
"    float ry = geom_1d[p.nx_g + J];\n"
"    float rz = geom_1d[p.nx_g + p.ny_g + K];\n"
"\n"
"    float kxp = ((zm &  1u) == 0u) ? kdtdx[gi]        : 0.0f;\n"
"    float kxm = ((zm &  2u) == 0u) ? kdtdx[gi - 1u]   : 0.0f;\n"
"    float kyp = ((zm &  4u) == 0u) ? kdtdy[gi]        : 0.0f;\n"
"    float kym = ((zm &  8u) == 0u) ? kdtdy[gi - sJ_g] : 0.0f;\n"
"    float kzp = ((zm & 16u) == 0u) ? kdtdz[gi]        : 0.0f;\n"
"    float kzm = ((zm & 32u) == 0u) ? kdtdz[gi - sK_g] : 0.0f;\n"
"    float dp_comb = fma(kxp - kxm, rx, fma(kyp - kym, ry, (kzp - kzm) * rz));\n"
"\n"
"    if (p.n_total_scalars > 1u) {\n"
"        uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"        uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"        float t0  = tmp[pi];\n"
"        float txp = 0.5f * (tmp[pi + 1u]   + t0);\n"
"        float txm = 0.5f * (tmp[pi - 1u]   + t0);\n"
"        float typ = 0.5f * (tmp[pi + sJ_p] + t0);\n"
"        float tym = 0.5f * (tmp[pi - sJ_p] + t0);\n"
"        float tzp = 0.5f * (tmp[pi + sK_p] + t0);\n"
"        float tzm = 0.5f * (tmp[pi - sK_p] + t0);\n"
"\n"
"        int imax_m1 = (int)p.i_max_temp - 1;\n"
"        int itxp = clamp((int)txp, 0, imax_m1); float frxp = txp - (float)itxp;\n"
"        int itxm = clamp((int)txm, 0, imax_m1); float frxm = txm - (float)itxm;\n"
"        int ityp = clamp((int)typ, 0, imax_m1); float fryp = typ - (float)ityp;\n"
"        int itym = clamp((int)tym, 0, imax_m1); float frym = tym - (float)itym;\n"
"        int itzp = clamp((int)tzp, 0, imax_m1); float frzp = tzp - (float)itzp;\n"
"        int itzm = clamp((int)tzm, 0, imax_m1); float frzm = tzm - (float)itzm;\n"
"\n"
"        for (uint n = 0u; n < p.n_total_scalars; ++n) {\n"
"            uint gb = n * n_reg + gi;\n"
"            uint tbase = n * p.tab_stride;\n"
"            float fxp = ((zm &  1u) == 0u) ? rd_dzdx[gb]        : 0.0f;\n"
"            float fxm = ((zm &  2u) == 0u) ? rd_dzdx[gb - 1u]   : 0.0f;\n"
"            float fyp = ((zm &  4u) == 0u) ? rd_dzdy[gb]        : 0.0f;\n"
"            float fym = ((zm &  8u) == 0u) ? rd_dzdy[gb - sJ_g] : 0.0f;\n"
"            float fzp = ((zm & 16u) == 0u) ? rd_dzdz[gb]        : 0.0f;\n"
"            float fzm = ((zm & 32u) == 0u) ? rd_dzdz[gb - sK_g] : 0.0f;\n"
"            del_rho_d_del_z[gb] = fma(fxp - fxm, rx, fma(fyp - fym, ry, (fzp - fzm) * rz));\n"
"\n"
"            float h0;\n"
"            float hxp = 0.0f, hxm = 0.0f, hyp = 0.0f, hym = 0.0f, hzp = 0.0f, hzm = 0.0f;\n"
"            if ((zm &  1u) == 0u) { h0 = hsens_tab[tbase + (uint)itxp]; hxp = fxp * fma(frxp, hsens_tab[tbase + (uint)itxp + 1u] - h0, h0); }\n"
"            if ((zm &  2u) == 0u) { h0 = hsens_tab[tbase + (uint)itxm]; hxm = fxm * fma(frxm, hsens_tab[tbase + (uint)itxm + 1u] - h0, h0); }\n"
"            if ((zm &  4u) == 0u) { h0 = hsens_tab[tbase + (uint)ityp]; hyp = fyp * fma(fryp, hsens_tab[tbase + (uint)ityp + 1u] - h0, h0); }\n"
"            if ((zm &  8u) == 0u) { h0 = hsens_tab[tbase + (uint)itym]; hym = fym * fma(frym, hsens_tab[tbase + (uint)itym + 1u] - h0, h0); }\n"
"            if ((zm & 16u) == 0u) { h0 = hsens_tab[tbase + (uint)itzp]; hzp = fzp * fma(frzp, hsens_tab[tbase + (uint)itzp + 1u] - h0, h0); }\n"
"            if ((zm & 32u) == 0u) { h0 = hsens_tab[tbase + (uint)itzm]; hzm = fzm * fma(frzm, hsens_tab[tbase + (uint)itzm + 1u] - h0, h0); }\n"
"            dp_comb += fma(hxp - hxm, rx, fma(hyp - hym, ry, (hzp - hzm) * rz));\n"
"        }\n"
"    }\n"
"    if (p.compute_enthalpy != 0u) {\n"
"        dp_comb -= u_dot_del_hs[gi];\n"
"    }\n"
"    dp_heat_comb[gi] = dp_comb;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 4. Fused 3D VELO Deardorff Viscosity + Separable float4 TEST_FILTER\n"
"// =========================================================================\n"
"kernel void velo_mudns_and_uc(\n"
"    device const float *u_vel       [[buffer(0)]],\n"
"    device const float *v_vel       [[buffer(1)]],\n"
"    device const float *w_vel       [[buffer(2)]],\n"
"    device const float *tmp         [[buffer(3)]],\n"
"    device const float *zz          [[buffer(4)]],\n"
"    device const int *cell_index    [[buffer(5)]],\n"
"    device const uchar *cell_solid  [[buffer(6)]],\n"
"    device const float *mursqmw_tab [[buffer(7)]],\n"
"    device const float *rsq_mw      [[buffer(8)]],\n"
"    device float *mu_dns            [[buffer(9)]],\n"
"    device float4 *uc0              [[buffer(10)]],\n"
"    constant TransParams &p         [[buffer(11)]],\n"
"    uint3 gid                       [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I >= p.nx_g || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    if (I == 0u || I > p.ibar || J == 0u || J > p.jbar || K == 0u || K > p.kbar) {\n"
"        uc0[gi] = float4(0.0f);\n"
"        return;\n"
"    }\n"
"    uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"    uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"    uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"    uc0[gi] = float4(\n"
"        0.5f * (u_vel[ui] + u_vel[ui - 1u]),\n"
"        0.5f * (v_vel[vi] + v_vel[vi - p.nx_g]),\n"
"        0.5f * (w_vel[wi] + w_vel[wi - sK_g]),\n"
"        0.0f);\n"
"\n"
"    int ic = cell_index[gi];\n"
"    if (ic > 0 && cell_solid[ic] != 0) return;\n"
"    uint n_pad = p.nx_p * p.ny_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"    int it_ni = clamp((int)rint(tmp[pi]), 0, (int)p.i_max_temp);\n"
"    float num = 0.0f, den = 0.0f;\n"
"    for (uint m = 0u; m < p.n_tracked_species; ++m) {\n"
"        float z = zz[m * n_pad + pi];\n"
"        num = fma(mursqmw_tab[m * p.tab_stride + (uint)it_ni], z, num);\n"
"        den = fma(rsq_mw[m], z, den);\n"
"    }\n"
"    mu_dns[gi] = (den > 1.0e-12f) ? (num / den) : 0.0f;\n"
"}\n"
"\n"
"kernel void velo_uc_ext_bc(\n"
"    device float4 *uc0           [[buffer(0)]],\n"
"    device const uint *ext_bc    [[buffer(1)]], // 3 uints: btype(0=skip,1=copy,2=interp), ghost_gi, gas_gi\n"
"    device const float4 *ext_uvw [[buffer(2)]],\n"
"    constant TransParams &p      [[buffer(3)]],\n"
"    uint iw                      [[thread_position_in_grid]])\n"
"{\n"
"    if (iw >= p.n_ext_walls) return;\n"
"    uint btype = ext_bc[iw * 3u + 0u];\n"
"    if (btype == 1u) {\n"
"        uc0[ext_bc[iw * 3u + 1u]] = uc0[ext_bc[iw * 3u + 2u]];\n"
"    } else if (btype == 2u) {\n"
"        uc0[ext_bc[iw * 3u + 1u]] = ext_uvw[iw];\n"
"    }\n"
"}\n"
"\n"
"kernel void velo_uc_fill_edges(\n"
"    device float4 *a        [[buffer(0)]],\n"
"    constant TransParams &p [[buffer(1)]],\n"
"    uint tid                [[thread_position_in_grid]])\n"
"{\n"
"    uint sJ = p.nx_g, sK = p.nx_g * p.ny_g;\n"
"    uint ibp1 = p.ibar + 1u, jbp1 = p.jbar + 1u, kbp1 = p.kbar + 1u;\n"
"    uint idx1 = tid + 1u;\n"
"    // x edges\n"
"    if (idx1 <= p.ibar) {\n"
"        a[idx1 + 0u   * sJ + 0u   * sK] = a[idx1 + 1u         * sJ + 0u         * sK] + a[idx1 + 0u   * sJ + 1u         * sK] - a[idx1 + 1u         * sJ + 1u         * sK];\n"
"        a[idx1 + 0u   * sJ + kbp1 * sK] = a[idx1 + 1u         * sJ + kbp1       * sK] + a[idx1 + 0u   * sJ + (kbp1-1u)  * sK] - a[idx1 + 1u         * sJ + (kbp1-1u)  * sK];\n"
"        a[idx1 + jbp1 * sJ + 0u   * sK] = a[idx1 + (jbp1-1u)  * sJ + 0u         * sK] + a[idx1 + jbp1 * sJ + 1u         * sK] - a[idx1 + (jbp1-1u)  * sJ + 1u         * sK];\n"
"        a[idx1 + jbp1 * sJ + kbp1 * sK] = a[idx1 + (jbp1-1u)  * sJ + kbp1       * sK] + a[idx1 + jbp1 * sJ + (kbp1-1u)  * sK] - a[idx1 + (jbp1-1u)  * sJ + (kbp1-1u)  * sK];\n"
"    }\n"
"    // y edges\n"
"    if (idx1 <= p.jbar) {\n"
"        a[0u   + idx1 * sJ + 0u   * sK] = a[1u         + idx1 * sJ + 0u         * sK] + a[0u   + idx1 * sJ + 1u         * sK] - a[1u         + idx1 * sJ + 1u         * sK];\n"
"        a[0u   + idx1 * sJ + kbp1 * sK] = a[1u         + idx1 * sJ + kbp1       * sK] + a[0u   + idx1 * sJ + (kbp1-1u)  * sK] - a[1u         + idx1 * sJ + (kbp1-1u)  * sK];\n"
"        a[ibp1 + idx1 * sJ + 0u   * sK] = a[(ibp1-1u)  + idx1 * sJ + 0u         * sK] + a[ibp1 + idx1 * sJ + 1u         * sK] - a[(ibp1-1u)  + idx1 * sJ + 1u         * sK];\n"
"        a[ibp1 + idx1 * sJ + kbp1 * sK] = a[(ibp1-1u)  + idx1 * sJ + kbp1       * sK] + a[ibp1 + idx1 * sJ + (kbp1-1u)  * sK] - a[(ibp1-1u)  + idx1 * sJ + (kbp1-1u)  * sK];\n"
"    }\n"
"    // z edges\n"
"    if (idx1 <= p.kbar) {\n"
"        a[0u   + 0u   * sJ + idx1 * sK] = a[1u         + 0u   * sJ + idx1 * sK] + a[0u   + 1u        * sJ + idx1 * sK] - a[1u         + 1u        * sJ + idx1 * sK];\n"
"        a[0u   + jbp1 * sJ + idx1 * sK] = a[1u         + jbp1 * sJ + idx1 * sK] + a[0u   + (jbp1-1u) * sJ + idx1 * sK] - a[1u         + (jbp1-1u) * sJ + idx1 * sK];\n"
"        a[ibp1 + 0u   * sJ + idx1 * sK] = a[(ibp1-1u)  + 0u   * sJ + idx1 * sK] + a[ibp1 + 1u        * sJ + idx1 * sK] - a[(ibp1-1u)  + 1u        * sJ + idx1 * sK];\n"
"        a[ibp1 + jbp1 * sJ + idx1 * sK] = a[(ibp1-1u)  + jbp1 * sJ + idx1 * sK] + a[ibp1 + (jbp1-1u) * sJ + idx1 * sK] - a[(ibp1-1u)  + (jbp1-1u) * sJ + idx1 * sK];\n"
"    }\n"
"    // 8 corners (exact parity with turb.f90 FILL_EDGES for all ibar,jbar,kbar >= 1)\n"
"    if (tid == 0u) {\n"
"        a[0u   + 0u   * sJ + 0u   * sK] = 2.0f * a[1u        + 1u        * sJ + 1u        * sK] - a[2u        + 2u        * sJ + 2u        * sK];\n"
"        a[ibp1 + 0u   * sJ + 0u   * sK] = 2.0f * a[(ibp1-1u) + 1u        * sJ + 1u        * sK] - a[(ibp1-2u) + 2u        * sJ + 2u        * sK];\n"
"        a[0u   + jbp1 * sJ + 0u   * sK] = 2.0f * a[1u        + (jbp1-1u) * sJ + 1u        * sK] - a[2u        + (jbp1-2u) * sJ + 2u        * sK];\n"
"        a[0u   + 0u   * sJ + kbp1 * sK] = 2.0f * a[1u        + 1u        * sJ + (kbp1-1u) * sK] - a[2u        + 2u        * sJ + (kbp1-2u) * sK];\n"
"        a[ibp1 + jbp1 * sJ + 0u   * sK] = 2.0f * a[(ibp1-1u) + (jbp1-1u) * sJ + 1u        * sK] - a[(ibp1-2u) + (jbp1-2u) * sJ + 2u        * sK];\n"
"        a[ibp1 + 0u   * sJ + kbp1 * sK] = 2.0f * a[(ibp1-1u) + 1u        * sJ + (kbp1-1u) * sK] - a[(ibp1-2u) + 2u        * sJ + (kbp1-2u) * sK];\n"
"        a[0u   + jbp1 * sJ + kbp1 * sK] = 2.0f * a[1u        + (jbp1-1u) * sJ + (kbp1-1u) * sK] - a[2u        + (jbp1-2u) * sJ + (kbp1-2u) * sK];\n"
"        a[ibp1 + jbp1 * sJ + kbp1 * sK] = 2.0f * a[(ibp1-1u) + (jbp1-1u) * sJ + (kbp1-1u) * sK] - a[(ibp1-2u) + (jbp1-2u) * sJ + (kbp1-2u) * sK];\n"
"    }\n"
"}\n"
"\n"
"kernel void velo_tf_x(\n"
"    device const float4 *src [[buffer(0)]],\n"
"    device float4 *dst       [[buffer(1)]],\n"
"    constant TransParams &p  [[buffer(2)]],\n"
"    uint3 gid                [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J >= p.ny_g || K >= p.nz_g) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    dst[gi] = fma(p.tf_w0, src[gi - 1u] + src[gi + 1u], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void velo_tf_y(\n"
"    device const float4 *src [[buffer(0)]],\n"
"    device float4 *dst       [[buffer(1)]],\n"
"    constant TransParams &p  [[buffer(2)]],\n"
"    uint3 gid                [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K >= p.nz_g) return;\n"
"    uint sJ = p.nx_g;\n"
"    uint gi = I + J * sJ + K * (sJ * p.ny_g);\n"
"    dst[gi] = fma(p.tf_w0, src[gi - sJ] + src[gi + sJ], p.tf_w1 * src[gi]);\n"
"}\n"
"\n"
"kernel void velo_tf_z_deardorff(\n"
"    device const float4 *uc0       [[buffer(0)]],\n"
"    device const float4 *uc2       [[buffer(1)]],\n"
"    device const float *rho        [[buffer(2)]],\n"
"    device const float *mu_dns     [[buffer(3)]],\n"
"    device const float *les_delta  [[buffer(4)]],\n"
"    device float *mu_out           [[buffer(5)]],\n"
"    constant TransParams &p        [[buffer(6)]],\n"
"    uint3 gid                      [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sK = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * p.nx_g + K * sK;\n"
"    float4 uhat = fma(p.tf_w0, uc2[gi - sK] + uc2[gi + sK], p.tf_w1 * uc2[gi]);\n"
"    float3 diff = uc0[gi].xyz - uhat.xyz;\n"
"    float ksgs  = 0.5f * dot(diff, diff);\n"
"    uint pi = (I + 1u) + (J + 1u) * p.nx_p + (K + 1u) * (p.nx_p * p.ny_p);\n"
"    mu_out[gi] = mu_dns[gi] + rho[pi] * p.c_deardorff * les_delta[gi] * sqrt(ksgs);\n"
"}\n"
"\n"
"// =========================================================================\n"
"// 5. Fused 3D VELO Vorticity, Stress Tensor & Momentum Flux (FVX, FVY, FVZ)\n"
"// =========================================================================\n"
"kernel void velo_vort_stress(\n"
"    device const float *u_vel [[buffer(0)]],\n"
"    device const float *v_vel [[buffer(1)]],\n"
"    device const float *w_vel [[buffer(2)]],\n"
"    device const float *mu    [[buffer(3)]],\n"
"    device const float *rdxn  [[buffer(4)]],\n"
"    device const float *rdyn  [[buffer(5)]],\n"
"    device const float *rdzn  [[buffer(6)]],\n"
"    device float *omx         [[buffer(7)]],\n"
"    device float *omy         [[buffer(8)]],\n"
"    device float *omz         [[buffer(9)]],\n"
"    device float *txy         [[buffer(10)]],\n"
"    device float *txz         [[buffer(11)]],\n"
"    device float *tyz         [[buffer(12)]],\n"
"    constant TransParams &p   [[buffer(13)]],\n"
"    uint3 gid                 [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"\n"
"    uint ui = (I + 1u) + J * p.nx_u + K * (p.nx_u * p.ny_g);\n"
"    uint vi = I + (J + 1u) * p.nx_g + K * (p.nx_g * p.ny_v);\n"
"    uint wi = I + J * p.nx_g + (K + 1u) * sK_g;\n"
"\n"
"    float rxn = rdxn[I], ryn = rdyn[J], rzn = rdzn[K];\n"
"    float u0 = u_vel[ui], v0 = v_vel[vi], w0 = w_vel[wi];\n"
"    float dudy = ryn * (u_vel[ui + p.nx_u] - u0);\n"
"    float dvdx = rxn * (v_vel[vi + 1u]     - v0);\n"
"    float dudz = rzn * (u_vel[ui + p.nx_u * p.ny_g] - u0);\n"
"    float dwdx = rxn * (w_vel[wi + 1u]     - w0);\n"
"    float dvdz = rzn * (v_vel[vi + p.nx_g * p.ny_v] - v0);\n"
"    float dwdy = ryn * (w_vel[wi + p.nx_g] - w0);\n"
"\n"
"    omx[gi] = dwdy - dvdz;\n"
"    omy[gi] = dudz - dwdx;\n"
"    omz[gi] = dvdx - dudy;\n"
"\n"
"    float m000 = mu[gi];\n"
"    float m100 = mu[gi + 1u];\n"
"    float m010 = mu[gi + sJ_g];\n"
"    float m001 = mu[gi + sK_g];\n"
"    float m110 = mu[gi + 1u + sJ_g];\n"
"    float m101 = mu[gi + 1u + sK_g];\n"
"    float m011 = mu[gi + sJ_g + sK_g];\n"
"    float mux = 0.25f * (m010 + m000 + m001 + m011);\n"
"    float muy = 0.25f * (m100 + m000 + m001 + m101);\n"
"    float muz = 0.25f * (m100 + m000 + m010 + m110);\n"
"\n"
"    txy[gi] = muz * (dvdx + dudy);\n"
"    txz[gi] = muy * (dudz + dwdx);\n"
"    tyz[gi] = mux * (dvdz + dwdy);\n"
"}\n"
"\n"
"kernel void velo_flux_xyz(\n"
"    device const float *u_vel        [[buffer(0)]],\n"
"    device const float *v_vel        [[buffer(1)]],\n"
"    device const float *w_vel        [[buffer(2)]],\n"
"    device const float *rho          [[buffer(3)]],\n"
"    device const float *mu           [[buffer(4)]],\n"
"    device const float *dp           [[buffer(5)]],\n"
"    device const float *omx          [[buffer(6)]],\n"
"    device const float *omy          [[buffer(7)]],\n"
"    device const float *omz          [[buffer(8)]],\n"
"    device const float *txy          [[buffer(9)]],\n"
"    device const float *txz          [[buffer(10)]],\n"
"    device const float *tyz          [[buffer(11)]],\n"
"    device const int *cell_index     [[buffer(12)]],\n"
"    device const int *cell_edge_idx  [[buffer(13)]], // 12 ints per cell_ic\n"
"    device const float4 *edge_omega  [[buffer(14)]], // (-2, -1, +1, +2) -> (x, y, z, w)\n"
"    device const float4 *edge_tau    [[buffer(15)]],\n"
"    device const float *geom_1d      [[buffer(16)]], // packed: rdx,rdy,rdz,rdxn,rdyn,rdzn,rho0,gx,gy,gz\n"
"    device float *fvx                [[buffer(17)]],\n"
"    device float *fvy                [[buffer(18)]],\n"
"    device float *fvz                [[buffer(19)]],\n"
"    constant TransParams &p          [[buffer(20)]],\n"
"    uint3 gid                        [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x, J = gid.y, K = gid.z;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"\n"
"    uint off_rdy  = p.nx_g;\n"
"    uint off_rdz  = off_rdy  + p.ny_g;\n"
"    uint off_rdxn = off_rdz  + p.nz_g;\n"
"    uint off_rdyn = off_rdxn + (p.ibar + 1u);\n"
"    uint off_rdzn = off_rdyn + (p.jbar + 1u);\n"
"    uint off_rho0 = off_rdzn + (p.kbar + 1u);\n"
"    uint off_gx   = off_rho0 + p.nz_g;\n"
"    uint off_gy   = off_gx   + (p.ibar + 1u);\n"
"    uint off_gz   = off_gy   + (p.ibar + 1u);\n"
"\n"
"    float rdx_i  = geom_1d[I];\n"
"    float rdy_j  = geom_1d[off_rdy  + J];\n"
"    float rdz_k  = geom_1d[off_rdz  + K];\n"
"    float rdxn_i = geom_1d[off_rdxn + I];\n"
"    float rdyn_j = geom_1d[off_rdyn + J];\n"
"    float rdzn_k = geom_1d[off_rdzn + K];\n"
"    float rho0_k = geom_1d[off_rho0 + K];\n"
"    float gx_i   = geom_1d[off_gx   + I];\n"
"    float gy_i   = geom_1d[off_gy   + I];\n"
"    float gz_i   = geom_1d[off_gz   + I];\n"
"\n"
"    uint sJ_u = p.nx_u, sK_u = p.nx_u * p.ny_g;\n"
"    uint sJ_v = p.nx_g, sK_v = p.nx_g * p.ny_v;\n"
"    uint ui = (I + 1u) + J * sJ_u + K * sK_u;\n"
"    uint vi = I + (J + 1u) * sJ_v + K * sK_v;\n"
"    uint wi = I + J * sJ_g + (K + 1u) * sK_g;\n"
"\n"
"    int ic = cell_index[gi];\n"
"    uint ic_off = (ic > 0) ? ((uint)ic * 12u) : 0u;\n"
"    float r000 = rho[pi];\n"
"    float m000 = mu[gi];\n"
"    float d000 = dp[gi];\n"
"\n"
"    // 1. FVX (I=0..IBAR, J=1..JBAR, K=1..KBAR)\n"
"    if (J >= 1u && K >= 1u) {\n"
"        float wp = w_vel[wi]        + w_vel[wi + 1u];\n"
"        float wm = w_vel[wi - sK_g] + w_vel[wi - sK_g + 1u];\n"
"        float vp = v_vel[vi]        + v_vel[vi + 1u];\n"
"        float vm = v_vel[vi - sJ_v] + v_vel[vi - sJ_v + 1u];\n"
"        float omyp = omy[gi],        omym = omy[gi - sK_g];\n"
"        float omzp = omz[gi],        omzm = omz[gi - sJ_g];\n"
"        float txzp = txz[gi],        txzm = txz[gi - sK_g];\n"
"        float txyp = txy[gi],        txym = txy[gi - sJ_g];\n"
"        if (ic > 0) {\n"
"            int ieyp = cell_edge_idx[ic_off + 7u];\n"
"            int ieym = cell_edge_idx[ic_off + 5u];\n"
"            int iezp = cell_edge_idx[ic_off + 11u];\n"
"            int iezm = cell_edge_idx[ic_off + 9u];\n"
"            if (ieyp > 0 && edge_omega[ieyp].y > -1.0e5f) { omyp = edge_omega[ieyp].y; txzp = edge_tau[ieyp].y; }\n"
"            if (ieym > 0 && edge_omega[ieym].z > -1.0e5f) { omym = edge_omega[ieym].z; txzm = edge_tau[ieym].z; }\n"
"            if (iezp > 0 && edge_omega[iezp].x > -1.0e5f) { omzp = edge_omega[iezp].x; txyp = edge_tau[iezp].x; }\n"
"            if (iezm > 0 && edge_omega[iezm].w > -1.0e5f) { omzm = edge_omega[iezm].w; txym = edge_tau[iezm].w; }\n"
"        }\n"
"        float womy = fma(wp, omyp, wm * omym);\n"
"        float vomz = fma(vp, omzp, vm * omzm);\n"
"        float rrho = 2.0f / (r000 + rho[pi + 1u]);\n"
"        float dvdy_p = (v_vel[vi + 1u] - v_vel[vi + 1u - sJ_v]) * rdy_j;\n"
"        float dwdz_p = (w_vel[wi + 1u] - w_vel[wi + 1u - sK_g]) * rdz_k;\n"
"        float txxp = mu[gi + 1u] * (p.foth * dp[gi + 1u] - 2.0f * (dvdy_p + dwdz_p));\n"
"        float dvdy_m = (v_vel[vi] - v_vel[vi - sJ_v]) * rdy_j;\n"
"        float dwdz_m = (w_vel[wi] - w_vel[wi - sK_g]) * rdz_k;\n"
"        float txxm = m000 * (p.foth * d000 - 2.0f * (dvdy_m + dwdz_m));\n"
"        float vtrm = rdxn_i * (txxp - txxm) + rdy_j * (txyp - txym) + rdz_k * (txzp - txzm);\n"
"        fvx[gi] = 0.25f * (womy - vomz) - gx_i + rrho * (gx_i * rho0_k - vtrm);\n"
"    }\n"
"\n"
"    // 2. FVY (I=1..IBAR, J=0..JBAR, K=1..KBAR)\n"
"    if (I >= 1u && K >= 1u) {\n"
"        float up = u_vel[ui]        + u_vel[ui + sJ_u];\n"
"        float um = u_vel[ui - 1u]   + u_vel[ui - 1u + sJ_u];\n"
"        float wp = w_vel[wi]        + w_vel[wi + sJ_g];\n"
"        float wm = w_vel[wi - sK_g] + w_vel[wi - sK_g + sJ_g];\n"
"        float omxp = omx[gi],        omxm = omx[gi - sK_g];\n"
"        float omzp = omz[gi],        omzm = omz[gi - 1u];\n"
"        float tyzp = tyz[gi],        tyzm = tyz[gi - sK_g];\n"
"        float txyp = txy[gi],        txym = txy[gi - 1u];\n"
"        if (ic > 0) {\n"
"            int iexp = cell_edge_idx[ic_off + 3u];\n"
"            int iexm = cell_edge_idx[ic_off + 1u];\n"
"            int iezp = cell_edge_idx[ic_off + 11u];\n"
"            int iezm = cell_edge_idx[ic_off + 10u];\n"
"            if (iexp > 0 && edge_omega[iexp].x > -1.0e5f) { omxp = edge_omega[iexp].x; tyzp = edge_tau[iexp].x; }\n"
"            if (iexm > 0 && edge_omega[iexm].w > -1.0e5f) { omxm = edge_omega[iexm].w; tyzm = edge_tau[iexm].w; }\n"
"            if (iezp > 0 && edge_omega[iezp].y > -1.0e5f) { omzp = edge_omega[iezp].y; txyp = edge_tau[iezp].y; }\n"
"            if (iezm > 0 && edge_omega[iezm].z > -1.0e5f) { omzm = edge_omega[iezm].z; txym = edge_tau[iezm].z; }\n"
"        }\n"
"        float womx = fma(wp, omxp, wm * omxm);\n"
"        float uomz = fma(up, omzp, um * omzm);\n"
"        float rrho = 2.0f / (r000 + rho[pi + sJ_p]);\n"
"        float dudx_p = (u_vel[ui + sJ_u] - u_vel[ui + sJ_u - 1u]) * rdx_i;\n"
"        float dwdz_p = (w_vel[wi + sJ_g] - w_vel[wi + sJ_g - sK_g]) * rdz_k;\n"
"        float tyyp = mu[gi + sJ_g] * (p.foth * dp[gi + sJ_g] - 2.0f * (dudx_p + dwdz_p));\n"
"        float dudx_m = (u_vel[ui] - u_vel[ui - 1u]) * rdx_i;\n"
"        float dwdz_m = (w_vel[wi] - w_vel[wi - sK_g]) * rdz_k;\n"
"        float tyym = m000 * (p.foth * d000 - 2.0f * (dudx_m + dwdz_m));\n"
"        float vtrm = rdx_i * (txyp - txym) + rdyn_j * (tyyp - tyym) + rdz_k * (tyzp - tyzm);\n"
"        fvy[gi] = 0.25f * (uomz - womx) - gy_i + rrho * (gy_i * rho0_k - vtrm);\n"
"    }\n"
"\n"
"    // 3. FVZ (I=1..IBAR, J=1..JBAR, K=0..KBAR)\n"
"    if (I >= 1u && J >= 1u) {\n"
"        float up = u_vel[ui]        + u_vel[ui + sK_u];\n"
"        float um = u_vel[ui - 1u]   + u_vel[ui - 1u + sK_u];\n"
"        float vp = v_vel[vi]        + v_vel[vi + sK_v];\n"
"        float vm = v_vel[vi - sJ_v] + v_vel[vi - sJ_v + sK_v];\n"
"        float omyp = omy[gi],        omym = omy[gi - 1u];\n"
"        float omxp = omx[gi],        omxm = omx[gi - sJ_g];\n"
"        float txzp = txz[gi],        txzm = txz[gi - 1u];\n"
"        float tyzp = tyz[gi],        tyzm = tyz[gi - sJ_g];\n"
"        if (ic > 0) {\n"
"            int iexp = cell_edge_idx[ic_off + 3u];\n"
"            int iexm = cell_edge_idx[ic_off + 2u];\n"
"            int ieyp = cell_edge_idx[ic_off + 7u];\n"
"            int ieym = cell_edge_idx[ic_off + 6u];\n"
"            if (iexp > 0 && edge_omega[iexp].y > -1.0e5f) { omxp = edge_omega[iexp].y; tyzp = edge_tau[iexp].y; }\n"
"            if (iexm > 0 && edge_omega[iexm].z > -1.0e5f) { omxm = edge_omega[iexm].z; tyzm = edge_tau[iexm].z; }\n"
"            if (ieyp > 0 && edge_omega[ieyp].x > -1.0e5f) { omyp = edge_omega[ieyp].x; txzp = edge_tau[ieyp].x; }\n"
"            if (ieym > 0 && edge_omega[ieym].w > -1.0e5f) { omym = edge_omega[ieym].w; txzm = edge_tau[ieym].w; }\n"
"        }\n"
"        float uomy = fma(up, omyp, um * omym);\n"
"        float vomx = fma(vp, omxp, vm * omxm);\n"
"        float rrho = 2.0f / (r000 + rho[pi + sK_p]);\n"
"        float dudx_p = (u_vel[ui + sK_u] - u_vel[ui + sK_u - 1u]) * rdx_i;\n"
"        float dvdy_p = (v_vel[vi + sK_v] - v_vel[vi + sK_v - sJ_v]) * rdy_j;\n"
"        float tzzp = mu[gi + sK_g] * (p.foth * dp[gi + sK_g] - 2.0f * (dudx_p + dvdy_p));\n"
"        float dudx_m = (u_vel[ui] - u_vel[ui - 1u]) * rdx_i;\n"
"        float dvdy_m = (v_vel[vi] - v_vel[vi - sJ_v]) * rdy_j;\n"
"        float tzzm = m000 * (p.foth * d000 - 2.0f * (dudx_m + dvdy_m));\n"
"        float vtrm = rdx_i * (txzp - txzm) + rdy_j * (tyzp - tyzm) + rdzn_k * (tzzp - tzzm);\n"
"        float rho0_avg = 0.5f * (rho0_k + geom_1d[off_rho0 + K + 1u]);\n"
"        fvz[gi] = 0.25f * (vomx - uomy) - gz_i + rrho * (gz_i * rho0_avg - vtrm);\n"
"    }\n"
"}\n";

// Phase 3 MSL Kernels: Compacted Active-Cell Combustion (FIRE)
static NSString *const kFdsPhase3ShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"#define FIRE_MAX_REAC 8u\n"
"#define FIRE_MAX_SPEC 16u\n"
"\n"
"struct FireParams {\n"
"    uint ibar, jbar, kbar;\n"
"    uint nx_g, ny_g, nz_g;\n"
"    uint nx_p, ny_p, nz_p;\n"
"    uint n_tracked_species;\n"
"    uint n_reactions;\n"
"    uint max_priority;\n"
"    uint n_sub;\n"
"    uint i_max_temp;\n"
"    uint tab_stride;\n"
"    uint sim_mode;       // 0=DNS, 1=LES/other\n"
"    uint suppression;    // 0/1\n"
"    uint extinct_mod;    // 1=EXTINCT_1, 2=EXTINCT_2\n"
"    uint variable_cft;   // 0/1\n"
"    uint fuel_mask;\n"
"    uint air_mask;\n"
"    uint out_stride;     // 5 + n_tracked_species\n"
"    float dt;\n"
"    float dt_sub;\n"
"    float zeta_0;\n"
"    float fixed_mix_time;\n"
"    float tau_chem;\n"
"    float tau_flame;\n"
"    float turb_flame_speed;\n"
"    float c_deardorff;\n"
"    float grav;\n"
"    float zz_min_global;\n"
"    float dzz_clip;\n"
"    float chi_r_min;\n"
"    float chi_r_max;\n"
"    float free_burn_temp;\n"
"    float tmpa;\n"
"    float r1_cft;\n"
"    float r1_y_o2_min;\n"
"    float r1_chi_r_t;\n"
"    float reac_chi_r_t[FIRE_MAX_REAC];\n"
"};\n"
"\n"
"struct FireReacInfo {\n"
"    int   fuel_idx;\n"
"    int   air_idx;\n"
"    uint  priority;\n"
"    uint  n_smix_r;\n"
"    int   reactant_idx[FIRE_MAX_SPEC];\n"
"    float a_prime;\n"
"    float rho_exp;\n"
"    float hoc;\n"
"    float ait;\n"
"    float cft;\n"
"    float chi_r_t;\n"
"    float nu_mw[FIRE_MAX_SPEC];\n"
"};\n"
"\n"
"struct FireSpecInfo {\n"
"    float h_f[FIRE_MAX_SPEC];\n"
"    float rcon[FIRE_MAX_SPEC];\n"
"    float z2y_o2[FIRE_MAX_SPEC];\n"
"};\n"
"\n"
"inline void fire_realizable_mf(thread float *zz, uint ns) {\n"
"    uint nmax = 0u;\n"
"    float vmax = -1.0f;\n"
"    float sum_all = 0.0f;\n"
"    for (uint n = 0u; n < ns; ++n) {\n"
"        float v = clamp(zz[n], 0.0f, 1.0f);\n"
"        zz[n] = v;\n"
"        sum_all += v;\n"
"        if (v > vmax) { vmax = v; nmax = n; }\n"
"    }\n"
"    float sum_other = sum_all - zz[nmax];\n"
"    zz[nmax] = 1.0f - sum_other;\n"
"}\n"
"\n"
"inline float fire_get_enthalpy(\n"
"    thread const float *z_in, float T, uint ns, uint i_max_temp, uint tab_stride,\n"
"    device const float *cpbar_tab, device const float *cpz_tab)\n"
"{\n"
"    if (T >= (float)i_max_temp) {\n"
"        float s_bar = 0.0f, s_cp = 0.0f;\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            uint off = n * tab_stride + i_max_temp;\n"
"            s_bar = fma(cpbar_tab[off], z_in[n], s_bar);\n"
"            s_cp  = fma(cpz_tab[off],   z_in[n], s_cp);\n"
"        }\n"
"        return s_bar * (float)i_max_temp + s_cp * (T - (float)i_max_temp);\n"
"    } else {\n"
"        int it = max(0, (int)T);\n"
"        float dt = T - (float)it;\n"
"        float h0 = 0.0f, h1 = 0.0f;\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            uint off = n * tab_stride + (uint)it;\n"
"            h0 = fma(cpbar_tab[off],      z_in[n], h0);\n"
"            h1 = fma(cpbar_tab[off + 1u], z_in[n], h1);\n"
"        }\n"
"        return fma(dt, h1 - h0, h0) * T;\n"
"    }\n"
"}\n"
"\n"
"// Pass 1: Scan 3D interior grid, detect active reacting cells, compact into Unified Memory\n"
"kernel void fire_compact_active_3d(\n"
"    device const float *zz           [[buffer(0)]],\n"
"    device const uchar *wall_mask    [[buffer(1)]],\n"
"    device const FireReacInfo *reacs [[buffer(2)]],\n"
"    device atomic_uint *active_cnt   [[buffer(3)]],\n"
"    device uint *active_ijk          [[buffer(4)]],\n"
"    constant FireParams &p           [[buffer(5)]],\n"
"    uint3 gid                        [[thread_position_in_grid]])\n"
"{\n"
"    uint I = gid.x + 1u, J = gid.y + 1u, K = gid.z + 1u;\n"
"    if (I > p.ibar || J > p.jbar || K > p.kbar) return;\n"
"    uint gi = I + J * p.nx_g + K * (p.nx_g * p.ny_g);\n"
"    if ((wall_mask[gi] & 64u) != 0u) return;\n"
"\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"\n"
"    for (uint nr = 0u; nr < p.n_reactions; ++nr) {\n"
"        uint nsr = reacs[nr].n_smix_r;\n"
"        bool present = true;\n"
"        for (uint m = 0u; m < nsr; ++m) {\n"
"            int ridx = reacs[nr].reactant_idx[m];\n"
"            if (ridx < 0 || zz[(uint)ridx * n_pad + pi] < p.zz_min_global) {\n"
"                present = false;\n"
"                break;\n"
"            }\n"
"        }\n"
"        if (present) {\n"
"            uint slot = atomic_fetch_add_explicit(active_cnt, 1u, memory_order_relaxed);\n"
"            active_ijk[slot] = (I & 0x3FFu) | ((J & 0x3FFu) << 10u) | ((K & 0x3FFu) << 20u);\n"
"            return;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"// Pass 2: Prepare indirect threadgroup dispatch args (1 thread, zero CPU sync!)\n"
"kernel void fire_prep_indirect(\n"
"    device const uint *active_cnt [[buffer(0)]],\n"
"    device uint *indirect_args    [[buffer(1)]],\n"
"    uint tid                      [[thread_position_in_grid]])\n"
"{\n"
"    if (tid == 0u) {\n"
"        uint cnt = active_cnt[0];\n"
"        indirect_args[0] = (cnt + 63u) >> 6u;\n"
"        indirect_args[1] = 1u;\n"
"        indirect_args[2] = 1u;\n"
"    }\n"
"}\n"
"\n"
"// Pass 3: Compacted Fast-Chemistry EDC + Extinction + Species/Divergence Source Terms\n"
"kernel void fire_edc_fast_compacted(\n"
"    device const uint *active_cnt     [[buffer(0)]],\n"
"    device const uint *active_ijk     [[buffer(1)]],\n"
"    device const float *zz_3d         [[buffer(2)]],\n"
"    device const float *rho_3d        [[buffer(3)]],\n"
"    device const float *tmp_3d        [[buffer(4)]],\n"
"    device const float *mu_3d         [[buffer(5)]],\n"
"    device const float *les_delta     [[buffer(6)]],\n"
"    device const float *geom_1d       [[buffer(7)]],\n"
"    device const float *dz_tab        [[buffer(8)]],\n"
"    device const float *hsens_tab     [[buffer(9)]],\n"
"    device const float *cpz_tab       [[buffer(10)]],\n"
"    device const float *cpbar_tab     [[buffer(11)]],\n"
"    device const FireReacInfo *reacs  [[buffer(12)]],\n"
"    device const FireSpecInfo *sinfo  [[buffer(13)]],\n"
"    device uint *out_gi               [[buffer(14)]],\n"
"    device float *out_vals            [[buffer(15)]],\n"
"    constant FireParams &p            [[buffer(16)]],\n"
"    uint nc                           [[thread_position_in_grid]])\n"
"{\n"
"    uint n_active = active_cnt[0];\n"
"    if (nc >= n_active) return;\n"
"\n"
"    uint packed = active_ijk[nc];\n"
"    uint I = packed & 0x3FFu;\n"
"    uint J = (packed >> 10u) & 0x3FFu;\n"
"    uint K = (packed >> 20u) & 0x3FFu;\n"
"\n"
"    uint sJ_g = p.nx_g, sK_g = p.nx_g * p.ny_g;\n"
"    uint gi = I + J * sJ_g + K * sK_g;\n"
"    uint sJ_p = p.nx_p, sK_p = p.nx_p * p.ny_p;\n"
"    uint n_pad = sK_p * p.nz_p;\n"
"    uint pi = (I + 1u) + (J + 1u) * sJ_p + (K + 1u) * sK_p;\n"
"\n"
"    float rho_in = rho_3d[pi];\n"
"    float tmp_in = tmp_3d[pi];\n"
"    float mu_in  = mu_3d[gi];\n"
"    float delta  = les_delta[gi];\n"
"    float rx = geom_1d[I];\n"
"    float ry = geom_1d[p.nx_g + J];\n"
"    float rz = geom_1d[p.nx_g + p.ny_g + K];\n"
"    float cell_vol  = 1.0f / (rx * ry * rz);\n"
"    float cell_mass = rho_in * cell_vol;\n"
"\n"
"    uint ns = p.n_tracked_species;\n"
"    uint nr_tot = p.n_reactions;\n"
"    float zz_0[FIRE_MAX_SPEC];\n"
"    float zz_mixed[FIRE_MAX_SPEC];\n"
"    float zz_get[FIRE_MAX_SPEC];\n"
"    for (uint n = 0u; n < ns; ++n) {\n"
"        float z = zz_3d[n * n_pad + pi];\n"
"        zz_0[n] = z;\n"
"        zz_mixed[n] = z;\n"
"        zz_get[n] = z;\n"
"    }\n"
"\n"
"    // 1. Mixing time (FDS Tech Guide Eq. 5.13-5.16)\n"
"    float tau_mix;\n"
"    if (p.fixed_mix_time > 0.0f) {\n"
"        tau_mix = p.fixed_mix_time;\n"
"    } else {\n"
"        int it_ni = clamp((int)rint(tmp_in), 0, (int)p.i_max_temp - 1);\n"
"        float d_f = 0.0f;\n"
"        for (uint nr = 0u; nr < nr_tot; ++nr) {\n"
"            int fidx = reacs[nr].fuel_idx;\n"
"            if (fidx >= 0) {\n"
"                d_f = max(d_f, dz_tab[(uint)fidx * p.tab_stride + (uint)it_ni]);\n"
"            }\n"
"        }\n"
"        float tau_d = (delta * delta) / max(d_f, 1.0e-12f);\n"
"        if (p.sim_mode == 0u) {\n"
"            tau_mix = max(p.tau_chem, tau_d);\n"
"        } else {\n"
"            float r_ksgs = mu_in / (rho_in * p.c_deardorff * delta);\n"
"            float k_sgs  = r_ksgs * r_ksgs;\n"
"            float tau_u  = 0.4f * delta / sqrt((2.0f / 3.0f) * (k_sgs + 1.0e-10f));\n"
"            float tau_g  = sqrt(2.0f * delta / (p.grav + 1.0e-10f));\n"
"            float tau_min = max(p.tau_chem, delta / p.turb_flame_speed);\n"
"            tau_mix = max(tau_min, min(min(tau_d, tau_u), min(tau_g, p.tau_flame)));\n"
"        }\n"
"    }\n"
"\n"
"    // 2. Explicit Euler Fast-Chemistry Substep Loop\n"
"    bool extinct = false;\n"
"    float zeta_0 = p.zeta_0;\n"
"    float q_reac_sum[FIRE_MAX_REAC];\n"
"    for (uint nr = 0u; nr < nr_tot; ++nr) q_reac_sum[nr] = 0.0f;\n"
"\n"
"    for (uint sub = 0u; sub < p.n_sub; ++sub) {\n"
"        if (p.suppression != 0u) {\n"
"            for (uint nr = 0u; nr < nr_tot; ++nr) {\n"
"                int fidx = reacs[nr].fuel_idx;\n"
"                int aidx = reacs[nr].air_idx;\n"
"                if (aidx >= 0 && fidx >= 0) {\n"
"                    if (zz_0[fidx] > p.zz_min_global && zz_0[aidx] > p.zz_min_global) {\n"
"                        extinct = (tmp_in < reacs[nr].ait);\n"
"                        if (!extinct) break;\n"
"                    }\n"
"                }\n"
"            }\n"
"        }\n"
"        if (extinct) break;\n"
"\n"
"        float total_mixed_mass_0 = (1.0f - zeta_0) * cell_mass;\n"
"        float zeta = max(0.0f, zeta_0 * exp(-p.dt_sub / tau_mix));\n"
"        float total_mixed_mass = (1.0f - zeta) * cell_mass;\n"
"        float inv_tmm = 1.0f / max(total_mixed_mass, 1.0e-12f);\n"
"        float dm_entrain = (zeta_0 - zeta) * cell_mass;\n"
"        float zz_hat[FIRE_MAX_SPEC];\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            float mm = max(0.0f, zz_mixed[n] * total_mixed_mass_0 + dm_entrain * zz_0[n]);\n"
"            zz_hat[n] = mm * inv_tmm;\n"
"        }\n"
"        fire_realizable_mf(zz_hat, ns);\n"
"\n"
"        // Fast reactions by PRIORITY = 1..max_priority\n"
"        for (uint pty = 1u; pty <= p.max_priority; ++pty) {\n"
"            float zz_new[FIRE_MAX_SPEC];\n"
"            for (uint n = 0u; n < ns; ++n) zz_new[n] = zz_hat[n];\n"
"            float q_ro[FIRE_MAX_REAC];\n"
"            for (uint nr = 0u; nr < nr_tot; ++nr) q_ro[nr] = 0.0f;\n"
"\n"
"            for (uint outer_it = 0u; outer_it < nr_tot; ++outer_it) {\n"
"                float dzz[FIRE_MAX_SPEC];\n"
"                for (uint n = 0u; n < ns; ++n) dzz[n] = 0.0f;\n"
"                float q_rtmp[FIRE_MAX_REAC];\n"
"                for (uint nr = 0u; nr < nr_tot; ++nr) q_rtmp[nr] = 0.0f;\n"
"                bool rpres = false;\n"
"                for (uint nr = 0u; nr < nr_tot; ++nr) {\n"
"                    if (reacs[nr].priority != pty) continue;\n"
"                    int fidx = reacs[nr].fuel_idx;\n"
"                    int aidx = reacs[nr].air_idx;\n"
"                    float dz_f = (aidx >= 0) ? (zz_new[fidx] * zz_new[aidx]) : zz_new[fidx];\n"
"                    if (dz_f > 1.0e-12f) rpres = true;\n"
"                    float aa = reacs[nr].a_prime * ((reacs[nr].rho_exp == 0.0f) ? 1.0f : pow(rho_in, reacs[nr].rho_exp));\n"
"                    float aa_dz = aa * dz_f;\n"
"                    for (uint n = 0u; n < ns; ++n) {\n"
"                        dzz[n] = fma(aa_dz, reacs[nr].nu_mw[n], dzz[n]);\n"
"                    }\n"
"                    q_rtmp[nr] = reacs[nr].hoc * aa_dz;\n"
"                }\n"
"                if (rpres) {\n"
"                    float dt_min = 1.0e30f;\n"
"                    for (uint n = 0u; n < ns; ++n) {\n"
"                        if (dzz[n] < 0.0f) {\n"
"                            float dt_t = -zz_new[n] / dzz[n];\n"
"                            if (dt_t < dt_min) dt_min = dt_t;\n"
"                        }\n"
"                    }\n"
"                    for (uint n = 0u; n < ns; ++n) zz_new[n] = fma(dzz[n], dt_min, zz_new[n]);\n"
"                    for (uint nr = 0u; nr < nr_tot; ++nr) q_ro[nr] = fma(q_rtmp[nr], dt_min, q_ro[nr]);\n"
"                } else {\n"
"                    break;\n"
"                }\n"
"            }\n"
"            for (uint n = 0u; n < ns; ++n) zz_hat[n] = zz_new[n];\n"
"            for (uint nr = 0u; nr < nr_tot; ++nr) q_reac_sum[nr] = fma(q_ro[nr], total_mixed_mass, q_reac_sum[nr]);\n"
"        }\n"
"\n"
"        fire_realizable_mf(zz_hat, ns);\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            zz_mixed[n] = zz_hat[n];\n"
"            zz_get[n]   = fma(zeta, zz_0[n], (1.0f - zeta) * zz_hat[n]);\n"
"        }\n"
"        zeta_0 = zeta;\n"
"    }\n"
"\n"
"    // 3. Heat release rate Q_OUT\n"
"    float q_out = 0.0f;\n"
"    for (uint n = 0u; n < ns; ++n) {\n"
"        q_out = fma(sinfo->h_f[n], zz_get[n] - zz_0[n], q_out);\n"
"    }\n"
"    q_out = -rho_in * q_out / p.dt;\n"
"\n"
"    // 4. Extinction model (EXTINCT_1 or EXTINCT_2)\n"
"    if (p.suppression != 0u && !extinct) {\n"
"        if (p.extinct_mod == 1u) {\n"
"            float y_o2 = 0.0f;\n"
"            for (uint n = 0u; n < ns; ++n) y_o2 = fma(sinfo->z2y_o2[n], zz_0[n], y_o2);\n"
"            float tfac = (tmp_in < p.free_burn_temp) ? ((p.r1_cft - tmp_in) / (p.r1_cft - p.tmpa)) : 0.0f;\n"
"            if (y_o2 < p.r1_y_o2_min * tfac) extinct = true;\n"
"        } else if (p.extinct_mod == 2u) {\n"
"            float sum_cft = 0.0f, sum_zz = 0.0f;\n"
"            for (uint nr = 0u; nr < nr_tot; ++nr) {\n"
"                if (reacs[nr].priority != 1u) continue;\n"
"                int fidx = reacs[nr].fuel_idx;\n"
"                if (fidx >= 0) {\n"
"                    sum_cft = fma(zz_0[fidx], reacs[nr].cft, sum_cft);\n"
"                    sum_zz += zz_0[fidx];\n"
"                }\n"
"            }\n"
"            if (sum_zz < 1.0e-12f) {\n"
"                extinct = true;\n"
"            } else {\n"
"                float cft = sum_cft / sum_zz;\n"
"                if (p.variable_cft != 0u) {\n"
"                    float tmp_inf = cft - 425.0f;\n"
"                    cft = tmp_inf + (1700.0f - tmp_inf) * exp(-sqrt(tau_mix / 1.45e-3f));\n"
"                }\n"
"                float phi_tilde = 0.0f;\n"
"                for (uint nr = 0u; nr < nr_tot; ++nr) {\n"
"                    int aidx = reacs[nr].air_idx;\n"
"                    if (aidx >= 0 && zz_0[aidx] > 1.0e-12f) {\n"
"                        phi_tilde = (zz_0[aidx] - zz_mixed[aidx]) / zz_0[aidx];\n"
"                        break;\n"
"                    }\n"
"                }\n"
"                if (phi_tilde < 1.0e-12f) {\n"
"                    extinct = true;\n"
"                } else {\n"
"                    float zhat0[FIRE_MAX_SPEC], zhat[FIRE_MAX_SPEC];\n"
"                    float s0 = 0.0f, s1 = 0.0f;\n"
"                    for (uint n = 0u; n < ns; ++n) {\n"
"                        uint bit = 1u << n;\n"
"                        if ((p.fuel_mask & bit) != 0u) {\n"
"                            zhat0[n] = zz_0[n];\n"
"                            zhat[n]  = zz_mixed[n];\n"
"                        } else if ((p.air_mask & bit) != 0u) {\n"
"                            zhat0[n] = phi_tilde * zz_0[n];\n"
"                            zhat[n]  = 0.0f;\n"
"                        } else {\n"
"                            zhat0[n] = phi_tilde * zz_0[n];\n"
"                            zhat[n]  = (phi_tilde - 1.0f) * zz_0[n] + zz_mixed[n];\n"
"                        }\n"
"                        s0 += zhat0[n];\n"
"                        s1 += zhat[n];\n"
"                    }\n"
"                    float inv_s0 = 1.0f / s0;\n"
"                    float inv_s1 = 1.0f / s1;\n"
"                    for (uint n = 0u; n < ns; ++n) {\n"
"                        zhat0[n] *= inv_s0;\n"
"                        zhat[n]  *= inv_s1;\n"
"                    }\n"
"                    float h_0    = fire_get_enthalpy(zhat0, tmp_in, ns, p.i_max_temp, p.tab_stride, cpbar_tab, cpz_tab);\n"
"                    float h_crit = fire_get_enthalpy(zhat,  cft,    ns, p.i_max_temp, p.tab_stride, cpbar_tab, cpz_tab);\n"
"                    if (h_0 < h_crit) extinct = true;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    if (extinct) {\n"
"        for (uint n = 0u; n < ns; ++n) zz_get[n] = zz_0[n];\n"
"        q_out = 0.0f;\n"
"        for (uint nr = 0u; nr < nr_tot; ++nr) q_reac_sum[nr] = 0.0f;\n"
"    }\n"
"\n"
"    // 5. Reaction rate-weighted radiative fraction CHI_R\n"
"    float q_sum_cr = 0.0f, cr_sum = 0.0f;\n"
"    for (uint nr = 0u; nr < nr_tot; ++nr) {\n"
"        if (q_reac_sum[nr] > 1.0e-12f) {\n"
"            cr_sum   = fma(q_reac_sum[nr], p.reac_chi_r_t[nr], cr_sum);\n"
"            q_sum_cr += q_reac_sum[nr];\n"
"        }\n"
"    }\n"
"    float chi_r_out = (q_sum_cr > 0.0f) ? (cr_sum / q_sum_cr) : p.r1_chi_r_t;\n"
"    chi_r_out = clamp(chi_r_out, p.chi_r_min, p.chi_r_max);\n"
"\n"
"    // 6. SET_SPECIES_SOURCE_TERM_CELL (D_SOURCE & M_DOT_PPP deltas)\n"
"    float dzz_fin[FIRE_MAX_SPEC];\n"
"    bool any_dzz = false;\n"
"    for (uint n = 0u; n < ns; ++n) {\n"
"        float dz = zz_get[n] - zz_0[n];\n"
"        dzz_fin[n] = dz;\n"
"        if (fabs(dz) > p.dzz_clip) any_dzz = true;\n"
"    }\n"
"    float d_src_add = 0.0f;\n"
"    uint ob = nc * p.out_stride;\n"
"    out_gi[nc] = gi;\n"
"    out_vals[ob + 0u] = q_out;\n"
"    out_vals[ob + 1u] = chi_r_out;\n"
"    out_vals[ob + 2u] = tau_mix;\n"
"    out_vals[ob + 4u] = any_dzz ? 1.0f : 0.0f;\n"
"\n"
"    if (any_dzz) {\n"
"        int it_ni = clamp((int)rint(tmp_in), 0, (int)p.i_max_temp);\n"
"        int it_fl = clamp((int)tmp_in, 0, (int)p.i_max_temp - 1);\n"
"        float frac = tmp_in - (float)it_fl;\n"
"        float cp = 0.0f, rsum_loc = 0.0f;\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            cp       = fma(cpz_tab[n * p.tab_stride + (uint)it_ni], zz_get[n], cp);\n"
"            rsum_loc = fma(sinfo->rcon[n], zz_get[n], rsum_loc);\n"
"        }\n"
"        float inv_rsum  = 1.0f / rsum_loc;\n"
"        float inv_cpt   = 1.0f / (cp * tmp_in);\n"
"        float inv_dt    = 1.0f / p.dt;\n"
"        float rho_invdt = rho_in * inv_dt;\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            uint hoff = n * p.tab_stride + (uint)it_fl;\n"
"            float h0 = hsens_tab[hoff];\n"
"            float hs_n = fma(frac, hsens_tab[hoff + 1u] - h0, h0);\n"
"            d_src_add = fma((sinfo->rcon[n] * inv_rsum - hs_n * inv_cpt) * inv_dt, dzz_fin[n], d_src_add);\n"
"            out_vals[ob + 5u + n] = rho_invdt * dzz_fin[n];\n"
"        }\n"
"    } else {\n"
"        for (uint n = 0u; n < ns; ++n) out_vals[ob + 5u + n] = 0.0f;\n"
"    }\n"
"    out_vals[ob + 3u] = d_src_add;\n"
"}\n"
"\n"
"// =========================================================================\n"
"// Phase 3B: Batched Pyrolyzing & Charring 1D Wall Conduction (Arrhenius)\n"
"// =========================================================================\n"
"#define PYRO_MAX_NWP    64u\n"
"#define PYRO_MAX_MATL   8u\n"
"#define PYRO_MAX_LAYERS 8u\n"
"#define PYRO_MAX_REAC   4u\n"
"#define PYRO_MAX_RES    4u\n"
"#define PYRO_MAX_SPEC   16u\n"
"#define PYRO_MAX_PRIM   8u\n"
"\n"
"struct PyroParams {\n"
"    uint  n_lines;\n"
"    uint  n_tracked_species;\n"
"    uint  n_species;\n"
"    uint  i_max_temp;\n"
"    uint  mat_stride;   // I_MAX_TEMP + 1\n"
"    uint  radiation;\n"
"    uint  check_substep;\n"
"    uint  wall_inc;\n"
"    uint  flux_stride;  // 2 * n_tracked_species + PYRO_MAX_MATL\n"
"    float dt_bc;\n"
"    float sigma;\n"
"    float tmp_min;\n"
"    float tmp_max;\n"
"};\n"
"\n"
"struct PyroMatlInfo {\n"
"    uint  n_reac, allow_shrink, allow_swell, _pad0;\n"
"    float rho_s, emissivity, renode_dt, _pad1;\n"
"    float ln_a[PYRO_MAX_REAC];\n"
"    float e_over_r0[PYRO_MAX_REAC];\n"
"    float n_s[PYRO_MAX_REAC];\n"
"    float n_t[PYRO_MAX_REAC];\n"
"    float n_o2[PYRO_MAX_REAC];\n"
"    float gas_diff_depth[PYRO_MAX_REAC];\n"
"    float max_rate[PYRO_MAX_REAC];\n"
"    uint  n_res[PYRO_MAX_REAC];\n"
"    float nu_res[PYRO_MAX_REAC * PYRO_MAX_RES];\n"
"    float nu_gas[PYRO_MAX_REAC * PYRO_MAX_SPEC];\n"
"    float nu_gas_adj[PYRO_MAX_REAC * PYRO_MAX_SPEC];\n"
"    uint  n_prim[PYRO_MAX_REAC];\n"
"    uint  prim_idx[PYRO_MAX_REAC * PYRO_MAX_PRIM];\n"
"    float prim_coef[PYRO_MAX_REAC * PYRO_MAX_PRIM];\n"
"};\n"
"\n"
"struct PyroSurfInfo {\n"
"    uint  n_layers, n_matl, emiss_spec, emiss_b_spec;\n"
"    float layer_divide, remesh_ratio, dtmp_max, ts_factor;\n"
"    uint  matl_global[PYRO_MAX_MATL];\n"
"    float rho_adj[PYRO_MAX_LAYERS * PYRO_MAX_MATL];\n"
"    float delam_tmp[PYRO_MAX_LAYERS];\n"
"    float delam_rho[PYRO_MAX_LAYERS];\n"
"    int   res_local[PYRO_MAX_MATL * PYRO_MAX_REAC * PYRO_MAX_RES];\n"
"};\n"
"\n"
"struct PyroLineMeta {\n"
"    uint surf_id, nwp, tmp_off, x_off, rho_off, dxo_off, backing, _pad;\n"
"};\n"
"\n"
"inline float pyro_interp_hg(device const float *spec_h_g, uint sp, float T, uint i_max_temp, uint stride) {\n"
"    int it = clamp((int)T, 0, (int)i_max_temp - 1);\n"
"    float f = T - (float)it;\n"
"    uint off = sp * stride + (uint)it;\n"
"    float h0 = spec_h_g[off];\n"
"    return fma(f, spec_h_g[off + 1u] - h0, h0);\n"
"}\n"
"\n"
"inline float pyro_compute_x_div(uint n_layers, thread const float *lthick, float layer_divide, uint backing) {\n"
"    if (backing == 1u || layer_divide >= (float)n_layers) return 1.0e30f;\n"
"    float thickness = 0.0f;\n"
"    for (uint nl = 0u; nl < n_layers; ++nl) thickness += lthick[nl];\n"
"    if (layer_divide < 0.0f) return 0.5f * thickness;\n"
"    float x_div = 0.0f;\n"
"    for (uint nl = 0u; nl < n_layers; ++nl) {\n"
"        if (layer_divide >= (float)(nl + 1u)) {\n"
"            x_div += lthick[nl];\n"
"        } else {\n"
"            x_div += (layer_divide - floor(layer_divide)) * lthick[nl];\n"
"            break;\n"
"        }\n"
"    }\n"
"    return x_div;\n"
"}\n"
"\n"
"inline bool pyro_eval_kinetics(\n"
"    uint nwp, uint n_matl, uint n_spec, float dt_sub, float tmp_g, float x_o2_surf, float x_div,\n"
"    thread const float *x_cur, device const float *rho_base, device float *rho_dot_base,\n"
"    thread const float *tmp_l,\n"
"    device const PyroSurfInfo &sf, device const PyroMatlInfo *matls,\n"
"    device const float *mat_h_r, device const float *spec_h_g,\n"
"    constant PyroParams &p,\n"
"    thread float *q_s, thread float &q_dot_g_pp, thread float &q_dot_o2_pp,\n"
"    thread float *m_dot_g_act, thread float *m_dot_g_adj, thread float *m_dot_s)\n"
"{\n"
"    q_dot_g_pp = 0.0f;\n"
"    q_dot_o2_pp = 0.0f;\n"
"    for (uint s = 0u; s < n_spec; ++s) { m_dot_g_act[s] = 0.0f; m_dot_g_adj[s] = 0.0f; }\n"
"    for (uint n = 0u; n < n_matl; ++n) m_dot_s[n] = 0.0f;\n"
"    float inv_dt = 1.0f / dt_sub;\n"
"    bool any_kin = false;\n"
"\n"
"    for (uint i = 0u; i < nwp; ++i) {\n"
"        for (uint n = 0u; n < n_matl; ++n) rho_dot_base[n * nwp + i] = 0.0f;\n"
"        float q_s_i = 0.0f;\n"
"        float T_s = tmp_l[i + 1u];\n"
"        float x_lo = x_cur[i], x_hi = x_cur[i + 1u];\n"
"        float dx_i = x_hi - x_lo;\n"
"        float mf = (x_hi <= x_div) ? 1.0f : ((x_lo < x_div) ? ((x_div - x_lo) / dx_i) : 0.0f);\n"
"        float gf = mf * dx_i;\n"
"        float depth = 0.5f * (x_lo + x_hi);\n"
"        float inv_T = 1.0f / T_s;\n"
"        int it_ni = -1;\n"
"\n"
"        for (uint n = 0u; n < n_matl; ++n) {\n"
"            float rho_n = rho_base[n * nwp + i];\n"
"            if (rho_n <= 1.0e-12f) continue;\n"
"            uint gm = sf.matl_global[n];\n"
"            uint nr = matls[gm].n_reac;\n"
"            if (nr == 0u) continue;\n"
"\n"
"            float r_reac[PYRO_MAX_REAC];\n"
"            float r_sum = 0.0f;\n"
"            float ln_rho = 0.0f;\n"
"            bool have_ln_rho = false;\n"
"            float ln_T = 0.0f;\n"
"            bool have_ln_T = false;\n"
"            for (uint j = 0u; j < nr; ++j) {\n"
"                float ns_j = matls[gm].n_s[j];\n"
"                float nt_j = matls[gm].n_t[j];\n"
"                float lr = fma(-matls[gm].e_over_r0[j], inv_T, matls[gm].ln_a[j]);\n"
"                if (fabs(nt_j) >= 1.0e-12f) {\n"
"                    if (!have_ln_T) { ln_T = log(T_s); have_ln_T = true; }\n"
"                    lr = fma(nt_j, ln_T, lr);\n"
"                }\n"
"                float rate;\n"
"                if (fabs(ns_j - 1.0f) < 1.0e-6f) {\n"
"                    rate = (lr < -80.0f) ? 0.0f : (rho_n * exp(min(lr, 80.0f)));\n"
"                } else {\n"
"                    if (!have_ln_rho) { ln_rho = log(rho_n); have_ln_rho = true; }\n"
"                    lr = fma(ns_j, ln_rho, lr);\n"
"                    rate = (lr < -80.0f) ? 0.0f : exp(min(lr, 80.0f));\n"
"                }\n"
"                if (matls[gm].n_o2[j] > 0.0f && rate > 0.0f) {\n"
"                    float xo2 = x_o2_surf * exp(-depth / (1.0e-12f + matls[gm].gas_diff_depth[j]));\n"
"                    rate *= (xo2 > 0.0f) ? pow(xo2, matls[gm].n_o2[j]) : 0.0f;\n"
"                }\n"
"                rate = min(rate, matls[gm].max_rate[j]);\n"
"                r_reac[j] = rate;\n"
"                r_sum += rate;\n"
"            }\n"
"            if (r_sum < 1.0e-12f) continue;\n"
"            any_kin = true;\n"
"            if (it_ni < 0) it_ni = clamp((int)rint(T_s), 0, (int)p.i_max_temp);\n"
"            float rho_dot_tot = min(r_sum, rho_n * inv_dt);\n"
"            float scale = rho_dot_tot / r_sum;\n"
"\n"
"            for (uint j = 0u; j < nr; ++j) {\n"
"                float rj = r_reac[j] * scale;\n"
"                if (rj <= 0.0f) continue;\n"
"                float rj_gf = rj * gf;\n"
"                rho_dot_base[n * nwp + i] += rj;\n"
"                m_dot_s[n] -= rj_gf;\n"
"                uint nres = matls[gm].n_res[j];\n"
"                for (uint nn = 0u; nn < nres; ++nn) {\n"
"                    int rloc = sf.res_local[(n * PYRO_MAX_REAC + j) * PYRO_MAX_RES + nn];\n"
"                    if (rloc >= 0 && rloc < (int)n_matl) {\n"
"                        float nu_r = matls[gm].nu_res[j * PYRO_MAX_RES + nn];\n"
"                        rho_dot_base[(uint)rloc * nwp + i] -= nu_r * rj;\n"
"                        m_dot_s[(uint)rloc] = fma(nu_r, rj_gf, m_dot_s[(uint)rloc]);\n"
"                    }\n"
"                }\n"
"                float hr = mat_h_r[(gm * PYRO_MAX_REAC + j) * p.mat_stride + (uint)it_ni];\n"
"                q_s_i = fma(-rj, hr, q_s_i);\n"
"                if (matls[gm].n_o2[j] > 0.0f) q_dot_o2_pp = fma(-rj_gf, hr, q_dot_o2_pp);\n"
"                if (gf > 0.0f) {\n"
"                    for (uint s = 0u; s < n_spec; ++s) {\n"
"                        m_dot_g_act[s] = fma(matls[gm].nu_gas[j * PYRO_MAX_SPEC + s],     rj_gf, m_dot_g_act[s]);\n"
"                        m_dot_g_adj[s] = fma(matls[gm].nu_gas_adj[j * PYRO_MAX_SPEC + s], rj_gf, m_dot_g_adj[s]);\n"
"                    }\n"
"                    uint npr = matls[gm].n_prim[j];\n"
"                    for (uint pp = 0u; pp < npr; ++pp) {\n"
"                        uint sp = matls[gm].prim_idx[j * PYRO_MAX_PRIM + pp];\n"
"                        float cf = matls[gm].prim_coef[j * PYRO_MAX_PRIM + pp];\n"
"                        float hsb = pyro_interp_hg(spec_h_g, sp, T_s,   p.i_max_temp, p.mat_stride);\n"
"                        float hs  = pyro_interp_hg(spec_h_g, sp, tmp_g, p.i_max_temp, p.mat_stride);\n"
"                        q_dot_g_pp = fma(cf * rj_gf, hs - hsb, q_dot_g_pp);\n"
"                    }\n"
"                }\n"
"            }\n"
"        }\n"
"        q_s[i] = q_s_i;\n"
"    }\n"
"    return any_kin;\n"
"}\n"
"\n"
"template<uint MAX_NWP>\n"
"inline void ht1d_pyro_impl(\n"
"    device float *tmp_all,\n"
"    device float *dtmp_all,\n"
"    device float *rho_all,\n"
"    device float *rho_dot_all,\n"
"    device float *x_all,\n"
"    device const float *dx_old_all,\n"
"    device float *line_dyn,\n"
"    device float *layer_flt,\n"
"    device const uint *layer_int,\n"
"    device float *out_flux,\n"
"    device float *ks_all,\n"
"    device float *rcs_all,\n"
"    device const PyroLineMeta *line_meta,\n"
"    device const PyroSurfInfo *surf_info,\n"
"    device const PyroMatlInfo *matl_info,\n"
"    device const float *mat_k_s,\n"
"    device const float *mat_c_s,\n"
"    device const float *mat_h_r,\n"
"    device const float *spec_h_g,\n"
"    constant PyroParams &p,\n"
"    uint e)\n"
"{\n"
"    if (e >= p.n_lines) return;\n"
"    PyroLineMeta lm = line_meta[e];\n"
"    uint nwp = lm.nwp;\n"
"    if (nwp == 0u || nwp > MAX_NWP) { line_dyn[e * 20u + 19u] = -1.0f; return; }\n"
"    device const PyroSurfInfo &sf = surf_info[lm.surf_id];\n"
"    uint n_layers = sf.n_layers;\n"
"    uint n_matl   = sf.n_matl;\n"
"    uint n_spec   = p.n_tracked_species;\n"
"\n"
"    uint db = e * 20u;\n"
"    float tmp_f       = line_dyn[db + 0u];\n"
"    float tmp_b       = line_dyn[db + 1u];\n"
"    float tmp_g       = line_dyn[db + 2u];\n"
"    float htcf        = line_dyn[db + 3u];\n"
"    float q_rad_in    = line_dyn[db + 4u];\n"
"    float emiss_f     = line_dyn[db + 5u];\n"
"    float q_liq_f     = line_dyn[db + 6u];\n"
"    float tmp_gas_b   = line_dyn[db + 7u];\n"
"    float htcb_in     = line_dyn[db + 8u];\n"
"    float emiss_b     = line_dyn[db + 9u];\n"
"    float q_rad_in_b  = line_dyn[db + 10u];\n"
"    float q_liq_b     = line_dyn[db + 11u];\n"
"    float area_adj    = line_dyn[db + 12u];\n"
"    float x_o2_surf   = line_dyn[db + 13u];\n"
"    float tmp_f_old   = tmp_f;\n"
"    line_dyn[db + 19u] = 0.0f;\n"
"\n"
"    device float *rho_base     = rho_all     + lm.rho_off;\n"
"    device float *rho_dot_base = rho_dot_all + lm.rho_off;\n"
"    device float *x_l          = x_all       + lm.x_off;\n"
"    device const float *dx_old = dx_old_all  + lm.dxo_off;\n"
"    device float *ks_prev      = ks_all      + lm.tmp_off;\n"
"    device float *rcs_prev     = rcs_all     + lm.dxo_off;\n"
"    device float *lf           = layer_flt   + e * 32u;\n"
"    device const uint *li      = layer_int   + e * 16u;\n"
"\n"
"    float tmp_l[MAX_NWP + 2u];\n"
"    float dtmp_acc[MAX_NWP + 2u];\n"
"    float x_cur[MAX_NWP + 1u];\n"
"    float ks_cur[MAX_NWP + 2u];\n"
"    float rcs_cur[MAX_NWP];\n"
"    float q_s[MAX_NWP];\n"
"    float aas[MAX_NWP];\n"
"    float ccs[MAX_NWP];\n"
"    uchar layer_idx[MAX_NWP + 2u];\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        tmp_l[i]    = tmp_all[lm.tmp_off + i];\n"
"        dtmp_acc[i] = 0.0f;\n"
"        ks_cur[i]   = ks_prev[i];\n"
"    }\n"
"    for (uint i = 0u; i <= nwp; ++i) x_cur[i] = x_l[i];\n"
"    for (uint i = 0u; i < nwp; ++i) rcs_cur[i] = rcs_prev[i];\n"
"\n"
"    uint  l_ncells[PYRO_MAX_LAYERS];\n"
"    float l_thick[PYRO_MAX_LAYERS];\n"
"    float l_thick_old[PYRO_MAX_LAYERS];\n"
"    float l_min_thick[PYRO_MAX_LAYERS];\n"
"    float l_min_mass[PYRO_MAX_LAYERS];\n"
"    uint  l_remesh_nwp[PYRO_MAX_LAYERS];\n"
"    uint ii_lay = 0u;\n"
"    for (uint nl = 0u; nl < n_layers; ++nl) {\n"
"        uint nc = li[nl];\n"
"        l_ncells[nl]     = nc;\n"
"        l_remesh_nwp[nl] = li[8u + nl];\n"
"        l_thick[nl]      = lf[nl];\n"
"        l_thick_old[nl]  = lf[8u + nl];\n"
"        l_min_thick[nl]  = lf[16u + nl];\n"
"        l_min_mass[nl]   = lf[24u + nl];\n"
"        for (uint c = 0u; c < nc; ++c) {\n"
"            layer_idx[ii_lay + 1u] = (uchar)nl;\n"
"            ++ii_lay;\n"
"        }\n"
"    }\n"
"    layer_idx[0] = layer_idx[1];\n"
"    layer_idx[nwp + 1u] = layer_idx[nwp];\n"
"\n"
"    float q_dot_g_net = 0.0f, q_dot_o2_net = 0.0f;\n"
"    float mg_act_net[PYRO_MAX_SPEC], mg_adj_net[PYRO_MAX_SPEC], ms_net[PYRO_MAX_MATL];\n"
"    for (uint s = 0u; s < n_spec; ++s) { mg_act_net[s] = 0.0f; mg_adj_net[s] = 0.0f; }\n"
"    for (uint n = 0u; n < n_matl; ++n) ms_net[n] = 0.0f;\n"
"\n"
"    float q_con_acc = 0.0f, q_rad_acc = 0.0f;\n"
"    float t_sub = 0.0f, dt_sub = p.dt_bc;\n"
"    uint  n_sub = 1u;\n"
"    uint  max_sub = (uint)max(1, (int)rint(sf.ts_factor * (float)p.wall_inc));\n"
"    float inv_dt_bc = 1.0f / p.dt_bc;\n"
"    bool  step_any_pyro = false;\n"
"    bool  step_any_regrid = false;\n"
"\n"
"    for (uint iter = 0u; iter < max_sub + 4u; ++iter) {\n"
"        for (uint nl = 0u; nl < n_layers; ++nl) {\n"
"            if (l_ncells[nl] > 0u && l_thick[nl] <= l_min_thick[nl]) {\n"
"                line_dyn[db + 19u] = -1.0f;\n"
"                return;\n"
"            }\n"
"        }\n"
"\n"
"        float dxf = x_cur[1] - x_cur[0];\n"
"        float dxb = x_cur[nwp] - x_cur[nwp - 1u];\n"
"        float x_div = pyro_compute_x_div(n_layers, l_thick, sf.layer_divide, lm.backing);\n"
"\n"
"        float htcb = 0.0f, tgb = tmp_gas_b, qrib = q_rad_in_b, em_b = emiss_b, qlb = q_liq_b;\n"
"        if (lm.backing == 0u) {\n"
"            htcb = 0.0f; qrib = 0.0f; em_b = 0.0f; qlb = 0.0f; tgb = tmp_b;\n"
"        } else {\n"
"            if (em_b < 0.0f || (sf.emiss_b_spec == 0u && lm.backing == 1u)) {\n"
"                float vs = 0.0f, es = 0.0f;\n"
"                for (uint n = 0u; n < n_matl; ++n) {\n"
"                    float rn = rho_base[n * nwp + (nwp - 1u)];\n"
"                    if (rn <= 1.0e-12f) continue;\n"
"                    uint gm = sf.matl_global[n];\n"
"                    float vf = rn / matl_info[gm].rho_s;\n"
"                    vs += vf;\n"
"                    es = fma(vf, matl_info[gm].emissivity, es);\n"
"                }\n"
"                em_b = (vs > 0.0f) ? (es / vs) : 1.0f;\n"
"            }\n"
"            if (lm.backing == 1u) {\n"
"                float tgb2 = tgb * tgb;\n"
"                qrib = em_b * p.sigma * tgb2 * tgb2;\n"
"            }\n"
"            htcb = (htcb_in >= 0.0f) ? htcb_in : (1.31f * pow(fabs(tgb - tmp_b), 1.0f / 3.0f));\n"
"        }\n"
"\n"
"        float q_dot_g_pp, q_dot_o2_pp;\n"
"        float mg_act[PYRO_MAX_SPEC], mg_adj[PYRO_MAX_SPEC], ms_pp[PYRO_MAX_MATL];\n"
"        bool any_kin = pyro_eval_kinetics(nwp, n_matl, n_spec, dt_sub, tmp_g, x_o2_surf, x_div,\n"
"                                          x_cur, rho_base, rho_dot_base, tmp_l,\n"
"                                          sf, matl_info, mat_h_r, spec_h_g, p,\n"
"                                          q_s, q_dot_g_pp, q_dot_o2_pp, mg_act, mg_adj, ms_pp);\n"
"\n"
"        if (p.check_substep != 0u) {\n"
"            float q_net_f = htcf * (tmp_g - tmp_f);\n"
"            float q_net_b = htcb * (tgb - tmp_b);\n"
"            if (p.radiation != 0u) {\n"
"                float tf2 = tmp_f * tmp_f, tb2 = tmp_b * tmp_b;\n"
"                q_net_f += q_rad_in - (emiss_f * p.sigma) * tf2 * tf2;\n"
"                q_net_b += qrib     - (em_b    * p.sigma) * tb2 * tb2;\n"
"            }\n"
"            float max_dtmp = 0.0f;\n"
"            if (nwp == 1u) {\n"
"                float d1 = (p.dt_bc / rcs_cur[0]) * ((q_net_f - q_net_b) / dxf + q_s[0]);\n"
"                max_dtmp = fabs(d1);\n"
"            } else {\n"
"                float rdxn_1 = 2.0f / (x_cur[2] - x_cur[0]);\n"
"                float d1 = (p.dt_bc / rcs_cur[0]) * ((ks_cur[1] * rdxn_1 * (tmp_l[2] - tmp_l[1]) + q_net_f) / dxf + q_s[0]);\n"
"                max_dtmp = max(max_dtmp, fabs(d1));\n"
"                for (uint i = 2u; i < nwp; ++i) {\n"
"                    float rdx_i   = 1.0f / (x_cur[i] - x_cur[i - 1u]);\n"
"                    float rdxn_hi = 2.0f / (x_cur[i + 1u] - x_cur[i - 1u]);\n"
"                    float rdxn_lo = 2.0f / (x_cur[i] - x_cur[i - 2u]);\n"
"                    float di = (p.dt_bc / rcs_cur[i - 1u]) * (rdx_i * (\n"
"                        ks_cur[i]      * rdxn_hi * (tmp_l[i + 1u] - tmp_l[i]) -\n"
"                        ks_cur[i - 1u] * rdxn_lo * (tmp_l[i] - tmp_l[i - 1u])) + q_s[i - 1u]);\n"
"                    max_dtmp = max(max_dtmp, fabs(di));\n"
"                }\n"
"                float rdxn_nm1 = 2.0f / (x_cur[nwp] - x_cur[nwp - 2u]);\n"
"                float dn = (p.dt_bc / rcs_cur[nwp - 1u]) * ((\n"
"                    -q_net_b - ks_cur[nwp - 1u] * rdxn_nm1 * (tmp_l[nwp] - tmp_l[nwp - 1u])) / dxb + q_s[nwp - 1u]);\n"
"                max_dtmp = max(max_dtmp, fabs(dn));\n"
"            }\n"
"            float dt_old = dt_sub;\n"
"            float ratio = max(1.0e-12f, max_dtmp / sf.dtmp_max);\n"
"            uint n_div = min(max_sub, (uint)max(1, (int)rint(ratio)));\n"
"            dt_sub = min(p.dt_bc - t_sub, p.dt_bc / (float)n_div);\n"
"            dt_sub = max(dt_sub, 1.0e-6f * p.dt_bc);\n"
"            if (dt_sub != dt_old && any_kin) {\n"
"                any_kin = pyro_eval_kinetics(nwp, n_matl, n_spec, dt_sub, tmp_g, x_o2_surf, x_div,\n"
"                                             x_cur, rho_base, rho_dot_base, tmp_l,\n"
"                                             sf, matl_info, mat_h_r, spec_h_g, p,\n"
"                                             q_s, q_dot_g_pp, q_dot_o2_pp, mg_act, mg_adj, ms_pp);\n"
"            }\n"
"        }\n"
"        t_sub += dt_sub;\n"
"\n"
"        if (any_kin) {\n"
"            step_any_pyro = true;\n"
"            float w_dt = dt_sub * inv_dt_bc;\n"
"            q_dot_g_net  = fma(q_dot_g_pp,  w_dt, q_dot_g_net);\n"
"            q_dot_o2_net = fma(q_dot_o2_pp, w_dt, q_dot_o2_net);\n"
"            for (uint s = 0u; s < n_spec; ++s) {\n"
"                mg_act_net[s] = fma(mg_act[s],            w_dt, mg_act_net[s]);\n"
"                mg_adj_net[s] = fma(mg_adj[s] * area_adj, w_dt, mg_adj_net[s]);\n"
"            }\n"
"            for (uint n = 0u; n < n_matl; ++n) {\n"
"                ms_net[n] = fma(ms_pp[n], w_dt, ms_net[n]);\n"
"            }\n"
"\n"
"            float layer_mass[PYRO_MAX_LAYERS];\n"
"            for (uint nl = 0u; nl < n_layers; ++nl) layer_mass[nl] = 0.0f;\n"
"            float x_new_prev = 0.0f;\n"
"            bool any_regrid = false;\n"
"\n"
"            // Use aas[] temporarily to store x_new[1..nwp] (aas[i] = x_new[i+1])\n"
"            for (uint i = 0u; i < nwp; ++i) {\n"
"                uint nl = (uint)layer_idx[i + 1u];\n"
"                float dx_i = x_cur[i + 1u] - x_cur[i];\n"
"                float node_rdt = 1.0e9f;\n"
"                bool any_rd = false;\n"
"                for (uint n = 0u; n < n_matl; ++n) {\n"
"                    if (fabs(rho_dot_base[n * nwp + i]) >= 1.0e-12f) { any_rd = true; break; }\n"
"                }\n"
"                float rf = 1.0f;\n"
"                if (!any_rd) {\n"
"                    for (uint n = 0u; n < n_matl; ++n) {\n"
"                        float rn = rho_base[n * nwp + i];\n"
"                        rho_dot_base[n * nwp + i] = rn;\n"
"                        layer_mass[nl] = fma(rn, dx_i, layer_mass[nl]);\n"
"                    }\n"
"                } else {\n"
"                    rf = 0.0f;\n"
"                    bool no_shrink = false, no_swell = false;\n"
"                    for (uint n = 0u; n < n_matl; ++n) {\n"
"                        float rd = rho_dot_base[n * nwp + i];\n"
"                        float rn = max(0.0f, rho_base[n * nwp + i] - dt_sub * rd);\n"
"                        rho_dot_base[n * nwp + i] = rn;\n"
"                        layer_mass[nl] = fma(rn, dx_i, layer_mass[nl]);\n"
"                        uint gm = sf.matl_global[n];\n"
"                        if (rd > 1.0e-12f) node_rdt = min(node_rdt, matl_info[gm].renode_dt);\n"
"                        rf += rn / sf.rho_adj[nl * PYRO_MAX_MATL + n];\n"
"                        if (rn > 1.0e-12f) {\n"
"                            if (matl_info[gm].allow_shrink == 0u) no_shrink = true;\n"
"                            if (matl_info[gm].allow_swell  == 0u) no_swell  = true;\n"
"                        }\n"
"                    }\n"
"                    if (no_shrink) rf = max(rf, 1.0f);\n"
"                    if (no_swell)  rf = min(rf, 1.0f);\n"
"                    if (fabs(rf - 1.0f) >= 1.0e-12f) {\n"
"                        any_regrid = true;\n"
"                        if (rf > 1.0e-12f) {\n"
"                            float inv_rf = 1.0f / rf;\n"
"                            for (uint n = 0u; n < n_matl; ++n) rho_dot_base[n * nwp + i] *= inv_rf;\n"
"                        }\n"
"                    }\n"
"                }\n"
"                float dx_new_i = dx_i * rf;\n"
"                x_new_prev += dx_new_i;\n"
"                aas[i] = x_new_prev;\n"
"\n"
"                if (dx_new_i < 1.0e-12f) { line_dyn[db + 19u] = -1.0f; return; }\n"
"                if (l_ncells[nl] > 1u) {\n"
"                    float rmr = dx_new_i / dx_old[i];\n"
"                    if (fabs(rmr - 1.0f) > sf.remesh_ratio) { line_dyn[db + 19u] = -1.0f; return; }\n"
"                    if (rmr < 1.0f && fabs(rmr - 1.0f) > 1.0e-12f) {\n"
"                        if (i > 0u && layer_idx[i] == layer_idx[i + 1u]) {\n"
"                            if (fabs(tmp_l[i] * (1.0f - rmr) + tmp_l[i + 1u] * rmr - tmp_l[i + 1u]) > node_rdt) {\n"
"                                line_dyn[db + 19u] = -1.0f; return;\n"
"                            }\n"
"                        }\n"
"                        if (i + 1u < nwp && layer_idx[i + 1u] == layer_idx[i + 2u]) {\n"
"                            if (fabs(tmp_l[i + 2u] * (1.0f - rmr) + tmp_l[i + 1u] * rmr - tmp_l[i + 1u]) > node_rdt) {\n"
"                                line_dyn[db + 19u] = -1.0f; return;\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                }\n"
"                if (fabs(rf - 1.0f) >= 1.0e-12f) q_s[i] /= rf;\n"
"            }\n"
"\n"
"            uint idx_l = 0u;\n"
"            for (uint nl = 0u; nl < n_layers; ++nl) {\n"
"                uint nc = l_ncells[nl];\n"
"                if (nc == 0u) continue;\n"
"                float x_start = (idx_l == 0u) ? 0.0f : aas[idx_l - 1u];\n"
"                float new_lt  = aas[idx_l + nc - 1u] - x_start;\n"
"                l_thick[nl] = new_lt;\n"
"                if (new_lt <= l_min_thick[nl] || layer_mass[nl] <= l_min_mass[nl]) {\n"
"                    line_dyn[db + 19u] = -1.0f; return;\n"
"                }\n"
"                float rho_end = 0.0f;\n"
"                uint i_end = idx_l + nc - 1u;\n"
"                for (uint n = 0u; n < n_matl; ++n) rho_end += rho_dot_base[n * nwp + i_end];\n"
"                if (tmp_l[i_end + 1u] > sf.delam_tmp[nl] || rho_end < sf.delam_rho[nl]) {\n"
"                    line_dyn[db + 19u] = -1.0f; return;\n"
"                }\n"
"                float min_dxo = dx_old[idx_l];\n"
"                for (uint c = 1u; c < nc; ++c) min_dxo = min(min_dxo, dx_old[idx_l + c]);\n"
"                if ((l_thick_old[nl] - new_lt) > 1.5f * min_dxo || l_remesh_nwp[nl] > nc) {\n"
"                    line_dyn[db + 19u] = -1.0f; return;\n"
"                }\n"
"                idx_l += nc;\n"
"            }\n"
"\n"
"            // Passed all remesh/layer checks: commit rho_new -> rho_base and x_new -> x_cur\n"
"            for (uint n = 0u; n < n_matl; ++n) {\n"
"                uint nb = n * nwp;\n"
"                for (uint i = 0u; i < nwp; ++i) rho_base[nb + i] = rho_dot_base[nb + i];\n"
"            }\n"
"            if (any_regrid) {\n"
"                step_any_regrid = true;\n"
"                x_cur[0] = 0.0f;\n"
"                for (uint i = 0u; i < nwp; ++i) x_cur[i + 1u] = aas[i];\n"
"                dxf = x_cur[1] - x_cur[0];\n"
"                dxb = x_cur[nwp] - x_cur[nwp - 1u];\n"
"            }\n"
"        } else {\n"
"            // No kinetics this substep: still check delamination temperature & layer bounds\n"
"            uint idx_l = 0u;\n"
"            for (uint nl = 0u; nl < n_layers; ++nl) {\n"
"                uint nc = l_ncells[nl];\n"
"                if (nc == 0u) continue;\n"
"                uint i_end = idx_l + nc - 1u;\n"
"                if (tmp_l[i_end + 1u] > sf.delam_tmp[nl] || l_remesh_nwp[nl] > nc) {\n"
"                    line_dyn[db + 19u] = -1.0f; return;\n"
"                }\n"
"                idx_l += nc;\n"
"            }\n"
"        }\n"
"\n"
"        // Solid thermal conductivity & volumetric heat capacity\n"
"        for (uint i = 0u; i < nwp; ++i) {\n"
"            int itmp = clamp((int)tmp_l[i + 1u], 0, (int)p.i_max_temp - 1);\n"
"            uint nl = (uint)layer_idx[i + 1u];\n"
"            float volsum = 0.0f, k_val = 0.0f, rc_val = 0.0f;\n"
"            for (uint n = 0u; n < n_matl; ++n) {\n"
"                float rn = rho_base[n * nwp + i];\n"
"                if (rn <= 1.0e-12f) continue;\n"
"                uint gm = sf.matl_global[n];\n"
"                float vf = rn / sf.rho_adj[nl * PYRO_MAX_MATL + n];\n"
"                uint tidx = gm * p.mat_stride + (uint)itmp;\n"
"                volsum += vf;\n"
"                k_val  = fma(vf, mat_k_s[tidx], k_val);\n"
"                rc_val = fma(rn, mat_c_s[tidx], rc_val);\n"
"            }\n"
"            if (volsum > 0.0f) k_val /= volsum;\n"
"            if (k_val  <= 1.0e-12f) k_val  = 10000.0f;\n"
"            if (rc_val <= 1.0e-12f) rc_val = 0.001f;\n"
"            ks_cur[i + 1u] = k_val;\n"
"            rcs_cur[i] = rc_val;\n"
"        }\n"
"        ks_cur[0] = ks_cur[1];\n"
"        ks_cur[nwp + 1u] = ks_cur[nwp];\n"
"        for (uint i = 1u; i < nwp; ++i) {\n"
"            float dxw = (x_cur[i] - x_cur[i - 1u]) / (x_cur[i + 1u] - x_cur[i - 1u]);\n"
"            ks_cur[i] = 1.0f / (dxw / ks_cur[i] + (1.0f - dxw) / ks_cur[i + 1u]);\n"
"        }\n"
"\n"
"        if (sf.emiss_spec == 0u) {\n"
"            float vs = 0.0f, es = 0.0f;\n"
"            for (uint n = 0u; n < n_matl; ++n) {\n"
"                float rn = rho_base[n * nwp];\n"
"                if (rn <= 1.0e-12f) continue;\n"
"                uint gm = sf.matl_global[n];\n"
"                float vf = rn / matl_info[gm].rho_s;\n"
"                vs += vf;\n"
"                es = fma(vf, matl_info[gm].emissivity, es);\n"
"            }\n"
"            if (vs > 0.0f) emiss_f = es / vs;\n"
"        }\n"
"\n"
"        float kodxf = ks_cur[0] / dxf;\n"
"        float kodxb = ks_cur[nwp] / dxb;\n"
"\n"
"        float rfacf, rfacf2, g_f;\n"
"        float dt10 = (tmp_all[lm.tmp_off + 1u] - tmp_all[lm.tmp_off + 0u]) + (dtmp_acc[1u] - dtmp_acc[0u]);\n"
"        if (p.radiation == 0u) {\n"
"            rfacf  = 0.5f * htcf;\n"
"            rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            g_f    = (kodxf * dt10 + htcf * (tmp_g - tmp_f) + q_liq_f - rfacf * ((tmp_l[0] + tmp_l[1]) - 2.0f * tmp_f)) / (kodxf + rfacf);\n"
"        } else {\n"
"            float tf2 = tmp_f * tmp_f;\n"
"            float em_sig_tf3 = (emiss_f * p.sigma) * tf2 * tmp_f;\n"
"            rfacf  = 0.5f * htcf + 2.0f * em_sig_tf3;\n"
"            rfacf2 = (kodxf - rfacf) / (kodxf + rfacf);\n"
"            g_f    = (kodxf * dt10 + htcf * (tmp_g - tmp_f) + q_liq_f + (q_rad_in - em_sig_tf3 * tmp_f) - rfacf * ((tmp_l[0] + tmp_l[1]) - 2.0f * tmp_f)) / (kodxf + rfacf);\n"
"        }\n"
"\n"
"        float rfacb, rfacb2, g_b;\n"
"        float dtnb = (tmp_all[lm.tmp_off + nwp] - tmp_all[lm.tmp_off + nwp + 1u]) + (dtmp_acc[nwp] - dtmp_acc[nwp + 1u]);\n"
"        if (p.radiation == 0u) {\n"
"            rfacb  = 0.5f * htcb;\n"
"            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            g_b    = (kodxb * dtnb + htcb * (tgb - tmp_b) + qlb - rfacb * ((tmp_l[nwp] + tmp_l[nwp + 1u]) - 2.0f * tmp_b)) / (kodxb + rfacb);\n"
"        } else {\n"
"            float tb2 = tmp_b * tmp_b;\n"
"            float em_sig_tb3 = (em_b * p.sigma) * tb2 * tmp_b;\n"
"            rfacb  = 0.5f * htcb + 2.0f * em_sig_tb3;\n"
"            rfacb2 = (kodxb - rfacb) / (kodxb + rfacb);\n"
"            g_b    = (kodxb * dtnb + htcb * (tgb - tmp_b) + qlb + (qrib - em_sig_tb3 * tmp_b) - rfacb * ((tmp_l[nwp] + tmp_l[nwp + 1u]) - 2.0f * tmp_b)) / (kodxb + rfacb);\n"
"        }\n"
"\n"
"        // Fused Delta-Form Crank-Nicolson assembly + Thomas forward elimination (GPU-C6)\n"
"        for (uint i = 0u; i < nwp; ++i) {\n"
"            float inv_rc  = 1.0f / rcs_cur[i];\n"
"            float rdx_i   = 1.0f / (x_cur[i + 1u] - x_cur[i]);\n"
"            float rdxn_lo = (i == 0u) ? (1.0f / dxf) : (2.0f / (x_cur[i + 1u] - x_cur[i - 1u]));\n"
"            float rdxn_hi = (i + 1u == nwp) ? (1.0f / dxb) : (2.0f / (x_cur[i + 2u] - x_cur[i]));\n"
"            float fac     = -0.5f * dt_sub * rdx_i * inv_rc;\n"
"            float bb      = fac * ks_cur[i]      * rdxn_lo;\n"
"            float aa      = fac * ks_cur[i + 1u] * rdxn_hi;\n"
"            float dtp     = (tmp_all[lm.tmp_off + i + 2u] - tmp_all[lm.tmp_off + i + 1u]) + (dtmp_acc[i + 2u] - dtmp_acc[i + 1u]);\n"
"            float dtm     = (tmp_all[lm.tmp_off + i + 1u] - tmp_all[lm.tmp_off + i])      + (dtmp_acc[i + 1u] - dtmp_acc[i]);\n"
"            float dd      = 1.0f - aa - bb;\n"
"            float cc      = -2.0f * aa * dtp + 2.0f * bb * dtm + dt_sub * q_s[i] * inv_rc;\n"
"            if (i == 0u) {\n"
"                dd += bb * rfacf2;\n"
"                cc -= bb * g_f;\n"
"            }\n"
"            if (i + 1u == nwp) {\n"
"                dd += aa * rfacb2;\n"
"                cc -= aa * g_b;\n"
"            }\n"
"            if (i > 0u) {\n"
"                dd -= bb * aas[i - 1u];\n"
"                cc -= bb * ccs[i - 1u];\n"
"            }\n"
"            float inv_dd = 1.0f / dd;\n"
"            aas[i] = aa * inv_dd;\n"
"            ccs[i] = cc * inv_dd;\n"
"        }\n"
"        for (int i = (int)nwp - 2; i >= 0; --i) {\n"
"            ccs[i] = fma(-aas[i], ccs[i + 1], ccs[i]);\n"
"        }\n"
"\n"
"        for (uint i = 1u; i <= nwp; ++i) {\n"
"            float di = ccs[i - 1u];\n"
"            float t_cand = tmp_all[lm.tmp_off + i] + (dtmp_acc[i] + di);\n"
"            if (t_cand < p.tmp_min) { di = p.tmp_min - tmp_l[i]; t_cand = p.tmp_min; }\n"
"            else if (t_cand > p.tmp_max) { di = p.tmp_max - tmp_l[i]; t_cand = p.tmp_max; }\n"
"            dtmp_acc[i] += di;\n"
"            tmp_l[i] = t_cand;\n"
"        }\n"
"        float d0 = rfacf2 * ccs[0] + g_f;\n"
"        float t0_cand = tmp_all[lm.tmp_off + 0u] + (dtmp_acc[0] + d0);\n"
"        if (t0_cand < p.tmp_min) { d0 = p.tmp_min - tmp_l[0]; t0_cand = p.tmp_min; }\n"
"        dtmp_acc[0] += d0;\n"
"        tmp_l[0] = t0_cand;\n"
"        float dn = rfacb2 * ccs[nwp - 1u] + g_b;\n"
"        float tn_cand = tmp_all[lm.tmp_off + nwp + 1u] + (dtmp_acc[nwp + 1u] + dn);\n"
"        if (tn_cand < p.tmp_min) { dn = p.tmp_min - tmp_l[nwp + 1u]; tn_cand = p.tmp_min; }\n"
"        dtmp_acc[nwp + 1u] += dn;\n"
"        tmp_l[nwp + 1u] = tn_cand;\n"
"\n"
"        q_con_acc += htcf * dt_sub * (tmp_g - 0.5f * tmp_f);\n"
"        tmp_f_old = tmp_f;\n"
"        float dtf_step = 0.5f * (d0 + ccs[0]);\n"
"        tmp_f = 0.5f * (tmp_l[0] + tmp_l[1]);\n"
"        tmp_b = 0.5f * (tmp_l[nwp] + tmp_l[nwp + 1u]);\n"
"        q_con_acc -= 0.5f * htcf * dt_sub * tmp_f;\n"
"        if (p.radiation != 0u) {\n"
"            float tf2 = tmp_f_old * tmp_f_old;\n"
"            float tf3 = tf2 * tmp_f_old;\n"
"            q_rad_acc += dt_sub * (tf3 * tmp_f_old + 2.0f * tf3 * dtf_step);\n"
"        }\n"
"        tmp_f = clamp(tmp_f, p.tmp_min, p.tmp_max);\n"
"        tmp_b = clamp(tmp_b, p.tmp_min, p.tmp_max);\n"
"        if (tmp_f == p.tmp_min || tmp_f == p.tmp_max) {\n"
"            float t0_cl = 2.0f * tmp_f - tmp_l[1];\n"
"            dtmp_acc[0] += t0_cl - tmp_l[0];\n"
"            tmp_l[0] = t0_cl;\n"
"        }\n"
"        if (tmp_b == p.tmp_min || tmp_b == p.tmp_max) {\n"
"            float tn_cl = 2.0f * tmp_b - tmp_l[nwp];\n"
"            dtmp_acc[nwp + 1u] += tn_cl - tmp_l[nwp + 1u];\n"
"            tmp_l[nwp + 1u] = tn_cl;\n"
"        }\n"
"\n"
"        if (t_sub >= p.dt_bc * (1.0f - 1.0e-5f)) break;\n"
"        n_sub += 1u;\n"
"    }\n"
"\n"
"    for (uint i = 0u; i <= nwp + 1u; ++i) {\n"
"        dtmp_all[lm.tmp_off + i] = dtmp_acc[i];\n"
"        tmp_all[lm.tmp_off + i]  = tmp_l[i];\n"
"        ks_prev[i]               = ks_cur[i];\n"
"    }\n"
"    for (uint i = 0u; i < nwp; ++i) rcs_prev[i] = rcs_cur[i];\n"
"    if (step_any_regrid) {\n"
"        for (uint i = 0u; i <= nwp; ++i) x_l[i] = x_cur[i];\n"
"        for (uint nl = 0u; nl < n_layers; ++nl) lf[nl] = l_thick[nl];\n"
"    }\n"
"\n"
"    uint out_flags = (step_any_pyro ? 1u : 0u) | (step_any_regrid ? 2u : 0u);\n"
"    line_dyn[db + 10u] = tmp_f;\n"
"    line_dyn[db + 11u] = tmp_b;\n"
"    line_dyn[db + 12u] = tmp_f_old;\n"
"    line_dyn[db + 13u] = q_con_acc * inv_dt_bc;\n"
"    line_dyn[db + 14u] = (p.radiation != 0u) ? ((q_rad_acc * inv_dt_bc) * p.sigma * emiss_f) : 0.0f;\n"
"    line_dyn[db + 15u] = emiss_f;\n"
"    line_dyn[db + 16u] = q_dot_g_net;\n"
"    line_dyn[db + 17u] = q_dot_o2_net;\n"
"    line_dyn[db + 18u] = (float)n_sub;\n"
"    line_dyn[db + 19u] = (float)out_flags;\n"
"\n"
"    if (step_any_pyro) {\n"
"        uint fb = e * p.flux_stride;\n"
"        for (uint s = 0u; s < n_spec; ++s) {\n"
"            out_flux[fb + s]          = mg_act_net[s];\n"
"            out_flux[fb + n_spec + s] = mg_adj_net[s];\n"
"        }\n"
"        for (uint n = 0u; n < n_matl; ++n) {\n"
"            out_flux[fb + 2u * n_spec + n] = ms_net[n];\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void ht1d_pyro_crank_nicolson_16(\n"
"    device float *tmp_all                  [[buffer(0)]],\n"
"    device float *dtmp_all                 [[buffer(1)]],\n"
"    device float *rho_all                  [[buffer(2)]],\n"
"    device float *rho_dot_all              [[buffer(3)]],\n"
"    device float *x_all                    [[buffer(4)]],\n"
"    device const float *dx_old_all         [[buffer(5)]],\n"
"    device float *line_dyn                 [[buffer(6)]],\n"
"    device float *layer_flt                [[buffer(7)]],\n"
"    device const uint *layer_int           [[buffer(8)]],\n"
"    device float *out_flux                 [[buffer(9)]],\n"
"    device float *ks_all                   [[buffer(10)]],\n"
"    device float *rcs_all                  [[buffer(11)]],\n"
"    device const PyroLineMeta *line_meta   [[buffer(12)]],\n"
"    device const PyroSurfInfo *surf_info   [[buffer(13)]],\n"
"    device const PyroMatlInfo *matl_info   [[buffer(14)]],\n"
"    device const float *mat_k_s            [[buffer(15)]],\n"
"    device const float *mat_c_s            [[buffer(16)]],\n"
"    device const float *mat_h_r            [[buffer(17)]],\n"
"    device const float *spec_h_g           [[buffer(18)]],\n"
"    constant PyroParams &p                 [[buffer(19)]],\n"
"    uint e                                 [[thread_position_in_grid]])\n"
"{\n"
"    ht1d_pyro_impl<16u>(tmp_all, dtmp_all, rho_all, rho_dot_all, x_all, dx_old_all,\n"
"                        line_dyn, layer_flt, layer_int, out_flux, ks_all, rcs_all,\n"
"                        line_meta, surf_info, matl_info, mat_k_s, mat_c_s, mat_h_r, spec_h_g, p, e);\n"
"}\n"
"\n"
"kernel void ht1d_pyro_crank_nicolson_64(\n"
"    device float *tmp_all                  [[buffer(0)]],\n"
"    device float *dtmp_all                 [[buffer(1)]],\n"
"    device float *rho_all                  [[buffer(2)]],\n"
"    device float *rho_dot_all              [[buffer(3)]],\n"
"    device float *x_all                    [[buffer(4)]],\n"
"    device const float *dx_old_all         [[buffer(5)]],\n"
"    device float *line_dyn                 [[buffer(6)]],\n"
"    device float *layer_flt                [[buffer(7)]],\n"
"    device const uint *layer_int           [[buffer(8)]],\n"
"    device float *out_flux                 [[buffer(9)]],\n"
"    device float *ks_all                   [[buffer(10)]],\n"
"    device float *rcs_all                  [[buffer(11)]],\n"
"    device const PyroLineMeta *line_meta   [[buffer(12)]],\n"
"    device const PyroSurfInfo *surf_info   [[buffer(13)]],\n"
"    device const PyroMatlInfo *matl_info   [[buffer(14)]],\n"
"    device const float *mat_k_s            [[buffer(15)]],\n"
"    device const float *mat_c_s            [[buffer(16)]],\n"
"    device const float *mat_h_r            [[buffer(17)]],\n"
"    device const float *spec_h_g           [[buffer(18)]],\n"
"    constant PyroParams &p                 [[buffer(19)]],\n"
"    uint e                                 [[thread_position_in_grid]])\n"
"{\n"
"    ht1d_pyro_impl<64u>(tmp_all, dtmp_all, rho_all, rho_dot_all, x_all, dx_old_all,\n"
"                        line_dyn, layer_flt, layer_int, out_flux, ks_all, rcs_all,\n"
"                        line_meta, surf_info, matl_info, mat_k_s, mat_c_s, mat_h_r, spec_h_g, p, e);\n"
"}\n";

// Phase 3C: Metal 4 Lagrangian Sprinkler & Suppression Droplet Kernels
static NSString *const kFdsPartShaderSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"#define PART_MAX_SPEC 16u\n"
"#define PART_MAX_PRIM 32u\n"
"\n"
"struct PartLpcInfo {\n"
"    uint  drag_law, breakup, evap_model, array_idx;\n"
"    int   z_idx, y_idx, cond_idx, _pad0;\n"
"    float density, kill_radius, user_drag_coef, pri_bu_time;\n"
"    float pri_bu_fac, dense_vf, surf_tens, adjust_evap;\n"
"    float htc_gas, mtc_gas, _pad1, _pad2;\n"
"};\n"
"\n"
"struct PartEvapSpecInfo {\n"
"    uint  is_evap, y_idx;\n"
"    int   cond_idx, _pad0;\n"
"    float tmp_melt, tmp_v, mw_drop, _pad1;\n"
"};\n"
"\n"
"struct PartSpecGlobal {\n"
"    float mw_z[PART_MAX_SPEC];\n"
"    float rcon_z[PART_MAX_SPEC];\n"
"    float mw_prim[PART_MAX_PRIM];\n"
"    float z2y[PART_MAX_PRIM * PART_MAX_SPEC];\n"
"};\n"
"\n"
"struct PartMoveParams {\n"
"    uint  n_elig, ibar, jbar, kbar;\n"
"    uint  nx_g, ny_g, nz_g, n_tot;\n"
"    uint  nx_p, ny_p, nz_p, n_pad;\n"
"    uint  nx_u, ny_v, _pad2, _pad3;\n"
"    uint  n_tracked_species, i_max_temp, tab_stride, n_zone;\n"
"    uint  n_lp_arr, near_wall_interp, particle_drag, particle_cfl;\n"
"    int   ci_lo, ci_hi, cj_lo, cj_hi, ck_lo, ck_hi;\n"
"    uint  off_x, off_y, off_z, off_xc, off_yc, off_zc;\n"
"    uint  off_dx, off_dy, off_dz, off_dxn, off_dyn, off_dzn;\n"
"    uint  off_rdx, off_rdy, off_rdz, off_rrn;\n"
"    uint  off_ci, off_cj, off_ck, _pad0;\n"
"    float xs, ys, zs, rdxint, rdyint, rdzint;\n"
"    float dt, t_cur, t_span, gx, gy, gz, tmp_min, _pad1;\n"
"};\n"
"\n"
"struct PartEvapParams {\n"
"    uint  n_occ, n_elig, z_idx, n_tracked_species;\n"
"    uint  n_species, i_max_temp, tab_stride, particle_cfl;\n"
"    float dt, p_stp, r0, tmpa;\n"
"    float tmp_min, sphere_film_fac, dy_min_blow, _pad0;\n"
"};\n"
"\n"
"inline void part_get_ijk(\n"
"    float px, float py, float pz,\n"
"    device const float *gf, constant PartMoveParams &p,\n"
"    thread float &xi, thread float &yj, thread float &zk,\n"
"    thread int &ii, thread int &jj, thread int &kk)\n"
"{\n"
"    int idx_i = clamp((int)floor((px - p.xs) * p.rdxint), p.ci_lo, p.ci_hi) - p.ci_lo;\n"
"    int idx_j = clamp((int)floor((py - p.ys) * p.rdyint), p.cj_lo, p.cj_hi) - p.cj_lo;\n"
"    int idx_k = clamp((int)floor((pz - p.zs) * p.rdzint), p.ck_lo, p.ck_hi) - p.ck_lo;\n"
"    xi = gf[p.off_ci + (uint)idx_i];\n"
"    yj = gf[p.off_cj + (uint)idx_j];\n"
"    zk = gf[p.off_ck + (uint)idx_k];\n"
"    ii = (int)floor(xi + 1.0f);\n"
"    jj = (int)floor(yj + 1.0f);\n"
"    kk = (int)floor(zk + 1.0f);\n"
"}\n"
"\n"
"inline float part_eval_axis_tlw(\n"
"    uint axis, int il, int jl, int kl,\n"
"    int iig_old, int jjg_old, int kkg_old,\n"
"    float px, float py, float pz, uchar wmask,\n"
"    device const float *vel, device const float *gf,\n"
"    constant PartMoveParams &p, thread float *wgt_out)\n"
"{\n"
"    device const float *xf = (axis == 0u) ? (gf + p.off_x)  : (gf + p.off_xc);\n"
"    device const float *yf = (axis == 1u) ? (gf + p.off_y)  : (gf + p.off_yc);\n"
"    device const float *zf = (axis == 2u) ? (gf + p.off_z)  : (gf + p.off_zc);\n"
"    device const float *xg = gf + p.off_x;\n"
"    device const float *yg = gf + p.off_y;\n"
"    device const float *zg = gf + p.off_z;\n"
"\n"
"    float P = (px - xf[il]) / (xf[il + 1] - xf[il]);\n"
"    float R = (py - yf[jl]) / (yf[jl + 1] - yf[jl]);\n"
"    float S = (pz - zf[kl]) / (zf[kl + 1] - zf[kl]);\n"
"\n"
"    float vc[8];\n"
"    uint sx = (axis == 0u) ? p.nx_u : p.nx_g;\n"
"    uint sy = (axis == 1u) ? p.ny_v : p.ny_g;\n"
"    uint sk = sx * sy;\n"
"    int ioff = (axis == 0u) ? (il + 1) : il;\n"
"    int joff = (axis == 1u) ? (jl + 1) : jl;\n"
"    int koff = (axis == 2u) ? (kl + 1) : kl;\n"
"    for (uint dk = 0u; dk < 2u; ++dk) {\n"
"        uint kb = (uint)(koff + (int)dk) * sk;\n"
"        for (uint dj = 0u; dj < 2u; ++dj) {\n"
"            uint jb = kb + (uint)(joff + (int)dj) * sx;\n"
"            vc[0u + dj * 2u + dk * 4u] = vel[jb + (uint)ioff];\n"
"            vc[1u + dj * 2u + dk * 4u] = vel[jb + (uint)(ioff + 1)];\n"
"        }\n"
"    }\n"
"\n"
"    if (p.near_wall_interp != 0u) {\n"
"        if (axis != 0u && iig_old > il && (wmask & 2u)) {\n"
"            float bx = xg[iig_old - 1];\n"
"            P = (px - bx) / (xf[il + 1] - bx);\n"
"            vc[0] = 0.0f; vc[2] = 0.0f; vc[4] = 0.0f; vc[6] = 0.0f;\n"
"        }\n"
"        if (axis != 0u && iig_old == il && (wmask & 1u)) {\n"
"            float bx = xg[iig_old];\n"
"            P = (px - xf[il]) / (bx - xf[il]);\n"
"            vc[1] = 0.0f; vc[3] = 0.0f; vc[5] = 0.0f; vc[7] = 0.0f;\n"
"        }\n"
"        if (axis != 1u && jjg_old > jl && (wmask & 8u)) {\n"
"            float by = yg[jjg_old - 1];\n"
"            R = (py - by) / (yf[jl + 1] - by);\n"
"            vc[0] = 0.0f; vc[1] = 0.0f; vc[4] = 0.0f; vc[5] = 0.0f;\n"
"        }\n"
"        if (axis != 1u && jjg_old == jl && (wmask & 4u)) {\n"
"            float by = yg[jjg_old];\n"
"            R = (py - yf[jl]) / (by - yf[jl]);\n"
"            vc[2] = 0.0f; vc[3] = 0.0f; vc[6] = 0.0f; vc[7] = 0.0f;\n"
"        }\n"
"        if (axis != 2u && kkg_old > kl && (wmask & 32u)) {\n"
"            float bz = zg[kkg_old - 1];\n"
"            S = (pz - bz) / (zf[kl + 1] - bz);\n"
"            vc[0] = 0.0f; vc[1] = 0.0f; vc[2] = 0.0f; vc[3] = 0.0f;\n"
"        }\n"
"        if (axis != 2u && kkg_old == kl && (wmask & 16u)) {\n"
"            float bz = zg[kkg_old];\n"
"            S = (pz - zf[kl]) / (bz - zf[kl]);\n"
"            vc[4] = 0.0f; vc[5] = 0.0f; vc[6] = 0.0f; vc[7] = 0.0f;\n"
"        }\n"
"    } else {\n"
"        if (axis != 0u && iig_old > il  && ((wmask & 2u)  || iig_old == 1))            P = 1.0f;\n"
"        if (axis != 0u && iig_old == il && ((wmask & 1u)  || iig_old == (int)p.ibar))  P = 0.0f;\n"
"        if (axis != 1u && jjg_old > jl  && ((wmask & 8u)  || jjg_old == 1))            R = 1.0f;\n"
"        if (axis != 1u && jjg_old == jl && ((wmask & 4u)  || jjg_old == (int)p.jbar))  R = 0.0f;\n"
"        if (axis != 2u && kkg_old > kl  && ((wmask & 32u) || kkg_old == 1))            S = 1.0f;\n"
"        if (axis != 2u && kkg_old == kl && ((wmask & 16u) || kkg_old == (int)p.kbar))  S = 0.0f;\n"
"    }\n"
"\n"
"    float PP = 1.0f - P, RR = 1.0f - R, SS = 1.0f - S;\n"
"    wgt_out[0] = PP * RR * SS;\n"
"    wgt_out[1] = P  * RR * SS;\n"
"    wgt_out[2] = PP * R  * SS;\n"
"    wgt_out[3] = P  * R  * SS;\n"
"    wgt_out[4] = PP * RR * S;\n"
"    wgt_out[5] = P  * RR * S;\n"
"    wgt_out[6] = PP * R  * S;\n"
"    wgt_out[7] = P  * R  * S;\n"
"    float acc = 0.0f;\n"
"    for (uint m = 0u; m < 8u; ++m) acc = fma(vc[m], wgt_out[m], acc);\n"
"    return acc;\n"
"}\n"
"\n"
"inline void part_scatter_drag(\n"
"    uint axis, int il, int jl, int kl, float lp_force,\n"
"    thread const float *wgt, device const float *gf,\n"
"    constant PartMoveParams &p, device atomic_float *fv_d)\n"
"{\n"
"    if (fabs(lp_force) <= 1.0e-30f) return;\n"
"    device const float *dx1 = (axis == 0u) ? (gf + p.off_dxn) : (gf + p.off_dx);\n"
"    device const float *dx2 = (axis == 1u) ? (gf + p.off_dyn) : (gf + p.off_dy);\n"
"    device const float *dx3 = (axis == 2u) ? (gf + p.off_dzn) : (gf + p.off_dz);\n"
"    float sum_vw = 0.0f;\n"
"    for (uint dk = 0u; dk < 2u; ++dk) {\n"
"        float d3 = dx3[kl + (int)dk];\n"
"        for (uint dj = 0u; dj < 2u; ++dj) {\n"
"            float d23 = dx2[jl + (int)dj] * d3;\n"
"            sum_vw = fma(dx1[il]     * d23, wgt[0u + dj * 2u + dk * 4u], sum_vw);\n"
"            sum_vw = fma(dx1[il + 1] * d23, wgt[1u + dj * 2u + dk * 4u], sum_vw);\n"
"        }\n"
"    }\n"
"    float inv_sum = (sum_vw > 1.0e-12f) ? (-lp_force / sum_vw) : 0.0f;\n"
"    if (inv_sum == 0.0f) return;\n"
"    uint sk = p.nx_g * p.ny_g;\n"
"    for (uint dk = 0u; dk < 2u; ++dk) {\n"
"        uint kb = (uint)(kl + (int)dk) * sk;\n"
"        for (uint dj = 0u; dj < 2u; ++dj) {\n"
"            uint jb = kb + (uint)(jl + (int)dj) * p.nx_g;\n"
"            for (uint di = 0u; di < 2u; ++di) {\n"
"                float w = wgt[di + dj * 2u + dk * 4u];\n"
"                if (w > 0.0f) {\n"
"                    atomic_fetch_add_explicit(&fv_d[jb + (uint)(il + (int)di)], inv_sum * w, memory_order_relaxed);\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"inline float part_drag_coef(float re, uint drag_law, float kn) {\n"
"    if (re < 1.0e-12f) return 0.0f;\n"
"    if (drag_law == 0u) {\n"
"        if (re < 1.0f) {\n"
"            float cun = (kn > 0.0f) ? (1.0f + 1.257f * kn + 0.4f * kn * exp(-1.1f / kn)) : 1.0f;\n"
"            return 24.0f / (re * cun);\n"
"        } else if (re < 1000.0f) {\n"
"            return 24.0f * (0.85f + 0.15f * pow(re, 0.687f)) / re;\n"
"        } else {\n"
"            return 0.44f;\n"
"        }\n"
"    } else if (drag_law == 1u) {\n"
"        if (re <= 1.0f) return 10.0f / pow(re, 0.8f);\n"
"        if (re < 1000.0f) return 10.0f * (0.6f + 0.4f * pow(re, 0.8f)) / re;\n"
"        return 1.0f;\n"
"    }\n"
"    return 1.0f;\n"
"}\n"
"\n"
"inline float part_shape_deform(float re, float we, float c_drag) {\n"
"    if (we <= 2.0f) return c_drag;\n"
"    float were02 = we * pow(re, 0.2f);\n"
"    float dc_star = 0.0038f * were02 + 3.0e-5f * were02 * were02 + 9.0e-7f * were02 * were02 * were02;\n"
"    float fsn = 1.0f + 0.15f * pow(re, 0.687f);\n"
"    float cd_new = (1.0f / (3.0f * re)) * (dc_star * (8.0f * re + 72.0f - 72.0f * fsn) + 72.0f * fsn);\n"
"    cd_new = max(c_drag, min(8.0f / 3.0f, cd_new));\n"
"    float E = 1.0f - 0.75f * tanh(0.07f * we);\n"
"    return cd_new * pow(E, -2.0f / 3.0f);\n"
"}\n"
"\n"
"kernel void part_move_gas_3d(\n"
"    device float *p_flt                      [[buffer(0)]],\n"
"    device int   *p_int                      [[buffer(1)]],\n"
"    device float *p_out                      [[buffer(2)]],\n"
"    device int   *p_stat                     [[buffer(3)]],\n"
"    device atomic_float *fvx_d               [[buffer(4)]],\n"
"    device atomic_float *fvy_d               [[buffer(5)]],\n"
"    device atomic_float *fvz_d               [[buffer(6)]],\n"
"    device const float *u_f                  [[buffer(7)]],\n"
"    device const float *v_f                  [[buffer(8)]],\n"
"    device const float *w_f                  [[buffer(9)]],\n"
"    device const float *rho_f                [[buffer(10)]],\n"
"    device const float *tmp_f                [[buffer(11)]],\n"
"    device const float *zz_f                 [[buffer(12)]],\n"
"    device const float *mursqmw_tab          [[buffer(13)]],\n"
"    device const float *rsq_mw               [[buffer(14)]],\n"
"    device const float *gf                   [[buffer(15)]],\n"
"    device const int   *cell_index           [[buffer(16)]],\n"
"    device const uchar *wall_mask            [[buffer(17)]],\n"
"    device const int   *pzone                [[buffer(18)]],\n"
"    device const float *pbar                 [[buffer(19)]],\n"
"    device const float *avg_drop_den         [[buffer(20)]],\n"
"    device const PartLpcInfo *lpc_arr        [[buffer(21)]],\n"
"    constant PartMoveParams &p               [[buffer(22)]],\n"
"    uint e                                   [[thread_position_in_grid]])\n"
"{\n"
"    if (e >= p.n_elig) return;\n"
"    uint fb = e * 12u, ib = e * 4u, ob = e * 8u;\n"
"    float x0    = p_flt[fb + 0u], y0 = p_flt[fb + 1u], z0 = p_flt[fb + 2u];\n"
"    float u0    = p_flt[fb + 3u], v0 = p_flt[fb + 4u], w0 = p_flt[fb + 5u];\n"
"    float r_d   = p_flt[fb + 6u], mass = p_flt[fb + 7u];\n"
"    float pwt   = p_flt[fb + 8u], rvc0 = p_flt[fb + 9u];\n"
"    float m_dot = p_flt[fb + 10u], t_ins = p_flt[fb + 11u];\n"
"    uint  cls   = (uint)p_int[ib + 0u];\n"
"    int   iig0  = p_int[ib + 1u], jjg0 = p_int[ib + 2u], kkg0 = p_int[ib + 3u];\n"
"    PartLpcInfo lpc = lpc_arr[cls];\n"
"\n"
"    float dx0 = gf[p.off_dx + (uint)iig0];\n"
"    float dy0 = gf[p.off_dy + (uint)jjg0];\n"
"    float dz0 = gf[p.off_dz + (uint)kkg0];\n"
"    float dt_cfl = min(dx0 / (fabs(u0) + 1.0e-12f), min(dy0 / (fabs(v0) + 1.0e-12f), dz0 / (fabs(w0) + 1.0e-12f)));\n"
"    uint n_iter = max(1u, (uint)ceil(p.dt / (0.90f * dt_cfl)));\n"
"    if (n_iter > 8u) { p_stat[e] = 1; return; }\n"
"    float dt_p = p.dt / (float)n_iter;\n"
"    uint sk = p.nx_g * p.ny_g;\n"
"    float a_drag = 3.141592653589793f * r_d * r_d;\n"
"\n"
"    // For n_iter > 1, pass 0 dry-runs to guarantee zero partial drag commit if any substep hits a wall\n"
"    uint n_passes = (n_iter == 1u) ? 1u : 2u;\n"
"    float px = x0, py = y0, pz = z0, pu = u0, pv = v0, pw = w0, rvc = rvc0;\n"
"    float dx_acc = 0.0f, dy_acc = 0.0f, dz_acc = 0.0f;\n"
"    int iig = iig0, jjg = jjg0, kkg = kkg0;\n"
"    float acc_x_tot = 0.0f, acc_y_tot = 0.0f, acc_z_tot = 0.0f;\n"
"    float c_drag_last = 0.0f, re_last = 0.0f, utang_last = 0.0f, max_cfl = 0.0f;\n"
"\n"
"    for (uint pass = 0u; pass < n_passes; ++pass) {\n"
"        bool commit_drag = (pass == n_passes - 1u) && (p.particle_drag != 0u);\n"
"        px = x0; py = y0; pz = z0; pu = u0; pv = v0; pw = w0; rvc = rvc0;\n"
"        dx_acc = 0.0f; dy_acc = 0.0f; dz_acc = 0.0f;\n"
"        acc_x_tot = 0.0f; acc_y_tot = 0.0f; acc_z_tot = 0.0f; max_cfl = 0.0f;\n"
"\n"
"        for (uint it = 0u; it < n_iter; ++it) {\n"
"            float xi, yj, zk;\n"
"            int iig_old, jjg_old, kkg_old;\n"
"            part_get_ijk(px, py, pz, gf, p, xi, yj, zk, iig_old, jjg_old, kkg_old);\n"
"            if (iig_old < 1 || iig_old > (int)p.ibar || jjg_old < 1 || jjg_old > (int)p.jbar || kkg_old < 1 || kkg_old > (int)p.kbar) {\n"
"                p_stat[e] = 1; return;\n"
"            }\n"
"            uint gi_old = (uint)iig_old + (uint)jjg_old * p.nx_g + (uint)kkg_old * sk;\n"
"            uchar wm = wall_mask[gi_old];\n"
"            if ((wm & 64u) != 0u || (wm & 128u) != 0u) { p_stat[e] = 1; return; }\n"
"            int ic_old = cell_index[gi_old];\n"
"\n"
"            int iix = (int)floor(xi + 0.5f);\n"
"            int jjy = (int)floor(yj + 0.5f);\n"
"            int kkz = (int)floor(zk + 0.5f);\n"
"            int il0 = (int)floor(xi), jl1 = (int)floor(yj), kl2 = (int)floor(zk);\n"
"            float wgt0[8], wgt1[8], wgt2[8];\n"
"            float ubar = part_eval_axis_tlw(0u, il0, jjy, kkz, iig_old, jjg_old, kkg_old, px, py, pz, wm, u_f, gf, p, wgt0);\n"
"            float vbar = part_eval_axis_tlw(1u, iix, jl1, kkz, iig_old, jjg_old, kkg_old, px, py, pz, wm, v_f, gf, p, wgt1);\n"
"            float wbar = part_eval_axis_tlw(2u, iix, jjy, kl2, iig_old, jjg_old, kkg_old, px, py, pz, wm, w_f, gf, p, wgt2);\n"
"\n"
"            uint pi_old = (uint)(iig_old + 1) + (uint)(jjg_old + 1) * p.nx_p + (uint)(kkg_old + 1) * (p.nx_p * p.ny_p);\n"
"            float rho_g = rho_f[pi_old];\n"
"            float urel = pu - ubar, vrel = pv - vbar, wrel = pw - wbar;\n"
"            float qrel = sqrt(urel * urel + vrel * vrel + wrel * wrel);\n"
"            utang_last = qrel;\n"
"\n"
"            float c_drag = lpc.user_drag_coef;\n"
"            float re = 0.0f;\n"
"            if (lpc.drag_law != 2u) {\n"
"                float tmp_g = max(p.tmp_min, tmp_f[pi_old]);\n"
"                int it_ni = clamp((int)rint(tmp_g), 0, (int)p.i_max_temp);\n"
"                float mu_num = 0.0f, mu_den = 0.0f;\n"
"                for (uint n = 0u; n < p.n_tracked_species; ++n) {\n"
"                    float zn = zz_f[n * p.n_pad + pi_old];\n"
"                    mu_num = fma(mursqmw_tab[n * p.tab_stride + (uint)it_ni], zn, mu_num);\n"
"                    mu_den = fma(rsq_mw[n], zn, mu_den);\n"
"                }\n"
"                float mu_film = mu_num / mu_den;\n"
"                re = rho_g * qrel * 2.0f * r_d / mu_film;\n"
"                float kn = 0.0f;\n"
"                if (re < 1.0f) {\n"
"                    int pz_i = clamp(pzone[gi_old], 0, (int)p.n_zone);\n"
"                    float pb = pbar[(uint)pz_i * p.nz_g + (uint)kkg_old];\n"
"                    kn = mu_film * sqrt(1.5707963267948966f / (pb * rho_g)) / (2.0f * r_d);\n"
"                }\n"
"                c_drag = part_drag_coef(re, lpc.drag_law, kn);\n"
"                if ((p.t_cur - t_ins) < lpc.pri_bu_time) {\n"
"                    c_drag *= lpc.pri_bu_fac;\n"
"                } else {\n"
"                    float wake_vel = 1.0f;\n"
"                    if (p.n_lp_arr > 0u && lpc.array_idx < p.n_lp_arr) {\n"
"                        float dvf = min(1.0f, avg_drop_den[lpc.array_idx * p.n_tot + gi_old] / lpc.density);\n"
"                        if (dvf > lpc.dense_vf) {\n"
"                            float lodm = max(1.0e-12f, pow(3.141592653589793f / (6.0f * dvf), 1.0f / 3.0f) - 0.5f);\n"
"                            float relod = re / (16.0f * lodm);\n"
"                            float erel = exp(-relod);\n"
"                            wake_vel = max(0.15f, 1.0f - 0.5f * c_drag * (1.0f - erel));\n"
"                            c_drag = c_drag * wake_vel * (1.0f + (relod / lodm) * erel);\n"
"                        }\n"
"                    }\n"
"                    if (lpc.breakup != 0u) {\n"
"                        float wv = wake_vel * qrel;\n"
"                        float re_w = rho_g * wv * 2.0f * r_d / mu_film;\n"
"                        float we_g = rho_g * wv * wv * 2.0f * r_d / lpc.surf_tens;\n"
"                        c_drag = part_shape_deform(re_w, we_g, c_drag);\n"
"                        float t_bag = p.t_span, t_str = p.t_span;\n"
"                        if (we_g >= 12.0f) t_bag = 1.72f * 1.7321f * sqrt(lpc.density * r_d * r_d * r_d / (2.0f * lpc.surf_tens));\n"
"                        if (re_w > 0.0f && (we_g / sqrt(re_w)) >= 1.0f && wv > 0.0f) t_str = 1.7321f * (r_d / wv) * sqrt(lpc.density / rho_g);\n"
"                        if ((p.t_cur - t_ins) > min(t_bag, t_str)) { p_stat[e] = 1; return; }\n"
"                    }\n"
"                }\n"
"            }\n"
"            c_drag_last = c_drag; re_last = re;\n"
"\n"
"            float beta = 0.5f * rho_g * c_drag * a_drag * qrel / mass;\n"
"            float u_old = pu, v_old = pv, w_old = pw;\n"
"            float ax_i = 0.0f, ay_i = 0.0f, az_i = 0.0f;\n"
"            if (beta > 1.0e-12f) {\n"
"                float eb = exp(-beta * dt_p);\n"
"                float inv_b = 1.0f / beta;\n"
"                pu = ubar + (urel - p.gx * inv_b) * eb + p.gx * inv_b;\n"
"                pv = vbar + (vrel - p.gy * inv_b) * eb + p.gy * inv_b;\n"
"                pw = wbar + (wrel - p.gz * inv_b) * eb + p.gz * inv_b;\n"
"                float mpom = pwt * rvc / rho_g;\n"
"                float inv_dtp = 1.0f / dt_p;\n"
"                ax_i = mpom * (mass * ((u_old - pu) * inv_dtp + p.gx) + m_dot * urel);\n"
"                ay_i = mpom * (mass * ((v_old - pv) * inv_dtp + p.gy) + m_dot * vrel);\n"
"                az_i = mpom * (mass * ((w_old - pw) * inv_dtp + p.gz) + m_dot * wrel);\n"
"            } else {\n"
"                pu = u_old + dt_p * p.gx;\n"
"                pv = v_old + dt_p * p.gy;\n"
"                pw = w_old + dt_p * p.gz;\n"
"            }\n"
"            dx_acc += 0.5f * dt_p * (pu + u_old);\n"
"            dy_acc += 0.5f * dt_p * (pv + v_old);\n"
"            dz_acc += 0.5f * dt_p * (pw + w_old);\n"
"            px = x0 + dx_acc;\n"
"            py = y0 + dy_acc;\n"
"            pz = z0 + dz_acc;\n"
"            if (p.particle_cfl != 0u) {\n"
"                float cfl_i = max(fabs(pu) * gf[p.off_rdx + (uint)iig_old],\n"
"                              max(fabs(pv) * gf[p.off_rdy + (uint)jjg_old],\n"
"                                  fabs(pw) * gf[p.off_rdz + (uint)kkg_old]));\n"
"                max_cfl = max(max_cfl, cfl_i);\n"
"            }\n"
"\n"
"            // Check new cell for solid/boundary/exit before committing drag!\n"
"            float xi_n, yj_n, zk_n;\n"
"            part_get_ijk(px, py, pz, gf, p, xi_n, yj_n, zk_n, iig, jjg, kkg);\n"
"            if (iig < 1 || iig > (int)p.ibar || jjg < 1 || jjg > (int)p.jbar || kkg < 1 || kkg > (int)p.kbar) {\n"
"                p_stat[e] = 1; return;\n"
"            }\n"
"            uint gi_new = (uint)iig + (uint)jjg * p.nx_g + (uint)kkg * sk;\n"
"            int ic_new = cell_index[gi_new];\n"
"            if ((wall_mask[gi_new] & 64u) != 0u) { p_stat[e] = 1; return; }\n"
"            if (ic_old != 0 && ic_new != 0 && (iig != iig_old || jjg != jjg_old || kkg != kkg_old)) {\n"
"                p_stat[e] = 1; return;\n"
"            }\n"
"\n"
"            acc_x_tot += ax_i; acc_y_tot += ay_i; acc_z_tot += az_i;\n"
"            if (commit_drag) {\n"
"                float inv_rvc = 1.0f / rvc;\n"
"                part_scatter_drag(0u, il0, jjy, kkz, ax_i * inv_rvc, wgt0, gf, p, fvx_d);\n"
"                part_scatter_drag(1u, iix, jl1, kkz, ay_i * inv_rvc, wgt1, gf, p, fvy_d);\n"
"                part_scatter_drag(2u, iix, jjy, kl2, az_i * inv_rvc, wgt2, gf, p, fvz_d);\n"
"            }\n"
"            rvc = gf[p.off_rdx + (uint)iig] * gf[p.off_rrn + (uint)iig] * gf[p.off_rdy + (uint)jjg] * gf[p.off_rdz + (uint)kkg];\n"
"        }\n"
"    }\n"
"\n"
"    // Write high-precision displacement (dx, dy, dz) for FP64 accumulation on host (GPU-H7)\n"
"    p_flt[fb + 0u] = dx_acc; p_flt[fb + 1u] = dy_acc; p_flt[fb + 2u] = dz_acc;\n"
"    p_flt[fb + 3u] = pu; p_flt[fb + 4u] = pv; p_flt[fb + 5u] = pw;\n"
"    p_flt[fb + 9u] = rvc;\n"
"    p_int[ib + 1u] = iig; p_int[ib + 2u] = jjg; p_int[ib + 3u] = kkg;\n"
"    p_out[ob + 0u] = acc_x_tot; p_out[ob + 1u] = acc_y_tot; p_out[ob + 2u] = acc_z_tot;\n"
"    p_out[ob + 3u] = c_drag_last; p_out[ob + 4u] = re_last; p_out[ob + 5u] = utang_last;\n"
"    p_out[ob + 6u] = max_cfl; p_out[ob + 7u] = 0.0f;\n"
"    p_stat[e] = 0;\n"
"}\n"
"\n"
"// ---------------- Phase 3C-2: Cell-Bucketed Race-Free Evaporation ----------------\n"
"inline float part_interp_tab(device const float *tab, uint base, float T, uint i_max_temp) {\n"
"    if (T <= 0.0f) return tab[base];\n"
"    if (T >= (float)i_max_temp) return tab[base + i_max_temp];\n"
"    uint it = (uint)T;\n"
"    float fr = T - (float)it;\n"
"    float v0 = tab[base + it];\n"
"    return fma(fr, tab[base + it + 1u] - v0, v0);\n"
"}\n"
"\n"
"inline float part_get_cpbar_interp(thread const float *zz, float T, uint ns, uint i_max_temp, uint stride, device const float *cpbar_tab) {\n"
"    int it = clamp((int)T, 0, (int)i_max_temp - 1);\n"
"    float dt = T - (float)it;\n"
"    float c0 = 0.0f, c1 = 0.0f;\n"
"    for (uint n = 0u; n < ns; ++n) {\n"
"        uint off = n * stride + (uint)it;\n"
"        c0 = fma(cpbar_tab[off],      zz[n], c0);\n"
"        c1 = fma(cpbar_tab[off + 1u], zz[n], c1);\n"
"    }\n"
"    return fma(dt, c1 - c0, c0);\n"
"}\n"
"\n"
"inline float part_get_enthalpy_gas(thread const float *zz, float T, uint ns, uint i_max_temp, uint stride,\n"
"                                   device const float *cpbar_tab, device const float *cpz_tab) {\n"
"    if (T >= (float)i_max_temp) {\n"
"        float h0 = 0.0f, cp = 0.0f;\n"
"        for (uint n = 0u; n < ns; ++n) {\n"
"            uint off = n * stride + i_max_temp;\n"
"            h0 = fma(cpbar_tab[off], zz[n], h0);\n"
"            cp = fma(cpz_tab[off],   zz[n], cp);\n"
"        }\n"
"        return h0 * (float)i_max_temp + cp * (T - (float)i_max_temp);\n"
"    }\n"
"    return part_get_cpbar_interp(zz, max(0.0f, T), ns, i_max_temp, stride, cpbar_tab) * T;\n"
"}\n"
"\n"
"inline float part_get_enthalpy_z(uint z, float T, uint i_max_temp, uint stride,\n"
"                                 device const float *cpbar_tab, device const float *cpz_tab) {\n"
"    if (T >= (float)i_max_temp) {\n"
"        uint off = z * stride + i_max_temp;\n"
"        return cpbar_tab[off] * (float)i_max_temp + cpz_tab[off] * (T - (float)i_max_temp);\n"
"    }\n"
"    int it = clamp((int)T, 0, (int)i_max_temp - 1);\n"
"    uint off = z * stride + (uint)it;\n"
"    float c0 = cpbar_tab[off];\n"
"    return fma(T - (float)it, cpbar_tab[off + 1u] - c0, c0) * T;\n"
"}\n"
"\n"
"inline float part_get_cpbar_ni(thread const float *zz, float T, uint ns, uint i_max_temp, uint stride, device const float *cpbar_tab) {\n"
"    int it = clamp((int)rint(T), 0, (int)i_max_temp);\n"
"    float c = 0.0f;\n"
"    for (uint n = 0u; n < ns; ++n) c = fma(cpbar_tab[n * stride + (uint)it], zz[n], c);\n"
"    return c;\n"
"}\n"
"\n"
"inline void part_get_equil(\n"
"    float mw, float tmp_l, float pres_in, float p_stp, float r0,\n"
"    uint i_max_temp, uint hv_base, device const float *hv_tabs,\n"
"    thread float &h_v, thread float &h_v_eff, thread float &t_boil_eff, thread float &x_eq)\n"
"{\n"
"    // Match Fortran GET_EQUIL_DATA assumed-shape 1-based slice of H_V(0:I_MAX_TEMP)\n"
"    int i_l = clamp((int)rint(tmp_l) - 1, 0, (int)i_max_temp - 1);\n"
"    int i_b = clamp((int)rint(t_boil_eff) - 1, 0, (int)i_max_temp - 1);\n"
"    h_v = hv_tabs[hv_base + (uint)i_l];\n"
"    h_v_eff = hv_tabs[hv_base + (uint)i_b];\n"
"    float dhor = h_v_eff * mw / r0;\n"
"    t_boil_eff = max(0.0f, dhor * t_boil_eff / (dhor - t_boil_eff * log(pres_in / p_stp) + 1.0e-12f));\n"
"    int i_b2 = clamp((int)rint(t_boil_eff) - 1, 0, (int)i_max_temp - 1);\n"
"    h_v_eff = 0.5f * (h_v + hv_tabs[hv_base + (uint)i_b2]);\n"
"    x_eq = min(1.0f, exp((h_v_eff * mw / r0) * (1.0f / t_boil_eff - 1.0f / tmp_l)));\n"
"}\n"
"\n"
"inline float part_f_b(float b) {\n"
"    return (b <= 0.0f) ? 1.0f : (pow(1.0f + b, 0.7f) * log(1.0f + b) / b);\n"
"}\n"
"\n"
"kernel void part_evap_cell_3d(\n"
"    device const float *c_in                 [[buffer(0)]],\n"
"    device float *c_zz                       [[buffer(1)]],\n"
"    device const uint *c_ptr                 [[buffer(2)]],\n"
"    device float *c_out                      [[buffer(3)]],\n"
"    device int   *c_stat                     [[buffer(4)]],\n"
"    device const float *d_in                 [[buffer(5)]],\n"
"    device const uint  *d_int                [[buffer(6)]],\n"
"    device float *d_out                      [[buffer(7)]],\n"
"    device const float *dz_tab               [[buffer(8)]],\n"
"    device const float *hsens_tab            [[buffer(9)]],\n"
"    device const float *cpz_tab              [[buffer(10)]],\n"
"    device const float *cpbar_tab            [[buffer(11)]],\n"
"    device const float *krsqmw_tab           [[buffer(12)]],\n"
"    device const float *mursqmw_tab          [[buffer(13)]],\n"
"    device const float *rsq_mw               [[buffer(14)]],\n"
"    device const float *mwr_z                [[buffer(15)]],\n"
"    device const float *hv_tabs              [[buffer(16)]],\n"
"    device const float *cpl_tabs             [[buffer(17)]],\n"
"    device const float *cpl_cumsum           [[buffer(18)]],\n"
"    device const float *cplbar_tabs          [[buffer(19)]],\n"
"    device const PartLpcInfo *lpc_arr        [[buffer(20)]],\n"
"    device const PartSpecGlobal *sglob       [[buffer(21)]],\n"
"    device const PartEvapSpecInfo *evap_arr  [[buffer(22)]],\n"
"    constant PartEvapParams &p               [[buffer(23)]],\n"
"    uint oc                                  [[thread_position_in_grid]])\n"
"{\n"
"    if (oc >= p.n_occ) return;\n"
"    uint cb = oc * 12u;\n"
"    uint ns = p.n_tracked_species;\n"
"    uint z_idx = p.z_idx;\n"
"    PartEvapSpecInfo ev = evap_arr[z_idx];\n"
"    uint y_idx = ev.y_idx;\n"
"    uint tab_base = z_idx * p.tab_stride;\n"
"    float mw_drop = ev.mw_drop;\n"
"    float tmp_melt = ev.tmp_melt;\n"
"    int i_melt = (int)tmp_melt;\n"
"\n"
"    float rho_g = c_in[cb + 0u];\n"
"    float tmp_g = c_in[cb + 1u];\n"
"    float u2    = c_in[cb + 2u];\n"
"    float v2    = c_in[cb + 3u];\n"
"    float w2    = c_in[cb + 4u];\n"
"    float pb    = c_in[cb + 5u];\n"
"    float qr_oa = c_in[cb + 6u];\n"
"    float mvap_tot = c_in[cb + 7u];\n"
"\n"
"    float zz_loc[PART_MAX_SPEC];\n"
"    for (uint n = 0u; n < ns; ++n) zz_loc[n] = c_zz[oc * ns + n];\n"
"\n"
"    float d_src_add = 0.0f, m_ppp_add = 0.0f;\n"
"    float q3_add = 0.0f, q4_add = 0.0f, q8_add = 0.0f, mdot_z_add = 0.0f, uvwmax_c = 0.0f;\n"
"    float inv_dt = 1.0f / p.dt;\n"
"    uint k_start = c_ptr[oc], k_end = c_ptr[oc + 1u];\n"
"\n"
"    for (uint k = k_start; k < k_end; ++k) {\n"
"        uint db = k * 8u, dob = k * 6u;\n"
"        float pu       = d_in[db + 0u], pv = d_in[db + 1u], pw = d_in[db + 2u];\n"
"        float r_drop   = d_in[db + 3u], wgt = d_in[db + 4u], rvc = d_in[db + 5u];\n"
"        float tmp_drop = d_in[db + 6u], b_num = d_in[db + 7u];\n"
"        PartLpcInfo lpc = lpc_arr[d_int[k]];\n"
"        float ftpr = 4.1887902047863905f * lpc.density;\n"
"        float m_drop = ftpr * r_drop * r_drop * r_drop;\n"
"        float m_dot_g_pp = 0.0f;\n"
"        float vel = sqrt((u2 - pu) * (u2 - pu) + (v2 - pv) * (v2 - pv) + (w2 - pw) * (w2 - pw));\n"
"\n"
"        float dt_sub = p.dt, dt_sum = 0.0f;\n"
"        uint sub_guard = 0u;\n"
"        while (dt_sum < p.dt && sub_guard < 512u) {\n"
"            ++sub_guard;\n"
"            if (r_drop <= lpc.kill_radius) break;\n"
"            float tmp_g_c = max(p.tmp_min, tmp_g);\n"
"\n"
"            // Primitive species mass fractions & MW_RATIO\n"
"            float y_gas = 0.0f;\n"
"            float mw_inv_sum = 0.0f;\n"
"            for (uint ys = 0u; ys < p.n_species; ++ys) {\n"
"                float yv = 0.0f;\n"
"                for (uint n = 0u; n < ns; ++n) yv = fma(sglob->z2y[ys * PART_MAX_SPEC + n], zz_loc[n], yv);\n"
"                if (ys == y_idx) y_gas = yv;\n"
"                else mw_inv_sum += yv / sglob->mw_prim[ys];\n"
"            }\n"
"            float y_gas_raw = y_gas;\n"
"            if (ev.cond_idx >= 0) y_gas -= zz_loc[(uint)ev.cond_idx];\n"
"\n"
"            float mw_ratio;\n"
"            if (fabs(y_gas_raw - 1.0f) > 1.0e-12f && mw_inv_sum > 1.0e-12f) {\n"
"                mw_ratio = ((1.0f - y_gas_raw) / mw_inv_sum) / mw_drop;\n"
"            } else {\n"
"                mw_ratio = sglob->mw_z[0] / mw_drop;\n"
"            }\n"
"            float inv_mw_gas = 0.0f;\n"
"            for (uint n = 0u; n < ns; ++n) inv_mw_gas = fma(mwr_z[n], zz_loc[n], inv_mw_gas);\n"
"            float mw_gas = 1.0f / inv_mw_gas;\n"
"\n"
"            m_drop = ftpr * r_drop * r_drop * r_drop;\n"
"            float t_boil_eff = ev.tmp_v;\n"
"            float h_v, h_v_a, x_drop;\n"
"            part_get_equil(mw_drop, tmp_drop, pb, p.p_stp, p.r0, p.i_max_temp, tab_base, hv_tabs,\n"
"                           h_v, h_v_a, t_boil_eff, x_drop);\n"
"            if (h_v < 0.0f) { c_stat[oc] = 1; return; }\n"
"            int i_boil = (int)t_boil_eff;\n"
"            int it_d = clamp((int)tmp_drop, 0, (int)p.i_max_temp - 1);\n"
"            int it_b = clamp(i_boil, 1, (int)p.i_max_temp);\n"
"            float dh_v_a_dt = (it_d < i_boil) ? (0.5f * (hv_tabs[tab_base + (uint)(it_d + 1)] - hv_tabs[tab_base + (uint)it_d]))\n"
"                                              : (0.5f * (hv_tabs[tab_base + (uint)it_b] - hv_tabs[tab_base + (uint)(it_b - 1)]));\n"
"\n"
"            float m_gas = rho_g / rvc;\n"
"            int it_g_ni = clamp((int)rint(tmp_g_c), 0, (int)p.i_max_temp);\n"
"            float cp_g = 0.0f;\n"
"            for (uint n = 0u; n < ns; ++n) cp_g = fma(cpz_tab[n * p.tab_stride + (uint)it_g_ni], zz_loc[n], cp_g);\n"
"            float h_g0_spec = part_get_enthalpy_gas(zz_loc, tmp_g_c, ns, p.i_max_temp, p.tab_stride, cpbar_tab, cpz_tab);\n"
"            float h_s_g_old = cp_g * tmp_g_c * m_gas;\n"
"\n"
"            float a_drop = 12.566370614359172f * r_drop * r_drop;\n"
"            float q_dot_rad = qr_oa * (0.25f * a_drop);\n"
"\n"
"            if (q_dot_rad * dt_sub > m_drop * h_v) {\n"
"                float m_vap_raw = m_drop;\n"
"                float q_rad = m_vap_raw * h_v;\n"
"                float m_vap = lpc.adjust_evap * m_vap_raw;\n"
"                float h_s_b = part_interp_tab(hsens_tab, z_idx * p.tab_stride, tmp_drop, p.i_max_temp);\n"
"                float h_s   = part_interp_tab(hsens_tab, z_idx * p.tab_stride, tmp_g_c,  p.i_max_temp);\n"
"                d_src_add += (mw_gas / mw_drop * m_vap / m_gas + (m_vap * (h_s_b - h_s)) / h_s_g_old) * wgt * inv_dt;\n"
"                m_ppp_add += m_vap * rvc * wgt * inv_dt;\n"
"                m_dot_g_pp += m_vap / (a_drop * p.dt);\n"
"                q8_add -= q_rad * wgt * inv_dt;\n"
"                q4_add += m_vap * h_s_b * wgt * inv_dt;\n"
"                q3_add += q_rad * wgt * inv_dt;\n"
"                mdot_z_add += (lpc.adjust_evap > 1.0e-30f) ? (wgt * m_vap * inv_dt / lpc.adjust_evap) : 0.0f;\n"
"                mvap_tot += wgt * m_vap;\n"
"                r_drop = 0.0f;\n"
"                m_drop = 0.0f;\n"
"                break;\n"
"            }\n"
"\n"
"            float c_drop = part_interp_tab(cpl_tabs,    tab_base, tmp_drop, p.i_max_temp);\n"
"            float h_l0   = part_interp_tab(cplbar_tabs, tab_base, tmp_drop, p.i_max_temp) * tmp_drop;\n"
"            float y_drop = x_drop / (mw_ratio + (1.0f - mw_ratio) * x_drop);\n"
"            if (y_drop > y_gas) b_num = (y_drop - y_gas) / max(p.dy_min_blow, 1.0f - y_drop);\n"
"\n"
"            float dhor = h_v_a * mw_drop / p.r0;\n"
"            float denom_mw = x_drop * (1.0f - mw_ratio) + mw_ratio;\n"
"            float dydt = (mw_ratio / (denom_mw * denom_mw)) *\n"
"                         (dhor * x_drop / (tmp_drop * tmp_drop) + (1.0f / t_boil_eff - 1.0f / tmp_drop) * dh_v_a_dt * mw_drop / p.r0);\n"
"\n"
"            // Exact GET_FILM_PROPERTIES (N_VAP = 1)\n"
"            float y_film = y_drop + p.sphere_film_fac * (y_gas - y_drop);\n"
"            float om_sf = 1.0f - y_film;\n"
"            float zz_film[PART_MAX_SPEC];\n"
"            if (om_sf < 1.0e-12f) {\n"
"                for (uint n = 0u; n < ns; ++n) zz_film[n] = 0.0f;\n"
"                zz_film[z_idx] = y_film;\n"
"            } else if (fabs(y_gas - 1.0f) < 1.0e-12f) {\n"
"                for (uint n = 0u; n < ns; ++n) zz_film[n] = 0.0f;\n"
"                zz_film[z_idx] = y_film;\n"
"                zz_film[0] = 1.0f - y_film;\n"
"            } else {\n"
"                float zf_sum = 0.0f;\n"
"                for (uint n = 0u; n < ns; ++n) { zz_film[n] = zz_loc[n]; zf_sum += zz_loc[n]; }\n"
"                if (y_film >= 1.0e-12f) {\n"
"                    float add_z = (y_film - y_gas) / om_sf;\n"
"                    zz_film[z_idx] += add_z;\n"
"                    zf_sum += add_z;\n"
"                }\n"
"                float inv_zfs = 1.0f / zf_sum;\n"
"                for (uint n = 0u; n < ns; ++n) zz_film[n] *= inv_zfs;\n"
"            }\n"
"            float tmp_film = tmp_drop + p.sphere_film_fac * (tmp_g_c - tmp_drop);\n"
"            int it_f = clamp((int)rint(tmp_film), 0, (int)p.i_max_temp);\n"
"            float mu_num = 0.0f, k_num = 0.0f, rsq_den = 0.0f, cp_film = 0.0f, r_film = 0.0f;\n"
"            for (uint n = 0u; n < ns; ++n) {\n"
"                float zf = zz_film[n];\n"
"                uint off = n * p.tab_stride + (uint)it_f;\n"
"                mu_num  = fma(mursqmw_tab[off], zf, mu_num);\n"
"                k_num   = fma(krsqmw_tab[off],  zf, k_num);\n"
"                rsq_den = fma(rsq_mw[n],        zf, rsq_den);\n"
"                cp_film = fma(cpz_tab[off],     zf, cp_film);\n"
"                r_film  = fma(sglob->rcon_z[n], zf, r_film);\n"
"            }\n"
"            float mu_film  = mu_num / rsq_den;\n"
"            float k_film   = k_num  / rsq_den;\n"
"            float d_film   = (y_film >= 1.0e-12f && zz_film[z_idx] > 1.0e-12f)\n"
"                             ? dz_tab[z_idx * p.tab_stride + (uint)it_f]\n"
"                             : dz_tab[(uint)clamp((int)rint(p.tmpa), 0, (int)p.i_max_temp)];\n"
"            float pr_film  = mu_film * cp_film / k_film;\n"
"            float rho_film = pb / (r_film * tmp_film);\n"
"            float sc_film  = mu_film / (rho_film * d_film);\n"
"\n"
"            // DROPLET_H_MASS_H_HEAT_GAS\n"
"            float sh_fac = 0.6f * pow(sc_film, 1.0f / 3.0f);\n"
"            float nu_fac = 0.6f * pow(pr_film, 1.0f / 3.0f);\n"
"            float length = 2.0f * r_drop;\n"
"            float re_l   = rho_film * vel * length / mu_film;\n"
"            float sr_re  = sqrt(re_l);\n"
"            float h_mass = 0.0f, h_heat = 0.0f;\n"
"            if (lpc.evap_model == 0u) {\n"
"                h_heat = (2.0f + nu_fac * sr_re) * k_film / length;\n"
"                if (y_drop > y_gas) h_mass = (2.0f + sh_fac * sr_re) * d_film / length;\n"
"            } else if (y_drop <= y_gas) {\n"
"                h_heat = (2.0f + nu_fac * sr_re) * k_film / length;\n"
"            } else if (lpc.evap_model == 1u) {\n"
"                float log1p_b_over_b = (fabs(b_num) < 1.0e-3f)\n"
"                                       ? (1.0f - b_num * (0.5f - b_num * (1.0f / 3.0f)))\n"
"                                       : (log(1.0f + b_num) / b_num);\n"
"                float inv_1my = 1.0f / max(p.dy_min_blow, 1.0f - y_drop);\n"
"                h_heat = (2.0f + nu_fac * sr_re) * log1p_b_over_b * k_film / length;\n"
"                h_mass = (2.0f + sh_fac * sr_re) * (log1p_b_over_b * inv_1my) * d_film / length;\n"
"            } else {\n"
"                float log1p_b_over_b = (fabs(b_num) < 1.0e-3f)\n"
"                                       ? (1.0f - b_num * (0.5f - b_num * (1.0f / 3.0f)))\n"
"                                       : (log(1.0f + b_num) / b_num);\n"
"                float inv_1my = 1.0f / max(p.dy_min_blow, 1.0f - y_drop);\n"
"                float fb_m = (lpc.evap_model == 3u) ? part_f_b(b_num) : 1.0f;\n"
"                h_mass = (2.0f + sh_fac * sr_re) * ((log1p_b_over_b * inv_1my) / fb_m) * d_film / length;\n"
"                float lewis = k_film / (rho_film * d_film * cp_film);\n"
"                float c_gd = cpz_tab[z_idx * p.tab_stride + (uint)it_f];\n"
"                float c_gf = 0.0f;\n"
"                for (uint n = 0u; n < ns; ++n) c_gf = fma(cpz_tab[n * p.tab_stride + (uint)it_f], zz_loc[n], c_gf);\n"
"                float theta = c_gd / (c_gf * lewis);\n"
"                float l1b = (fabs(b_num) < 1.0e-3f) ? (b_num * log1p_b_over_b) : log(1.0f + b_num);\n"
"                float x_t = theta * l1b;\n"
"                float b_t = (fabs(x_t) < 1.0e-3f)\n"
"                            ? (x_t * (1.0f + x_t * (0.5f + x_t * (1.0f / 6.0f))))\n"
"                            : (exp(x_t) - 1.0f);\n"
"                b_num = b_t;\n"
"                float log1p_bt_over_bt = (fabs(b_t) < 1.0e-3f)\n"
"                                         ? (1.0f - b_t * (0.5f - b_t * (1.0f / 3.0f)))\n"
"                                         : (x_t / b_t);\n"
"                float fb_t = (lpc.evap_model == 3u) ? part_f_b(b_t) : 1.0f;\n"
"                h_heat = (2.0f + nu_fac * sr_re) * (log1p_bt_over_bt / fb_t) * k_film / length;\n"
"            }\n"
"            if (lpc.htc_gas >= 0.0f) h_heat = lpc.htc_gas;\n"
"            if (lpc.mtc_gas >= 0.0f) h_mass = lpc.mtc_gas;\n"
"\n"
"            // 2x2 Implicit (TMP_G, TMP_DROP) solve (ARRAY_CASE = 1)\n"
"            float h1 = part_interp_tab(hsens_tab, z_idx * p.tab_stride, tmp_drop, p.i_max_temp);\n"
"            float h2 = part_interp_tab(hsens_tab, z_idx * p.tab_stride, tmp_g_c,  p.i_max_temp);\n"
"            float aghrho = a_drop * h_mass * rho_film /\n"
"                           (1.0f + 0.5f * rvc * dt_sub * a_drop * wgt * h_mass * rho_film * (1.0f - y_gas) / rho_g);\n"
"            float dtog = dt_sub * wgt / (m_gas * cp_g);\n"
"            float dtgog = 0.5f * dtog * a_drop * h_heat;\n"
"            float dahvhldy = dtog * aghrho * (h1 - h2) * (y_drop - y_gas);\n"
"            float dadydthvhl = 0.5f * dtog * aghrho * (h1 - h2) * dydt;\n"
"            float dtop = dt_sub / (m_drop * c_drop);\n"
"            float dtgop = 0.5f * dtop * a_drop * h_heat;\n"
"            float dadyhv = dtop * aghrho * h_v * (y_drop - y_gas);\n"
"            float dadydthv = 0.5f * dtop * aghrho * dydt * h_v;\n"
"\n"
"            float a1 = 1.0f + dtgog, b1 = -(dtgog + dadydthvhl);\n"
"            float a2 = -dtgop,       b2 = 1.0f + dtgop + dadydthv;\n"
"            float d1 = (1.0f - dtgog) * tmp_g_c + (dtgog - dadydthvhl) * tmp_drop + dahvhldy;\n"
"            float d2 = dtgop * tmp_g_c + (1.0f - dtgop + dadydthv) * tmp_drop - dadyhv + dtop * q_dot_rad;\n"
"            float tmp_drop_new = -(a2 * d1 - a1 * d2) / (a1 * b2 - b1 * a2);\n"
"            float tmp_g_new    = (d1 - b1 * tmp_drop_new) / a1;\n"
"\n"
"            float m_vap_raw = clamp(dt_sub * aghrho * (y_drop - y_gas + 0.5f * dydt * (tmp_drop_new - tmp_drop)), 0.0f, m_drop);\n"
"            float q_rad     = dt_sub * q_dot_rad;\n"
"            float q_con_gas = dt_sub * a_drop * h_heat * 0.5f * (tmp_g_c + tmp_g_new - tmp_drop - tmp_drop_new);\n"
"            float q_tot     = q_rad + q_con_gas;\n"
"            if (q_tot >= m_drop * h_v) m_vap_raw = m_drop;\n"
"\n"
"            if (m_vap_raw < m_drop) {\n"
"                tmp_drop_new = tmp_drop + (q_tot - m_vap_raw * h_v) / (c_drop * (m_drop - m_vap_raw));\n"
"                int it1 = clamp((int)rint(tmp_drop), 0, (int)p.i_max_temp);\n"
"                int it2 = clamp((int)rint(tmp_drop_new), i_melt, i_boil);\n"
"                if (it1 != it2) {\n"
"                    int lo = min(it1, it2), hi = max(it1, it2);\n"
"                    float s_hi = cpl_cumsum[tab_base + (uint)hi];\n"
"                    float s_lo = (lo > 0) ? cpl_cumsum[tab_base + (uint)(lo - 1)] : 0.0f;\n"
"                    float c_drop2 = (s_hi - s_lo) / (float)(hi - lo + 1);\n"
"                    tmp_drop_new = tmp_drop + (q_tot - m_vap_raw * h_v) / (c_drop2 * (m_drop - m_vap_raw));\n"
"                }\n"
"                if (tmp_drop_new < tmp_melt) {\n"
"                    tmp_drop_new = tmp_melt;\n"
"                } else if (tmp_drop_new > t_boil_eff) {\n"
"                    int lo = min(it1, i_boil), hi = max(it1, i_boil);\n"
"                    lo = clamp(lo, 0, (int)p.i_max_temp); hi = clamp(hi, 0, (int)p.i_max_temp);\n"
"                    float s_hi = cpl_cumsum[tab_base + (uint)hi];\n"
"                    float s_lo = (lo > 0) ? cpl_cumsum[tab_base + (uint)(lo - 1)] : 0.0f;\n"
"                    float c_drop2 = (s_hi - s_lo) / (float)(hi - lo + 1);\n"
"                    m_vap_raw = clamp((q_tot - m_drop * c_drop2 * (t_boil_eff - tmp_drop)) /\n"
"                                      max(1.0e-12f, h_v - c_drop2 * (t_boil_eff - tmp_drop)), 0.0f, m_drop);\n"
"                    if (m_vap_raw == m_drop && q_tot > m_vap_raw * h_v && q_tot > 1.0e-12f) {\n"
"                        float qf = m_vap_raw * h_v / q_tot;\n"
"                        q_rad *= qf; q_con_gas *= qf;\n"
"                    }\n"
"                    tmp_drop_new = t_boil_eff;\n"
"                }\n"
"            } else {\n"
"                if (q_tot > m_vap_raw * h_v && q_tot > 1.0e-12f) {\n"
"                    float qf = m_vap_raw * h_v / q_tot;\n"
"                    q_rad *= qf; q_con_gas *= qf;\n"
"                }\n"
"                tmp_drop_new = t_boil_eff;\n"
"            }\n"
"\n"
"            float m_drop_new = m_drop - m_vap_raw;\n"
"            float m_vap = lpc.adjust_evap * m_vap_raw;\n"
"            float m_gas_new = m_gas + wgt * m_vap;\n"
"            float inv_mgn = 1.0f / m_gas_new;\n"
"            float y_gas_new = (y_gas * m_gas + wgt * m_vap) * inv_mgn;\n"
"            float zz_get2[PART_MAX_SPEC];\n"
"            float f_old = m_gas * inv_mgn;\n"
"            for (uint n = 0u; n < ns; ++n) zz_get2[n] = f_old * zz_loc[n];\n"
"            zz_get2[z_idx] += wgt * m_vap * inv_mgn;\n"
"\n"
"            float y_equil = y_drop;\n"
"            bool halve = false;\n"
"            if (tmp_drop_new < 0.9999f * tmp_drop && 1.05f * y_equil < y_gas_new && m_vap > 0.0f && (y_gas_new - y_gas) > 1.0e-7f) halve = true;\n"
"            if (!halve && y_gas < y_equil && m_vap > 0.0f && (y_gas_new / y_equil) > 1.01f) halve = true;\n"
"            if (halve) {\n"
"                dt_sub *= 0.5f;\n"
"                if (dt_sub <= 1.0e-5f * p.dt) { c_stat[oc] = 1; return; }\n"
"                continue;\n"
"            }\n"
"\n"
"            // Cancellation-free FP32 GET_TEMPERATURE Newton solve\n"
"            float h_l_new = part_interp_tab(cplbar_tabs, tab_base, tmp_drop_new, p.i_max_temp) * tmp_drop_new;\n"
"            float dh_drop = m_vap_raw * h_l0 + m_drop_new * (h_l0 - h_l_new) + q_rad;\n"
"            float tguess = tmp_g_c;\n"
"            tmp_g_new = tmp_g_c;\n"
"            for (uint itc = 1u; itc <= 11u; ++itc) {\n"
"                float h_g_oldz = part_get_enthalpy_gas(zz_loc, tguess, ns, p.i_max_temp, p.tab_stride, cpbar_tab, cpz_tab);\n"
"                float h_z_tg   = part_get_enthalpy_z(z_idx, tguess, p.i_max_temp, p.tab_stride, cpbar_tab, cpz_tab);\n"
"                float dh_res   = f_old * (h_g0_spec - h_g_oldz) + (wgt * inv_mgn) * (dh_drop - m_vap * h_z_tg);\n"
"                float hgas_cur = f_old * h_g_oldz + (wgt * m_vap * inv_mgn) * h_z_tg;\n"
"                float cp_a = part_get_cpbar_ni(zz_get2, tguess, ns, p.i_max_temp, p.tab_stride, cpbar_tab);\n"
"                float dcpdt;\n"
"                if (tguess > 1.0f) {\n"
"                    dcpdt = cp_a - part_get_cpbar_ni(zz_get2, tguess - 1.0f, ns, p.i_max_temp, p.tab_stride, cpbar_tab);\n"
"                } else {\n"
"                    dcpdt = part_get_cpbar_ni(zz_get2, tguess + 1.0f, ns, p.i_max_temp, p.tab_stride, cpbar_tab) - cp_a;\n"
"                }\n"
"                float cp_eff = (tguess > 1.0e-12f) ? (hgas_cur / tguess) : cp_a;\n"
"                tmp_g_new = tguess + dh_res / (cp_eff + tguess * dcpdt);\n"
"                if (fabs(tmp_g_new - tguess) < 1.0e-6f) break;\n"
"                if (fabs(tmp_g_new - tguess) / (fabs(tmp_g_new) + 1.0e-12f) < 0.0005f) break;\n"
"                if (itc > 10u) { tmp_g_new = 0.5f * (tmp_g_new + tguess); break; }\n"
"                tguess = max(0.0f, tmp_g_new);\n"
"            }\n"
"\n"
"            if (tmp_g_new < 0.0f || fabs(tmp_g_new / tmp_g_c - 1.0f) > 0.05f ||\n"
"                (tmp_g_new < 0.9999f * tmp_g_c && tmp_g_new < tmp_drop_new)) {\n"
"                dt_sub *= 0.5f;\n"
"                if (dt_sub <= 1.0e-5f * p.dt) { c_stat[oc] = 1; return; }\n"
"                continue;\n"
"            }\n"
"\n"
"            // Commit substep to cell & droplet registers\n"
"            float rho_g_prev = rho_g;\n"
"            rho_g = m_gas_new * rvc;\n"
"            for (uint n = 0u; n < ns; ++n) zz_loc[n] = zz_get2[n];\n"
"            tmp_g = tmp_g_new;\n"
"\n"
"            d_src_add += (mw_gas / mw_drop * m_vap / m_gas + (m_vap * (h1 - h2) - q_con_gas) / h_s_g_old) * wgt * inv_dt;\n"
"            m_ppp_add += m_vap * rvc * wgt * inv_dt;\n"
"            m_dot_g_pp += m_vap / (a_drop * p.dt);\n"
"            if (p.particle_cfl != 0u) uvwmax_c = max(uvwmax_c, max(h_mass, h_heat / (rho_g_prev * cp_g)));\n"
"            q8_add -= (q_con_gas + q_rad) * wgt * inv_dt;\n"
"            q4_add += m_vap * h1 * wgt * inv_dt;\n"
"            q3_add += q_rad * wgt * inv_dt;\n"
"            mdot_z_add += (lpc.adjust_evap > 1.0e-30f) ? (wgt * m_vap * inv_dt / lpc.adjust_evap) : 0.0f;\n"
"            mvap_tot += wgt * m_vap;\n"
"\n"
"            m_drop = m_drop_new;\n"
"            r_drop = (m_drop > 0.0f) ? pow(m_drop / ftpr, 1.0f / 3.0f) : 0.0f;\n"
"            tmp_drop = tmp_drop_new;\n"
"            if (r_drop <= lpc.kill_radius) break;\n"
"            dt_sum += dt_sub;\n"
"            dt_sub = min(p.dt - dt_sum, dt_sub * 1.5f);\n"
"        }\n"
"        if (sub_guard >= 512u) { c_stat[oc] = 1; return; }\n"
"\n"
"        d_out[dob + 0u] = r_drop;\n"
"        d_out[dob + 1u] = m_drop;\n"
"        d_out[dob + 2u] = tmp_drop;\n"
"        d_out[dob + 3u] = b_num;\n"
"        d_out[dob + 4u] = m_dot_g_pp;\n"
"        d_out[dob + 5u] = 0.0f;\n"
"    }\n"
"\n"
"    for (uint n = 0u; n < ns; ++n) c_zz[oc * ns + n] = zz_loc[n];\n"
"    uint cob = oc * 10u;\n"
"    c_out[cob + 0u] = rho_g;\n"
"    c_out[cob + 1u] = tmp_g;\n"
"    c_out[cob + 2u] = mvap_tot;\n"
"    c_out[cob + 3u] = d_src_add;\n"
"    c_out[cob + 4u] = m_ppp_add;\n"
"    c_out[cob + 5u] = q3_add;\n"
"    c_out[cob + 6u] = q4_add;\n"
"    c_out[cob + 7u] = q8_add;\n"
"    c_out[cob + 8u] = mdot_z_add;\n"
"    c_out[cob + 9u] = uvwmax_c;\n"
"    c_stat[oc] = 0;\n"
"}\n";

static void *aligned_shared_alloc(size_t nbytes, size_t *out_aligned_bytes) {
    size_t sz = (nbytes < APPLE_PAGE_ALIGN) ? APPLE_PAGE_ALIGN
              : ((nbytes + APPLE_PAGE_ALIGN - 1UL) & ~(APPLE_PAGE_ALIGN - 1UL));
    void *ptr = NULL;
    if (posix_memalign(&ptr, APPLE_PAGE_ALIGN, sz) != 0) return NULL;
    memset(ptr, 0, sz);
    if (out_aligned_bytes) *out_aligned_bytes = sz;
    return ptr;
}

static id<MTLBuffer> wrap_shared_buf(void *ptr, size_t aligned_sz);
static id<MTLBuffer> wrap_shared_buf_owned(void *ptr, size_t aligned_sz);

NSUInteger fds_metal_clamp_tgs_1d(id<MTLComputePipelineState> pso, NSUInteger requested) {
    NSUInteger max_t = pso ? [pso maxTotalThreadsPerThreadgroup] : 64UL;
    if (max_t == 0UL) max_t = 32UL;
    NSUInteger t = (requested > 0UL) ? requested : 32UL;
    if (t > max_t) t = max_t;
    return t;
}

MTLSize fds_metal_clamp_tgs_3d(id<MTLComputePipelineState> pso, NSUInteger tx, NSUInteger ty, NSUInteger tz) {
    NSUInteger max_t = pso ? [pso maxTotalThreadsPerThreadgroup] : 64UL;
    if (max_t == 0UL) max_t = 32UL;
    if (tx == 0UL) tx = 1UL;
    if (ty == 0UL) ty = 1UL;
    if (tz == 0UL) tz = 1UL;
    while (tx * ty * tz > max_t && tz > 1UL) tz >>= 1;
    while (tx * ty * tz > max_t && ty > 1UL) ty >>= 1;
    while (tx * ty * tz > max_t && tx > 1UL) tx >>= 1;
    return MTLSizeMake(tx, ty, tz);
}

int fds_metal_check_cb(id<MTLCommandBuffer> cb, const char *label) {
    if (!cb) {
        fprintf(stderr, " [Apple Metal] Failed to allocate command buffer (%s)\n", label ? label : "unknown");
        return 0;
    }
    if ([cb status] != MTLCommandBufferStatusCompleted) {
        NSError *err = [cb error];
        fprintf(stderr, " [Apple Metal] Command buffer error (%s, status=%ld): %s\n",
                label ? label : "unknown", (long)[cb status],
                err ? [[err localizedDescription] UTF8String] : "unknown");
        return 0;
    }
    return 1;
}

void fds_metal_set_math_mode(MTLCompileOptions *opts, int use_fast) {
    if (!opts) return;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
    if (@available(macOS 15.0, *)) {
        opts.mathMode = use_fast ? MTLMathModeRelaxed : MTLMathModeSafe;
        return;
    }
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = use_fast ? YES : NO;
#pragma clang diagnostic pop
}

static void resolve_env_backend_once(void);

static void fast_f64_to_f32(const double *src, float *dst, size_t n) {
    if (n == 0) return;
    fenv_t saved;
    feholdexcept(&saved);
    vDSP_vdpsp(src, 1, dst, 1, (vDSP_Length)n);
    fesetenv(&saved);
}

static void fast_f32_to_f64(const float *src, double *dst, size_t n) {
    if (n == 0) return;
    fenv_t saved;
    feholdexcept(&saved);
    vDSP_vspdp(src, 1, dst, 1, (vDSP_Length)n);
    fesetenv(&saved);
}

static int ensure_metal_initialized(void) {
    pthread_mutex_lock(&g_init_lock);
    if (g_metal_checked) {
        int ok = g_metal_ok;
        pthread_mutex_unlock(&g_init_lock);
        return ok;
    }
    g_metal_checked = 1;
    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        g_device = MTLCreateSystemDefaultDevice();
        if (!g_device) {
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        g_queue = [g_device newCommandQueue];
        if (!g_queue) {
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        NSError *err = nil;
        MTLCompileOptions *opts_safe = [[MTLCompileOptions alloc] init];
        fds_metal_set_math_mode(opts_safe, g_metal_fast_math);
        MTLCompileOptions *opts_rel = [[MTLCompileOptions alloc] init];
        fds_metal_set_math_mode(opts_rel, g_metal_fast_math ? 1 : 0);
        id<MTLLibrary> lib = [g_device newLibraryWithSource:kFdsMetalShaderSource options:opts_safe error:&err];
        if (!lib) {
            fprintf(stderr, " [Apple Metal] Phase 1 shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        id<MTLLibrary> lib2 = [g_device newLibraryWithSource:kFdsPhase2ShaderSource options:opts_rel error:&err];
        if (!lib2) {
            fprintf(stderr, " [Apple Metal] Phase 2 shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        id<MTLLibrary> lib3 = [g_device newLibraryWithSource:kFdsPhase3ShaderSource options:opts_safe error:&err];
        if (!lib3) {
            fprintf(stderr, " [Apple Metal] Phase 3 shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        id<MTLLibrary> lib4 = [g_device newLibraryWithSource:kFdsPartShaderSource options:opts_safe error:&err];
        if (!lib4) {
            fprintf(stderr, " [Apple Metal] Phase 3C PART shader compilation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            fesetenv(&saved_fenv);
            pthread_mutex_unlock(&g_init_lock);
            return 0;
        }
        const char *solver_srcs[4] = {
            [kFdsMetalShaderSource UTF8String],
            [kFdsPhase2ShaderSource UTF8String],
            [kFdsPhase3ShaderSource UTF8String],
            [kFdsPartShaderSource UTF8String]
        };
        id solver_arch = fds_metal_archive_open(g_device, "solver", solver_srcs, 4, g_metal_fast_math);

        #define MAKE_PSO(library, var, fn_name) do { \
            var = fds_metal_make_pso_cached(g_device, library, @fn_name, solver_arch, &err); \
            if (!var) { fprintf(stderr, " [Apple Metal] Pipeline error %s\n", fn_name); fds_metal_archive_finish(solver_arch); fesetenv(&saved_fenv); pthread_mutex_unlock(&g_init_lock); return 0; } \
        } while (0)

        MAKE_PSO(lib,  g_pso_pois_z_fwd,           "pois_z_fwd");
        MAKE_PSO(lib,  g_pso_pois_y_fwd_T,         "pois_y_fwd_T");
        MAKE_PSO(lib,  g_pso_pois_x_trid,          "pois_x_trid");
        MAKE_PSO(lib,  g_pso_pois_x_trid_per,      "pois_x_trid_per");
        MAKE_PSO(lib,  g_pso_pois_y_inv_T,         "pois_y_inv_T");
        MAKE_PSO(lib,  g_pso_pois_z_inv,           "pois_z_inv");

        MAKE_PSO(lib,  g_pso_radi_init_oct,        "radi_init_oct");
        MAKE_PSO(lib,  g_pso_radi_wall_out,        "radi_wall_out");
        MAKE_PSO(lib,  g_pso_radi_slice,           "radi_wavefront_slice");
        MAKE_PSO(lib,  g_pso_radi_accum_uiid,      "radi_accum_uiid");
        MAKE_PSO(lib,  g_pso_radi_wall_in,         "radi_wall_in");

        MAKE_PSO(lib2, g_pso_ht1d_cn,              "ht1d_crank_nicolson");
        MAKE_PSO(lib2, g_pso_trans_build_rhoz,     "trans_build_rhoz");
        MAKE_PSO(lib2, g_pso_trans_flux_lim,       "trans_flux_limiter_3d");
        MAKE_PSO(lib2, g_pso_trans_mw_corr,        "trans_mw_corr_3d");
        MAKE_PSO(lib2, g_pso_divg_diff_props,      "divg_diff_and_props");
        MAKE_PSO(lib2, g_pso_divg_kp_bc,           "divg_kp_ext_bc");
        MAKE_PSO(lib2, g_pso_divg_fluxes,          "divg_diff_and_kdtd_flux");
        MAKE_PSO(lib2, g_pso_divg_enthalpy_div,    "divg_enthalpy_div");
        MAKE_PSO(lib2, g_pso_divg_species_adv_dp,  "divg_species_adv_dp");
        MAKE_PSO(lib2, g_pso_divg_fused_int,       "divg_fused_interior_div");
        MAKE_PSO(lib2, g_pso_velo_mudns_uc,        "velo_mudns_and_uc");
        MAKE_PSO(lib2, g_pso_velo_uc_bc,           "velo_uc_ext_bc");
        MAKE_PSO(lib2, g_pso_velo_uc_edges,        "velo_uc_fill_edges");
        MAKE_PSO(lib2, g_pso_velo_tf_x,            "velo_tf_x");
        MAKE_PSO(lib2, g_pso_velo_tf_y,            "velo_tf_y");
        MAKE_PSO(lib2, g_pso_velo_tf_z_deardorff,  "velo_tf_z_deardorff");
        MAKE_PSO(lib2, g_pso_velo_vort_stress,     "velo_vort_stress");
        MAKE_PSO(lib2, g_pso_velo_flux_xyz,        "velo_flux_xyz");

        MAKE_PSO(lib3, g_pso_fire_compact,         "fire_compact_active_3d");
        MAKE_PSO(lib3, g_pso_fire_prep_indirect,   "fire_prep_indirect");
        MAKE_PSO(lib3, g_pso_fire_edc,             "fire_edc_fast_compacted");
        MAKE_PSO(lib3, g_pso_ht1d_pyro_16,         "ht1d_pyro_crank_nicolson_16");
        MAKE_PSO(lib3, g_pso_ht1d_pyro_64,         "ht1d_pyro_crank_nicolson_64");
        MAKE_PSO(lib4, g_pso_part_move_gas,        "part_move_gas_3d");
        MAKE_PSO(lib4, g_pso_part_evap_cell,       "part_evap_cell_3d");
        #undef MAKE_PSO
        fds_metal_archive_finish(solver_arch);
        init_metal4_engine_locked();

        g_metal_ok = 1;
    }
    fesetenv(&saved_fenv);
    pthread_mutex_unlock(&g_init_lock);
    return g_metal_ok;
}

static void resolve_env_backend_once(void) {
    static dispatch_once_t env_once;
    dispatch_once(&env_once, ^{
        const char *fmp = getenv("FDS_METAL_POIS_FORCE");
        if (fmp && atoi(fmp) != 0) g_force_metal_pois = 1;
        const char *fmc = getenv("FDS_METAL_POIS_MIN_CELLS");
        if (fmc && atol(fmc) > 0) g_min_metal_pois_cells = (size_t)atol(fmc);
        const char *ffm = getenv("FDS_METAL_FAST_MATH");
        if (ffm && atoi(ffm) != 0) g_metal_fast_math = 1;

        pthread_mutex_lock(&g_init_lock);
        if (!g_backend_explicit) {
            const char *env = getenv("FDS_BACKEND");
            const char *env_gpu = getenv("FDS_APPLE_GPU");
            if (env && env[0] != '\0') {
                if (strcasecmp(env, "cpu") == 0 || strcmp(env, "0") == 0) {
                    g_backend_mode = FDS_BACKEND_CPU;
                    g_backend_source = "env";
                } else if (strcasecmp(env, "accel") == 0 || strcasecmp(env, "amx") == 0 || strcmp(env, "1") == 0) {
                    g_backend_mode = FDS_BACKEND_ACCEL;
                    g_backend_source = "env";
                } else if (strcasecmp(env, "gpu") == 0 || strcasecmp(env, "metal") == 0 || strcmp(env, "2") == 0) {
                    g_backend_mode = FDS_BACKEND_METAL;
                    g_backend_source = "env";
                }
            } else if (env_gpu && env_gpu[0] != '\0') {
                if (strcmp(env_gpu, "0") == 0 || strcasecmp(env_gpu, "false") == 0 ||
                    strcasecmp(env_gpu, "off") == 0 || strcasecmp(env_gpu, "no") == 0 ||
                    strcasecmp(env_gpu, "cpu") == 0) {
                    g_backend_mode = FDS_BACKEND_CPU;
                    g_backend_source = "env";
                } else if (strcmp(env_gpu, "1") == 0 || strcasecmp(env_gpu, "true") == 0 ||
                           strcasecmp(env_gpu, "on") == 0 || strcasecmp(env_gpu, "yes") == 0 ||
                           strcasecmp(env_gpu, "gpu") == 0 || strcasecmp(env_gpu, "metal") == 0) {
                    g_backend_mode = FDS_BACKEND_METAL;
                    g_backend_source = "env";
                }
            }
        }
        pthread_mutex_unlock(&g_init_lock);
    });
}

void fds_apple_set_mode(int mode) {
    pthread_mutex_lock(&g_init_lock);
    g_backend_mode = mode;
    g_backend_explicit = 1;
    g_backend_source = "CLI";
    pthread_mutex_unlock(&g_init_lock);
}

int fds_apple_get_mode(void) {
    resolve_env_backend_once();
    return g_backend_mode;
}

void fds_apple_init_summary(int my_rank) {
    resolve_env_backend_once();
    if (g_backend_mode == FDS_BACKEND_METAL) {
        if (!ensure_metal_initialized()) {
            if (my_rank == 0) {
                fprintf(stderr, " WARNING: Metal GPU unavailable; falling back to Apple Accelerate AMX backend.\n");
            }
            g_backend_mode = FDS_BACKEND_ACCEL;
        }
    }
    if (my_rank == 0 && g_backend_mode != FDS_BACKEND_CPU) {
        @autoreleasepool {
            if (g_backend_mode == FDS_BACKEND_METAL && g_device) {
                double ws_gb = (double)[g_device recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0);
                fprintf(stderr, " Apple Silicon GPU : %s (Unified Memory=%s, MaxWorkingSet=%.1f GB, Mode=%s+AMX, ShaderCache=%s [%s])\n",
                        [[g_device name] UTF8String],
                        [g_device hasUnifiedMemory] ? "YES" : "NO",
                        ws_gb,
                        fds_metal4_available() ? "Metal4" : "Metal3",
                        g_shader_cache_status,
                        g_backend_source);
            } else {
                fprintf(stderr, " Apple Silicon CPU : Accelerate AMX + NEON FP64 Backend Active [%s]\n",
                        g_backend_source);
            }
        }
    }
}

// ============================================================================
// 3D Fishpak Separable Eigenbasis + Batched Tridiagonal Solver (H3CZSS)
// ============================================================================

typedef struct {
    int ready;
    int L, M, N;
    int lbc, mbc, nbc;
    double dx, dy, dz, elmbda;
    double ax_bc1, cx_bcl;

    // FP64 operator & basis arrays (Accelerate AMX + Iterative Refinement residual)
    double *a_op;     // [L]
    double *b_op;     // [L]
    double *c_op;     // [L]
    double *hx;       // [L]
    double *ax_trid;  // [L] from FSH01S
    double *cx_trid;  // [L] from FSH01S
    double *fctrd_T;  // [M*N * L] transposed for unit-stride line sweep
    double *uy;       // [M * M]
    double *uz;       // [N * N]
    double *rhs64;    // [L * M * N]
    double *w1_64;    // [L * M * N]
    double *ft_64;    // [M*N * L]
    double *res64;    // [L * M * N]

    // Zero-copy Unified Memory FP32 buffers for Metal 4 GPU
    int metal_ready;
    float *uy_f32;       id<MTLBuffer> buf_uy;
    float *uz_f32;       id<MTLBuffer> buf_uz;
    float *ax_f32;       id<MTLBuffer> buf_ax;
    float *cx_f32;       id<MTLBuffer> buf_cx;
    float *fctrdT_f32;   id<MTLBuffer> buf_fctrdT;
    float *rhs_f32;      id<MTLBuffer> buf_rhs;
    float *w1_f32;       id<MTLBuffer> buf_w1;
    float *ft_f32;       id<MTLBuffer> buf_ft;
} PoisMeshCache;

static PoisMeshCache **g_pois_cache = NULL;
static int g_pois_cap = 0;
static PoisMeshCache **g_spec_pois_cache = NULL;
static int g_spec_pois_cap = 0;
static pthread_mutex_t g_pois_lock = PTHREAD_MUTEX_INITIALIZER;

static void free_pois_cache_contents(PoisMeshCache *c) {
    if (!c) return;
    c->buf_uy = nil;     free(c->uy_f32);     c->uy_f32 = NULL;
    c->buf_uz = nil;     free(c->uz_f32);     c->uz_f32 = NULL;
    c->buf_ax = nil;     free(c->ax_f32);     c->ax_f32 = NULL;
    c->buf_cx = nil;     free(c->cx_f32);     c->cx_f32 = NULL;
    c->buf_fctrdT = nil; free(c->fctrdT_f32); c->fctrdT_f32 = NULL;
    c->buf_rhs = nil;    free(c->rhs_f32);    c->rhs_f32 = NULL;
    c->buf_w1 = nil;     free(c->w1_f32);     c->w1_f32 = NULL;
    c->buf_ft = nil;     free(c->ft_f32);     c->ft_f32 = NULL;
    free(c->a_op);    c->a_op = NULL;
    free(c->b_op);    c->b_op = NULL;
    free(c->c_op);    c->c_op = NULL;
    free(c->hx);      c->hx = NULL;
    free(c->ax_trid); c->ax_trid = NULL;
    free(c->cx_trid); c->cx_trid = NULL;
    free(c->fctrd_T); c->fctrd_T = NULL;
    free(c->uy);      c->uy = NULL;
    free(c->uz);      c->uz = NULL;
    free(c->rhs64);   c->rhs64 = NULL;
    free(c->w1_64);   c->w1_64 = NULL;
    free(c->ft_64);   c->ft_64 = NULL;
    free(c->res64);   c->res64 = NULL;
    c->ready = 0;
    c->metal_ready = 0;
}

static void build_1d_fishpak_basis(int n, double d, int bc, double *U, double *lam) {
    const double pi = acos(-1.0);
    const double norm0 = 1.0 / sqrt((double)n);
    const double norm1 = sqrt(2.0 / (double)n);
    const double d2i = 4.0 / (d * d);
    memset(U, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int m = 1; m <= n; ++m) {
        double theta = 0.0;
        double *col = U + (size_t)(m - 1) * (size_t)n;
        switch (bc) {
            case 0: // Periodic
                if (m == 1) {
                    theta = 0.0;
                    for (int i = 0; i < n; ++i) col[i] = norm0;
                } else if ((n % 2 == 0) && m == n) {
                    theta = pi;
                    for (int i = 0; i < n; ++i) col[i] = norm0 * cos(theta * (double)i);
                } else if (m % 2 == 0) {
                    theta = 2.0 * pi * (double)(m / 2) / (double)n;
                    for (int i = 0; i < n; ++i) col[i] = norm1 * sin(theta * (double)i);
                } else {
                    theta = 2.0 * pi * (double)((m - 1) / 2) / (double)n;
                    for (int i = 0; i < n; ++i) col[i] = norm1 * cos(theta * (double)i);
                }
                break;
            case 3: // Neumann-Neumann (BC_NN)
                theta = pi * (double)(m - 1) / (double)n;
                if (m == 1) {
                    for (int i = 0; i < n; ++i) col[i] = norm0;
                } else {
                    for (int i = 0; i < n; ++i) col[i] = norm1 * cos(theta * ((double)i + 0.5));
                }
                break;
            case 1: // Dirichlet-Dirichlet (BC_DD)
                theta = pi * (double)m / (double)n;
                for (int i = 0; i < n; ++i) {
                    double s = sin(theta * ((double)i + 0.5));
                    col[i] = (m == n) ? (norm0 * s) : (norm1 * s);
                }
                break;
            case 2: // Dirichlet-Neumann (BC_DN)
                theta = pi * ((double)m - 0.5) / (double)n;
                for (int i = 0; i < n; ++i) col[i] = norm1 * sin(theta * ((double)i + 0.5));
                break;
            case 4: // Neumann-Dirichlet (BC_ND)
                theta = pi * ((double)m - 0.5) / (double)n;
                for (int i = 0; i < n; ++i) col[i] = norm1 * cos(theta * ((double)i + 0.5));
                break;
        }
        double sh = sin(0.5 * theta);
        lam[m - 1] = -d2i * sh * sh;
    }
}

static PoisMeshCache *get_pois_cache_table(
    PoisMeshCache ***table_ptr, int *cap_ptr,
    int nm, int L, int M, int N, int ldimf,
    const double *save_f, const double *hx_f)
{
    (void)ldimf;
    if (nm < 0 || L < 3 || M < 3 || N < 3 || !save_f || !hx_f) return NULL;
    pthread_mutex_lock(&g_pois_lock);
    if (nm >= *cap_ptr) {
        int new_cap = (nm + 16);
        PoisMeshCache **nc = (PoisMeshCache **)calloc((size_t)new_cap, sizeof(PoisMeshCache *));
        if (!nc) { pthread_mutex_unlock(&g_pois_lock); return NULL; }
        if (*table_ptr) {
            memcpy(nc, *table_ptr, (size_t)(*cap_ptr) * sizeof(PoisMeshCache *));
            free(*table_ptr);
        }
        *table_ptr = nc;
        *cap_ptr = new_cap;
    }
    if (!(*table_ptr)[nm]) {
        (*table_ptr)[nm] = (PoisMeshCache *)calloc(1UL, sizeof(PoisMeshCache));
        if (!(*table_ptr)[nm]) { pthread_mutex_unlock(&g_pois_lock); return NULL; }
    }
    PoisMeshCache *c = (*table_ptr)[nm];

    // save_f points to SAVE1(-3), so SAVE1(idx) == save_f[idx + 3]
    double dx     = save_f[2 + 3];
    int lp        = (int)llround(save_f[4 + 3]);
    double dy     = save_f[5 + 3];
    int mp        = (int)llround(save_f[7 + 3]);
    double dz     = save_f[8 + 3];
    int np        = (int)llround(save_f[10 + 3]);
    double elmbda = save_f[11 + 3];
    int lbc = lp - 1, mbc = mp - 1, nbc = np - 1;

    int match = (c->ready && c->L == L && c->M == M && c->N == N &&
                 c->lbc == lbc && c->mbc == mbc && c->nbc == nbc &&
                 c->dx == dx && c->dy == dy && c->dz == dz &&
                 c->elmbda == elmbda);
    if (match && c->hx) {
        for (int i = 0; i < L; ++i) {
            if (c->hx[i] != hx_f[i + 1]) { match = 0; break; }
        }
    }
    if (match) {
        if (g_backend_mode == FDS_BACKEND_METAL && !c->metal_ready && ensure_metal_initialized()) {
            // Fall through below only if Metal buffers still need binding
        } else {
            pthread_mutex_unlock(&g_pois_lock);
            return c;
        }
    } else if (c->ready) {
        // Parameters/dimensions/BCs changed -> rebuild cleanly (GPU-H1)
        free_pois_cache_contents(c);
    }

    size_t LMN = (size_t)L * (size_t)M * (size_t)N;
    size_t MN  = (size_t)M * (size_t)N;

    if (!c->ready) {
        c->L = L; c->M = M; c->N = N;
        c->lbc = lbc; c->mbc = mbc; c->nbc = nbc;
        c->dx = dx; c->dy = dy; c->dz = dz; c->elmbda = elmbda;

        c->a_op    = (double *)calloc((size_t)L, sizeof(double));
        c->b_op    = (double *)calloc((size_t)L, sizeof(double));
        c->c_op    = (double *)calloc((size_t)L, sizeof(double));
        c->hx      = (double *)calloc((size_t)L, sizeof(double));
        c->ax_trid = (double *)calloc((size_t)L, sizeof(double));
        c->cx_trid = (double *)calloc((size_t)L, sizeof(double));
        c->fctrd_T = (double *)calloc(MN * (size_t)L, sizeof(double));
        c->uy      = (double *)calloc((size_t)M * (size_t)M, sizeof(double));
        c->uz      = (double *)calloc((size_t)N * (size_t)N, sizeof(double));
        c->rhs64   = (double *)calloc(LMN, sizeof(double));
        c->w1_64   = (double *)calloc(LMN, sizeof(double));
        c->ft_64   = (double *)calloc(MN * (size_t)L, sizeof(double));
        c->res64   = (double *)calloc(LMN, sizeof(double));

        // Exact H3CZIS operator construction from HX(0..L+1) (supports uniform & stretched grids)
        double dlxsqr = 1.0 / (dx * dx);
        for (int i = 0; i < L; ++i) {
            double hm = 0.5 * (hx_f[i] + hx_f[i + 1]);
            double hp = 0.5 * (hx_f[i + 1] + hx_f[i + 2]);
            c->a_op[i] = dlxsqr / (hx_f[i + 1] * hm);
            c->c_op[i] = dlxsqr / (hx_f[i + 1] * hp);
            c->b_op[i] = -(c->a_op[i] + c->c_op[i]) + elmbda;
            c->hx[i]   = hx_f[i + 1];
        }
        c->ax_bc1 = c->a_op[0];
        c->cx_bcl = c->c_op[L - 1];

        switch (lp) {
            case 2: // BC_DD
                c->b_op[0]     -= c->a_op[0];
                c->b_op[L - 1] -= c->c_op[L - 1];
                break;
            case 3: // BC_DN
                c->b_op[0]     -= c->a_op[0];
                c->b_op[L - 1] += c->c_op[L - 1];
                break;
            case 4: // BC_NN
                c->b_op[0]     += c->a_op[0];
                c->b_op[L - 1] += c->c_op[L - 1];
                break;
            case 5: // BC_ND
                c->b_op[0]     += c->a_op[0];
                c->b_op[L - 1] -= c->c_op[L - 1];
                break;
        }

        // Copy tridiagonal arrays and apply FSH01S periodic folding if lbc == 0
        double *b_trid = (double *)calloc((size_t)L, sizeof(double));
        for (int i = 0; i < L; ++i) {
            c->ax_trid[i] = c->a_op[i];
            b_trid[i]     = c->b_op[i];
            c->cx_trid[i] = c->c_op[i];
        }
        if (L > 1 && lbc == 0) {
            int lh = (L + 1) / 2;
            int lodd = (2 * lh == L) ? 2 : 1;
            c->cx_trid[lh - 2] = 0.0;
            c->ax_trid[lh - 1] = 0.0;
            c->cx_trid[lh - 1] = 2.0 * c->cx_trid[lh - 1];
            if (lodd == 1) {
                b_trid[lh - 2] -= c->ax_trid[lh - 2];
                b_trid[L - 1]  += c->ax_trid[L - 1];
            } else {
                c->ax_trid[L - 1] = c->cx_trid[lh - 1];
            }
        }

        double *lamy = (double *)calloc((size_t)M, sizeof(double));
        double *lamz = (double *)calloc((size_t)N, sizeof(double));
        build_1d_fishpak_basis(M, dy, mbc, c->uy, lamy);
        build_1d_fishpak_basis(N, dz, nbc, c->uz, lamz);

        // Self-consistent exact FSH01S Thomas prefactorization for every (j, k) mode
        double bmax = fabs(b_trid[0]);
        for (int i = 1; i < L; ++i) {
            if (fabs(b_trid[i]) > bmax) bmax = fabs(b_trid[i]);
        }
        const double eps = 2.2204460492503131e-16;

        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < M; ++j) {
                size_t line = (size_t)j + (size_t)k * (size_t)M;
                double shift = lamy[j] + lamz[k];
                double prev_fc = 1.0 / (b_trid[0] + shift);
                c->fctrd_T[line + 0UL * MN] = prev_fc;
                for (int i = 1; i < L - 1; ++i) {
                    double den = (b_trid[i] + shift) - c->ax_trid[i] * c->cx_trid[i - 1] * prev_fc;
                    prev_fc = 1.0 / den;
                    c->fctrd_T[line + (size_t)i * MN] = prev_fc;
                }
                double denL = (b_trid[L - 1] + shift) - c->ax_trid[L - 1] * c->cx_trid[L - 2] * prev_fc;
                if (j == 0 && k == 0 && fabs(denL / bmax) <= 10.0 * eps) {
                    denL = bmax;
                }
                c->fctrd_T[line + (size_t)(L - 1) * MN] = 1.0 / denL;
            }
        }

        free(b_trid);
        free(lamy);
        free(lamz);
        c->ready = 1;
    }

    if (g_backend_mode == FDS_BACKEND_METAL && !c->metal_ready && ensure_metal_initialized()) {
        fenv_t saved_fenv;
        feholdexcept(&saved_fenv);
        @autoreleasepool {
            size_t sz = 0;
            #define ALLOC_SHARED_BUF(ptr_field, buf_field, count) do { \
                ptr_field = (float *)aligned_shared_alloc((size_t)(count) * sizeof(float), &sz); \
                buf_field = wrap_shared_buf(ptr_field, sz); \
                if (!ptr_field || !buf_field) alloc_ok = 0; \
            } while (0)
            int alloc_ok = 1;

            ALLOC_SHARED_BUF(c->uy_f32,     c->buf_uy,     (size_t)M * (size_t)M);
            ALLOC_SHARED_BUF(c->uz_f32,     c->buf_uz,     (size_t)N * (size_t)N);
            ALLOC_SHARED_BUF(c->ax_f32,     c->buf_ax,     (size_t)L);
            ALLOC_SHARED_BUF(c->cx_f32,     c->buf_cx,     (size_t)L);
            ALLOC_SHARED_BUF(c->fctrdT_f32, c->buf_fctrdT, MN * (size_t)L);
            ALLOC_SHARED_BUF(c->rhs_f32,    c->buf_rhs,    LMN);
            ALLOC_SHARED_BUF(c->w1_f32,     c->buf_w1,     LMN);
            ALLOC_SHARED_BUF(c->ft_f32,     c->buf_ft,     MN * (size_t)L);
            #undef ALLOC_SHARED_BUF

            if (alloc_ok) {
                for (size_t idx = 0; idx < (size_t)M * (size_t)M; ++idx) c->uy_f32[idx] = (float)c->uy[idx];
                for (size_t idx = 0; idx < (size_t)N * (size_t)N; ++idx) c->uz_f32[idx] = (float)c->uz[idx];
                for (int i = 0; i < L; ++i) {
                    c->ax_f32[i] = (float)c->ax_trid[i];
                    c->cx_f32[i] = (float)c->cx_trid[i];
                }
                for (size_t idx = 0; idx < MN * (size_t)L; ++idx) c->fctrdT_f32[idx] = (float)c->fctrd_T[idx];
                c->metal_ready = 1;
            }
        }
        fesetenv(&saved_fenv);
    }

    pthread_mutex_unlock(&g_pois_lock);
    return c;
}

static PoisMeshCache *get_pois_cache(
    int nm, int L, int M, int N, int ldimf,
    const double *save_f, const double *hx_f)
{
    return get_pois_cache_table(&g_pois_cache, &g_pois_cap, nm, L, M, N, ldimf, save_f, hx_f);
}

// Compute exact 7-point discrete operator residual r = rhs_bc - L(u) in FP64
static double compute_pois_residual_fp64(const PoisMeshCache *c, const double *rhs_bc, const double *u, double *r) {
    const int L = c->L, M = c->M, N = c->N;
    const int lbc = c->lbc, mbc = c->mbc, nbc = c->nbc;
    const double d2y = 1.0 / (c->dy * c->dy);
    const double d2z = 1.0 / (c->dz * c->dz);

    const double ym0 = (mbc == 1 || mbc == 2) ? -3.0 : -1.0;
    const double ymN = (mbc == 1 || mbc == 4) ? -3.0 : -1.0;
    const double zm0 = (nbc == 1 || nbc == 2) ? -3.0 : -1.0;
    const double zmN = (nbc == 1 || nbc == 4) ? -3.0 : -1.0;

    const size_t sJ = (size_t)L;
    const size_t sK = (size_t)L * (size_t)M;
    double max_r = 0.0;

    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            size_t base = (size_t)j * sJ + (size_t)k * sK;
            for (int i = 0; i < L; ++i) {
                size_t idx = base + (size_t)i;
                double uc = u[idx];

                // X operator (supports stretched HX and periodic wraparound)
                double lx = c->b_op[i] * uc;
                if (i > 0) {
                    lx += c->a_op[i] * u[idx - 1];
                } else if (lbc == 0) {
                    lx += c->a_op[0] * u[base + (size_t)(L - 1)];
                }
                if (i < L - 1) {
                    lx += c->c_op[i] * u[idx + 1];
                } else if (lbc == 0) {
                    lx += c->c_op[L - 1] * u[base];
                }

                // Y operator
                double ly = 0.0;
                if (M > 1) {
                    if (j > 0 && j < M - 1) {
                        ly = d2y * (u[idx - sJ] - 2.0 * uc + u[idx + sJ]);
                    } else if (j == 0) {
                        if (mbc == 0) ly = d2y * (u[idx + (size_t)(M - 1) * sJ] - 2.0 * uc + u[idx + sJ]);
                        else          ly = d2y * (ym0 * uc + u[idx + sJ]);
                    } else {
                        if (mbc == 0) ly = d2y * (u[idx - sJ] - 2.0 * uc + u[idx - (size_t)(M - 1) * sJ]);
                        else          ly = d2y * (u[idx - sJ] + ymN * uc);
                    }
                }

                // Z operator
                double lz = 0.0;
                if (N > 1) {
                    if (k > 0 && k < N - 1) {
                        lz = d2z * (u[idx - sK] - 2.0 * uc + u[idx + sK]);
                    } else if (k == 0) {
                        if (nbc == 0) lz = d2z * (u[idx + (size_t)(N - 1) * sK] - 2.0 * uc + u[idx + sK]);
                        else          lz = d2z * (zm0 * uc + u[idx + sK]);
                    } else {
                        if (nbc == 0) lz = d2z * (u[idx - sK] - 2.0 * uc + u[idx - (size_t)(N - 1) * sK]);
                        else          lz = d2z * (u[idx - sK] + zmN * uc);
                    }
                }

                double rv = rhs_bc[idx] - (lx + ly + lz);
                r[idx] = rv;
                double arv = fabs(rv);
                if (arv > max_r) max_r = arv;
            }
        }
    }
    return max_r;
}

static double subtract_hx_weighted_mean(const PoisMeshCache *c, double *f) {
    const int L = c->L, M = c->M, N = c->N;
    double s1 = 0.0, s3 = 0.0;
    for (int i = 0; i < L; ++i) s3 += c->hx[i];
    s3 *= (double)M * (double)N;

    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            const double *col = f + (size_t)j * (size_t)L + (size_t)k * (size_t)L * (size_t)M;
            for (int i = 0; i < L; ++i) {
                s1 += c->hx[i] * col[i];
            }
        }
    }
    double pert = s1 / s3;
    size_t total = (size_t)L * (size_t)M * (size_t)N;
    for (size_t idx = 0; idx < total; ++idx) f[idx] -= pert;
    return pert;
}

static int run_metal_pois_pass(PoisMeshCache *c) {
    int ok = 0;
    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        struct { uint32_t L, M, N, MN; } p = {
            (uint32_t)c->L, (uint32_t)c->M, (uint32_t)c->N, (uint32_t)(c->M * c->N)
        };
        uint32_t LM = p.L * p.M;

        id<MTLComputePipelineState> pso_x = (c->lbc == 0) ? g_pso_pois_x_trid_per : g_pso_pois_x_trid;
        FdsMetal4Session m4;
        if (fds_metal4_begin(&m4, nil)) {
            // Metal 4 path: reusable allocator + argument table + explicit stage barriers
            fds_metal4_bind_buf(&m4, c->buf_rhs, 0, 0);
            fds_metal4_bind_buf(&m4, c->buf_w1,  0, 1);
            fds_metal4_bind_buf(&m4, c->buf_uz,  0, 2);
            fds_metal4_bind_bytes(&m4, &p, sizeof(p), 3);
            fds_metal4_dispatch_threads(&m4, g_pso_pois_z_fwd, MTLSizeMake(LM, p.N, 1),
                                        fds_metal_clamp_tgs_3d(g_pso_pois_z_fwd, 32, 8, 1));
            fds_metal4_barrier(&m4);

            fds_metal4_bind_buf(&m4, c->buf_w1, 0, 0);
            fds_metal4_bind_buf(&m4, c->buf_ft, 0, 1);
            fds_metal4_bind_buf(&m4, c->buf_uy, 0, 2);
            fds_metal4_bind_bytes(&m4, &p, sizeof(p), 3);
            fds_metal4_dispatch_threads(&m4, g_pso_pois_y_fwd_T, MTLSizeMake(p.M, p.N, p.L),
                                        fds_metal_clamp_tgs_3d(g_pso_pois_y_fwd_T, 8, 8, 4));
            fds_metal4_barrier(&m4);

            fds_metal4_bind_buf(&m4, c->buf_ft,     0, 0);
            fds_metal4_bind_buf(&m4, c->buf_ax,     0, 1);
            fds_metal4_bind_buf(&m4, c->buf_cx,     0, 2);
            fds_metal4_bind_buf(&m4, c->buf_fctrdT, 0, 3);
            fds_metal4_bind_bytes(&m4, &p, sizeof(p), 4);
            fds_metal4_dispatch_threads(&m4, pso_x, MTLSizeMake(p.MN, 1, 1),
                                        MTLSizeMake(fds_metal_clamp_tgs_1d(pso_x, 128), 1, 1));
            fds_metal4_barrier(&m4);

            fds_metal4_bind_buf(&m4, c->buf_ft, 0, 0);
            fds_metal4_bind_buf(&m4, c->buf_w1, 0, 1);
            fds_metal4_bind_buf(&m4, c->buf_uy, 0, 2);
            fds_metal4_bind_bytes(&m4, &p, sizeof(p), 3);
            fds_metal4_dispatch_threads(&m4, g_pso_pois_y_inv_T, MTLSizeMake(p.L, p.M, p.N),
                                        fds_metal_clamp_tgs_3d(g_pso_pois_y_inv_T, 8, 8, 4));
            fds_metal4_barrier(&m4);

            fds_metal4_bind_buf(&m4, c->buf_w1,  0, 0);
            fds_metal4_bind_buf(&m4, c->buf_rhs, 0, 1);
            fds_metal4_bind_buf(&m4, c->buf_uz,  0, 2);
            fds_metal4_bind_bytes(&m4, &p, sizeof(p), 3);
            fds_metal4_dispatch_threads(&m4, g_pso_pois_z_inv, MTLSizeMake(LM, p.N, 1),
                                        fds_metal_clamp_tgs_3d(g_pso_pois_z_inv, 32, 8, 1));

            ok = fds_metal4_commit_and_wait(&m4, "pois3d_m4");
        }
        if (!ok) {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            // 1. Forward Z
            [enc setComputePipelineState:g_pso_pois_z_fwd];
            [enc setBuffer:c->buf_rhs offset:0 atIndex:0];
            [enc setBuffer:c->buf_w1  offset:0 atIndex:1];
            [enc setBuffer:c->buf_uz  offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p)  atIndex:3];
            [enc dispatchThreads:MTLSizeMake(LM, p.N, 1)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_pois_z_fwd, 32, 8, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Forward Y + Transpose
            [enc setComputePipelineState:g_pso_pois_y_fwd_T];
            [enc setBuffer:c->buf_w1 offset:0 atIndex:0];
            [enc setBuffer:c->buf_ft offset:0 atIndex:1];
            [enc setBuffer:c->buf_uy offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(p.M, p.N, p.L)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_pois_y_fwd_T, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 3. Coalesced Batched X Tridiagonal Solve
            [enc setComputePipelineState:pso_x];
            [enc setBuffer:c->buf_ft     offset:0 atIndex:0];
            [enc setBuffer:c->buf_ax     offset:0 atIndex:1];
            [enc setBuffer:c->buf_cx     offset:0 atIndex:2];
            [enc setBuffer:c->buf_fctrdT offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p)     atIndex:4];
            [enc dispatchThreads:MTLSizeMake(p.MN, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(pso_x, 128), 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. Inverse Y from Transposed FT
            [enc setComputePipelineState:g_pso_pois_y_inv_T];
            [enc setBuffer:c->buf_ft offset:0 atIndex:0];
            [enc setBuffer:c->buf_w1 offset:0 atIndex:1];
            [enc setBuffer:c->buf_uy offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(p.L, p.M, p.N)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_pois_y_inv_T, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 5. Inverse Z
            [enc setComputePipelineState:g_pso_pois_z_inv];
            [enc setBuffer:c->buf_w1  offset:0 atIndex:0];
            [enc setBuffer:c->buf_rhs offset:0 atIndex:1];
            [enc setBuffer:c->buf_uz  offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p)  atIndex:3];
            [enc dispatchThreads:MTLSizeMake(LM, p.N, 1)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_pois_z_inv, 32, 8, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = fds_metal_check_cb(cb, "pois3d");
        }
        }
    }
    fesetenv(&saved_fenv);
    return ok;
}

static int g_apple_num_threads = 1;

void fds_apple_set_num_threads(int n_threads) {
    g_apple_num_threads = (n_threads > 0) ? n_threads : 1;
}

static void run_accel_pois_fp64(PoisMeshCache *c, double *f_inout) {
    const int L = c->L, M = c->M, N = c->N;
    const int LM = L * M;
    const size_t MN = (size_t)M * (size_t)N;
    const int n_workers = (g_apple_num_threads > 1 && N >= 4)
                          ? ((g_apple_num_threads < N) ? g_apple_num_threads : N)
                          : 1;
    const int use_gcd = (n_workers > 1) ? 1 : 0;

    // 1. Forward Z via single AMX DGEMM: w1(LM x N) = f(LM x N) * uz(N x N)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                LM, N, N, 1.0, f_inout, LM, c->uz, N, 0.0, c->w1_64, LM);

    // 2. Forward Y via bounded-concurrency batched DGEMM + transpose into ft_64(MN x L) (GPU-M10)
    if (use_gcd) {
        dispatch_apply((size_t)n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            size_t pz0 = ((size_t)N * w) / (size_t)n_workers;
            size_t pz1 = ((size_t)N * (w + 1)) / (size_t)n_workers;
            for (size_t pz = pz0; pz < pz1; ++pz) {
                double *w1_slice = c->w1_64 + pz * (size_t)LM;
                double *tmp_slice = f_inout + pz * (size_t)LM;
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            L, M, M, 1.0, w1_slice, L, c->uy, M, 0.0, tmp_slice, L);
                for (int i = 0; i < L; ++i) {
                    double *dst = c->ft_64 + pz * (size_t)M + (size_t)i * MN;
                    for (int py = 0; py < M; ++py) {
                        dst[py] = tmp_slice[i + py * L];
                    }
                }
            }
        });
    } else {
        for (size_t pz = 0; pz < (size_t)N; ++pz) {
            double *w1_slice = c->w1_64 + pz * (size_t)LM;
            double *tmp_slice = f_inout + pz * (size_t)LM;
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        L, M, M, 1.0, w1_slice, L, c->uy, M, 0.0, tmp_slice, L);
            for (int i = 0; i < L; ++i) {
                double *dst = c->ft_64 + pz * (size_t)M + (size_t)i * MN;
                for (int py = 0; py < M; ++py) {
                    dst[py] = tmp_slice[i + py * L];
                }
            }
        }
    }

    // 3. Vectorized unit-stride Batched Thomas across all M*N lines
    const double *ax = c->ax_trid;
    const double *cx = c->cx_trid;
    const double *fctrdT = c->fctrd_T;
    double *ft = c->ft_64;

    if (c->lbc != 0) {
        if (g_apple_num_threads > 1 && MN >= 128UL) {
            size_t nt = (size_t)g_apple_num_threads;
            size_t chunk = (MN + nt - 1UL) / nt;
            if (chunk < 64UL) chunk = MN;
            size_t nchunks = (MN + chunk - 1UL) / chunk;
            dispatch_apply(nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t cid) {
                size_t l0 = cid * chunk;
                size_t l1 = l0 + chunk;
                if (l1 > MN) l1 = MN;
                for (size_t l = l0; l < l1; ++l) ft[l] *= fctrdT[l];
                for (int i = 1; i < L; ++i) {
                    const double axi = ax[i];
                    double *cur = ft + (size_t)i * MN;
                    const double *prv = ft + (size_t)(i - 1) * MN;
                    const double *fc  = fctrdT + (size_t)i * MN;
                    for (size_t l = l0; l < l1; ++l) {
                        cur[l] = (cur[l] - axi * prv[l]) * fc[l];
                    }
                }
                for (int i = L - 2; i >= 0; --i) {
                    const double cxi = cx[i];
                    double *cur = ft + (size_t)i * MN;
                    const double *nxt = ft + (size_t)(i + 1) * MN;
                    const double *fc  = fctrdT + (size_t)i * MN;
                    for (size_t l = l0; l < l1; ++l) {
                        cur[l] -= cxi * fc[l] * nxt[l];
                    }
                }
            });
        } else {
            for (size_t l = 0; l < MN; ++l) ft[l] *= fctrdT[l];
            for (int i = 1; i < L; ++i) {
                const double axi = ax[i];
                double *cur = ft + (size_t)i * MN;
                const double *prv = ft + (size_t)(i - 1) * MN;
                const double *fc  = fctrdT + (size_t)i * MN;
                for (size_t l = 0; l < MN; ++l) cur[l] = (cur[l] - axi * prv[l]) * fc[l];
            }
            for (int i = L - 2; i >= 0; --i) {
                const double cxi = cx[i];
                double *cur = ft + (size_t)i * MN;
                const double *nxt = ft + (size_t)(i + 1) * MN;
                const double *fc  = fctrdT + (size_t)i * MN;
                for (size_t l = 0; l < MN; ++l) cur[l] -= cxi * fc[l] * nxt[l];
            }
        }
    } else {
        int lh = (L + 1) / 2;
        int lq = (lh - 1) / 2;
        for (int i = 1; i <= lq; ++i) {
            double *p_i    = ft + (size_t)(i - 1) * MN;
            double *p_2lhi = ft + (size_t)(2 * lh - i - 1) * MN;
            double *p_lhi  = ft + (size_t)(lh - i - 1) * MN;
            double *p_lhpi = ft + (size_t)(lh + i - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double wi    = p_i[l]   - p_2lhi[l];
                double wlhi  = p_lhi[l] - p_lhpi[l];
                double wlhpi = wlhi + 2.0 * p_lhpi[l];
                double w2lhi = wi   + 2.0 * p_2lhi[l];
                p_i[l] = wlhi; p_lhi[l] = wi; p_lhpi[l] = wlhpi; p_2lhi[l] = w2lhi;
            }
        }
        for (size_t l = 0; l < MN; ++l) ft[(size_t)(lh - 1) * MN + l] *= 2.0;
        if ((L % 2) == 0) {
            for (size_t l = 0; l < MN; ++l) ft[(size_t)(L - 1) * MN + l] *= 2.0;
        }
        if ((lh % 2) == 0) {
            double *p1 = ft + (size_t)(lh / 2 - 1) * MN;
            double *p2 = ft + (size_t)((3 * lh) / 2 - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double t1 = p1[l], t2 = p2[l];
                p1[l] = t1 - t2;
                p2[l] = t1 + t2;
            }
        }
        for (size_t l = 0; l < MN; ++l) ft[l] = 0.5 * ft[l] * fctrdT[l];
        for (int i = 1; i < L; ++i) {
            const double axi = ax[i];
            double *cur = ft + (size_t)i * MN;
            const double *prv = ft + (size_t)(i - 1) * MN;
            const double *fc  = fctrdT + (size_t)i * MN;
            for (size_t l = 0; l < MN; ++l) cur[l] = (0.5 * cur[l] - axi * prv[l]) * fc[l];
        }
        for (int i = L - 2; i >= 0; --i) {
            const double cxi = cx[i];
            double *cur = ft + (size_t)i * MN;
            const double *nxt = ft + (size_t)(i + 1) * MN;
            const double *fc  = fctrdT + (size_t)i * MN;
            for (size_t l = 0; l < MN; ++l) cur[l] -= cxi * fc[l] * nxt[l];
        }
        for (int i = 1; i <= lq; ++i) {
            double *p_i    = ft + (size_t)(i - 1) * MN;
            double *p_2lhi = ft + (size_t)(2 * lh - i - 1) * MN;
            double *p_lhi  = ft + (size_t)(lh - i - 1) * MN;
            double *p_lhpi = ft + (size_t)(lh + i - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double fi    = p_lhpi[l] + p_i[l];
                double flhi  = p_2lhi[l] + p_lhi[l];
                double f2lhi = 2.0 * p_2lhi[l] - flhi;
                double flhpi = 2.0 * p_lhpi[l] - fi;
                p_i[l] = flhi; p_lhi[l] = fi; p_lhpi[l] = flhpi; p_2lhi[l] = f2lhi;
            }
        }
        if ((lh % 2) == 0) {
            double *p1 = ft + (size_t)(lh / 2 - 1) * MN;
            double *p2 = ft + (size_t)((3 * lh) / 2 - 1) * MN;
            for (size_t l = 0; l < MN; ++l) {
                double t1 = p1[l], t2 = p2[l];
                double v1 = t2 + t1;
                p1[l] = v1;
                p2[l] = 2.0 * t2 - v1;
            }
        }
    }

    // 4. Untranspose + Inverse Y via bounded-concurrency batched DGEMM: w1_slice(L x M) = tmp(L x M) * uy^T(M x M)
    if (use_gcd) {
        dispatch_apply((size_t)n_workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t w) {
            size_t pz0 = ((size_t)N * w) / (size_t)n_workers;
            size_t pz1 = ((size_t)N * (w + 1)) / (size_t)n_workers;
            for (size_t pz = pz0; pz < pz1; ++pz) {
                double *tmp_slice = f_inout + pz * (size_t)LM;
                double *w1_slice  = c->w1_64 + pz * (size_t)LM;
                for (int i = 0; i < L; ++i) {
                    const double *src = c->ft_64 + pz * (size_t)M + (size_t)i * MN;
                    for (int py = 0; py < M; ++py) {
                        tmp_slice[i + py * L] = src[py];
                    }
                }
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                            L, M, M, 1.0, tmp_slice, L, c->uy, M, 0.0, w1_slice, L);
            }
        });
    } else {
        for (size_t pz = 0; pz < (size_t)N; ++pz) {
            double *tmp_slice = f_inout + pz * (size_t)LM;
            double *w1_slice  = c->w1_64 + pz * (size_t)LM;
            for (int i = 0; i < L; ++i) {
                const double *src = c->ft_64 + pz * (size_t)M + (size_t)i * MN;
                for (int py = 0; py < M; ++py) {
                    tmp_slice[i + py * L] = src[py];
                }
            }
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                        L, M, M, 1.0, tmp_slice, L, c->uy, M, 0.0, w1_slice, L);
        }
    }

    // 5. Inverse Z via single AMX DGEMM: f_inout(LM x N) = w1(LM x N) * uz^T(N x N)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                LM, N, N, 1.0, c->w1_64, LM, c->uz, N, 0.0, f_inout, LM);
}

int fds_apple_pois3d_solve(
    int nm,
    const double *bdxs, const double *bdxf,
    const double *bdys, const double *bdyf,
    const double *bdzs, const double *bdzf,
    int ldimf, int mdimf,
    double *f_arr, double *pertrb,
    const double *save_f, const double *hx_f)
{
    resolve_env_backend_once();
    if (g_backend_mode == FDS_BACKEND_CPU) return 0;

    // Check SAVE1(1) == 0
    if (fabs(save_f[1 + 3]) >= 1.0e-12) return 0;

    int L = (int)llround(save_f[3 + 3]);
    int M = (int)llround(save_f[6 + 3]);
    int N = (int)llround(save_f[9 + 3]);
    if (L < 3 || M < 3 || N < 3) return 0;

    PoisMeshCache *c = get_pois_cache(nm, L, M, N, ldimf, save_f, hx_f);
    if (!c) return 0;

    const int lp = c->lbc + 1, mp = c->mbc + 1, np = c->nbc + 1;
    const double dlyrcp = 1.0 / c->dy, twdysq = 2.0 / (c->dy * c->dy);
    const double dlzrcp = 1.0 / c->dz, twdzsq = 2.0 / (c->dz * c->dz);
    const size_t LMN = (size_t)L * (size_t)M * (size_t)N;

    // Pack interior F(1:L, 1:M, 1:N) from padded F(ldimf, mdimf, *) and apply BCs
    double *rhs = c->rhs64;
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            const double *src = f_arr + (size_t)j * (size_t)ldimf + (size_t)k * (size_t)ldimf * (size_t)mdimf;
            double *dst = rhs + (size_t)j * (size_t)L + (size_t)k * (size_t)L * (size_t)M;
            memcpy(dst, src, (size_t)L * sizeof(double));
        }
    }

    // X boundaries (bdxs/bdxf have leading dimension mdimf)
    if (lp == 2 || lp == 3) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[0 + j * L + k * L * M] -= 2.0 * bdxs[j + k * mdimf] * c->ax_bc1;
    }
    if (lp == 4 || lp == 5) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[0 + j * L + k * L * M] += c->ax_bc1 * c->dx * bdxs[j + k * mdimf];
    }
    if (lp == 2 || lp == 5) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[(L - 1) + j * L + k * L * M] -= 2.0 * bdxf[j + k * mdimf] * c->cx_bcl;
    }
    if (lp == 3 || lp == 4) {
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < M; ++j)
                rhs[(L - 1) + j * L + k * L * M] -= c->cx_bcl * c->dx * bdxf[j + k * mdimf];
    }

    // Y boundaries (bdys/bdyf have leading dimension ldimf)
    if (mp == 2 || mp == 3) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + 0 * L + k * L * M] -= bdys[i + k * ldimf] * twdysq;
    }
    if (mp == 4 || mp == 5) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + 0 * L + k * L * M] += bdys[i + k * ldimf] * dlyrcp;
    }
    if (mp == 2 || mp == 5) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + (M - 1) * L + k * L * M] -= bdyf[i + k * ldimf] * twdysq;
    }
    if (mp == 3 || mp == 4) {
        for (int k = 0; k < N; ++k)
            for (int i = 0; i < L; ++i)
                rhs[i + (M - 1) * L + k * L * M] -= bdyf[i + k * ldimf] * dlyrcp;
    }

    // Z boundaries (bdzs/bdzf have leading dimension ldimf)
    if (np == 2 || np == 3) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + 0 * L * M] -= bdzs[i + j * ldimf] * twdzsq;
    }
    if (np == 4 || np == 5) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + 0 * L * M] += bdzs[i + j * ldimf] * dlzrcp;
    }
    if (np == 2 || np == 5) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + (N - 1) * L * M] -= bdzf[i + j * ldimf] * twdzsq;
    }
    if (np == 3 || np == 4) {
        for (int j = 0; j < M; ++j)
            for (int i = 0; i < L; ++i)
                rhs[i + j * L + (N - 1) * L * M] -= bdzf[i + j * ldimf] * dlzrcp;
    }

    int singular = ((lp == 1 || lp == 4) && (mp == 1 || mp == 4) &&
                    (np == 1 || np == 4) && fabs(c->elmbda) < 1.0e-12);
    *pertrb = 0.0;
    if (singular) {
        *pertrb = subtract_hx_weighted_mean(c, rhs);
    }

    int force_metal_pois = g_force_metal_pois;
    size_t min_metal_cells = g_min_metal_pois_cells;

    if (g_backend_mode == FDS_BACKEND_METAL && c->metal_ready && (LMN >= min_metal_cells || force_metal_pois)) {
        // Save rhs_bc in res64 for FP64 defect-correction pass
        double max_b = 0.0;
        for (size_t idx = 0; idx < LMN; ++idx) {
            double v = rhs[idx];
            c->res64[idx] = v;
            double av = fabs(v);
            if (av > max_b) max_b = av;
        }
        if (max_b > 0.0) {
            double inv_b = 1.0 / max_b;
            for (size_t idx = 0; idx < LMN; ++idx) c->rhs_f32[idx] = (float)(c->res64[idx] * inv_b);
            if (!run_metal_pois_pass(c)) {
                memcpy(rhs, c->res64, LMN * sizeof(double));
                run_accel_pois_fp64(c, rhs);
            } else {
                for (size_t idx = 0; idx < LMN; ++idx) rhs[idx] = (double)c->rhs_f32[idx] * max_b;
                if (singular) subtract_hx_weighted_mean(c, rhs);

                // Pass 2: FP64 residual iterative refinement -> ~1e-13 accuracy
                double max_r = compute_pois_residual_fp64(c, c->res64, rhs, c->w1_64);
                if (singular && max_r > 0.0) {
                    subtract_hx_weighted_mean(c, c->w1_64);
                    max_r = 0.0;
                    for (size_t idx = 0; idx < LMN; ++idx) {
                        double av = fabs(c->w1_64[idx]);
                        if (av > max_r) max_r = av;
                    }
                }
                if (max_r > 1.0e-14 * max_b && max_r > 0.0) {
                    double inv_r = 1.0 / max_r;
                    for (size_t idx = 0; idx < LMN; ++idx) c->rhs_f32[idx] = (float)(c->w1_64[idx] * inv_r);
                    if (run_metal_pois_pass(c)) {
                        for (size_t idx = 0; idx < LMN; ++idx) rhs[idx] += (double)c->rhs_f32[idx] * max_r;
                    } else {
                        memcpy(rhs, c->res64, LMN * sizeof(double));
                        run_accel_pois_fp64(c, rhs);
                    }
                }
            }
        } else {
            memset(rhs, 0, LMN * sizeof(double));
        }
    } else {
        run_accel_pois_fp64(c, rhs);
    }

    if (singular) {
        subtract_hx_weighted_mean(c, rhs);
    }

    // Scatter back into F(1:L, 1:M, 1:N)
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < M; ++j) {
            double *dst = f_arr + (size_t)j * (size_t)ldimf + (size_t)k * (size_t)ldimf * (size_t)mdimf;
            const double *src = rhs + (size_t)j * (size_t)L + (size_t)k * (size_t)L * (size_t)M;
            memcpy(dst, src, (size_t)L * sizeof(double));
        }
    }
    return 1;
}

// ============================================================================
// Metal 4 Zero-Copy Unified Memory Octant-Fused Wavefront DOM Radiation Solver
// ============================================================================

typedef struct {
    int ready;
    int topo_ver;
    int ibar, jbar, kbar;
    int nx_g, ny_g, nz_g;
    int n_walls;
    int n_cells_ic;
    int n_slices;

    int *slice_ptr;         // [n_slices + 1] host offsets
    int *slice_ijk;         id<MTLBuffer> buf_slice_ijk;
    int *cell_index;        id<MTLBuffer> buf_cell_index;
    uint8_t *cell_solid;    id<MTLBuffer> buf_cell_solid;
    float *dx;              id<MTLBuffer> buf_dx;
    float *dy;              id<MTLBuffer> buf_dy;
    float *dz;              id<MTLBuffer> buf_dz;
    float *extcoe;          id<MTLBuffer> buf_extcoe;
    float *rte_src;         id<MTLBuffer> buf_rte_src;
    float *uiid;            id<MTLBuffer> buf_uiid;
    float *il_oct;          id<MTLBuffer> buf_il_oct;
    float *cell_ilw_oct;    id<MTLBuffer> buf_cell_ilw_oct;
    int *wall_info;         id<MTLBuffer> buf_wall_info;
    float *wall_rad_out;    id<MTLBuffer> buf_wall_rad_out;
    float *wall_il_gas;     id<MTLBuffer> buf_wall_il_gas;
    float *ang_params;      id<MTLBuffer> buf_ang_params;
} RadiMeshCache;

static RadiMeshCache **g_radi_cache = NULL;
static int g_radi_cap = 0;
static pthread_mutex_t g_radi_lock = PTHREAD_MUTEX_INITIALIZER;

static RadiMeshCache *get_radi_cache(
    int nm, int ibar, int jbar, int kbar,
    int n_walls, int n_cells_ic,
    const double *dx64, const double *dy64, const double *dz64)
{
    pthread_mutex_lock(&g_radi_lock);
    if (nm >= g_radi_cap) {
        int new_cap = nm + 16;
        RadiMeshCache **nc = (RadiMeshCache **)calloc((size_t)new_cap, sizeof(RadiMeshCache *));
        if (g_radi_cache) {
            memcpy(nc, g_radi_cache, (size_t)g_radi_cap * sizeof(RadiMeshCache *));
            free(g_radi_cache);
        }
        g_radi_cache = nc;
        g_radi_cap = new_cap;
    }
    if (!g_radi_cache[nm]) {
        g_radi_cache[nm] = (RadiMeshCache *)calloc(1UL, sizeof(RadiMeshCache));
    }
    RadiMeshCache *c = g_radi_cache[nm];
    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    int wc_alloc = (n_walls > 0) ? n_walls : 1;
    int ic_alloc = (n_cells_ic > 0) ? n_cells_ic : 1;

    if (c->ready && c->ibar == ibar && c->jbar == jbar && c->kbar == kbar &&
        c->n_walls >= wc_alloc && c->n_cells_ic >= ic_alloc) {
        pthread_mutex_unlock(&g_radi_lock);
        return c;
    }

    if (!ensure_metal_initialized()) {
        pthread_mutex_unlock(&g_radi_lock);
        return NULL;
    }

    c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
    c->nx_g = nx_g; c->ny_g = ny_g; c->nz_g = nz_g;
    c->n_walls = wc_alloc;
    c->n_cells_ic = ic_alloc;
    c->n_slices = ibar + jbar + kbar - 2;
    c->topo_ver = -1;

    size_t n_int = (size_t)ibar * (size_t)jbar * (size_t)kbar;
    size_t n_tot = (size_t)nx_g * (size_t)ny_g * (size_t)nz_g;

    free(c->slice_ptr); c->slice_ptr = (int *)calloc((size_t)(c->n_slices + 1), sizeof(int));

    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        #define FREE_RBUF(p, b) do { c->b = nil; free(c->p); c->p = NULL; } while (0)
        FREE_RBUF(slice_ijk, buf_slice_ijk);
        FREE_RBUF(cell_index, buf_cell_index);
        FREE_RBUF(cell_solid, buf_cell_solid);
        FREE_RBUF(dx, buf_dx); FREE_RBUF(dy, buf_dy); FREE_RBUF(dz, buf_dz);
        FREE_RBUF(extcoe, buf_extcoe); FREE_RBUF(rte_src, buf_rte_src); FREE_RBUF(uiid, buf_uiid);
        FREE_RBUF(il_oct, buf_il_oct); FREE_RBUF(cell_ilw_oct, buf_cell_ilw_oct);
        FREE_RBUF(wall_info, buf_wall_info); FREE_RBUF(wall_rad_out, buf_wall_rad_out);
        FREE_RBUF(wall_il_gas, buf_wall_il_gas); FREE_RBUF(ang_params, buf_ang_params);
        #undef FREE_RBUF
        size_t sz = 0;
        #define ALLOC_RBUF(ptr_field, type_t, buf_field, count) do { \
            ptr_field = (type_t *)aligned_shared_alloc((size_t)(count) * sizeof(type_t), &sz); \
            buf_field = [g_device newBufferWithBytesNoCopy:ptr_field length:sz options:MTLResourceStorageModeShared deallocator:nil]; \
        } while (0)

        ALLOC_RBUF(c->slice_ijk,     int,     c->buf_slice_ijk,     n_int * 3UL);
        ALLOC_RBUF(c->cell_index,    int,     c->buf_cell_index,    n_tot);
        ALLOC_RBUF(c->cell_solid,    uint8_t, c->buf_cell_solid,    (size_t)(ic_alloc + 1));
        ALLOC_RBUF(c->dx,            float,   c->buf_dx,            (size_t)nx_g);
        ALLOC_RBUF(c->dy,            float,   c->buf_dy,            (size_t)ny_g);
        ALLOC_RBUF(c->dz,            float,   c->buf_dz,            (size_t)nz_g);
        ALLOC_RBUF(c->extcoe,        float,   c->buf_extcoe,        n_tot);
        ALLOC_RBUF(c->rte_src,       float,   c->buf_rte_src,       n_tot);
        ALLOC_RBUF(c->uiid,          float,   c->buf_uiid,          n_tot);
        ALLOC_RBUF(c->il_oct,        float,   c->buf_il_oct,        n_tot * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->cell_ilw_oct,  float,   c->buf_cell_ilw_oct,  (size_t)ic_alloc * 3UL * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->wall_info,     int,     c->buf_wall_info,     (size_t)wc_alloc * 9UL);
        ALLOC_RBUF(c->wall_rad_out,  float,   c->buf_wall_rad_out,  (size_t)wc_alloc * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->wall_il_gas,   float,   c->buf_wall_il_gas,   (size_t)wc_alloc * MAX_OCT_ANGLES);
        ALLOC_RBUF(c->ang_params,    float,   c->buf_ang_params,    MAX_OCT_ANGLES * 4UL);
        #undef ALLOC_RBUF
    }
    fesetenv(&saved_fenv);

    // Build canonical forward diagonal wavefront slices s = i + j + k (3 .. ibar+jbar+kbar)
    int cursor = 0;
    for (int s = 3; s <= ibar + jbar + kbar; ++s) {
        c->slice_ptr[s - 3] = cursor;
        int kmin = 1, kmax = kbar;
        if (s - ibar - jbar > kmin) kmin = s - ibar - jbar;
        if (s - 2 < kmax) kmax = s - 2;
        for (int k = kmin; k <= kmax; ++k) {
            int rem = s - k;
            int jmin = 1, jmax = jbar;
            if (rem - ibar > jmin) jmin = rem - ibar;
            if (rem - 1 < jmax) jmax = rem - 1;
            for (int j = jmin; j <= jmax; ++j) {
                int i = rem - j;
                c->slice_ijk[cursor * 3 + 0] = i;
                c->slice_ijk[cursor * 3 + 1] = j;
                c->slice_ijk[cursor * 3 + 2] = k;
                cursor++;
            }
        }
    }
    c->slice_ptr[c->n_slices] = cursor;

    for (int i = 0; i < nx_g; ++i) c->dx[i] = (float)dx64[i];
    for (int j = 0; j < ny_g; ++j) c->dy[j] = (float)dy64[j];
    for (int k = 0; k < nz_g; ++k) c->dz[k] = (float)dz64[k];

    c->ready = 1;
    pthread_mutex_unlock(&g_radi_lock);
    return c;
}

int fds_apple_radi3d_prepare_mesh(
    int nm, int topo_ver, int ibar, int jbar, int kbar,
    int n_walls, int n_cells_ic,
    const double *dx64, const double *dy64, const double *dz64,
    const int *cell_index_f, const int *cell_solid_f,
    const int *wall_info_f,
    const double *extcoe64, const double *rte_src64,
    float **out_wall_rad_out, float **out_wall_il_gas)
{
    resolve_env_backend_once();
    if (g_backend_mode != FDS_BACKEND_METAL) return 0;
    RadiMeshCache *c = get_radi_cache(nm, ibar, jbar, kbar, n_walls, n_cells_ic, dx64, dy64, dz64);
    if (!c) return 0;

    size_t n_tot = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    if (c->topo_ver != topo_ver) {
        memcpy(c->cell_index, cell_index_f, n_tot * sizeof(int));
        c->cell_solid[0] = 0;
        for (int ic = 1; ic <= n_cells_ic; ++ic) {
            c->cell_solid[ic] = (uint8_t)(cell_solid_f[ic] != 0 ? 1 : 0);
        }
        if (n_walls > 0) {
            memcpy(c->wall_info, wall_info_f, (size_t)n_walls * 9UL * sizeof(int));
        }
        c->topo_ver = topo_ver;
    }
    fast_f64_to_f32(extcoe64,  c->extcoe,  n_tot);
    fast_f64_to_f32(rte_src64, c->rte_src, n_tot);
    if (out_wall_rad_out) *out_wall_rad_out = c->wall_rad_out;
    if (out_wall_il_gas)  *out_wall_il_gas  = c->wall_il_gas;
    return 1;
}

void fds_apple_radi3d_zero_uiid(int nm, int ibar, int jbar, int kbar) {
    if (!g_radi_cache || nm >= g_radi_cap || !g_radi_cache[nm] || !g_radi_cache[nm]->ready) return;
    RadiMeshCache *c = g_radi_cache[nm];
    size_t n_tot = (size_t)(ibar + 2) * (size_t)(jbar + 2) * (size_t)(kbar + 2);
    memset(c->uiid, 0, n_tot * sizeof(float));
}

void fds_apple_radi3d_get_uiid(int nm, double *uiid_out64) {
    if (!g_radi_cache || nm >= g_radi_cap || !g_radi_cache[nm] || !g_radi_cache[nm]->ready) return;
    RadiMeshCache *c = g_radi_cache[nm];
    size_t n_tot = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fast_f32_to_f64(c->uiid, uiid_out64, n_tot);
}

int fds_apple_radi3d_sweep_octant(
    int nm, int n_walls, int n_cells_ic,
    int k_o, int istep, int jstep, int kstep,
    double amb_il, double rfpi, double rpi, double weigh_cyl,
    const double *ang_dlx, const double *ang_dly, const double *ang_dlz, const double *ang_rsa,
    const float *wall_rad_out_in, float *wall_il_gas_out,
    int n_donor_pts, const int *donor_iio, const int *donor_jjo, const int *donor_kko,
    float *donor_il_out)
{
    if (!g_radi_cache || nm >= g_radi_cap || !g_radi_cache[nm] || !g_radi_cache[nm]->ready) return 0;
    if (k_o <= 0 || k_o > MAX_OCT_ANGLES) return 0;
    RadiMeshCache *c = g_radi_cache[nm];

    for (int a = 0; a < k_o; ++a) {
        c->ang_params[a * 4 + 0] = (float)fabs(ang_dlx[a]);
        c->ang_params[a * 4 + 1] = (float)fabs(ang_dly[a]);
        c->ang_params[a * 4 + 2] = (float)fabs(ang_dlz[a]);
        c->ang_params[a * 4 + 3] = (float)ang_rsa[a];
    }
    if (n_walls > 0 && wall_rad_out_in && wall_rad_out_in != c->wall_rad_out) {
        memcpy(c->wall_rad_out, wall_rad_out_in, (size_t)n_walls * (size_t)k_o * sizeof(float));
    }

    struct {
        uint32_t ibar, jbar, kbar;
        uint32_t nx_g, ny_g, nz_g;
        uint32_t k_o, n_walls, n_cells_ic;
        int32_t  istep, jstep, kstep;
        float    amb_il, rfpi, rpi, weigh_cyl;
    } rp = {
        (uint32_t)c->ibar, (uint32_t)c->jbar, (uint32_t)c->kbar,
        (uint32_t)c->nx_g, (uint32_t)c->ny_g, (uint32_t)c->nz_g,
        (uint32_t)k_o, (uint32_t)(n_walls > 0 ? n_walls : 0),
        (uint32_t)(n_cells_ic > 0 ? n_cells_ic : 1),
        (int32_t)istep, (int32_t)jstep, (int32_t)kstep,
        (float)amb_il, (float)rfpi, (float)rpi, (float)weigh_cyl
    };

    size_t n_tot = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t init_max = n_tot * (size_t)k_o;
    size_t cw_tot = (size_t)rp.n_cells_ic * 3UL * (size_t)k_o;
    if (cw_tot > init_max) init_max = cw_tot;

    int cb_ok = 0;
    fenv_t saved_fenv;
    feholdexcept(&saved_fenv);
    @autoreleasepool {
        FdsMetal4Session m4;
        if (fds_metal4_begin(&m4, nil)) {
            // Metal 4 wavefront path: up to IBAR+JBAR+KBAR slice dispatches in one reusable MTL4 encoder
            fds_metal4_bind_buf(&m4, c->buf_il_oct,       0, 0);
            fds_metal4_bind_buf(&m4, c->buf_cell_ilw_oct, 0, 1);
            fds_metal4_bind_bytes(&m4, &rp, sizeof(rp), 2);
            fds_metal4_dispatch_threads(&m4, g_pso_radi_init_oct, MTLSizeMake(init_max, 1, 1),
                                        MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_radi_init_oct, 256), 1, 1));
            fds_metal4_barrier(&m4);

            if (n_walls > 0) {
                fds_metal4_bind_buf(&m4, c->buf_il_oct,       0, 0);
                fds_metal4_bind_buf(&m4, c->buf_cell_ilw_oct, 0, 1);
                fds_metal4_bind_buf(&m4, c->buf_wall_info,    0, 2);
                fds_metal4_bind_buf(&m4, c->buf_wall_rad_out, 0, 3);
                fds_metal4_bind_bytes(&m4, &rp, sizeof(rp), 4);
                uint32_t tg_x = (uint32_t)((k_o < 16) ? k_o : 16);
                uint32_t tg_y = 256u / tg_x;
                fds_metal4_dispatch_threads(&m4, g_pso_radi_wall_out,
                                            MTLSizeMake((NSUInteger)k_o, (NSUInteger)n_walls, 1),
                                            fds_metal_clamp_tgs_3d(g_pso_radi_wall_out, tg_x, tg_y, 1));
                fds_metal4_barrier(&m4);
            }

            fds_metal4_bind_buf(&m4, c->buf_il_oct,       0, 0);
            fds_metal4_bind_buf(&m4, c->buf_cell_ilw_oct, 0, 1);
            fds_metal4_bind_buf(&m4, c->buf_slice_ijk,    0, 2);
            fds_metal4_bind_buf(&m4, c->buf_cell_index,   0, 3);
            fds_metal4_bind_buf(&m4, c->buf_cell_solid,   0, 4);
            fds_metal4_bind_buf(&m4, c->buf_dx,           0, 5);
            fds_metal4_bind_buf(&m4, c->buf_dy,           0, 6);
            fds_metal4_bind_buf(&m4, c->buf_dz,           0, 7);
            fds_metal4_bind_buf(&m4, c->buf_extcoe,       0, 8);
            fds_metal4_bind_buf(&m4, c->buf_rte_src,      0, 9);
            fds_metal4_bind_buf(&m4, c->buf_ang_params,   0, 10);
            fds_metal4_bind_bytes(&m4, &rp, sizeof(rp), 11);

            for (int s = 0; s < c->n_slices && !m4.overflow; ++s) {
                uint32_t off = (uint32_t)c->slice_ptr[s];
                uint32_t len = (uint32_t)(c->slice_ptr[s + 1] - c->slice_ptr[s]);
                if (len == 0) continue;
                struct { uint32_t off, len; } sp = { off, len };
                fds_metal4_bind_bytes(&m4, &sp, sizeof(sp), 12);
                NSUInteger nthreads = (NSUInteger)len * (NSUInteger)k_o;
                NSUInteger tgs = (nthreads < 256UL) ? ((nthreads + 31UL) & ~31UL) : 256UL;
                tgs = fds_metal_clamp_tgs_1d(g_pso_radi_slice, tgs);
                fds_metal4_dispatch_threads(&m4, g_pso_radi_slice,
                                            MTLSizeMake(nthreads, 1, 1), MTLSizeMake(tgs, 1, 1));
                fds_metal4_barrier(&m4);
            }

            fds_metal4_bind_buf(&m4, c->buf_il_oct,     0, 0);
            fds_metal4_bind_buf(&m4, c->buf_uiid,       0, 1);
            fds_metal4_bind_buf(&m4, c->buf_ang_params, 0, 2);
            fds_metal4_bind_bytes(&m4, &rp, sizeof(rp), 3);
            fds_metal4_dispatch_threads(&m4, g_pso_radi_accum_uiid, MTLSizeMake(n_tot, 1, 1),
                                        MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_radi_accum_uiid, 256), 1, 1));

            if (n_walls > 0) {
                fds_metal4_bind_buf(&m4, c->buf_il_oct,      0, 0);
                fds_metal4_bind_buf(&m4, c->buf_wall_info,   0, 1);
                fds_metal4_bind_buf(&m4, c->buf_wall_il_gas, 0, 2);
                fds_metal4_bind_bytes(&m4, &rp, sizeof(rp), 3);
                uint32_t tg_x = (uint32_t)((k_o < 16) ? k_o : 16);
                uint32_t tg_y = 256u / tg_x;
                fds_metal4_dispatch_threads(&m4, g_pso_radi_wall_in,
                                            MTLSizeMake((NSUInteger)k_o, (NSUInteger)n_walls, 1),
                                            fds_metal_clamp_tgs_3d(g_pso_radi_wall_in, tg_x, tg_y, 1));
            }
            cb_ok = fds_metal4_commit_and_wait(&m4, "radi3d_sweep_m4");
        }
        if (!cb_ok) {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            // 1. Initialize IL & CELL_ILW for octant
            [enc setComputePipelineState:g_pso_radi_init_oct];
            [enc setBuffer:c->buf_il_oct       offset:0 atIndex:0];
            [enc setBuffer:c->buf_cell_ilw_oct offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp)         atIndex:2];
            [enc dispatchThreads:MTLSizeMake(init_max, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_radi_init_oct, 256), 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. Inject outgoing wall intensities
            if (n_walls > 0) {
                [enc setComputePipelineState:g_pso_radi_wall_out];
                [enc setBuffer:c->buf_il_oct       offset:0 atIndex:0];
                [enc setBuffer:c->buf_cell_ilw_oct offset:0 atIndex:1];
                [enc setBuffer:c->buf_wall_info    offset:0 atIndex:2];
                [enc setBuffer:c->buf_wall_rad_out offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp)         atIndex:4];
                uint32_t tg_x = (uint32_t)((k_o < 16) ? k_o : 16);
                uint32_t tg_y = 256u / tg_x;
                [enc dispatchThreads:MTLSizeMake((NSUInteger)k_o, (NSUInteger)n_walls, 1)
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_radi_wall_out, tg_x, tg_y, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 3. Wavefront sweep across all diagonal planes inside the single encoder!
            [enc setComputePipelineState:g_pso_radi_slice];
            [enc setBuffer:c->buf_il_oct       offset:0 atIndex:0];
            [enc setBuffer:c->buf_cell_ilw_oct offset:0 atIndex:1];
            [enc setBuffer:c->buf_slice_ijk    offset:0 atIndex:2];
            [enc setBuffer:c->buf_cell_index   offset:0 atIndex:3];
            [enc setBuffer:c->buf_cell_solid   offset:0 atIndex:4];
            [enc setBuffer:c->buf_dx           offset:0 atIndex:5];
            [enc setBuffer:c->buf_dy           offset:0 atIndex:6];
            [enc setBuffer:c->buf_dz           offset:0 atIndex:7];
            [enc setBuffer:c->buf_extcoe       offset:0 atIndex:8];
            [enc setBuffer:c->buf_rte_src      offset:0 atIndex:9];
            [enc setBuffer:c->buf_ang_params   offset:0 atIndex:10];
            [enc setBytes:&rp length:sizeof(rp)         atIndex:11];

            for (int s = 0; s < c->n_slices; ++s) {
                uint32_t off = (uint32_t)c->slice_ptr[s];
                uint32_t len = (uint32_t)(c->slice_ptr[s + 1] - c->slice_ptr[s]);
                if (len == 0) continue;
                struct { uint32_t off, len; } sp = { off, len };
                [enc setBytes:&sp length:sizeof(sp) atIndex:12];
                NSUInteger nthreads = (NSUInteger)len * (NSUInteger)k_o;
                NSUInteger tgs = (nthreads < 256UL) ? ((nthreads + 31UL) & ~31UL) : 256UL;
                tgs = fds_metal_clamp_tgs_1d(g_pso_radi_slice, tgs);
                [enc dispatchThreads:MTLSizeMake(nthreads, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 4. Accumulate UIID + gather incoming wall intensities
            [enc setComputePipelineState:g_pso_radi_accum_uiid];
            [enc setBuffer:c->buf_il_oct     offset:0 atIndex:0];
            [enc setBuffer:c->buf_uiid       offset:0 atIndex:1];
            [enc setBuffer:c->buf_ang_params offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp)       atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_tot, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_radi_accum_uiid, 256), 1, 1)];

            if (n_walls > 0) {
                [enc setComputePipelineState:g_pso_radi_wall_in];
                [enc setBuffer:c->buf_il_oct      offset:0 atIndex:0];
                [enc setBuffer:c->buf_wall_info   offset:0 atIndex:1];
                [enc setBuffer:c->buf_wall_il_gas offset:0 atIndex:2];
                [enc setBytes:&rp length:sizeof(rp)        atIndex:3];
                uint32_t tg_x = (uint32_t)((k_o < 16) ? k_o : 16);
                uint32_t tg_y = 256u / tg_x;
                [enc dispatchThreads:MTLSizeMake((NSUInteger)k_o, (NSUInteger)n_walls, 1)
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_radi_wall_in, tg_x, tg_y, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "radi3d_sweep");
        }
        }
    }
    fesetenv(&saved_fenv);
    if (!cb_ok) return 0;

    if (n_walls > 0 && wall_il_gas_out && wall_il_gas_out != c->wall_il_gas) {
        memcpy(wall_il_gas_out, c->wall_il_gas, (size_t)n_walls * (size_t)k_o * sizeof(float));
    }
    if (n_donor_pts > 0) {
        size_t sJ = (size_t)c->nx_g;
        size_t sK = (size_t)c->nx_g * (size_t)c->ny_g;
        for (int d = 0; d < n_donor_pts; ++d) {
            size_t c_idx = (size_t)donor_iio[d] + (size_t)donor_jjo[d] * sJ + (size_t)donor_kko[d] * sK;
            memcpy(donor_il_out + (size_t)d * (size_t)k_o,
                   c->il_oct + c_idx * (size_t)k_o,
                   (size_t)k_o * sizeof(float));
        }
    }
    return 1;
}

// ============================================================================
// Phase 2A: Zero-Copy Unified Memory Batched 1D Solid Conduction (HT1D)
// ============================================================================

typedef struct {
    int ready;
    int n_matl;
    int i_max_temp;
    float *mat_k_s;      id<MTLBuffer> buf_mat_k_s;
    float *mat_c_s;      id<MTLBuffer> buf_mat_c_s;
} Ht1dMatlCache;

static Ht1dMatlCache g_ht1d_matl = {0};
static pthread_mutex_t g_ht1d_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int ready;
    int n_lines;
    int total_tmp_len;
    int n_surfs;
    int total_rdx;
    int total_rdxn;
    int total_nodes;
    int total_nmats;

    uint32_t *line_meta;     id<MTLBuffer> buf_line_meta;
    uint32_t *surf_uint;     id<MTLBuffer> buf_surf_uint;
    float    *surf_flt;      id<MTLBuffer> buf_surf_flt;
    float    *surf_rdx;      id<MTLBuffer> buf_surf_rdx;
    float    *surf_rdxn;     id<MTLBuffer> buf_surf_rdxn;
    float    *surf_dxwgt;    id<MTLBuffer> buf_surf_dxwgt;
    uint32_t *node_mat_ptr;  id<MTLBuffer> buf_node_mat_ptr;
    uint32_t *mat_idx_arr;   id<MTLBuffer> buf_mat_idx_arr;
    float    *mat_rho_arr;   id<MTLBuffer> buf_mat_rho_arr;
    float    *mat_vfrac_arr; id<MTLBuffer> buf_mat_vfrac_arr;

    float    *tmp_all;       id<MTLBuffer> buf_tmp_all;
    float    *dtmp_all;      id<MTLBuffer> buf_dtmp_all;
    float    *line_dyn;      id<MTLBuffer> buf_line_dyn;
} Ht1dMeshCache;

static Ht1dMeshCache **g_ht1d_cache = NULL;
static int g_ht1d_cap = 0;

static void free_ht1d_mesh_cache(Ht1dMeshCache *c) {
    if (!c) return;
    c->buf_line_meta = nil; c->buf_surf_uint = nil; c->buf_surf_flt = nil;
    c->buf_surf_rdx = nil; c->buf_surf_rdxn = nil; c->buf_surf_dxwgt = nil;
    c->buf_node_mat_ptr = nil; c->buf_mat_idx_arr = nil;
    c->buf_mat_rho_arr = nil; c->buf_mat_vfrac_arr = nil;
    c->buf_tmp_all = nil; c->buf_dtmp_all = nil; c->buf_line_dyn = nil;
    free(c->line_meta); c->line_meta = NULL;
    free(c->surf_uint); c->surf_uint = NULL;
    free(c->surf_flt);  c->surf_flt  = NULL;
    free(c->surf_rdx);  c->surf_rdx  = NULL;
    free(c->surf_rdxn); c->surf_rdxn = NULL;
    free(c->surf_dxwgt); c->surf_dxwgt = NULL;
    free(c->node_mat_ptr); c->node_mat_ptr = NULL;
    free(c->mat_idx_arr);  c->mat_idx_arr  = NULL;
    free(c->mat_rho_arr);  c->mat_rho_arr  = NULL;
    free(c->mat_vfrac_arr); c->mat_vfrac_arr = NULL;
    free(c->tmp_all);  c->tmp_all  = NULL;
    free(c->dtmp_all); c->dtmp_all = NULL;
    free(c->line_dyn); c->line_dyn = NULL;
    c->ready = 0; c->n_lines = 0; c->total_tmp_len = 0; c->n_surfs = 0;
    c->total_rdx = 0; c->total_rdxn = 0; c->total_nodes = 0; c->total_nmats = 0;
}

static id<MTLBuffer> wrap_shared_buf(void *ptr, size_t aligned_sz) {
    if (!ptr || !g_device || aligned_sz == 0UL) return nil;
    if (aligned_sz > (size_t)[g_device maxBufferLength]) return nil;
    return [g_device newBufferWithBytesNoCopy:ptr
                                       length:aligned_sz
                                      options:MTLResourceStorageModeShared
                                  deallocator:nil];
}

static id<MTLBuffer> wrap_shared_buf_owned(void *ptr, size_t aligned_sz) {
    if (!ptr || !g_device || aligned_sz == 0UL || aligned_sz > (size_t)[g_device maxBufferLength]) {
        free(ptr);
        return nil;
    }
    return [g_device newBufferWithBytesNoCopy:ptr
                                       length:aligned_sz
                                      options:MTLResourceStorageModeShared
                                  deallocator:^(void *p, NSUInteger len) {
                                      (void)len;
                                      free(p);
                                  }];
}

int fds_apple_ht1d_upload_materials(int n_matl, int i_max_temp,
                                    const double *mat_k_s64, const double *mat_c_s64) {
    if (!ensure_metal_initialized()) return 0;
    if (n_matl <= 0 || i_max_temp <= 0) return 0;
    pthread_mutex_lock(&g_ht1d_lock);
    if (g_ht1d_matl.ready && g_ht1d_matl.n_matl == n_matl && g_ht1d_matl.i_max_temp == i_max_temp) {
        pthread_mutex_unlock(&g_ht1d_lock);
        return 1;
    }
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        // Owned by ARC deallocator block — prevents external UAF if metal_ext_kernels retains a ref (GPU-H9)
        g_ht1d_matl.buf_mat_k_s = nil;
        g_ht1d_matl.buf_mat_c_s = nil;
        g_ht1d_matl.mat_k_s = NULL;
        g_ht1d_matl.mat_c_s = NULL;
        size_t total = (size_t)n_matl * (size_t)(i_max_temp + 1);
        size_t sz = 0;
        g_ht1d_matl.mat_k_s = (float *)aligned_shared_alloc(total * sizeof(float), &sz);
        g_ht1d_matl.buf_mat_k_s = wrap_shared_buf_owned(g_ht1d_matl.mat_k_s, sz);
        g_ht1d_matl.mat_c_s = (float *)aligned_shared_alloc(total * sizeof(float), &sz);
        g_ht1d_matl.buf_mat_c_s = wrap_shared_buf_owned(g_ht1d_matl.mat_c_s, sz);
        if (!g_ht1d_matl.buf_mat_k_s || !g_ht1d_matl.buf_mat_c_s) {
            g_ht1d_matl.buf_mat_k_s = nil; g_ht1d_matl.mat_k_s = NULL;
            g_ht1d_matl.buf_mat_c_s = nil; g_ht1d_matl.mat_c_s = NULL;
            g_ht1d_matl.ready = 0;
            fesetenv(&saved);
            pthread_mutex_unlock(&g_ht1d_lock);
            return 0;
        }
        fast_f64_to_f32(mat_k_s64, g_ht1d_matl.mat_k_s, total);
        fast_f64_to_f32(mat_c_s64, g_ht1d_matl.mat_c_s, total);
        g_ht1d_matl.n_matl = n_matl;
        g_ht1d_matl.i_max_temp = i_max_temp;
        g_ht1d_matl.ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_ht1d_lock);
    return 1;
}

int fds_apple_ht1d_prepare_mesh(
    int nm, int n_lines, int total_tmp_len, int n_surfs,
    int total_rdx, int total_rdxn, int total_nodes, int total_nmats,
    const uint32_t *line_meta_in, const uint32_t *surf_uint_in, const float *surf_flt_in,
    const float *surf_rdx_in, const float *surf_rdxn_in, const float *surf_dxwgt_in,
    const uint32_t *node_mat_ptr_in, const uint32_t *mat_idx_in,
    const float *mat_rho_in, const float *mat_vfrac_in)
{
    if (!ensure_metal_initialized()) return 0;
    if (nm < 0 || n_lines <= 0 || total_tmp_len <= 0 || n_surfs <= 0) return 0;

    pthread_mutex_lock(&g_ht1d_lock);
    if (nm >= g_ht1d_cap) {
        int new_cap = (nm + 8 > g_ht1d_cap * 2) ? (nm + 8) : (g_ht1d_cap * 2);
        Ht1dMeshCache **nc = (Ht1dMeshCache **)calloc((size_t)new_cap, sizeof(Ht1dMeshCache *));
        if (g_ht1d_cache) {
            memcpy(nc, g_ht1d_cache, (size_t)g_ht1d_cap * sizeof(Ht1dMeshCache *));
            free(g_ht1d_cache);
        }
        g_ht1d_cache = nc;
        g_ht1d_cap = new_cap;
    }
    if (!g_ht1d_cache[nm]) {
        g_ht1d_cache[nm] = (Ht1dMeshCache *)calloc(1, sizeof(Ht1dMeshCache));
    }
    Ht1dMeshCache *c = g_ht1d_cache[nm];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        free_ht1d_mesh_cache(c);
        size_t sz = 0;
        #define ALLOC_COPY_BUF(ptr, buf, type, count, src) do { \
            size_t cnt_ = ((size_t)(count) > 0) ? (size_t)(count) : 1UL; \
            c->ptr = (type *)aligned_shared_alloc(cnt_ * sizeof(type), &sz); \
            c->buf = wrap_shared_buf(c->ptr, sz); \
            if ((count) > 0 && (src) != NULL) memcpy(c->ptr, (src), (size_t)(count) * sizeof(type)); \
        } while (0)

        ALLOC_COPY_BUF(line_meta,     buf_line_meta,     uint32_t, n_lines * 3,    line_meta_in);
        ALLOC_COPY_BUF(surf_uint,     buf_surf_uint,     uint32_t, n_surfs * 4,    surf_uint_in);
        ALLOC_COPY_BUF(surf_flt,      buf_surf_flt,      float,    n_surfs * 4,    surf_flt_in);
        ALLOC_COPY_BUF(surf_rdx,      buf_surf_rdx,      float,    total_rdx,      surf_rdx_in);
        ALLOC_COPY_BUF(surf_rdxn,     buf_surf_rdxn,     float,    total_rdxn,     surf_rdxn_in);
        ALLOC_COPY_BUF(surf_dxwgt,    buf_surf_dxwgt,    float,    total_rdxn,     surf_dxwgt_in);
        ALLOC_COPY_BUF(node_mat_ptr,  buf_node_mat_ptr,  uint32_t, total_nodes + 1, node_mat_ptr_in);
        ALLOC_COPY_BUF(mat_idx_arr,   buf_mat_idx_arr,   uint32_t, total_nmats,    mat_idx_in);
        ALLOC_COPY_BUF(mat_rho_arr,   buf_mat_rho_arr,   float,    total_nmats,    mat_rho_in);
        ALLOC_COPY_BUF(mat_vfrac_arr, buf_mat_vfrac_arr, float,    total_nmats,    mat_vfrac_in);

        c->tmp_all  = (float *)aligned_shared_alloc((size_t)total_tmp_len * sizeof(float), &sz);
        c->buf_tmp_all  = wrap_shared_buf(c->tmp_all, sz);
        c->dtmp_all = (float *)aligned_shared_alloc((size_t)total_tmp_len * sizeof(float), &sz);
        c->buf_dtmp_all = wrap_shared_buf(c->dtmp_all, sz);
        c->line_dyn = (float *)aligned_shared_alloc((size_t)n_lines * 16UL * sizeof(float), &sz);
        c->buf_line_dyn = wrap_shared_buf(c->line_dyn, sz);
        #undef ALLOC_COPY_BUF

        c->n_lines = n_lines;
        c->total_tmp_len = total_tmp_len;
        c->n_surfs = n_surfs;
        c->total_rdx = total_rdx;
        c->total_rdxn = total_rdxn;
        c->total_nodes = total_nodes;
        c->total_nmats = total_nmats;
        c->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_ht1d_lock);
    return 1;
}

int fds_apple_ht1d_solve_batch(
    int nm, int n_lines, int total_tmp_len,
    int radiation, int check_substep, int wall_inc,
    double dt_bc, double sigma, double tmp_min, double tmp_max,
    float *tmp_all_io, float *dtmp_all_out, float *line_dyn_io)
{
    if (!g_ht1d_matl.ready || !g_ht1d_cache || nm >= g_ht1d_cap || !g_ht1d_cache[nm] || !g_ht1d_cache[nm]->ready)
        return 0;
    Ht1dMeshCache *c = g_ht1d_cache[nm];
    if (c->n_lines != n_lines || c->total_tmp_len != total_tmp_len) return 0;

    memcpy(c->tmp_all,  tmp_all_io,  (size_t)total_tmp_len * sizeof(float));
    memcpy(c->line_dyn, line_dyn_io, (size_t)n_lines * 16UL * sizeof(float));

    struct {
        uint32_t n_lines, mat_stride, i_max_temp, radiation, check_substep, wall_inc;
        float    dt_bc, sigma, tmp_min, tmp_max;
    } hp = {
        (uint32_t)n_lines, (uint32_t)(g_ht1d_matl.i_max_temp + 1), (uint32_t)g_ht1d_matl.i_max_temp,
        (uint32_t)(radiation != 0 ? 1 : 0), (uint32_t)(check_substep != 0 ? 1 : 0), (uint32_t)wall_inc,
        (float)dt_bc, (float)sigma, (float)tmp_min, (float)tmp_max
    };

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_ht1d_cn];
            [enc setBuffer:c->buf_tmp_all            offset:0 atIndex:0];
            [enc setBuffer:c->buf_dtmp_all           offset:0 atIndex:1];
            [enc setBuffer:c->buf_line_dyn           offset:0 atIndex:2];
            [enc setBuffer:c->buf_line_meta          offset:0 atIndex:3];
            [enc setBuffer:c->buf_surf_uint          offset:0 atIndex:4];
            [enc setBuffer:c->buf_surf_flt           offset:0 atIndex:5];
            [enc setBuffer:c->buf_surf_rdx           offset:0 atIndex:6];
            [enc setBuffer:c->buf_surf_rdxn          offset:0 atIndex:7];
            [enc setBuffer:c->buf_surf_dxwgt         offset:0 atIndex:8];
            [enc setBuffer:c->buf_node_mat_ptr       offset:0 atIndex:9];
            [enc setBuffer:c->buf_mat_idx_arr        offset:0 atIndex:10];
            [enc setBuffer:c->buf_mat_rho_arr        offset:0 atIndex:11];
            [enc setBuffer:c->buf_mat_vfrac_arr      offset:0 atIndex:12];
            [enc setBuffer:g_ht1d_matl.buf_mat_k_s   offset:0 atIndex:13];
            [enc setBuffer:g_ht1d_matl.buf_mat_c_s   offset:0 atIndex:14];
            [enc setBytes:&hp length:sizeof(hp)               atIndex:15];
            NSUInteger tgs = fds_metal_clamp_tgs_1d(g_pso_ht1d_cn, (n_lines < 128) ? 64UL : 128UL);
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_lines, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "ht1d_cn");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    memcpy(tmp_all_io,   c->tmp_all,  (size_t)total_tmp_len * sizeof(float));
    memcpy(dtmp_all_out, c->dtmp_all, (size_t)total_tmp_len * sizeof(float));
    memcpy(line_dyn_io,  c->line_dyn, (size_t)n_lines * 16UL * sizeof(float));
    return 1;
}

// ============================================================================
// Phase 2B: Zero-Copy Unified Memory Explicit 3D Transport (MASS, DIVG, VELO)
// ============================================================================

typedef struct {
    int ready;
    int i_max_temp;
    int n_total_scalars;
    int n_tracked_species;
    float *dz_tab;      id<MTLBuffer> buf_dz_tab;
    float *hsens_tab;   id<MTLBuffer> buf_hsens_tab;
    float *cpz_tab;     id<MTLBuffer> buf_cpz_tab;
    float *cpbar_tab;   id<MTLBuffer> buf_cpbar_tab;
    float *krsqmw_tab;  id<MTLBuffer> buf_krsqmw_tab;
    float *mursqmw_tab; id<MTLBuffer> buf_mursqmw_tab;
    float *rsq_mw;      id<MTLBuffer> buf_rsq_mw;
    float *mwr_z;       id<MTLBuffer> buf_mwr_z;
    float *sct_fac;     id<MTLBuffer> buf_sct_fac;
} ThermoTableCache;

static ThermoTableCache g_thermo = {0};
static pthread_mutex_t g_trans_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int ready;
    int ibar, jbar, kbar;
    int nx_g, ny_g, nz_g;
    int nx_p, ny_p, nz_p;
    int nx_u, ny_v, nz_w;
    int n_total_scalars;
    int n_tracked_species;
    int divg_state_resident;

    // Velocity & state buffers (shared across MASS, DIVG, VELO!)
    float *u_f32;          id<MTLBuffer> buf_u;
    float *v_f32;          id<MTLBuffer> buf_v;
    float *w_f32;          id<MTLBuffer> buf_w;
    float *rho_f32;        id<MTLBuffer> buf_rho;
    float *tmp_f32;        id<MTLBuffer> buf_tmp;
    float *zz_f32;         id<MTLBuffer> buf_zz;
    float *mu_f32;         id<MTLBuffer> buf_mu;
    float *mu_dns_f32;     id<MTLBuffer> buf_mu_dns;
    float *dp_f32;         id<MTLBuffer> buf_dp;

    // Transport work & output buffers
    float *scalar_pad;     id<MTLBuffer> buf_scalar_pad; // (n_total_scalars + 1) * n_pad
    float *rho_hs_pad;     id<MTLBuffer> buf_rho_hs_pad; // n_pad
    float *rho_d;          id<MTLBuffer> buf_rho_d;      // n_total_scalars * n_reg
    float *rd_dzdx;        id<MTLBuffer> buf_rd_dzdx;    // n_total_scalars * n_reg (dedicated so fx/fy/fz free!)
    float *rd_dzdy;        id<MTLBuffer> buf_rd_dzdy;
    float *rd_dzdz;        id<MTLBuffer> buf_rd_dzdz;
    float *fx;             id<MTLBuffer> buf_fx;         // (n_total_scalars + 1) * n_reg
    float *fy;             id<MTLBuffer> buf_fy;
    float *fz;             id<MTLBuffer> buf_fz;
    float *cp;             id<MTLBuffer> buf_cp;
    float *rhg;            id<MTLBuffer> buf_rhg;
    float *kp;             id<MTLBuffer> buf_kp;
    float *dzmax;          id<MTLBuffer> buf_dzmax;
    float *kdtdx;          id<MTLBuffer> buf_kdtdx;
    float *kdtdy;          id<MTLBuffer> buf_kdtdy;
    float *kdtdz;          id<MTLBuffer> buf_kdtdz;
    float *u_dot_del_hs;    id<MTLBuffer> buf_u_dot_del_hs; // Fused enthalpy advection divergence
    float *dp_spec_adv;     id<MTLBuffer> buf_dp_spec_adv;  // Fused species advection DP contribution
    float *del_rho_d_del_z; id<MTLBuffer> buf_del_rho_d_del_z; // n_total_scalars * n_reg
    float *dp_heat_comb;    id<MTLBuffer> buf_dp_heat_comb;    // Fused div(h*rd*gz)+delkdelt-u*grad(hs)

    // VELO Deardorff & Momentum Flux buffers (omx/omy/omz/txy/txz/tyz & uc0/1/2 stay GPU-resident!)
    float *les_delta;      id<MTLBuffer> buf_les_delta;
    float *uc0;            id<MTLBuffer> buf_uc0; // float4 * n_reg
    float *uc1;            id<MTLBuffer> buf_uc1;
    float *uc2;            id<MTLBuffer> buf_uc2;
    float *omx;            id<MTLBuffer> buf_omx;
    float *omy;            id<MTLBuffer> buf_omy;
    float *omz;            id<MTLBuffer> buf_omz;
    float *txy;            id<MTLBuffer> buf_txy;
    float *txz;            id<MTLBuffer> buf_txz;
    float *tyz;            id<MTLBuffer> buf_tyz;
    float *fvx;            id<MTLBuffer> buf_fvx;
    float *fvy;            id<MTLBuffer> buf_fvy;
    float *fvz;            id<MTLBuffer> buf_fvz;

    // 1D geometry (packed: rdx, rdy, rdz, rdxn, rdyn, rdzn, rho0, gx, gy, gz)
    int    geom_1d_len;
    float *geom_1d;        id<MTLBuffer> buf_geom_1d;
    float *rdxn_f32;       id<MTLBuffer> buf_rdxn;
    float *rdyn_f32;       id<MTLBuffer> buf_rdyn;
    float *rdzn_f32;       id<MTLBuffer> buf_rdzn;

    // Cached static mesh topology (uploaded once per topo_ver!)
    int      topo_ver;
    int      n_cells_ic_cur;
    int      n_ext_walls_cur;
    int      n_edges_cur;
    int      n_cells_ic_cap;
    int      n_ext_walls_cap;
    int      n_edges_cap;
    int32_t *cell_index;   id<MTLBuffer> buf_cell_index;
    uint8_t *cell_solid;   id<MTLBuffer> buf_cell_solid;
    int32_t *cell_edge;    id<MTLBuffer> buf_cell_edge;
    uint8_t *cell_wall_mask;    id<MTLBuffer> buf_cell_wall_mask;
    uint8_t *cell_offwall_mask; id<MTLBuffer> buf_cell_offwall_mask;
    uint8_t *divg_zero_mask;    id<MTLBuffer> buf_divg_zero_mask;
    uint32_t *ext_pairs;   id<MTLBuffer> buf_ext_pairs;
    uint32_t *ext_bc;      id<MTLBuffer> buf_ext_bc;
    float   *ext_uvw;      id<MTLBuffer> buf_ext_uvw;
    float   *edge_omega;   id<MTLBuffer> buf_edge_omega;
    float   *edge_tau;     id<MTLBuffer> buf_edge_tau;

    // Cross-routine Unified Memory residency tags (COMPUTE_VISCOSITY -> MASS -> VELOCITY_FLUX -> DIVG)
    const double *res_u;
    const double *res_v;
    const double *res_w;
    const double *res_rho;
    const double *res_zz;
    const double *res_mu;
    const double *res_mu_dns;
    int res_uvw_valid;
    int res_rho_valid;
    int res_zz_valid;
    int res_mu_valid;
    int res_mudns_valid;
    int divg_enth_ready;
    int divg_spec_ready;
} TransportMeshCache;

static TransportMeshCache **g_trans_cache = NULL;
static int g_trans_cap = 0;

typedef struct {
    uint32_t ibar, jbar, kbar;
    uint32_t nx_g, ny_g, nz_g;
    uint32_t nx_p, ny_p, nz_p;
    uint32_t nx_u, ny_v, nz_w;
    uint32_t n_total_scalars;
    uint32_t n_tracked_species;
    uint32_t n_fields;
    uint32_t mw_corr;
    uint32_t limiter;
    uint32_t i_max_temp;
    uint32_t tab_stride;
    uint32_t sim_mode;
    uint32_t const_gamma;
    uint32_t check_vn;
    uint32_t compute_enthalpy;
    uint32_t do_diff_zerosum;
    uint32_t n_ext_walls;
    uint32_t n_cells_ic;
    uint32_t n_edges;
    float rsc_t;
    float rpr_t;
    float cpopr;
    float c_deardorff;
    float tf_w0;
    float tf_w1;
    float foth;
} TransParamsC;

static TransportMeshCache *get_or_init_transport_cache(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species)
{
    if (!ensure_metal_initialized()) return NULL;
    if (nm < 0 || ibar <= 0 || jbar <= 0 || kbar <= 0 || n_total_scalars <= 0) return NULL;

    pthread_mutex_lock(&g_trans_lock);
    if (nm >= g_trans_cap) {
        int new_cap = (nm + 8 > g_trans_cap * 2) ? (nm + 8) : (g_trans_cap * 2);
        TransportMeshCache **nc = (TransportMeshCache **)calloc((size_t)new_cap, sizeof(TransportMeshCache *));
        if (g_trans_cache) {
            memcpy(nc, g_trans_cache, (size_t)g_trans_cap * sizeof(TransportMeshCache *));
            free(g_trans_cache);
        }
        g_trans_cache = nc;
        g_trans_cap = new_cap;
    }
    if (!g_trans_cache[nm]) {
        g_trans_cache[nm] = (TransportMeshCache *)calloc(1, sizeof(TransportMeshCache));
    }
    TransportMeshCache *c = g_trans_cache[nm];
    if (c->ready && c->ibar == ibar && c->jbar == jbar && c->kbar == kbar &&
        c->n_total_scalars == n_total_scalars && c->n_tracked_species == n_tracked_species) {
        pthread_mutex_unlock(&g_trans_lock);
        return c;
    }

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        // Free previous allocations if dimensions changed
        #define FREE_TBUF(p, b) do { c->b = nil; free(c->p); c->p = NULL; } while (0)
        FREE_TBUF(u_f32, buf_u); FREE_TBUF(v_f32, buf_v); FREE_TBUF(w_f32, buf_w);
        FREE_TBUF(rho_f32, buf_rho); FREE_TBUF(tmp_f32, buf_tmp); FREE_TBUF(zz_f32, buf_zz);
        FREE_TBUF(mu_f32, buf_mu); FREE_TBUF(mu_dns_f32, buf_mu_dns); FREE_TBUF(dp_f32, buf_dp);
        FREE_TBUF(scalar_pad, buf_scalar_pad); FREE_TBUF(rho_hs_pad, buf_rho_hs_pad);
        FREE_TBUF(rho_d, buf_rho_d);
        FREE_TBUF(rd_dzdx, buf_rd_dzdx); FREE_TBUF(rd_dzdy, buf_rd_dzdy); FREE_TBUF(rd_dzdz, buf_rd_dzdz);
        FREE_TBUF(fx, buf_fx); FREE_TBUF(fy, buf_fy); FREE_TBUF(fz, buf_fz);
        FREE_TBUF(cp, buf_cp); FREE_TBUF(rhg, buf_rhg); FREE_TBUF(kp, buf_kp); FREE_TBUF(dzmax, buf_dzmax);
        FREE_TBUF(kdtdx, buf_kdtdx); FREE_TBUF(kdtdy, buf_kdtdy); FREE_TBUF(kdtdz, buf_kdtdz);
        FREE_TBUF(u_dot_del_hs, buf_u_dot_del_hs); FREE_TBUF(dp_spec_adv, buf_dp_spec_adv);
        FREE_TBUF(del_rho_d_del_z, buf_del_rho_d_del_z); FREE_TBUF(dp_heat_comb, buf_dp_heat_comb);
        FREE_TBUF(les_delta, buf_les_delta);
        FREE_TBUF(uc0, buf_uc0); FREE_TBUF(uc1, buf_uc1); FREE_TBUF(uc2, buf_uc2);
        FREE_TBUF(omx, buf_omx); FREE_TBUF(omy, buf_omy); FREE_TBUF(omz, buf_omz);
        FREE_TBUF(txy, buf_txy); FREE_TBUF(txz, buf_txz); FREE_TBUF(tyz, buf_tyz);
        FREE_TBUF(fvx, buf_fvx); FREE_TBUF(fvy, buf_fvy); FREE_TBUF(fvz, buf_fvz);
        FREE_TBUF(geom_1d, buf_geom_1d); FREE_TBUF(rdxn_f32, buf_rdxn);
        FREE_TBUF(rdyn_f32, buf_rdyn); FREE_TBUF(rdzn_f32, buf_rdzn);
        FREE_TBUF(cell_index, buf_cell_index); FREE_TBUF(cell_solid, buf_cell_solid);
        FREE_TBUF(cell_edge, buf_cell_edge);
        FREE_TBUF(cell_wall_mask, buf_cell_wall_mask); FREE_TBUF(cell_offwall_mask, buf_cell_offwall_mask);
        FREE_TBUF(divg_zero_mask, buf_divg_zero_mask);
        FREE_TBUF(ext_pairs, buf_ext_pairs);
        FREE_TBUF(ext_bc, buf_ext_bc); FREE_TBUF(ext_uvw, buf_ext_uvw);
        FREE_TBUF(edge_omega, buf_edge_omega); FREE_TBUF(edge_tau, buf_edge_tau);
        #undef FREE_TBUF

        c->ibar = ibar; c->jbar = jbar; c->kbar = kbar;
        c->nx_g = ibar + 2; c->ny_g = jbar + 2; c->nz_g = kbar + 2;
        c->nx_p = ibar + 4; c->ny_p = jbar + 4; c->nz_p = kbar + 4;
        c->nx_u = ibar + 3; c->ny_v = jbar + 3; c->nz_w = kbar + 3;
        c->n_total_scalars = n_total_scalars;
        c->n_tracked_species = n_tracked_species;

        size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
        size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
        size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
        size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
        size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
        size_t n_sc  = (size_t)n_total_scalars;
        size_t sz = 0;

        #define ALLOC_TBUF(p, b, type, cnt) do { \
            c->p = (type *)aligned_shared_alloc((cnt) * sizeof(type), &sz); \
            c->b = wrap_shared_buf(c->p, sz); \
        } while (0)

        ALLOC_TBUF(u_f32, buf_u, float, n_u);
        ALLOC_TBUF(v_f32, buf_v, float, n_v);
        ALLOC_TBUF(w_f32, buf_w, float, n_w);
        ALLOC_TBUF(rho_f32, buf_rho, float, n_pad);
        ALLOC_TBUF(tmp_f32, buf_tmp, float, n_pad);
        ALLOC_TBUF(zz_f32, buf_zz, float, n_pad * n_sc);
        ALLOC_TBUF(mu_f32, buf_mu, float, n_reg);
        ALLOC_TBUF(mu_dns_f32, buf_mu_dns, float, n_reg);
        ALLOC_TBUF(dp_f32, buf_dp, float, n_reg);

        ALLOC_TBUF(scalar_pad, buf_scalar_pad, float, n_pad * (n_sc + 1UL));
        ALLOC_TBUF(rho_hs_pad, buf_rho_hs_pad, float, n_pad);
        ALLOC_TBUF(rho_d, buf_rho_d, float, n_reg * n_sc);
        ALLOC_TBUF(rd_dzdx, buf_rd_dzdx, float, n_reg * n_sc);
        ALLOC_TBUF(rd_dzdy, buf_rd_dzdy, float, n_reg * n_sc);
        ALLOC_TBUF(rd_dzdz, buf_rd_dzdz, float, n_reg * n_sc);
        ALLOC_TBUF(fx, buf_fx, float, n_reg * (n_sc + 1UL));
        ALLOC_TBUF(fy, buf_fy, float, n_reg * (n_sc + 1UL));
        ALLOC_TBUF(fz, buf_fz, float, n_reg * (n_sc + 1UL));
        ALLOC_TBUF(cp, buf_cp, float, n_reg);
        ALLOC_TBUF(rhg, buf_rhg, float, n_reg);
        ALLOC_TBUF(kp, buf_kp, float, n_reg);
        ALLOC_TBUF(dzmax, buf_dzmax, float, n_reg);
        ALLOC_TBUF(kdtdx, buf_kdtdx, float, n_reg);
        ALLOC_TBUF(kdtdy, buf_kdtdy, float, n_reg);
        ALLOC_TBUF(kdtdz, buf_kdtdz, float, n_reg);
        ALLOC_TBUF(u_dot_del_hs, buf_u_dot_del_hs, float, n_reg);
        ALLOC_TBUF(dp_spec_adv, buf_dp_spec_adv, float, n_reg);
        ALLOC_TBUF(del_rho_d_del_z, buf_del_rho_d_del_z, float, n_reg * n_sc);
        ALLOC_TBUF(dp_heat_comb, buf_dp_heat_comb, float, n_reg);

        ALLOC_TBUF(les_delta, buf_les_delta, float, n_reg);
        ALLOC_TBUF(uc0, buf_uc0, float, n_reg * 4UL);
        ALLOC_TBUF(uc1, buf_uc1, float, n_reg * 4UL);
        ALLOC_TBUF(uc2, buf_uc2, float, n_reg * 4UL);
        ALLOC_TBUF(omx, buf_omx, float, n_reg);
        ALLOC_TBUF(omy, buf_omy, float, n_reg);
        ALLOC_TBUF(omz, buf_omz, float, n_reg);
        ALLOC_TBUF(txy, buf_txy, float, n_reg);
        ALLOC_TBUF(txz, buf_txz, float, n_reg);
        ALLOC_TBUF(tyz, buf_tyz, float, n_reg);
        ALLOC_TBUF(fvx, buf_fvx, float, n_reg);
        ALLOC_TBUF(fvy, buf_fvy, float, n_reg);
        ALLOC_TBUF(fvz, buf_fvz, float, n_reg);

        c->geom_1d_len = c->nx_g + c->ny_g + c->nz_g + (ibar + 1) + (jbar + 1) + (kbar + 1) + c->nz_g + 3 * (ibar + 1);
        ALLOC_TBUF(geom_1d, buf_geom_1d, float, (size_t)c->geom_1d_len);
        ALLOC_TBUF(rdxn_f32, buf_rdxn, float, (size_t)(ibar + 1));
        ALLOC_TBUF(rdyn_f32, buf_rdyn, float, (size_t)(jbar + 1));
        ALLOC_TBUF(rdzn_f32, buf_rdzn, float, (size_t)(kbar + 1));
        ALLOC_TBUF(cell_index, buf_cell_index, int32_t, n_reg);
        ALLOC_TBUF(cell_wall_mask, buf_cell_wall_mask, uint8_t, n_reg);
        ALLOC_TBUF(cell_offwall_mask, buf_cell_offwall_mask, uint8_t, n_reg);
        ALLOC_TBUF(divg_zero_mask, buf_divg_zero_mask, uint8_t, n_reg);
        #undef ALLOC_TBUF

        c->topo_ver = -1;
        c->n_cells_ic_cur = 0; c->n_ext_walls_cur = 0; c->n_edges_cur = 0;
        c->n_cells_ic_cap = 0;
        c->n_ext_walls_cap = 0;
        c->n_edges_cap = 0;
        c->res_uvw_valid = 0;
        c->res_rho_valid = 0;
        c->res_zz_valid = 0;
        c->res_mu_valid = 0;
        c->res_mudns_valid = 0;
        c->divg_enth_ready = 0;
        c->divg_spec_ready = 0;
        c->divg_state_resident = 0;
        c->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_trans_lock);
    return c;
}

static void ensure_trans_topo_caps(TransportMeshCache *c, int n_cells_ic, int n_ext_walls, int n_edges) {
    size_t sz = 0;
    if (n_cells_ic + 1 > c->n_cells_ic_cap) {
        int cap = (n_cells_ic + 64 > c->n_cells_ic_cap * 2) ? (n_cells_ic + 64) : (c->n_cells_ic_cap * 2);
        c->buf_cell_solid = nil; free(c->cell_solid);
        c->buf_cell_edge  = nil; free(c->cell_edge);
        c->cell_solid = (uint8_t *)aligned_shared_alloc((size_t)cap * sizeof(uint8_t), &sz);
        c->buf_cell_solid = wrap_shared_buf(c->cell_solid, sz);
        c->cell_edge  = (int32_t *)aligned_shared_alloc((size_t)cap * 12UL * sizeof(int32_t), &sz);
        c->buf_cell_edge  = wrap_shared_buf(c->cell_edge, sz);
        c->n_cells_ic_cap = cap;
    }
    if (n_ext_walls > c->n_ext_walls_cap) {
        int cap = (n_ext_walls + 64 > c->n_ext_walls_cap * 2) ? (n_ext_walls + 64) : (c->n_ext_walls_cap * 2);
        c->buf_ext_pairs = nil; free(c->ext_pairs);
        c->buf_ext_bc    = nil; free(c->ext_bc);
        c->buf_ext_uvw   = nil; free(c->ext_uvw);
        c->ext_pairs = (uint32_t *)aligned_shared_alloc((size_t)cap * 2UL * sizeof(uint32_t), &sz);
        c->buf_ext_pairs = wrap_shared_buf(c->ext_pairs, sz);
        c->ext_bc    = (uint32_t *)aligned_shared_alloc((size_t)cap * 3UL * sizeof(uint32_t), &sz);
        c->buf_ext_bc    = wrap_shared_buf(c->ext_bc, sz);
        c->ext_uvw   = (float *)aligned_shared_alloc((size_t)cap * 4UL * sizeof(float), &sz);
        c->buf_ext_uvw   = wrap_shared_buf(c->ext_uvw, sz);
        c->n_ext_walls_cap = cap;
    }
    if (n_edges + 1 > c->n_edges_cap) {
        int cap = (n_edges + 64 > c->n_edges_cap * 2) ? (n_edges + 64) : (c->n_edges_cap * 2);
        c->buf_edge_omega = nil; free(c->edge_omega);
        c->buf_edge_tau   = nil; free(c->edge_tau);
        c->edge_omega = (float *)aligned_shared_alloc((size_t)cap * 4UL * sizeof(float), &sz);
        c->buf_edge_omega = wrap_shared_buf(c->edge_omega, sz);
        c->edge_tau   = (float *)aligned_shared_alloc((size_t)cap * 4UL * sizeof(float), &sz);
        c->buf_edge_tau   = wrap_shared_buf(c->edge_tau, sz);
        c->n_edges_cap = cap;
    }
}

static TransParamsC make_trans_params(const TransportMeshCache *c) {
    TransParamsC p;
    memset(&p, 0, sizeof(p));
    p.ibar = (uint32_t)c->ibar; p.jbar = (uint32_t)c->jbar; p.kbar = (uint32_t)c->kbar;
    p.nx_g = (uint32_t)c->nx_g; p.ny_g = (uint32_t)c->ny_g; p.nz_g = (uint32_t)c->nz_g;
    p.nx_p = (uint32_t)c->nx_p; p.ny_p = (uint32_t)c->ny_p; p.nz_p = (uint32_t)c->nz_p;
    p.nx_u = (uint32_t)c->nx_u; p.ny_v = (uint32_t)c->ny_v; p.nz_w = (uint32_t)c->nz_w;
    p.n_total_scalars   = (uint32_t)c->n_total_scalars;
    p.n_tracked_species = (uint32_t)c->n_tracked_species;
    p.i_max_temp        = (uint32_t)g_thermo.i_max_temp;
    p.tab_stride        = (uint32_t)(g_thermo.i_max_temp + 1);
    return p;
}

int fds_apple_set_thermo_tables(
    int i_max_temp, int n_total_scalars, int n_tracked_species,
    const double *dz_tab64, const double *hsens_tab64, const double *cpz_tab64,
    const double *cpbar_tab64,
    const double *krsqmw_tab64, const double *mursqmw_tab64,
    const double *rsq_mw64, const double *mwr_z64, const double *sct_fac64)
{
    if (!ensure_metal_initialized()) return 0;
    pthread_mutex_lock(&g_trans_lock);
    if (g_thermo.ready && g_thermo.i_max_temp == i_max_temp &&
        g_thermo.n_total_scalars == n_total_scalars && g_thermo.n_tracked_species == n_tracked_species) {
        pthread_mutex_unlock(&g_trans_lock);
        return 1;
    }
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        size_t stride = (size_t)(i_max_temp + 1);
        size_t n_tab  = stride * (size_t)n_total_scalars;
        size_t n_trk  = stride * (size_t)n_tracked_species;
        size_t sz = 0;
        #define UPLOAD_TAB(p, b, cnt, src64) do { \
            g_thermo.b = nil; free(g_thermo.p); g_thermo.p = NULL; \
            size_t c_ = ((cnt) > 0) ? (cnt) : 1UL; \
            g_thermo.p = (float *)aligned_shared_alloc(c_ * sizeof(float), &sz); \
            g_thermo.b = wrap_shared_buf(g_thermo.p, sz); \
            if (!g_thermo.p || !g_thermo.b) upload_ok = 0; \
            else if ((cnt) > 0 && (src64)) fast_f64_to_f32((src64), g_thermo.p, (cnt)); \
        } while (0)
        #define UPLOAD_TAB_OWNED(p, b, cnt, src64) do { \
            g_thermo.b = nil; g_thermo.p = NULL; \
            size_t c_ = ((cnt) > 0) ? (cnt) : 1UL; \
            g_thermo.p = (float *)aligned_shared_alloc(c_ * sizeof(float), &sz); \
            g_thermo.b = wrap_shared_buf_owned(g_thermo.p, sz); \
            if (!g_thermo.b) { g_thermo.p = NULL; upload_ok = 0; } \
            else if ((cnt) > 0 && (src64)) fast_f64_to_f32((src64), g_thermo.p, (cnt)); \
        } while (0)
        int upload_ok = 1;

        UPLOAD_TAB(dz_tab,            buf_dz_tab,      n_tab,                      dz_tab64);
        UPLOAD_TAB(hsens_tab,         buf_hsens_tab,   n_tab,                      hsens_tab64);
        UPLOAD_TAB(cpz_tab,           buf_cpz_tab,     n_tab,                      cpz_tab64);
        UPLOAD_TAB(cpbar_tab,         buf_cpbar_tab,   n_trk,                      cpbar_tab64);
        UPLOAD_TAB(krsqmw_tab,        buf_krsqmw_tab,  n_tab,                      krsqmw_tab64);
        UPLOAD_TAB_OWNED(mursqmw_tab, buf_mursqmw_tab, n_tab,                      mursqmw_tab64);
        UPLOAD_TAB_OWNED(rsq_mw,      buf_rsq_mw,      (size_t)n_tracked_species,  rsq_mw64);
        UPLOAD_TAB(mwr_z,             buf_mwr_z,       (size_t)n_tracked_species,  mwr_z64);
        UPLOAD_TAB(sct_fac,           buf_sct_fac,     (size_t)n_total_scalars,    sct_fac64);
        #undef UPLOAD_TAB
        #undef UPLOAD_TAB_OWNED

        if (!upload_ok) {
            g_thermo.ready = 0;
            fesetenv(&saved);
            pthread_mutex_unlock(&g_trans_lock);
            return 0;
        }
        g_thermo.i_max_temp        = i_max_temp;
        g_thermo.n_total_scalars   = n_total_scalars;
        g_thermo.n_tracked_species = n_tracked_species;
        g_thermo.ready             = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_trans_lock);
    return 1;
}

void fds_apple_trans_invalidate_all(void) {
    if (!g_trans_cache) return;
    for (int i = 0; i < g_trans_cap; ++i) {
        TransportMeshCache *c = g_trans_cache[i];
        if (!c) continue;
        c->res_uvw_valid = 0;
        c->res_rho_valid = 0;
        c->res_zz_valid = 0;
        c->res_mu_valid = 0;
        c->res_mudns_valid = 0;
        c->divg_enth_ready = 0;
        c->divg_spec_ready = 0;
        c->divg_state_resident = 0;
    }
}

int fds_apple_velo_get_edge_bufs(int nm, float **out_omega, float **out_tau) {
    if (!g_trans_cache || nm >= g_trans_cap || !g_trans_cache[nm] || g_trans_cache[nm]->topo_ver < 0)
        return 0;
    TransportMeshCache *c = g_trans_cache[nm];
    if (out_omega) *out_omega = c->edge_omega;
    if (out_tau)   *out_tau   = c->edge_tau;
    return 1;
}

// 0. Static Topology & 1D Geometry Upload (called ONCE per mesh, or only when OBST_CREATED_OR_REMOVED!)
int fds_apple_upload_trans_topo(
    int nm, int topo_ver,
    int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int n_cells_ic, int n_ext_walls, int n_edges,
    const int32_t *cell_index_in, const int32_t *cell_solid_in, const int32_t *cell_edge_in,
    const int32_t *wall_mask_in, const int32_t *offwall_mask_in, const int32_t *divg_zero_mask_in,
    const uint32_t *ext_pairs_in, const uint32_t *ext_bc_in,
    const double *rdx64, const double *rdy64, const double *rdz64,
    const double *rdxn64, const double *rdyn64, const double *rdzn64,
    const double *rho0_64, const double *les_delta64)
{
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c) return 0;
    if (c->topo_ver == topo_ver) return 1;

    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        ensure_trans_topo_caps(c, n_cells_ic, n_ext_walls > 0 ? n_ext_walls : 1, n_edges > 0 ? n_edges : 1);
    }

    memcpy(c->cell_index, cell_index_in, n_reg * sizeof(int32_t));
    for (int ic = 0; ic <= n_cells_ic; ++ic) c->cell_solid[ic] = (cell_solid_in[ic] != 0) ? 1u : 0u;
    memcpy(c->cell_edge, cell_edge_in, (size_t)(n_cells_ic + 1) * 12UL * sizeof(int32_t));
    for (size_t gi = 0; gi < n_reg; ++gi) {
        c->cell_wall_mask[gi]    = (uint8_t)(wall_mask_in[gi] & 0xFF);
        c->cell_offwall_mask[gi] = (uint8_t)(offwall_mask_in[gi] & 0xFF);
        c->divg_zero_mask[gi]    = (uint8_t)(divg_zero_mask_in[gi] & 0xFF);
    }
    if (n_ext_walls > 0) {
        memcpy(c->ext_pairs, ext_pairs_in, (size_t)n_ext_walls * 2UL * sizeof(uint32_t));
        memcpy(c->ext_bc,    ext_bc_in,    (size_t)n_ext_walls * 3UL * sizeof(uint32_t));
    }

    // Pack static 1D geometry into geom_1d (gx, gy, gz are updated per VELO_FLUX call)
    float *g = c->geom_1d;
    fast_f64_to_f32(rdx64,   g, (size_t)c->nx_g); g += c->nx_g;
    fast_f64_to_f32(rdy64,   g, (size_t)c->ny_g); g += c->ny_g;
    fast_f64_to_f32(rdz64,   g, (size_t)c->nz_g); g += c->nz_g;
    fast_f64_to_f32(rdxn64,  g, (size_t)(ibar + 1)); memcpy(c->rdxn_f32, g, (size_t)(ibar + 1) * sizeof(float)); g += (ibar + 1);
    fast_f64_to_f32(rdyn64,  g, (size_t)(jbar + 1)); memcpy(c->rdyn_f32, g, (size_t)(jbar + 1) * sizeof(float)); g += (jbar + 1);
    fast_f64_to_f32(rdzn64,  g, (size_t)(kbar + 1)); memcpy(c->rdzn_f32, g, (size_t)(kbar + 1) * sizeof(float)); g += (kbar + 1);
    fast_f64_to_f32(rho0_64, g, (size_t)c->nz_g);
    fast_f64_to_f32(les_delta64, c->les_delta, n_reg);

    c->n_cells_ic_cur  = n_cells_ic;
    c->n_ext_walls_cur = n_ext_walls;
    c->n_edges_cur     = n_edges;
    c->topo_ver        = topo_ver;
    fesetenv(&saved);
    return 1;
}

// 1. MASS_FINITE_DIFFERENCES: Zero-Upload Resident RHO*ZZ + 3-Axis Flux Limiter (with off-wall clamp!) + GPU MW Correction
int fds_apple_mass_flux_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int mw_corr, int limiter, int allow_reuse, int zero_copy_out,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *zz64,
    double *fx_spec64, double *fy_spec64, double *fz_spec64,
    float **out_fx_ptr, float **out_fy_ptr, float **out_fz_ptr)
{
    if (!g_thermo.ready) return 0;
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_sc  = (size_t)n_total_scalars;
    uint32_t n_fields = (uint32_t)(n_total_scalars + (mw_corr ? 1 : 0));

    // Reuse U/V/W and RHO/ZZ directly from COMPUTE_VISCOSITY when pointers match!
    int reuse_uvw = allow_reuse && c->res_uvw_valid && c->res_u == u64 && c->res_v == v64 && c->res_w == w64;
    int reuse_rho = allow_reuse && c->res_rho_valid && c->res_rho == rho64;
    int reuse_zz  = allow_reuse && c->res_zz_valid  && c->res_zz  == zz64;
    if (!reuse_uvw) {
        fast_f64_to_f32(u64, c->u_f32, n_u);
        fast_f64_to_f32(v64, c->v_f32, n_v);
        fast_f64_to_f32(w64, c->w_f32, n_w);
        c->res_u = u64; c->res_v = v64; c->res_w = w64;
        c->res_uvw_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_rho) {
        fast_f64_to_f32(rho64, c->rho_f32, n_pad);
        c->res_rho = rho64;
        c->res_rho_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_zz) {
        fast_f64_to_f32(zz64, c->zz_f32, n_pad * n_sc);
        c->res_zz = zz64;
        c->res_zz_valid = allow_reuse ? 1 : 0;
    }

    TransParamsC tp = make_trans_params(c);
    tp.n_fields = n_fields;
    tp.mw_corr  = (uint32_t)(mw_corr ? 1 : 0);
    tp.limiter  = (uint32_t)limiter;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_trans_build_rhoz];
            [enc setBuffer:c->buf_rho          offset:0 atIndex:0];
            [enc setBuffer:c->buf_zz           offset:0 atIndex:1];
            [enc setBuffer:g_thermo.buf_mwr_z  offset:0 atIndex:2];
            [enc setBuffer:c->buf_scalar_pad   offset:0 atIndex:3];
            [enc setBytes:&tp length:sizeof(tp)         atIndex:4];
            [enc dispatchThreads:MTLSizeMake(n_pad, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_trans_build_rhoz, 256), 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:g_pso_trans_flux_lim];
            [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
            [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
            [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
            [enc setBuffer:c->buf_scalar_pad        offset:0 atIndex:3];
            [enc setBuffer:c->buf_fx                offset:0 atIndex:4];
            [enc setBuffer:c->buf_fy                offset:0 atIndex:5];
            [enc setBuffer:c->buf_fz                offset:0 atIndex:6];
            [enc setBuffer:c->buf_cell_offwall_mask offset:0 atIndex:7];
            [enc setBytes:&tp length:sizeof(tp)              atIndex:8];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)((kbar + 1) * (int)n_fields))
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_trans_flux_lim, 8, 8, 4)];

            if (mw_corr) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:g_pso_trans_mw_corr];
                [enc setBuffer:c->buf_fx          offset:0 atIndex:0];
                [enc setBuffer:c->buf_fy          offset:0 atIndex:1];
                [enc setBuffer:c->buf_fz          offset:0 atIndex:2];
                [enc setBuffer:g_thermo.buf_mwr_z offset:0 atIndex:3];
                [enc setBytes:&tp length:sizeof(tp)        atIndex:4];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_trans_mw_corr, 8, 8, 4)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "mass_flux");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    if (zero_copy_out) {
        if (out_fx_ptr) *out_fx_ptr = c->fx;
        if (out_fy_ptr) *out_fy_ptr = c->fy;
        if (out_fz_ptr) *out_fz_ptr = c->fz;
    } else {
        // Note: slot 0 (RHO/MW) stays GPU-only -- eliminates 3 full 3D FP32->FP64 readbacks!
        fast_f32_to_f64(c->fx, fx_spec64, n_reg * n_sc);
        fast_f32_to_f64(c->fy, fy_spec64, n_reg * n_sc);
        fast_f32_to_f64(c->fz, fz_spec64, n_reg * n_sc);
    }
    return 1;
}

// 2. DIVERGENCE_PART_1: Single-Command-Buffer Fused Diffusion + Thermal + Enthalpy Div + Species Adv + Interior Div!
int fds_apple_divg_diff_thermal_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int sim_mode, int const_gamma, int check_vn, int compute_enthalpy,
    int do_diff_zerosum, int mw_corr, int limiter, int allow_reuse, int fused_int,
    double rsc_t, double rpr_t, double cpopr,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *tmp64, const double *zz64,
    const double *mu64, const double *mu_dns64,
    double *rd_dzdx64, double *rd_dzdy64, double *rd_dzdz64,
    double *rhg64, double *kp64,
    double *kdtdx64, double *kdtdy64, double *kdtdz64,
    double *dzmax64,
    float **out_dp_heat_ptr, float **out_del_rdz_ptr, float **out_dp_spec_ptr,
    float **out_rhg_ptr, float **out_kp_ptr,
    float **out_rd_dzdx_ptr, float **out_rd_dzdy_ptr, float **out_rd_dzdz_ptr)
{
    if (!g_thermo.ready) return 0;
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_sc  = (size_t)n_total_scalars;

    // Reuse GPU-resident (U, V, W), MU, MU_DNS from COMPUTE_VISCOSITY / VELOCITY_FLUX when pointers match!
    int reuse_uvw   = allow_reuse && c->res_uvw_valid   && c->res_u == u64 && c->res_v == v64 && c->res_w == w64;
    int reuse_mu    = allow_reuse && c->res_mu_valid    && c->res_mu == mu64;
    int reuse_mudns = allow_reuse && c->res_mudns_valid && c->res_mu_dns == mu_dns64;
    if (!reuse_uvw) {
        fast_f64_to_f32(u64, c->u_f32, n_u);
        fast_f64_to_f32(v64, c->v_f32, n_v);
        fast_f64_to_f32(w64, c->w_f32, n_w);
        c->res_u = u64; c->res_v = v64; c->res_w = w64;
        c->res_uvw_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_mu) {
        fast_f64_to_f32(mu64, c->mu_f32, n_reg);
        c->res_mu = mu64;
        c->res_mu_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_mudns) {
        fast_f64_to_f32(mu_dns64, c->mu_dns_f32, n_reg);
        c->res_mu_dns = mu_dns64;
        c->res_mudns_valid = allow_reuse ? 1 : 0;
    }

    // Upload newly updated (RHOP, TMP, ZZP) from DENSITY + WALL_BC and update residency tags (GPU-C3)
    fast_f64_to_f32(rho64, c->rho_f32, n_pad);
    fast_f64_to_f32(tmp64, c->tmp_f32, n_pad);
    fast_f64_to_f32(zz64,  c->zz_f32,  n_pad * n_sc);
    c->res_rho = rho64;
    c->res_zz  = zz64;
    c->res_rho_valid = allow_reuse ? 1 : 0;
    c->res_zz_valid  = allow_reuse ? 1 : 0;
    c->divg_enth_ready = 0;
    c->divg_spec_ready = 0;

    int n_ext_walls = c->n_ext_walls_cur;
    TransParamsC tp = make_trans_params(c);
    tp.sim_mode         = (uint32_t)sim_mode;
    tp.const_gamma      = (uint32_t)(const_gamma ? 1 : 0);
    tp.check_vn         = (uint32_t)(check_vn ? 1 : 0);
    tp.compute_enthalpy = (uint32_t)(compute_enthalpy ? 1 : 0);
    tp.do_diff_zerosum  = (uint32_t)(do_diff_zerosum ? 1 : 0);
    tp.n_ext_walls      = (uint32_t)(n_ext_walls > 0 ? n_ext_walls : 0);
    tp.rsc_t            = (float)rsc_t;
    tp.rpr_t            = (float)rpr_t;
    tp.cpopr            = (float)cpopr;

    int do_gpu_enth = (compute_enthalpy && limiter >= 0) ? 1 : 0;
    int do_gpu_spec = (!const_gamma && limiter >= 0) ? 1 : 0;
    int do_fused    = (fused_int && (!compute_enthalpy || do_gpu_enth)) ? 1 : 0;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            // Pass 1: RHO_D, CP, R_H_G, KP, D_Z_MAX, and RHO_H_S_P
            [enc setComputePipelineState:g_pso_divg_diff_props];
            [enc setBuffer:c->buf_rho              offset:0 atIndex:0];
            [enc setBuffer:c->buf_tmp              offset:0 atIndex:1];
            [enc setBuffer:c->buf_zz               offset:0 atIndex:2];
            [enc setBuffer:c->buf_mu               offset:0 atIndex:3];
            [enc setBuffer:c->buf_mu_dns           offset:0 atIndex:4];
            [enc setBuffer:c->buf_cell_index       offset:0 atIndex:5];
            [enc setBuffer:c->buf_cell_solid       offset:0 atIndex:6];
            [enc setBuffer:g_thermo.buf_dz_tab     offset:0 atIndex:7];
            [enc setBuffer:g_thermo.buf_hsens_tab  offset:0 atIndex:8];
            [enc setBuffer:g_thermo.buf_cpz_tab    offset:0 atIndex:9];
            [enc setBuffer:g_thermo.buf_krsqmw_tab offset:0 atIndex:10];
            [enc setBuffer:g_thermo.buf_rsq_mw     offset:0 atIndex:11];
            [enc setBuffer:g_thermo.buf_sct_fac    offset:0 atIndex:12];
            [enc setBuffer:c->buf_rho_d            offset:0 atIndex:13];
            [enc setBuffer:c->buf_cp               offset:0 atIndex:14];
            [enc setBuffer:c->buf_rhg              offset:0 atIndex:15];
            [enc setBuffer:c->buf_kp               offset:0 atIndex:16];
            [enc setBuffer:c->buf_dzmax            offset:0 atIndex:17];
            [enc setBuffer:c->buf_rho_hs_pad       offset:0 atIndex:18];
            [enc setBytes:&tp length:sizeof(tp)             atIndex:19];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)c->nx_p, (NSUInteger)c->ny_p, (NSUInteger)c->nz_p)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_divg_diff_props, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Pass 2: External boundary KP ghost copy (DNS/LES)
            if ((sim_mode == 0 || sim_mode == 1) && n_ext_walls > 0) {
                [enc setComputePipelineState:g_pso_divg_kp_bc];
                [enc setBuffer:c->buf_kp        offset:0 atIndex:0];
                [enc setBuffer:c->buf_ext_pairs offset:0 atIndex:1];
                [enc setBytes:&tp length:sizeof(tp)      atIndex:2];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)n_ext_walls, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_divg_kp_bc, 128), 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // Pass 3: RHO_D_DZDX/Y/Z (+ in-register MAXLOC zero-sum!) and KDTDX/Y/Z
            [enc setComputePipelineState:g_pso_divg_fluxes];
            [enc setBuffer:c->buf_tmp      offset:0 atIndex:0];
            [enc setBuffer:c->buf_zz       offset:0 atIndex:1];
            [enc setBuffer:c->buf_rho_d    offset:0 atIndex:2];
            [enc setBuffer:c->buf_kp       offset:0 atIndex:3];
            [enc setBuffer:c->buf_rdxn     offset:0 atIndex:4];
            [enc setBuffer:c->buf_rdyn     offset:0 atIndex:5];
            [enc setBuffer:c->buf_rdzn     offset:0 atIndex:6];
            [enc setBuffer:c->buf_rd_dzdx  offset:0 atIndex:7];
            [enc setBuffer:c->buf_rd_dzdy  offset:0 atIndex:8];
            [enc setBuffer:c->buf_rd_dzdz  offset:0 atIndex:9];
            [enc setBuffer:c->buf_kdtdx    offset:0 atIndex:10];
            [enc setBuffer:c->buf_kdtdy    offset:0 atIndex:11];
            [enc setBuffer:c->buf_kdtdz    offset:0 atIndex:12];
            [enc setBytes:&tp length:sizeof(tp)     atIndex:13];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_divg_fluxes, 8, 8, 4)];

            // Pass 4: Fused Enthalpy Advection Flux Limiter + Interior Divergence (ZERO FX/FY/FZ readback!)
            if (do_gpu_enth) {
                TransParamsC tp_e = tp;
                tp_e.n_fields = 1u;
                tp_e.limiter  = (uint32_t)limiter;
                [enc setComputePipelineState:g_pso_trans_flux_lim];
                [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
                [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
                [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
                [enc setBuffer:c->buf_rho_hs_pad        offset:0 atIndex:3];
                [enc setBuffer:c->buf_fx                offset:0 atIndex:4];
                [enc setBuffer:c->buf_fy                offset:0 atIndex:5];
                [enc setBuffer:c->buf_fz                offset:0 atIndex:6];
                [enc setBuffer:c->buf_cell_offwall_mask offset:0 atIndex:7];
                [enc setBytes:&tp_e length:sizeof(tp_e)          atIndex:8];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_trans_flux_lim, 8, 8, 4)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:g_pso_divg_enthalpy_div];
                [enc setBuffer:c->buf_u              offset:0 atIndex:0];
                [enc setBuffer:c->buf_v              offset:0 atIndex:1];
                [enc setBuffer:c->buf_w              offset:0 atIndex:2];
                [enc setBuffer:c->buf_rho_hs_pad     offset:0 atIndex:3];
                [enc setBuffer:c->buf_fx             offset:0 atIndex:4];
                [enc setBuffer:c->buf_fy             offset:0 atIndex:5];
                [enc setBuffer:c->buf_fz             offset:0 atIndex:6];
                [enc setBuffer:c->buf_cell_wall_mask offset:0 atIndex:7];
                [enc setBuffer:c->buf_geom_1d        offset:0 atIndex:8];
                [enc setBuffer:c->buf_u_dot_del_hs   offset:0 atIndex:9];
                [enc setBytes:&tp_e length:sizeof(tp_e)       atIndex:10];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_divg_enthalpy_div, 8, 8, 4)];
            }

            // Pass 5: Fused Species Advection + MW Correction + Interior DP Contribution (1 readback instead of 12!)
            if (do_gpu_spec) {
                if (do_gpu_enth) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                uint32_t n_fields = (uint32_t)(n_total_scalars + (mw_corr ? 1 : 0));
                TransParamsC tp_s = tp;
                tp_s.n_fields = n_fields;
                tp_s.mw_corr  = (uint32_t)(mw_corr ? 1 : 0);
                tp_s.limiter  = (uint32_t)limiter;

                [enc setComputePipelineState:g_pso_trans_build_rhoz];
                [enc setBuffer:c->buf_rho          offset:0 atIndex:0];
                [enc setBuffer:c->buf_zz           offset:0 atIndex:1];
                [enc setBuffer:g_thermo.buf_mwr_z  offset:0 atIndex:2];
                [enc setBuffer:c->buf_scalar_pad   offset:0 atIndex:3];
                [enc setBytes:&tp_s length:sizeof(tp_s)     atIndex:4];
                [enc dispatchThreads:MTLSizeMake(n_pad, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_trans_build_rhoz, 256), 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:g_pso_trans_flux_lim];
                [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
                [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
                [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
                [enc setBuffer:c->buf_scalar_pad        offset:0 atIndex:3];
                [enc setBuffer:c->buf_fx                offset:0 atIndex:4];
                [enc setBuffer:c->buf_fy                offset:0 atIndex:5];
                [enc setBuffer:c->buf_fz                offset:0 atIndex:6];
                [enc setBuffer:c->buf_cell_offwall_mask offset:0 atIndex:7];
                [enc setBytes:&tp_s length:sizeof(tp_s)          atIndex:8];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)((kbar + 1) * (int)n_fields))
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_trans_flux_lim, 8, 8, 4)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (mw_corr) {
                    [enc setComputePipelineState:g_pso_trans_mw_corr];
                    [enc setBuffer:c->buf_fx          offset:0 atIndex:0];
                    [enc setBuffer:c->buf_fy          offset:0 atIndex:1];
                    [enc setBuffer:c->buf_fz          offset:0 atIndex:2];
                    [enc setBuffer:g_thermo.buf_mwr_z offset:0 atIndex:3];
                    [enc setBytes:&tp_s length:sizeof(tp_s)    atIndex:4];
                    [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
                   threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_trans_mw_corr, 8, 8, 4)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                [enc setComputePipelineState:g_pso_divg_species_adv_dp];
                [enc setBuffer:c->buf_u              offset:0 atIndex:0];
                [enc setBuffer:c->buf_v              offset:0 atIndex:1];
                [enc setBuffer:c->buf_w              offset:0 atIndex:2];
                [enc setBuffer:c->buf_rho            offset:0 atIndex:3];
                [enc setBuffer:c->buf_tmp            offset:0 atIndex:4];
                [enc setBuffer:c->buf_zz             offset:0 atIndex:5];
                [enc setBuffer:c->buf_rhg            offset:0 atIndex:6];
                [enc setBuffer:c->buf_fx             offset:0 atIndex:7];
                [enc setBuffer:c->buf_fy             offset:0 atIndex:8];
                [enc setBuffer:c->buf_fz             offset:0 atIndex:9];
                [enc setBuffer:c->buf_cell_wall_mask offset:0 atIndex:10];
                [enc setBuffer:c->buf_geom_1d        offset:0 atIndex:11];
                [enc setBuffer:g_thermo.buf_hsens_tab offset:0 atIndex:12];
                [enc setBuffer:g_thermo.buf_mwr_z    offset:0 atIndex:13];
                [enc setBuffer:c->buf_dp_spec_adv    offset:0 atIndex:14];
                [enc setBytes:&tp_s length:sizeof(tp_s)       atIndex:15];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_divg_species_adv_dp, 8, 8, 4)];
            }

            // Pass 6: Fused interior DEL_RHO_D_DEL_Z + DIV_DIFF_HEAT_FLUX + DELKDELT - U_DOT_DEL_RHO_H_S
            if (do_fused) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                TransParamsC tp_f = tp;
                tp_f.compute_enthalpy = (uint32_t)do_gpu_enth;
                [enc setComputePipelineState:g_pso_divg_fused_int];
                [enc setBuffer:c->buf_tmp             offset:0 atIndex:0];
                [enc setBuffer:c->buf_rd_dzdx         offset:0 atIndex:1];
                [enc setBuffer:c->buf_rd_dzdy         offset:0 atIndex:2];
                [enc setBuffer:c->buf_rd_dzdz         offset:0 atIndex:3];
                [enc setBuffer:c->buf_kdtdx           offset:0 atIndex:4];
                [enc setBuffer:c->buf_kdtdy           offset:0 atIndex:5];
                [enc setBuffer:c->buf_kdtdz           offset:0 atIndex:6];
                [enc setBuffer:c->buf_u_dot_del_hs    offset:0 atIndex:7];
                [enc setBuffer:c->buf_divg_zero_mask  offset:0 atIndex:8];
                [enc setBuffer:c->buf_geom_1d         offset:0 atIndex:9];
                [enc setBuffer:g_thermo.buf_hsens_tab offset:0 atIndex:10];
                [enc setBuffer:c->buf_del_rho_d_del_z offset:0 atIndex:11];
                [enc setBuffer:c->buf_dp_heat_comb    offset:0 atIndex:12];
                [enc setBytes:&tp_f length:sizeof(tp_f)        atIndex:13];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
               threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_divg_fused_int, 8, 8, 4)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "divg_diff_thermal");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    if (do_fused) {
        if (out_dp_heat_ptr) *out_dp_heat_ptr = c->dp_heat_comb;
        if (out_del_rdz_ptr) *out_del_rdz_ptr = c->del_rho_d_del_z;
        if (out_dp_spec_ptr) *out_dp_spec_ptr = c->dp_spec_adv;
        if (out_rhg_ptr)     *out_rhg_ptr     = c->rhg;
        if (out_kp_ptr)      *out_kp_ptr      = c->kp;
        if (out_rd_dzdx_ptr) *out_rd_dzdx_ptr = c->rd_dzdx;
        if (out_rd_dzdy_ptr) *out_rd_dzdy_ptr = c->rd_dzdy;
        if (out_rd_dzdz_ptr) *out_rd_dzdz_ptr = c->rd_dzdz;
        if (check_vn) {
            fast_f32_to_f64(c->dzmax, dzmax64, n_reg);
        }
        c->divg_enth_ready = 0;
        c->divg_spec_ready = 0;
        c->divg_state_resident = 0;
    } else {
        if (n_total_scalars > 1) {
            fast_f32_to_f64(c->rd_dzdx, rd_dzdx64, n_reg * n_sc);
            fast_f32_to_f64(c->rd_dzdy, rd_dzdy64, n_reg * n_sc);
            fast_f32_to_f64(c->rd_dzdz, rd_dzdz64, n_reg * n_sc);
        }
        if (!const_gamma) {
            fast_f32_to_f64(c->rhg, rhg64, n_reg);
        }
        fast_f32_to_f64(c->kp,    kp64,    n_reg);
        fast_f32_to_f64(c->kdtdx, kdtdx64, n_reg);
        fast_f32_to_f64(c->kdtdy, kdtdy64, n_reg);
        fast_f32_to_f64(c->kdtdz, kdtdz64, n_reg);
        if (check_vn) {
            fast_f32_to_f64(c->dzmax, dzmax64, n_reg);
        }
        c->divg_enth_ready = do_gpu_enth;
        c->divg_spec_ready = do_gpu_spec;
        c->divg_state_resident = 1;
    }
    return 1;
}

// 3. Zero-Dispatch Fetch of Precomputed Fused Enthalpy Advection Divergence
int fds_apple_divg_fetch_enthalpy_div(int nm, double *u_dot_del_hs64) {
    if (!g_trans_cache || nm >= g_trans_cap || !g_trans_cache[nm] || !g_trans_cache[nm]->divg_enth_ready)
        return 0;
    TransportMeshCache *c = g_trans_cache[nm];
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fast_f32_to_f64(c->u_dot_del_hs, u_dot_del_hs64, n_reg);
    c->divg_enth_ready = 0;
    return 1;
}

// 4. Zero-Dispatch Fetch of Precomputed Fused Species Advection DP Contribution
int fds_apple_divg_fetch_species_adv_dp(int nm, double *dp_spec_adv64) {
    if (!g_trans_cache || nm >= g_trans_cap || !g_trans_cache[nm] || !g_trans_cache[nm]->divg_spec_ready)
        return 0;
    TransportMeshCache *c = g_trans_cache[nm];
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fast_f32_to_f64(c->dp_spec_adv, dp_spec_adv64, n_reg);
    c->divg_spec_ready = 0;
    c->divg_state_resident = 0;
    return 1;
}

// 5. COMPUTE_VISCOSITY (Deardorff): Fused MU_DNS + U_C + FILL_EDGES + Separable float4 TEST_FILTER + MU
// Keeps (U, V, W, RHO, ZZ) resident in Unified Memory for zero-upload MASS_FINITE_DIFFERENCES & VELOCITY_FLUX!
int fds_apple_velo_deardorff_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int has_interp_ext, int allow_reuse,
    double c_deardorff, double tf_w0, double tf_w1,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *tmp64, const double *zz64,
    const float *ext_uvw_in,
    double *mu_dns64, double *mu64)
{
    if (!g_thermo.ready) return 0;
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_sc  = (size_t)n_total_scalars;

    fast_f64_to_f32(u64,       c->u_f32,      n_u);
    fast_f64_to_f32(v64,       c->v_f32,      n_v);
    fast_f64_to_f32(w64,       c->w_f32,      n_w);
    fast_f64_to_f32(rho64,     c->rho_f32,    n_pad);
    fast_f64_to_f32(tmp64,     c->tmp_f32,    n_pad);
    fast_f64_to_f32(zz64,      c->zz_f32,     n_pad * n_sc);
    fast_f64_to_f32(mu_dns64,  c->mu_dns_f32, n_reg);
    fast_f64_to_f32(mu64,      c->mu_f32,     n_reg);

    // Publish Unified Memory residency tags for zero-upload MASS, VELOCITY_FLUX & DIVERGENCE_PART_1!
    // GPU-C2: NEVER mark res_mu_valid here because CPU COMPUTE_VISCOSITY immediately mutates M%MU
    // in place for near-wall turbulence (WALE/CONSMAG/MU_DNS), wall ghost mirroring & 12 edges.
    // fds_apple_velo_flux_3d will upload post-BC M%MU and publish res_mu_valid for DIVERGENCE_PART_1.
    c->res_u = u64; c->res_v = v64; c->res_w = w64;
    c->res_rho = rho64; c->res_zz = zz64;
    c->res_mu = NULL; c->res_mu_dns = mu_dns64;
    c->res_uvw_valid   = allow_reuse ? 1 : 0;
    c->res_rho_valid   = allow_reuse ? 1 : 0;
    c->res_zz_valid    = allow_reuse ? 1 : 0;
    c->res_mudns_valid = allow_reuse ? 1 : 0;
    c->res_mu_valid    = 0;

    int n_ext_walls = c->n_ext_walls_cur;
    if (has_interp_ext && n_ext_walls > 0) {
        memcpy(c->ext_uvw, ext_uvw_in, (size_t)n_ext_walls * 4UL * sizeof(float));
    }

    TransParamsC tp = make_trans_params(c);
    tp.n_ext_walls = (uint32_t)(n_ext_walls > 0 ? n_ext_walls : 0);
    tp.c_deardorff = (float)c_deardorff;
    tp.tf_w0       = (float)tf_w0;
    tp.tf_w1       = (float)tf_w1;

    int max_dim = ibar;
    if (jbar > max_dim) max_dim = jbar;
    if (kbar > max_dim) max_dim = kbar;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            // 1. MU_DNS + UC0 interior
            [enc setComputePipelineState:g_pso_velo_mudns_uc];
            [enc setBuffer:c->buf_u                 offset:0 atIndex:0];
            [enc setBuffer:c->buf_v                 offset:0 atIndex:1];
            [enc setBuffer:c->buf_w                 offset:0 atIndex:2];
            [enc setBuffer:c->buf_tmp               offset:0 atIndex:3];
            [enc setBuffer:c->buf_zz                offset:0 atIndex:4];
            [enc setBuffer:c->buf_cell_index        offset:0 atIndex:5];
            [enc setBuffer:c->buf_cell_solid        offset:0 atIndex:6];
            [enc setBuffer:g_thermo.buf_mursqmw_tab offset:0 atIndex:7];
            [enc setBuffer:g_thermo.buf_rsq_mw      offset:0 atIndex:8];
            [enc setBuffer:c->buf_mu_dns            offset:0 atIndex:9];
            [enc setBuffer:c->buf_uc0               offset:0 atIndex:10];
            [enc setBytes:&tp length:sizeof(tp)              atIndex:11];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)c->nx_g, (NSUInteger)c->ny_g, (NSUInteger)c->nz_g)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_velo_mudns_uc, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 2. External mesh boundary ghost fill
            if (n_ext_walls > 0) {
                [enc setComputePipelineState:g_pso_velo_uc_bc];
                [enc setBuffer:c->buf_uc0     offset:0 atIndex:0];
                [enc setBuffer:c->buf_ext_bc  offset:0 atIndex:1];
                [enc setBuffer:c->buf_ext_uvw offset:0 atIndex:2];
                [enc setBytes:&tp length:sizeof(tp)    atIndex:3];
                [enc dispatchThreads:MTLSizeMake((NSUInteger)n_ext_walls, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_velo_uc_bc, 128), 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            // 3. FILL_EDGES (12 edges + 8 corners)
            [enc setComputePipelineState:g_pso_velo_uc_edges];
            [enc setBuffer:c->buf_uc0 offset:0 atIndex:0];
            [enc setBytes:&tp length:sizeof(tp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)max_dim, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_velo_uc_edges, (max_dim < 64) ? 32UL : 64UL), 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 4. Separable 1D X test filter (float4)
            [enc setComputePipelineState:g_pso_velo_tf_x];
            [enc setBuffer:c->buf_uc0 offset:0 atIndex:0];
            [enc setBuffer:c->buf_uc1 offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)c->ny_g, (NSUInteger)c->nz_g)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_velo_tf_x, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 5. Separable 1D Y test filter (float4)
            [enc setComputePipelineState:g_pso_velo_tf_y];
            [enc setBuffer:c->buf_uc1 offset:0 atIndex:0];
            [enc setBuffer:c->buf_uc2 offset:0 atIndex:1];
            [enc setBytes:&tp length:sizeof(tp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)c->nz_g)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_velo_tf_y, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // 6. Separable 1D Z test filter + Deardorff KSGS & MU
            [enc setComputePipelineState:g_pso_velo_tf_z_deardorff];
            [enc setBuffer:c->buf_uc0       offset:0 atIndex:0];
            [enc setBuffer:c->buf_uc2       offset:0 atIndex:1];
            [enc setBuffer:c->buf_rho       offset:0 atIndex:2];
            [enc setBuffer:c->buf_mu_dns    offset:0 atIndex:3];
            [enc setBuffer:c->buf_les_delta offset:0 atIndex:4];
            [enc setBuffer:c->buf_mu        offset:0 atIndex:5];
            [enc setBytes:&tp length:sizeof(tp)      atIndex:6];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_velo_tf_z_deardorff, 8, 8, 4)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "velo_deardorff");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    fast_f32_to_f64(c->mu_dns_f32, mu_dns64, n_reg);
    fast_f32_to_f64(c->mu_f32,     mu64,     n_reg);
    return 1;
}

// 6. VELOCITY_FLUX: Zero-Topology-Copy + Resident U/V/W Vorticity/Stress + Momentum Flux (FVX, FVY, FVZ)
int fds_apple_velo_flux_3d(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int allow_reuse, double foth,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *mu64, const double *dp64,
    const double *gx64, const double *gy64, const double *gz64,
    const float *edge_omega_in, const float *edge_tau_in,
    double *fvx64, double *fvy64, double *fvz64)
{
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    size_t n_u   = (size_t)c->nx_u * (size_t)c->ny_g * (size_t)c->nz_g;
    size_t n_v   = (size_t)c->nx_g * (size_t)c->ny_v * (size_t)c->nz_g;
    size_t n_w   = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_w;
    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;

    // Reuse U/V/W, RHO, MU resident from COMPUTE_VISCOSITY / MASS_FINITE_DIFFERENCES, and keep alive for DIVG!
    int reuse_uvw = allow_reuse && c->res_uvw_valid && c->res_u == u64 && c->res_v == v64 && c->res_w == w64;
    int reuse_rho = allow_reuse && c->res_rho_valid && c->res_rho == rho64;
    int reuse_mu  = allow_reuse && c->res_mu_valid  && c->res_mu == mu64;
    if (!reuse_uvw) {
        fast_f64_to_f32(u64, c->u_f32, n_u);
        fast_f64_to_f32(v64, c->v_f32, n_v);
        fast_f64_to_f32(w64, c->w_f32, n_w);
        c->res_u = u64; c->res_v = v64; c->res_w = w64;
        c->res_uvw_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_rho) {
        fast_f64_to_f32(rho64, c->rho_f32, n_pad);
        c->res_rho = rho64;
        c->res_rho_valid = allow_reuse ? 1 : 0;
    }
    if (!reuse_mu) {
        fast_f64_to_f32(mu64, c->mu_f32, n_reg);
        c->res_mu = mu64;
        c->res_mu_valid = allow_reuse ? 1 : 0;
    }
    fast_f64_to_f32(dp64,  c->dp_f32,  n_reg);

    // Update ONLY time-varying gravity tail (gx, gy, gz) in geom_1d (~1 KB)
    int off_gx = c->nx_g + c->ny_g + c->nz_g + (ibar + 1) + (jbar + 1) + (kbar + 1) + c->nz_g;
    float *g = c->geom_1d + off_gx;
    fast_f64_to_f32(gx64, g, (size_t)(ibar + 1)); g += (ibar + 1);
    fast_f64_to_f32(gy64, g, (size_t)(ibar + 1)); g += (ibar + 1);
    fast_f64_to_f32(gz64, g, (size_t)(ibar + 1));

    int n_edges = c->n_edges_cur;
    if (edge_omega_in && edge_omega_in != c->edge_omega) {
        memcpy(c->edge_omega, edge_omega_in, (size_t)(n_edges + 1) * 4UL * sizeof(float));
    }
    if (edge_tau_in && edge_tau_in != c->edge_tau) {
        memcpy(c->edge_tau, edge_tau_in, (size_t)(n_edges + 1) * 4UL * sizeof(float));
    }

    memset(c->fvx, 0, n_reg * sizeof(float));
    memset(c->fvy, 0, n_reg * sizeof(float));
    memset(c->fvz, 0, n_reg * sizeof(float));

    TransParamsC tp = make_trans_params(c);
    tp.n_cells_ic = (uint32_t)c->n_cells_ic_cur;
    tp.n_edges    = (uint32_t)n_edges;
    tp.foth       = (float)foth;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            // Pass 1: Vorticity & Stress Tensor (GPU-resident only!)
            [enc setComputePipelineState:g_pso_velo_vort_stress];
            [enc setBuffer:c->buf_u    offset:0 atIndex:0];
            [enc setBuffer:c->buf_v    offset:0 atIndex:1];
            [enc setBuffer:c->buf_w    offset:0 atIndex:2];
            [enc setBuffer:c->buf_mu   offset:0 atIndex:3];
            [enc setBuffer:c->buf_rdxn offset:0 atIndex:4];
            [enc setBuffer:c->buf_rdyn offset:0 atIndex:5];
            [enc setBuffer:c->buf_rdzn offset:0 atIndex:6];
            [enc setBuffer:c->buf_omx  offset:0 atIndex:7];
            [enc setBuffer:c->buf_omy  offset:0 atIndex:8];
            [enc setBuffer:c->buf_omz  offset:0 atIndex:9];
            [enc setBuffer:c->buf_txy  offset:0 atIndex:10];
            [enc setBuffer:c->buf_txz  offset:0 atIndex:11];
            [enc setBuffer:c->buf_tyz  offset:0 atIndex:12];
            [enc setBytes:&tp length:sizeof(tp) atIndex:13];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_velo_vort_stress, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Pass 2: FVX, FVY, FVZ
            [enc setComputePipelineState:g_pso_velo_flux_xyz];
            [enc setBuffer:c->buf_u          offset:0 atIndex:0];
            [enc setBuffer:c->buf_v          offset:0 atIndex:1];
            [enc setBuffer:c->buf_w          offset:0 atIndex:2];
            [enc setBuffer:c->buf_rho        offset:0 atIndex:3];
            [enc setBuffer:c->buf_mu         offset:0 atIndex:4];
            [enc setBuffer:c->buf_dp         offset:0 atIndex:5];
            [enc setBuffer:c->buf_omx        offset:0 atIndex:6];
            [enc setBuffer:c->buf_omy        offset:0 atIndex:7];
            [enc setBuffer:c->buf_omz        offset:0 atIndex:8];
            [enc setBuffer:c->buf_txy        offset:0 atIndex:9];
            [enc setBuffer:c->buf_txz        offset:0 atIndex:10];
            [enc setBuffer:c->buf_tyz        offset:0 atIndex:11];
            [enc setBuffer:c->buf_cell_index offset:0 atIndex:12];
            [enc setBuffer:c->buf_cell_edge  offset:0 atIndex:13];
            [enc setBuffer:c->buf_edge_omega offset:0 atIndex:14];
            [enc setBuffer:c->buf_edge_tau   offset:0 atIndex:15];
            [enc setBuffer:c->buf_geom_1d    offset:0 atIndex:16];
            [enc setBuffer:c->buf_fvx        offset:0 atIndex:17];
            [enc setBuffer:c->buf_fvy        offset:0 atIndex:18];
            [enc setBuffer:c->buf_fvz        offset:0 atIndex:19];
            [enc setBytes:&tp length:sizeof(tp)       atIndex:20];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)(ibar + 1), (NSUInteger)(jbar + 1), (NSUInteger)(kbar + 1))
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_velo_flux_xyz, 8, 8, 4)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "velo_flux");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    fast_f32_to_f64(c->fvx, fvx64, n_reg);
    fast_f32_to_f64(c->fvy, fvy64, n_reg);
    fast_f32_to_f64(c->fvz, fvz64, n_reg);
    return 1;
}

// ============================================================================
// Phase 3A: Active-Cell Compacted Metal 4 Combustion (FIRE)
// ============================================================================

#define FIRE_MAX_REAC_C 8
#define FIRE_MAX_SPEC_C 16

typedef struct {
    uint32_t ibar, jbar, kbar;
    uint32_t nx_g, ny_g, nz_g;
    uint32_t nx_p, ny_p, nz_p;
    uint32_t n_tracked_species;
    uint32_t n_reactions;
    uint32_t max_priority;
    uint32_t n_sub;
    uint32_t i_max_temp;
    uint32_t tab_stride;
    uint32_t sim_mode;
    uint32_t suppression;
    uint32_t extinct_mod;
    uint32_t variable_cft;
    uint32_t fuel_mask;
    uint32_t air_mask;
    uint32_t out_stride;
    float dt;
    float dt_sub;
    float zeta_0;
    float fixed_mix_time;
    float tau_chem;
    float tau_flame;
    float turb_flame_speed;
    float c_deardorff;
    float grav;
    float zz_min_global;
    float dzz_clip;
    float chi_r_min;
    float chi_r_max;
    float free_burn_temp;
    float tmpa;
    float r1_cft;
    float r1_y_o2_min;
    float r1_chi_r_t;
    float reac_chi_r_t[FIRE_MAX_REAC_C];
} FireParamsC;

typedef struct {
    int32_t  fuel_idx;
    int32_t  air_idx;
    uint32_t priority;
    uint32_t n_smix_r;
    int32_t  reactant_idx[FIRE_MAX_SPEC_C];
    float    a_prime;
    float    rho_exp;
    float    hoc;
    float    ait;
    float    cft;
    float    chi_r_t;
    float    nu_mw[FIRE_MAX_SPEC_C];
} FireReacInfoC;

typedef struct {
    float h_f[FIRE_MAX_SPEC_C];
    float rcon[FIRE_MAX_SPEC_C];
    float z2y_o2[FIRE_MAX_SPEC_C];
} FireSpecInfoC;

typedef struct {
    int ready;
    int n_reactions;
    int n_tracked_species;
    uint32_t fuel_mask;
    uint32_t air_mask;
    float r1_cft;
    float r1_y_o2_min;
    FireReacInfoC *reacs; id<MTLBuffer> buf_reacs;
    FireSpecInfoC *sinfo; id<MTLBuffer> buf_sinfo;
} FireGlobalCache;

typedef struct {
    int ready;
    size_t max_cells;
    uint32_t out_stride;
    uint32_t *active_cnt;    id<MTLBuffer> buf_active_cnt;
    uint32_t *indirect_args; id<MTLBuffer> buf_indirect_args;
    uint32_t *active_ijk;    id<MTLBuffer> buf_active_ijk;
    uint32_t *out_gi;        id<MTLBuffer> buf_out_gi;
    float    *out_vals;      id<MTLBuffer> buf_out_vals;
} FireMeshCache;

static FireGlobalCache g_fire_global = {0};
static FireMeshCache **g_fire_cache = NULL;
static int g_fire_cap = 0;
static pthread_mutex_t g_fire_lock = PTHREAD_MUTEX_INITIALIZER;

int fds_apple_fire_set_reactions(
    int n_reactions, int n_tracked_species,
    const int32_t *fuel_idx, const int32_t *air_idx,
    const int32_t *priority, const int32_t *n_smix_r,
    const int32_t *reactant_idx, // (FIRE_MAX_SPEC_C, n_reactions)
    const double *a_prime, const double *rho_exp, const double *hoc,
    const double *ait, const double *cft, const double *y_o2_min,
    const double *nu_mw, // (FIRE_MAX_SPEC_C, n_reactions)
    const double *spec_h_f, const double *spec_rcon, const double *spec_z2y_o2)
{
    if (!ensure_metal_initialized()) return 0;
    if (n_reactions <= 0 || n_reactions > FIRE_MAX_REAC_C ||
        n_tracked_species <= 0 || n_tracked_species > FIRE_MAX_SPEC_C) return 0;

    pthread_mutex_lock(&g_fire_lock);
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        g_fire_global.buf_reacs = nil; free(g_fire_global.reacs);
        g_fire_global.buf_sinfo = nil; free(g_fire_global.sinfo);
        size_t sz = 0;
        g_fire_global.reacs = (FireReacInfoC *)aligned_shared_alloc((size_t)n_reactions * sizeof(FireReacInfoC), &sz);
        g_fire_global.buf_reacs = wrap_shared_buf(g_fire_global.reacs, sz);
        g_fire_global.sinfo = (FireSpecInfoC *)aligned_shared_alloc(sizeof(FireSpecInfoC), &sz);
        g_fire_global.buf_sinfo = wrap_shared_buf(g_fire_global.sinfo, sz);

        uint32_t fmask = 0u, amask = 0u;
        for (int nr = 0; nr < n_reactions; ++nr) {
            FireReacInfoC *r = &g_fire_global.reacs[nr];
            r->fuel_idx = fuel_idx[nr] - 1;
            r->air_idx  = (air_idx[nr] > 0) ? (air_idx[nr] - 1) : -1;
            r->priority = (uint32_t)priority[nr];
            r->n_smix_r = (uint32_t)n_smix_r[nr];
            if (r->fuel_idx >= 0 && r->fuel_idx < FIRE_MAX_SPEC_C) fmask |= (1u << (uint32_t)r->fuel_idx);
            if (r->air_idx  >= 0 && r->air_idx  < FIRE_MAX_SPEC_C) amask |= (1u << (uint32_t)r->air_idx);
            for (int m = 0; m < FIRE_MAX_SPEC_C; ++m) {
                int ri = reactant_idx[nr * FIRE_MAX_SPEC_C + m];
                r->reactant_idx[m] = (ri > 0) ? (ri - 1) : -1;
                r->nu_mw[m]        = (float)nu_mw[nr * FIRE_MAX_SPEC_C + m];
            }
            r->a_prime = (float)a_prime[nr];
            r->rho_exp = (float)rho_exp[nr];
            r->hoc     = (float)hoc[nr];
            r->ait     = (float)ait[nr];
            r->cft     = (float)cft[nr];
            r->chi_r_t = 0.0f;
        }
        for (int n = 0; n < FIRE_MAX_SPEC_C; ++n) {
            g_fire_global.sinfo->h_f[n]    = (n < n_tracked_species) ? (float)spec_h_f[n]    : 0.0f;
            g_fire_global.sinfo->rcon[n]   = (n < n_tracked_species) ? (float)spec_rcon[n]   : 0.0f;
            g_fire_global.sinfo->z2y_o2[n] = (n < n_tracked_species) ? (float)spec_z2y_o2[n] : 0.0f;
        }
        g_fire_global.n_reactions = n_reactions;
        g_fire_global.n_tracked_species = n_tracked_species;
        g_fire_global.fuel_mask = fmask;
        g_fire_global.air_mask = amask;
        g_fire_global.r1_cft = (float)cft[0];
        g_fire_global.r1_y_o2_min = (float)y_o2_min[0];
        g_fire_global.ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_fire_lock);
    return 1;
}

static FireMeshCache *get_or_init_fire_cache(int nm, size_t max_cells, uint32_t out_stride) {
    pthread_mutex_lock(&g_fire_lock);
    if (nm >= g_fire_cap) {
        int new_cap = (nm + 8 > g_fire_cap * 2) ? (nm + 8) : (g_fire_cap * 2);
        FireMeshCache **nc = (FireMeshCache **)calloc((size_t)new_cap, sizeof(FireMeshCache *));
        if (g_fire_cache) {
            memcpy(nc, g_fire_cache, (size_t)g_fire_cap * sizeof(FireMeshCache *));
            free(g_fire_cache);
        }
        g_fire_cache = nc;
        g_fire_cap = new_cap;
    }
    if (!g_fire_cache[nm]) {
        g_fire_cache[nm] = (FireMeshCache *)calloc(1, sizeof(FireMeshCache));
    }
    FireMeshCache *fc = g_fire_cache[nm];
    if (fc->ready && fc->max_cells >= max_cells && fc->out_stride == out_stride) {
        pthread_mutex_unlock(&g_fire_lock);
        return fc;
    }
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        fc->buf_active_cnt = nil;    free(fc->active_cnt);
        fc->buf_indirect_args = nil; free(fc->indirect_args);
        fc->buf_active_ijk = nil;    free(fc->active_ijk);
        fc->buf_out_gi = nil;        free(fc->out_gi);
        fc->buf_out_vals = nil;      free(fc->out_vals);
        size_t sz = 0;
        size_t mc = (max_cells > 0) ? max_cells : 1UL;
        fc->active_cnt    = (uint32_t *)aligned_shared_alloc(sizeof(uint32_t) * 4UL, &sz);
        fc->buf_active_cnt    = wrap_shared_buf(fc->active_cnt, sz);
        fc->indirect_args = (uint32_t *)aligned_shared_alloc(sizeof(uint32_t) * 4UL, &sz);
        fc->buf_indirect_args = wrap_shared_buf(fc->indirect_args, sz);
        fc->active_ijk    = (uint32_t *)aligned_shared_alloc(mc * sizeof(uint32_t), &sz);
        fc->buf_active_ijk    = wrap_shared_buf(fc->active_ijk, sz);
        fc->out_gi        = (uint32_t *)aligned_shared_alloc(mc * sizeof(uint32_t), &sz);
        fc->buf_out_gi        = wrap_shared_buf(fc->out_gi, sz);
        fc->out_vals      = (float *)aligned_shared_alloc(mc * (size_t)out_stride * sizeof(float), &sz);
        fc->buf_out_vals      = wrap_shared_buf(fc->out_vals, sz);
        fc->max_cells = mc;
        fc->out_stride = out_stride;
        fc->ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_fire_lock);
    return fc;
}

int fds_apple_fire_solve_mesh(
    int nm, int ibar, int jbar, int kbar, int n_total_scalars, int n_tracked_species,
    int max_priority, int n_sub, int sim_mode, int suppression, int extinct_mod, int variable_cft,
    double dt, double zeta_0, double fixed_mix_time, double tau_chem, double tau_flame,
    double turb_flame_speed, double c_deardorff, double grav, double zz_min_global, double dzz_clip,
    double chi_r_min, double chi_r_max, double free_burn_temp, double tmpa,
    const double *reac_chi_r_t,
    const double *rho64, const double *tmp64, const double *zz64, const double *mu64,
    int *out_n_active, void **out_gi_ptr, void **out_vals_ptr)
{
    if (!g_thermo.ready || !g_fire_global.ready) return 0;
    if (ibar > 1020 || jbar > 1020 || kbar > 1020) return 0; // 10-bit packed I,J,K safety guard
    TransportMeshCache *c = get_or_init_transport_cache(nm, ibar, jbar, kbar, n_total_scalars, n_tracked_species);
    if (!c || c->topo_ver < 0) return 0;

    uint32_t out_stride = 5u + (uint32_t)n_tracked_species;
    size_t max_cells = (size_t)ibar * (size_t)jbar * (size_t)kbar;
    FireMeshCache *fc = get_or_init_fire_cache(nm, max_cells, out_stride);
    if (!fc) return 0;

    size_t n_pad = (size_t)c->nx_p * (size_t)c->ny_p * (size_t)c->nz_p;
    size_t n_reg = (size_t)c->nx_g * (size_t)c->ny_g * (size_t)c->nz_g;
    fast_f64_to_f32(rho64, c->rho_f32, n_pad);
    fast_f64_to_f32(tmp64, c->tmp_f32, n_pad);
    fast_f64_to_f32(zz64,  c->zz_f32,  n_pad * (size_t)n_tracked_species);
    fast_f64_to_f32(mu64,  c->mu_f32,  n_reg);
    // GPU-C3: c->rho_f32/zz_f32/mu_f32 overwritten (and zz_f32 only partial n_tracked_species)
    c->res_rho_valid = 0;
    c->res_zz_valid  = 0;
    c->res_mu_valid  = 0;

    fc->active_cnt[0] = 0u;
    fc->indirect_args[0] = 0u;
    fc->indirect_args[1] = 1u;
    fc->indirect_args[2] = 1u;

    FireParamsC fp;
    memset(&fp, 0, sizeof(fp));
    fp.ibar = (uint32_t)ibar; fp.jbar = (uint32_t)jbar; fp.kbar = (uint32_t)kbar;
    fp.nx_g = (uint32_t)c->nx_g; fp.ny_g = (uint32_t)c->ny_g; fp.nz_g = (uint32_t)c->nz_g;
    fp.nx_p = (uint32_t)c->nx_p; fp.ny_p = (uint32_t)c->ny_p; fp.nz_p = (uint32_t)c->nz_p;
    fp.n_tracked_species = (uint32_t)n_tracked_species;
    fp.n_reactions       = (uint32_t)g_fire_global.n_reactions;
    fp.max_priority      = (uint32_t)max_priority;
    fp.n_sub             = (uint32_t)(n_sub > 0 ? n_sub : 1);
    fp.i_max_temp        = (uint32_t)g_thermo.i_max_temp;
    fp.tab_stride        = (uint32_t)(g_thermo.i_max_temp + 1);
    fp.sim_mode          = (uint32_t)sim_mode;
    fp.suppression       = (uint32_t)(suppression != 0 ? 1 : 0);
    fp.extinct_mod       = (uint32_t)extinct_mod;
    fp.variable_cft      = (uint32_t)(variable_cft != 0 ? 1 : 0);
    fp.fuel_mask         = g_fire_global.fuel_mask;
    fp.air_mask          = g_fire_global.air_mask;
    fp.out_stride        = out_stride;
    fp.dt                = (float)dt;
    fp.dt_sub            = (float)(dt / (double)fp.n_sub);
    fp.zeta_0            = (float)zeta_0;
    fp.fixed_mix_time    = (float)fixed_mix_time;
    fp.tau_chem          = (float)tau_chem;
    fp.tau_flame         = (float)tau_flame;
    fp.turb_flame_speed  = (float)turb_flame_speed;
    fp.c_deardorff       = (float)c_deardorff;
    fp.grav              = (float)grav;
    fp.zz_min_global     = (float)zz_min_global;
    fp.dzz_clip          = (float)dzz_clip;
    fp.chi_r_min         = (float)chi_r_min;
    fp.chi_r_max         = (float)chi_r_max;
    fp.free_burn_temp    = (float)free_burn_temp;
    fp.tmpa              = (float)tmpa;
    fp.r1_cft            = g_fire_global.r1_cft;
    fp.r1_y_o2_min       = g_fire_global.r1_y_o2_min;
    fp.r1_chi_r_t        = (float)reac_chi_r_t[0];
    for (int nr = 0; nr < g_fire_global.n_reactions && nr < FIRE_MAX_REAC_C; ++nr) {
        fp.reac_chi_r_t[nr] = (float)reac_chi_r_t[nr];
    }

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            // Pass 1: Compact active reacting cells on GPU
            [enc setComputePipelineState:g_pso_fire_compact];
            [enc setBuffer:c->buf_zz               offset:0 atIndex:0];
            [enc setBuffer:c->buf_cell_wall_mask   offset:0 atIndex:1];
            [enc setBuffer:g_fire_global.buf_reacs offset:0 atIndex:2];
            [enc setBuffer:fc->buf_active_cnt      offset:0 atIndex:3];
            [enc setBuffer:fc->buf_active_ijk      offset:0 atIndex:4];
            [enc setBytes:&fp length:sizeof(fp)             atIndex:5];
            [enc dispatchThreads:MTLSizeMake((NSUInteger)ibar, (NSUInteger)jbar, (NSUInteger)kbar)
           threadsPerThreadgroup:fds_metal_clamp_tgs_3d(g_pso_fire_compact, 8, 8, 4)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Pass 2: Build indirect dispatch arguments (1 thread, zero CPU sync!)
            [enc setComputePipelineState:g_pso_fire_prep_indirect];
            [enc setBuffer:fc->buf_active_cnt    offset:0 atIndex:0];
            [enc setBuffer:fc->buf_indirect_args offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            // Pass 3: Indirect-dispatched compacted Fast-Chemistry EDC + Source Terms
            [enc setComputePipelineState:g_pso_fire_edc];
            [enc setBuffer:fc->buf_active_cnt      offset:0 atIndex:0];
            [enc setBuffer:fc->buf_active_ijk      offset:0 atIndex:1];
            [enc setBuffer:c->buf_zz               offset:0 atIndex:2];
            [enc setBuffer:c->buf_rho              offset:0 atIndex:3];
            [enc setBuffer:c->buf_tmp              offset:0 atIndex:4];
            [enc setBuffer:c->buf_mu               offset:0 atIndex:5];
            [enc setBuffer:c->buf_les_delta        offset:0 atIndex:6];
            [enc setBuffer:c->buf_geom_1d          offset:0 atIndex:7];
            [enc setBuffer:g_thermo.buf_dz_tab     offset:0 atIndex:8];
            [enc setBuffer:g_thermo.buf_hsens_tab  offset:0 atIndex:9];
            [enc setBuffer:g_thermo.buf_cpz_tab    offset:0 atIndex:10];
            [enc setBuffer:g_thermo.buf_cpbar_tab  offset:0 atIndex:11];
            [enc setBuffer:g_fire_global.buf_reacs offset:0 atIndex:12];
            [enc setBuffer:g_fire_global.buf_sinfo offset:0 atIndex:13];
            [enc setBuffer:fc->buf_out_gi          offset:0 atIndex:14];
            [enc setBuffer:fc->buf_out_vals        offset:0 atIndex:15];
            [enc setBytes:&fp length:sizeof(fp)             atIndex:16];
            [enc dispatchThreadgroupsWithIndirectBuffer:fc->buf_indirect_args
                                   indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(fds_metal_clamp_tgs_1d(g_pso_fire_edc, 64), 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "fire_edc");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    *out_n_active = (int)fc->active_cnt[0];
    *out_gi_ptr   = (void *)fc->out_gi;
    *out_vals_ptr = (void *)fc->out_vals;
    return 1;
}

// ============================================================================
// Phase 3B: Metal 4 GPU Batched Pyrolyzing & Charring HT1D Solver
// ============================================================================

#define PYRO_MAX_NWP_C    64
#define PYRO_MAX_MATL_C   8
#define PYRO_MAX_LAYERS_C 8
#define PYRO_MAX_REAC_C   4
#define PYRO_MAX_RES_C    4
#define PYRO_MAX_SPEC_C   16
#define PYRO_MAX_PRIM_C   8

typedef struct {
    uint32_t n_lines;
    uint32_t n_tracked_species;
    uint32_t n_species;
    uint32_t i_max_temp;
    uint32_t mat_stride;
    uint32_t radiation;
    uint32_t check_substep;
    uint32_t wall_inc;
    uint32_t flux_stride;
    float    dt_bc;
    float    sigma;
    float    tmp_min;
    float    tmp_max;
} PyroParamsC;

typedef struct {
    uint32_t n_reac, allow_shrink, allow_swell, _pad0;
    float    rho_s, emissivity, renode_dt, _pad1;
    float    ln_a[PYRO_MAX_REAC_C];
    float    e_over_r0[PYRO_MAX_REAC_C];
    float    n_s[PYRO_MAX_REAC_C];
    float    n_t[PYRO_MAX_REAC_C];
    float    n_o2[PYRO_MAX_REAC_C];
    float    gas_diff_depth[PYRO_MAX_REAC_C];
    float    max_rate[PYRO_MAX_REAC_C];
    uint32_t n_res[PYRO_MAX_REAC_C];
    float    nu_res[PYRO_MAX_REAC_C * PYRO_MAX_RES_C];
    float    nu_gas[PYRO_MAX_REAC_C * PYRO_MAX_SPEC_C];
    float    nu_gas_adj[PYRO_MAX_REAC_C * PYRO_MAX_SPEC_C];
    uint32_t n_prim[PYRO_MAX_REAC_C];
    uint32_t prim_idx[PYRO_MAX_REAC_C * PYRO_MAX_PRIM_C];
    float    prim_coef[PYRO_MAX_REAC_C * PYRO_MAX_PRIM_C];
} PyroMatlInfoC;

typedef struct {
    uint32_t n_layers, n_matl, emiss_spec, emiss_b_spec;
    float    layer_divide, remesh_ratio, dtmp_max, ts_factor;
    uint32_t matl_global[PYRO_MAX_MATL_C];
    float    rho_adj[PYRO_MAX_LAYERS_C * PYRO_MAX_MATL_C];
    float    delam_tmp[PYRO_MAX_LAYERS_C];
    float    delam_rho[PYRO_MAX_LAYERS_C];
    int32_t  res_local[PYRO_MAX_MATL_C * PYRO_MAX_REAC_C * PYRO_MAX_RES_C];
} PyroSurfInfoC;

typedef struct {
    uint32_t surf_id, nwp, tmp_off, x_off, rho_off, dxo_off, backing, _pad;
} PyroLineMetaC;

typedef struct {
    int ready;
    int n_matl;
    int n_species;
    int n_tracked_species;
    int i_max_temp;
    PyroMatlInfoC *matls; id<MTLBuffer> buf_matls;
    float *mat_h_r;       id<MTLBuffer> buf_mat_h_r;
    float *spec_h_g;      id<MTLBuffer> buf_spec_h_g;
} PyroMatlGlobalCache;

typedef struct {
    int ready;
    int n_lines;
    int n_surfs;
    int max_nwp;
    int total_tmp;
    int total_x;
    int total_dxo;
    int total_rho;
    int flux_stride;
    PyroLineMetaC  *line_meta;   id<MTLBuffer> buf_line_meta;
    PyroSurfInfoC  *surf_info;   id<MTLBuffer> buf_surf_info;
    float          *tmp_all;     id<MTLBuffer> buf_tmp_all;
    float          *dtmp_all;    id<MTLBuffer> buf_dtmp_all;
    float          *rho_all;     id<MTLBuffer> buf_rho_all;
    float          *rho_dot_all; id<MTLBuffer> buf_rho_dot_all;
    float          *x_all;       id<MTLBuffer> buf_x_all;
    float          *dx_old_all;  id<MTLBuffer> buf_dx_old_all;
    float          *ks_all;      id<MTLBuffer> buf_ks_all;
    float          *rcs_all;     id<MTLBuffer> buf_rcs_all;
    float          *line_dyn;    id<MTLBuffer> buf_line_dyn;
    float          *layer_flt;   id<MTLBuffer> buf_layer_flt;
    uint32_t       *layer_int;   id<MTLBuffer> buf_layer_int;
    float          *out_flux;    id<MTLBuffer> buf_out_flux;
} PyroMeshCache;

static PyroMatlGlobalCache g_pyro_matl = {0};
static PyroMeshCache **g_pyro_cache = NULL;
static int g_pyro_cap = 0;
static pthread_mutex_t g_pyro_lock = PTHREAD_MUTEX_INITIALIZER;

int fds_apple_ht1d_upload_pyro_materials(
    int n_matl, int n_tracked_species, int n_species, int i_max_temp,
    const int32_t *m_int,     // (4, n_matl): n_reac, allow_shrink, allow_swell, _pad
    const double  *m_flt,     // (3, n_matl): rho_s, emissivity, renode_dt
    const double  *r_a,       // (4, n_matl)
    const double  *r_e_r0,    // (4, n_matl)
    const double  *r_ns,      // (4, n_matl)
    const double  *r_nt,      // (4, n_matl)
    const double  *r_no2,     // (4, n_matl)
    const double  *r_gdd,     // (4, n_matl)
    const double  *r_maxr,    // (4, n_matl)
    const int32_t *r_nres,    // (4, n_matl)
    const double  *r_nures,   // (4, 4, n_matl)
    const double  *r_nugas,   // (16, 4, n_matl)
    const double  *r_nugadj,  // (16, 4, n_matl)
    const int32_t *r_nprim,   // (4, n_matl)
    const int32_t *r_pidx,    // (8, 4, n_matl)
    const double  *r_pcoef,   // (8, 4, n_matl)
    const double  *mat_h_r64, // (0:i_max_temp, 4, n_matl)
    const double  *spec_hg64) // (0:i_max_temp, n_species)
{
    if (!ensure_metal_initialized()) return 0;
    if (n_matl <= 0 || n_tracked_species <= 0 || n_tracked_species > PYRO_MAX_SPEC_C || n_species <= 0) return 0;

    pthread_mutex_lock(&g_pyro_lock);
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        g_pyro_matl.buf_matls = nil;    free(g_pyro_matl.matls);
        g_pyro_matl.buf_mat_h_r = nil;  free(g_pyro_matl.mat_h_r);
        g_pyro_matl.buf_spec_h_g = nil; free(g_pyro_matl.spec_h_g);
        size_t sz = 0;
        size_t stride = (size_t)(i_max_temp + 1);
        g_pyro_matl.matls = (PyroMatlInfoC *)aligned_shared_alloc((size_t)n_matl * sizeof(PyroMatlInfoC), &sz);
        g_pyro_matl.buf_matls = wrap_shared_buf(g_pyro_matl.matls, sz);
        size_t hr_cnt = stride * (size_t)PYRO_MAX_REAC_C * (size_t)n_matl;
        g_pyro_matl.mat_h_r = (float *)aligned_shared_alloc(hr_cnt * sizeof(float), &sz);
        g_pyro_matl.buf_mat_h_r = wrap_shared_buf(g_pyro_matl.mat_h_r, sz);
        size_t hg_cnt = stride * (size_t)n_species;
        g_pyro_matl.spec_h_g = (float *)aligned_shared_alloc(hg_cnt * sizeof(float), &sz);
        g_pyro_matl.buf_spec_h_g = wrap_shared_buf(g_pyro_matl.spec_h_g, sz);

        for (int m = 0; m < n_matl; ++m) {
            PyroMatlInfoC *pm = &g_pyro_matl.matls[m];
            memset(pm, 0, sizeof(*pm));
            pm->n_reac       = (uint32_t)m_int[m * 4 + 0];
            pm->allow_shrink = (uint32_t)m_int[m * 4 + 1];
            pm->allow_swell  = (uint32_t)m_int[m * 4 + 2];
            pm->rho_s        = (float)m_flt[m * 3 + 0];
            pm->emissivity   = (float)m_flt[m * 3 + 1];
            pm->renode_dt    = (float)m_flt[m * 3 + 2];
            for (int j = 0; j < PYRO_MAX_REAC_C; ++j) {
                double av = r_a[m * 4 + j];
                pm->ln_a[j]           = (av > 0.0) ? (float)log(av) : -1.0e30f;
                pm->e_over_r0[j]      = (float)r_e_r0[m * 4 + j];
                pm->n_s[j]            = (float)r_ns[m * 4 + j];
                pm->n_t[j]            = (float)r_nt[m * 4 + j];
                pm->n_o2[j]           = (float)r_no2[m * 4 + j];
                pm->gas_diff_depth[j] = (float)r_gdd[m * 4 + j];
                pm->max_rate[j]       = (float)r_maxr[m * 4 + j];
                pm->n_res[j]          = (uint32_t)r_nres[m * 4 + j];
                pm->n_prim[j]         = (uint32_t)r_nprim[m * 4 + j];
                for (int nn = 0; nn < PYRO_MAX_RES_C; ++nn) {
                    pm->nu_res[j * PYRO_MAX_RES_C + nn] = (float)r_nures[(m * 4 + j) * 4 + nn];
                }
                for (int s = 0; s < PYRO_MAX_SPEC_C; ++s) {
                    pm->nu_gas[j * PYRO_MAX_SPEC_C + s]     = (float)r_nugas[(m * 4 + j) * 16 + s];
                    pm->nu_gas_adj[j * PYRO_MAX_SPEC_C + s] = (float)r_nugadj[(m * 4 + j) * 16 + s];
                }
                for (int pp = 0; pp < PYRO_MAX_PRIM_C; ++pp) {
                    int sp1 = r_pidx[(m * 4 + j) * 8 + pp];
                    pm->prim_idx[j * PYRO_MAX_PRIM_C + pp]  = (sp1 > 0) ? (uint32_t)(sp1 - 1) : 0u;
                    pm->prim_coef[j * PYRO_MAX_PRIM_C + pp] = (float)r_pcoef[(m * 4 + j) * 8 + pp];
                }
            }
        }
        fast_f64_to_f32(mat_h_r64, g_pyro_matl.mat_h_r, hr_cnt);
        fast_f64_to_f32(spec_hg64, g_pyro_matl.spec_h_g, hg_cnt);
        g_pyro_matl.n_matl = n_matl;
        g_pyro_matl.n_tracked_species = n_tracked_species;
        g_pyro_matl.n_species = n_species;
        g_pyro_matl.i_max_temp = i_max_temp;
        g_pyro_matl.ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_pyro_lock);
    return 1;
}

int fds_apple_ht1d_pyro_prepare_mesh(
    int nm, int n_lines, int n_surfs,
    int total_tmp, int total_x, int total_dxo, int total_rho,
    const uint32_t *line_meta_in, // (8, n_lines)
    const uint32_t *surf_uint_in, // (12, n_surfs): n_layers,n_matl,em_s,em_bs, matl_global(0..7)
    const float    *surf_flt_in,  // (4 + 64 + 8 + 8 = 84, n_surfs)
    const int32_t  *surf_res_in,  // (128, n_surfs)
    void **out_tmp_ptr, void **out_dtmp_ptr, void **out_rho_ptr,
    void **out_x_ptr,   void **out_dxo_ptr,  void **out_ks_ptr, void **out_rcs_ptr,
    void **out_dyn_ptr, void **out_lflt_ptr, void **out_lint_ptr, void **out_flux_ptr)
{
    if (!ensure_metal_initialized() || !g_pyro_matl.ready) return 0;
    if (nm < 0 || n_lines <= 0 || n_surfs <= 0) return 0;

    pthread_mutex_lock(&g_pyro_lock);
    if (nm >= g_pyro_cap) {
        int new_cap = (nm + 8 > g_pyro_cap * 2) ? (nm + 8) : (g_pyro_cap * 2);
        PyroMeshCache **nc = (PyroMeshCache **)calloc((size_t)new_cap, sizeof(PyroMeshCache *));
        if (g_pyro_cache) {
            memcpy(nc, g_pyro_cache, (size_t)g_pyro_cap * sizeof(PyroMeshCache *));
            free(g_pyro_cache);
        }
        g_pyro_cache = nc;
        g_pyro_cap = new_cap;
    }
    if (!g_pyro_cache[nm]) {
        g_pyro_cache[nm] = (PyroMeshCache *)calloc(1, sizeof(PyroMeshCache));
    }
    PyroMeshCache *pc = g_pyro_cache[nm];
    int flux_stride = 2 * g_pyro_matl.n_tracked_species + PYRO_MAX_MATL_C;

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        #define FREE_PBUF(p, b) do { pc->b = nil; free(pc->p); pc->p = NULL; } while (0)
        FREE_PBUF(line_meta, buf_line_meta); FREE_PBUF(surf_info, buf_surf_info);
        FREE_PBUF(tmp_all, buf_tmp_all);     FREE_PBUF(dtmp_all, buf_dtmp_all);
        FREE_PBUF(rho_all, buf_rho_all);     FREE_PBUF(rho_dot_all, buf_rho_dot_all);
        FREE_PBUF(x_all, buf_x_all);         FREE_PBUF(dx_old_all, buf_dx_old_all);
        FREE_PBUF(ks_all, buf_ks_all);       FREE_PBUF(rcs_all, buf_rcs_all);
        FREE_PBUF(line_dyn, buf_line_dyn);   FREE_PBUF(layer_flt, buf_layer_flt);
        FREE_PBUF(layer_int, buf_layer_int); FREE_PBUF(out_flux, buf_out_flux);
        #undef FREE_PBUF

        size_t sz = 0;
        pc->line_meta = (PyroLineMetaC *)aligned_shared_alloc((size_t)n_lines * sizeof(PyroLineMetaC), &sz);
        pc->buf_line_meta = wrap_shared_buf(pc->line_meta, sz);
        int max_nwp = 0;
        for (int e = 0; e < n_lines; ++e) {
            uint32_t nwp_e = line_meta_in[e * 8 + 1];
            if ((int)nwp_e > max_nwp) max_nwp = (int)nwp_e;
            pc->line_meta[e].surf_id = line_meta_in[e * 8 + 0];
            pc->line_meta[e].nwp     = nwp_e;
            pc->line_meta[e].tmp_off = line_meta_in[e * 8 + 2];
            pc->line_meta[e].x_off   = line_meta_in[e * 8 + 3];
            pc->line_meta[e].rho_off = line_meta_in[e * 8 + 4];
            pc->line_meta[e].dxo_off = line_meta_in[e * 8 + 5];
            pc->line_meta[e].backing = line_meta_in[e * 8 + 6];
            pc->line_meta[e]._pad    = 0u;
        }
        pc->max_nwp = max_nwp;

        pc->surf_info = (PyroSurfInfoC *)aligned_shared_alloc((size_t)n_surfs * sizeof(PyroSurfInfoC), &sz);
        pc->buf_surf_info = wrap_shared_buf(pc->surf_info, sz);
        for (int s = 0; s < n_surfs; ++s) {
            PyroSurfInfoC *si = &pc->surf_info[s];
            memset(si, 0, sizeof(*si));
            si->n_layers     = surf_uint_in[s * 12 + 0];
            si->n_matl       = surf_uint_in[s * 12 + 1];
            si->emiss_spec   = surf_uint_in[s * 12 + 2];
            si->emiss_b_spec = surf_uint_in[s * 12 + 3];
            for (int n = 0; n < PYRO_MAX_MATL_C; ++n) si->matl_global[n] = surf_uint_in[s * 12 + 4 + n];
            const float *sf_f = surf_flt_in + s * 84;
            si->layer_divide = sf_f[0];
            si->remesh_ratio = sf_f[1];
            si->dtmp_max     = sf_f[2];
            si->ts_factor    = sf_f[3];
            memcpy(si->rho_adj,   sf_f + 4,  64 * sizeof(float));
            memcpy(si->delam_tmp, sf_f + 68,  8 * sizeof(float));
            memcpy(si->delam_rho, sf_f + 76,  8 * sizeof(float));
            memcpy(si->res_local, surf_res_in + s * 128, 128 * sizeof(int32_t));
        }

        #define ALLOC_PFLT(p, b, cnt) do { \
            size_t c_ = ((size_t)(cnt) > 0) ? (size_t)(cnt) : 1UL; \
            pc->p = (float *)aligned_shared_alloc(c_ * sizeof(float), &sz); \
            pc->b = wrap_shared_buf(pc->p, sz); \
        } while (0)
        ALLOC_PFLT(tmp_all,     buf_tmp_all,     total_tmp);
        ALLOC_PFLT(dtmp_all,    buf_dtmp_all,    total_tmp);
        ALLOC_PFLT(rho_all,     buf_rho_all,     total_rho);
        ALLOC_PFLT(rho_dot_all, buf_rho_dot_all, total_rho);
        ALLOC_PFLT(x_all,       buf_x_all,       total_x);
        ALLOC_PFLT(dx_old_all,  buf_dx_old_all,  total_dxo);
        ALLOC_PFLT(ks_all,      buf_ks_all,      total_tmp);
        ALLOC_PFLT(rcs_all,     buf_rcs_all,     total_dxo);
        ALLOC_PFLT(line_dyn,    buf_line_dyn,    (size_t)n_lines * 20UL);
        ALLOC_PFLT(layer_flt,   buf_layer_flt,   (size_t)n_lines * 32UL);
        ALLOC_PFLT(out_flux,    buf_out_flux,    (size_t)n_lines * (size_t)flux_stride);
        #undef ALLOC_PFLT
        pc->layer_int = (uint32_t *)aligned_shared_alloc((size_t)n_lines * 16UL * sizeof(uint32_t), &sz);
        pc->buf_layer_int = wrap_shared_buf(pc->layer_int, sz);

        pc->n_lines = n_lines;
        pc->n_surfs = n_surfs;
        pc->total_tmp = total_tmp;
        pc->total_x = total_x;
        pc->total_dxo = total_dxo;
        pc->total_rho = total_rho;
        pc->flux_stride = flux_stride;
        pc->ready = 1;
    }
    fesetenv(&saved);

    *out_tmp_ptr  = (void *)pc->tmp_all;
    *out_dtmp_ptr = (void *)pc->dtmp_all;
    *out_rho_ptr  = (void *)pc->rho_all;
    *out_x_ptr    = (void *)pc->x_all;
    *out_dxo_ptr  = (void *)pc->dx_old_all;
    *out_ks_ptr   = (void *)pc->ks_all;
    *out_rcs_ptr  = (void *)pc->rcs_all;
    *out_dyn_ptr  = (void *)pc->line_dyn;
    *out_lflt_ptr = (void *)pc->layer_flt;
    *out_lint_ptr = (void *)pc->layer_int;
    *out_flux_ptr = (void *)pc->out_flux;

    pthread_mutex_unlock(&g_pyro_lock);
    return 1;
}

int fds_apple_ht1d_pyro_solve_batch(
    int nm, int n_lines, int radiation, int check_substep, int wall_inc,
    double dt_bc, double sigma, double tmp_min, double tmp_max)
{
    if (!g_ht1d_matl.ready || !g_pyro_matl.ready || !g_pyro_cache || nm >= g_pyro_cap ||
        !g_pyro_cache[nm] || !g_pyro_cache[nm]->ready) return 0;
    PyroMeshCache *pc = g_pyro_cache[nm];
    if (pc->n_lines != n_lines) return 0;

    PyroParamsC pp;
    pp.n_lines           = (uint32_t)n_lines;
    pp.n_tracked_species = (uint32_t)g_pyro_matl.n_tracked_species;
    pp.n_species         = (uint32_t)g_pyro_matl.n_species;
    pp.i_max_temp        = (uint32_t)g_pyro_matl.i_max_temp;
    pp.mat_stride        = (uint32_t)(g_pyro_matl.i_max_temp + 1);
    pp.radiation         = (uint32_t)(radiation != 0 ? 1 : 0);
    pp.check_substep     = (uint32_t)(check_substep != 0 ? 1 : 0);
    pp.wall_inc          = (uint32_t)wall_inc;
    pp.flux_stride       = (uint32_t)pc->flux_stride;
    pp.dt_bc             = (float)dt_bc;
    pp.sigma             = (float)sigma;
    pp.tmp_min           = (float)tmp_min;
    pp.tmp_max           = (float)tmp_max;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            id<MTLComputePipelineState> pso = (pc->max_nwp <= 16) ? g_pso_ht1d_pyro_16 : g_pso_ht1d_pyro_64;
            [enc setComputePipelineState:pso];
            [enc setBuffer:pc->buf_tmp_all            offset:0 atIndex:0];
            [enc setBuffer:pc->buf_dtmp_all           offset:0 atIndex:1];
            [enc setBuffer:pc->buf_rho_all            offset:0 atIndex:2];
            [enc setBuffer:pc->buf_rho_dot_all        offset:0 atIndex:3];
            [enc setBuffer:pc->buf_x_all              offset:0 atIndex:4];
            [enc setBuffer:pc->buf_dx_old_all         offset:0 atIndex:5];
            [enc setBuffer:pc->buf_line_dyn           offset:0 atIndex:6];
            [enc setBuffer:pc->buf_layer_flt          offset:0 atIndex:7];
            [enc setBuffer:pc->buf_layer_int          offset:0 atIndex:8];
            [enc setBuffer:pc->buf_out_flux           offset:0 atIndex:9];
            [enc setBuffer:pc->buf_ks_all             offset:0 atIndex:10];
            [enc setBuffer:pc->buf_rcs_all            offset:0 atIndex:11];
            [enc setBuffer:pc->buf_line_meta          offset:0 atIndex:12];
            [enc setBuffer:pc->buf_surf_info          offset:0 atIndex:13];
            [enc setBuffer:g_pyro_matl.buf_matls      offset:0 atIndex:14];
            [enc setBuffer:g_ht1d_matl.buf_mat_k_s    offset:0 atIndex:15];
            [enc setBuffer:g_ht1d_matl.buf_mat_c_s    offset:0 atIndex:16];
            [enc setBuffer:g_pyro_matl.buf_mat_h_r    offset:0 atIndex:17];
            [enc setBuffer:g_pyro_matl.buf_spec_h_g   offset:0 atIndex:18];
            [enc setBytes:&pp length:sizeof(pp)                atIndex:19];
            NSUInteger tgs = fds_metal_clamp_tgs_1d(pso, (n_lines < 64) ? 32UL : 64UL);
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_lines, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "ht1d_pyro");
        }
    }
    fesetenv(&saved);
    return cb_ok;
}

// ============================================================================
// Phase 3C: Metal 4 GPU Lagrangian Sprinkler & Suppression Droplets (PART)
// ============================================================================

#define PART_MAX_SPEC_C 16
#define PART_MAX_PRIM_C 32

typedef struct {
    uint32_t drag_law, breakup, evap_model, array_idx;
    int32_t  z_idx, y_idx, cond_idx, _pad0;
    float    density, kill_radius, user_drag_coef, pri_bu_time;
    float    pri_bu_fac, dense_vf, surf_tens, adjust_evap;
    float    htc_gas, mtc_gas, _pad1, _pad2;
} PartLpcInfoC;

typedef struct {
    uint32_t is_evap, y_idx;
    int32_t  cond_idx, _pad0;
    float    tmp_melt, tmp_v, mw_drop, _pad1;
} PartEvapSpecInfoC;

typedef struct {
    float mw_z[PART_MAX_SPEC_C];
    float rcon_z[PART_MAX_SPEC_C];
    float mw_prim[PART_MAX_PRIM_C];
    float z2y[PART_MAX_PRIM_C * PART_MAX_SPEC_C];
} PartSpecGlobalC;

typedef struct {
    uint32_t n_elig, ibar, jbar, kbar;
    uint32_t nx_g, ny_g, nz_g, n_tot;
    uint32_t nx_p, ny_p, nz_p, n_pad;
    uint32_t nx_u, ny_v, _pad2, _pad3;
    uint32_t n_tracked_species, i_max_temp, tab_stride, n_zone;
    uint32_t n_lp_arr, near_wall_interp, particle_drag, particle_cfl;
    int32_t  ci_lo, ci_hi, cj_lo, cj_hi, ck_lo, ck_hi;
    uint32_t off_x, off_y, off_z, off_xc, off_yc, off_zc;
    uint32_t off_dx, off_dy, off_dz, off_dxn, off_dyn, off_dzn;
    uint32_t off_rdx, off_rdy, off_rdz, off_rrn;
    uint32_t off_ci, off_cj, off_ck, _pad0;
    float    xs, ys, zs, rdxint, rdyint, rdzint;
    float    dt, t_cur, t_span, gx, gy, gz, tmp_min, _pad1;
} PartMoveParamsC;

typedef struct {
    uint32_t n_occ, n_elig, z_idx, n_tracked_species;
    uint32_t n_species, i_max_temp, tab_stride, particle_cfl;
    float    dt, p_stp, r0, tmpa;
    float    tmp_min, sphere_film_fac, dy_min_blow, _pad0;
} PartEvapParamsC;

typedef struct {
    int ready;
    int n_lpc;
    int n_tracked_species;
    int n_species;
    int i_max_temp;
    int any_wake;
    PartLpcInfoC      *lpc;        id<MTLBuffer> buf_lpc;
    PartEvapSpecInfoC *evap;       id<MTLBuffer> buf_evap;
    PartSpecGlobalC   *spec;       id<MTLBuffer> buf_spec;
    float             *hv_tabs;    id<MTLBuffer> buf_hv_tabs;
    float             *cpl_tabs;   id<MTLBuffer> buf_cpl_tabs;
    float             *cpl_cumsum; id<MTLBuffer> buf_cpl_cumsum;
    float             *cplbar_tabs;id<MTLBuffer> buf_cplbar_tabs;
} PartGlobalCache;

typedef struct {
    int ready;
    int topo_ver;
    int ibar, jbar, kbar;
    int nx_g, ny_g, nz_g, n_tot;
    int n_zone;
    int n_lp_arr_cap;
    int ci_lo, ci_hi, cj_lo, cj_hi, ck_lo, ck_hi;
    uint32_t off_x, off_y, off_z, off_xc, off_yc, off_zc;
    uint32_t off_dx, off_dy, off_dz, off_dxn, off_dyn, off_dzn;
    uint32_t off_rdx, off_rdy, off_rdz, off_rrn;
    uint32_t off_ci, off_cj, off_ck;
    float xs, ys, zs, rdxint, rdyint, rdzint;

    float   *grid_flt;     id<MTLBuffer> buf_grid_flt;
    int32_t *cell_index;   id<MTLBuffer> buf_cell_index;
    uint8_t *wall_mask;    id<MTLBuffer> buf_wall_mask;
    int32_t *pzone;        id<MTLBuffer> buf_pzone;
    float   *pbar;         id<MTLBuffer> buf_pbar;
    float   *avg_drop_den; id<MTLBuffer> buf_avg_drop_den;
    float   *fvx_d;        id<MTLBuffer> buf_fvx_d;
    float   *fvy_d;        id<MTLBuffer> buf_fvy_d;
    float   *fvz_d;        id<MTLBuffer> buf_fvz_d;

    // Move dynamic SoA buffers (grow geometrically)
    int      move_cap;
    float   *p_flt;        id<MTLBuffer> buf_p_flt;
    int32_t *p_int;        id<MTLBuffer> buf_p_int;
    float   *p_out;        id<MTLBuffer> buf_p_out;
    int32_t *p_stat;       id<MTLBuffer> buf_p_stat;

    // Evap cell-bucketed CSR buffers (grow geometrically)
    int      evap_occ_cap;
    int      evap_drop_cap;
    float   *c_in;         id<MTLBuffer> buf_c_in;
    float   *c_zz;         id<MTLBuffer> buf_c_zz;
    uint32_t *c_ptr;       id<MTLBuffer> buf_c_ptr;
    float   *c_out;        id<MTLBuffer> buf_c_out;
    int32_t *c_stat;       id<MTLBuffer> buf_c_stat;
    float   *d_in;         id<MTLBuffer> buf_d_in;
    uint32_t *d_int;       id<MTLBuffer> buf_d_int;
    float   *d_out;        id<MTLBuffer> buf_d_out;
} PartMeshCache;

static PartGlobalCache g_part_global = {0};
static PartMeshCache **g_part_cache = NULL;
static int g_part_cap = 0;
static pthread_mutex_t g_part_lock = PTHREAD_MUTEX_INITIALIZER;

int fds_apple_part_upload_globals(
    int n_lpc, int n_tracked_species, int n_species, int i_max_temp,
    const int32_t *lpc_int,    // (8, n_lpc)
    const double  *lpc_flt,    // (10, n_lpc)
    const double  *mw_z64,     // (n_tracked_species)
    const double  *rcon_z64,   // (n_tracked_species)
    const double  *mw_prim64,  // (n_species)
    const double  *z2y64,      // (n_species, n_tracked_species) col-major -> y + z*n_species
    const int32_t *evap_int,   // (4, n_tracked_species): is_evap, y_idx(0-based), cond_idx(0-based or -1), 0
    const double  *evap_flt,   // (3, n_tracked_species): tmp_melt, tmp_v, mw_drop
    const double  *hv_tabs64,  // (0:i_max_temp, n_tracked_species)
    const double  *cpl_tabs64, // (0:i_max_temp, n_tracked_species)
    const double  *cplbar64)   // (0:i_max_temp, n_tracked_species)
{
    if (!ensure_metal_initialized()) return 0;
    if (n_lpc <= 0 || n_tracked_species <= 0 || n_tracked_species > PART_MAX_SPEC_C ||
        n_species <= 0 || n_species > PART_MAX_PRIM_C) return 0;

    pthread_mutex_lock(&g_part_lock);
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        #define FREE_PG(p, b) do { g_part_global.b = nil; free(g_part_global.p); g_part_global.p = NULL; } while (0)
        FREE_PG(lpc, buf_lpc); FREE_PG(evap, buf_evap); FREE_PG(spec, buf_spec);
        FREE_PG(hv_tabs, buf_hv_tabs); FREE_PG(cpl_tabs, buf_cpl_tabs);
        FREE_PG(cpl_cumsum, buf_cpl_cumsum); FREE_PG(cplbar_tabs, buf_cplbar_tabs);
        #undef FREE_PG

        size_t sz = 0;
        size_t stride = (size_t)(i_max_temp + 1);
        size_t tab_cnt = stride * (size_t)n_tracked_species;

        g_part_global.lpc = (PartLpcInfoC *)aligned_shared_alloc((size_t)n_lpc * sizeof(PartLpcInfoC), &sz);
        g_part_global.buf_lpc = wrap_shared_buf(g_part_global.lpc, sz);
        g_part_global.any_wake = 0;
        for (int c = 0; c < n_lpc; ++c) {
            PartLpcInfoC *lp = &g_part_global.lpc[c];
            memset(lp, 0, sizeof(*lp));
            lp->drag_law       = (uint32_t)lpc_int[c * 8 + 0];
            lp->breakup        = (uint32_t)lpc_int[c * 8 + 1];
            lp->evap_model     = (uint32_t)lpc_int[c * 8 + 2];
            lp->array_idx      = (uint32_t)lpc_int[c * 8 + 3];
            lp->z_idx          = lpc_int[c * 8 + 4];
            lp->y_idx          = lpc_int[c * 8 + 5];
            lp->cond_idx       = lpc_int[c * 8 + 6];
            lp->density        = (float)lpc_flt[c * 10 + 0];
            lp->kill_radius    = (float)lpc_flt[c * 10 + 1];
            lp->user_drag_coef = (float)lpc_flt[c * 10 + 2];
            lp->pri_bu_time    = (float)lpc_flt[c * 10 + 3];
            lp->pri_bu_fac     = (float)lpc_flt[c * 10 + 4];
            lp->dense_vf       = (float)lpc_flt[c * 10 + 5];
            lp->surf_tens      = (float)lpc_flt[c * 10 + 6];
            lp->adjust_evap    = (float)lpc_flt[c * 10 + 7];
            lp->htc_gas        = (float)lpc_flt[c * 10 + 8];
            lp->mtc_gas        = (float)lpc_flt[c * 10 + 9];
            if (lp->dense_vf < 0.999f) g_part_global.any_wake = 1;
        }

        g_part_global.evap = (PartEvapSpecInfoC *)aligned_shared_alloc((size_t)n_tracked_species * sizeof(PartEvapSpecInfoC), &sz);
        g_part_global.buf_evap = wrap_shared_buf(g_part_global.evap, sz);
        for (int z = 0; z < n_tracked_species; ++z) {
            PartEvapSpecInfoC *ev = &g_part_global.evap[z];
            memset(ev, 0, sizeof(*ev));
            ev->is_evap  = (uint32_t)evap_int[z * 4 + 0];
            ev->y_idx    = (uint32_t)evap_int[z * 4 + 1];
            ev->cond_idx = evap_int[z * 4 + 2];
            ev->tmp_melt = (float)evap_flt[z * 3 + 0];
            ev->tmp_v    = (float)evap_flt[z * 3 + 1];
            ev->mw_drop  = (float)evap_flt[z * 3 + 2];
        }

        g_part_global.spec = (PartSpecGlobalC *)aligned_shared_alloc(sizeof(PartSpecGlobalC), &sz);
        g_part_global.buf_spec = wrap_shared_buf(g_part_global.spec, sz);
        memset(g_part_global.spec, 0, sizeof(PartSpecGlobalC));
        for (int z = 0; z < n_tracked_species; ++z) {
            g_part_global.spec->mw_z[z]   = (float)mw_z64[z];
            g_part_global.spec->rcon_z[z] = (float)rcon_z64[z];
        }
        for (int y = 0; y < n_species; ++y) {
            g_part_global.spec->mw_prim[y] = (float)mw_prim64[y];
            for (int z = 0; z < n_tracked_species; ++z) {
                g_part_global.spec->z2y[y * PART_MAX_SPEC_C + z] = (float)z2y64[y + z * n_species];
            }
        }

        g_part_global.hv_tabs     = (float *)aligned_shared_alloc(tab_cnt * sizeof(float), &sz);
        g_part_global.buf_hv_tabs = wrap_shared_buf(g_part_global.hv_tabs, sz);
        g_part_global.cpl_tabs    = (float *)aligned_shared_alloc(tab_cnt * sizeof(float), &sz);
        g_part_global.buf_cpl_tabs= wrap_shared_buf(g_part_global.cpl_tabs, sz);
        g_part_global.cpl_cumsum  = (float *)aligned_shared_alloc(tab_cnt * sizeof(float), &sz);
        g_part_global.buf_cpl_cumsum = wrap_shared_buf(g_part_global.cpl_cumsum, sz);
        g_part_global.cplbar_tabs = (float *)aligned_shared_alloc(tab_cnt * sizeof(float), &sz);
        g_part_global.buf_cplbar_tabs = wrap_shared_buf(g_part_global.cplbar_tabs, sz);

        fast_f64_to_f32(hv_tabs64,  g_part_global.hv_tabs,     tab_cnt);
        fast_f64_to_f32(cpl_tabs64, g_part_global.cpl_tabs,    tab_cnt);
        fast_f64_to_f32(cplbar64,   g_part_global.cplbar_tabs, tab_cnt);
        for (int z = 0; z < n_tracked_species; ++z) {
            double acc = 0.0;
            size_t base = (size_t)z * stride;
            for (size_t it = 0; it < stride; ++it) {
                acc += cpl_tabs64[base + it];
                g_part_global.cpl_cumsum[base + it] = (float)acc;
            }
        }

        g_part_global.n_lpc = n_lpc;
        g_part_global.n_tracked_species = n_tracked_species;
        g_part_global.n_species = n_species;
        g_part_global.i_max_temp = i_max_temp;
        g_part_global.ready = 1;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_part_lock);
    return 1;
}

int fds_apple_part_upload_mesh_geom(
    int nm, int topo_ver, int ibar, int jbar, int kbar, int n_zone, int n_lp_arr,
    int ci_lo, int ci_hi, int cj_lo, int cj_hi, int ck_lo, int ck_hi,
    double xs, double ys, double zs, double rdxint, double rdyint, double rdzint,
    const double *x64, const double *y64, const double *z64,
    const double *xc64, const double *yc64, const double *zc64,
    const double *dx64, const double *dy64, const double *dz64,
    const double *dxn64, const double *dyn64, const double *dzn64,
    const double *rdx64, const double *rdy64, const double *rdz64, const double *rrn64,
    const double *ci64, const double *cj64, const double *ck64,
    const int32_t *cell_index_in, const int32_t *wall_mask_in, const int32_t *pzone_in)
{
    if (!ensure_metal_initialized() || nm < 0 || ibar <= 0 || jbar <= 0 || kbar <= 0) return 0;

    pthread_mutex_lock(&g_part_lock);
    if (nm >= g_part_cap) {
        int new_cap = (nm + 8 > g_part_cap * 2) ? (nm + 8) : (g_part_cap * 2);
        PartMeshCache **nc = (PartMeshCache **)calloc((size_t)new_cap, sizeof(PartMeshCache *));
        if (g_part_cache) {
            memcpy(nc, g_part_cache, (size_t)g_part_cap * sizeof(PartMeshCache *));
            free(g_part_cache);
        }
        g_part_cache = nc;
        g_part_cap = new_cap;
    }
    if (!g_part_cache[nm]) {
        g_part_cache[nm] = (PartMeshCache *)calloc(1, sizeof(PartMeshCache));
    }
    PartMeshCache *pm = g_part_cache[nm];

    int nx_g = ibar + 2, ny_g = jbar + 2, nz_g = kbar + 2;
    size_t n_tot = (size_t)nx_g * (size_t)ny_g * (size_t)nz_g;
    int len_ci = ci_hi - ci_lo + 1;
    int len_cj = cj_hi - cj_lo + 1;
    int len_ck = ck_hi - ck_lo + 1;

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        size_t sz = 0;
        if (!pm->ready || pm->ibar != ibar || pm->jbar != jbar || pm->kbar != kbar) {
            #define FREE_PM(p, b) do { pm->b = nil; free(pm->p); pm->p = NULL; } while (0)
            FREE_PM(grid_flt, buf_grid_flt); FREE_PM(cell_index, buf_cell_index);
            FREE_PM(wall_mask, buf_wall_mask); FREE_PM(pzone, buf_pzone);
            FREE_PM(pbar, buf_pbar); FREE_PM(avg_drop_den, buf_avg_drop_den);
            FREE_PM(fvx_d, buf_fvx_d); FREE_PM(fvy_d, buf_fvy_d); FREE_PM(fvz_d, buf_fvz_d);
            #undef FREE_PM

            uint32_t cur = 0u;
            pm->off_x   = cur; cur += (uint32_t)(ibar + 1);
            pm->off_y   = cur; cur += (uint32_t)(jbar + 1);
            pm->off_z   = cur; cur += (uint32_t)(kbar + 1);
            pm->off_xc  = cur; cur += (uint32_t)nx_g;
            pm->off_yc  = cur; cur += (uint32_t)ny_g;
            pm->off_zc  = cur; cur += (uint32_t)nz_g;
            pm->off_dx  = cur; cur += (uint32_t)nx_g;
            pm->off_dy  = cur; cur += (uint32_t)ny_g;
            pm->off_dz  = cur; cur += (uint32_t)nz_g;
            pm->off_dxn = cur; cur += (uint32_t)(ibar + 1);
            pm->off_dyn = cur; cur += (uint32_t)(jbar + 1);
            pm->off_dzn = cur; cur += (uint32_t)(kbar + 1);
            pm->off_rdx = cur; cur += (uint32_t)nx_g;
            pm->off_rdy = cur; cur += (uint32_t)ny_g;
            pm->off_rdz = cur; cur += (uint32_t)nz_g;
            pm->off_rrn = cur; cur += (uint32_t)nx_g;
            pm->off_ci  = cur; cur += (uint32_t)len_ci;
            pm->off_cj  = cur; cur += (uint32_t)len_cj;
            pm->off_ck  = cur; cur += (uint32_t)len_ck;

            pm->grid_flt = (float *)aligned_shared_alloc((size_t)cur * sizeof(float), &sz);
            pm->buf_grid_flt = wrap_shared_buf(pm->grid_flt, sz);

            fast_f64_to_f32(x64,   pm->grid_flt + pm->off_x,   (size_t)(ibar + 1));
            fast_f64_to_f32(y64,   pm->grid_flt + pm->off_y,   (size_t)(jbar + 1));
            fast_f64_to_f32(z64,   pm->grid_flt + pm->off_z,   (size_t)(kbar + 1));
            fast_f64_to_f32(xc64,  pm->grid_flt + pm->off_xc,  (size_t)nx_g);
            fast_f64_to_f32(yc64,  pm->grid_flt + pm->off_yc,  (size_t)ny_g);
            fast_f64_to_f32(zc64,  pm->grid_flt + pm->off_zc,  (size_t)nz_g);
            fast_f64_to_f32(dx64,  pm->grid_flt + pm->off_dx,  (size_t)nx_g);
            fast_f64_to_f32(dy64,  pm->grid_flt + pm->off_dy,  (size_t)ny_g);
            fast_f64_to_f32(dz64,  pm->grid_flt + pm->off_dz,  (size_t)nz_g);
            fast_f64_to_f32(dxn64, pm->grid_flt + pm->off_dxn, (size_t)(ibar + 1));
            fast_f64_to_f32(dyn64, pm->grid_flt + pm->off_dyn, (size_t)(jbar + 1));
            fast_f64_to_f32(dzn64, pm->grid_flt + pm->off_dzn, (size_t)(kbar + 1));
            fast_f64_to_f32(rdx64, pm->grid_flt + pm->off_rdx, (size_t)nx_g);
            fast_f64_to_f32(rdy64, pm->grid_flt + pm->off_rdy, (size_t)ny_g);
            fast_f64_to_f32(rdz64, pm->grid_flt + pm->off_rdz, (size_t)nz_g);
            fast_f64_to_f32(rrn64, pm->grid_flt + pm->off_rrn, (size_t)nx_g);
            fast_f64_to_f32(ci64,  pm->grid_flt + pm->off_ci,  (size_t)len_ci);
            fast_f64_to_f32(cj64,  pm->grid_flt + pm->off_cj,  (size_t)len_cj);
            fast_f64_to_f32(ck64,  pm->grid_flt + pm->off_ck,  (size_t)len_ck);

            pm->cell_index = (int32_t *)aligned_shared_alloc(n_tot * sizeof(int32_t), &sz);
            pm->buf_cell_index = wrap_shared_buf(pm->cell_index, sz);
            pm->wall_mask = (uint8_t *)aligned_shared_alloc(n_tot * sizeof(uint8_t), &sz);
            pm->buf_wall_mask = wrap_shared_buf(pm->wall_mask, sz);
            pm->pzone = (int32_t *)aligned_shared_alloc(n_tot * sizeof(int32_t), &sz);
            pm->buf_pzone = wrap_shared_buf(pm->pzone, sz);
            pm->pbar = (float *)aligned_shared_alloc((size_t)nz_g * (size_t)(n_zone + 1) * sizeof(float), &sz);
            pm->buf_pbar = wrap_shared_buf(pm->pbar, sz);
            int nlp_a = (n_lp_arr > 0) ? n_lp_arr : 1;
            pm->avg_drop_den = (float *)aligned_shared_alloc(n_tot * (size_t)nlp_a * sizeof(float), &sz);
            pm->buf_avg_drop_den = wrap_shared_buf(pm->avg_drop_den, sz);
            pm->n_lp_arr_cap = nlp_a;
            pm->fvx_d = (float *)aligned_shared_alloc(n_tot * sizeof(float), &sz);
            pm->buf_fvx_d = wrap_shared_buf(pm->fvx_d, sz);
            pm->fvy_d = (float *)aligned_shared_alloc(n_tot * sizeof(float), &sz);
            pm->buf_fvy_d = wrap_shared_buf(pm->fvy_d, sz);
            pm->fvz_d = (float *)aligned_shared_alloc(n_tot * sizeof(float), &sz);
            pm->buf_fvz_d = wrap_shared_buf(pm->fvz_d, sz);

            pm->ibar = ibar; pm->jbar = jbar; pm->kbar = kbar;
            pm->nx_g = nx_g; pm->ny_g = ny_g; pm->nz_g = nz_g;
            pm->n_tot = (int)n_tot;
            pm->n_zone = n_zone;
            pm->ci_lo = ci_lo; pm->ci_hi = ci_hi;
            pm->cj_lo = cj_lo; pm->cj_hi = cj_hi;
            pm->ck_lo = ck_lo; pm->ck_hi = ck_hi;
            pm->xs = (float)xs; pm->ys = (float)ys; pm->zs = (float)zs;
            pm->rdxint = (float)rdxint; pm->rdyint = (float)rdyint; pm->rdzint = (float)rdzint;
            pm->ready = 1;
        } else if (n_zone > pm->n_zone) {
            pm->buf_pbar = nil; free(pm->pbar);
            pm->pbar = (float *)aligned_shared_alloc((size_t)nz_g * (size_t)(n_zone + 1) * sizeof(float), &sz);
            pm->buf_pbar = wrap_shared_buf(pm->pbar, sz);
            pm->n_zone = n_zone;
        }
        memcpy(pm->cell_index, cell_index_in, n_tot * sizeof(int32_t));
        for (size_t i = 0; i < n_tot; ++i) pm->wall_mask[i] = (uint8_t)wall_mask_in[i];
        memcpy(pm->pzone, pzone_in, n_tot * sizeof(int32_t));
        pm->topo_ver = topo_ver;
    }
    fesetenv(&saved);
    pthread_mutex_unlock(&g_part_lock);
    return 1;
}

int fds_apple_part_ensure_move_bufs(
    int nm, int n_elig,
    void **out_pflt, void **out_pint, void **out_pout, void **out_pstat)
{
    if (nm < 0 || n_elig <= 0) return 0;
    pthread_mutex_lock(&g_part_lock);
    if (!g_part_cache || nm >= g_part_cap || !g_part_cache[nm] || !g_part_cache[nm]->ready) {
        pthread_mutex_unlock(&g_part_lock);
        return 0;
    }
    PartMeshCache *pm = g_part_cache[nm];
    if (n_elig > pm->move_cap) {
        int new_cap = (pm->move_cap > 0) ? pm->move_cap : 4096;
        while (new_cap < n_elig) new_cap *= 2;
        fenv_t saved; feholdexcept(&saved);
        @autoreleasepool {
            pm->buf_p_flt = nil;  free(pm->p_flt);  pm->p_flt = NULL;
            pm->buf_p_int = nil;  free(pm->p_int);  pm->p_int = NULL;
            pm->buf_p_out = nil;  free(pm->p_out);  pm->p_out = NULL;
            pm->buf_p_stat = nil; free(pm->p_stat); pm->p_stat = NULL;
            size_t sz = 0;
            pm->p_flt  = (float *)aligned_shared_alloc((size_t)new_cap * 12UL * sizeof(float), &sz);
            pm->buf_p_flt  = wrap_shared_buf(pm->p_flt, sz);
            pm->p_int  = (int32_t *)aligned_shared_alloc((size_t)new_cap * 4UL * sizeof(int32_t), &sz);
            pm->buf_p_int  = wrap_shared_buf(pm->p_int, sz);
            pm->p_out  = (float *)aligned_shared_alloc((size_t)new_cap * 8UL * sizeof(float), &sz);
            pm->buf_p_out  = wrap_shared_buf(pm->p_out, sz);
            pm->p_stat = (int32_t *)aligned_shared_alloc((size_t)new_cap * sizeof(int32_t), &sz);
            pm->buf_p_stat = wrap_shared_buf(pm->p_stat, sz);
            if (!pm->buf_p_flt || !pm->buf_p_int || !pm->buf_p_out || !pm->buf_p_stat) {
                pm->move_cap = 0;
                fesetenv(&saved);
                pthread_mutex_unlock(&g_part_lock);
                return 0;
            }
            pm->move_cap = new_cap;
        }
        fesetenv(&saved);
    }
    *out_pflt  = (void *)pm->p_flt;
    *out_pint  = (void *)pm->p_int;
    *out_pout  = (void *)pm->p_out;
    *out_pstat = (void *)pm->p_stat;
    pthread_mutex_unlock(&g_part_lock);
    return 1;
}

int fds_apple_part_move_solve(
    int nm, int n_elig, int n_total_scalars, int n_tracked_species, int n_lp_arr,
    int near_wall_interp, int particle_drag, int particle_cfl,
    double dt, double t_cur, double t_span, double gx, double gy, double gz, double tmp_min,
    const double *u64, const double *v64, const double *w64,
    const double *rho64, const double *tmp64, const double *zz64,
    const double *pbar64, const double *avg_drop_den64,
    void **out_fvxd, void **out_fvyd, void **out_fvzd)
{
    if (!g_thermo.ready || !g_part_global.ready || !g_part_cache || nm >= g_part_cap ||
        !g_part_cache[nm] || !g_part_cache[nm]->ready || n_elig <= 0) return 0;
    PartMeshCache *pm = g_part_cache[nm];
    TransportMeshCache *tc = get_or_init_transport_cache(nm, pm->ibar, pm->jbar, pm->kbar, n_total_scalars, n_tracked_species);
    if (!tc) return 0;

    size_t n_tot = (size_t)pm->n_tot;
    size_t n_u   = (size_t)tc->nx_u * (size_t)tc->ny_g * (size_t)tc->nz_g;
    size_t n_v   = (size_t)tc->nx_g * (size_t)tc->ny_v * (size_t)tc->nz_g;
    size_t n_w   = (size_t)tc->nx_g * (size_t)tc->ny_g * (size_t)tc->nz_w;
    size_t n_pad = (size_t)tc->nx_p * (size_t)tc->ny_p * (size_t)tc->nz_p;
    fast_f64_to_f32(u64,   tc->u_f32,   n_u);
    fast_f64_to_f32(v64,   tc->v_f32,   n_v);
    fast_f64_to_f32(w64,   tc->w_f32,   n_w);
    fast_f64_to_f32(rho64, tc->rho_f32, n_pad);
    fast_f64_to_f32(tmp64, tc->tmp_f32, n_pad);
    fast_f64_to_f32(zz64,  tc->zz_f32,  n_pad * (size_t)n_tracked_species);
    tc->res_uvw_valid = 0;
    tc->res_rho_valid = 0;
    tc->res_zz_valid = 0;

    fast_f64_to_f32(pbar64, pm->pbar, (size_t)pm->nz_g * (size_t)(pm->n_zone + 1));
    if (n_lp_arr > 0 && g_part_global.any_wake) {
        pthread_mutex_lock(&g_part_lock);
        if (n_lp_arr > pm->n_lp_arr_cap) {
            fenv_t s2; feholdexcept(&s2);
            @autoreleasepool {
                pm->buf_avg_drop_den = nil; free(pm->avg_drop_den); pm->avg_drop_den = NULL;
                size_t sz = 0;
                pm->avg_drop_den = (float *)aligned_shared_alloc(n_tot * (size_t)n_lp_arr * sizeof(float), &sz);
                pm->buf_avg_drop_den = wrap_shared_buf(pm->avg_drop_den, sz);
                pm->n_lp_arr_cap = pm->buf_avg_drop_den ? n_lp_arr : 0;
            }
            fesetenv(&s2);
        }
        pthread_mutex_unlock(&g_part_lock);
        if (!pm->buf_avg_drop_den) return 0;
        fast_f64_to_f32(avg_drop_den64, pm->avg_drop_den, n_tot * (size_t)n_lp_arr);
    }

    if (particle_drag != 0) {
        memset(pm->fvx_d, 0, n_tot * sizeof(float));
        memset(pm->fvy_d, 0, n_tot * sizeof(float));
        memset(pm->fvz_d, 0, n_tot * sizeof(float));
    }

    PartMoveParamsC mp;
    memset(&mp, 0, sizeof(mp));
    mp.n_elig            = (uint32_t)n_elig;
    mp.ibar              = (uint32_t)pm->ibar;
    mp.jbar              = (uint32_t)pm->jbar;
    mp.kbar              = (uint32_t)pm->kbar;
    mp.nx_g              = (uint32_t)pm->nx_g;
    mp.ny_g              = (uint32_t)pm->ny_g;
    mp.nz_g              = (uint32_t)pm->nz_g;
    mp.n_tot             = (uint32_t)pm->n_tot;
    mp.nx_p              = (uint32_t)tc->nx_p;
    mp.ny_p              = (uint32_t)tc->ny_p;
    mp.nz_p              = (uint32_t)tc->nz_p;
    mp.n_pad             = (uint32_t)n_pad;
    mp.nx_u              = (uint32_t)tc->nx_u;
    mp.ny_v              = (uint32_t)tc->ny_v;
    mp.n_tracked_species = (uint32_t)n_tracked_species;
    mp.i_max_temp        = (uint32_t)g_thermo.i_max_temp;
    mp.tab_stride        = (uint32_t)(g_thermo.i_max_temp + 1);
    mp.n_zone            = (uint32_t)pm->n_zone;
    mp.n_lp_arr          = (uint32_t)(g_part_global.any_wake ? n_lp_arr : 0);
    mp.near_wall_interp  = (uint32_t)(near_wall_interp != 0 ? 1 : 0);
    mp.particle_drag     = (uint32_t)(particle_drag != 0 ? 1 : 0);
    mp.particle_cfl      = (uint32_t)(particle_cfl != 0 ? 1 : 0);
    mp.ci_lo = pm->ci_lo; mp.ci_hi = pm->ci_hi;
    mp.cj_lo = pm->cj_lo; mp.cj_hi = pm->cj_hi;
    mp.ck_lo = pm->ck_lo; mp.ck_hi = pm->ck_hi;
    mp.off_x   = pm->off_x;   mp.off_y   = pm->off_y;   mp.off_z   = pm->off_z;
    mp.off_xc  = pm->off_xc;  mp.off_yc  = pm->off_yc;  mp.off_zc  = pm->off_zc;
    mp.off_dx  = pm->off_dx;  mp.off_dy  = pm->off_dy;  mp.off_dz  = pm->off_dz;
    mp.off_dxn = pm->off_dxn; mp.off_dyn = pm->off_dyn; mp.off_dzn = pm->off_dzn;
    mp.off_rdx = pm->off_rdx; mp.off_rdy = pm->off_rdy; mp.off_rdz = pm->off_rdz;
    mp.off_rrn = pm->off_rrn;
    mp.off_ci  = pm->off_ci;  mp.off_cj  = pm->off_cj;  mp.off_ck  = pm->off_ck;
    mp.xs = pm->xs; mp.ys = pm->ys; mp.zs = pm->zs;
    mp.rdxint = pm->rdxint; mp.rdyint = pm->rdyint; mp.rdzint = pm->rdzint;
    mp.dt = (float)dt; mp.t_cur = (float)t_cur; mp.t_span = (float)t_span;
    mp.gx = (float)gx; mp.gy = (float)gy; mp.gz = (float)gz;
    mp.tmp_min = (float)tmp_min;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_part_move_gas];
            [enc setBuffer:pm->buf_p_flt             offset:0 atIndex:0];
            [enc setBuffer:pm->buf_p_int             offset:0 atIndex:1];
            [enc setBuffer:pm->buf_p_out             offset:0 atIndex:2];
            [enc setBuffer:pm->buf_p_stat            offset:0 atIndex:3];
            [enc setBuffer:pm->buf_fvx_d             offset:0 atIndex:4];
            [enc setBuffer:pm->buf_fvy_d             offset:0 atIndex:5];
            [enc setBuffer:pm->buf_fvz_d             offset:0 atIndex:6];
            [enc setBuffer:tc->buf_u                 offset:0 atIndex:7];
            [enc setBuffer:tc->buf_v                 offset:0 atIndex:8];
            [enc setBuffer:tc->buf_w                 offset:0 atIndex:9];
            [enc setBuffer:tc->buf_rho               offset:0 atIndex:10];
            [enc setBuffer:tc->buf_tmp               offset:0 atIndex:11];
            [enc setBuffer:tc->buf_zz                offset:0 atIndex:12];
            [enc setBuffer:g_thermo.buf_mursqmw_tab  offset:0 atIndex:13];
            [enc setBuffer:g_thermo.buf_rsq_mw       offset:0 atIndex:14];
            [enc setBuffer:pm->buf_grid_flt          offset:0 atIndex:15];
            [enc setBuffer:pm->buf_cell_index        offset:0 atIndex:16];
            [enc setBuffer:pm->buf_wall_mask         offset:0 atIndex:17];
            [enc setBuffer:pm->buf_pzone             offset:0 atIndex:18];
            [enc setBuffer:pm->buf_pbar              offset:0 atIndex:19];
            [enc setBuffer:pm->buf_avg_drop_den      offset:0 atIndex:20];
            [enc setBuffer:g_part_global.buf_lpc     offset:0 atIndex:21];
            [enc setBytes:&mp length:sizeof(mp)               atIndex:22];
            NSUInteger tgs = fds_metal_clamp_tgs_1d(g_pso_part_move_gas, (n_elig < 64) ? 32UL : 64UL);
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_elig, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "part_move");
        }
    }
    fesetenv(&saved);
    if (!cb_ok) return 0;

    *out_fvxd = (void *)pm->fvx_d;
    *out_fvyd = (void *)pm->fvy_d;
    *out_fvzd = (void *)pm->fvz_d;
    return 1;
}

int fds_apple_part_ensure_evap_bufs(
    int nm, int n_occ, int n_elig, int n_tracked_species,
    void **out_cin, void **out_czz, void **out_cptr, void **out_cout, void **out_cstat,
    void **out_din, void **out_dint, void **out_dout)
{
    if (!ensure_metal_initialized() || nm < 0 || n_occ <= 0 || n_elig <= 0) return 0;
    pthread_mutex_lock(&g_part_lock);
    if (nm >= g_part_cap) {
        int new_cap = (nm + 8 > g_part_cap * 2) ? (nm + 8) : (g_part_cap * 2);
        PartMeshCache **nc = (PartMeshCache **)calloc((size_t)new_cap, sizeof(PartMeshCache *));
        if (g_part_cache) {
            memcpy(nc, g_part_cache, (size_t)g_part_cap * sizeof(PartMeshCache *));
            free(g_part_cache);
        }
        g_part_cache = nc;
        g_part_cap = new_cap;
    }
    if (!g_part_cache[nm]) {
        g_part_cache[nm] = (PartMeshCache *)calloc(1, sizeof(PartMeshCache));
    }
    PartMeshCache *pm = g_part_cache[nm];

    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        if (n_occ > pm->evap_occ_cap) {
            int new_cap = (pm->evap_occ_cap > 0) ? pm->evap_occ_cap : 4096;
            while (new_cap < n_occ) new_cap *= 2;
            pm->buf_c_in = nil;   free(pm->c_in);
            pm->buf_c_zz = nil;   free(pm->c_zz);
            pm->buf_c_ptr = nil;  free(pm->c_ptr);
            pm->buf_c_out = nil;  free(pm->c_out);
            pm->buf_c_stat = nil; free(pm->c_stat);
            size_t sz = 0;
            pm->c_in   = (float *)aligned_shared_alloc((size_t)new_cap * 12UL * sizeof(float), &sz);
            pm->buf_c_in   = wrap_shared_buf(pm->c_in, sz);
            pm->c_zz   = (float *)aligned_shared_alloc((size_t)new_cap * (size_t)n_tracked_species * sizeof(float), &sz);
            pm->buf_c_zz   = wrap_shared_buf(pm->c_zz, sz);
            pm->c_ptr  = (uint32_t *)aligned_shared_alloc((size_t)(new_cap + 1) * sizeof(uint32_t), &sz);
            pm->buf_c_ptr  = wrap_shared_buf(pm->c_ptr, sz);
            pm->c_out  = (float *)aligned_shared_alloc((size_t)new_cap * 10UL * sizeof(float), &sz);
            pm->buf_c_out  = wrap_shared_buf(pm->c_out, sz);
            pm->c_stat = (int32_t *)aligned_shared_alloc((size_t)new_cap * sizeof(int32_t), &sz);
            pm->buf_c_stat = wrap_shared_buf(pm->c_stat, sz);
            pm->evap_occ_cap = new_cap;
        }
        if (n_elig > pm->evap_drop_cap) {
            int new_cap = (pm->evap_drop_cap > 0) ? pm->evap_drop_cap : 8192;
            while (new_cap < n_elig) new_cap *= 2;
            pm->buf_d_in = nil;  free(pm->d_in);
            pm->buf_d_int = nil; free(pm->d_int);
            pm->buf_d_out = nil; free(pm->d_out);
            size_t sz = 0;
            pm->d_in  = (float *)aligned_shared_alloc((size_t)new_cap * 8UL * sizeof(float), &sz);
            pm->buf_d_in  = wrap_shared_buf(pm->d_in, sz);
            pm->d_int = (uint32_t *)aligned_shared_alloc((size_t)new_cap * sizeof(uint32_t), &sz);
            pm->buf_d_int = wrap_shared_buf(pm->d_int, sz);
            pm->d_out = (float *)aligned_shared_alloc((size_t)new_cap * 6UL * sizeof(float), &sz);
            pm->buf_d_out = wrap_shared_buf(pm->d_out, sz);
            pm->evap_drop_cap = new_cap;
        }
    }
    fesetenv(&saved);

    *out_cin   = (void *)pm->c_in;
    *out_czz   = (void *)pm->c_zz;
    *out_cptr  = (void *)pm->c_ptr;
    *out_cout  = (void *)pm->c_out;
    *out_cstat = (void *)pm->c_stat;
    *out_din   = (void *)pm->d_in;
    *out_dint  = (void *)pm->d_int;
    *out_dout  = (void *)pm->d_out;
    pthread_mutex_unlock(&g_part_lock);
    return 1;
}

int fds_apple_part_evap_solve(
    int nm, int n_occ, int n_elig, int z_idx_0, int particle_cfl,
    double dt, double p_stp, double r0, double tmpa, double tmp_min,
    double sphere_film_fac, double dy_min_blow)
{
    if (!g_thermo.ready || !g_part_global.ready || !g_part_cache || nm >= g_part_cap ||
        !g_part_cache[nm] || n_occ <= 0 || n_elig <= 0) return 0;
    PartMeshCache *pm = g_part_cache[nm];

    PartEvapParamsC ep;
    memset(&ep, 0, sizeof(ep));
    ep.n_occ             = (uint32_t)n_occ;
    ep.n_elig            = (uint32_t)n_elig;
    ep.z_idx             = (uint32_t)z_idx_0;
    ep.n_tracked_species = (uint32_t)g_part_global.n_tracked_species;
    ep.n_species         = (uint32_t)g_part_global.n_species;
    ep.i_max_temp        = (uint32_t)g_part_global.i_max_temp;
    ep.tab_stride        = (uint32_t)(g_part_global.i_max_temp + 1);
    ep.particle_cfl      = (uint32_t)(particle_cfl != 0 ? 1 : 0);
    ep.dt                = (float)dt;
    ep.p_stp             = (float)p_stp;
    ep.r0                = (float)r0;
    ep.tmpa              = (float)tmpa;
    ep.tmp_min           = (float)tmp_min;
    ep.sphere_film_fac   = (float)sphere_film_fac;
    ep.dy_min_blow       = (float)dy_min_blow;

    int cb_ok = 0;
    fenv_t saved; feholdexcept(&saved);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (enc) {
            [enc setComputePipelineState:g_pso_part_evap_cell];
            [enc setBuffer:pm->buf_c_in                   offset:0 atIndex:0];
            [enc setBuffer:pm->buf_c_zz                   offset:0 atIndex:1];
            [enc setBuffer:pm->buf_c_ptr                  offset:0 atIndex:2];
            [enc setBuffer:pm->buf_c_out                  offset:0 atIndex:3];
            [enc setBuffer:pm->buf_c_stat                 offset:0 atIndex:4];
            [enc setBuffer:pm->buf_d_in                   offset:0 atIndex:5];
            [enc setBuffer:pm->buf_d_int                  offset:0 atIndex:6];
            [enc setBuffer:pm->buf_d_out                  offset:0 atIndex:7];
            [enc setBuffer:g_thermo.buf_dz_tab            offset:0 atIndex:8];
            [enc setBuffer:g_thermo.buf_hsens_tab         offset:0 atIndex:9];
            [enc setBuffer:g_thermo.buf_cpz_tab           offset:0 atIndex:10];
            [enc setBuffer:g_thermo.buf_cpbar_tab         offset:0 atIndex:11];
            [enc setBuffer:g_thermo.buf_krsqmw_tab        offset:0 atIndex:12];
            [enc setBuffer:g_thermo.buf_mursqmw_tab       offset:0 atIndex:13];
            [enc setBuffer:g_thermo.buf_rsq_mw            offset:0 atIndex:14];
            [enc setBuffer:g_thermo.buf_mwr_z             offset:0 atIndex:15];
            [enc setBuffer:g_part_global.buf_hv_tabs      offset:0 atIndex:16];
            [enc setBuffer:g_part_global.buf_cpl_tabs     offset:0 atIndex:17];
            [enc setBuffer:g_part_global.buf_cpl_cumsum   offset:0 atIndex:18];
            [enc setBuffer:g_part_global.buf_cplbar_tabs  offset:0 atIndex:19];
            [enc setBuffer:g_part_global.buf_lpc          offset:0 atIndex:20];
            [enc setBuffer:g_part_global.buf_spec         offset:0 atIndex:21];
            [enc setBuffer:g_part_global.buf_evap         offset:0 atIndex:22];
            [enc setBytes:&ep length:sizeof(ep)                    atIndex:23];
            NSUInteger tgs = fds_metal_clamp_tgs_1d(g_pso_part_evap_cell, (n_occ < 64) ? 32UL : 64UL);
            [enc dispatchThreads:MTLSizeMake((NSUInteger)n_occ, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            cb_ok = fds_metal_check_cb(cb, "part_evap");
        }
    }
    fesetenv(&saved);
    return cb_ok;
}

// ============================================================================
// Shared Metal Accessors & Spectral Preconditioner Bridge (metal_solver_shared.h)
// ============================================================================

int fds_metal_ensure_ready(void) {
    resolve_env_backend_once();
    if (g_backend_mode != FDS_BACKEND_METAL) return 0;
    return ensure_metal_initialized();
}

id<MTLDevice> fds_metal_get_device(void) {
    return g_device;
}

id<MTLCommandQueue> fds_metal_get_queue(void) {
    return g_queue;
}

void *fds_metal_shared_alloc(size_t nbytes, size_t *out_aligned_bytes) {
    return aligned_shared_alloc(nbytes, out_aligned_bytes);
}

id<MTLBuffer> fds_metal_wrap_shared_buf(void *ptr, size_t aligned_bytes) {
    return wrap_shared_buf(ptr, aligned_bytes);
}

id<MTLBuffer> fds_metal_wrap_shared_buf_owned(void *ptr, size_t aligned_bytes) {
    return wrap_shared_buf_owned(ptr, aligned_bytes);
}

void fds_metal_fast_f64_to_f32(const double *src, float *dst, size_t n) {
    fast_f64_to_f32(src, dst, n);
}

void fds_metal_fast_f32_to_f64(const float *src, double *dst, size_t n) {
    fast_f32_to_f64(src, dst, n);
}

int fds_metal_get_thermo_mu_bufs(
    id<MTLBuffer> __strong *out_mursqmw, id<MTLBuffer> __strong *out_rsq_mw,
    int *out_i_max_temp, int *out_n_tracked)
{
    pthread_mutex_lock(&g_trans_lock);
    if (!g_thermo.ready || !g_thermo.buf_mursqmw_tab || !g_thermo.buf_rsq_mw) {
        pthread_mutex_unlock(&g_trans_lock);
        return 0;
    }
    if (out_mursqmw)    *out_mursqmw    = g_thermo.buf_mursqmw_tab;
    if (out_rsq_mw)     *out_rsq_mw     = g_thermo.buf_rsq_mw;
    if (out_i_max_temp) *out_i_max_temp = g_thermo.i_max_temp;
    if (out_n_tracked)  *out_n_tracked  = g_thermo.n_tracked_species;
    pthread_mutex_unlock(&g_trans_lock);
    return 1;
}

int fds_metal_get_ht1d_matl_bufs(
    id<MTLBuffer> __strong *out_mat_k_s, id<MTLBuffer> __strong *out_mat_c_s,
    int *out_i_max_temp, int *out_n_matl)
{
    pthread_mutex_lock(&g_ht1d_lock);
    if (!g_ht1d_matl.ready || !g_ht1d_matl.buf_mat_k_s || !g_ht1d_matl.buf_mat_c_s) {
        pthread_mutex_unlock(&g_ht1d_lock);
        return 0;
    }
    if (out_mat_k_s)    *out_mat_k_s    = g_ht1d_matl.buf_mat_k_s;
    if (out_mat_c_s)    *out_mat_c_s    = g_ht1d_matl.buf_mat_c_s;
    if (out_i_max_temp) *out_i_max_temp = g_ht1d_matl.i_max_temp;
    if (out_n_matl)     *out_n_matl     = g_ht1d_matl.n_matl;
    pthread_mutex_unlock(&g_ht1d_lock);
    return 1;
}

int fds_metal_spectral_pois3d(
    int slot_id,
    int L, int M, int N,
    int lbc, int mbc, int nbc,
    double dx, double dy, double dz,
    double *rhs_inout)
{
    resolve_env_backend_once();
    if (slot_id < 0 || L < 3 || M < 3 || N < 3 || !rhs_inout) return 0;
    double save_f[16];
    memset(save_f, 0, sizeof(save_f));
    save_f[1 + 3]  = 0.0;
    save_f[2 + 3]  = dx;
    save_f[3 + 3]  = (double)L;
    save_f[4 + 3]  = (double)(lbc + 1);
    save_f[5 + 3]  = dy;
    save_f[6 + 3]  = (double)M;
    save_f[7 + 3]  = (double)(mbc + 1);
    save_f[8 + 3]  = dz;
    save_f[9 + 3]  = (double)N;
    save_f[10 + 3] = (double)(nbc + 1);
    save_f[11 + 3] = 0.0;

    double *hx_f = (double *)malloc((size_t)(L + 2) * sizeof(double));
    if (!hx_f) return 0;
    for (int i = 0; i < L + 2; ++i) hx_f[i] = 1.0;

    // GPU-H1: Dedicated spectral cache table (zero collision with Fishpak mesh NM!)
    PoisMeshCache *c = get_pois_cache_table(&g_spec_pois_cache, &g_spec_pois_cap,
                                            slot_id, L, M, N, L, save_f, hx_f);
    free(hx_f);
    if (!c) return 0;

    size_t LMN = (size_t)L * (size_t)M * (size_t)N;
    int singular = ((lbc == 0 || lbc == 3) && (mbc == 0 || mbc == 3) && (nbc == 0 || nbc == 3));
    if (singular) subtract_hx_weighted_mean(c, rhs_inout);

    // For a preconditioner pass, single-pass FP32 Metal (when >= threshold) or FP64 Accelerate AMX is ideal
    if (g_backend_mode == FDS_BACKEND_METAL && c->metal_ready && (LMN >= g_min_metal_pois_cells || g_force_metal_pois)) {
        double max_b = 0.0;
        for (size_t idx = 0; idx < LMN; ++idx) {
            double av = fabs(rhs_inout[idx]);
            if (av > max_b) max_b = av;
        }
        if (max_b > 0.0) {
            double inv_b = 1.0 / max_b;
            for (size_t idx = 0; idx < LMN; ++idx) c->rhs_f32[idx] = (float)(rhs_inout[idx] * inv_b);
            if (run_metal_pois_pass(c)) {
                for (size_t idx = 0; idx < LMN; ++idx) rhs_inout[idx] = (double)c->rhs_f32[idx] * max_b;
            } else {
                run_accel_pois_fp64(c, rhs_inout);
            }
        } else {
            memset(rhs_inout, 0, LMN * sizeof(double));
        }
    } else {
        run_accel_pois_fp64(c, rhs_inout);
    }

    if (singular) subtract_hx_weighted_mean(c, rhs_inout);
    return 1;
}

void fds_metal_spectral_pois3d_free(int slot_id) {
    if (slot_id < 0) return;
    pthread_mutex_lock(&g_pois_lock);
    if (g_spec_pois_cache && slot_id < g_spec_pois_cap && g_spec_pois_cache[slot_id]) {
        free_pois_cache_contents(g_spec_pois_cache[slot_id]);
        free(g_spec_pois_cache[slot_id]);
        g_spec_pois_cache[slot_id] = NULL;
    }
    pthread_mutex_unlock(&g_pois_lock);
}

void fds_apple_shutdown(void) {
    @autoreleasepool {
        fds_apple_geom_pres_shutdown();
        fds_apple_ext_shutdown();

        pthread_mutex_lock(&g_pois_lock);
        if (g_pois_cache) {
            for (int i = 0; i < g_pois_cap; ++i) {
                if (g_pois_cache[i]) {
                    free_pois_cache_contents(g_pois_cache[i]);
                    free(g_pois_cache[i]);
                }
            }
            free(g_pois_cache); g_pois_cache = NULL; g_pois_cap = 0;
        }
        if (g_spec_pois_cache) {
            for (int i = 0; i < g_spec_pois_cap; ++i) {
                if (g_spec_pois_cache[i]) {
                    free_pois_cache_contents(g_spec_pois_cache[i]);
                    free(g_spec_pois_cache[i]);
                }
            }
            free(g_spec_pois_cache); g_spec_pois_cache = NULL; g_spec_pois_cap = 0;
        }
        pthread_mutex_unlock(&g_pois_lock);
        shutdown_metal4_engine();
    }
}

#endif // WITH_APPLE_SILICON
