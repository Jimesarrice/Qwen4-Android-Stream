#include "qstream.h"
#include "shape.h"
#include "queue-wire.h"
#pragma weak dspqueue_import
#pragma weak dspqueue_read_noblock
#include "hmx-memory.h"
#include "worker_pool.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include <hexagon_protos.h>
#include "HAP_perf.h"
#include "HAP_mem.h"
#include "qurt_memory.h"
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int words __attribute__((vector_size(128)));
typedef float floats __attribute__((vector_size(128)));
typedef unsigned char bytes32 __attribute__((vector_size(32)));
/* Expand upon admission. Each vector contains four consecutive input
   coefficients for each of the 32 output channels consumed by vrmpy. */
typedef struct {
    HVX_Vector coeff[64];
    bytes32 minima[16];
    floats scale, bias;
} Panel;
enum { PANELS = WIDTH * HIDDEN / (32 * 256) };
typedef struct {
    int packed[HIDDEN / 4], sum[HIDDEN / 16];
    float scale[HIDDEN / 256];
} Input;
/* Each worker keeps at most eight lanes live in the HVX kernels. A wider
   RPC may contain multiple groups for the same expert. */
typedef struct {
    const Input *input[8];
    Input *middle;
    float (*gate)[WIDTH], (*up)[WIDTH], (*down)[HIDDEN];
    const unsigned char *weight;
    const float *silu_tail;
    int rows, panels, panel_flags;
} Group;
// One row per routed edge. All group workers finish before the session's
// single expert dispatcher starts its next layer.
typedef struct {
    Input middle[EXPERT_MAX_EDGES];
    float gate[EXPERT_MAX_EDGES][WIDTH], up[EXPERT_MAX_EDGES][WIDTH], down[EXPERT_MAX_EDGES][HIDDEN];
    Input inputs[EXPERT_MAX_ROWS];
    const float *ordered[EXPERT_MAX_EDGES];
    int slot_for[EXPERT_MAX_EDGES];
    Group jobs[EXPERT_MAX_EDGES];
} GroupWorkspace;
typedef struct Job Job;
typedef struct {
    worker_pool_context_t pool;
    dspqueue_t channel;
    uint32_t channel_seq;
    Panel *weight[256];
    unsigned char *packed[4096];
    unsigned long long calls, weight_us, math_us;
    unsigned long long fd_map_us, fd_invalidate_us, fd_release_us;
    int power[4];
    float *silu_tail;
    HmxMemory hmx;
    GroupWorkspace *groups;
    unsigned vtcm_handle;
    unsigned char *vtcm;
    void *pending_slab;
    int reuse_fd, reuse_count;
    int next_tile, tiles;
    unsigned long long tile_reuse_count;
    int pending_edges, pending_rows, pending_stride, pending_fd, pending_bytes;
    Job *single_jobs;
    unsigned long long group_rows[8];
    int queue_groups, profile_groups, panel_flags, parallel_merge, stream_groups;
    unsigned long long group_setup_us, group_work_us, group_merge_us;
} Session;

static void unpack(Panel *out, const unsigned char *src) {
    HVX_Vector mask = Q6_V_vsplat_R(0x03030303);
    for (int b = 0; b < 3 * PANELS; ++b) {
        for (int t = 0; t < 8; ++t) {
            const unsigned char *tile = src + (8 * b + t) * TILE;
            for (int half = 0; half < 2; ++half) {
                int g = t * 2 + half;
                bytes32 factors;
                memcpy(&factors, tile + 256 + 32 * half, 32);
                out[b].minima[g] = factors >> 4;
                words scales = __builtin_convertvector(factors & 15, words) * 0x01010101;
                HVX_Vector raw;
                memcpy(&raw, tile + half * 128, 128);
                for (int j = 0; j < 4; ++j) {
                    HVX_Vector q = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw, 2 * j), mask);
                    typedef unsigned char bytes __attribute__((vector_size(128)));
                    out[b].coeff[4 * g + j] = (HVX_Vector)((bytes)q * (bytes)scales);
                }
            }
            for (int lane = 0; lane < 8; ++lane) {
                __fp16 f;
                memcpy(&f, tile + 320 + 2 * lane, 2);
                if (t < 4)
                    out[b].scale[t * 8 + lane] = f;
                else
                    out[b].bias[(t - 4) * 8 + lane] = f;
            }
        }
    }
}

// For finite values in [-127,127] this rounds halfway cases away from zero.
static inline int round_activation(float x) {
    int base = (int)x;
    float fraction = x - (float)base;
    return base + (fraction >= 0.5f) - (fraction <= -0.5f);
}
enum { SILU_RESOLUTION = 128, SILU_EXTENT = 16 * SILU_RESOLUTION };
static void apply_gate(float *gate, const float *up, const float *tail) {
    if (!tail) {
        for (int i = 0; i < WIDTH; ++i)
            gate[i] = gate[i] / (1.f + expf(-gate[i])) * up[i];
        return;
    }
    for (int i = 0; i < WIDTH; ++i) {
        float x = gate[i], pos = fabsf(x) * SILU_RESOLUTION, correction = 0;
        if (pos < SILU_EXTENT) {
            int j = (int)pos;
            correction = tail[j] + (pos - j) * (tail[j + 1] - tail[j]);
        }
        gate[i] = (fmaxf(x, 0.f) + correction) * up[i];
    }
}
int qstream_fast_activations(remote_handle64 h, int enabled) {
    Session *s = (Session *)(uintptr_t)h;
    if (!enabled) {
        free(s->silu_tail);
        s->silu_tail = NULL;
    } else if (!s->silu_tail) {
        s->silu_tail = malloc((SILU_EXTENT + 1) * sizeof(float));
        if (!s->silu_tail)
            return 12;
        for (int i = 0; i <= SILU_EXTENT; ++i) {
            float a = (float)i / SILU_RESOLUTION;
            s->silu_tail[i] = -a / (1.f + expf(a));
        }
    }
    return 0;
}
static void quantize(Input *q, const float *x, int n) {
    memset(q->sum, 0, n / 16 * sizeof(int));
    for (int b = 0; b < n / 256; ++b) {
        float peak = 0;
        for (int i = 0; i < 256; ++i)
            peak = fmaxf(peak, fabsf(x[b * 256 + i]));
        float step = peak > 0 ? peak / 127.f : 1.f;
        q->scale[b] = step;
        float inverse = 1.f / step;
        for (int i = b * 256; i < (b + 1) * 256; i += 4) {
            unsigned w = 0;
            for (int j = 0; j < 4; ++j) {
                int v = round_activation(x[i + j] * inverse);
                w |= (unsigned)(uint8_t)v << (8 * j);
                q->sum[i / 16] += v;
            }
            q->packed[i / 4] = (int)w;
        }
    }
}
static void project(const Panel *matrix, const Input *x, float *y, int cols, int rows) {
    for (int row = 0; row < rows; row += 32) {
        floats total = {0};
        for (int b = 0; b < cols / 256; ++b) {
            const Panel *p = matrix++;
            HVX_Vector dot = Q6_V_vzero();
            words offset = {0};
            for (int g = 0; g < 16; ++g) {
                for (int j = 0; j < 4; ++j)
                    dot = Q6_Vw_vrmpyacc_VwVubRb(dot, p->coeff[4 * g + j], x->packed[64 * b + 4 * g + j]);
                offset += __builtin_convertvector(p->minima[g], words) * x->sum[b * 16 + g];
            }
            total += (__builtin_convertvector((words)dot, floats) * p->scale +
                      __builtin_convertvector(offset, floats) * p->bias) *
                     x->scale[b];
        }
        memcpy(y + row, &total, sizeof total);
    }
}
/* Streaming kernel. One packed tile spans 32 output rows and 32 input
   columns. Accumulate both the quant and minimum contributions as integers
   until the end of each Q2_K superblock. */
// The final 128 bytes of each tile contain both scale groups. Widen from
// one vector load to avoid scalar byte gathers in the signal processor.
static inline HVX_VectorPair tile_factors(const unsigned char *src) {
    HVX_Vector tail;
    memcpy(&tail, src + TILE - 128, 128);
    HVX_Vector factors = Q6_V_vror_VR(tail, 48);
    return Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(factors)));
}
static void compact_project(const unsigned char *src, const Input *x, float *y, int cols, int rows) {
    HVX_Vector mask = Q6_V_vsplat_R(0x03030303);
    typedef __fp16 half32 __attribute__((vector_size(64)));
    for (int r = 0; r < rows; r += 32) {
        floats result = {0};
        for (int b = 0; b < cols / 256; ++b) {
            words dots = {0}, offsets = {0};
            half32 d, m;
            for (int t = 0; t < 8; ++t, src += TILE) {
                HVX_VectorPair factor_pair = tile_factors(src);
                void *dst = t < 4 ? (void *)&d : (void *)&m;
                memcpy((unsigned char *)dst + 16 * (t % 4), src + 320, 16);
                for (int g = 0; g < 2; ++g) {
                    HVX_Vector raw;
                    memcpy(&raw, src + 128 * g, 128);
                    int pos = 16 * b + 2 * t + g;
                    HVX_Vector dot = Q6_V_vzero();
                    for (int j = 0; j < 4; ++j) {
                        HVX_Vector q = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw, 2 * j), mask);
                        dot = Q6_Vw_vrmpyacc_VwVubRb(dot, q, x->packed[4 * pos + j]);
                    }
                    words sc = (words)(g ? Q6_V_hi_W(factor_pair) : Q6_V_lo_W(factor_pair));
                    dots += (sc & 15) * (words)dot;
                    offsets += (sc >> 4) * x->sum[pos];
                }
            }
            result += (__builtin_convertvector(dots, floats) * __builtin_convertvector(d, floats) +
                       __builtin_convertvector(offsets, floats) * __builtin_convertvector(m, floats)) *
                      x->scale[b];
        }
        memcpy(y + r, &result, sizeof result);
    }
}
// Read four consecutive 32-lane scale groups with one aligned vector.
// Keep the candidate count constant at each call site so the compiler can
// keep independent dot products in HVX registers while sharing the unpack.
static inline __attribute__((always_inline)) void panel_rows(const unsigned char *base, const Input *const *inputs,
                                         float *const *outputs, int count, int cols, int rows, int paired) {
    HVX_Vector mask = Q6_V_vsplat_R(0x03030303);
    for (int r = 0; r < rows; r += 32) {
        floats result[4] = {0};
        for (int b = 0; b < cols / 256; ++b, base += PANEL_BYTES) {
            const HVX_Vector *v = (const HVX_Vector *)base;
            words dots[4] = {0}, offsets[4] = {0};
            for (int t = 0; t < 4; ++t) {
                HVX_VectorPair halves = Q6_Wuh_vunpack_Vub(v[16 + t]);
                HVX_VectorPair a = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(halves));
                HVX_VectorPair c = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(halves));
                if (paired) {
                    // Each signed dot fits in 16 bits (16 * 127 * 3). Pack two
                    // adjacent Q2 groups per word, preserving output channel order.
                    HVX_Vector factors[2] = {Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(a), Q6_V_lo_W(a)),
                                             Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(c), Q6_V_lo_W(c))};
                    for (int pair = 0; pair < 2; ++pair) {
                        const int g = t * 4 + pair * 2, pos = b * 16 + g;
                        HVX_Vector lo[4] = {0}, hi[4] = {0};
                        for (int j = 0; j < 4; ++j) {
                            HVX_Vector u = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v[g], 2*j), mask);
                            HVX_Vector w = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(v[g+1], 2*j), mask);
                            for (int k = 0; k < count; ++k) {
                                const int *x = inputs[k]->packed + 4 * pos;
                                lo[k] = Q6_Vw_vrmpyacc_VwVubRb(lo[k], u, x[j]);
                                hi[k] = Q6_Vw_vrmpyacc_VwVubRb(hi[k], w, x[j+4]);
                            }
                        }
                        HVX_Vector sc = Q6_V_vand_VV(factors[pair], Q6_V_vsplat_R(0x000f000f));
                        HVX_Vector mn = Q6_Vuh_vlsr_VuhR(factors[pair], 4);
                        for (int k = 0; k < count; ++k) {
                            const int *sum = inputs[k]->sum + pos;
                            unsigned sums = (uint16_t)sum[0] | ((uint32_t)sum[1] << 16);
                            HVX_Vector dot = Q6_Vh_vshuffe_VhVh(hi[k], lo[k]);
                            dots[k] = Q6_Vw_vdmpyacc_VwVhVh_sat(dots[k], dot, sc);
                            offsets[k] = Q6_Vw_vdmpyacc_VwVhVh_sat(offsets[k], Q6_V_vsplat_R(sums), mn);
                        }
                    }
                    continue;
                }
                words factors[4] = {(words)Q6_V_lo_W(a), (words)Q6_V_hi_W(a), (words)Q6_V_lo_W(c),
                                    (words)Q6_V_hi_W(c)};
                for (int g = 0; g < 4; ++g) {
                    int group = 4 * t + g;
                    HVX_Vector raw = v[group], dot[4] = {0};
                    for (int j = 0; j < 4; ++j) {
                        HVX_Vector q = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw, 2 * j), mask);
                        for (int lane = 0; lane < count; ++lane)
                            dot[lane] = Q6_Vw_vrmpyacc_VwVubRb(dot[lane], q, inputs[lane]->packed[b * 64 + group * 4 + j]);
                    }
                    for (int lane = 0; lane < count; ++lane) {
                        dots[lane] += (factors[g] & 15) * (words)dot[lane];
                        offsets[lane] += (factors[g] >> 4) * inputs[lane]->sum[b * 16 + group];
                    }
                }
            }
            for (int lane = 0; lane < count; ++lane)
                result[lane] += (__builtin_convertvector(dots[lane], floats) * (floats)v[20] +
                                 __builtin_convertvector(offsets[lane], floats) * (floats)v[21]) *
                                inputs[lane]->scale[b];
        }
        for (int lane = 0; lane < count; ++lane)
            memcpy(outputs[lane] + r, &result[lane], 128);
    }
}
static void panel_project(const unsigned char *base, const Input *x, float *y, int cols, int rows) {
    panel_rows(base, &x, &y, 1, cols, rows, 0);
}
static inline __attribute__((always_inline)) void panel_dispatch(const unsigned char *base, const Input *const *inputs, float *const *outputs,
                        int count, int cols, int rows, int panel_flags, int paired) {
    int i = 0;
    for (; i + 4 <= count; i += 4)
        panel_rows(base, inputs + i, outputs + i, 4, cols, rows, paired);
    // A residual of three normally needs two complete panel scans (2 + 1).
    // Keep three accumulators live and unpack each Q2 tile only once.
    if ((panel_flags & PANEL_TRIPLES) && count - i == 3) {
        panel_rows(base, inputs + i, outputs + i, 3, cols, rows, paired);
        return;
    }
    if (i + 2 <= count) {
        panel_rows(base, inputs + i, outputs + i, 2, cols, rows, paired);
        i += 2;
    }
    if (i < count)
        panel_rows(base, inputs + i, outputs + i, 1, cols, rows, paired);
}
static void panel_group(const unsigned char *base, const Input *const *inputs, float *const *outputs,
                        int count, int cols, int rows, int panel_flags) {
    if (panel_flags & PANEL_PAIRDOT)
        panel_dispatch(base, inputs, outputs, count, cols, rows, panel_flags, 1);
    else
        panel_dispatch(base, inputs, outputs, count, cols, rows, panel_flags, 0);
}
// Two disjoint VTCM banks per queue consumer. Each stripe holds whole
// output rows for both projection shapes, so no partial sums cross stripes.
enum { STRIPE = 16 * PANEL_BYTES, DMA_WORKERS = 8 };
_Static_assert(PANEL_MATRIX % STRIPE == 0, "incomplete stripe");
_Static_assert(sizeof(hexagon_udma_descriptor_type0_t) == 16, "DMA descriptor ABI");

int qstream_panel_dma(remote_handle64 h) {
    Session *s = (Session *)(uintptr_t)h;
    if (!s->queue_groups) return 22;
    if (s->vtcm) return 0;
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) || HAP_compute_res_attr_set_serialize(&attr, 0) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, 2 * STRIPE * DMA_WORKERS, 1)) return 95;
    unsigned id = HAP_compute_res_acquire(&attr, 100000);
    if (!id) return 16;
    unsigned char *buf = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    if (!buf || ((uintptr_t)buf & 127)) {
        HAP_compute_res_release(id);
        return 12;
    }
    s->vtcm_handle = id;
    s->vtcm = buf;
    return 0;
}

_Static_assert((PANEL_MATRIX / STRIPE) % 2 == 0, "next matrix starts in bank zero");
_Static_assert((STRIPE / PANEL_BYTES) % (HIDDEN / 256) == 0 &&
               (STRIPE / PANEL_BYTES) % (WIDTH / 256) == 0, "split panel row");
int qstream_panel_stream(remote_handle64 h) {
    int rc = qstream_panel_dma(h);
    if (!rc) ((Session *)(uintptr_t)h)->stream_groups = 1;
    return rc;
}

static inline void stage_stripe(hexagon_udma_descriptor_type0_t *d, const unsigned char *src,
                                unsigned char *dest) {
    *d = (hexagon_udma_descriptor_type0_t){.length = STRIPE, .src = (void *)src, .dst = dest};
    __asm__ volatile("release(%0):at" :: "r"(d) : "memory");
    Q6_dmstart_A(d);
    __asm__ volatile("" ::: "memory");
}

struct Job {
    const unsigned char *source;
    Panel *weight;
    int panels;
    const unsigned char *compact;
    const Input *x;
    const float *silu_tail;
    worker_synctoken_t *barrier;
    Input middle;
    float gate[WIDTH], up[WIDTH], down[HIDDEN];
};
static void forward(void *ptr) {
    Job *job = ptr;
    if (job->source)
        unpack(job->weight, job->source);
    if (job->panels) {
        panel_project(job->compact, job->x, job->gate, HIDDEN, WIDTH);
        panel_project(job->compact + PANEL_MATRIX, job->x, job->up, HIDDEN, WIDTH);
    } else if (job->compact) {
        compact_project(job->compact, job->x, job->gate, HIDDEN, WIDTH);
        compact_project(job->compact + MATRIX_BYTES, job->x, job->up, HIDDEN, WIDTH);
    } else {
        project(job->weight, job->x, job->gate, HIDDEN, WIDTH);
        project(job->weight + PANELS, job->x, job->up, HIDDEN, WIDTH);
    }
    apply_gate(job->gate, job->up, job->silu_tail);
    quantize(&job->middle, job->gate, WIDTH);
    if (job->panels)
        panel_project(job->compact + 2 * PANEL_MATRIX, &job->middle, job->down, WIDTH, HIDDEN);
    else if (job->compact)
        compact_project(job->compact + 2 * MATRIX_BYTES, &job->middle, job->down, WIDTH, HIDDEN);
    else
        project(job->weight + 2 * PANELS, &job->middle, job->down, WIDTH, HIDDEN);
    worker_pool_synctoken_jobdone(job->barrier);
}
int qstream_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    Session *s = calloc(1, sizeof *s);
    if (!s)
        return 12;
    HAP_power_request_t hvx = {0};
    hvx.type = HAP_power_set_HVX;
    hvx.hvx.power_up = 1;
    s->power[0] = HAP_power_set(s, &hvx);
    s->power[1] = HAP_power_set_dcvs_option(s, 1, HAP_DCVS_V2_PERFORMANCE_MODE);
    s->power[2] =
        HAP_power_set_core_corner(s, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO);
    s->power[3] =
        HAP_power_set_bus_corner(s, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO, HAP_DCVS_VCORNER_TURBO);
    if (worker_pool_init(&s->pool)) {
        HAP_power_destroy_client(s);
        free(s);
        return 12;
    }
    *h = (uintptr_t)s;
    return 0;
}
HmxMemory *qstream_hmx_memory(remote_handle64 h) { return &((Session *)(uintptr_t)h)->hmx; }
// Optional session vote. The client is destroyed on close, including on the sync path.
int qstream_power_mode(remote_handle64 h, int mode) {
    Session *s = (Session *)(uintptr_t)h;
    if (!s || (mode != 1 && mode != 2)) return 22;
    HAP_power_request_t vote = {0};
    vote.type = HAP_power_set_DCVS_v3;
    vote.dcvs_v3.set_sleep_disable = 1;
    vote.dcvs_v3.sleep_disable = HAP_DCVS_LPM_LEVEL1;
    if (mode == 2) {
        vote.dcvs_v3.set_dcvs_enable = 1;
        vote.dcvs_v3.dcvs_enable = 0;
        vote.dcvs_v3.set_core_params = vote.dcvs_v3.set_bus_params = 1;
        vote.dcvs_v3.core_params.min_corner = vote.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
        vote.dcvs_v3.core_params.max_corner = vote.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
        vote.dcvs_v3.core_params.target_corner = vote.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    }
    return HAP_power_set(s, &vote);
}
// One live mapping for either a decode pair or one prefill tile sequence.
// ARM cancels interrupted sequences before unregistering its layer FDs.
static int drop_mapping(Session *s) {
    s->next_tile = 0;
    if (!s->pending_slab) return 0;
    int rc = HAP_munmap(s->pending_slab, s->pending_bytes);
    if (!rc) s->pending_slab = NULL;
    return rc;
}
int qstream_fd_reuse(remote_handle64 h, int enabled, int *reused) {
    Session *s = (Session *)(uintptr_t)h;
    *reused = s->reuse_count;
    if (enabled < 0 || enabled > 1 || s->channel) return 22;
    s->pending_edges = 0;
    s->reuse_fd = enabled;
    return drop_mapping(s);
}
int qstream_close(remote_handle64 h) {
    int rc = qstream_detach_queue(h);
    if (rc) return rc;
    int unmap_rc = drop_mapping((Session *)(uintptr_t)h);
    qstream_release_hmx(qstream_hmx_memory(h));
    free(((Session *)(uintptr_t)h)->silu_tail);
    Session *s = (Session *)(uintptr_t)h;
    worker_pool_deinit(&s->pool);
    if (s->vtcm_handle) HAP_compute_res_release(s->vtcm_handle);
    free(s->single_jobs);
    free(s->groups);
    for (int i = 0; i < 256; ++i)
        free(s->weight[i]);
    for (int i = 0; i < 4096; ++i)
        free(s->packed[i]);
    HAP_power_destroy_client(s);
    free(s);
    return unmap_rc;
}
static int calculate(Session *s, const unsigned char **compact, int panels, const unsigned char *updates,
                     const int *slots, int count, const int *route, const float *coeff, const float *x,
                     float *y) {
    unsigned long long started = HAP_perf_get_time_us();
    if (!s->single_jobs)
        s->single_jobs = memalign(128, TOP * sizeof(Job));
    Job *jobs = s->single_jobs;
    if (!jobs)
        return 12;
    Input input;
    quantize(&input, x, HIDDEN);
    worker_synctoken_t barrier;
    worker_pool_synctoken_init(&barrier, TOP);
    for (int i = 0; i < TOP; ++i) {
        Job *job = &jobs[i];
        job->panels = panels;
        job->source = NULL;
        job->compact = compact ? compact[i] : NULL;
        for (int j = 0; j < count; ++j)
            if (route[i] == slots[j])
                job->source = updates + j * EXPERT_BYTES;
        job->weight = compact ? NULL : s->weight[route[i]];
        job->x = &input;
        job->silu_tail = s->silu_tail;
        job->barrier = &barrier;
        if (worker_pool_submit(s->pool, (worker_pool_job_t){forward, job}))
            forward(job);
    }
    worker_pool_synctoken_wait(&barrier);
    memset(y, 0, HIDDEN * sizeof(float));
    for (int i = 0; i < TOP; ++i)
        for (int j = 0; j < HIDDEN; ++j)
            y[j] += coeff[i] * jobs[i].down[j];
    s->math_us += HAP_perf_get_time_us() - started;
    ++s->calls;
    return 0;
}
int qstream_experts(remote_handle64 h, const unsigned char *updates, int size, const int *slots, int count,
                    const int *route, int nr, const float *coeff, int nc, const float *x, int nx, float *y,
                    int ny) {
    Session *s = (Session *)(uintptr_t)h;
    if (count < 0 || count > TOP || size != count * EXPERT_BYTES || nr != TOP || nc != TOP || nx != HIDDEN ||
        ny != HIDDEN)
        return 22;
    for (int i = 0; i < count; ++i) {
        if ((unsigned)slots[i] >= 256)
            return 22;
        if (!s->weight[slots[i]])
            s->weight[slots[i]] = memalign(128, 3 * PANELS * sizeof(Panel));
        if (!s->weight[slots[i]])
            return 12;
    }
    for (int j = 0; j < count; ++j) {
        int found = 0;
        for (int i = 0; i < TOP; ++i)
            found += route[i] == slots[j];
        if (found != 1)
            return 22;
    }
    for (int i = 0; i < TOP; ++i) {
        if ((unsigned)route[i] >= 256 || !s->weight[route[i]])
            return 22;
        for (int j = 0; j < i; ++j)
            if (route[j] == route[i])
                return 22;
    }
    return calculate(s, NULL, 0, updates, slots, count, route, coeff, x, y);
}
int qstream_packed(remote_handle64 h, const unsigned char *w0, int n0, const unsigned char *w1, int n1,
                   const unsigned char *w2, int n2, const unsigned char *w3, int n3, const unsigned char *w4,
                   int n4, const unsigned char *w5, int n5, const unsigned char *w6, int n6,
                   const unsigned char *w7, int n7, const float *coeff, int nc, const float *x, int nx,
                   float *y, int ny) {
    int lengths[TOP] = {n0, n1, n2, n3, n4, n5, n6, n7};
    const unsigned char *weights[TOP] = {w0, w1, w2, w3, w4, w5, w6, w7};
    for (int i = 0; i < TOP; ++i)
        if (lengths[i] != n0 || (n0 != EXPERT_BYTES && n0 != PANEL_EXPERT))
            return 22;
    if (nc != TOP || nx != HIDDEN || ny != HIDDEN)
        return 22;
    return calculate((Session *)(uintptr_t)h, weights, n0 == PANEL_EXPERT, NULL, NULL, 0, NULL, coeff, x, y);
}

/* Process all positions routed to one expert while each Q2 tile is hot.
   Different experts remain independent worker jobs. */
static void group_project(const unsigned char *matrix, const Input **x, float *y, int pitch, int n, int cols,
                          int rows) {
    if (n == 1) {
        compact_project(matrix, x[0], y, cols, rows);
        return;
    }
    HVX_Vector mask = Q6_V_vsplat_R(0x03030303);
    typedef __fp16 half32 __attribute__((vector_size(64)));
    for (int r = 0; r < rows; r += 32) {
        floats result[8] = {0};
        for (int b = 0; b < cols / 256; ++b) {
            words dots[8] = {0}, offsets[8] = {0};
            half32 d, m;
            for (int t = 0; t < 8; ++t, matrix += TILE) {
                HVX_VectorPair factor_pair = tile_factors(matrix);
                memcpy((unsigned char *)(t < 4 ? &d : &m) + 16 * (t % 4), matrix + 320, 16);
                for (int g = 0; g < 2; ++g) {
                    HVX_Vector raw, q[4];
                    memcpy(&raw, matrix + 128 * g, 128);
                    words sc = (words)(g ? Q6_V_hi_W(factor_pair) : Q6_V_lo_W(factor_pair));
                    for (int j = 0; j < 4; ++j)
                        q[j] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(raw, 2 * j), mask);
                    int k = b * 16 + t * 2 + g;
                    for (int v = 0; v < n; ++v) {
                        HVX_Vector dot = Q6_V_vzero();
                        for (int j = 0; j < 4; ++j)
                            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, q[j], x[v]->packed[4 * k + j]);
                        dots[v] += (words)dot * (sc & 15);
                        offsets[v] += x[v]->sum[k] * (sc >> 4);
                    }
                }
            }
            floats scale = __builtin_convertvector(d, floats), bias = __builtin_convertvector(m, floats);
            for (int v = 0; v < n; ++v)
                result[v] += (__builtin_convertvector(dots[v], floats) * scale +
                              __builtin_convertvector(offsets[v], floats) * bias) *
                             x[v]->scale[b];
        }
        for (int v = 0; v < n; ++v)
            memcpy(y + v * pitch + r, &result[v], 128);
    }
}
typedef struct {
    Group *jobs;
    int order[EXPERT_MAX_EDGES], count, next, consumer, error, continuous;
    unsigned char *vtcm;
    worker_synctoken_t *barrier;
} GroupQueue;

static inline Group *claim_group(GroupQueue *queue) {
    int i = __atomic_fetch_add(&queue->next, 1, __ATOMIC_RELAXED);
    return i < queue->count ? &queue->jobs[queue->order[i]] : NULL;
}

// Keep one transfer live across projection boundaries. Claim another expert
// only at the last down stripe to preserve dynamic work balancing.
typedef struct {
    hexagon_udma_descriptor_type0_t transfer __attribute__((aligned(128)));
    GroupQueue *queue;
    Group *next;
    unsigned char *banks;
    int pending;
} PanelPipe;

static int stream_matrix(const unsigned char *matrix, const Input *const *x, float *const *y,
                         int n, int cols, int panel_flags, PanelPipe *pipe, int last) {
    unsigned char *banks = pipe->banks;
    int height = (STRIPE / PANEL_BYTES) * 32 / (cols / 256);
    if (!pipe->pending) stage_stripe(&pipe->transfer, matrix, banks);
    pipe->pending = 0;
    for (int i = 0; i < PANEL_MATRIX / STRIPE; ++i) {
        unsigned status = Q6_R_dmwait();
        __asm__ volatile("" ::: "memory");
        if ((status & 3u) != HEXAGON_UDMA_DM0_STATUS_IDLE || !pipe->transfer.dstate) return 5;
        unsigned char *ready = banks + (i & 1) * STRIPE;
        if (i + 1 < PANEL_MATRIX / STRIPE)
            stage_stripe(&pipe->transfer, matrix + (i + 1) * STRIPE, banks + ((i + 1) & 1) * STRIPE);
        else if (pipe->queue->continuous) {
            const unsigned char *next = matrix + PANEL_MATRIX;
            if (last) {
                pipe->next = claim_group(pipe->queue);
                next = pipe->next ? pipe->next->weight : NULL;
            }
            if (next) {
                stage_stripe(&pipe->transfer, next, banks);
                pipe->pending = 1;
            }
        }
        float *dst[8];
        for (int lane = 0; lane < n; ++lane) dst[lane] = y[lane] + i * height;
        panel_group(ready, x, dst, n, cols, height, panel_flags);
    }
    return 0;
}

static int compute_group(Group *g, PanelPipe *pipe) {
    const unsigned char *w = g->weight;
    if (g->panels) {
        const Input *middle[8];
        float *gate[8], *up[8], *down[8];
        for (int i = 0; i < g->rows; ++i) {
            gate[i] = g->gate[i];
            up[i] = g->up[i];
            down[i] = g->down[i];
            middle[i] = &g->middle[i];
        }
        if (pipe) {
            if (stream_matrix(w, g->input, gate, g->rows, HIDDEN, g->panel_flags, pipe, 0) ||
                stream_matrix(w + PANEL_MATRIX, g->input, up, g->rows, HIDDEN, g->panel_flags, pipe, 0)) return 5;
        } else {
            panel_group(w, g->input, gate, g->rows, HIDDEN, WIDTH, g->panel_flags);
            panel_group(w + PANEL_MATRIX, g->input, up, g->rows, HIDDEN, WIDTH, g->panel_flags);
        }
        for (int i = 0; i < g->rows; ++i) {
            apply_gate(g->gate[i], g->up[i], g->silu_tail);
            quantize(&g->middle[i], g->gate[i], WIDTH);
        }
        if (pipe) return stream_matrix(w + 2 * PANEL_MATRIX, middle, down, g->rows, WIDTH, g->panel_flags, pipe, 1);
        panel_group(w + 2 * PANEL_MATRIX, middle, down, g->rows, WIDTH, HIDDEN, g->panel_flags);
        return 0;
    }
    group_project(w, g->input, &g->gate[0][0], WIDTH, g->rows, HIDDEN, WIDTH);
    group_project(w + MATRIX_BYTES, g->input, &g->up[0][0], WIDTH, g->rows, HIDDEN, WIDTH);
    const Input *mid[8];
    for (int i = 0; i < g->rows; ++i) {
        apply_gate(g->gate[i], g->up[i], g->silu_tail);
        quantize(&g->middle[i], g->gate[i], WIDTH);
        mid[i] = &g->middle[i];
    }
    group_project(w + 2 * MATRIX_BYTES, mid, &g->down[0][0], HIDDEN, g->rows, WIDTH, HIDDEN);
    return 0;
}
typedef struct {
    Group *group;
    worker_synctoken_t *barrier;
} GroupTask;
static void group_forward(void *ptr) {
    GroupTask *task = ptr;
    compute_group(task->group, NULL);
    worker_pool_synctoken_jobdone(task->barrier);
}
static void drain_groups(void *ptr) {
    GroupQueue *queue = ptr;
    unsigned char *banks = queue->vtcm;
    if (banks) banks += 2 * STRIPE * __atomic_fetch_add(&queue->consumer, 1, __ATOMIC_RELAXED);
    PanelPipe pipe = {.queue = queue, .banks = banks};
    for (Group *g = claim_group(queue); g;) {
        if (compute_group(g, banks ? &pipe : NULL)) {
            __atomic_store_n(&queue->error, 5, __ATOMIC_RELAXED);
            break;
        }
        g = banks && queue->continuous ? pipe.next : claim_group(queue);
    }
    worker_pool_synctoken_jobdone(queue->barrier);
}
typedef struct {
    const float *const *down;
    const float *prob;
    float *out;
    worker_synctoken_t *barrier;
} MergeRow;

// qf32 vector intermediates can change the winning token. Keep the same
// scalar accumulation as the serial path, parallelizing only across rows.
static void merge_row(void *ptr) {
    MergeRow *task = ptr;
    memset(task->out, 0, HIDDEN * sizeof(float));
    for (int k = 0; k < TOP; ++k) {
        const float *down = task->down[k];
        for (int j = 0; j < HIDDEN; ++j)
            task->out[j] += task->prob[k] * down[j];
    }
    worker_pool_synctoken_jobdone(task->barrier);
}

static int run_groups_edges(Session *s, const unsigned char *const *weights, int panels, const int *route,
                            int edges, int rows, const int *ordinal, const float *prob,
                            const float *input, float *output, int ny, int phase, int offset) {
    unsigned long long start = HAP_perf_get_time_us();
    int keys[EXPERT_MAX_EDGES], group_for[EXPERT_MAX_EDGES], lane[EXPERT_MAX_EDGES];
    int group_by_key[FD_BLOCK_SLOTS];
    int counts[EXPERT_MAX_EDGES] = {0}, ng = 0;
    const int indexed = panels && edges > 8 * TOP;
    if (indexed) memset(group_by_key, -1, sizeof group_by_key);
    s->pending_edges = 0;
    if (edges < 1 || edges > EXPERT_MAX_EDGES || rows < 1 || rows > EXPERT_MAX_ROWS ||
        ny != rows * HIDDEN || offset < 0 || offset > EXPERT_MAX_EDGES - edges)
        return 22;
    if (!s->groups)
        s->groups = memalign(128, sizeof(GroupWorkspace));
    if (!s->groups)
        return 12;
    GroupWorkspace *w = s->groups;
    if (phase != 2)
        memset(w->slot_for, -1, sizeof(w->slot_for));
    // Phase 3 has holes owned by the GPU. Never merge stale down vectors.
    if (phase == 3) {
        static const float zero[HIDDEN] = {0};
        for (int i = 0; i < rows * TOP; ++i) w->ordered[i] = zero;
    }
    for (int i = 0; i < edges; ++i) {
        int key = route[i];
        if (indexed && (unsigned)key >= FD_BLOCK_SLOTS)
            return 22;
        int pos = ordinal ? ordinal[i] : i;
        if ((unsigned)pos >= (unsigned)(rows * TOP) || w->slot_for[pos] != -1)
            return 22;
        for (int j = (pos / TOP) * TOP; j < (pos / TOP + 1) * TOP; ++j)
            if (w->slot_for[j] == key)
                return 22;
        w->slot_for[pos] = key;
        // Direct slot lookup avoids rescanning every existing group on each
        // routed edge. Split a slot into a fresh job after its eight HVX lanes.
        int g = 0;
        if (indexed) {
            g = group_by_key[key];
            if (g < 0 || counts[g] == 8) {
                g = ng++;
                keys[g] = key;
                group_by_key[key] = g;
            }
        } else {
            // qstream_block validates global packed slots up to 4095.
            while (g < ng && keys[g] != key) ++g;
            if (g == ng) keys[ng++] = key;
        }
        group_for[i] = g;
        lane[i] = counts[g]++;
    }
    if (s->profile_groups)
        for (int g = 0; g < ng; ++g)
            ++s->group_rows[counts[g] - 1];
    Group *jobs = w->jobs;
    Input *inputs = w->inputs;
    worker_synctoken_t barrier;
    if (phase != 2)
        for (int row = 0; row < rows; ++row)
            quantize(&inputs[row], input + row * HIDDEN, HIDDEN);
    for (int i = 0; i < edges; ++i)
        jobs[group_for[i]].input[lane[i]] = &inputs[(ordinal ? ordinal[i] : i) / TOP];
    int first = offset;
    for (int g = 0; g < ng; ++g) {
        jobs[g].middle = s->groups->middle + first;
        jobs[g].gate = s->groups->gate + first;
        jobs[g].up = s->groups->up + first;
        jobs[g].down = s->groups->down + first;
        first += counts[g];
        jobs[g].rows = counts[g];
        jobs[g].panels = panels;
        jobs[g].panel_flags = s->panel_flags;
        jobs[g].weight = weights[keys[g]];
        jobs[g].silu_tail = s->silu_tail;
    }
    unsigned long long submitted = s->profile_groups ? HAP_perf_get_time_us() : 0;
    if (s->queue_groups) {
        GroupQueue queue = {.vtcm = panels ? s->vtcm : NULL, .jobs = jobs, .count = ng,
                            .continuous = s->stream_groups, .barrier = &barrier};
        int order = 0;
        for (int n = rows < 8 ? rows : 8; n > 0; --n)
            for (int g = 0; g < ng; ++g)
                if (counts[g] == n)
                    queue.order[order++] = g;
        int workers = num_hvx128_contexts ? num_hvx128_contexts : 1;
        if (workers > (int)num_workers)
            workers = num_workers;
        if (queue.vtcm && workers > DMA_WORKERS) workers = DMA_WORKERS;
        if (workers > ng)
            workers = ng;
        worker_pool_synctoken_init(&barrier, workers);
        for (int i = 0; i < workers; ++i)
            if (worker_pool_submit(s->pool, (worker_pool_job_t){drain_groups, &queue}))
                drain_groups(&queue);
        worker_pool_synctoken_wait(&barrier);
        if (__atomic_load_n(&queue.error, __ATOMIC_RELAXED)) return 5;
    } else {
        GroupTask tasks[EXPERT_MAX_EDGES];
        worker_pool_synctoken_init(&barrier, ng);
        for (int g = 0; g < ng; ++g) {
            tasks[g] = (GroupTask){&jobs[g], &barrier};
            if (worker_pool_submit(s->pool, (worker_pool_job_t){group_forward, &tasks[g]}))
                group_forward(&tasks[g]);
        }
        worker_pool_synctoken_wait(&barrier);
    }
    unsigned long long computed = s->profile_groups ? HAP_perf_get_time_us() : 0;
    // Keep the first partition in the same workspace. Reduce exactly once,
    // in router rank order, independently of cache residency and scheduling.
    for (int i = 0; i < edges; ++i)
        w->ordered[ordinal ? ordinal[i] : i] = jobs[group_for[i]].down[lane[i]];
    if (phase == 1) {
        s->pending_edges = edges;
        s->pending_rows = rows;
    } else if (s->parallel_merge && rows > 1) {
        MergeRow tasks[EXPERT_MAX_ROWS];
        worker_pool_synctoken_init(&barrier, rows);
        for (int r = 0; r < rows; ++r) {
            tasks[r] = (MergeRow){w->ordered + r * TOP, prob + r * TOP, output + r * HIDDEN, &barrier};
            if (r == rows - 1 || worker_pool_submit(s->pool, (worker_pool_job_t){merge_row, &tasks[r]}))
                merge_row(&tasks[r]);
        }
        worker_pool_synctoken_wait(&barrier);
    } else {
        memset(output, 0, ny * sizeof(float));
        for (int i = 0; i < rows * TOP; ++i) {
            float *row = output + (i / TOP) * HIDDEN;
            const float *down = w->ordered[i];
            for (int j = 0; j < HIDDEN; ++j)
                row[j] += prob[i] * down[j];
        }
    }
    unsigned long long end = HAP_perf_get_time_us();
    s->math_us += end - start;
    if (s->profile_groups) {
        s->group_setup_us += submitted - start;
        s->group_work_us += computed - submitted;
        s->group_merge_us += end - computed;
    }
    ++s->calls;
    return 0;
}

static int run_groups(Session *s, const unsigned char *const *weights, int panels, const int *route, int edges,
                      const float *prob, const float *input, float *output, int ny) {
    if (edges < TOP || edges > EXPERT_MAX_EDGES || edges % TOP)
        return 22;
    return run_groups_edges(s, weights, panels, route, edges, edges / TOP, NULL,
                            prob, input, output, ny, 0, 0);
}
/* One RPC admits the union of routed experts and evaluates a verification
   block. The host pins every slot referenced by the entire block. */
int qstream_block(remote_handle64 h, const unsigned char *updates, int size, const int *dest, int count,
                  const int *route, int edges, const float *prob, int np, const float *input, int nx,
                  float *output, int ny) {
    Session *s = (Session *)(uintptr_t)h;
    if (edges < TOP || edges > 8 * TOP || edges % TOP ||
        np != edges || nx != edges / TOP * HIDDEN || ny != nx ||
        count < 0 || count > edges || size != count * EXPERT_BYTES)
        return 22;
    unsigned long long begin = HAP_perf_get_time_us();
    for (int i = 0; i < count; ++i) {
        int slot = dest[i];
        if ((unsigned)slot >= 4096)
            return 22;
        if (!s->packed[slot])
            s->packed[slot] = memalign(128, EXPERT_BYTES);
        if (!s->packed[slot])
            return 12;
        memcpy(s->packed[slot], updates + i * EXPERT_BYTES, EXPERT_BYTES);
    }
    for (int i = 0; i < edges; ++i)
        if ((unsigned)route[i] >= 4096 || !s->packed[route[i]])
            return 22;
    unsigned long long loaded = HAP_perf_get_time_us();
    s->weight_us += loaded - begin;
    return run_groups(s, (const unsigned char *const *)s->packed, 0, route, edges, prob, input, output, ny);
}

int qstream_mapped_block(remote_handle64 h, const unsigned char *slab, int bytes, int stride, const int *route,
                         int edges, const float *prob, int np, const float *input, int nx, float *output,
                         int ny) {
    if ((stride != EXPERT_BYTES && stride != PANEL_EXPERT) || bytes < TOP * stride || bytes > FD_BLOCK_SLOTS * stride ||
        bytes % stride || edges < TOP || edges > EXPERT_MAX_EDGES || edges % TOP || np != edges ||
        nx != edges / TOP * HIDDEN || ny != nx)
        return 22;
    const unsigned char *weights[FD_BLOCK_SLOTS];
    Session *s = (Session *)(uintptr_t)h;
    int local[64], pos[64], n = 0;
    const int split = (s->panel_flags & PANEL_GPU_SPLIT) && stride == PANEL_EXPERT;
    if (edges > TOP*8 && (split || stride != PANEL_EXPERT)) return 22;
    for (int i = 0; i < edges; ++i) {
        if (split && route[i] == -1) continue;
        if ((unsigned)route[i] >= bytes / stride)
            return 22;
        weights[route[i]] = slab + (size_t)route[i] * stride;
        if (split) { local[n] = route[i]; pos[n++] = i; }
    }
    if (split && n < edges)
        return run_groups_edges(s, weights, 1, local, n, edges / TOP, pos, prob, input, output, ny, 3, 0);
    if (edges > TOP*8 && (s->panel_flags & PANEL_SERIAL_PAIR)) {
        const int cut = TOP*8, elements = HIDDEN*8;
        int rc = run_groups(s, weights, 1, route, cut, prob, input, output, elements);
        if (rc) return rc;
        return run_groups(s, weights, 1, route+cut, edges-cut, prob+cut,
                          input+elements, output+elements, ny-elements);
    }
    return run_groups((Session *)(uintptr_t)h, weights, stride == PANEL_EXPERT, route, edges, prob, input,
                      output, ny);
}

int qstream_mapped_partial(remote_handle64 h, const unsigned char *slab, int bytes, int stride,
                           const int *route, int edges, const int *ordinal, int npos,
                           const float *prob, int np, int rows, int phase,
                           const float *input, int nx, float *output, int ny) {
    Session *s = (Session *)(uintptr_t)h;
    int offset = phase == 2 ? s->pending_edges : 0;
    s->pending_edges = 0; // Consume even malformed continuations.
    if ((stride != EXPERT_BYTES && stride != PANEL_EXPERT) || bytes < TOP * stride ||
        bytes > FD_BLOCK_SLOTS * stride || bytes % stride || rows < 1 || rows > 8 || edges < 1 ||
        edges >= rows * TOP || npos != edges || (phase != 1 && phase != 2) ||
        (phase == 1 && (nx != rows * HIDDEN || np || ny)) ||
        (phase == 2 && (!offset || offset + edges != rows * TOP || s->pending_rows != rows ||
                        s->pending_stride != stride || nx || np != rows * TOP || ny != rows * HIDDEN)))
        return 22;
    s->pending_stride = stride;
    const unsigned char *weights[FD_BLOCK_SLOTS];
    for (int i = 0; i < edges; ++i) {
        if ((unsigned)route[i] >= (unsigned)(bytes / stride))
            return 22;
        weights[route[i]] = slab + (size_t)route[i] * stride;
    }
    return run_groups_edges(s, weights, stride == PANEL_EXPERT, route, edges, rows,
                            ordinal, prob, input, output, rows * HIDDEN, phase, offset);
}

// The host writes an uncached DMA buffer. Synchronize only slots replaced
// since the previous call. Slots never share a cache line.
static int fd_execute(remote_handle64 h, int fd, int bytes, int stride, const int *dirty, int count,
                     const int *route, int edges, const float *prob, int np, const float *input, int nx,
                     float *output, int ny, const int *ordinal, int npos, int rows, int phase,
                     int index, int tiles) {
    if (fd < 0 || (stride != EXPERT_BYTES && stride != PANEL_EXPERT) || bytes < TOP * stride ||
        bytes > FD_BLOCK_SLOTS * stride || bytes % stride || count < 0 || count > EXPERT_MAX_EDGES)
        return 22;
    for (int i = 0; i < count; ++i)
        if ((unsigned)dirty[i] >= bytes / stride)
            return 22;
    Session *s = (Session *)(uintptr_t)h;
    unsigned long long start = s->profile_groups ? HAP_perf_get_time_us() : 0;
    const int resume = (phase == 2 && s->reuse_fd) || index > 0;
    if (resume && (!s->pending_slab || fd != s->pending_fd || bytes != s->pending_bytes ||
                   stride != s->pending_stride || (index > 0) != (s->next_tile > 0))) return 22;
    if (s->pending_slab && !resume) return 22;
    void *slab = resume ? s->pending_slab : HAP_mmap(NULL, bytes, HAP_PROT_READ, 0, fd, 0);
    if (resume) {
        if (tiles) ++s->tile_reuse_count;
        else ++s->reuse_count;
    }
    unsigned long long mapped = s->profile_groups ? HAP_perf_get_time_us() : 0;
    if (!slab || slab == (void *)-1)
        return 12;
    int rc = 0;
    for (int i = 0; i < count && !rc; ++i) {
        qurt_addr_t addr = (qurt_addr_t)((unsigned char *)slab + (size_t)dirty[i] * stride);
        rc = qurt_mem_cache_clean(addr, stride, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
    if (s->profile_groups) {
        s->fd_map_us += mapped - start;
        s->fd_invalidate_us += HAP_perf_get_time_us() - mapped;
    }
    if (!rc && phase)
        rc = qstream_mapped_partial(h, slab, bytes, stride, route, edges, ordinal, npos,
                                    prob, np, rows, phase, input, nx, output, ny);
    else if (!rc)
        rc = qstream_mapped_block(h, slab, bytes, stride, route, edges, prob, np, input, nx, output, ny);
    unsigned long long done = s->profile_groups ? HAP_perf_get_time_us() : 0;
    if (!rc && ((s->reuse_fd && phase == 1) || index + 1 < tiles)) {
        s->pending_slab = slab;
        s->pending_bytes = bytes;
        s->pending_fd = fd;
        s->pending_stride = stride;
        s->tiles = tiles;
        s->next_tile = tiles ? index + 1 : 0;
        return 0;
    }
    int released = resume ? drop_mapping(s) : HAP_munmap(slab, bytes);
    if (s->profile_groups)
        s->fd_release_us += HAP_perf_get_time_us() - done;
    return rc ? rc : released;
}

int qstream_fd_block(remote_handle64 h, int fd, int bytes, int stride, const int *dirty, int count,
                     const int *route, int edges, const float *prob, int np, const float *input, int nx,
                     float *output, int ny) {
    return fd_execute(h, fd, bytes, stride, dirty, count, route, edges, prob, np, input, nx,
                      output, ny, NULL, 0, 0, 0, 0, 0);
}

int qstream_fd_tile(remote_handle64 h, int index, int tiles, int fd, int bytes, int stride,
                    const int *dirty, int count, const int *route, int edges, const float *prob, int np,
                    const float *input, int nx, float *output, int ny) {
    Session *s = (Session *)(uintptr_t)h;
    int rc = 22;
    if (s->reuse_fd && !s->pending_edges && tiles >= 2 && index >= 0 && index < tiles &&
        index == s->next_tile && (!index || tiles == s->tiles)) {
        rc = fd_execute(h, fd, bytes, stride, dirty, count, route, edges, prob, np,
                        input, nx, output, ny, NULL, 0, 0, 0, index, tiles);
    }
    if (rc) {
        s->pending_edges = 0;
        drop_mapping(s);
    }
    return rc;
}

// The first pass reads pinned hits only. ARM can write disjoint replacement
// slots concurrently. Invalidate only those slots before the continuation.
int qstream_fd_partial(remote_handle64 h, int fd, int bytes, int stride, const int *dirty, int count,
                       const int *route, int edges, const int *ordinal, int npos,
                       const float *prob, int np, int rows, int phase, const float *input, int nx,
                       float *output, int ny) {
    Session *s = (Session *)(uintptr_t)h;
    if ((phase != 1 && phase != 2) || (phase == 1 && count) ||
        (phase == 2 && (count < 1 || count > edges || !s->pending_edges ||
                        fd != s->pending_fd || bytes != s->pending_bytes))) {
        s->pending_edges = 0;
        drop_mapping(s);
        return 22;
    }
    int rc = fd_execute(h, fd, bytes, stride, dirty, count, route, edges, prob, np,
                        input, nx, output, ny, ordinal, npos, rows, phase, 0, 0);
    if (rc || phase == 2) {
        s->pending_edges = 0;
        if (rc) drop_mapping(s);
    }
    else {
        s->pending_fd = fd;
        s->pending_bytes = bytes;
    }
    return rc;
}

typedef struct {
    int part, parts, k, n, rows;
    const HVX_Vector *weights;
    const unsigned char *x;
    const float *scales;
    float *out;
    worker_synctoken_t *barrier;
} DenseJob;
static void dense_rows(void *arg) {
    DenseJob *j = arg;
    int blocks = j->k / 32;
    HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    for (int t = j->part * (j->n / 32) / j->parts; t < (j->part + 1) * (j->n / 32) / j->parts; ++t) {
        floats sums[8] = {0};
        const HVX_Vector *w = j->weights + t * blocks * 5;
        for (int b = 0; b < blocks; ++b, w += 5) {
            HVX_Vector lo[4], hi[4];
            for (int line = 0; line < 4; ++line) {
                lo[line] = Q6_V_vand_VV(w[line], mask);
                hi[line] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[line], 4), mask);
            }
            for (int r = 0; r < j->rows; ++r) {
                const int *x = (const int *)(j->x + (r * blocks + b) * 32);
                HVX_Vector dot = Q6_V_vzero();
                for (int line = 0; line < 4; ++line) {
                    dot = Q6_Vw_vrmpyacc_VwVubRb(dot, lo[line], x[line]);
                    dot = Q6_Vw_vrmpyacc_VwVubRb(dot, hi[line], x[4 + line]);
                }
                // The host appends the signed Q8 sum correction per block.
                int correction;
                memcpy(&correction, j->x + j->rows * j->k + 4 * (r * blocks + b), 4);
                sums[r] += __builtin_convertvector((words)dot - correction, floats) *
                           ((floats)w[4] * j->scales[r * blocks + b]);
            }
        }
        for (int r = 0; r < j->rows; ++r)
            memcpy(j->out + r * j->n + t * 32, &sums[r], 128);
    }
    worker_pool_synctoken_jobdone(j->barrier);
}
int qstream_dense_q4(remote_handle64 h, int fd, int k, int n, int rows, const unsigned char *x, int nx,
                     const float *scales, int ns, float *out, int ny) {
    if (k != 2048 || (n != 8192 && n != 4096) || rows < 1 || rows > 8 || ns != rows * k / 32 ||
        nx != rows * k + 4 * ns || ny != rows * n || fd < 0)
        return 22;
    int bytes = k / 32 * (n / 32) * 640;
    void *w = HAP_mmap(NULL, bytes, HAP_PROT_READ, 0, fd, 0);
    if (!w || w == (void *)-1)
        return 12;
    Session *s = (Session *)(uintptr_t)h;
    DenseJob jobs[8];
    worker_synctoken_t barrier;
    worker_pool_synctoken_init(&barrier, 8);
    for (int i = 0; i < 8; ++i) {
        jobs[i] = (DenseJob){i, 8, k, n, rows, w, x, scales, out, &barrier};
        if (worker_pool_submit(s->pool, (worker_pool_job_t){dense_rows, &jobs[i]}))
            dense_rows(&jobs[i]);
    }
    worker_pool_synctoken_wait(&barrier);
    return HAP_munmap(w, bytes);
}

int qstream_stats(remote_handle64 h, int *power, int np, long long *timing, int nt) {
    Session *s = (Session *)(uintptr_t)h;
    if (np != 4 || (nt != 3 && nt != 6 && nt != 8))
        return 22;
    memcpy(power, s->power, sizeof s->power);
    timing[0] = s->calls;
    timing[1] = s->weight_us;
    timing[2] = s->math_us;
    if (nt == 8) {
        timing[6] = s->tile_reuse_count;
        timing[7] = s->pending_slab != NULL;
    }
    if (nt >= 6) {
        timing[3] = s->fd_map_us;
        timing[4] = s->fd_invalidate_us;
        timing[5] = s->fd_release_us;
    }
    return 0;
}
int qstream_panel_options(remote_handle64 h, int panel_flags, int parallel_merge) {
    Session *s = (Session *)(uintptr_t)h;
    s->panel_flags = panel_flags;
    s->parallel_merge = parallel_merge;
    return 0;
}
int qstream_expert_options(remote_handle64 h, int queue, int profile) {
    Session *s = (Session *)(uintptr_t)h;
    s->queue_groups = queue;
    s->profile_groups = profile;
    return 0;
}
int qstream_expert_detail(remote_handle64 h, long long *timings, int nt) {
    Session *s = (Session *)(uintptr_t)h;
    if (nt != 3 && nt != 11)
        return 22;
    timings[0] = s->group_setup_us;
    timings[1] = s->group_work_us;
    timings[2] = s->group_merge_us;
    for (int i = 3; i < nt; ++i) timings[i] = s->group_rows[i - 3];
    return 0;
}

// The host never reuses an activation or touches a consumed slab until the
// reply arrives. qstream_fd_block owns the mapping for this request only.
static void process_channel(dspqueue_t q, AEEResult error, void *opaque) {
    if (error) return;
    Session *s = opaque;
    for (;;) {
        struct dspqueue_buffer io[2];
        BlockRequest req = {0};
        uint32_t flags, count, length;
        if (dspqueue_read_noblock(q, &flags, 2, &count, io, sizeof req, &length, (uint8_t *)&req)) return;
        uint64_t start = HAP_perf_get_time_us();
        BlockReply reply = {req.seq, 22, 0};
        if (length == sizeof req && req.seq == s->channel_seq + 1 && count == 2 &&
            req.edges >= TOP && req.edges <= TOP*8 && !(req.edges % TOP) &&
            req.dirty_count >= 0 && req.dirty_count <= req.edges &&
            io[0].ptr && io[1].ptr && io[0].fd != io[1].fd && !io[0].offset && !io[1].offset &&
            io[0].size == req.edges / TOP * HIDDEN * sizeof(float) && io[0].size == io[1].size) {
            s->channel_seq = req.seq;
            int n = req.edges / TOP * HIDDEN;
            reply.status = qstream_fd_block((uintptr_t)s, req.slab_fd, req.bytes, req.stride,
                req.dirty, req.dirty_count, req.route, req.edges, req.probability, req.edges,
                io[0].ptr, n, io[1].ptr, n);
        }
        if (!reply.status) io[1].flags = BLOCK_COHERENT;
        reply.service_us = HAP_perf_get_time_us() - start;
        if (dspqueue_write(q, 0, reply.status ? 0 : 1, reply.status ? NULL : io + 1,
                           sizeof reply, (const uint8_t *)&reply, 100000)) return;
    }
}
int qstream_attach_queue(remote_handle64 h, int64 id) {
    Session *s = (Session *)(uintptr_t)h;
    if (s->channel || !dspqueue_import || !dspqueue_read_noblock || !dspqueue_write || !dspqueue_close) return 22;
    s->channel_seq = 0;
    return dspqueue_import(id, process_channel, NULL, s, &s->channel);
}
int qstream_detach_queue(remote_handle64 h) {
    Session *s = (Session *)(uintptr_t)h;
    if (!s->channel) return 0;
    int rc = dspqueue_close(s->channel);
    if (!rc) s->channel = NULL;
    return rc;
}
