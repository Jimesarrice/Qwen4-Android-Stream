#include "qstream.h"
#include "shape.h"
#include "queue-wire.h"
#pragma weak dspqueue_import
#pragma weak dspqueue_read_noblock
#include "hmx-memory.h"
#include "worker_pool.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "qurt.h"
#include "qurt_hvx.h"
#include "platform-policy.h"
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
#if __HEXAGON_ARCH__ >= 81
#include "silu-hvx.h"
#endif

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
/* Each DMA stripe is shared by up to 16 inputs. The HVX panel kernel
   still consumes at most four at once. Compact weights keep 8-row jobs. */
typedef struct {
    const Input *input[PANEL_MAX_GROUP];
    Input *middle;
    float (*gate)[WIDTH], (*up)[WIDTH], (*down)[HIDDEN];
    const unsigned char *weight;
    const float *silu_tail;
    int rows, panels, panel_flags;
} Group;
// One row per routed edge. All group workers finish before the session's
// single expert dispatcher starts its next layer.
typedef struct {
    Group *group;
    worker_synctoken_t *barrier;
} GroupTask;
typedef struct {
    const float *const *down;
    const float *prob;
    float *out;
    worker_synctoken_t *barrier;
} MergeRow;
typedef struct {
    int capacity;
    Input *middle, *inputs;
    float (*gate)[WIDTH], (*up)[WIDTH], (*down)[HIDDEN];
    int keys[EXPERT_MAX_EDGES], group_for[EXPERT_MAX_EDGES], lane[EXPERT_MAX_EDGES];
    int counts[EXPERT_MAX_EDGES], order[EXPERT_MAX_EDGES];
    GroupTask tasks[EXPERT_MAX_EDGES];
    MergeRow merges[EXPERT_MAX_ROWS];
    const float *ordered[EXPERT_MAX_EDGES];
    int slot_for[EXPERT_MAX_EDGES];
    int freq[FD_BLOCK_SLOTS], cursor[FD_BLOCK_SLOTS], positions[EXPERT_MAX_EDGES];
    float *dest[EXPERT_MAX_EDGES];
    Group jobs[EXPERT_MAX_EDGES];
    unsigned char arena[] __attribute__((aligned(128)));
} GroupWorkspace;

// Grow only at the start of a full request. Phase 2 must retain all vectors
// and rank pointers from phase 1. Keep large arrays off the FastRPC stack.
static GroupWorkspace *workspace_for(int rows) {
    int capacity = 8;
    while (capacity < rows) capacity *= 2;
    const int edges = capacity * TOP;
    const size_t bytes = (capacity + edges) * sizeof(Input) +
                         edges * (2 * WIDTH + HIDDEN) * sizeof(float);
    GroupWorkspace *w = memalign(128, sizeof(*w) + bytes);
    if (!w) return NULL;
    w->capacity = capacity;
    w->inputs = (Input *)w->arena;
    w->middle = w->inputs + capacity;
    w->gate = (float (*)[WIDTH])(w->middle + edges);
    w->up = w->gate + edges;
    w->down = (float (*)[HIDDEN])(w->up + edges);
    return w;
}
typedef struct {
    float gate[8][WIDTH], up[8][WIDTH], down[8][HIDDEN];
    Input in_q[8], mid_q[8];
} ColdScratch;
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
    // Static non-evicting pin cache of HAP_mmap'd expert slabs (bounded by total VA bytes)
    // to eliminate repeated HAP_mmap/HAP_munmap overhead on the pinned subset of 40 layers.
    struct {
        int fd;
        int bytes;
        void *slab;
        unsigned long long lru;
    } fd_cache[24];
    unsigned long long fd_cache_tick;
    unsigned long long fd_cache_bytes;
    int fd_cache_enabled;
    Job *single_jobs;
    unsigned long long group_rows[PANEL_MAX_GROUP];
    unsigned long long team_rows;
    unsigned long long q2[Q2_STATS];
    int queue_groups, profile_groups, panel_flags, parallel_merge, stream_groups;
    unsigned long long group_setup_us, group_work_us, group_merge_us;
    ColdScratch *cold_scratch[8];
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
#if __HEXAGON_ARCH__ >= 81
    // HVX-vectorized Q8_0 activation quantizer matching exact ties-away-from-zero rounding & 16-lane sums!
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector half_v = Q6_V_vsplat_R(0x3f000000); // 0.5f
    const HVX_Vector ones_b = Q6_V_vsplat_R(0x01010101);
    const float inv_127 = 1.f / 127.f;
    for (int b = 0; b < n / 256; ++b) {
        const HVX_UVector *vx = (const HVX_UVector *)(x + b * 256);
        HVX_Vector vmax = Q6_V_vzero();
        for (int i = 0; i < 8; ++i)
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(vx[i], abs_mask));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 64));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 32));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 16));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 8));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 4));
        float mbuf[32] __attribute__((aligned(128)));
        *(HVX_Vector *)mbuf = vmax;
        const float peak = mbuf[0];
    // Peak == 0 case: x is all zeros, step=1.0, packed=0, sum=0
        if (peak == 0.f) {
            q->scale[b] = 1.f;
            memset(q->packed + b * 64, 0, 256);
            memset(q->sum + b * 16, 0, 16 * sizeof(int));
            continue;
        }
        const float step = (float)((double)peak * (1.0 / 127.0));
        q->scale[b] = step;
        // Exact 1.0f / step via float+double NR (zero PLT calls)
        float inv;
        {
            union { float f; uint32_t u; } v = { .f = step };
            v.u = 0x7ef311c3u - v.u;
            float y = v.f;
            y = y * (2.f - step * y);
            y = y * (2.f - step * y);
            double dy = (double)y;
            dy = dy * (2.0 - (double)step * dy);
            inv = (float)dy;
        }
        (void)inv_127;
        const HVX_Vector vinv = Q6_V_vsplat_R(*(const int *)&inv);
        for (int g = 0; g < 2; ++g) {
            HVX_Vector wv[4];
            for (int i = 0; i < 4; ++i) {
                HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(vx[4 * g + i], vinv);
                // Exact round-half-away-from-zero for [-127, 127]:
                // base = trunc(s), frac = s - (float)base,
                // result = base + (frac >= 0.5f) - (frac <= -0.5f)
                HVX_Vector base = Q6_Vw_equals_Vsf(s);
                HVX_Vector frac = Q6_Vsf_vsub_VsfVsf(s, Q6_Vsf_equals_Vw(base));
                HVX_VectorPred ge_half = Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(half_v, frac));
                HVX_VectorPred le_nhalf = Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(frac, Q6_V_vsplat_R(0xbf000000)));
                HVX_Vector one_w = Q6_V_vsplat_R(1);
                HVX_Vector adj = Q6_Vw_vadd_VwVw(base, Q6_V_vmux_QVV(ge_half, one_w, Q6_V_vzero()));
                wv[i] = Q6_Vw_vsub_VwVw(adj, Q6_V_vmux_QVV(le_nhalf, one_w, Q6_V_vzero()));
            }
            HVX_Vector h0 = Q6_Vh_vpacke_VwVw(wv[1], wv[0]);
            HVX_Vector h1 = Q6_Vh_vpacke_VwVw(wv[3], wv[2]);
            HVX_Vector q128 = Q6_Vb_vpacke_VhVh(h1, h0);
            ((HVX_UVector *)(q->packed + b * 64))[g] = q128;
            // Compute 8 group sums of 16 signed bytes each using vrmpy(q128, 1) -> 32 int32s (4 bytes each),
            // then sum adjacent 4 words (16 bytes) via two vdeal+vadd steps -> 8 sums in lanes 0..7!
            HVX_Vector s4 = Q6_Vw_vrmpy_VbVb(q128, ones_b);
            HVX_VectorPair d1 = Q6_W_vdeal_VVR(Q6_V_vzero(), s4, -4);
            HVX_Vector s8 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d1), Q6_V_hi_W(d1));
            HVX_VectorPair d2 = Q6_W_vdeal_VVR(Q6_V_vzero(), s8, -4);
            HVX_Vector s16 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d2), Q6_V_hi_W(d2));
            int32_t sbuf[32] __attribute__((aligned(128)));
            *(HVX_Vector *)sbuf = s16;
            memcpy(q->sum + b * 16 + g * 8, sbuf, 8 * sizeof(int));
        }
    }
#else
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
#endif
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
    HVX_Vector sc_mask = Q6_V_vsplat_R(0x000f000f);
    for (int r = 0; r < rows; r += 32) {
        floats result[4] = {0};
        for (int b = 0; b < cols / 256; ++b, base += PANEL_BYTES) {
            const HVX_Vector *v = (const HVX_Vector *)base;
            words dots[4] = {0}, offsets[4] = {0};
            if (paired == 2) {
                for (int t = 0; t < 4; ++t) {
                    HVX_VectorPair halves = Q6_Wuh_vunpack_Vub(v[16 + t]);
                    HVX_Vector factors[2] = {
                        Q6_Vh_vshuff_Vh(Q6_V_lo_W(halves)),
                        Q6_Vh_vshuff_Vh(Q6_V_hi_W(halves))};
                    for (int pair = 0; pair < 2; ++pair) {
                        const int g = t * 4 + pair * 2, pos = b * 16 + g;
                        HVX_Vector lo[4] = {0}, hi[4] = {0};
                        const HVX_Vector vg0 = v[g], vg1 = v[g + 1];
                        // j = 0: avoid shift by 0
                        {
                            HVX_Vector u = Q6_V_vand_VV(vg0, mask);
                            HVX_Vector w = Q6_V_vand_VV(vg1, mask);
                            for (int k = 0; k < count; ++k) {
                                const int *x = inputs[k]->packed + 4 * pos;
                                lo[k] = Q6_Vw_vrmpy_VubRb(u, x[0]);
                                hi[k] = Q6_Vw_vrmpy_VubRb(w, x[4]);
                            }
                        }
                        #pragma clang loop unroll(full)
                        for (int j = 1; j < 4; ++j) {
                            HVX_Vector u = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 2 * j), mask);
                            HVX_Vector w = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 2 * j), mask);
                            for (int k = 0; k < count; ++k) {
                                const int *x = inputs[k]->packed + 4 * pos;
                                lo[k] = Q6_Vw_vrmpyacc_VwVubRb(lo[k], u, x[j]);
                                hi[k] = Q6_Vw_vrmpyacc_VwVubRb(hi[k], w, x[j + 4]);
                            }
                        }
                        HVX_Vector sc = Q6_V_vand_VV(factors[pair], sc_mask);
                        HVX_Vector mn = Q6_Vuh_vlsr_VuhR(factors[pair], 4);
                        for (int k = 0; k < count; ++k) {
                            const int *sum = inputs[k]->sum + pos;
                            unsigned sums = (uint16_t)sum[0] | ((uint32_t)sum[1] << 16);
                            HVX_Vector dot = Q6_Vh_vshuffe_VhVh(hi[k], lo[k]);
                            dots[k] = Q6_Vw_vdmpyacc_VwVhVh_sat(dots[k], dot, sc);
                            offsets[k] = Q6_Vw_vdmpyacc_VwVhRh_sat(offsets[k], mn, sums);
                        }
                    }
                }
            } else {
                for (int t = 0; t < 4; ++t) {
                    HVX_VectorPair halves = Q6_Wuh_vunpack_Vub(v[16 + t]);
                    HVX_VectorPair a = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(halves));
                    HVX_VectorPair c = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(halves));
                    if (paired) {
                        HVX_Vector factors[2] = {
                            Q6_Vh_vshuffe_VhVh(Q6_V_hi_W(a), Q6_V_lo_W(a)),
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
                            HVX_Vector sc = Q6_V_vand_VV(factors[pair], sc_mask);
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
                        int count, int cols, int rows, int panel_flags, int paired);
// Forward-declare specialized fast single-row and 2-row paired=2 kernels defined below.
// Mark noinline so Clang allocates clean zero-spill HVX frames for r=1 (~60%) and r=2 (~24%)
// instead of dragging them into the 4,340-line spilled panel_group super-frame!
#if __HEXAGON_ARCH__ >= 81
static __attribute__((noinline)) void panel_rows_1_p2(const unsigned char * restrict base, const Input * restrict inp,
                            float * restrict out, int cols, int rows);
static __attribute__((noinline)) void panel_rows_2_p2(const unsigned char * restrict base, const Input * const * restrict inps,
                            float * const * restrict outs, int cols, int rows);
static __attribute__((noinline)) void panel_rows_4_p2(const unsigned char * restrict base, const Input * const * restrict inps,
                            float * const * restrict outs, int cols, int rows) {
    panel_rows(base, inps, outs, 4, cols, rows, 2);
}
#endif
static inline __attribute__((always_inline)) void panel_dispatch(const unsigned char *base, const Input *const *inputs, float *const *outputs,
                        int count, int cols, int rows, int panel_flags, int paired) {
    int i = 0;
    for (; i + 4 <= count; i += 4) {
#if __HEXAGON_ARCH__ >= 81
        if (paired == 2)
            panel_rows_4_p2(base, inputs + i, outputs + i, cols, rows);
        else
#endif
            panel_rows(base, inputs + i, outputs + i, 4, cols, rows, paired);
    }
    // A residual of three normally needs two complete panel scans (2 + 1).
    // Keep three accumulators live and unpack each Q2 tile only once.
    if ((panel_flags & PANEL_TRIPLES) && count - i == 3) {
        panel_rows(base, inputs + i, outputs + i, 3, cols, rows, paired);
        return;
    }
    if (i + 2 <= count) {
#if __HEXAGON_ARCH__ >= 81
        if (paired == 2)
            panel_rows_2_p2(base, inputs + i, outputs + i, cols, rows);
        else
#endif
            panel_rows(base, inputs + i, outputs + i, 2, cols, rows, paired);
        i += 2;
    }
    if (i < count) {
#if __HEXAGON_ARCH__ >= 81
        if (paired == 2)
            panel_rows_1_p2(base, inputs[i], outputs[i], cols, rows);
        else
#endif
            panel_rows(base, inputs + i, outputs + i, 1, cols, rows, paired);
    }
}
static void panel_group(const unsigned char *base, const Input *const *inputs, float *const *outputs,
                        int count, int cols, int rows, int panel_flags) {
    if ((panel_flags & (PANEL_PAIR_SCALAR | PANEL_PAIRDOT)) == (PANEL_PAIR_SCALAR | PANEL_PAIRDOT))
        panel_dispatch(base, inputs, outputs, count, cols, rows, panel_flags, 2);
    else if (panel_flags & PANEL_PAIRDOT)
        panel_dispatch(base, inputs, outputs, count, cols, rows, panel_flags, 1);
    else
        panel_dispatch(base, inputs, outputs, count, cols, rows, panel_flags, 0);
}
// Two disjoint VTCM banks per queue consumer. Each stripe holds whole
// output rows for both projection shapes, so no partial sums cross stripes.
// Keep STRIPE = 16 * PANEL_BYTES (720 KiB total VTCM across 8 workers) so HmxDense's
// 7 MiB VTCM acquisition (HmxDense + Decode MoE sharing 8 MiB VTCM) never returns rc=16!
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
    *d = (hexagon_udma_descriptor_type0_t){
        .length = STRIPE, .srcbypass = 1, .dstbypass = 1, .src = (void *)src, .dst = dest
    };
    __asm__ volatile("release(%0):at" :: "r"(d) : "memory");
    Q6_dmstart_A(d);
    __asm__ volatile("" ::: "memory");
}
// Specialized fast paired=2 single-row (count==1) Q2_K HVX kernel:
// Accounts for ~60% of all decode MoE groups (r1=28,579). Unrolls 2x across pairs
// and uses explicit HVX FP32 ops without generic count loops or extra spills.
#if __HEXAGON_ARCH__ >= 81
// Specialized fast paired=2 2-row (count==2) Q2_K HVX kernel:
// Accounts for ~24% of all decode MoE groups (r2=11,224). Keeps both rows'
// dots/offsets in HVX registers, unpacks each Q2 panel once, and uses explicit
// HVX FP32 ops without generic loop overhead or stack spills.
static __attribute__((noinline)) void panel_rows_2_p2(
        const unsigned char * restrict base, const Input * const * restrict inps,
        float * const * restrict outs, int cols, int rows) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x03030303);
    const HVX_Vector sc_mask = Q6_V_vsplat_R(0x000f000f);
    const Input * restrict i0 = inps[0], * restrict i1 = inps[1];
    float * restrict o0 = outs[0], * restrict o1 = outs[1];
    const int n_blk = cols / 256;
    for (int r = 0; r < rows; r += 32) {
        HVX_Vector res0 = Q6_V_vzero(), res1 = Q6_V_vzero();
        for (int b = 0; b < n_blk; ++b, base += PANEL_BYTES) {
            const HVX_Vector * restrict v = (const HVX_Vector *)base;
            HVX_Vector d0 = Q6_V_vzero(), f0 = Q6_V_vzero();
            HVX_Vector d1 = Q6_V_vzero(), f1 = Q6_V_vzero();
            const int * restrict xp0 = i0->packed + b * 64;
            const int * restrict xp1 = i1->packed + b * 64;
            const int * restrict xs0 = i0->sum + b * 16;
            const int * restrict xs1 = i1->sum + b * 16;
            #pragma clang loop unroll(full)
            for (int t = 0; t < 4; ++t) {
                HVX_VectorPair halves = Q6_Wuh_vunpack_Vub(v[16 + t]);
                HVX_Vector fac[2] = {
                    Q6_Vh_vshuff_Vh(Q6_V_lo_W(halves)),
                    Q6_Vh_vshuff_Vh(Q6_V_hi_W(halves))};
                #pragma clang loop unroll(full)
                for (int pair = 0; pair < 2; ++pair) {
                    const int g = t * 4 + pair * 2;
                    const HVX_Vector vg0 = v[g], vg1 = v[g + 1];
                    const int *a0 = xp0 + g * 4, *a1 = xp1 + g * 4;
                    const HVX_Vector u0 = Q6_V_vand_VV(vg0, mask);
                    const HVX_Vector w0 = Q6_V_vand_VV(vg1, mask);
                    HVX_Vector lo0 = Q6_Vw_vrmpy_VubRb(u0, a0[0]);
                    HVX_Vector hi0 = Q6_Vw_vrmpy_VubRb(w0, a0[4]);
                    HVX_Vector lo1 = Q6_Vw_vrmpy_VubRb(u0, a1[0]);
                    HVX_Vector hi1 = Q6_Vw_vrmpy_VubRb(w0, a1[4]);
                    const HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 2), mask);
                    const HVX_Vector w1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 2), mask);
                    lo0 = Q6_Vw_vrmpyacc_VwVubRb(lo0, u1, a0[1]);
                    hi0 = Q6_Vw_vrmpyacc_VwVubRb(hi0, w1, a0[5]);
                    lo1 = Q6_Vw_vrmpyacc_VwVubRb(lo1, u1, a1[1]);
                    hi1 = Q6_Vw_vrmpyacc_VwVubRb(hi1, w1, a1[5]);
                    const HVX_Vector u2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 4), mask);
                    const HVX_Vector w2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 4), mask);
                    lo0 = Q6_Vw_vrmpyacc_VwVubRb(lo0, u2, a0[2]);
                    hi0 = Q6_Vw_vrmpyacc_VwVubRb(hi0, w2, a0[6]);
                    lo1 = Q6_Vw_vrmpyacc_VwVubRb(lo1, u2, a1[2]);
                    hi1 = Q6_Vw_vrmpyacc_VwVubRb(hi1, w2, a1[6]);
                    const HVX_Vector u3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 6), mask);
                    const HVX_Vector w3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 6), mask);
                    lo0 = Q6_Vw_vrmpyacc_VwVubRb(lo0, u3, a0[3]);
                    hi0 = Q6_Vw_vrmpyacc_VwVubRb(hi0, w3, a0[7]);
                    lo1 = Q6_Vw_vrmpyacc_VwVubRb(lo1, u3, a1[3]);
                    hi1 = Q6_Vw_vrmpyacc_VwVubRb(hi1, w3, a1[7]);
                    const HVX_Vector sc = Q6_V_vand_VV(fac[pair], sc_mask);
                    const HVX_Vector mn = Q6_Vuh_vlsr_VuhR(fac[pair], 4);
                    const unsigned s0 = (uint16_t)xs0[g] | ((uint32_t)xs0[g + 1] << 16);
                    const unsigned s1 = (uint16_t)xs1[g] | ((uint32_t)xs1[g + 1] << 16);
                    d0 = Q6_Vw_vdmpyacc_VwVhVh_sat(d0, Q6_Vh_vshuffe_VhVh(hi0, lo0), sc);
                    f0 = Q6_Vw_vdmpyacc_VwVhRh_sat(f0, mn, s0);
                    d1 = Q6_Vw_vdmpyacc_VwVhVh_sat(d1, Q6_Vh_vshuffe_VhVh(hi1, lo1), sc);
                    f1 = Q6_Vw_vdmpyacc_VwVhRh_sat(f1, mn, s1);
                }
            }
            floats t0 = (__builtin_convertvector((words)d0, floats) * (floats)v[20] +
                         __builtin_convertvector((words)f0, floats) * (floats)v[21]) *
                        i0->scale[b];
            floats t1 = (__builtin_convertvector((words)d1, floats) * (floats)v[20] +
                         __builtin_convertvector((words)f1, floats) * (floats)v[21]) *
                        i1->scale[b];
            res0 = (HVX_Vector)((floats)res0 + t0);
            res1 = (HVX_Vector)((floats)res1 + t1);
        }
        memcpy(o0 + r, &res0, 128);
        memcpy(o1 + r, &res1, 128);
    }
}

static __attribute__((noinline)) void panel_rows_1_p2(
        const unsigned char * restrict base, const Input * restrict inp,
        float * restrict out, int cols, int rows) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x03030303);
    const HVX_Vector sc_mask = Q6_V_vsplat_R(0x000f000f);
    const int n_blk = cols / 256;
    for (int r = 0; r < rows; r += 32) {
        HVX_Vector res_f = Q6_V_vzero();
        for (int b = 0; b < n_blk; ++b, base += PANEL_BYTES) {
            const HVX_Vector * restrict v = (const HVX_Vector *)base;
            HVX_Vector dots = Q6_V_vzero();
            HVX_Vector offsets = Q6_V_vzero();
            const int * restrict xp_base = inp->packed + b * 64;
            const int * restrict xs_base = inp->sum + b * 16;
            #pragma clang loop unroll(full)
            for (int t = 0; t < 4; ++t) {
                HVX_VectorPair halves = Q6_Wuh_vunpack_Vub(v[16 + t]);
                HVX_Vector fac0 = Q6_Vh_vshuff_Vh(Q6_V_lo_W(halves));
                HVX_Vector fac1 = Q6_Vh_vshuff_Vh(Q6_V_hi_W(halves));
                // Pair 0: g = 4*t, 4*t+1
                {
                    const int g = t * 4;
                    const HVX_Vector vg0 = v[g], vg1 = v[g + 1];
                    const int *xp = xp_base + g * 4;
                    HVX_Vector lo = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(vg0, mask), xp[0]);
                    HVX_Vector hi = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(vg1, mask), xp[4]);
                    lo = Q6_Vw_vrmpyacc_VwVubRb(lo, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 2), mask), xp[1]);
                    hi = Q6_Vw_vrmpyacc_VwVubRb(hi, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 2), mask), xp[5]);
                    lo = Q6_Vw_vrmpyacc_VwVubRb(lo, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 4), mask), xp[2]);
                    hi = Q6_Vw_vrmpyacc_VwVubRb(hi, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 4), mask), xp[6]);
                    lo = Q6_Vw_vrmpyacc_VwVubRb(lo, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 6), mask), xp[3]);
                    hi = Q6_Vw_vrmpyacc_VwVubRb(hi, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 6), mask), xp[7]);
                    HVX_Vector sc = Q6_V_vand_VV(fac0, sc_mask);
                    HVX_Vector mn = Q6_Vuh_vlsr_VuhR(fac0, 4);
                    unsigned sums = (uint16_t)xs_base[g] | ((uint32_t)xs_base[g + 1] << 16);
                    HVX_Vector dot = Q6_Vh_vshuffe_VhVh(hi, lo);
                    dots = Q6_Vw_vdmpyacc_VwVhVh_sat(dots, dot, sc);
                    offsets = Q6_Vw_vdmpyacc_VwVhRh_sat(offsets, mn, sums);
                }
                // Pair 1: g = 4*t+2, 4*t+3
                {
                    const int g = t * 4 + 2;
                    const HVX_Vector vg0 = v[g], vg1 = v[g + 1];
                    const int *xp = xp_base + g * 4;
                    HVX_Vector lo = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(vg0, mask), xp[0]);
                    HVX_Vector hi = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(vg1, mask), xp[4]);
                    lo = Q6_Vw_vrmpyacc_VwVubRb(lo, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 2), mask), xp[1]);
                    hi = Q6_Vw_vrmpyacc_VwVubRb(hi, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 2), mask), xp[5]);
                    lo = Q6_Vw_vrmpyacc_VwVubRb(lo, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 4), mask), xp[2]);
                    hi = Q6_Vw_vrmpyacc_VwVubRb(hi, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 4), mask), xp[6]);
                    lo = Q6_Vw_vrmpyacc_VwVubRb(lo, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg0, 6), mask), xp[3]);
                    hi = Q6_Vw_vrmpyacc_VwVubRb(hi, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vg1, 6), mask), xp[7]);
                    HVX_Vector sc = Q6_V_vand_VV(fac1, sc_mask);
                    HVX_Vector mn = Q6_Vuh_vlsr_VuhR(fac1, 4);
                    unsigned sums = (uint16_t)xs_base[g] | ((uint32_t)xs_base[g + 1] << 16);
                    HVX_Vector dot = Q6_Vh_vshuffe_VhVh(hi, lo);
                    dots = Q6_Vw_vdmpyacc_VwVhVh_sat(dots, dot, sc);
                    offsets = Q6_Vw_vdmpyacc_VwVhRh_sat(offsets, mn, sums);
                }
            }
            floats term = (__builtin_convertvector((words)dots, floats) * (floats)v[20] +
                           __builtin_convertvector((words)offsets, floats) * (floats)v[21]) *
                          inp->scale[b];
            res_f = (HVX_Vector)((floats)res_f + term);
        }
        memcpy(out + r, &res_f, 128);
    }
}
#endif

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
int qstream_platform_info(remote_handle64 h, int *info, int count) {
    if (!h || !info || count != QSTREAM_PLATFORM_WORDS) return 22;
    memset(info, 0, count * sizeof *info);
    qurt_sysenv_max_hthreads_t hw = {0};
    qurt_sysenv_get_max_hw_threads(&hw);
    unsigned total = 0, available = 0;
    compute_res_vtcm_page_t total_layout = {0}, available_layout = {0};
    HAP_compute_res_query_VTCM(0, &total, &total_layout, &available, &available_layout);
    info[0] = QSTREAM_PLATFORM_ABI;
    info[1] = __HEXAGON_ARCH__;
    info[2] = hw.max_hthreads;
    info[3] = (qurt_hvx_get_units() >> 8) & 255;
    info[4] = (int)total;
    info[5] = QSTREAM_CAP_HVX_EXPERTS;
#if __HEXAGON_ARCH__ >= 81
    info[5] |= QSTREAM_CAP_FUSED_V81;
#endif
    return 0;
}
HmxMemory *qstream_hmx_memory(remote_handle64 h) { return &((Session *)(uintptr_t)h)->hmx; }
worker_pool_context_t qstream_hmx_workers(remote_handle64 h) { return ((Session *)(uintptr_t)h)->pool; }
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
// Flush all cached slab mappings (called on shrink/grow/close/fd_reuse reset).
enum { FD_CACHE_MAX = 24 };
static const unsigned long long FD_CACHE_VA_LIMIT = 2048ULL * 1024ULL * 1024ULL;
static int flush_fd_cache(Session *s) {
    int rc = 0;
    for (int i = 0; i < FD_CACHE_MAX; ++i) {
        if (s->fd_cache[i].slab) {
            int urc = HAP_munmap(s->fd_cache[i].slab, s->fd_cache[i].bytes);
            if (urc && !rc) rc = urc;
            s->fd_cache[i].slab = NULL;
            s->fd_cache[i].fd = -1;
            s->fd_cache[i].bytes = 0;
            s->fd_cache[i].lru = 0;
        }
    }
    s->fd_cache_bytes = 0;
    return rc;
}
// Lookup a pinned FD mapping, or statically pin it if within FD_CACHE_VA_LIMIT.
// Never evicts existing entries (40-layer cyclic access gets 0% hit rate under LRU,
// whereas static pinning gets K/40 hit rate). Returns NULL if not pinned.
static void *fd_cache_get(Session *s, int fd, int bytes, int *is_pinned) {
    int empty = -1;
    for (int i = 0; i < FD_CACHE_MAX; ++i) {
        if (s->fd_cache[i].slab) {
            if (s->fd_cache[i].fd == fd && s->fd_cache[i].bytes == bytes) {
                *is_pinned = 1;
                return s->fd_cache[i].slab;
            }
        } else if (empty < 0) {
            empty = i;
        }
    }
    *is_pinned = 0;
    if (empty < 0 || s->fd_cache_bytes + (unsigned long long)bytes > FD_CACHE_VA_LIMIT)
        return NULL;
    void *slab = HAP_mmap(NULL, bytes, HAP_PROT_READ, 0, fd, 0);
    if (!slab || slab == (void *)-1)
        return NULL;
    s->fd_cache[empty].fd = fd;
    s->fd_cache[empty].bytes = bytes;
    s->fd_cache[empty].slab = slab;
    s->fd_cache[empty].lru = ++s->fd_cache_tick;
    s->fd_cache_bytes += (unsigned long long)bytes;
    *is_pinned = 1;
    return slab;
}
// One live mapping for either a decode pair or one prefill tile sequence.
// ARM cancels interrupted sequences before unregistering its layer FDs.
static int drop_mapping(Session *s) {
    s->next_tile = 0;
    int rc = 0;
    if (s->pending_slab) {
        // Do not double-unmap if pending_slab is owned by fd_cache.
        int in_cache = 0;
        for (int i = 0; i < FD_CACHE_MAX; ++i)
            if (s->fd_cache[i].slab == s->pending_slab) { in_cache = 1; break; }
        if (!in_cache) rc = HAP_munmap(s->pending_slab, s->pending_bytes);
        if (!rc) s->pending_slab = NULL;
    }
    return rc;
}
int qstream_fd_reuse(remote_handle64 h, int enabled, int *reused) {
    Session *s = (Session *)(uintptr_t)h;
    *reused = s->reuse_count;
    if (enabled < 0 || enabled > 1 || s->channel) return 22;
    s->pending_edges = 0;
    s->reuse_fd = enabled;
    int rc1 = drop_mapping(s);
    int rc2 = flush_fd_cache(s);
    return rc1 ? rc1 : rc2;
}
int qstream_close(remote_handle64 h) {
    int rc = qstream_detach_queue(h);
    if (rc) return rc;
    Session *s = (Session *)(uintptr_t)h;
    int unmap_rc = drop_mapping(s);
    int cache_rc = flush_fd_cache(s);
    if (!unmap_rc) unmap_rc = cache_rc;
    qstream_release_hmx(qstream_hmx_memory(h));
    free(s->silu_tail);
    worker_pool_deinit(&s->pool);
    if (s->vtcm_handle) HAP_compute_res_release(s->vtcm_handle);
    free(s->single_jobs);
    free(s->groups);
    for (int i = 0; i < DMA_WORKERS; ++i)
        free(s->cold_scratch[i]);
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
    int *order, count, next, consumer, error, continuous;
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
        float *dst[PANEL_MAX_GROUP];
        for (int lane = 0; lane < n; ++lane) dst[lane] = y[lane] + i * height;
        panel_group(ready, x, dst, n, cols, height, panel_flags);
    }
    return 0;
}

static int compute_group(Group *g, PanelPipe *pipe) {
    const unsigned char *w = g->weight;
    if (g->panels) {
        const Input *middle[PANEL_MAX_GROUP];
        float *gate[PANEL_MAX_GROUP], *up[PANEL_MAX_GROUP], *down[PANEL_MAX_GROUP];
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
#if __HEXAGON_ARCH__ >= 81
            if (g->panel_flags & PANEL_VECTOR_SILU) {
                // Gate and up live in the aligned group arena. The same
                // quantization and rank-order merge follow both branches.
                HVX_Vector *gatev=(HVX_Vector *)g->gate[i];
                const HVX_Vector *upv=(const HVX_Vector *)g->up[i];
                for(int j=0;j<WIDTH/32;++j) gatev[j]=silu_mul(gatev[j],upv[j]);
            } else
#endif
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
static void drain_groups_q(void *ptr) {
    GroupQueue *queue = *(GroupQueue **)ptr;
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
}
static void merge_row_q(void *ptr) {
    MergeRow *task = ptr;
    float * restrict out = task->out;
    // Exact router-rank FP32 weighted merge: preserves exact scalar sfmpy+sfadd order per lane!
    const float *d[TOP];
    float p[TOP];
    int active = 0;
    for (int k = 0; k < TOP; ++k) {
        if (task->prob[k] != 0.0f) {
            p[active] = task->prob[k];
            d[active] = task->down[k];
            ++active;
        }
    }
    if (active == 0) {
        memset(out, 0, HIDDEN * sizeof(float));
        return;
    }
    // Exact scalar sfmpy FMA order (matches Hexagon scalar reference bit-for-bit).
    if (active == 8) {
        const float * restrict d0 = d[0], * restrict d1 = d[1], * restrict d2 = d[2], * restrict d3 = d[3];
        const float * restrict d4 = d[4], * restrict d5 = d[5], * restrict d6 = d[6], * restrict d7 = d[7];
        const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
        const float p4 = p[4], p5 = p[5], p6 = p[6], p7 = p[7];
        for (int j = 0; j < HIDDEN; j += 4) {
            float a0 = p0 * d0[j + 0], a1 = p0 * d0[j + 1], a2 = p0 * d0[j + 2], a3 = p0 * d0[j + 3];
            a0 += p1 * d1[j + 0]; a1 += p1 * d1[j + 1]; a2 += p1 * d1[j + 2]; a3 += p1 * d1[j + 3];
            a0 += p2 * d2[j + 0]; a1 += p2 * d2[j + 1]; a2 += p2 * d2[j + 2]; a3 += p2 * d2[j + 3];
            a0 += p3 * d3[j + 0]; a1 += p3 * d3[j + 1]; a2 += p3 * d3[j + 2]; a3 += p3 * d3[j + 3];
            a0 += p4 * d4[j + 0]; a1 += p4 * d4[j + 1]; a2 += p4 * d4[j + 2]; a3 += p4 * d4[j + 3];
            a0 += p5 * d5[j + 0]; a1 += p5 * d5[j + 1]; a2 += p5 * d5[j + 2]; a3 += p5 * d5[j + 3];
            a0 += p6 * d6[j + 0]; a1 += p6 * d6[j + 1]; a2 += p6 * d6[j + 2]; a3 += p6 * d6[j + 3];
            a0 += p7 * d7[j + 0]; a1 += p7 * d7[j + 1]; a2 += p7 * d7[j + 2]; a3 += p7 * d7[j + 3];
            out[j + 0] = a0; out[j + 1] = a1; out[j + 2] = a2; out[j + 3] = a3;
        }
        return;
    }
    for (int j = 0; j < HIDDEN; j += 4) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int k = 0; k < active; ++k) {
            const float pk = p[k];
            const float *dk = d[k] + j;
            a0 += pk * dk[0];
            a1 += pk * dk[1];
            a2 += pk * dk[2];
            a3 += pk * dk[3];
        }
        out[j + 0] = a0;
        out[j + 1] = a1;
        out[j + 2] = a2;
        out[j + 3] = a3;
    }
}
static void merge_row(void *ptr) {
    MergeRow *task = ptr;
    memset(task->out, 0, HIDDEN * sizeof(float));
    for (int k = 0; k < TOP; ++k) {
        if (task->prob[k] == 0.0f) continue;
        const float *down = task->down[k];
        for (int j = 0; j < HIDDEN; ++j)
            task->out[j] += task->prob[k] * down[j];
    }
    worker_pool_synctoken_jobdone(task->barrier);
}

typedef struct {
    Input *dst;
    const float *src;
    int begin, end;
    worker_synctoken_t *barrier;
} QuantTask;
static void quantize_rows(void *ptr) {
    QuantTask *task = ptr;
    for (int i = task->begin; i < task->end; ++i)
        quantize(task->dst+i, task->src+i*HIDDEN, HIDDEN);
    worker_pool_synctoken_jobdone(task->barrier);
}
static void quantize_rows_q(void *ptr) {
    QuantTask *task = ptr;
    for (int i = task->begin; i < task->end; ++i)
        quantize(task->dst + i, task->src + i * HIDDEN, HIDDEN);
}

static int run_groups_edges(Session *s, const unsigned char *const *weights, int panels, const int *route,
                            int edges, int rows, const int *ordinal, const float *prob,
                            const float *input, float *output, int ny, int phase, int offset) {
    unsigned long long start = HAP_perf_get_time_us();
    int group_by_key[FD_BLOCK_SLOTS];
    int ng = 0;
    const int indexed = panels && edges > 8 * TOP;
    const int limit = indexed && (s->panel_flags & PANEL_GROUP16) ? PANEL_MAX_GROUP : 8;
    if (indexed) memset(group_by_key, -1, sizeof group_by_key);
    s->pending_edges = 0;
    if (edges < 1 || edges > EXPERT_MAX_EDGES || rows < 1 || rows > EXPERT_MAX_ROWS ||
        ny != rows * HIDDEN || offset < 0 || offset > rows * TOP - edges ||
        (rows > 8 && !panels))
        return 22;
    if (!s->groups || s->groups->capacity < rows) {
        if (phase == 2) return 22;
        GroupWorkspace *next = workspace_for(rows);
        if (!next) return 12;
        free(s->groups);
        s->groups = next;
    }
    GroupWorkspace *w = s->groups;
    int threshold = (s->panel_flags & PANEL_HMX_MASK) >> PANEL_HMX_SHIFT;
    int unique = 0;
    if (threshold && panels && !phase && rows == EXPERT_MAX_ROWS)
        memset(w->freq, 0, sizeof w->freq);
    else threshold = 0;
    int *keys = w->keys, *group_for = w->group_for, *lane = w->lane, *counts = w->counts;
    memset(counts, 0, edges * sizeof(*counts));
    if (phase != 2)
        memset(w->slot_for, -1, rows * TOP * sizeof(int));
    // Phase 3 has holes owned by the GPU. Never merge stale down vectors.
    if (phase == 3) {
        static const float zero[HIDDEN] = {0};
        for (int i = 0; i < rows * TOP; ++i) w->ordered[i] = zero;
    }
    for (int i = 0; i < edges; ++i) {
        int key = route[i];
        int pos = ordinal ? ordinal[i] : i;
        if ((unsigned)pos >= (unsigned)(rows * TOP) || w->slot_for[pos] != -1)
            return 22;
        // During full-row decode we retain the eight-edge RPC layout, but a
        // zero-probability suffix is not a routed expert and must not create a
        // group, weight load, or duplicate-slot conflict. Partial overlap calls
        // carry only live edges and are indexed by ordinal.
        if (phase != 1 && key == -1 && prob && prob[pos] == 0.0f) {
            w->slot_for[pos] = -2;
            group_for[i] = -1;
            lane[i] = -1;
            continue;
        }
        if (indexed && (unsigned)key >= FD_BLOCK_SLOTS)
            return 22;
        for (int j = (pos / TOP) * TOP; j < (pos / TOP + 1) * TOP; ++j)
            if (w->slot_for[j] == key)
                return 22;
        w->slot_for[pos] = key;
        if (threshold && !w->freq[key]++) ++unique;
        // Direct slot lookup avoids rescanning every existing group on each
        // routed edge. Keep one job per slot until the DMA reuse limit.
        int g = 0;
        if (indexed) {
            g = group_by_key[key];
            if (g < 0 || counts[g] == limit) {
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
    // Launch only after validating all edges. Worker writes are disjoint.
    // Build the descriptors while activation data is still being packed.
    QuantTask tasks_q[DMA_WORKERS];
    const int team = phase == 0 && indexed && rows >= 32 && (s->panel_flags & PANEL_QUANT_TEAM);
    if (team) {
        int workers = num_workers > 0 && num_workers < DMA_WORKERS ? (int)num_workers : DMA_WORKERS;
        worker_pool_synctoken_init(&barrier, workers);
        for (int t = 0; t < workers; ++t) {
            tasks_q[t] = (QuantTask){inputs, input, t*rows/workers, (t+1)*rows/workers, &barrier};
            if (worker_pool_submit(s->pool, (worker_pool_job_t){quantize_rows, &tasks_q[t]}))
                quantize_rows(&tasks_q[t]);
        }
        s->team_rows += rows;
    } else if (phase != 2) {
        if (rows >= 2 && rows <= 8) {
            for (int r = 0; r < rows; ++r)
                tasks_q[r] = (QuantTask){inputs, input, r, r + 1, NULL};
            if (!qstream_run_workers((remote_handle64)(uintptr_t)s, quantize_rows_q, tasks_q, sizeof(QuantTask), rows)) {
                for (int row = 0; row < rows; ++row)
                    quantize(&inputs[row], input + row * HIDDEN, HIDDEN);
            }
        } else {
            for (int row = 0; row < rows; ++row)
                quantize(&inputs[row], input + row * HIDDEN, HIDDEN);
        }
    }
    for (int i = 0; i < edges; ++i)
        if (group_for[i] >= 0)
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
        // Rolling prefill may use eight-row RPCs on only one device.
        // Keep its activation identical to wider tiles regardless of cache size.
        if (rows == 1) jobs[g].panel_flags &= ~PANEL_VECTOR_SILU;
        jobs[g].weight = weights[keys[g]];
        jobs[g].silu_tail = s->silu_tail;
    }
    if (team) worker_pool_synctoken_wait(&barrier);
    unsigned long long submitted = s->profile_groups ? HAP_perf_get_time_us() : 0;
    // Every streaming device holds >=128 slots. A larger union can be
    // split on the smaller phone, so keep it on HVX on both phones.
    int cold = ng;
#if __HEXAGON_ARCH__ >= 81
    if (threshold && unique <= 128) {
        int total = 0;
        for (int k=0;k<FD_BLOCK_SLOTS;++k) if (w->freq[k]>=threshold) {
            w->cursor[k]=total;
            total+=w->freq[k];
        }
        if (total) {
            for (int i=0;i<edges;++i) if (group_for[i] >= 0 && w->freq[route[i]]>=threshold) {
                int p=w->cursor[route[i]]++;
                w->positions[p]=i;
                w->dest[p]=jobs[group_for[i]].down[lane[i]];
            }
            for (int k=0;k<FD_BLOCK_SLOTS;++k) if (w->freq[k]>=threshold) {
                int p=w->cursor[k]-w->freq[k];
                int rc=hmx_routed_ffn((remote_handle64)(uintptr_t)s,weights[k],input,
                         w->positions+p,w->freq[k],w->dest+p,s->q2);
                if(rc) return rc;
            }
            for (int g=0;g<ng;++g) if (w->freq[keys[g]]>=threshold) {
                counts[g]=0;
                --cold;
            }
        }
    }
#endif
    if (s->queue_groups) {
        GroupQueue queue = {.vtcm = panels ? s->vtcm : NULL, .jobs = jobs, .order = w->order, .count = cold,
                            .continuous = s->stream_groups, .barrier = &barrier};
        // Stable longest-first queue without a full job scan per width.
        int cursor[PANEL_MAX_GROUP + 1] = {0};
        for (int g = 0; g < ng; ++g) ++cursor[counts[g]];
        int order = 0;
        for (int n = limit; n > 0; --n) {
            int size = cursor[n];
            cursor[n] = order;
            order += size;
        }
        for (int g = 0; g < ng; ++g) if (counts[g]) queue.order[cursor[counts[g]]++] = g;
        int workers = num_hvx128_contexts ? num_hvx128_contexts : 1;
        if (workers > (int)num_workers)
            workers = num_workers;
        if (queue.vtcm && workers > DMA_WORKERS) workers = DMA_WORKERS;
        if (workers > cold)
            workers = cold;
        if (workers) {
            GroupQueue *qptrs[DMA_WORKERS];
            for (int i = 0; i < workers; ++i) qptrs[i] = &queue;
            if (!qstream_run_workers((remote_handle64)(uintptr_t)s, drain_groups_q, qptrs, sizeof(GroupQueue *), workers)) {
                worker_pool_synctoken_init(&barrier, workers);
                for (int i = 0; i < workers; ++i)
                    if (worker_pool_submit(s->pool, (worker_pool_job_t){drain_groups, &queue}))
                        drain_groups(&queue);
                worker_pool_synctoken_wait(&barrier);
            }
        }
        if (__atomic_load_n(&queue.error, __ATOMIC_RELAXED)) return 5;
    } else {
        GroupTask *tasks = w->tasks;
        if (cold) worker_pool_synctoken_init(&barrier, cold);
        for (int g = 0; g < ng; ++g) {
            if (!counts[g]) continue;
            tasks[g] = (GroupTask){&jobs[g], &barrier};
            if (worker_pool_submit(s->pool, (worker_pool_job_t){group_forward, &tasks[g]}))
                group_forward(&tasks[g]);
        }
        if (cold) worker_pool_synctoken_wait(&barrier);
    }
    unsigned long long computed = s->profile_groups ? HAP_perf_get_time_us() : 0;
    // Keep the first partition in the same workspace. Reduce exactly once,
    // in router rank order, independently of cache residency and scheduling.
    for (int i = 0; i < edges; ++i)
        if (group_for[i] >= 0)
            w->ordered[ordinal ? ordinal[i] : i] = jobs[group_for[i]].down[lane[i]];
    if (phase == 1) {
        s->pending_edges = edges;
        s->pending_rows = rows;
    } else if (s->parallel_merge && rows > 1) {
        MergeRow *tasks = w->merges;
        for (int r = 0; r < rows; ++r)
            tasks[r] = (MergeRow){w->ordered + r * TOP, prob + r * TOP, output + r * HIDDEN, &barrier};
        if (rows > DMA_WORKERS ||
            !qstream_run_workers((remote_handle64)(uintptr_t)s, merge_row_q, tasks, sizeof(MergeRow), rows)) {
            worker_pool_synctoken_init(&barrier, rows);
            for (int r = 0; r < rows; ++r) {
                if (r == rows - 1 || worker_pool_submit(s->pool, (worker_pool_job_t){merge_row, &tasks[r]}))
                    merge_row(&tasks[r]);
            }
            worker_pool_synctoken_wait(&barrier);
        }
    } else {
        memset(output, 0, ny * sizeof(float));
        for (int i = 0; i < rows * TOP; ++i) {
            if (prob[i] == 0.0f) continue;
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
        if (route[i] == -1 && prob[i] == 0.0f) continue;
        if ((unsigned)route[i] >= bytes / stride)
            return 22;
        weights[route[i]] = slab + (size_t)route[i] * stride;
        if (split) { local[n] = route[i]; pos[n++] = i; }
    }
    if (split && n < edges)
        return run_groups_edges(s, weights, 1, local, n, edges / TOP, pos, prob, input, output, ny, 3, 0);
    if (edges > TOP*8 && (s->panel_flags & PANEL_SERIAL_PAIR)) {
        if (edges > TOP*16) return 22;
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
        (phase == 2 && (!offset || offset + edges > rows * TOP || s->pending_rows != rows ||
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
    // Static non-evicting pin cache for single-shot decode MoE slabs (FD_CACHE_VA_LIMIT = 2 GiB):
    // pins the first K layers (e.g. 15 on 16 GB = 37.5% hit rate, 7 on 24 GB = 17.5% hit rate)
    // and falls back to normal one-shot HAP_mmap/HAP_munmap for the remaining layers.
    const int use_fd_cache = (s->stream_groups && phase == 0 && !tiles && !s->pending_slab);
    int is_pinned = 0;
    const int resume = (phase == 2 && s->reuse_fd) || index > 0;
    if (resume && (!s->pending_slab || fd != s->pending_fd || bytes != s->pending_bytes ||
                   stride != s->pending_stride || (index > 0) != (s->next_tile > 0))) return 22;
    if (s->pending_slab && !resume) return 22;
    void *slab = resume ? s->pending_slab :
                 use_fd_cache ? fd_cache_get(s, fd, bytes, &is_pinned) : NULL;
    if (!slab)
        slab = HAP_mmap(NULL, bytes, HAP_PROT_READ, 0, fd, 0);
    if (resume) {
        if (tiles) ++s->tile_reuse_count;
        else ++s->reuse_count;
    }
    unsigned long long mapped = s->profile_groups ? HAP_perf_get_time_us() : 0;
    if (!slab || slab == (void *)-1)
        return 12;
    // When s->vtcm is active (UDMA panel-dma mode) and HMX Q2 fallback is disabled,
    // HVX reads weights exclusively via UDMA into VTCM (bypassing Hexagon DCACHE).
    const int skip_dcache_inv = (s->vtcm != NULL && stride == PANEL_EXPERT &&
                                 s->queue_groups && s->stream_groups &&
                                 ((s->panel_flags & PANEL_HMX_MASK) == 0));
    int rc = 0;
    if (!skip_dcache_inv) {
        for (int i = 0; i < count && !rc; ++i) {
            qurt_addr_t addr = (qurt_addr_t)((unsigned char *)slab + (size_t)dirty[i] * stride);
            rc = qurt_mem_cache_clean(addr, stride, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        }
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
    int released = 0;
    if (resume) {
        released = drop_mapping(s);
    } else if (!is_pinned) {
        released = HAP_munmap(slab, bytes);
    }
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
    if ((phase != 1 && phase != 2) || (phase == 1 && count < 0) ||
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
#if __HEXAGON_ARCH__ < 81
    if (panel_flags & (PANEL_VECTOR_SILU | PANEL_HMX_MASK)) return 95;
#endif
    int minimum = (panel_flags & PANEL_HMX_MASK) >> PANEL_HMX_SHIFT;
    if (minimum && (minimum<32 || minimum>EXPERT_MAX_ROWS || !(panel_flags & PANEL_VECTOR_SILU)
                    || (panel_flags & (PANEL_GPU_SPLIT | PANEL_SERIAL_PAIR)))) return 22;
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
    if (nt != 3 && nt != 11 && nt != 3 + PANEL_MAX_GROUP && nt != 4 + PANEL_MAX_GROUP && nt != EXPERT_DETAILS)
        return 22;
    timings[0] = s->group_setup_us;
    timings[1] = s->group_work_us;
    timings[2] = s->group_merge_us;
    for (int i = 3; i < nt && i < 3 + PANEL_MAX_GROUP; ++i) timings[i] = s->group_rows[i - 3];
    if (nt >= 4 + PANEL_MAX_GROUP) timings[3 + PANEL_MAX_GROUP] = s->team_rows;
    if (nt == EXPERT_DETAILS)
        for (int i=0;i<Q2_STATS;++i) timings[4+PANEL_MAX_GROUP+i]=s->q2[i];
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

typedef struct {
    const unsigned char *w;
    int off, cnt;
} ColdChunk;

typedef struct {
    Session *s;
    const ColdChunk *chunks;
    int base, count;
    const unsigned short *toks;
    const float *input;
} ColdCtx;

typedef struct {
    ColdCtx *ctx;
    int worker;
    worker_synctoken_t *done;
} ColdWorkerJob;

static void hvx_cold_worker(void *opaque) {
    ColdWorkerJob *j = opaque;
    ColdCtx *ctx = j->ctx;
    Session *s = ctx->s;
    ColdScratch *buf = s->cold_scratch[j->worker];
    const int flags = s->panel_flags;
    const ColdChunk ch = ctx->chunks[ctx->base + j->worker];
    const Input *in_ptrs[8], *mid_ptrs[8];
    float *gate_ptrs[8], *up_ptrs[8], *down_ptrs[8];
    for (int r = 0; r < ch.cnt; ++r) {
        in_ptrs[r] = &buf->in_q[r];
        mid_ptrs[r] = &buf->mid_q[r];
        gate_ptrs[r] = buf->gate[r];
        up_ptrs[r] = buf->up[r];
        down_ptrs[r] = buf->down[r];
        quantize(&buf->in_q[r], ctx->input + (size_t)ctx->toks[ch.off + r] * HIDDEN, HIDDEN);
    }
    panel_group(ch.w, in_ptrs, gate_ptrs, ch.cnt, HIDDEN, WIDTH, flags);
    panel_group(ch.w + PANEL_MATRIX, in_ptrs, up_ptrs, ch.cnt, HIDDEN, WIDTH, flags);
    for (int r = 0; r < ch.cnt; ++r) {
#if __HEXAGON_ARCH__ >= 81
        if (flags & PANEL_VECTOR_SILU) {
            HVX_Vector *gv = (HVX_Vector *)buf->gate[r];
            const HVX_Vector *uv = (const HVX_Vector *)buf->up[r];
            for (int c = 0; c < WIDTH / 32; ++c)
                gv[c] = silu_mul(gv[c], uv[c]);
        } else
#endif
            apply_gate(buf->gate[r], buf->up[r], s->silu_tail);
        quantize(&buf->mid_q[r], buf->gate[r], WIDTH);
    }
    panel_group(ch.w + 2 * PANEL_MATRIX, mid_ptrs, down_ptrs, ch.cnt, WIDTH, HIDDEN, flags);
    worker_pool_synctoken_jobdone(j->done);
}

int qstream_hvx_cold_batch(remote_handle64 h, const unsigned char *const *weights,
                           const int *offsets, const int *counts, int n_cold,
                           const unsigned short *toks, const float *probs,
                           const float *input, float *output) {
    Session *s = (Session *)(uintptr_t)h;
    if (!s || n_cold < 0)
        return 22;
    if (n_cold == 0)
        return 0;
    int total_chunks = 0;
    for (int i = 0; i < n_cold; ++i)
        total_chunks += (counts[i] + 7) / 8;
    ColdChunk *chunks = malloc((size_t)total_chunks * sizeof(*chunks));
    if (!chunks)
        return 12;
    int k = 0;
    for (int i = 0; i < n_cold; ++i) {
        for (int r = 0; r < counts[i]; r += 8) {
            int cnt = counts[i] - r < 8 ? counts[i] - r : 8;
            chunks[k++] = (ColdChunk){weights[i], offsets[i] + r, cnt};
        }
    }
    int workers = num_hvx128_contexts ? num_hvx128_contexts : 1;
    if (workers > (int)num_workers) workers = (int)num_workers;
    if (workers > DMA_WORKERS) workers = DMA_WORKERS;
    if (workers > k) workers = k;
    for (int w = 0; w < workers; ++w) {
        if (!s->cold_scratch[w]) {
            s->cold_scratch[w] = memalign(128, sizeof(ColdScratch));
            if (!s->cold_scratch[w]) {
                free(chunks);
                return 12;
            }
        }
    }
    ColdCtx ctx = {.s = s, .chunks = chunks, .base = 0, .count = 0, .toks = toks, .input = input};
    ColdWorkerJob jobs[DMA_WORKERS];
    worker_synctoken_t done;
    for (int base = 0; base < k; base += workers) {
        const int w_cnt = k - base < workers ? k - base : workers;
        ctx.base = base;
        ctx.count = w_cnt;
        worker_pool_synctoken_init(&done, w_cnt);
        for (int w = 0; w < w_cnt; ++w) {
            jobs[w] = (ColdWorkerJob){&ctx, w, &done};
            if (worker_pool_submit(s->pool, (worker_pool_job_t){hvx_cold_worker, &jobs[w]}))
                hvx_cold_worker(&jobs[w]);
        }
        worker_pool_synctoken_wait(&done);
        for (int w = 0; w < w_cnt; ++w) {
            const ColdChunk ch = chunks[base + w];
            const ColdScratch *buf = s->cold_scratch[w];
            for (int r = 0; r < ch.cnt; ++r) {
                const float p = probs[ch.off + r];
                const float *src = buf->down[r];
                float *dst = output + (size_t)toks[ch.off + r] * HIDDEN;
#if __HEXAGON_ARCH__ >= 81
                union { float f; int i; } u = {.f = p};
                const HVX_Vector vp = Q6_V_vsplat_R(u.i);
                const HVX_UVector *ds = (const HVX_UVector *)src;
                HVX_UVector *dr = (HVX_UVector *)dst;
                for (int c = 0; c < HIDDEN / 32; ++c)
                    dr[c] = Q6_Vsf_vadd_VsfVsf(dr[c], Q6_Vsf_vmpy_VsfVsf(vp, ds[c]));
#else
                for (int c = 0; c < HIDDEN; ++c)
                    dst[c] += p * src[c];
#endif
            }
        }
    }
    free(chunks);
    return 0;
}
