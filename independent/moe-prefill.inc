// Unified 1,024-row UDMA + Full-Matrix 3-Stage Pipelined HMX+HVX MoE prefill kernel.
// Included inside hmx.c after hmx-dense.inc.
#ifndef MOE_PREFILL_INC
#define MOE_PREFILL_INC

// Experimental routed-activation cache.  MobiInfer keeps a partial FP16 copy
// of the prompt activations in VTCM and gathers from it for subsequent expert
// matmuls.  Keep the feature opt-in while it is being validated because the
// cache trades VTCM capacity for less DDR traffic.
#ifndef QSTREAM_MOE_ACT_CACHE
#define QSTREAM_MOE_ACT_CACHE 0
#endif
#ifndef QSTREAM_MOE_ACT_CACHE_MAX_ROWS
#define QSTREAM_MOE_ACT_CACHE_MAX_ROWS 256
#endif
enum { MOE_ACT_CACHE_MAX_ROWS = QSTREAM_MOE_ACT_CACHE_MAX_ROWS };

int qstream_moe_stage_policy(remote_handle64 h, int dma_only) {
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || (unsigned)dma_only > 1) return 22;
    mem->dma_stage = dma_only;
    return 0;
}

int qstream_moe_stage_map(remote_handle64 h, int bank, int fd, int bytes) {
    if ((bank != 0 && bank != 1) || fd < 0 || bytes <= 0 || (bytes % PANEL_EXPERT))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || mem->stage[bank].base)
        return 22;
    void *p = HAP_mmap(NULL, bytes, HAP_PROT_READ, 0, fd, 0);
    if (!p || p == (void *)-1)
        return 12;
    int rc = qurt_mem_cache_clean((qurt_addr_t)p, bytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    if (rc) {
        HAP_munmap(p, bytes);
        return rc;
    }
    mem->stage[bank].base = (unsigned char *)p;
    mem->stage[bank].bytes = bytes;
    mem->stage[bank].fd = fd;
    mem->stage_pending_inv[bank] = 0;
    return 0;
}

int qstream_moe_stage_unmap(remote_handle64 h, int bank) {
    if (bank != 0 && bank != 1)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem)
        return 22;
    if (mem->stage[bank].base) {
        int rc = HAP_munmap(mem->stage[bank].base, mem->stage[bank].bytes);
        mem->stage[bank].base = NULL;
        mem->stage[bank].bytes = 0;
        mem->stage[bank].fd = 0;
        return rc;
    }
    return 0;
}

#if __HEXAGON_ARCH__ >= 81

enum { MOE_MAX_ROWS = 1024, MOE_MAX_EDGES = MOE_MAX_ROWS * TOP, MOE_MAX_HOT = 368 };

typedef struct {
    const unsigned char *w;
    const unsigned short *toks;
    const float *probs;
    int cnt;
    int qtype;
} MoeHotBatch;

typedef struct {
    unsigned short toks[MOE_MAX_EDGES];
    float probs[MOE_MAX_EDGES];
    unsigned short seq_toks[MOE_MAX_ROWS];
    float shexp_probs[MOE_MAX_ROWS];
    int freq[EXPERTS];
    int offsets[EXPERTS];
    int cursor[EXPERTS];
    const unsigned char *w_ptr[EXPERTS];
    MoeHotBatch hot[MOE_MAX_HOT];
    const unsigned char *cold_w[EXPERTS];
    int cold_off[EXPERTS];
    int cold_cnt[EXPERTS];
    int act_slot[MOE_MAX_ROWS];
    unsigned short act_tokens[MOE_ACT_CACHE_MAX_ROWS];
    unsigned short tok_edge[MOE_MAX_ROWS * (TOP + 1)];
    float tok_prob[MOE_MAX_ROWS * (TOP + 1)];
    unsigned char tok_deg[MOE_MAX_ROWS];
    int hot_edge_base[MOE_MAX_HOT];
    __fp16 *in_fp16;
    __fp16 *scatter_buf;
    int buf_tried;
} MoeScratch;

void moe_prefill_free_scratch(void *p) {
    if (!p) return;
    MoeScratch *sc = (MoeScratch *)p;
    free(sc->in_fp16);
    free(sc->scatter_buf);
    free(sc);
}

static inline void moe_dma_start(hexagon_udma_descriptor_type0_t *d, const unsigned char *src, unsigned char *dst, int bytes) {
    *d = (hexagon_udma_descriptor_type0_t){.length = bytes, .srcbypass = 1, .dstbypass = 1, .src = (void *)src, .dst = dst};
    __asm__ volatile("release(%0):at" :: "r"(d) : "memory");
    Q6_dmstart_A(d);
    __asm__ volatile("" ::: "memory");
}

static inline int moe_dma_wait(const hexagon_udma_descriptor_type0_t *d) {
    unsigned status = Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return ((status & 3u) != HEXAGON_UDMA_DM0_STATUS_IDLE || !d->dstate) ? 5 : 0;
}

static inline void expand_vtcm_q2_matrix(const unsigned char *__restrict__ raw_q2, unsigned char *__restrict__ w_bank, int k, int worker) {
    const int kb_shift = (k == HIDDEN) ? 3 : 1; // 8 for HIDDEN=2048, 2 for WIDTH=512
    const int kb_mask = (1 << kb_shift) - 1;
    const int u0 = worker * 16;
    const int u1 = u0 + 16;
    for (int u = u0, ti = u0 >> kb_shift, b = u0 & kb_mask; u < u1; ++u) {
        expand_q2_block((const HVX_Vector *)(raw_q2 + (size_t)u * PANEL_BYTES),
                        (HVX_Vector *)(w_bank + (size_t)ti * k * 64 + (size_t)b * 16384));
        if (++b == (1 << kb_shift)) { b = 0; ++ti; }
    }
}

typedef struct {
    float *result;
    const float *input;
    __fp16 *in_fp16;
    int rows, skip_zero;
    size_t n_vecs;
    int worker;
    QstreamToken *done;
} MoeZeroJob;

static void moe_zero_worker(void *opaque) {
    MoeZeroJob *j = opaque;
    if (!j->skip_zero) {
        const HVX_Vector zero = Q6_V_vzero();
        HVX_UVector *dst = (HVX_UVector *)j->result;
        const size_t s0 = (j->n_vecs * j->worker) / DENSE_WORKERS;
        const size_t s1 = (j->n_vecs * (j->worker + 1)) / DENSE_WORKERS;
        for (size_t i = s0; i < s1; ++i)
            dst[i] = zero;
    }
    if (j->in_fp16) {
        for (int r = j->worker; r < j->rows; r += DENSE_WORKERS) {
            const HVX_UVector *src = (const HVX_UVector *)(j->input + (size_t)r * HIDDEN);
            HVX_Vector *hd = (HVX_Vector *)(j->in_fp16 + (size_t)r * HIDDEN);
            for (int c = 0; c < HIDDEN / 64; ++c)
                hd[c] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(src[2 * c], src[2 * c + 1]));
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const float *input;
    __fp16 *cache;
    const unsigned short *tokens;
    int count;
    int worker;
    QstreamToken *done;
} MoeActCacheJob;

// Convert each selected input row exactly once.  The old expert path performs
// the same FP32->FP16 conversion while gathering every routed expert, so this
// cache preserves the existing HMX input precision while removing repeated
// DDR reads/conversions for tokens selected by multiple experts.
static void moe_act_cache_worker(void *opaque) {
    MoeActCacheJob *j = opaque;
    for (int i = j->worker; i < j->count; i += DENSE_WORKERS) {
        const int tok = j->tokens[i];
        const HVX_Vector *src = (const HVX_Vector *)(j->input + (size_t)tok * HIDDEN);
        HVX_Vector *dst = (HVX_Vector *)(j->cache + (size_t)i * HIDDEN);
        for (int c = 0; c < HIDDEN / 64; ++c)
            dst[c] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(src[2 * c], src[2 * c + 1]));
    }
    qstream_token_done(j->done);
}

// Convert two already-cached FP16 rows into the same pair-of-rows HMX tile
// layout produced by Q6_Vhf_vcvt_VsfVsf in the legacy gather path.
static inline void moe_gather_cached_pair(HVX_Vector *dst, const __fp16 *__restrict__ row0,
                                          const __fp16 *__restrict__ row1) {
    const HVX_Vector *a0 = (const HVX_Vector *)row0;
    const HVX_Vector *a1 = (const HVX_Vector *)row1;
    for (int c = 0; c < HIDDEN / 64; ++c) {
        const HVX_VectorPair pair = Q6_W_vshuff_VVR(a1[c], a0[c], -2);
        dst[(2 * c) * 16] = Q6_V_lo_W(pair);
        dst[(2 * c + 1) * 16] = Q6_V_hi_W(pair);
    }
}

static inline void moe_gather_cached_single(HVX_Vector *dst, const __fp16 *__restrict__ row0) {
    const HVX_Vector *a0 = (const HVX_Vector *)row0;
    const HVX_Vector zero = Q6_V_vzero();
    for (int c = 0; c < HIDDEN / 64; ++c) {
        const HVX_VectorPair pair = Q6_W_vshuff_VVR(zero, a0[c], -2);
        dst[(2 * c) * 16] = Q6_V_lo_W(pair);
        dst[(2 * c + 1) * 16] = Q6_V_hi_W(pair);
    }
}

typedef struct {
    const MoeHotBatch *prev;
    const MoeHotBatch *gather_cur;
    const unsigned char *down_out_buf;
    unsigned char *a_buf;
    const unsigned char *raw_q2;
    unsigned char *w_bank;
    const float *input;
    float *result;
    int prev_r_tiles, cur_m_pad, expand_k, worker;
    QstreamToken *done;
    int qtype;
    const __fp16 *act_cache;
    const int *act_slot;
    const __fp16 *in_fp16;
    __fp16 *scatter_buf;
    int prev_edge_base;
} MoeStageWorkerJob;

static void moe_stage_worker(void *opaque) {
    MoeStageWorkerJob *j = opaque;
    if (j->prev) {
        const MoeHotBatch *prev = j->prev;
        const int rt_cnt = j->prev_r_tiles;
        if (j->scatter_buf) {
            const HVX_Vector *db = (const HVX_Vector *)j->down_out_buf;
            const size_t c_stride = (size_t)rt_cnt * 16;
            for (int r = 2 * j->worker; r < prev->cnt; r += 2 * DENSE_WORKERS) {
                const int rt = r >> 5, p = (r & 31) >> 1;
                const int has1 = r + 1 < prev->cnt;
                HVX_Vector *__restrict__ d0 = (HVX_Vector *)(j->scatter_buf + (size_t)(j->prev_edge_base + r) * HIDDEN);
                HVX_Vector *__restrict__ d1 = has1 ? (HVX_Vector *)(j->scatter_buf + (size_t)(j->prev_edge_base + r + 1) * HIDDEN) : NULL;
                const HVX_Vector *__restrict__ sp = db + (size_t)rt * 16 + p;
                for (int c = 0; c < HIDDEN / 64; ++c) {
                    const HVX_Vector tv0 = sp[(size_t)(2 * c) * c_stride];
                    const HVX_Vector tv1 = sp[(size_t)(2 * c + 1) * c_stride];
                    const HVX_VectorPair dv = Q6_W_vdeal_VVR(tv1, tv0, -2);
                    d0[c] = Q6_V_lo_W(dv);
                    if (has1) d1[c] = Q6_V_hi_W(dv);
                }
            }
        } else {
            for (int r = 2 * j->worker; r < prev->cnt; r += 2 * DENSE_WORKERS) {
                const int rt = r / 32, p = (r % 32) / 2;
                union { float f; int i; } u0 = {.f = prev->probs[r]};
                const HVX_Vector vp0 = Q6_V_vsplat_R(u0.i);
                HVX_UVector *out0 = (HVX_UVector *)(j->result + (size_t)prev->toks[r] * HIDDEN);
                const int has1 = r + 1 < prev->cnt;
                HVX_Vector vp1 = Q6_V_vzero();
                HVX_UVector *out1 = NULL;
                if (has1) {
                    union { float f; int i; } u1 = {.f = prev->probs[r + 1]};
                    vp1 = Q6_V_vsplat_R(u1.i);
                    out1 = (HVX_UVector *)(j->result + (size_t)prev->toks[r + 1] * HIDDEN);
                }
                for (int c = 0; c < HIDDEN / 32; ++c) {
                    const HVX_Vector tv = ((const HVX_Vector *)(j->down_out_buf + (size_t)(c * rt_cnt + rt) * 2048))[p];
                    const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(tv);
                    out0[c] = Q6_Vsf_vadd_VsfVsf(out0[c], Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(vp), vp0));
                    if (has1)
                        out1[c] = Q6_Vsf_vadd_VsfVsf(out1[c], Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(vp), vp1));
                }
            }
        }
    }
    if (j->gather_cur) {
        const MoeHotBatch *cur = j->gather_cur;
        const HVX_Vector zero = Q6_V_vzero();
        const int k_blocks = HIDDEN / 32;
        for (int r = 2 * j->worker; r < j->cur_m_pad; r += 2 * DENSE_WORKERS) {
            HVX_Vector *dst = (HVX_Vector *)j->a_buf + (size_t)(r / 32 * k_blocks) * 16 + (r % 32) / 2;
            if (r >= cur->cnt) {
                for (int c = 0; c < k_blocks; ++c) dst[c * 16] = zero;
                continue;
            }
            const int tok0 = cur->toks[r];
            const int have1 = r + 1 < cur->cnt;
            const int tok1 = have1 ? cur->toks[r + 1] : -1;
            const int slot0 = j->act_slot ? j->act_slot[tok0] : -1;
            const int slot1 = have1 && j->act_slot ? j->act_slot[tok1] : -1;
            if (j->in_fp16) {
                if (have1)
                    moe_gather_cached_pair(dst,
                        j->in_fp16 + (size_t)tok0 * HIDDEN,
                        j->in_fp16 + (size_t)tok1 * HIDDEN);
                else
                    moe_gather_cached_single(dst, j->in_fp16 + (size_t)tok0 * HIDDEN);
            } else if (j->act_cache && slot0 >= 0 && slot1 >= 0) {
                moe_gather_cached_pair(dst,
                    j->act_cache + (size_t)slot0 * HIDDEN,
                    j->act_cache + (size_t)slot1 * HIDDEN);
            } else {
                const HVX_UVector *u = (const HVX_UVector *)(j->input + (size_t)tok0 * HIDDEN);
                if (have1) {
                    const HVX_UVector *v = (const HVX_UVector *)(j->input + (size_t)tok1 * HIDDEN);
                    for (int c = 0; c < k_blocks; ++c) dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u[c], v[c]);
                } else {
                    for (int c = 0; c < k_blocks; ++c) dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u[c], zero);
                }
            }
        }
    }
    if (j->raw_q2 && j->w_bank) {
        if (j->qtype == HMX_QTYPE_Q2_K) {
            expand_vtcm_q2_matrix(j->raw_q2, j->w_bank, j->expand_k, j->worker);
        } else {
            const int kb_shift = (j->expand_k == HIDDEN) ? 6 : 4;
            const int kb_mask = (1 << kb_shift) - 1;
            const int blocks = (HIDDEN * WIDTH) / (32 * 32);
            const int u0 = blocks * j->worker / DENSE_WORKERS;
            const int u1 = blocks * (j->worker + 1) / DENSE_WORKERS;
            for (int u = u0; u < u1; ++u)
                expand_q4_hmx_block((const HVX_Vector *)(j->raw_q2 + (size_t)u * 640),
                                   (HVX_Vector *)(j->w_bank + (size_t)(u >> kb_shift) * j->expand_k * 64 +
                                                  (size_t)(u & kb_mask) * 2048));
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const __fp16 *scatter_buf;
    const unsigned short *tok_edge;
    const float *tok_prob;
    const unsigned char *tok_deg;
    float *result;
    int rows, worker;
    QstreamToken *done;
} MoeScatterReduceJob;

static void moe_scatter_reduce_worker(void *opaque) {
    MoeScatterReduceJob *j = opaque;
    const int deg_stride = TOP + 1;
    const HVX_Vector zero = Q6_V_vzero();
    const int out_aligned = (((uintptr_t)j->result & 127u) == 0u);
    const __fp16 *__restrict__ sbuf = j->scatter_buf;
    for (int t = j->worker; t < j->rows; t += DENSE_WORKERS) {
        const int deg = j->tok_deg[t];
        const unsigned short *__restrict__ edges = j->tok_edge + t * deg_stride;
        const float *__restrict__ probs = j->tok_prob + t * deg_stride;
        HVX_UVector *__restrict__ out = (HVX_UVector *)(j->result + (size_t)t * HIDDEN);
        HVX_Vector *__restrict__ aout = out_aligned ? (HVX_Vector *)(j->result + (size_t)t * HIDDEN) : NULL;
        if (deg == 0) {
            for (int c = 0; c < HIDDEN / 32; ++c) out[c] = zero;
            continue;
        }
        for (int c0 = 0; c0 < HIDDEN / 64; c0 += 8) {
            HVX_Vector a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            HVX_Vector a4 = zero, a5 = zero, a6 = zero, a7 = zero;
            HVX_Vector b0 = zero, b1 = zero, b2 = zero, b3 = zero;
            HVX_Vector b4 = zero, b5 = zero, b6 = zero, b7 = zero;
            for (int k = 0; k < deg; ++k) {
                union { float f; int i; } up = {.f = probs[k]};
                const HVX_Vector vp = Q6_V_vsplat_R(up.i);
                const HVX_Vector *__restrict__ src = (const HVX_Vector *)(sbuf + (size_t)edges[k] * HIDDEN) + c0;
                HVX_VectorPair f;
                f = Q6_Wsf_vcvt_Vhf(src[0]); a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b0 = Q6_Vsf_vadd_VsfVsf(b0, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[1]); a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b1 = Q6_Vsf_vadd_VsfVsf(b1, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[2]); a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b2 = Q6_Vsf_vadd_VsfVsf(b2, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[3]); a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b3 = Q6_Vsf_vadd_VsfVsf(b3, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[4]); a4 = Q6_Vsf_vadd_VsfVsf(a4, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b4 = Q6_Vsf_vadd_VsfVsf(b4, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[5]); a5 = Q6_Vsf_vadd_VsfVsf(a5, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b5 = Q6_Vsf_vadd_VsfVsf(b5, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[6]); a6 = Q6_Vsf_vadd_VsfVsf(a6, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b6 = Q6_Vsf_vadd_VsfVsf(b6, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
                f = Q6_Wsf_vcvt_Vhf(src[7]); a7 = Q6_Vsf_vadd_VsfVsf(a7, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(f), vp)); b7 = Q6_Vsf_vadd_VsfVsf(b7, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(f), vp));
            }
            HVX_VectorPair o0 = Q6_W_vshuff_VVR(b0, a0, -4);
            HVX_VectorPair o1 = Q6_W_vshuff_VVR(b1, a1, -4);
            HVX_VectorPair o2 = Q6_W_vshuff_VVR(b2, a2, -4);
            HVX_VectorPair o3 = Q6_W_vshuff_VVR(b3, a3, -4);
            HVX_VectorPair o4 = Q6_W_vshuff_VVR(b4, a4, -4);
            HVX_VectorPair o5 = Q6_W_vshuff_VVR(b5, a5, -4);
            HVX_VectorPair o6 = Q6_W_vshuff_VVR(b6, a6, -4);
            HVX_VectorPair o7 = Q6_W_vshuff_VVR(b7, a7, -4);
            if (aout) {
                HVX_Vector *d = aout + 2 * c0;
                d[0] = Q6_V_lo_W(o0); d[1] = Q6_V_hi_W(o0); d[2] = Q6_V_lo_W(o1); d[3] = Q6_V_hi_W(o1);
                d[4] = Q6_V_lo_W(o2); d[5] = Q6_V_hi_W(o2); d[6] = Q6_V_lo_W(o3); d[7] = Q6_V_hi_W(o3);
                d[8] = Q6_V_lo_W(o4); d[9] = Q6_V_hi_W(o4); d[10] = Q6_V_lo_W(o5); d[11] = Q6_V_hi_W(o5);
                d[12] = Q6_V_lo_W(o6); d[13] = Q6_V_hi_W(o6); d[14] = Q6_V_lo_W(o7); d[15] = Q6_V_hi_W(o7);
            } else {
                HVX_UVector *d = out + 2 * c0;
                d[0] = Q6_V_lo_W(o0); d[1] = Q6_V_hi_W(o0); d[2] = Q6_V_lo_W(o1); d[3] = Q6_V_hi_W(o1);
                d[4] = Q6_V_lo_W(o2); d[5] = Q6_V_hi_W(o2); d[6] = Q6_V_lo_W(o3); d[7] = Q6_V_hi_W(o3);
                d[8] = Q6_V_lo_W(o4); d[9] = Q6_V_hi_W(o4); d[10] = Q6_V_lo_W(o5); d[11] = Q6_V_hi_W(o5);
                d[12] = Q6_V_lo_W(o6); d[13] = Q6_V_hi_W(o6); d[14] = Q6_V_lo_W(o7); d[15] = Q6_V_hi_W(o7);
            }
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const unsigned char *gate_up_buf;
    unsigned char *mid_buf;
    int r_tiles, rt, worker;
    QstreamToken *done;
} MoeSiluJob;

static void moe_silu_worker(void *opaque) {
    MoeSiluJob *j = opaque;
    const int rt = j->rt;
    const int rt_cnt = j->r_tiles;
    // Exactly 2 column tiles per worker for WIDTH=512 (16 tiles / 8 workers).
    for (int c = j->worker; c < WIDTH / 32; c += DENSE_WORKERS) {
        const HVX_Vector *gp = (const HVX_Vector *)(j->gate_up_buf + (size_t)(c * rt_cnt + rt) * 2048);
        const HVX_Vector *up = (const HVX_Vector *)(j->gate_up_buf + (size_t)((16 + c) * rt_cnt + rt) * 2048);
        HVX_Vector *mp = (HVX_Vector *)(j->mid_buf + (size_t)(rt * 16 + c) * 2048);
        for (int p = 0; p < 16; ++p) {
            const HVX_VectorPair ga = Q6_Wsf_vcvt_Vhf(gp[p]);
            const HVX_VectorPair ua = Q6_Wsf_vcvt_Vhf(up[p]);
            const HVX_Vector lo = silu_mul(Q6_V_lo_W(ga), Q6_V_lo_W(ua));
            const HVX_Vector hi = silu_mul(Q6_V_hi_W(ga), Q6_V_hi_W(ua));
            mp[p] = Q6_Vhf_vcvt_VsfVsf(lo, hi);
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const float *input;
    const float *sgate_w;
    __fp16 *in_fp16;
    unsigned short *seq_toks;
    float *shexp_probs;
    int rows, worker;
    QstreamToken *done;
} MoeShexpGateJob;

static void moe_shexp_gate_worker(void *opaque) {
    MoeShexpGateJob *j = opaque;
    const HVX_UVector *g = (const HVX_UVector *)j->sgate_w;
    for (int r = j->worker; r < j->rows; r += DENSE_WORKERS) {
        const HVX_UVector *x = (const HVX_UVector *)(j->input + (size_t)r * HIDDEN);
        HVX_Vector acc = Q6_V_vzero();
        if (j->in_fp16) {
            HVX_Vector *hd = (HVX_Vector *)(j->in_fp16 + (size_t)r * HIDDEN);
            for (int c = 0; c < HIDDEN / 64; ++c) {
                const HVX_Vector x0 = x[2 * c];
                const HVX_Vector x1 = x[2 * c + 1];
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(x0, g[2 * c]));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(x1, g[2 * c + 1]));
                hd[c] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(x0, x1));
            }
        } else {
            for (int c = 0; c < HIDDEN / 32; ++c)
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(x[c], g[c]));
        }
        const float dot = hsum_sf(acc);
        j->shexp_probs[r] = 1.f / (1.f + expf(-dot));
        j->seq_toks[r] = (unsigned short)r;
    }
    qstream_token_done(j->done);
}

static int moe_prefill_impl(remote_handle64 h, HmxMemory *mem,
                            int res_fd, int res_bytes, int stage_bank,
                            const int *res_dirty, int nrdirty,
                            const int *stage_dirty, int nsdirty,
                            const int *slot_map, const int *route, const float *prob,
                            int rows, int hmx_min,
                            int shexp_arena, int shexp_off,
                            int sgate_arena, int sgate_off,
                            const float *input, float *result,
                            int64 *stats) {
    if (!mem)
        return 22;
    if (stage_bank >= 0 && !mem->stage[stage_bank].base)
        return 22;
    const int shexp_qtype = mem->shexp_q4 ? HMX_QTYPE_Q4_0 : HMX_QTYPE_Q2_K;
    const size_t shexp_matrix_bytes = dense_weight_bytes(shexp_qtype, HIDDEN, WIDTH);
    if (shexp_arena >= 0) {
        if (shexp_arena >= HMX_MAX_ARENAS || !mem->arenas[shexp_arena].base ||
            sgate_arena < 0 || sgate_arena >= HMX_MAX_ARENAS || !mem->arenas[sgate_arena].base ||
            shexp_off < 0 || (shexp_off & 127) ||
            (size_t)shexp_off + 3 * shexp_matrix_bytes > (size_t)mem->arenas[shexp_arena].bytes ||
            sgate_off < 0 || (sgate_off & 127) ||
            (size_t)sgate_off + HIDDEN * sizeof(float) > (size_t)mem->arenas[sgate_arena].bytes)
            return 22;
    }
    if (!mem->moe_scratch) {
        mem->moe_scratch = memalign(128, sizeof(MoeScratch));
        if (!mem->moe_scratch)
            return 12;
        memset(mem->moe_scratch, 0, sizeof(MoeScratch));
    }
    MoeScratch *sc = (MoeScratch *)mem->moe_scratch;
    if (!sc->buf_tried) {
        sc->buf_tried = 1;
        sc->in_fp16 = (__fp16 *)memalign(128, (size_t)MOE_MAX_ROWS * HIDDEN * sizeof(__fp16));
        sc->scatter_buf = (__fp16 *)memalign(128, (size_t)MOE_MAX_ROWS * (TOP + 1) * HIDDEN * sizeof(__fp16));
    }

    void *res_slab = HAP_mmap(NULL, res_bytes, HAP_PROT_READ, 0, res_fd, 0);
    if (!res_slab || res_slab == (void *)-1)
        return 12;

    int rc = 0;
    const int res_cap = res_bytes / PANEL_EXPERT;
    for (int i = 0; i < nrdirty; ) {
        const int r0 = res_dirty[i];
        if ((unsigned)r0 >= (unsigned)res_cap) { rc = 22; goto cleanup; }
        int j = i + 1;
        while (j < nrdirty && res_dirty[j] == res_dirty[j - 1] + 1 && (unsigned)res_dirty[j] < (unsigned)res_cap)
            ++j;
        rc = qurt_mem_cache_clean((qurt_addr_t)((unsigned char *)res_slab + (size_t)r0 * PANEL_EXPERT),
                                  (qurt_size_t)((size_t)(j - i) * PANEL_EXPERT),
                                  QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        if (rc) goto cleanup;
        i = j;
    }
    const int stage_cap = stage_bank >= 0 ? mem->stage[stage_bank].bytes / PANEL_EXPERT : 0;
    unsigned char *stage_base = stage_bank >= 0 ? mem->stage[stage_bank].base : NULL;
    // At threshold 1 every staged weight is read only by UDMA into VTCM.
    // No CPU/HVX load may use this bank until its deferred invalidation.
    const int dma_only = mem->dma_stage && hmx_min == 1;
    if (stage_bank >= 0 && !dma_only && mem->stage_pending_inv[stage_bank]) {
        rc = qurt_mem_cache_clean((qurt_addr_t)stage_base, mem->stage[stage_bank].bytes,
                                  QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        if (rc) goto cleanup;
        mem->stage_pending_inv[stage_bank] = 0;
    }
    for (int i = 0; i < nsdirty; ) {
        const int s0 = stage_dirty[i];
        if (stage_bank < 0 || (unsigned)s0 >= (unsigned)stage_cap) { rc = 22; goto cleanup; }
        int j = i + 1;
        while (j < nsdirty && stage_dirty[j] == stage_dirty[j - 1] + 1 && (unsigned)stage_dirty[j] < (unsigned)stage_cap)
            ++j;
        if (dma_only) mem->stage_pending_inv[stage_bank] = 1;
        else rc = qurt_mem_cache_clean((qurt_addr_t)(stage_base + (size_t)s0 * PANEL_EXPERT),
                                       (qurt_size_t)((size_t)(j - i) * PANEL_EXPERT),
                                       QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        if (rc) goto cleanup;
        i = j;
    }

    for (int e = 0; e < EXPERTS; ++e) {
        const int s = slot_map[e];
        if (s >= 0) {
            if (s >= res_cap) { rc = 22; goto cleanup; }
            sc->w_ptr[e] = (const unsigned char *)res_slab + (size_t)s * PANEL_EXPERT;
        } else if (s > -1000000) {
            const int st = -s - 1;
            if (stage_bank < 0 || st >= stage_cap) { rc = 22; goto cleanup; }
            sc->w_ptr[e] = stage_base + (size_t)st * PANEL_EXPERT;
        } else {
            sc->w_ptr[e] = NULL;
        }
    }

    memset(sc->freq, 0, sizeof(sc->freq));
    for (int t = 0; t < rows; ++t) {
        const int base = t * TOP;
        for (int j = 0; j < TOP; ++j) {
            const int e = route[base + j];
            if ((unsigned)e >= EXPERTS || !sc->w_ptr[e]) { rc = 22; goto cleanup; }
            for (int k = 0; k < j; ++k)
                if (route[base + k] == e) { rc = 22; goto cleanup; }
            ++sc->freq[e];
        }
    }
    int cur_off = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        sc->offsets[e] = cur_off;
        sc->cursor[e] = cur_off;
        cur_off += sc->freq[e];
    }
    for (int t = 0; t < rows; ++t) {
        const int base = t * TOP;
        for (int j = 0; j < TOP; ++j) {
            const int e = route[base + j];
            const int pos = sc->cursor[e]++;
            sc->toks[pos] = (unsigned short)t;
            sc->probs[pos] = prob[base + j];
        }
    }

    QstreamPool pool = qstream_moe_pool(h);
    const int use_deferred = (sc->scatter_buf != NULL && hmx_min == 1);
    const int fuse_fp16_sg = (use_deferred && shexp_arena >= 0 && sc->in_fp16 != NULL);
    if (!fuse_fp16_sg && (!use_deferred || sc->in_fp16)) {
        MoeZeroJob zjobs[DENSE_WORKERS];
        QstreamToken zdone;
        qstream_token_init(pool, &zdone, DENSE_WORKERS);
        const size_t total_vecs = (size_t)rows * (HIDDEN / 32);
        for (int i = 0; i < DENSE_WORKERS; ++i) {
            zjobs[i] = (MoeZeroJob){result, input, sc->in_fp16, rows, use_deferred, total_vecs, i, &zdone};
            if (qstream_submit(pool, (worker_pool_job_t){moe_zero_worker, zjobs + i}))
                moe_zero_worker(zjobs + i);
        }
        qstream_token_wait(&zdone);
    }

    QstreamToken sgdone;
    MoeShexpGateJob sgjobs[DENSE_WORKERS];
    if (shexp_arena >= 0) {
        const float *sgate_w = (const float *)(mem->arenas[sgate_arena].base + sgate_off);
        qstream_token_init(pool, &sgdone, DENSE_WORKERS);
        for (int i = 0; i < DENSE_WORKERS; ++i) {
            sgjobs[i] = (MoeShexpGateJob){input, sgate_w, fuse_fp16_sg ? sc->in_fp16 : NULL, sc->seq_toks, sc->shexp_probs, rows, i, &sgdone};
            if (qstream_submit(pool, (worker_pool_job_t){moe_shexp_gate_worker, sgjobs + i}))
                moe_shexp_gate_worker(sgjobs + i);
        }
    }

    int n_hot = 0, n_cold = 0, hmx_edges = 0, hvx_edges = 0;
    for (int e = 0; e < EXPERTS; ++e) {
        const int f = sc->freq[e];
        if (!f) continue;
        if (f >= hmx_min) {
            hmx_edges += f;
            for (int r0 = 0; r0 < f; r0 += 128) {
                const int cnt = f - r0 < 128 ? f - r0 : 128;
                sc->hot[n_hot++] = (MoeHotBatch){
                    sc->w_ptr[e], sc->toks + sc->offsets[e] + r0, sc->probs + sc->offsets[e] + r0, cnt, HMX_QTYPE_Q2_K};
            }
        } else {
            sc->cold_w[n_cold] = sc->w_ptr[e];
            sc->cold_off[n_cold] = sc->offsets[e];
            sc->cold_cnt[n_cold] = f;
            hvx_edges += f;
            ++n_cold;
        }
    }
    if (shexp_arena >= 0) {
        qstream_token_wait(&sgdone);
        const unsigned char *sw = mem->arenas[shexp_arena].base + shexp_off;
        for (int r0 = 0; r0 < rows; r0 += 128) {
            const int cnt = rows - r0 < 128 ? rows - r0 : 128;
            sc->hot[n_hot++] = (MoeHotBatch){sw, sc->seq_toks + r0, sc->shexp_probs + r0, cnt, shexp_qtype};
        }
    }
    __fp16 *sbuf = (use_deferred && n_cold == 0 && n_hot > 0) ? sc->scatter_buf : NULL;
    if (use_deferred && !sbuf) {
        MoeZeroJob zjobs[DENSE_WORKERS];
        QstreamToken zdone;
        qstream_token_init(pool, &zdone, DENSE_WORKERS);
        const size_t total_vecs = (size_t)rows * (HIDDEN / 32);
        for (int i = 0; i < DENSE_WORKERS; ++i) {
            zjobs[i] = (MoeZeroJob){result, input, NULL, rows, 0, total_vecs, i, &zdone};
            if (qstream_submit(pool, (worker_pool_job_t){moe_zero_worker, zjobs + i}))
                moe_zero_worker(zjobs + i);
        }
        qstream_token_wait(&zdone);
    }
    if (sbuf) {
        memset(sc->tok_deg, 0, (size_t)rows);
        int e_off = 0;
        const int deg_stride = TOP + 1;
        for (int hi = 0; hi < n_hot; ++hi) {
            sc->hot_edge_base[hi] = e_off;
            const MoeHotBatch *hb = &sc->hot[hi];
            for (int r = 0; r < hb->cnt; ++r) {
                const int tok = hb->toks[r];
                const int k = sc->tok_deg[tok]++;
                sc->tok_edge[tok * deg_stride + k] = (unsigned short)(e_off + r);
                sc->tok_prob[tok * deg_stride + k] = hb->probs[r];
            }
            e_off += hb->cnt;
        }
    }

    // Select a bounded partial cache.  The current model routes every token
    // to TOP distinct experts, so a token-frequency ranking is intentionally
    // stable here; retaining the first rows also keeps the cache-index map
    // deterministic for the exact-output checks.  The implementation leaves
    // room for a frequency-ranked policy once route skew is measured.
    int act_cache_rows = 0;
    memset(sc->act_slot, -1, sizeof(sc->act_slot));
#if QSTREAM_MOE_ACT_CACHE
    if (n_hot > 0 && !mem->moe_act_cache_disabled) {
        act_cache_rows = rows < MOE_ACT_CACHE_MAX_ROWS ? rows : MOE_ACT_CACHE_MAX_ROWS;
        for (int i = 0; i < act_cache_rows; ++i) {
            sc->act_tokens[i] = (unsigned short)i;
            sc->act_slot[i] = i;
        }
    }
    fprintf(stderr, "moe_act_cache plan rows=%d capacity=%d hot=%d disabled=%d selected=%d\n",
            rows, MOE_ACT_CACHE_MAX_ROWS, n_hot, mem->moe_act_cache_disabled, act_cache_rows);
#endif

    uint64_t hmx_us = 0, hvx_us = 0;
    if (n_hot > 0) {
        const uint64_t t_hmx = HAP_perf_get_time_us();
        const int a_bytes = 512 * 1024;
        const int gu_bytes = 256 * 1024;
        const int mid_bytes = 128 * 1024;
        const int down_bytes = 512 * 1024;
        const int raw_bytes = shexp_arena >= 0 && mem->shexp_q4 ? (int)shexp_matrix_bytes : PANEL_MATRIX;
        const int bank_bytes = 2048 * 1024;
        const int base_vtcm = a_bytes + gu_bytes + mid_bytes + down_bytes + 2 * raw_bytes + 2 * bank_bytes + 8192;
        const int cache_bytes = act_cache_rows * HIDDEN * (int)sizeof(__fp16);
        const int total_vtcm = base_vtcm + cache_bytes;
        rc = reserve(mem, (void *)(uintptr_t)h, total_vtcm);
        if (rc && act_cache_rows > 0) {
            // Older v81 configurations may expose less VTCM than the newer
            // parts.  A failed resize releases the previous HMX allocation,
            // so retry the smaller layout once and remember the cache limit.
            // Otherwise every subsequent layer/chunk would repeat the
            // expensive release/acquire cycle before falling back.
            mem->moe_act_cache_disabled = 1;
            fprintf(stderr, "moe_act_cache unavailable rows=%d requested_vtcm=%d rc=%d\n",
                    act_cache_rows, total_vtcm, rc);
            act_cache_rows = 0;
            memset(sc->act_slot, -1, sizeof(sc->act_slot));
            rc = reserve(mem, (void *)(uintptr_t)h, base_vtcm);
        }
        if (rc) goto cleanup;
        if (act_cache_rows > 256)
            fprintf(stderr, "moe_act_cache enabled rows=%d bytes=%d vtcm=%d\n",
                    act_cache_rows, cache_bytes, total_vtcm);

        compute_res_hmx_mutex_t mutex = {0};
        const int modern = HAP_compute_res_hmx_lock(mem->id) != 0;
        if (modern && (rc = HAP_compute_res_hmx_lock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex, 100000)))
            goto cleanup;
        if (modern) mutex.lock(mutex.mutex);
        qurt_hvx_unlock();

        unsigned char *a_buf = mem->base;
        unsigned char *gate_up_buf = a_buf + a_bytes;
        unsigned char *mid_buf = gate_up_buf + gu_bytes;
        unsigned char *down_out_buf = mid_buf + mid_bytes;
        unsigned char *raw_q2[2] = {down_out_buf + down_bytes, down_out_buf + down_bytes + raw_bytes};
        unsigned char *w_banks[2] = {raw_q2[1] + raw_bytes, raw_q2[1] + raw_bytes + bank_bytes};
        unsigned char *tail = w_banks[1] + bank_bytes;
        __fp16 *act_cache = act_cache_rows > 0 ? (__fp16 *)tail : NULL;
        tail += (size_t)act_cache_rows * HIDDEN * sizeof(__fp16);
        __fp16 *scale = (__fp16 *)tail;
        for (int j = 0; j < 128; ++j) scale[j] = (j < 64 && !(j & 1)) ? 1.f : 0.f;
        qurt_hvx_unlock();

        if (act_cache_rows > 0) {
            QstreamToken cache_done;
            MoeActCacheJob cache_jobs[DENSE_WORKERS];
            qstream_token_init(pool, &cache_done, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                cache_jobs[w] = (MoeActCacheJob){input, act_cache, sc->act_tokens,
                                                  act_cache_rows, w, &cache_done};
                if (qstream_submit(pool, (worker_pool_job_t){moe_act_cache_worker, cache_jobs + w}))
                    moe_act_cache_worker(cache_jobs + w);
            }
            qstream_token_wait(&cache_done);
        }
        hexagon_udma_descriptor_type0_t dma __attribute__((aligned(128)));

        QstreamToken edone;
        MoeStageWorkerJob wjobs[DENSE_WORKERS];
        MoeSiluJob sjobs[DENSE_WORKERS];

        moe_dma_start(&dma, sc->hot[0].w, raw_q2[0], (int)dense_weight_bytes(sc->hot[0].qtype, HIDDEN, WIDTH));
        if (moe_dma_wait(&dma)) { rc = 5; goto cleanup_hmx; }
        const int first_matrix_bytes = (int)dense_weight_bytes(sc->hot[0].qtype, HIDDEN, WIDTH);
        moe_dma_start(&dma, sc->hot[0].w + first_matrix_bytes, raw_q2[1], first_matrix_bytes);

        const int pad0 = (sc->hot[0].cnt + 31) & ~31;
        qstream_token_init(pool, &edone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            wjobs[w] = (MoeStageWorkerJob){NULL, &sc->hot[0], down_out_buf, a_buf, raw_q2[0], w_banks[0],
                                           input, result, 0, pad0, HIDDEN, w, &edone, sc->hot[0].qtype,
                                           act_cache, sc->act_slot, sc->in_fp16, sbuf, 0};
            if (qstream_submit(pool, (worker_pool_job_t){moe_stage_worker, wjobs + w}))
                moe_stage_worker(wjobs + w);
        }

        int prev_r_tiles = 0;
        for (int hi = 0; hi < n_hot; ++hi) {
            const MoeHotBatch *cur = &sc->hot[hi];
            const MoeHotBatch *prev = hi > 0 ? &sc->hot[hi - 1] : NULL;
            const MoeHotBatch *nxt = hi + 1 < n_hot ? &sc->hot[hi + 1] : NULL;
            const int r_tiles = ((cur->cnt + 31) & ~31) / 32;
            const int gb = hi & 1, ub = gb ^ 1;
            const int cur_bytes = (int)dense_weight_bytes(cur->qtype, HIDDEN, WIDTH);
            const int nxt_bytes = nxt ? (int)dense_weight_bytes(nxt->qtype, HIDDEN, WIDTH) : 0;

            // Stage A: GATE(hi) on HMX || scatter(hi-1) + expand UP(hi) on HVX || DMA DOWN(hi)
            qstream_token_wait(&edone);
            if (moe_dma_wait(&dma)) { rc = 5; goto cleanup_hmx; }
            moe_dma_start(&dma, cur->w + 2 * cur_bytes, raw_q2[gb], cur_bytes);
            qstream_token_init(pool, &edone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                wjobs[w] = (MoeStageWorkerJob){prev, NULL, down_out_buf, a_buf, raw_q2[ub], w_banks[ub],
                                               input, result, prev_r_tiles, 0, HIDDEN, w, &edone, cur->qtype,
                                               act_cache, sc->act_slot, sc->in_fp16, sbuf, hi > 0 ? sc->hot_edge_base[hi - 1] : 0};
                if (qstream_submit(pool, (worker_pool_job_t){moe_stage_worker, wjobs + w}))
                    moe_stage_worker(wjobs + w);
            }
            Q6_bias_mxmem2_A(scale);
            for (int i = 0; i < 16; ++i) {
                const unsigned char *w = w_banks[gb] + (size_t)i * HIDDEN * 64;
                for (int rt = 0; rt < r_tiles; ++rt)
                    hmx_matmul_tile_nobias(a_buf + (size_t)rt * HIDDEN * 64, w,
                                           gate_up_buf + (size_t)(i * r_tiles + rt) * 2048, HIDDEN * 64);
            }

            // Stage B: UP(hi) on HMX || expand DOWN(hi) on HVX || DMA GATE(hi+1)
            qstream_token_wait(&edone);
            if (moe_dma_wait(&dma)) { rc = 5; goto cleanup_hmx; }
            if (nxt) moe_dma_start(&dma, nxt->w, raw_q2[ub], nxt_bytes);
            qstream_token_init(pool, &edone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                wjobs[w] = (MoeStageWorkerJob){NULL, NULL, down_out_buf, a_buf, raw_q2[gb], w_banks[gb],
                                               input, result, 0, 0, WIDTH, w, &edone, cur->qtype,
                                               act_cache, sc->act_slot, sc->in_fp16, sbuf, sc->hot_edge_base[n_hot - 1]};
                if (qstream_submit(pool, (worker_pool_job_t){moe_stage_worker, wjobs + w}))
                    moe_stage_worker(wjobs + w);
            }
            Q6_bias_mxmem2_A(scale);
            for (int i = 0; i < 16; ++i) {
                const unsigned char *w = w_banks[ub] + (size_t)i * HIDDEN * 64;
                for (int rt = 0; rt < r_tiles; ++rt)
                    hmx_matmul_tile_nobias(a_buf + (size_t)rt * HIDDEN * 64, w,
                                           gate_up_buf + (size_t)((16 + i) * r_tiles + rt) * 2048, HIDDEN * 64);
            }

            // Stage C: rt-pipelined exact SiLU -> DOWN(hi, rt) on HMX || SiLU(rt+1) on HVX (final rt overlaps gather+expand GATE(hi+1)).
            qstream_token_wait(&edone);
            qstream_token_init(pool, &edone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                sjobs[w] = (MoeSiluJob){gate_up_buf, mid_buf, r_tiles, 0, w, &edone};
                if (qstream_submit(pool, (worker_pool_job_t){moe_silu_worker, sjobs + w}))
                    moe_silu_worker(sjobs + w);
            }
            for (int rt = 0; rt < r_tiles; ++rt) {
                qstream_token_wait(&edone);
                if (rt + 1 < r_tiles) {
                    qstream_token_init(pool, &edone, DENSE_WORKERS);
                    for (int w = 0; w < DENSE_WORKERS; ++w) {
                        sjobs[w] = (MoeSiluJob){gate_up_buf, mid_buf, r_tiles, rt + 1, w, &edone};
                        if (qstream_submit(pool, (worker_pool_job_t){moe_silu_worker, sjobs + w}))
                            moe_silu_worker(sjobs + w);
                    }
                } else if (nxt) {
                    if (moe_dma_wait(&dma)) { rc = 5; goto cleanup_hmx; }
                    moe_dma_start(&dma, nxt->w + nxt_bytes, raw_q2[gb], nxt_bytes);
                    const int nxt_pad = (nxt->cnt + 31) & ~31;
                    qstream_token_init(pool, &edone, DENSE_WORKERS);
                    for (int w = 0; w < DENSE_WORKERS; ++w) {
                        wjobs[w] = (MoeStageWorkerJob){NULL, nxt, down_out_buf, a_buf, raw_q2[ub], w_banks[ub],
                                                       input, result, 0, nxt_pad, HIDDEN, w, &edone, nxt->qtype,
                                                       act_cache, sc->act_slot, sc->in_fp16, sbuf, sc->hot_edge_base[n_hot - 1]};
                        if (qstream_submit(pool, (worker_pool_job_t){moe_stage_worker, wjobs + w}))
                            moe_stage_worker(wjobs + w);
                    }
                }
                Q6_bias_mxmem2_A(scale);
                const unsigned char *m_rt = mid_buf + (size_t)rt * WIDTH * 64;
                for (int i = 0; i < 64; ++i) {
                    hmx_matmul_tile_nobias(m_rt, w_banks[gb] + (size_t)i * WIDTH * 64,
                                           down_out_buf + (size_t)(i * r_tiles + rt) * 2048, WIDTH * 64);
                }
            }
            prev_r_tiles = r_tiles;
        }

        // Epilogue: scatter-add final hot sub-batch.
        qstream_token_init(pool, &edone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            wjobs[w] = (MoeStageWorkerJob){&sc->hot[n_hot - 1], NULL, down_out_buf, a_buf, NULL, NULL,
                                           input, result, prev_r_tiles, 0, 0, w, &edone, HMX_QTYPE_Q2_K,
                                           act_cache, sc->act_slot, sc->in_fp16, sbuf, sc->hot_edge_base[n_hot - 1]};
            if (qstream_submit(pool, (worker_pool_job_t){moe_stage_worker, wjobs + w}))
                moe_stage_worker(wjobs + w);
        }
        qstream_token_wait(&edone);
        if (sbuf) {
            MoeScatterReduceJob rjobs[DENSE_WORKERS];
            qstream_token_init(pool, &edone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                rjobs[w] = (MoeScatterReduceJob){sbuf, sc->tok_edge, sc->tok_prob, sc->tok_deg, result, rows, w, &edone};
                if (qstream_submit(pool, (worker_pool_job_t){moe_scatter_reduce_worker, rjobs + w}))
                    moe_scatter_reduce_worker(rjobs + w);
            }
            qstream_token_wait(&edone);
        }

cleanup_hmx:
        qstream_queue_drain(mem->schedule);
        if (modern) mutex.unlock(mutex.mutex);
        if (modern) HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex);
        else HAP_compute_res_hmx_unlock(mem->id);
        if (rc) goto cleanup;
        hmx_us = HAP_perf_get_time_us() - t_hmx;
    }

    if (n_cold > 0) {
        const uint64_t t_hvx = HAP_perf_get_time_us();
        rc = qstream_hvx_cold_batch(h, sc->cold_w, sc->cold_off, sc->cold_cnt, n_cold, sc->toks, sc->probs,
                                    input, result);
        hvx_us = HAP_perf_get_time_us() - t_hvx;
    }

    stats[0] = n_hot;
    stats[1] = hmx_edges;
    stats[2] = n_cold;
    stats[3] = hvx_edges;
    stats[4] = (int64)hmx_us;
    stats[5] = (int64)hvx_us;

cleanup:
    qstream_queue_drain(mem->schedule);
    HAP_munmap(res_slab, res_bytes);
    return rc;
}

int qstream_moe_prefill(remote_handle64 h, int res_fd, int res_bytes, int stage_bank,
                        const int *res_dirty, int nrdirty,
                        const int *stage_dirty, int nsdirty,
                        const int *slot_map, int nslot,
                        const int *route, int nroute,
                        const float *prob, int nprob,
                        int rows, int hmx_min,
                        int shexp_arena, int shexp_off,
                        int sgate_arena, int sgate_off,
                        const float *input, int nx,
                        float *result, int ny,
                        int64 *stats, int nstats) {
    if (res_fd < 0 || res_bytes < TOP * PANEL_EXPERT || res_bytes > FD_BLOCK_SLOTS * PANEL_EXPERT ||
        (res_bytes % PANEL_EXPERT) || stage_bank < -1 || stage_bank > 1 ||
        nrdirty < 0 || nrdirty > EXPERTS || nsdirty < 0 || nsdirty > EXPERTS ||
        !slot_map || nslot != EXPERTS || !route || nroute != rows * TOP ||
        !prob || nprob != rows * TOP || rows < 1 || rows > MOE_MAX_ROWS || hmx_min < 1 ||
        !input || nx != rows * HIDDEN || !result || ny != rows * HIDDEN || !stats || nstats != 6)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    return moe_prefill_impl(h, mem, res_fd, res_bytes, stage_bank, res_dirty, nrdirty, stage_dirty, nsdirty,
                            slot_map, route, prob, rows, hmx_min, shexp_arena, shexp_off, sgate_arena, sgate_off,
                            input, result, stats);
}

int qstream_moe_prefill_state(remote_handle64 h, int res_fd, int res_bytes, int stage_bank,
                              const int *res_dirty, int nrdirty,
                              const int *stage_dirty, int nsdirty,
                              const int *slot_map, int nslot,
                              const int *route, int nroute,
                              const float *prob, int nprob,
                              int rows, int hmx_min,
                              int shexp_arena, int shexp_off,
                              int sgate_arena, int sgate_off,
                              int state_arena, int state_off_in, int state_off_out,
                              int64 *stats, int nstats) {
    if (res_fd < 0 || res_bytes < TOP * PANEL_EXPERT || res_bytes > FD_BLOCK_SLOTS * PANEL_EXPERT ||
        (res_bytes % PANEL_EXPERT) || stage_bank < -1 || stage_bank > 1 ||
        nrdirty < 0 || nrdirty > EXPERTS || nsdirty < 0 || nsdirty > EXPERTS ||
        !slot_map || nslot != EXPERTS || !route || nroute != rows * TOP ||
        !prob || nprob != rows * TOP || rows < 1 || rows > MOE_MAX_ROWS || hmx_min < 1 ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        state_off_in < 0 || (state_off_in & 127) || state_off_out < 0 || (state_off_out & 127) ||
        !stats || nstats != 6)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[state_arena].base)
        return 22;
    const size_t st_bytes = (size_t)mem->arenas[state_arena].bytes;
    if ((size_t)state_off_in + (size_t)rows * HIDDEN * sizeof(float) > st_bytes ||
        (size_t)state_off_out + (size_t)rows * HIDDEN * sizeof(float) > st_bytes)
        return 22;
    const float *input = (const float *)(mem->arenas[state_arena].base + state_off_in);
    float *result = (float *)(mem->arenas[state_arena].base + state_off_out);
    return moe_prefill_impl(h, mem, res_fd, res_bytes, stage_bank, res_dirty, nrdirty, stage_dirty, nsdirty,
                            slot_map, route, prob, rows, hmx_min, shexp_arena, shexp_off, sgate_arena, sgate_off,
                            input, result, stats);
}

#else
int qstream_moe_prefill(remote_handle64 h, int res_fd, int res_bytes, int stage_bank,
                        const int *res_dirty, int nrdirty,
                        const int *stage_dirty, int nsdirty,
                        const int *slot_map, int nslot,
                        const int *route, int nroute,
                        const float *prob, int nprob,
                        int rows, int hmx_min,
                        int shexp_arena, int shexp_off,
                        int sgate_arena, int sgate_off,
                        const float *input, int nx,
                        float *result, int ny,
                        int64 *stats, int nstats) {
    (void)h; (void)res_fd; (void)res_bytes; (void)stage_bank;
    (void)res_dirty; (void)nrdirty; (void)stage_dirty; (void)nsdirty;
    (void)slot_map; (void)nslot; (void)route; (void)nroute;
    (void)prob; (void)nprob; (void)rows; (void)hmx_min;
    (void)shexp_arena; (void)shexp_off; (void)sgate_arena; (void)sgate_off;
    (void)input; (void)nx; (void)result; (void)ny;
    (void)stats; (void)nstats;
    return 95;
}
int qstream_moe_prefill_state(remote_handle64 h, int res_fd, int res_bytes, int stage_bank,
                              const int *res_dirty, int nrdirty,
                              const int *stage_dirty, int nsdirty,
                              const int *slot_map, int nslot,
                              const int *route, int nroute,
                              const float *prob, int nprob,
                              int rows, int hmx_min,
                              int shexp_arena, int shexp_off,
                              int sgate_arena, int sgate_off,
                              int state_arena, int state_off_in, int state_off_out,
                              int64 *stats, int nstats) {
    (void)h; (void)res_fd; (void)res_bytes; (void)stage_bank;
    (void)res_dirty; (void)nrdirty; (void)stage_dirty; (void)nsdirty;
    (void)slot_map; (void)nslot; (void)route; (void)nroute;
    (void)prob; (void)nprob; (void)rows; (void)hmx_min;
    (void)shexp_arena; (void)shexp_off; (void)sgate_arena; (void)sgate_off;
    (void)state_arena; (void)state_off_in; (void)state_off_out;
    (void)stats; (void)nstats;
    return 95;
}
#endif
#endif
