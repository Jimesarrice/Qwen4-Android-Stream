// Fused DSP HMX + HVX QSA Flash Attention (Br=64, Bc=256, DK=DV=256, G=8) + attn_output prefill kernel.
// Included inside hmx.c after gdn-prefill.inc.
#ifndef GQA_PREFILL_INC
#define GQA_PREFILL_INC

int qstream_gqa_kv_map(remote_handle64 h, int slot, int fd, int bytes) {
    if (slot < 0 || slot >= 10 || fd < 0 || bytes <= 0 || (bytes & 127))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || mem->gqa_kv[slot].base)
        return 22;
    void *p = HAP_mmap(NULL, bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (!p || p == (void *)-1)
        return 12;
    int rc = qurt_mem_cache_clean((qurt_addr_t)p, bytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    if (rc) {
        HAP_munmap(p, bytes);
        return rc;
    }
    mem->gqa_kv[slot].base = (unsigned char *)p;
    mem->gqa_kv[slot].bytes = bytes;
    mem->gqa_kv[slot].fd = fd;
    return 0;
}

int qstream_gqa_kv_unmap(remote_handle64 h, int slot) {
    if (slot < 0 || slot >= 10)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem)
        return 22;
    if (mem->gqa_kv[slot].base) {
        int rc = HAP_munmap(mem->gqa_kv[slot].base, mem->gqa_kv[slot].bytes);
        mem->gqa_kv[slot].base = NULL;
        mem->gqa_kv[slot].bytes = 0;
        mem->gqa_kv[slot].fd = 0;
        return rc;
    }
    return 0;
}

int qstream_gqa_qsa_map(remote_handle64 h, int slot, int fd, int bytes) {
    if (slot < 0 || slot >= 10 || fd < 0 || bytes <= 0 || (bytes & 127))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || mem->gqa_qsa[slot].base)
        return 22;
    void *p = HAP_mmap(NULL, bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (!p || p == (void *)-1)
        return 12;
    int rc = qurt_mem_cache_clean((qurt_addr_t)p, bytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    if (rc) {
        HAP_munmap(p, bytes);
        return rc;
    }
    mem->gqa_qsa[slot].base = (unsigned char *)p;
    mem->gqa_qsa[slot].bytes = bytes;
    mem->gqa_qsa[slot].fd = fd;
    return 0;
}

int qstream_gqa_qsa_unmap(remote_handle64 h, int slot) {
    if (slot < 0 || slot >= 10)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem)
        return 22;
    if (mem->gqa_qsa[slot].base) {
        int rc = HAP_munmap(mem->gqa_qsa[slot].base, mem->gqa_qsa[slot].bytes);
        mem->gqa_qsa[slot].base = NULL;
        mem->gqa_qsa[slot].bytes = 0;
        mem->gqa_qsa[slot].fd = 0;
        return rc;
    }
    return 0;
}

#if __HEXAGON_ARCH__ >= 81

#ifndef QSTREAM_GQA_UDMA_GATHER
#define QSTREAM_GQA_UDMA_GATHER 1
#endif

enum { GQA_BR = 64, GQA_BC = 256, GQA_RT = 16, GQA_CT = 8,
       GQA_DK = 256, GQA_G = 8, GQA_DATA_BYTES = 256, GQA_HEAD_BYTES = 260 };

// Infer a supported query grouping from the number of block descriptors.
// When two widths have the same descriptor count, their only block has the
// same valid queries. Keep the maximum VTCM allocation for padded Q loads.
static int gqa_query_rows(int rows, int nblocks) {
    if (rows < 1 || rows > 1024 || nblocks < 1) return 0;
    for (int br = GQA_BR; br >= 16; br /= 2)
        if ((rows + br - 1) / br == nblocks) return br;
    return 0;
}

typedef struct {
    __fp16 q_tiles[GQA_RT * 8 * 1024];       // 256 KiB
    __fp16 o_tiles[2][GQA_RT * 8 * 1024];    // 512 KiB
    __fp16 k_tiles[2][GQA_CT * 8 * 1024];    // 256 KiB, QK double buffer
    __fp16 v_tiles[3][GQA_CT * 8 * 1024];    // 384 KiB, protects queued O updates
    __fp16 s_tiles[2][GQA_RT * GQA_CT * 1024]; // 512 KiB, QK/softmax overlap
    __fp16 p_tiles[2][GQA_RT * GQA_CT * 1024]; // 512 KiB, softmax/O-update overlap
    __fp16 d_tiles[2][GQA_RT * 1024];          // 64 KiB
    __fp16 scale_id[1024];                   // 2 KiB
    __fp16 scale_qk[1024];                   // 2 KiB
#if QSTREAM_GQA_UDMA_GATHER
    unsigned char raw_k[GQA_BC * GQA_DATA_BYTES] __attribute__((aligned(128)));
    unsigned char raw_v[GQA_BC * GQA_DATA_BYTES] __attribute__((aligned(128)));

#endif
    float m_vec[GQA_BR * GQA_G];             // 2 KiB (128B-aligned)
    float l_vec[GQA_BR * GQA_G];             // 2 KiB (128B-aligned)
} GqaFaVtcm __attribute__((aligned(2048)));

_Static_assert((offsetof(GqaFaVtcm, m_vec) & 127) == 0, "m_vec must be 128B-aligned");
_Static_assert((offsetof(GqaFaVtcm, l_vec) & 127) == 0, "l_vec must be 128B-aligned");

static const int16_t gqa_diag_scatter_off[64] __attribute__((aligned(128))) = {
     0 * 136,  0 * 136 + 6,  1 * 136,  1 * 136 + 6,
     2 * 136,  2 * 136 + 6,  3 * 136,  3 * 136 + 6,
     4 * 136,  4 * 136 + 6,  5 * 136,  5 * 136 + 6,
     6 * 136,  6 * 136 + 6,  7 * 136,  7 * 136 + 6,
     8 * 136,  8 * 136 + 6,  9 * 136,  9 * 136 + 6,
    10 * 136, 10 * 136 + 6, 11 * 136, 11 * 136 + 6,
    12 * 136, 12 * 136 + 6, 13 * 136, 13 * 136 + 6,
    14 * 136, 14 * 136 + 6, 15 * 136, 15 * 136 + 6,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

static inline HVX_Vector gqa_splat_f16_fast(float x) {
    const HVX_Vector vf = constant_sf(x);
    return Q6_Vhf_vcvt_VsfVsf(vf, vf);
}

static inline HVX_Vector gqa_vreduce_max_f16(HVX_Vector v) {
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 4));
    return Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, 2));
}

static inline HVX_Vector gqa_vreduce_sum_sf(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    return Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
}

static inline void gqa_hmx_qk(const __fp16 *q_tiles, const __fp16 *k_tiles, __fp16 *s_tiles,
                              int n_row_tiles, int n_col_tiles, __fp16 *scale_qk) {
    Q6_bias_mxmem2_A(scale_qk);
    for (int rt = 0; rt < n_row_tiles; ++rt) {
        const __fp16 *ap = q_tiles + rt * 8 * 1024;
        for (int ct = 0; ct < n_col_tiles; ++ct) {
            const __fp16 *bp = k_tiles + ct * 8 * 1024;
            Q6_mxclracc_hf();
            for (int kt = 0; kt < 8; ++kt) {
                asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                             :: "r"(ap + kt * 1024), "r"(bp + kt * 1024), "r"(2047) : "memory");
            }
            asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(s_tiles + (rt * GQA_CT + ct) * 1024), "r"(0) : "memory");
        }
    }
}

static inline void gqa_hmx_o_update(const __fp16 *d_tiles, const __fp16 *o_prev,
                                    const __fp16 *p_tiles, const __fp16 *v_tiles, __fp16 *o_curr,
                                    int n_row_tiles, int n_col_tiles, int step, __fp16 *scale_id) {
    Q6_bias_mxmem2_A(scale_id);
    for (int rt = 0; rt < n_row_tiles; ++rt) {
        const __fp16 *dt = d_tiles + rt * 1024;
        const __fp16 *pp = p_tiles + rt * GQA_CT * 1024;
        for (int d = 0; d < 8; ++d) {
            Q6_mxclracc_hf();
            if (step > 0) {
                const __fp16 *op = o_prev + (rt * 8 + d) * 1024;
                asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                             :: "r"(dt), "r"(op), "r"(2047) : "memory");
            }
            for (int c = 0; c < n_col_tiles; ++c) {
                const __fp16 *pt = pp + c * 1024;
                const __fp16 *vt = v_tiles + (c * 8 + d) * 1024;
                asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                             :: "r"(pt), "r"(vt), "r"(2047) : "memory");
            }
            asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(o_curr + (rt * 8 + d) * 1024), "r"(0) : "memory");
        }
    }
}

typedef struct {
    const __fp16 *q, *k;
    __fp16 *s, *scale;
    uint64_t *elapsed;
    int row_tiles, col_tiles;
} GqaHmxQkJob;
static void gqa_hmx_qk_job(void *opaque) {
    GqaHmxQkJob *j = opaque;
    const uint64_t t0 = HAP_perf_get_time_us();
    gqa_hmx_qk(j->q, j->k, j->s, j->row_tiles, j->col_tiles, j->scale);
    *j->elapsed += HAP_perf_get_time_us() - t0;
}

typedef struct {
    const __fp16 *d, *o_prev, *p, *v, *scale;
    __fp16 *o;
    uint64_t *elapsed;
    int row_tiles, col_tiles, step;
} GqaHmxOJob;
static void gqa_hmx_o_job(void *opaque) {
    GqaHmxOJob *j = opaque;
    const uint64_t t0 = HAP_perf_get_time_us();
    gqa_hmx_o_update(j->d, j->o_prev, j->p, j->v, j->o,
                     j->row_tiles, j->col_tiles, j->step, (__fp16 *)j->scale);
    *j->elapsed += HAP_perf_get_time_us() - t0;
}

typedef struct {
    GqaFaVtcm *vt;
    const float *queries;
    const unsigned char *k_base;
    const unsigned char *k_scale_base;
    const unsigned char *v_base;
    const unsigned char *v_scale_base;
    const unsigned char *tok_pos_bytes;
    const unsigned char *tok_mask;
    float *sc_context;
    int q_start, nq, kh, rows, start_pos, kv_cap, q_stride;
    int boff, strip_start, kv_rows, kbuf, vbuf, sbuf, n_col_tiles, out_buf;
    int blen_pad, step, cur_r_tiles;
    int worker;
    int dma_rc;
    QstreamToken *done;
} GqaWorkerJob;

static void gqa_q_load_worker(void *opaque) {
    GqaWorkerJob *j = opaque;
    GqaFaVtcm *vt = j->vt;
    const int w = j->worker;
    const HVX_Vector zero = Q6_V_vzero();
    const int r0_a = 2 * w;
    const int r0_b = r0_a + 1;

    for (int qr = 0; qr < 8; ++qr) {
        const int q_rel = 8 * w + qr;
        const int r0 = r0_a + (qr >> 2);
        const int rp_base = (qr & 3) * 4;
        if (q_rel < j->nq) {
            const float *qrow = j->queries + (size_t)(j->q_start + q_rel) * j->q_stride + (size_t)(j->kh * 8) * 512;
            for (int hp = 0; hp < 4; ++hp) {
                const float *u = qrow + (size_t)(2 * hp + 0) * 512;
                const float *v = qrow + (size_t)(2 * hp + 1) * 512;
                const int rp = rp_base + hp;
                for (int d = 0; d < 8; ++d) {
                    ((HVX_Vector *)(vt->q_tiles + (r0 * 8 + d) * 1024))[rp] =
                        Q6_Vhf_vcvt_VsfVsf(*(const HVX_UVector *)(u + d * 32),
                                           *(const HVX_UVector *)(v + d * 32));
                }
            }
        } else {
            for (int hp = 0; hp < 4; ++hp) {
                const int rp = rp_base + hp;
                for (int d = 0; d < 8; ++d)
                    ((HVX_Vector *)(vt->q_tiles + (r0 * 8 + d) * 1024))[rp] = zero;
                for (int b = 0; b < 2; ++b)
                    for (int ct = 0; ct < GQA_CT; ++ct)
                        ((HVX_Vector *)(vt->p_tiles[b] + (r0 * GQA_CT + ct) * 1024))[rp] = zero;
            }
        }
    }

    for (int d = 0; d < 8; ++d) {
        HVX_Vector *op0 = (HVX_Vector *)(vt->o_tiles[0] + (r0_a * 8 + d) * 1024);
        HVX_Vector *op1 = (HVX_Vector *)(vt->o_tiles[0] + (r0_b * 8 + d) * 1024);
        for (int p = 0; p < 16; ++p) {
            op0[p] = zero;
            op1[p] = zero;
        }
    }
    for (int b = 0; b < 2; ++b) {
        HVX_Vector *dp0 = (HVX_Vector *)(vt->d_tiles[b] + r0_a * 1024);
        HVX_Vector *dp1 = (HVX_Vector *)(vt->d_tiles[b] + r0_b * 1024);
        for (int p = 0; p < 16; ++p) {
            dp0[p] = zero;
            dp1[p] = zero;
        }
    }
    const HVX_Vector v_m_init = constant_sf(-65504.0f);
    *(HVX_Vector *)(vt->m_vec + 64 * w + 0) = v_m_init;
    *(HVX_Vector *)(vt->m_vec + 64 * w + 32) = v_m_init;
    *(HVX_Vector *)(vt->l_vec + 64 * w + 0) = zero;
    *(HVX_Vector *)(vt->l_vec + 64 * w + 32) = zero;
    qstream_token_done(j->done);
}

#if QSTREAM_GQA_UDMA_GATHER
// Each worker owns 32 consecutive destination rows. Merge adjacent source
// positions into separate K and V DMA chains so V transfers overlap with K
// dequantization and scatter while retaining the original selected-token order.
static int gqa_dma_build_kv(GqaWorkerJob *j,
                            hexagon_udma_descriptor_type0_t *desc_k,
                            hexagon_udma_descriptor_type0_t *desc_v,
                            int *n_out) {
    const int c_base = j->worker * 32;
    const int stop = j->kv_rows < c_base + 32 ? j->kv_rows : c_base + 32;
    int count = 0;
    for (int c = c_base; c < stop;) {
        const int idx = j->strip_start + c;
        const int token = j->boff < 0 ? idx : (int)j->tok_pos_bytes[2 * (j->boff + idx)] |
                                            ((int)j->tok_pos_bytes[2 * (j->boff + idx) + 1] << 8);
        if (token < 0 || token >= j->start_pos + j->rows || token >= j->kv_cap) return 22;
        int run = 1;
        while (c + run < stop) {
            const int ni = idx + run;
            const int nt = j->boff < 0 ? ni : (int)j->tok_pos_bytes[2 * (j->boff + ni)] |
                                            ((int)j->tok_pos_bytes[2 * (j->boff + ni) + 1] << 8);
            if (nt != token + run) break;
            ++run;
        }
        if (token + run > j->start_pos + j->rows || token + run > j->kv_cap) return 22;
        desc_k[count] = (hexagon_udma_descriptor_type0_t){
            .length = run * GQA_DATA_BYTES,
            .srcbypass = 1,
            .dstbypass = 1,
            .src = (void *)(j->k_base + (size_t)token * GQA_DATA_BYTES),
            .dst = j->vt->raw_k + (size_t)c * GQA_DATA_BYTES};
        desc_v[count] = (hexagon_udma_descriptor_type0_t){
            .length = run * GQA_DATA_BYTES,
            .srcbypass = 1,
            .dstbypass = 1,
            .src = (void *)(j->v_base + (size_t)token * GQA_DATA_BYTES),
            .dst = j->vt->raw_v + (size_t)c * GQA_DATA_BYTES};
        ++count;
        c += run;
    }
    for (int i = 0; i + 1 < count; ++i) {
        desc_k[i].next = &desc_k[i + 1];
        desc_v[i].next = &desc_v[i + 1];
    }
    *n_out = count;
    return 0;
}

static inline void gqa_dma_start_chain(hexagon_udma_descriptor_type0_t *desc, int count) {
    for (int i = 0; i < count; i += 128 / sizeof(*desc))
        __asm__ volatile("release(%0):at" :: "r"(&desc[i]) : "memory");
    Q6_dmstart_A(desc);
    __asm__ volatile("" ::: "memory");
}

static inline int gqa_dma_wait_chain(const hexagon_udma_descriptor_type0_t *desc, int count) {
    const unsigned status = Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return (status & 3u) != HEXAGON_UDMA_DM0_STATUS_IDLE || !desc[count - 1].dstate ? 5 : 0;
}
#endif

static inline int gqa_prep_status(GqaWorkerJob *jobs) {
    for (int w = 0; w < DENSE_WORKERS; ++w)
        if (jobs[w].dma_rc) return jobs[w].dma_rc;
    return 0;
}

static inline void gqa_l2fetch_heads(const unsigned char *data, const unsigned char *scales,
                                     int token, uint32_t count) {
    if (!count) return;
#if !QSTREAM_GQA_UDMA_GATHER
    hex_l2fetch(data + (size_t)token * GQA_DATA_BYTES, count * GQA_DATA_BYTES, 1, 0);
#endif
    hex_l2fetch(scales + (size_t)token * sizeof(float), count * sizeof(float), 1, 0);
}

static inline void gqa_dequant_head(const unsigned char *ptr, const unsigned char *scale_ptr,
                                    HVX_Vector out[4]) {
    const float sc = *(const float *)scale_ptr;
    const HVX_Vector vs = gqa_splat_f16_fast(sc);
    const HVX_UVector *vp = (const HVX_UVector *)ptr;
    const HVX_VectorPair p0 = Q6_Wh_vunpack_Vb(vp[0]);
    const HVX_VectorPair p1 = Q6_Wh_vunpack_Vb(vp[1]);
    out[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p0)), vs));
    out[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p0)), vs));
    out[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(p1)), vs));
    out[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(p1)), vs));
}

static void gqa_kv_prep_worker(void *opaque) {
    GqaWorkerJob *j = opaque;
    j->dma_rc = 0;
    const int ct = j->worker;
    const int c_base = ct * 32;
    const int kv_rows = j->kv_rows;
    if (c_base >= kv_rows) {
        qstream_token_done(j->done);
        return;
    }

#if QSTREAM_GQA_UDMA_GATHER
    hexagon_udma_descriptor_type0_t desc_k[32] __attribute__((aligned(128)));
    hexagon_udma_descriptor_type0_t desc_v[32] __attribute__((aligned(128)));
    int n_runs = 0;
    j->dma_rc = gqa_dma_build_kv(j, desc_k, desc_v, &n_runs);
    if (j->dma_rc) { qstream_token_done(j->done); return; }
    if (n_runs > 0) {
        gqa_dma_start_chain(desc_k, n_runs);
        j->dma_rc = gqa_dma_wait_chain(desc_k, n_runs);
        if (j->dma_rc) { qstream_token_done(j->done); return; }
        gqa_dma_start_chain(desc_v, n_runs);
    }
#endif
    GqaFaVtcm *vt = j->vt;
    const HVX_Vector zero = Q6_V_vzero();
    const int boff = j->boff;
    const int strip_start = j->strip_start;
    const int valid_kv_end = j->start_pos + j->rows;
    const unsigned char *tpb = j->tok_pos_bytes;

    if (boff < 0) {
        const int rem = kv_rows - c_base;
        const uint32_t n_valid = (uint32_t)(rem < 32 ? rem : 32);
        gqa_l2fetch_heads(j->k_base, j->k_scale_base, strip_start + c_base, n_valid);
        gqa_l2fetch_heads(j->v_base, j->v_scale_base, strip_start + c_base, n_valid);
    } else {
        const int idx0 = strip_start + c_base;
        const int tok0 = (int)tpb[2 * (boff + idx0)] | ((int)tpb[2 * (boff + idx0) + 1] << 8);
        const int rem0 = valid_kv_end - tok0;
        if (rem0 > 0) {
            const uint32_t cnt = (uint32_t)(rem0 < 4 ? rem0 : 4);
            gqa_l2fetch_heads(j->k_base, j->k_scale_base, tok0, cnt);
        }
    }

    const HVX_Vector v_scat_base = *(const HVX_Vector *)gdn_scatter_off;
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t pair_region = (size_t)(2 * 2048 - 1);
    __fp16 *kt_base = vt->k_tiles[j->kbuf] + (size_t)ct * 8 * 1024;
    #if QSTREAM_GQA_UDMA_GATHER
    const unsigned char *k_base = vt->raw_k;
#else
    const unsigned char *k_base = j->k_base;
#endif
    const unsigned char *k_scale_base = j->k_scale_base;
    for (int r = 0; r < 16; ++r) {
        const int c0 = c_base + 2 * r;
        const int c1 = c0 + 1;
        if (boff >= 0 && !(r & 1) && c0 + 4 < kv_rows) {
            const int idxa = strip_start + c0 + 4;
            const int toka = (int)tpb[2 * (boff + idxa)] | ((int)tpb[2 * (boff + idxa) + 1] << 8);
            const int rema = valid_kv_end - toka;
            if (rema > 0) {
                const uint32_t cnt = (uint32_t)(rema < 4 ? rema : 4);
                gqa_l2fetch_heads(k_base, k_scale_base, toka, cnt);
            }
        }
        HVX_Vector k0[4], k1[4];
        if (c0 < kv_rows) {
            const int idx0 = strip_start + c0;
            const int tok0 = (boff < 0) ? idx0 : ((int)tpb[2 * (boff + idx0)] | ((int)tpb[2 * (boff + idx0) + 1] << 8));
            gqa_dequant_head(k_base + (size_t)(QSTREAM_GQA_UDMA_GATHER ? c0 : tok0) * GQA_DATA_BYTES,
                             k_scale_base + (size_t)tok0 * sizeof(float), k0);
        } else {
            k0[0] = k0[1] = k0[2] = k0[3] = zero;
        }
        if (c1 < kv_rows) {
            const int idx1 = strip_start + c1;
            const int tok1 = (boff < 0) ? idx1 : ((int)tpb[2 * (boff + idx1)] | ((int)tpb[2 * (boff + idx1) + 1] << 8));
            gqa_dequant_head(k_base + (size_t)(QSTREAM_GQA_UDMA_GATHER ? c1 : tok1) * GQA_DATA_BYTES,
                             k_scale_base + (size_t)tok1 * sizeof(float), k1);
        } else {
            k1[0] = k1[1] = k1[2] = k1[3] = zero;
        }
        const HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(2 * r * 4));
        const HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
        for (int q = 0; q < 4; ++q) {
            __fp16 *tb = kt_base + (size_t)(2 * q) * 1024;
            Q6_vscatter_RMVwV((size_t)tb, pair_region, v_off0, k0[q]);
            Q6_vscatter_RMVwV((size_t)tb, pair_region, v_off1, k1[q]);
        }
    }

    gdn_scatter_sync(kt_base);
#if QSTREAM_GQA_UDMA_GATHER
    if (n_runs > 0) {
        j->dma_rc = gqa_dma_wait_chain(desc_v, n_runs);
        if (j->dma_rc) { qstream_token_done(j->done); return; }
    }
#endif
    __fp16 *vt_base = vt->v_tiles[j->vbuf] + (size_t)ct * 8 * 1024;
    #if QSTREAM_GQA_UDMA_GATHER
    const unsigned char *v_base = vt->raw_v;
#else
    const unsigned char *v_base = j->v_base;
#endif
    const unsigned char *v_scale_base = j->v_scale_base;
    if (boff >= 0) {
        const int idx0 = strip_start + c_base;
        const int tok0 = (int)tpb[2 * (boff + idx0)] | ((int)tpb[2 * (boff + idx0) + 1] << 8);
        const int rem0 = valid_kv_end - tok0;
        if (rem0 > 0) {
            const uint32_t cnt = (uint32_t)(rem0 < 4 ? rem0 : 4);
            gqa_l2fetch_heads(v_base, v_scale_base, tok0, cnt);
        }
    }
    for (int r = 0; r < 16; ++r) {
        const int c0 = c_base + 2 * r;
        const int c1 = c0 + 1;
        if (boff >= 0 && !(r & 1) && c0 + 4 < kv_rows) {
            const int idxa = strip_start + c0 + 4;
            const int toka = (int)tpb[2 * (boff + idxa)] | ((int)tpb[2 * (boff + idxa) + 1] << 8);
            const int rema = valid_kv_end - toka;
            if (rema > 0) {
                const uint32_t cnt = (uint32_t)(rema < 4 ? rema : 4);
                gqa_l2fetch_heads(v_base, v_scale_base, toka, cnt);
            }
        }
        HVX_Vector v0[4], v1[4];
        if (c0 < kv_rows) {
            const int idx0 = strip_start + c0;
            const int tok0 = (boff < 0) ? idx0 : ((int)tpb[2 * (boff + idx0)] | ((int)tpb[2 * (boff + idx0) + 1] << 8));
            gqa_dequant_head(v_base + (size_t)(QSTREAM_GQA_UDMA_GATHER ? c0 : tok0) * GQA_DATA_BYTES,
                             v_scale_base + (size_t)tok0 * sizeof(float), v0);
        } else {
            v0[0] = v0[1] = v0[2] = v0[3] = zero;
        }
        if (c1 < kv_rows) {
            const int idx1 = strip_start + c1;
            const int tok1 = (boff < 0) ? idx1 : ((int)tpb[2 * (boff + idx1)] | ((int)tpb[2 * (boff + idx1) + 1] << 8));
            gqa_dequant_head(v_base + (size_t)(QSTREAM_GQA_UDMA_GATHER ? c1 : tok1) * GQA_DATA_BYTES,
                             v_scale_base + (size_t)tok1 * sizeof(float), v1);
        } else {
            v1[0] = v1[1] = v1[2] = v1[3] = zero;
        }
        for (int q = 0; q < 4; ++q) {
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1[q], v0[q], -2);
            ((HVX_Vector *)(vt_base + (size_t)(2 * q + 0) * 1024))[r] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(vt_base + (size_t)(2 * q + 1) * 1024))[r] = Q6_V_hi_W(vp);
        }
    }
    qstream_token_done(j->done);
}

static void gqa_softmax_worker(void *opaque) {
    GqaWorkerJob *j = opaque;
    const int w = j->worker;
    if (8 * w >= j->nq) {
        qstream_token_done(j->done);
        return;
    }

    GqaFaVtcm *vt = j->vt;
    const __fp16 *__restrict__ s_tiles = vt->s_tiles[j->sbuf];
    __fp16 *__restrict__ p_tiles = vt->p_tiles[j->sbuf];
    __fp16 *__restrict__ d_tiles = vt->d_tiles[j->sbuf];
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_neginf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_VectorPred all0 = Q6_Q_vcmp_gt_VbVb(zero, zero);
    const HVX_VectorPred all1 = Q6_Q_vcmp_eq_VbVb(zero, zero);

    const int kv_rows = j->kv_rows;
    const int n_ci = (kv_rows + 63) / 64;
    const int n_col_tiles = j->n_col_tiles;

    uint8_t ci_mask[4] = {0, 0, 0, 0};
    HVX_Vector m_vec[4];
    HVX_VectorPred q_v[4];
    if (j->boff >= 0) {
        const unsigned char *wmask =
            j->tok_mask + (size_t)j->boff * 8 + (size_t)w * j->blen_pad + j->strip_start;
        for (int ci = 0; ci < n_ci; ++ci) {
            const int rem = kv_rows - ci * 64;
            const int nbytes = rem < 64 ? rem : 64;
            uint64_t acc = 0;
            const unsigned char *p = wmask + ci * 64;
            int b = 0;
            for (; b + 8 <= nbytes; b += 8) {
                uint64_t v;
                memcpy(&v, p + b, 8);
                acc |= v;
            }
            for (; b < nbytes; ++b)
                acc |= (uint64_t)p[b];
            acc |= acc >> 32;
            acc |= acc >> 16;
            acc |= acc >> 8;
            ci_mask[ci] = (uint8_t)acc;
        }
        if (ci_mask[0] | ci_mask[1]) {
            const HVX_VectorPair mw0 = Q6_Wuh_vunpack_Vub(*(const HVX_UVector *)(wmask + 0));
            m_vec[0] = Q6_V_lo_W(mw0);
            m_vec[1] = Q6_V_hi_W(mw0);
        } else {
            m_vec[0] = m_vec[1] = zero;
        }
        if (n_ci > 2 && (ci_mask[2] | ci_mask[3])) {
            const HVX_VectorPair mw1 = Q6_Wuh_vunpack_Vub(*(const HVX_UVector *)(wmask + 128));
            m_vec[2] = Q6_V_lo_W(mw1);
            m_vec[3] = Q6_V_hi_W(mw1);
        } else {
            m_vec[2] = m_vec[3] = zero;
        }
        for (int ci = 0; ci < n_ci; ++ci) {
            const int lim = kv_rows - ci * 64;
            q_v[ci] = lim >= 64 ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 2));
        }
    } else {
        for (int qr = 0; qr < 8; ++qr) {
            const int q_rel = 8 * w + qr;
            if (q_rel >= j->nq)
                break;
            const int pos_q = j->start_pos + j->q_start + q_rel;
            for (int ci = 0; ci < n_ci; ++ci) {
                if (pos_q >= j->strip_start + ci * 64)
                    ci_mask[ci] |= (uint8_t)(1u << qr);
            }
        }
    }

    const uint8_t any_mask = ci_mask[0] | ci_mask[1] | ci_mask[2] | ci_mask[3];
    if (!any_mask) {
        const int r0_a = 2 * w;
        const int r0_b = r0_a + 1;
        for (int ct = 0; ct < n_col_tiles; ++ct) {
            HVX_Vector *pt0 = (HVX_Vector *)(p_tiles + (r0_a * GQA_CT + ct) * 1024);
            HVX_Vector *pt1 = (HVX_Vector *)(p_tiles + (r0_b * GQA_CT + ct) * 1024);
            for (int rp = 0; rp < 16; ++rp) {
                pt0[rp] = zero;
                pt1[rp] = zero;
            }
        }
        if (j->step > 0) {
            const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);
            const HVX_Vector v_diag_off = *(const HVX_Vector *)gqa_diag_scatter_off;
            const HVX_VectorPred q_diag_mask = Q6_Q_vsetq_R(64);
            Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(d_tiles + r0_a * 1024), 2047, v_diag_off, v_one);
            if (r0_b < j->cur_r_tiles)
                Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(d_tiles + r0_b * 1024), 2047, v_diag_off, v_one);
            gdn_scatter_sync(d_tiles + r0_a * 1024);
        }
        qstream_token_done(j->done);
        return;
    }

    const HVX_Vector m_prev_v0 = *(const HVX_Vector *)(vt->m_vec + 64 * w + 0);
    const HVX_Vector m_prev_v1 = *(const HVX_Vector *)(vt->m_vec + 64 * w + 32);
    const HVX_Vector l_prev_v0 = *(const HVX_Vector *)(vt->l_vec + 64 * w + 0);
    const HVX_Vector l_prev_v1 = *(const HVX_Vector *)(vt->l_vec + 64 * w + 32);

    HVX_Vector rowmax_acc_hf = gdn_f32_to_f16_linear(m_prev_v0, m_prev_v1);
    uint16_t m_prev_hf[64] __attribute__((aligned(128)));
    *(HVX_Vector *)m_prev_hf = rowmax_acc_hf;
    HVX_Vector rowsum_acc_f0 = zero;
    HVX_Vector rowsum_acc_f1 = zero;

    for (int qr = 0; qr < 8; ++qr) {
        const int q_rel = 8 * w + qr;
        if (q_rel >= j->nq)
            break;
        const int r0 = 2 * w + (qr >> 2);
        const int rp_base = (qr & 3) * 4;
        const uint8_t qbit = (uint8_t)(1u << qr);
        const __fp16 *__restrict__ s_r0 = s_tiles + (size_t)r0 * GQA_CT * 1024;
        __fp16 *__restrict__ p_r0 = p_tiles + (size_t)r0 * GQA_CT * 1024;

        if (!(any_mask & qbit)) {
            for (int ct = 0; ct < n_col_tiles; ++ct) {
                HVX_Vector *pt = (HVX_Vector *)(p_r0 + (ct) * 1024);
                pt[rp_base + 0] = zero;
                pt[rp_base + 1] = zero;
                pt[rp_base + 2] = zero;
                pt[rp_base + 3] = zero;
            }
            continue;
        }

        const int c_act0 = (ci_mask[0] & qbit) != 0;
        const int c_act1 = (ci_mask[1] & qbit) != 0;
        const int c_act2 = (ci_mask[2] & qbit) != 0;
        const int c_act3 = (ci_mask[3] & qbit) != 0;
        const int lo_act = c_act0 | c_act1;
        const int hi_act = (n_ci > 2) && (c_act2 | c_act3);

        HVX_VectorPred q_keep[4] = {all0, all0, all0, all0};
        if (j->boff < 0) {
            const int pos_q = j->start_pos + j->q_start + q_rel;
            if (c_act0) {
                const int end_k = kv_rows < 64 ? kv_rows : 64;
                const int causal_k = pos_q + 1 - j->strip_start;
                const int lim = causal_k < end_k ? causal_k : end_k;
                q_keep[0] = (lim >= 64) ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 2));
            }
            if (c_act1) {
                const int end_k = kv_rows - 64 < 64 ? kv_rows - 64 : 64;
                const int causal_k = pos_q + 1 - (j->strip_start + 64);
                const int lim = causal_k < end_k ? causal_k : end_k;
                q_keep[1] = (lim >= 64) ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 2));
            }
            if (c_act2) {
                const int end_k = kv_rows - 128 < 64 ? kv_rows - 128 : 64;
                const int causal_k = pos_q + 1 - (j->strip_start + 128);
                const int lim = causal_k < end_k ? causal_k : end_k;
                q_keep[2] = (lim >= 64) ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 2));
            }
            if (c_act3) {
                const int end_k = kv_rows - 192 < 64 ? kv_rows - 192 : 64;
                const int causal_k = pos_q + 1 - (j->strip_start + 192);
                const int lim = causal_k < end_k ? causal_k : end_k;
                q_keep[3] = (lim >= 64) ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 2));
            }
        } else {
            const HVX_Vector vbit = Q6_Vh_vsplat_R(qbit);
            if (c_act0) q_keep[0] = Q6_Q_and_QQ(q_v[0], Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(m_vec[0], vbit), vbit));
            if (c_act1) q_keep[1] = Q6_Q_and_QQ(q_v[1], Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(m_vec[1], vbit), vbit));
            if (c_act2) q_keep[2] = Q6_Q_and_QQ(q_v[2], Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(m_vec[2], vbit), vbit));
            if (c_act3) q_keep[3] = Q6_Q_and_QQ(q_v[3], Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(m_vec[3], vbit), vbit));
        }

        for (int hp = 0; hp < 4; ++hp) {
            const int rp = rp_base + hp;
            const int r_off = 8 * qr + 2 * hp;
            const int row_even = 64 * w + r_off;
            const int row_odd = row_even + 1;

            HVX_Vector s0[4], s1[4];
            s0[0] = s0[1] = s0[2] = s0[3] = v_neginf;
            s1[0] = s1[1] = s1[2] = s1[3] = v_neginf;
            HVX_Vector vmax0 = v_neginf;
            HVX_Vector vmax1 = v_neginf;

            #define GQA_LOAD_CI(ci_idx, c_act) \
                if (c_act) { \
                    const HVX_Vector tv0 = ((const HVX_Vector *)(s_r0 + (2 * (ci_idx) + 0) * 1024))[rp]; \
                    const HVX_Vector tv1 = (2 * (ci_idx) + 1 < n_col_tiles) \
                        ? ((const HVX_Vector *)(s_r0 + (2 * (ci_idx) + 1) * 1024))[rp] \
                        : zero; \
                    const HVX_VectorPair vp = Q6_W_vdeal_VVR(tv1, tv0, -2); \
                    s0[ci_idx] = Q6_V_vmux_QVV(q_keep[ci_idx], Q6_V_lo_W(vp), v_neginf); \
                    s1[ci_idx] = Q6_V_vmux_QVV(q_keep[ci_idx], Q6_V_hi_W(vp), v_neginf); \
                    vmax0 = Q6_Vhf_vmax_VhfVhf(vmax0, s0[ci_idx]); \
                    vmax1 = Q6_Vhf_vmax_VhfVhf(vmax1, s1[ci_idx]); \
                }
            GQA_LOAD_CI(0, c_act0)
            GQA_LOAD_CI(1, c_act1)
            GQA_LOAD_CI(2, c_act2)
            GQA_LOAD_CI(3, c_act3)
            #undef GQA_LOAD_CI

            const HVX_Vector v_m_prev0 = Q6_Vh_vsplat_R(m_prev_hf[r_off]);
            const HVX_Vector v_m_prev1 = Q6_Vh_vsplat_R(m_prev_hf[r_off + 1]);
            const HVX_Vector v_m_new0 = Q6_Vhf_vmax_VhfVhf(v_m_prev0, gqa_vreduce_max_f16(vmax0));
            const HVX_Vector v_m_new1 = Q6_Vhf_vmax_VhfVhf(v_m_prev1, gqa_vreduce_max_f16(vmax1));

            {
                const HVX_VectorPred p_start = Q6_Q_vsetq_R(r_off * 2);
                const HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_off + 1) * 2);
                const HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_off + 2) * 2);
                rowmax_acc_hf = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_mid, p_start), v_m_new0, rowmax_acc_hf);
                rowmax_acc_hf = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_end, p_mid),   v_m_new1, rowmax_acc_hf);
            }

            HVX_Vector acc0 = zero, acc1 = zero;
            if (lo_act) {
                HVX_Vector e0, e1, e2, e3;
                gdn_exp2_f16x4(
                    c_act0 ? Q6_Vhf_vsub_VhfVhf(s0[0], v_m_new0) : zero,
                    c_act0 ? Q6_Vhf_vsub_VhfVhf(s1[0], v_m_new1) : zero,
                    c_act1 ? Q6_Vhf_vsub_VhfVhf(s0[1], v_m_new0) : zero,
                    c_act1 ? Q6_Vhf_vsub_VhfVhf(s1[1], v_m_new1) : zero,
                    &e0, &e1, &e2, &e3);
                if (c_act0) {
                    const HVX_Vector p0 = Q6_V_vand_QV(q_keep[0], e0);
                    const HVX_Vector p1 = Q6_V_vand_QV(q_keep[0], e1);
                    const HVX_VectorPair f0 = Q6_Wsf_vcvt_Vhf(p0);
                    const HVX_VectorPair f1 = Q6_Wsf_vcvt_Vhf(p1);
                    acc0 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f0), Q6_V_hi_W(f0));
                    acc1 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f1), Q6_V_hi_W(f1));
                    const HVX_VectorPair ps = Q6_W_vshuff_VVR(p1, p0, -2);
                    ((HVX_Vector *)(p_r0 + (0) * 1024))[rp] = Q6_V_lo_W(ps);
                    if (1 < n_col_tiles)
                        ((HVX_Vector *)(p_r0 + (1) * 1024))[rp] = Q6_V_hi_W(ps);
                } else {
                    ((HVX_Vector *)(p_r0 + (0) * 1024))[rp] = zero;
                    if (1 < n_col_tiles)
                        ((HVX_Vector *)(p_r0 + (1) * 1024))[rp] = zero;
                }
                if (n_ci > 1) {
                    if (c_act1) {
                        const HVX_Vector p0 = Q6_V_vand_QV(q_keep[1], e2);
                        const HVX_Vector p1 = Q6_V_vand_QV(q_keep[1], e3);
                        const HVX_VectorPair f0 = Q6_Wsf_vcvt_Vhf(p0);
                        const HVX_VectorPair f1 = Q6_Wsf_vcvt_Vhf(p1);
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f0), Q6_V_hi_W(f0)));
                        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f1), Q6_V_hi_W(f1)));
                        const HVX_VectorPair ps = Q6_W_vshuff_VVR(p1, p0, -2);
                        ((HVX_Vector *)(p_r0 + (2) * 1024))[rp] = Q6_V_lo_W(ps);
                        if (3 < n_col_tiles)
                            ((HVX_Vector *)(p_r0 + (3) * 1024))[rp] = Q6_V_hi_W(ps);
                    } else {
                        ((HVX_Vector *)(p_r0 + (2) * 1024))[rp] = zero;
                        if (3 < n_col_tiles)
                            ((HVX_Vector *)(p_r0 + (3) * 1024))[rp] = zero;
                    }
                }
            } else {
                for (int ct = 0; ct < n_col_tiles && ct < 4; ++ct)
                    ((HVX_Vector *)(p_r0 + (ct) * 1024))[rp] = zero;
            }

            if (hi_act) {
                HVX_Vector e4, e5, e6, e7;
                gdn_exp2_f16x4(
                    c_act2 ? Q6_Vhf_vsub_VhfVhf(s0[2], v_m_new0) : zero,
                    c_act2 ? Q6_Vhf_vsub_VhfVhf(s1[2], v_m_new1) : zero,
                    c_act3 ? Q6_Vhf_vsub_VhfVhf(s0[3], v_m_new0) : zero,
                    c_act3 ? Q6_Vhf_vsub_VhfVhf(s1[3], v_m_new1) : zero,
                    &e4, &e5, &e6, &e7);
                if (c_act2) {
                    const HVX_Vector p0 = Q6_V_vand_QV(q_keep[2], e4);
                    const HVX_Vector p1 = Q6_V_vand_QV(q_keep[2], e5);
                    const HVX_VectorPair f0 = Q6_Wsf_vcvt_Vhf(p0);
                    const HVX_VectorPair f1 = Q6_Wsf_vcvt_Vhf(p1);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f0), Q6_V_hi_W(f0)));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f1), Q6_V_hi_W(f1)));
                    const HVX_VectorPair ps = Q6_W_vshuff_VVR(p1, p0, -2);
                    ((HVX_Vector *)(p_r0 + (4) * 1024))[rp] = Q6_V_lo_W(ps);
                    if (5 < n_col_tiles)
                        ((HVX_Vector *)(p_r0 + (5) * 1024))[rp] = Q6_V_hi_W(ps);
                } else {
                    ((HVX_Vector *)(p_r0 + (4) * 1024))[rp] = zero;
                    if (5 < n_col_tiles)
                        ((HVX_Vector *)(p_r0 + (5) * 1024))[rp] = zero;
                }
                if (n_ci > 3) {
                    if (c_act3) {
                        const HVX_Vector p0 = Q6_V_vand_QV(q_keep[3], e6);
                        const HVX_Vector p1 = Q6_V_vand_QV(q_keep[3], e7);
                        const HVX_VectorPair f0 = Q6_Wsf_vcvt_Vhf(p0);
                        const HVX_VectorPair f1 = Q6_Wsf_vcvt_Vhf(p1);
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f0), Q6_V_hi_W(f0)));
                        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f1), Q6_V_hi_W(f1)));
                        const HVX_VectorPair ps = Q6_W_vshuff_VVR(p1, p0, -2);
                        ((HVX_Vector *)(p_r0 + (6) * 1024))[rp] = Q6_V_lo_W(ps);
                        if (7 < n_col_tiles)
                            ((HVX_Vector *)(p_r0 + (7) * 1024))[rp] = Q6_V_hi_W(ps);
                    } else {
                        ((HVX_Vector *)(p_r0 + (6) * 1024))[rp] = zero;
                        if (7 < n_col_tiles)
                            ((HVX_Vector *)(p_r0 + (7) * 1024))[rp] = zero;
                    }
                }
            } else {
                for (int ct = 4; ct < n_col_tiles; ++ct)
                    ((HVX_Vector *)(p_r0 + (ct) * 1024))[rp] = zero;
            }

            const HVX_Vector rs0 = gqa_vreduce_sum_sf(Q6_Vsf_equals_Vqf32(acc0));
            const HVX_Vector rs1 = gqa_vreduce_sum_sf(Q6_Vsf_equals_Vqf32(acc1));
            const int local_r = r_off & 31;
            const HVX_VectorPred q_start = Q6_Q_vsetq_R(local_r * 4);
            const HVX_VectorPred q_mid   = Q6_Q_vsetq_R((local_r + 1) * 4);
            const HVX_VectorPred q_end   = Q6_Q_vsetq2_R((local_r + 2) * 4);
            const HVX_VectorPred q_l0    = Q6_Q_and_QQn(q_mid, q_start);
            const HVX_VectorPred q_l1    = Q6_Q_and_QQn(q_end, q_mid);
            if (r_off < 32) {
                rowsum_acc_f0 = Q6_V_vmux_QVV(q_l0, rs0, rowsum_acc_f0);
                rowsum_acc_f0 = Q6_V_vmux_QVV(q_l1, rs1, rowsum_acc_f0);
            } else {
                rowsum_acc_f1 = Q6_V_vmux_QVV(q_l0, rs0, rowsum_acc_f1);
                rowsum_acc_f1 = Q6_V_vmux_QVV(q_l1, rs1, rowsum_acc_f1);
            }
        }
    }

    const HVX_VectorPair rm_sf = gdn_f16_to_f32_linear(rowmax_acc_hf);
    const HVX_Vector m_curr0 = Q6_Vsf_vmax_VsfVsf(m_prev_v0, Q6_V_lo_W(rm_sf));
    const HVX_Vector m_curr1 = Q6_Vsf_vmax_VsfVsf(m_prev_v1, Q6_V_hi_W(rm_sf));
    const HVX_Vector v_neg24 = constant_sf(-24.0f);
    const HVX_Vector m_diff0 = Q6_Vsf_vmax_VsfVsf(v_neg24, Q6_Vsf_vsub_VsfVsf(m_prev_v0, m_curr0));
    const HVX_Vector m_diff1 = Q6_Vsf_vmax_VsfVsf(v_neg24, Q6_Vsf_vsub_VsfVsf(m_prev_v1, m_curr1));
    HVX_Vector d_hf, u1, u2, u3;
    gdn_exp2_f16x4(gdn_f32_to_f16_linear(m_diff0, m_diff1), zero, zero, zero, &d_hf, &u1, &u2, &u3);
    (void)u1; (void)u2; (void)u3;

    const HVX_VectorPair d_sf = gdn_f16_to_f32_linear(d_hf);
    const HVX_Vector l_curr0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(l_prev_v0, Q6_V_lo_W(d_sf)), rowsum_acc_f0);
    const HVX_Vector l_curr1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(l_prev_v1, Q6_V_hi_W(d_sf)), rowsum_acc_f1);
    *(HVX_Vector *)(vt->m_vec + 64 * w + 0) = m_curr0;
    *(HVX_Vector *)(vt->m_vec + 64 * w + 32) = m_curr1;
    *(HVX_Vector *)(vt->l_vec + 64 * w + 0) = l_curr0;
    *(HVX_Vector *)(vt->l_vec + 64 * w + 32) = l_curr1;

    if (j->step > 0) {
        const HVX_Vector v_diag_off = *(const HVX_Vector *)gqa_diag_scatter_off;
        const HVX_VectorPred q_diag_mask = Q6_Q_vsetq_R(64);
        Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(d_tiles + (2 * w + 0) * 1024), 2047, v_diag_off, d_hf);
        if (2 * w + 1 < j->cur_r_tiles)
            Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(d_tiles + (2 * w + 1) * 1024), 2047, v_diag_off,
                               Q6_V_vror_VR(d_hf, 64));
        gdn_scatter_sync(d_tiles + (2 * w + 0) * 1024);
    }
    qstream_token_done(j->done);
}

static void gqa_o_store_gate_worker(void *opaque) {
    GqaWorkerJob *j = opaque;
    const int w = j->worker;
    if (8 * w >= j->nq) {
        qstream_token_done(j->done);
        return;
    }
    GqaFaVtcm *vt = j->vt;
    const __fp16 *o_final = vt->o_tiles[j->out_buf];

    for (int qr = 0; qr < 8; ++qr) {
        const int q_rel = 8 * w + qr;
        if (q_rel >= j->nq)
            break;
        const int r0 = 2 * w + (qr >> 2);
        const int rp_base = (qr & 3) * 4;
        const float *qrow = j->queries + (size_t)(j->q_start + q_rel) * j->q_stride + (size_t)(j->kh * 8) * 512;
        float *crow = j->sc_context + (size_t)(j->q_start + q_rel) * 4096 + (size_t)(j->kh * 8) * 256;

        for (int hp = 0; hp < 4; ++hp) {
            const int rp = rp_base + hp;
            const int row_even = 64 * w + 8 * qr + 2 * hp;
            const int row_odd = row_even + 1;
            const float inv0 = vt->l_vec[row_even] > 0.f ? (1.0f / vt->l_vec[row_even]) : 0.0f;
            const float inv1 = vt->l_vec[row_odd] > 0.f ? (1.0f / vt->l_vec[row_odd]) : 0.0f;
            const HVX_Vector v_inv0 = constant_sf(inv0);
            const HVX_Vector v_inv1 = constant_sf(inv1);
            const HVX_UVector *g0 = (const HVX_UVector *)(qrow + (size_t)(2 * hp + 0) * 512 + 256);
            const HVX_UVector *g1 = (const HVX_UVector *)(qrow + (size_t)(2 * hp + 1) * 512 + 256);
            HVX_UVector *dst0 = (HVX_UVector *)(crow + (size_t)(2 * hp + 0) * 256);
            HVX_UVector *dst1 = (HVX_UVector *)(crow + (size_t)(2 * hp + 1) * 256);
            for (int d = 0; d < 8; d += 2) {
                const HVX_Vector ot0 = ((const HVX_Vector *)(o_final + (size_t)(r0 * 8 + d + 0) * 1024))[rp];
                const HVX_Vector ot1 = ((const HVX_Vector *)(o_final + (size_t)(r0 * 8 + d + 1) * 1024))[rp];
                const HVX_VectorPair ov0 = Q6_Wsf_vcvt_Vhf(ot0);
                const HVX_VectorPair ov1 = Q6_Wsf_vcvt_Vhf(ot1);
                HVX_Vector s00, s10, s01, s11;
                sigmoid_sf_quad(g0[d], g1[d], g0[d + 1], g1[d + 1], &s00, &s10, &s01, &s11);
                dst0[d + 0] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(ov0), v_inv0), s00);
                dst1[d + 0] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(ov0), v_inv1), s10);
                dst0[d + 1] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(ov1), v_inv0), s01);
                dst1[d + 1] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(ov1), v_inv1), s11);
            }
        }
    }
    qstream_token_done(j->done);
}

static inline void run_gqa_workers(QstreamPool pool, worker_callback_t fn, GqaWorkerJob *jobs,
                                   QstreamToken *done) {
    qstream_token_init(pool, done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w].worker = w;
        jobs[w].done = done;
        if (qstream_submit(pool, (worker_pool_job_t){fn, jobs + w}))
            fn(jobs + w);
    }
}

static int gqa_prefill_impl_ex(remote_handle64 h, HmxMemory *mem,
                               int kv_slot, int kv_cap,
                               int kv_dirty_start, int kv_dirty_count,
                               int arena_out, int off_out,
                               float *sc_context,
                               int rows, int start_pos, int query_rows,
                               const float *queries, int q_stride,
                               const int *blk_off,
                               const int *blk_len,
                               const unsigned char *tok_pos_bytes,
                               const unsigned char *tok_mask,
                               float *result,
                               int64 *stats) {
    int n_q_blks;
    if (query_rows == 16) n_q_blks = (rows + 15) >> 4;
    else if (query_rows == 32) n_q_blks = (rows + 31) >> 5;
    else {
        n_q_blks = 0;
        for (int rem = rows; rem > 0; rem -= query_rows) ++n_q_blks;
    }
    if (!mem || !mem->gqa_kv[kv_slot].base || !mem->arenas[arena_out].base || !sc_context)
        return 22;

    const size_t slab_stride = (size_t)kv_cap * GQA_HEAD_BYTES;
    if (4 * slab_stride > (size_t)mem->gqa_kv[kv_slot].bytes)
        return 22;

    const size_t out_w_bytes = dense_weight_bytes(HMX_QTYPE_Q4_0, 4096, 2048);
    if ((size_t)off_out + out_w_bytes > (size_t)mem->arenas[arena_out].bytes)
        return 22;

    const uint64_t t_start = HAP_perf_get_time_us();

    // 1. Invalidate newly written KV cache slices across k[0..1], v[0..1].
    if (kv_dirty_count > 0) {
        const size_t data_off = ((size_t)kv_dirty_start * GQA_DATA_BYTES) & ~(size_t)127u;
        const size_t data_end = (((size_t)(kv_dirty_start + kv_dirty_count) * GQA_DATA_BYTES) + 127u) & ~(size_t)127u;
        const size_t scale_off = ((size_t)kv_dirty_start * sizeof(float)) & ~(size_t)127u;
        const size_t scale_end = (((size_t)(kv_dirty_start + kv_dirty_count) * sizeof(float)) + 127u) & ~(size_t)127u;
        const size_t data_sz = data_end - data_off;
        const size_t scale_sz = scale_end - scale_off;
        unsigned char *slab = mem->gqa_kv[kv_slot].base;
        for (int arr = 0; arr < 4; ++arr) {
            unsigned char *head = slab + (size_t)arr * slab_stride;
            int rc = qurt_mem_cache_clean((qurt_addr_t)(head + data_off),
                                          (qurt_size_t)data_sz, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
            if (rc) return rc;
            rc = qurt_mem_cache_clean((qurt_addr_t)(head + (size_t)kv_cap * GQA_DATA_BYTES + scale_off),
                                      (qurt_size_t)scale_sz, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
            if (rc) return rc;
        }
    }
    const uint64_t dt_inv = HAP_perf_get_time_us() - t_start;

    const size_t fa_vtcm = sizeof(GqaFaVtcm) + 4096;
    int rc = reserve(mem, (void *)(uintptr_t)h, (int)fa_vtcm);
    if (rc) return rc;

    rc = qstream_hmxq_ensure(mem);
    if (rc) return rc;

    GqaFaVtcm *vt = (GqaFaVtcm *)(((uintptr_t)mem->base + 2047) & ~(uintptr_t)2047);
    for (int j = 0; j < 1024; ++j) {
        vt->scale_id[j] = (j < 64 && !(j & 1)) ? (__fp16)1.0f : (__fp16)0.0f;
        vt->scale_qk[j] = (j < 64 && !(j & 1)) ? (__fp16)(0.0625f * 1.4426950408889634f) : (__fp16)0.0f;
    }
    qurt_hvx_unlock();

    QstreamPool pool = qstream_gqa_pool(h);
    const unsigned char *slab_k0 = mem->gqa_kv[kv_slot].base + 0 * slab_stride;
    const unsigned char *slab_k1 = mem->gqa_kv[kv_slot].base + 1 * slab_stride;
    const unsigned char *slab_v0 = mem->gqa_kv[kv_slot].base + 2 * slab_stride;
    const unsigned char *slab_v1 = mem->gqa_kv[kv_slot].base + 3 * slab_stride;
    const unsigned char *slab_k0_scale = slab_k0 + (size_t)kv_cap * GQA_DATA_BYTES;
    const unsigned char *slab_k1_scale = slab_k1 + (size_t)kv_cap * GQA_DATA_BYTES;
    const unsigned char *slab_v0_scale = slab_v0 + (size_t)kv_cap * GQA_DATA_BYTES;
    const unsigned char *slab_v1_scale = slab_v1 + (size_t)kv_cap * GQA_DATA_BYTES;

    uint64_t fa_hmx_us = 0;
    int64 total_strips = 0;
    const uint64_t t_fa = HAP_perf_get_time_us();
    PF_ZERO(GQA_STAT_COUNT);

    GqaWorkerJob jobs[DENSE_WORKERS];
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w].vt = vt;
        jobs[w].dma_rc = 0;
        jobs[w].queries = queries;
        jobs[w].tok_pos_bytes = tok_pos_bytes;
        jobs[w].tok_mask = tok_mask;
        jobs[w].sc_context = sc_context;
        jobs[w].rows = rows;
        jobs[w].start_pos = start_pos;
        jobs[w].kv_cap = kv_cap;
        jobs[w].q_stride = q_stride;
    }

    QstreamToken wdone;
    for (int qb = 0; qb < n_q_blks; ++qb) {
        const int q_start = qb * query_rows;
        const int cur_nq = rows - q_start < query_rows ? rows - q_start : query_rows;
        const int cur_r_tiles = (cur_nq * GQA_G + 31) / 32;
        const int boff = blk_off[qb];
        const int blen = blk_len[qb];
        const int blen_pad = blen <= 256 ? 256 : ((blen + 255) & ~255);
        const int n_strips = (blen + GQA_BC - 1) / GQA_BC;

        for (int kh = 0; kh < 2; ++kh) {
            const unsigned char *kb = kh ? slab_k1 : slab_k0;
            const unsigned char *vb = kh ? slab_v1 : slab_v0;
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                jobs[w].k_base = kb;
                jobs[w].k_scale_base = kh ? slab_k1_scale : slab_k0_scale;
                jobs[w].v_base = vb;
                jobs[w].v_scale_base = kh ? slab_v1_scale : slab_v0_scale;
                jobs[w].q_start = q_start;
                jobs[w].nq = cur_nq;
                jobs[w].kh = kh;
                jobs[w].boff = boff;
                jobs[w].blen_pad = blen_pad;
                jobs[w].cur_r_tiles = cur_r_tiles;
            }

            run_gqa_workers(pool, gqa_q_load_worker, jobs, &wdone);
            qstream_token_wait(&wdone);

            if (n_strips > 0) {
                const int kv0 = blen < GQA_BC ? blen : GQA_BC;
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    jobs[w].strip_start = 0;
                    jobs[w].kv_rows = kv0;
                    jobs[w].kbuf = 0;
                    jobs[w].vbuf = 0;
                    jobs[w].sbuf = 0;
                }
                run_gqa_workers(pool, gqa_kv_prep_worker, jobs, &wdone);
                qstream_token_wait(&wdone);
                rc = gqa_prep_status(jobs);
                if (rc) { qstream_hmxq_drain(mem); return rc; }

                GqaHmxQkJob qk_jobs[2] = {{0}};
                GqaHmxOJob ou_jobs[2] = {{0}};
                unsigned qk_ticket[2] = {0, 0};
                unsigned ou_ticket[3] = {0, 0, 0};

                const int nc0 = (kv0 + 31) / 32;
                qk_jobs[0] = (GqaHmxQkJob){
                    .q = vt->q_tiles, .k = vt->k_tiles[0], .s = vt->s_tiles[0],
                    .scale = vt->scale_qk, .elapsed = &fa_hmx_us,
                    .row_tiles = cur_r_tiles, .col_tiles = nc0};
                rc = qstream_hmxq_submit(mem, gqa_hmx_qk_job, &qk_jobs[0], &qk_ticket[0]);
                if (rc) { qstream_hmxq_drain(mem); return rc; }

                // Prime K/V block 1 while HMX calculates QK block 0.
                if (n_strips > 1) {
                    const int kv1 = blen - GQA_BC < GQA_BC ? blen - GQA_BC : GQA_BC;
                    for (int w = 0; w < DENSE_WORKERS; ++w) {
                        jobs[w].strip_start = GQA_BC;
                        jobs[w].kv_rows = kv1;
                        jobs[w].kbuf = 1;
                        jobs[w].vbuf = 1;
                        jobs[w].sbuf = 1;
                    }
                    run_gqa_workers(pool, gqa_kv_prep_worker, jobs, &wdone);
                    rc = qstream_hmxq_wait(mem, qk_ticket[0]);
                    qstream_token_wait(&wdone);
                    if (!rc) rc = gqa_prep_status(jobs);
                    if (rc) { qstream_hmxq_drain(mem); return rc; }
                    qk_jobs[1] = (GqaHmxQkJob){
                        .q = vt->q_tiles, .k = vt->k_tiles[1], .s = vt->s_tiles[1],
                        .scale = vt->scale_qk, .elapsed = &fa_hmx_us,
                        .row_tiles = cur_r_tiles, .col_tiles = (kv1 + 31) / 32};
                    rc = qstream_hmxq_submit(mem, gqa_hmx_qk_job, &qk_jobs[1], &qk_ticket[1]);
                    if (rc) { qstream_hmxq_drain(mem); return rc; }
                } else {
                    rc = qstream_hmxq_wait(mem, qk_ticket[0]);
                    if (rc) { qstream_hmxq_drain(mem); return rc; }
                }

                for (int s = 0; s < n_strips; ++s) {
                    ++total_strips;
                    const int kbuf = s & 1;
                    const int vbuf = s % 3;
                    const int sbuf = s & 1;
                    const int strip_start = s * GQA_BC;
                    const int kv_rows = blen - strip_start < GQA_BC ? blen - strip_start : GQA_BC;
                    const int n_col_tiles = (kv_rows + 31) / 32;
                    rc = qstream_hmxq_wait(mem, qk_ticket[sbuf]);
                    if (rc) { qstream_hmxq_drain(mem); return rc; }

                    // QK(s+1) is already queued: run HVX softmax(s) concurrently.
                    for (int w = 0; w < DENSE_WORKERS; ++w) {
                        jobs[w].strip_start = strip_start;
                        jobs[w].kv_rows = kv_rows;
                        jobs[w].kbuf = kbuf;
                        jobs[w].vbuf = vbuf;
                        jobs[w].sbuf = sbuf;
                        jobs[w].n_col_tiles = n_col_tiles;
                        jobs[w].step = s;
                    }
                    run_gqa_workers(pool, gqa_softmax_worker, jobs, &wdone);
                    qstream_token_wait(&wdone);

                    GqaHmxOJob *oj = &ou_jobs[sbuf];
                    *oj = (GqaHmxOJob){
                        .d = vt->d_tiles[sbuf], .o_prev = vt->o_tiles[kbuf],
                        .p = vt->p_tiles[sbuf], .v = vt->v_tiles[vbuf],
                        .scale = vt->scale_id, .o = vt->o_tiles[kbuf ^ 1],
                        .elapsed = &fa_hmx_us, .row_tiles = cur_r_tiles,
                        .col_tiles = n_col_tiles, .step = s};
                    rc = qstream_hmxq_submit(mem, gqa_hmx_o_job, oj, &ou_ticket[vbuf]);
                    if (rc) { qstream_hmxq_drain(mem); return rc; }

                    // Prepare block s+2 into a third V tile. Before recycling a
                    // tile, retire the O-update that still consumes its prior data.
                    if (s + 2 < n_strips) {
                        const int next = s + 2;
                        const int next_start = next * GQA_BC;
                        const int next_kv = blen - next_start < GQA_BC ? blen - next_start : GQA_BC;
                        const int next_vbuf = next % 3;
                        if (ou_ticket[next_vbuf]) {
                            rc = qstream_hmxq_wait(mem, ou_ticket[next_vbuf]);
                            if (rc) { qstream_hmxq_drain(mem); return rc; }
                        }
                        for (int w = 0; w < DENSE_WORKERS; ++w) {
                            jobs[w].strip_start = next_start;
                            jobs[w].kv_rows = next_kv;
                            jobs[w].kbuf = next & 1;
                            jobs[w].vbuf = next_vbuf;
                            jobs[w].sbuf = next & 1;
                        }
                        run_gqa_workers(pool, gqa_kv_prep_worker, jobs, &wdone);
                        qstream_token_wait(&wdone);
                        rc = gqa_prep_status(jobs);
                        if (rc) { qstream_hmxq_drain(mem); return rc; }
                        GqaHmxQkJob *qj = &qk_jobs[next & 1];
                        *qj = (GqaHmxQkJob){
                            .q = vt->q_tiles, .k = vt->k_tiles[next & 1],
                            .s = vt->s_tiles[next & 1], .scale = vt->scale_qk,
                            .elapsed = &fa_hmx_us, .row_tiles = cur_r_tiles,
                            .col_tiles = (next_kv + 31) / 32};
                        rc = qstream_hmxq_submit(mem, gqa_hmx_qk_job, qj, &qk_ticket[next & 1]);
                        if (rc) { qstream_hmxq_drain(mem); return rc; }
                    }
                }
                rc = qstream_hmxq_drain(mem);
                if (rc) return rc;
            }

            const int out_buf = n_strips & 1;
            for (int w = 0; w < DENSE_WORKERS; ++w) jobs[w].out_buf = out_buf;
            run_gqa_workers(pool, gqa_o_store_gate_worker, jobs, &wdone);
            qstream_token_wait(&wdone);
        }
    }

    const uint64_t dt_fa = HAP_perf_get_time_us() - t_fa;

    // 2. Fused HMX attn_output projection (sc_context -> result)
    const uint64_t t_out = HAP_perf_get_time_us();
    DenseOutTarget tgt_out = {.split_gdn = 0, .head_major_in = 0, .output = result};
    rc = hmx_dense_gemm_core(h, mem, mem->arenas[arena_out].base + off_out,
                             HMX_QTYPE_Q4_0, 4096, 2048, rows, sc_context, &tgt_out);
    if (rc) return rc;
    const uint64_t dt_out = HAP_perf_get_time_us() - t_out;

    stats[0] = (int64)dt_inv;
    stats[1] = (int64)(dt_fa > fa_hmx_us ? dt_fa - fa_hmx_us : 0);
    stats[2] = (int64)fa_hmx_us;
    stats[3] = (int64)dt_out;
    stats[4] = (int64)(HAP_perf_get_time_us() - t_start);
    stats[5] = total_strips;
    return 0;
}

static int gqa_prefill_impl(remote_handle64 h, HmxMemory *mem,
                            int kv_slot, int kv_cap,
                            int kv_dirty_start, int kv_dirty_count,
                            int arena_out, int off_out,
                            int scratch_arena,
                            int rows, int start_pos, int query_rows,
                            const float *queries,
                            const int *blk_off,
                            const int *blk_len,
                            const unsigned char *tok_pos_bytes,
                            const unsigned char *tok_mask,
                            float *result,
                            int64 *stats) {
    if (!mem || !mem->arenas[scratch_arena].base ||
        (size_t)rows * 4096 * sizeof(float) > (size_t)mem->arenas[scratch_arena].bytes)
        return 22;
    return gqa_prefill_impl_ex(h, mem, kv_slot, kv_cap, kv_dirty_start, kv_dirty_count,
                               arena_out, off_out, (float *)mem->arenas[scratch_arena].base,
                               rows, start_pos, query_rows, queries, 8192,
                               blk_off, blk_len, tok_pos_bytes, tok_mask, result, stats);
}

static int gqa_prefill_validate_args(int kv_slot, int kv_cap, int kv_dirty_start, int kv_dirty_count,
                                     int arena_out, int off_out, int scratch_arena,
                                     int rows, int start_pos,
                                     const float *queries, int nq,
                                     const int *blk_off, int nboff,
                                     const int *blk_len, int nblen,
                                     const unsigned char *tok_pos_bytes, int ntpos,
                                     const unsigned char *tok_mask, int ntmask,
                                     const int64 *stats, int nstats) {
    const int query_rows = gqa_query_rows(rows, nboff);
    const int n_q_blks = nboff;
    if (kv_slot < 0 || kv_slot >= 10 || kv_cap <= 0 || (kv_cap & 31) ||
        kv_dirty_start < 0 || kv_dirty_count < 0 || kv_dirty_start + kv_dirty_count > kv_cap ||
        arena_out < 0 || arena_out >= HMX_MAX_ARENAS || off_out < 0 || (off_out & 127) ||
        scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
        rows < 1 || rows > 1024 || start_pos < 0 ||
        !queries || nq != rows * 8192 ||
        !query_rows || !blk_off || !blk_len || nblen != n_q_blks ||
        !tok_pos_bytes || ntpos < 2 || !tok_mask || ntmask < 256 ||
        !stats || nstats != GQA_STAT_COUNT)
        return 22;
    for (int qb = 0; qb < n_q_blks; ++qb) {
        if (blk_off[qb] >= 0) {
            const int boff = blk_off[qb];
            const int blen = blk_len[qb];
            if (blen < 0) return 22;
            const int blen_pad = blen <= 256 ? 256 : ((blen + 255) & ~255);
            if ((size_t)ntpos < (size_t)(boff + blen_pad) * 2 ||
                (size_t)ntmask < (size_t)(boff + blen_pad) * 8)
                return 22;
        }
    }
    return 0;
}

int qstream_gqa_prefill(remote_handle64 h,
                        int kv_slot, int kv_cap,
                        int kv_dirty_start, int kv_dirty_count,
                        int arena_out, int off_out,
                        int scratch_arena,
                        int rows, int start_pos,
                        const float *queries, int nq,
                        const int *blk_off, int nboff,
                        const int *blk_len, int nblen,
                        const unsigned char *tok_pos_bytes, int ntpos,
                        const unsigned char *tok_mask, int ntmask,
                        float *result, int nres,
                        int64 *stats, int nstats) {
    if (gqa_prefill_validate_args(kv_slot, kv_cap, kv_dirty_start, kv_dirty_count,
                                  arena_out, off_out, scratch_arena, rows, start_pos,
                                  queries, nq, blk_off, nboff, blk_len, nblen,
                                  tok_pos_bytes, ntpos, tok_mask, ntmask, stats, nstats) ||
        !result || nres != rows * 2048)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    return gqa_prefill_impl(h, mem, kv_slot, kv_cap, kv_dirty_start, kv_dirty_count,
                            arena_out, off_out, scratch_arena, rows, start_pos, gqa_query_rows(rows, nboff),
                            queries, blk_off, blk_len, tok_pos_bytes, tok_mask, result, stats);
}

int qstream_gqa_prefill_state(remote_handle64 h,
                              int kv_slot, int kv_cap,
                              int kv_dirty_start, int kv_dirty_count,
                              int arena_out, int off_out,
                              int scratch_arena,
                              int state_arena, int off_out_state,
                              int rows, int start_pos,
                              const float *queries, int nq,
                              const int *blk_off, int nboff,
                              const int *blk_len, int nblen,
                              const unsigned char *tok_pos_bytes, int ntpos,
                              const unsigned char *tok_mask, int ntmask,
                              int64 *stats, int nstats) {
    if (gqa_prefill_validate_args(kv_slot, kv_cap, kv_dirty_start, kv_dirty_count,
                                  arena_out, off_out, scratch_arena, rows, start_pos,
                                  queries, nq, blk_off, nboff, blk_len, nblen,
                                  tok_pos_bytes, ntpos, tok_mask, ntmask, stats, nstats) ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        off_out_state < 0 || (off_out_state & 127))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[state_arena].base)
        return 22;
    if ((size_t)off_out_state + (size_t)rows * 2048 * sizeof(float) > (size_t)mem->arenas[state_arena].bytes)
        return 22;
    float *result = (float *)(mem->arenas[state_arena].base + off_out_state);
    return gqa_prefill_impl(h, mem, kv_slot, kv_cap, kv_dirty_start, kv_dirty_count,
                            arena_out, off_out, scratch_arena, rows, start_pos, gqa_query_rows(rows, nboff),
                            queries, blk_off, blk_len, tok_pos_bytes, tok_mask, result, stats);
}

// =========================================================================
// Phase 7C Full-DSP GQA Pipeline (QKV + Norm/RoPE/KV + QSA Indexer + FA + Out)
// Zero Host CPU round-trips during GQA prefill -> eliminates WALT DVFS trap!
// =========================================================================

// Double-precision-converged reciprocal square root (zero libm/PLT calls, matches 1.0f/sqrtf to ~0 ULP!).
static inline float gqa_exact_rsqrt_f32(float x) {
    // Hardware sfrecipa-style fast single-precision + 1 double-precision NR polish (0 ULP vs 1/sqrtf, 3x faster!)
    union { float f; uint32_t u; } v = { .f = x };
    v.u = 0x5f3759dfu - (v.u >> 1);
    float y = v.f;
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    double dy = (double)y;
    dy = dy * (1.5 - 0.5 * (double)x * dy * dy);
    return (float)dy;
}

static inline float gqa_exact_rcp_f32(float x) {
    // Fast float NR + 1 double-precision NR polish (0 ULP vs 1.0f/x, 0 PLT calls!)
    union { float f; uint32_t u; } v = { .f = x };
    v.u = 0x7ef311c3u - v.u;
    float y = v.f;
    y = y * (2.f - x * y);
    y = y * (2.f - x * y);
    double dy = (double)y;
    dy = dy * (2.0 - (double)x * dy);
    return (float)dy;
}

// Exact sequential norm+RoPE matching ARM64 (-ffp-contract=fast) without FMA mismatch.
static inline void gqa_exact_norm_rope_hvx(float *v, int n, const float *w, const float *c, const float *s) {
    float sum = 0.f;
    for (int j = 0; j < n; ++j) sum += v[j] * v[j];
    const float inv_n = (n == 256) ? (1.f / 256.f) : (1.f / 128.f);
    const float f = gqa_exact_rsqrt_f32(sum * inv_n + 1e-6f);
    const HVX_Vector vf = constant_sf(f);
    HVX_UVector *vx = (HVX_UVector *)v;
    const HVX_UVector *vw = (const HVX_UVector *)w;
    const int nvec = n / 32;
    for (int i = 0; i < nvec; ++i)
        vx[i] = Q6_Vsf_vmpy_VsfVsf(vx[i], Q6_Vsf_vmpy_VsfVsf(vf, vw[i]));
    const HVX_Vector vc = *(const HVX_UVector *)c;
    const HVX_Vector vs = *(const HVX_UVector *)s;
    const HVX_Vector vl = vx[0];
    const HVX_Vector vr = vx[1];
    vx[0] = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vl, vc), Q6_Vsf_vmpy_VsfVsf(vr, vs));
    vx[1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vr, vc), Q6_Vsf_vmpy_VsfVsf(vl, vs));
}

// Fast HVX norm+RoPE for Q heads (16 heads/row; Q is immediately cast to FP16 in gqa_q_load_worker so 1-ULP FP32 sum order doesn't matter).
static inline void gqa_fast_norm_rope_hvx(float *v, int n, const float *w, const float *c, const float *s) {
    HVX_UVector *vx = (HVX_UVector *)v;
    const HVX_UVector *vw = (const HVX_UVector *)w;
    const int nvec = n / 32;
    HVX_Vector vsum = Q6_Vsf_vmpy_VsfVsf(vx[0], vx[0]);
    for (int i = 1; i < nvec; ++i)
        vsum = Q6_Vsf_vadd_VsfVsf(vsum, Q6_Vsf_vmpy_VsfVsf(vx[i], vx[i]));
    vsum = gqa_vreduce_sum_sf(vsum);
    float sbuf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)sbuf = vsum;
    const float sum = sbuf[0];
    const float inv_n = (n == 256) ? (1.f / 256.f) : (1.f / 128.f);
    const float f = gqa_exact_rsqrt_f32(sum * inv_n + 1e-6f);
    const HVX_Vector vf = constant_sf(f);
    for (int i = 0; i < nvec; ++i)
        vx[i] = Q6_Vsf_vmpy_VsfVsf(vx[i], Q6_Vsf_vmpy_VsfVsf(vf, vw[i]));
    const HVX_Vector vc = *(const HVX_UVector *)c;
    const HVX_Vector vs = *(const HVX_UVector *)s;
    const HVX_Vector vl = vx[0];
    const HVX_Vector vr = vx[1];
    vx[0] = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vl, vc), Q6_Vsf_vmpy_VsfVsf(vr, vs));
    vx[1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vr, vc), Q6_Vsf_vmpy_VsfVsf(vl, vs));
}

static inline void gqa_pack_q8_n_hvx(const float *x, int n, unsigned char *dst_i8, float *dst_scale) {
    const HVX_UVector *vx = (const HVX_UVector *)x;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const int nvec = n / 32;
    HVX_Vector vmax = Q6_V_vzero();
    for (int i = 0; i < nvec; ++i)
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(vx[i], abs_mask));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, 4));
    float mbuf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)mbuf = vmax;
    const float peak = mbuf[0];
    const int ng = n / 128;
    if (peak == 0.f) {
        for (int g = 0; g < ng; ++g) ((HVX_UVector *)dst_i8)[g] = Q6_V_vzero();
        *dst_scale = 0.f;
        return;
    }
    // Exact float peak / 127.0f (0 ULP vs ARM64 peak / 127.f) and exact 1.0f / sc without softfloat PLT
    const float sc = (float)((double)peak * (1.0 / 127.0));
    *dst_scale = sc;
    const HVX_Vector vinv = constant_sf(gqa_exact_rcp_f32(sc));
    const HVX_Vector v_lo = constant_sf(-127.f);
    const HVX_Vector v_hi = constant_sf(127.f);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x4b400000);
    for (int g = 0; g < ng; ++g) {
        HVX_Vector wv[4];
        for (int i = 0; i < 4; ++i) {
            HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(vx[4 * g + i], vinv);
            s = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(s, v_lo), v_hi);
            wv[i] = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(s, v_magic), v_magic);
        }
        HVX_Vector h0 = Q6_Vh_vpacke_VwVw(wv[1], wv[0]);
        HVX_Vector h1 = Q6_Vh_vpacke_VwVw(wv[3], wv[2]);
        ((HVX_UVector *)dst_i8)[g] = Q6_Vb_vpacke_VhVh(h1, h0);
    }
}

static inline int32_t gqa_hsum_s32_hvx(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    int32_t buf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)buf = v;
    return buf[0];
}

enum {
    QSA_RATIO = 4,
    QSA_TOPK = 512,
    QSA_DENSE_LIMIT = 2051,
    QSA_MAX_BLKS = 16416,
    QSA_MAX_QBLKS = 16,
    QSA_MAX_POS_TOTAL = 262144 // 16 qblks * 16384 max padded tokens
};

typedef struct {
    int blk_off[QSA_MAX_QBLKS];
    int blk_len[QSA_MAX_QBLKS];
    int32_t q_sels[1024][QSA_TOPK]; // 2 MiB: selected 512 block IDs per query row
    uint8_t q_dense[1024];
    int32_t q_tail_start[1024];
    // Per-worker score & index scratch for Top-512 selection (8 * 16416 * 8B = 1 MiB)
    float worker_scores[DENSE_WORKERS][QSA_MAX_BLKS];
    int32_t worker_idx[DENSE_WORKERS][QSA_MAX_BLKS];
    // Per-qblock union building scratch (parallelized across QSA_MAX_QBLKS!)
    uint64_t qsa_blk_mask[DENSE_WORKERS][QSA_MAX_BLKS];
    int32_t qsa_blk_list[QSA_MAX_QBLKS][QSA_MAX_BLKS];
    uint64_t qsa_blk_bmask[QSA_MAX_QBLKS][QSA_MAX_BLKS];
    int32_t qb_list_cnt[QSA_MAX_QBLKS];
    int32_t qb_sparse_cnt[QSA_MAX_QBLKS];
    int32_t qb_min_tail_start[QSA_MAX_QBLKS];
    uint16_t tok_pos[QSA_MAX_POS_TOTAL] __attribute__((aligned(128)));      // 512 KiB
    uint8_t tok_mask[QSA_MAX_POS_TOTAL * 8] __attribute__((aligned(128)));  // 2 MiB
} GqaQsaScratch;

typedef struct {
    float *raw_qkv;
    const float *q_norm, *k_norm, *idx_k_norm;
    const float *rope_cs;
    unsigned char *slab_k0, *slab_k1, *slab_v0, *slab_v1;
    float *k0_sc, *k1_sc, *v0_sc, *v1_sc;
    unsigned char *qsa_k_data; // [qsa_cap_blks, 128] int8
    float *qsa_k_scale;        // [qsa_cap_blks] float
    float *qsa_raw_ring;       // [16, 128] float (at end of qsa slab)
    int rows, start_pos, worker;
    QstreamToken *done;
} GqaFullPrepJob;

static __attribute__((noinline)) void gqa_full_prep_worker(void *opaque) {
    GqaFullPrepJob *j = opaque;
    // 1. Q/K Norm + RoPE + Q8 KV writeback for rows assigned to this worker
    for (int r = j->worker; r < j->rows; r += DENSE_WORKERS) {
        float *row = j->raw_qkv + (size_t)r * 9856;
        const float *c = j->rope_cs + (size_t)r * 64;
        const float *s = c + 32;
        const int pos = j->start_pos + r;
        gqa_exact_norm_rope_hvx(row + 8192, 256, j->k_norm, c, s);
        gqa_exact_norm_rope_hvx(row + 8448, 256, j->k_norm, c, s);
        gqa_pack_q8_n_hvx(row + 8192, 256, j->slab_k0 + (size_t)pos * GQA_DATA_BYTES, j->k0_sc + pos);
        gqa_pack_q8_n_hvx(row + 8448, 256, j->slab_k1 + (size_t)pos * GQA_DATA_BYTES, j->k1_sc + pos);
        gqa_pack_q8_n_hvx(row + 8704, 256, j->slab_v0 + (size_t)pos * GQA_DATA_BYTES, j->v0_sc + pos);
        gqa_pack_q8_n_hvx(row + 8960, 256, j->slab_v1 + (size_t)pos * GQA_DATA_BYTES, j->v1_sc + pos);
        for (int h = 0; h < 16; ++h)
            gqa_fast_norm_rope_hvx(row + h * 512, 256, j->q_norm, c, s);
    }
    // 2. QSA K 4-token block pooling (for blocks fully inside this batch; start_pos % 4 == 0 in prefill)
    const int b_start = (j->start_pos + QSA_RATIO - 1) / QSA_RATIO;
    const int b_end = (j->start_pos + j->rows) / QSA_RATIO;
    for (int b = b_start + j->worker; b < b_end; b += DENSE_WORKERS) {
        const int base = b * QSA_RATIO - j->start_pos;
        const HVX_UVector *r0 = (const HVX_UVector *)(j->raw_qkv + (size_t)(base + 0) * 9856 + 9728);
        const HVX_UVector *r1 = (const HVX_UVector *)(j->raw_qkv + (size_t)(base + 1) * 9856 + 9728);
        const HVX_UVector *r2 = (const HVX_UVector *)(j->raw_qkv + (size_t)(base + 2) * 9856 + 9728);
        const HVX_UVector *r3 = (const HVX_UVector *)(j->raw_qkv + (size_t)(base + 3) * 9856 + 9728);
        const HVX_Vector quarter = constant_sf(0.25f);
        float pooled[128] __attribute__((aligned(128)));
        HVX_Vector *pd = (HVX_Vector *)pooled;
        for (int i = 0; i < 4; ++i) {
            HVX_Vector s01 = Q6_Vsf_vadd_VsfVsf(r0[i], r1[i]);
            HVX_Vector s23 = Q6_Vsf_vadd_VsfVsf(r2[i], r3[i]);
            pd[i] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(s01, s23), quarter);
        }
        // b * 4 has position = start_pos + base, so rope_cs[base] has exact cos/sin for b * 4!
        const float *c = j->rope_cs + (size_t)base * 64;
        const float *s = c + 32;
        gqa_exact_norm_rope_hvx(pooled, 128, j->idx_k_norm, c, s);
        gqa_pack_q8_n_hvx(pooled, 128, j->qsa_k_data + (size_t)b * 128, j->qsa_k_scale + b);
    }
    qstream_token_done(j->done);
}

// Fast in-place quickselect for top-K descending (tie-break by ascending block id).
static inline int qsa_better(const float *scores, int32_t a, int32_t b) {
    const float sa = scores[a], sb = scores[b];
    return (sa != sb) ? (sa > sb) : (a < b);
}

static void qsa_nth_element_512(int32_t *arr, int n, const float *scores) {
    int lo = 0, hi = n - 1;
    const int k = QSA_TOPK;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (qsa_better(scores, arr[mid], arr[lo])) { int32_t t = arr[lo]; arr[lo] = arr[mid]; arr[mid] = t; }
        if (qsa_better(scores, arr[hi], arr[lo]))  { int32_t t = arr[lo]; arr[lo] = arr[hi];  arr[hi] = t; }
        if (qsa_better(scores, arr[hi], arr[mid])) { int32_t t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t; }
        // Now arr[lo] >= arr[mid] >= arr[hi]; move median arr[mid] to arr[hi] as pivot
        { int32_t t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t; }
        int32_t pivot = arr[hi];
        int i = lo;
        for (int j = lo; j < hi; ++j) {
            if (qsa_better(scores, arr[j], pivot)) {
                int32_t t = arr[i]; arr[i] = arr[j]; arr[j] = t;
                ++i;
            }
        }
        int32_t t = arr[i]; arr[i] = arr[hi]; arr[hi] = t;
        if (i == k) break;
        if (i < k) lo = i + 1;
        else hi = i - 1;
    }
}

typedef struct {
    const float *raw_qkv;
    const float *idx_q_norm;
    const float *rope_cs;
    const unsigned char *qsa_k_data;
    const float *qsa_k_scale;
    GqaQsaScratch *qsc;
    int rows, start_pos, worker;
    QstreamToken *done;
} GqaQsaScoreJob;

static __attribute__((noinline)) void gqa_qsa_score_worker(void *opaque) {
    GqaQsaScoreJob *j = opaque;
    const int w = j->worker;
    GqaQsaScratch *qsc = j->qsc;
    float *scores = qsc->worker_scores[w];
    int32_t *idx = qsc->worker_idx[w];
    const HVX_Vector v_zero = Q6_V_vzero();
    for (int r = w; r < j->rows; r += DENSE_WORKERS) {
        const int pos = j->start_pos + r;
        const int n_full = (pos + 1) / QSA_RATIO;
        if (n_full <= QSA_TOPK) {
            qsc->q_dense[r] = 1;
            continue;
        }
        qsc->q_dense[r] = 0;
        qsc->q_tail_start[r] = n_full * QSA_RATIO;
        const float *q_in = j->raw_qkv + (size_t)r * 9856 + 9216;
        const float *c = j->rope_cs + (size_t)r * 64;
        const float *s = c + 32;
        unsigned char q_bytes[4][128] __attribute__((aligned(128)));
        float q_sc[4];
        for (int h = 0; h < 4; ++h) {
            float tmp[128] __attribute__((aligned(128)));
            memcpy(tmp, q_in + h * 128, 128 * sizeof(float));
            gqa_exact_norm_rope_hvx(tmp, 128, j->idx_q_norm, c, s);
            gqa_pack_q8_n_hvx(tmp, 128, q_bytes[h], &q_sc[h]);
        }
        const HVX_Vector vq0 = *(const HVX_Vector *)q_bytes[0];
        const HVX_Vector vq1 = *(const HVX_Vector *)q_bytes[1];
        const HVX_Vector vq2 = *(const HVX_Vector *)q_bytes[2];
        const HVX_Vector vq3 = *(const HVX_Vector *)q_bytes[3];
        const HVX_Vector vqs0 = constant_sf(q_sc[0]);
        const HVX_Vector vqs1 = constant_sf(q_sc[1]);
        const HVX_Vector vqs2 = constant_sf(q_sc[2]);
        const HVX_Vector vqs3 = constant_sf(q_sc[3]);
        const unsigned char *k_data = j->qsa_k_data;
        const float *k_scale = j->qsa_k_scale;
        int b = 0;
        // Process 32 blocks at a time: batch 32*4 dot products into 4 HVX vectors, then vectorize ReLU+sum!
        // Uses 3-step intra-vector reduction to sum 32 words -> 4 blocks per vector -> 32 blocks with zero scalar stalls.
        for (; b + 32 <= n_full; b += 32) {
            if (b + 64 <= n_full)
                hex_l2fetch(k_data + (size_t)(b + 32) * 128, 4096, 1, 4096);
            int32_t d0_buf[32] __attribute__((aligned(128)));
            int32_t d1_buf[32] __attribute__((aligned(128)));
            int32_t d2_buf[32] __attribute__((aligned(128)));
            int32_t d3_buf[32] __attribute__((aligned(128)));
            for (int u = 0; u < 32; u += 4) {
                const HVX_Vector vk0 = *(const HVX_UVector *)(k_data + (size_t)(b + u + 0) * 128);
                const HVX_Vector vk1 = *(const HVX_UVector *)(k_data + (size_t)(b + u + 1) * 128);
                const HVX_Vector vk2 = *(const HVX_UVector *)(k_data + (size_t)(b + u + 2) * 128);
                const HVX_Vector vk3 = *(const HVX_UVector *)(k_data + (size_t)(b + u + 3) * 128);
                // Pack 4 blocks' horizontal sums into 1 reduction tree per head using vshuff / rotate!
                // Wait: for 4 vectors (a0,a1,a2,a3) of 32 int32s each:
                // Even simpler: reduce each from 32->16->8->4 via vadd(v, vror(v,64/32/16)) ->
                // Actually, vdealvdd / vpack / vshuff:
                // Let s0 = vadd(a0, vror(a0, 64)) (16 sums in low 16 lanes), etc.
                // Or transpose 4x32 -> 4 sums in 4 lanes in 4 instructions!
                // Step 1: reduce 32->4 lanes by rotating 64, 32, 16? No, 32->16 (ror 64), 16->8 (ror 32), 8->4 (ror 16) leaves
                // identical sums in 4 lanes, NOT interleaved. Instead:
                // Pairwise reduce: vpack / vdeal / vaddw?
                // Even better: Q6_W_vdeal_VVR(b, a, -4): separates even & odd words!
                // Adding lo + hi of vdeal(b, a, -4) reduces BOTH a (in even? no, a in low 16, b in high 16) in 1 instruction!
                // Let's verify: vdeal(v1, v0, -4) produces pair (hi, lo) where:
                //   lo = [v0[0], v0[2], ..., v0[30], v1[0], v1[2], ..., v1[30]]
                //   hi = [v0[1], v0[3], ..., v0[31], v1[1], v1[3], ..., v1[31]]
                // Then lo + hi has [sum_pairs(v0) in lanes 0..15, sum_pairs(v1) in lanes 16..31]!
                // Repeat with (r23, r01):
                //   vdeal(r23, r01, -4) -> lo+hi has [sum_quads(v0) in 0..7, sum_quads(v1) in 8..15, sum_quads(v2) in 16..23, sum_quads(v3) in 24..31]!
                // That collapses 4 vectors (128 words) into ONE vector of 32 words (8 words per block) in just 3 vdeal+vadd steps!
                // Then 3 more ror+vadd (or 3 more vdeal+vadd for 4 heads simultaneously!) collapses 4 blocks x 4 heads into ONE single vector of 16 int32 sums!
                const HVX_Vector p00 = Q6_Vw_vrmpy_VbVb(vk0, vq0);
                const HVX_Vector p01 = Q6_Vw_vrmpy_VbVb(vk1, vq0);
                const HVX_Vector p02 = Q6_Vw_vrmpy_VbVb(vk2, vq0);
                const HVX_Vector p03 = Q6_Vw_vrmpy_VbVb(vk3, vq0);
                HVX_VectorPair d;
                d = Q6_W_vdeal_VVR(p01, p00, -4); const HVX_Vector r0_01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(p03, p02, -4); const HVX_Vector r0_23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(r0_23, r0_01, -4); const HVX_Vector r0_q = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));

                const HVX_Vector p10 = Q6_Vw_vrmpy_VbVb(vk0, vq1);
                const HVX_Vector p11 = Q6_Vw_vrmpy_VbVb(vk1, vq1);
                const HVX_Vector p12 = Q6_Vw_vrmpy_VbVb(vk2, vq1);
                const HVX_Vector p13 = Q6_Vw_vrmpy_VbVb(vk3, vq1);
                d = Q6_W_vdeal_VVR(p11, p10, -4); const HVX_Vector r1_01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(p13, p12, -4); const HVX_Vector r1_23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(r1_23, r1_01, -4); const HVX_Vector r1_q = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));

                const HVX_Vector p20 = Q6_Vw_vrmpy_VbVb(vk0, vq2);
                const HVX_Vector p21 = Q6_Vw_vrmpy_VbVb(vk1, vq2);
                const HVX_Vector p22 = Q6_Vw_vrmpy_VbVb(vk2, vq2);
                const HVX_Vector p23 = Q6_Vw_vrmpy_VbVb(vk3, vq2);
                d = Q6_W_vdeal_VVR(p21, p20, -4); const HVX_Vector r2_01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(p23, p22, -4); const HVX_Vector r2_23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(r2_23, r2_01, -4); const HVX_Vector r2_q = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));

                const HVX_Vector p30 = Q6_Vw_vrmpy_VbVb(vk0, vq3);
                const HVX_Vector p31 = Q6_Vw_vrmpy_VbVb(vk1, vq3);
                const HVX_Vector p32 = Q6_Vw_vrmpy_VbVb(vk2, vq3);
                const HVX_Vector p33 = Q6_Vw_vrmpy_VbVb(vk3, vq3);
                d = Q6_W_vdeal_VVR(p31, p30, -4); const HVX_Vector r3_01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(p33, p32, -4); const HVX_Vector r3_23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(r3_23, r3_01, -4); const HVX_Vector r3_q = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));

                // Now combine r0_q & r1_q -> 4 words per block (h0: 0..15, h1: 16..31)
                d = Q6_W_vdeal_VVR(r1_q, r0_q, -4); const HVX_Vector r01_8 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                d = Q6_W_vdeal_VVR(r3_q, r2_q, -4); const HVX_Vector r23_8 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                // Combine r01_8 & r23_8 -> 2 words per (head, block)
                d = Q6_W_vdeal_VVR(r23_8, r01_8, -4); const HVX_Vector r_all2 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                // Final pair add: vdeal(v_zero, r_all2, -4) -> lo+hi has 16 final sums in lanes 0..15:
                // lanes 0..3 = h0 (b0..b3), 4..7 = h1 (b0..b3), 8..11 = h2 (b0..b3), 12..15 = h3 (b0..b3)!
                d = Q6_W_vdeal_VVR(v_zero, r_all2, -4);
                const HVX_Vector r_fin = Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
                int32_t tbuf[32] __attribute__((aligned(128)));
                *(HVX_Vector *)tbuf = r_fin;
                for (int k = 0; k < 4; ++k) {
                    d0_buf[u + k] = tbuf[0 + k];
                    d1_buf[u + k] = tbuf[4 + k];
                    d2_buf[u + k] = tbuf[8 + k];
                    d3_buf[u + k] = tbuf[12 + k];
                }
            }
            const HVX_Vector vbs = *(const HVX_UVector *)(k_scale + b);
            const HVX_Vector vs0 = Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(*(const HVX_Vector *)d0_buf), Q6_Vsf_vmpy_VsfVsf(vqs0, vbs)));
            const HVX_Vector vs1 = Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(*(const HVX_Vector *)d1_buf), Q6_Vsf_vmpy_VsfVsf(vqs1, vbs)));
            const HVX_Vector vs2 = Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(*(const HVX_Vector *)d2_buf), Q6_Vsf_vmpy_VsfVsf(vqs2, vbs)));
            const HVX_Vector vs3 = Q6_Vsf_vmax_VsfVsf(v_zero, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(*(const HVX_Vector *)d3_buf), Q6_Vsf_vmpy_VsfVsf(vqs3, vbs)));
            const HVX_Vector vsum = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(vs0, vs1), vs2), vs3);
            *(HVX_UVector *)(scores + b) = vsum;
            // Vectorized idx fill: b+0..b+31
            static const int32_t iota32[32] __attribute__((aligned(128))) = {
                0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
                16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
            };
            *(HVX_UVector *)(idx + b) = Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(b), *(const HVX_Vector *)iota32);
        }
        const float qs0 = q_sc[0], qs1 = q_sc[1], qs2 = q_sc[2], qs3 = q_sc[3];
        for (; b < n_full; ++b) {
            const HVX_Vector vk = *(const HVX_UVector *)(k_data + (size_t)b * 128);
            const int32_t d0 = gqa_hsum_s32_hvx(Q6_Vw_vrmpy_VbVb(vk, vq0));
            const int32_t d1 = gqa_hsum_s32_hvx(Q6_Vw_vrmpy_VbVb(vk, vq1));
            const int32_t d2 = gqa_hsum_s32_hvx(Q6_Vw_vrmpy_VbVb(vk, vq2));
            const int32_t d3 = gqa_hsum_s32_hvx(Q6_Vw_vrmpy_VbVb(vk, vq3));
            const float bs = k_scale[b];
            float sum = 0.f;
            float s0 = (float)d0 * (qs0 * bs); if (s0 > 0.f) sum += s0;
            float s1 = (float)d1 * (qs1 * bs); if (s1 > 0.f) sum += s1;
            float s2 = (float)d2 * (qs2 * bs); if (s2 > 0.f) sum += s2;
            float s3 = (float)d3 * (qs3 * bs); if (s3 > 0.f) sum += s3;
            scores[b] = sum;
            idx[b] = b;
        }
        qsa_nth_element_512(idx, n_full, scores);
        // Copy top-512 selected block IDs (order does not affect bitmask union!)
        memcpy(qsc->q_sels[r], idx, QSA_TOPK * sizeof(int32_t));
    }
    (void)v_zero;
    qstream_token_done(j->done);
}

static void qsa_sort_i32(int32_t *a, int n) {
    // Simple iterative shellsort for up to ~2500 block IDs (fast, zero recursion stack risk).
    for (int gap = n >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < n; ++i) {
            int32_t v = a[i];
            int j = i;
            while (j >= gap && a[j - gap] > v) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = v;
        }
    }
}

typedef struct {
    GqaQsaScratch *qsc;
    int rows, start_pos, n_q_blks, worker;
    QstreamToken *done;
} QsaBuildJob;

static __attribute__((noinline)) void qsa_build_pass1_worker(void *opaque) {
    QsaBuildJob *j = opaque;
    GqaQsaScratch *qsc = j->qsc;
    uint64_t *bmask = qsc->qsa_blk_mask[j->worker];
    for (int qb = j->worker; qb < j->n_q_blks; qb += DENSE_WORKERS) {
        const int q0 = qb * GQA_BR;
        const int nq = j->rows - q0 < GQA_BR ? j->rows - q0 : GQA_BR;
        int all_dense = 1;
        for (int r = 0; r < nq; ++r) {
            if (!qsc->q_dense[q0 + r]) { all_dense = 0; break; }
        }
        if (all_dense) {
            qsc->blk_off[qb] = -1;
            qsc->blk_len[qb] = j->start_pos + q0 + nq;
            qsc->qb_list_cnt[qb] = 0;
            continue;
        }
        int32_t *blist = qsc->qsa_blk_list[qb];
        uint64_t *bm_out = qsc->qsa_blk_bmask[qb];
        int list_cnt = 0;
        int min_tail_blk = (j->start_pos + q0) / QSA_RATIO;
        int min_tail_start = j->start_pos + q0;
        for (int r = 0; r < nq; ++r) {
            const uint64_t bit = 1ULL << r;
            if (qsc->q_dense[q0 + r]) {
                const int pos_r = j->start_pos + q0 + r;
                const int nb = (pos_r + 1) / QSA_RATIO;
                for (int b = 0; b < nb; ++b) {
                    if (!bmask[b]) blist[list_cnt++] = b;
                    bmask[b] |= bit;
                }
                if (nb < min_tail_blk) min_tail_blk = nb;
                if (nb * QSA_RATIO < min_tail_start) min_tail_start = nb * QSA_RATIO;
            } else {
                const int32_t *sels = qsc->q_sels[q0 + r];
                for (int i = 0; i < QSA_TOPK; ++i) {
                    const int b = sels[i];
                    if (!bmask[b]) blist[list_cnt++] = b;
                    bmask[b] |= bit;
                }
                const int ts = qsc->q_tail_start[q0 + r];
                if (ts / QSA_RATIO < min_tail_blk) min_tail_blk = ts / QSA_RATIO;
                if (ts < min_tail_start) min_tail_start = ts;
            }
        }
        qsa_sort_i32(blist, list_cnt);
        int sparse_cnt = 0;
        while (sparse_cnt < list_cnt && blist[sparse_cnt] < min_tail_blk) ++sparse_cnt;
        for (int i = 0; i < list_cnt; ++i) {
            const int b = blist[i];
            bm_out[i] = bmask[b];
            bmask[b] = 0;
        }
        const int max_pos = j->start_pos + q0 + nq;
        qsc->blk_off[qb] = 0; // non-dense marker
        qsc->blk_len[qb] = sparse_cnt * QSA_RATIO + (max_pos - min_tail_start);
        qsc->qb_list_cnt[qb] = list_cnt;
        qsc->qb_sparse_cnt[qb] = sparse_cnt;
        qsc->qb_min_tail_start[qb] = min_tail_start;
    }
    qstream_token_done(j->done);
}

static __attribute__((noinline)) void qsa_build_pass2_worker(void *opaque) {
    QsaBuildJob *j = opaque;
    GqaQsaScratch *qsc = j->qsc;
    for (int qb = j->worker; qb < j->n_q_blks; qb += DENSE_WORKERS) {
        if (qsc->blk_off[qb] < 0) continue;
        const int q0 = qb * GQA_BR;
        const int nq = j->rows - q0 < GQA_BR ? j->rows - q0 : GQA_BR;
        const int max_pos = j->start_pos + q0 + nq;
        const int blen = qsc->blk_len[qb];
        const int blen_pad = blen <= 256 ? 256 : ((blen + 255) & ~255);
        const int list_cnt = qsc->qb_list_cnt[qb];
        const int sparse_cnt = qsc->qb_sparse_cnt[qb];
        const int min_tail_start = qsc->qb_min_tail_start[qb];
        const int32_t *blist = qsc->qsa_blk_list[qb];
        const uint64_t *bm_out = qsc->qsa_blk_bmask[qb];
        uint16_t *p_out = qsc->tok_pos + (size_t)qsc->blk_off[qb];
        uint8_t *m_base = qsc->tok_mask + (size_t)qsc->blk_off[qb] * 8;

        int idx = 0;
        for (int bi = 0; bi < sparse_cnt; ++bi) {
            const int b = blist[bi];
            const uint64_t mask_b = bm_out[bi];
            const uint16_t base_t = (uint16_t)(b * QSA_RATIO);
            p_out[idx + 0] = base_t + 0;
            p_out[idx + 1] = base_t + 1;
            p_out[idx + 2] = base_t + 2;
            p_out[idx + 3] = base_t + 3;
            for (int g = 0; g < 8; ++g) {
                const uint8_t mb = (uint8_t)(mask_b >> (8 * g));
                uint8_t *mp = m_base + (size_t)g * blen_pad + idx;
                mp[0] = mb; mp[1] = mb; mp[2] = mb; mp[3] = mb;
            }
            idx += 4;
        }
        int bi_tail = sparse_cnt;
        for (int t = min_tail_start; t < max_pos; ++t) {
            const int b = t / QSA_RATIO;
            while (bi_tail < list_cnt && blist[bi_tail] < b) ++bi_tail;
            uint64_t mask_t = (bi_tail < list_cnt && blist[bi_tail] == b) ? bm_out[bi_tail] : 0ULL;
            for (int r = 0; r < nq; ++r) {
                const uint64_t bit = 1ULL << r;
                const int q_end = j->start_pos + q0 + r + 1;
                if (t >= q_end) mask_t &= ~bit;
                else if (qsc->q_dense[q0 + r] || t >= qsc->q_tail_start[q0 + r]) mask_t |= bit;
            }
            p_out[idx] = (uint16_t)t;
            for (int g = 0; g < 8; ++g)
                m_base[(size_t)g * blen_pad + idx] = (uint8_t)(mask_t >> (8 * g));
            ++idx;
        }
        if (idx < blen_pad) {
            memset(p_out + idx, 0, (size_t)(blen_pad - idx) * sizeof(uint16_t));
            for (int g = 0; g < 8; ++g)
                memset(m_base + (size_t)g * blen_pad + idx, 0, (size_t)(blen_pad - idx));
        }
    }
    qstream_token_done(j->done);
}

static int qsa_build_tables_dsp(QstreamPool pool, GqaQsaScratch *qsc, int rows, int start_pos) {
    const int n_q_blks = (rows + GQA_BR - 1) / GQA_BR;
    QsaBuildJob jobs[DENSE_WORKERS];
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (QsaBuildJob){qsc, rows, start_pos, n_q_blks, w, &done};
        if (qstream_submit(pool, (worker_pool_job_t){qsa_build_pass1_worker, jobs + w}))
            qsa_build_pass1_worker(jobs + w);
    }
    qstream_token_wait(&done);

    size_t tok_pos_total = 0;
    for (int qb = 0; qb < n_q_blks; ++qb) {
        if (qsc->blk_off[qb] < 0) continue;
        const int blen = qsc->blk_len[qb];
        const int blen_pad = blen <= 256 ? 256 : ((blen + 255) & ~255);
        if (tok_pos_total + (size_t)blen_pad > QSA_MAX_POS_TOTAL) return 12;
        qsc->blk_off[qb] = (int)tok_pos_total;
        tok_pos_total += (size_t)blen_pad;
    }

    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (QsaBuildJob){qsc, rows, start_pos, n_q_blks, w, &done};
        if (qstream_submit(pool, (worker_pool_job_t){qsa_build_pass2_worker, jobs + w}))
            qsa_build_pass2_worker(jobs + w);
    }
    qstream_token_wait(&done);
    return 0;
}

int qstream_gqa_full_prefill_state(remote_handle64 h,
                                   int arena_qkv, int off_qkv, int qkv_qtype,
                                   int arena_out, int off_out,
                                   int arena_norm,
                                   int off_q_norm, int off_k_norm,
                                   int off_idx_q_norm, int off_idx_k_norm,
                                   int scratch_arena,
                                   int state_arena, int off_x, int off_out_state,
                                   int kv_slot, int kv_cap, int qsa_cap_blks,
                                   int rows, int start_pos,
                                   const float *rope_cs, int nrope,
                                   int64 *stats, int nstats) {
    if (arena_qkv < 0 || arena_qkv >= HMX_MAX_ARENAS || off_qkv < 0 || (off_qkv & 127) ||
        (qkv_qtype != HMX_QTYPE_Q4_0 && qkv_qtype != 3) ||
        arena_out < 0 || arena_out >= HMX_MAX_ARENAS || off_out < 0 || (off_out & 127) ||
        arena_norm < 0 || arena_norm >= HMX_MAX_ARENAS ||
        off_q_norm < 0 || (off_q_norm & 127) || off_k_norm < 0 || (off_k_norm & 127) ||
        off_idx_q_norm < 0 || (off_idx_q_norm & 127) || off_idx_k_norm < 0 || (off_idx_k_norm & 127) ||
        scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        off_x < 0 || (off_x & 127) || off_out_state < 0 || (off_out_state & 127) ||
        kv_slot < 0 || kv_slot >= 10 || kv_cap <= 0 || (kv_cap & 31) ||
        qsa_cap_blks <= 0 || qsa_cap_blks > QSA_MAX_BLKS ||
        rows < 1 || rows > 1024 || start_pos < 0 || (start_pos % QSA_RATIO) != 0 ||
        start_pos + rows > kv_cap || (start_pos + rows) / QSA_RATIO > qsa_cap_blks ||
        !rope_cs || nrope != rows * 64 || !stats || nstats != GQA_STAT_COUNT)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena_qkv].base || !mem->arenas[arena_out].base ||
        !mem->arenas[arena_norm].base || !mem->arenas[scratch_arena].base ||
        !mem->arenas[state_arena].base || !mem->gqa_kv[kv_slot].base || !mem->gqa_qsa[kv_slot].base)
        return 22;
    const size_t q_bytes = ((size_t)rows * 9856 * sizeof(float) + 4095u) & ~(size_t)4095u;
    const size_t ctx_bytes = (size_t)rows * 4096 * sizeof(float);
    const size_t slab_stride = (size_t)kv_cap * GQA_HEAD_BYTES;
    const size_t qsa_need = (size_t)qsa_cap_blks * 132 + 16 * 128 * sizeof(float);
    if (q_bytes + ctx_bytes > (size_t)mem->arenas[scratch_arena].bytes ||
        4 * slab_stride > (size_t)mem->gqa_kv[kv_slot].bytes ||
        qsa_need > (size_t)mem->gqa_qsa[kv_slot].bytes)
        return 22;

    if (!mem->gqa_qsa_scratch) {
        mem->gqa_qsa_scratch = memalign(128, sizeof(GqaQsaScratch));
        if (!mem->gqa_qsa_scratch) return 12;
        memset(mem->gqa_qsa_scratch, 0, sizeof(GqaQsaScratch));
    }
    GqaQsaScratch *qsc = (GqaQsaScratch *)mem->gqa_qsa_scratch;

    const uint64_t t_qkv = HAP_perf_get_time_us();
    // 1. HMX QKV+idx GEMM directly into scratch_arena[0..q_bytes)
    float *sc_qkv = (float *)mem->arenas[scratch_arena].base;
    float *sc_context = (float *)(mem->arenas[scratch_arena].base + q_bytes);
    const float *x_in = (const float *)(mem->arenas[state_arena].base + off_x);
    float *result = (float *)(mem->arenas[state_arena].base + off_out_state);
    DenseOutTarget tgt = {.split_gdn = 0, .output = sc_qkv};
    int rc = hmx_dense_gemm_core(h, mem, mem->arenas[arena_qkv].base + off_qkv,
                                 qkv_qtype, 2048, 9856, rows, x_in, &tgt);
    if (rc) return rc;
    const uint64_t t_prep = HAP_perf_get_time_us();

    // 2. 8-thread HVX: exact Q/K Norm + RoPE + Q8 KV writeback + QSA K 4-token block pooling
    unsigned char *slab = mem->gqa_kv[kv_slot].base;
    unsigned char *sk0 = slab + 0 * slab_stride;
    unsigned char *sk1 = slab + 1 * slab_stride;
    unsigned char *sv0 = slab + 2 * slab_stride;
    unsigned char *sv1 = slab + 3 * slab_stride;
    unsigned char *qsa_base = mem->gqa_qsa[kv_slot].base;
    unsigned char *qsa_k_data = qsa_base;
    float *qsa_k_scale = (float *)(qsa_base + (size_t)qsa_cap_blks * 128);
    float *qsa_raw_ring = qsa_k_scale + qsa_cap_blks;
    const float *q_norm = (const float *)(mem->arenas[arena_norm].base + off_q_norm);
    const float *k_norm = (const float *)(mem->arenas[arena_norm].base + off_k_norm);
    const float *idx_q_norm = (const float *)(mem->arenas[arena_norm].base + off_idx_q_norm);
    const float *idx_k_norm = (const float *)(mem->arenas[arena_norm].base + off_idx_k_norm);

    QstreamPool pool = qstream_gqa_pool(h);
    qurt_hvx_unlock();
    {
        GqaFullPrepJob pjobs[DENSE_WORKERS];
        QstreamToken pdone;
        qstream_token_init(pool, &pdone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            pjobs[w] = (GqaFullPrepJob){
                sc_qkv, q_norm, k_norm, idx_k_norm, rope_cs,
                sk0, sk1, sv0, sv1,
                (float *)(sk0 + (size_t)kv_cap * GQA_DATA_BYTES),
                (float *)(sk1 + (size_t)kv_cap * GQA_DATA_BYTES),
                (float *)(sv0 + (size_t)kv_cap * GQA_DATA_BYTES),
                (float *)(sv1 + (size_t)kv_cap * GQA_DATA_BYTES),
                qsa_k_data, qsa_k_scale, qsa_raw_ring,
                rows, start_pos, w, &pdone};
            if (qstream_submit(pool, (worker_pool_job_t){gqa_full_prep_worker, pjobs + w}))
                gqa_full_prep_worker(pjobs + w);
        }
        qstream_token_wait(&pdone);
    }

    // Save last 16 raw idx_k rows into qsa_raw_ring so Host decode QSA stays 100% continuous.
    const int ring_start = (rows > 16) ? (rows - 16) : 0;
    for (int r = ring_start; r < rows; ++r) {
        const int p = start_pos + r;
        memcpy(qsa_raw_ring + (size_t)(p & 15) * 128, sc_qkv + (size_t)r * 9856 + 9728, 128 * sizeof(float));
    }
    const uint64_t t_score = HAP_perf_get_time_us();

    // 3. 8-thread HVX QSA block scoring (vrmpy_VbVb) + Top-512 selection
    if (start_pos + rows <= QSA_DENSE_LIMIT) {
        memset(qsc->q_dense, 1, (size_t)rows);
    } else {
        GqaQsaScoreJob sjobs[DENSE_WORKERS];
        QstreamToken sdone;
        qstream_token_init(pool, &sdone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            sjobs[w] = (GqaQsaScoreJob){
                sc_qkv, idx_q_norm, rope_cs, qsa_k_data, qsa_k_scale, qsc,
                rows, start_pos, w, &sdone};
            if (qstream_submit(pool, (worker_pool_job_t){gqa_qsa_score_worker, sjobs + w}))
                gqa_qsa_score_worker(sjobs + w);
        }
        qstream_token_wait(&sdone);
    }
    const uint64_t t_tables = HAP_perf_get_time_us();

    // 4. Build QSA sparse union tables directly on DSP (8-thread parallel)
    rc = qsa_build_tables_dsp(pool, qsc, rows, start_pos);
    if (rc) return rc;
    const uint64_t t_flush = HAP_perf_get_time_us();

    // 5. Flush written KV + QSA slices so Host CPU decode sees exact values immediately
    const size_t data_off = ((size_t)start_pos * GQA_DATA_BYTES) & ~(size_t)127u;
    const size_t data_end = (((size_t)(start_pos + rows) * GQA_DATA_BYTES) + 127u) & ~(size_t)127u;
    const size_t scale_off = ((size_t)start_pos * sizeof(float)) & ~(size_t)127u;
    const size_t scale_end = (((size_t)(start_pos + rows) * sizeof(float)) + 127u) & ~(size_t)127u;
    for (int arr = 0; arr < 4; ++arr) {
        unsigned char *head = slab + (size_t)arr * slab_stride;
        rc = qurt_mem_cache_clean((qurt_addr_t)(head + data_off), (qurt_size_t)(data_end - data_off),
                                  QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        if (rc) return rc;
        rc = qurt_mem_cache_clean((qurt_addr_t)(head + (size_t)kv_cap * GQA_DATA_BYTES + scale_off),
                                  (qurt_size_t)(scale_end - scale_off),
                                  QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        if (rc) return rc;
    }
    const int b0 = start_pos / QSA_RATIO;
    const int b1 = (start_pos + rows) / QSA_RATIO;
    if (b1 > b0) {
        const size_t qd_off = ((size_t)b0 * 128) & ~(size_t)127u;
        const size_t qd_end = (((size_t)b1 * 128) + 127u) & ~(size_t)127u;
        const size_t qs_off = ((size_t)b0 * sizeof(float)) & ~(size_t)127u;
        const size_t qs_end = (((size_t)b1 * sizeof(float)) + 127u) & ~(size_t)127u;
        rc = qurt_mem_cache_clean((qurt_addr_t)(qsa_k_data + qd_off), (qurt_size_t)(qd_end - qd_off),
                                  QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        if (rc) return rc;
        rc = qurt_mem_cache_clean((qurt_addr_t)((unsigned char *)qsa_k_scale + qs_off),
                                  (qurt_size_t)(qs_end - qs_off),
                                  QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        if (rc) return rc;
    }
    rc = qurt_mem_cache_clean((qurt_addr_t)qsa_raw_ring, (qurt_size_t)(16 * 128 * sizeof(float)),
                              QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    if (rc) return rc;
    const uint64_t t_fa_start = HAP_perf_get_time_us();

    // 6. Run HMX+HVX Flash Attention + Output projection directly into state_arena!
    rc = gqa_prefill_impl_ex(h, mem, kv_slot, kv_cap, 0, 0,
                             arena_out, off_out, sc_context, rows, start_pos, GQA_BR,
                             sc_qkv, 9856, qsc->blk_off, qsc->blk_len,
                             (const unsigned char *)qsc->tok_pos, qsc->tok_mask,
                             result, stats);
    if (rc) return rc;
#if QSTREAM_PROFILE_STAGES
    stats[6] = (int64)(t_prep - t_qkv);
    stats[7] = (int64)(t_score - t_prep);
    stats[8] = (int64)(t_tables - t_score);
    stats[9] = (int64)(t_flush - t_tables);
    stats[10] = (int64)(t_fa_start - t_flush);
    stats[11] = (int64)(HAP_perf_get_time_us() - t_fa_start);
    stats[12] = 0;
#else
    (void)t_qkv; (void)t_prep; (void)t_score; (void)t_tables; (void)t_flush; (void)t_fa_start;
#endif
    return 0;
}

#else

int qstream_gqa_full_prefill_state(remote_handle64 h,
                                   int arena_qkv, int off_qkv, int qkv_qtype,
                                   int arena_out, int off_out,
                                   int arena_norm,
                                   int off_q_norm, int off_k_norm,
                                   int off_idx_q_norm, int off_idx_k_norm,
                                   int scratch_arena,
                                   int state_arena, int off_x, int off_out_state,
                                   int kv_slot, int kv_cap, int qsa_cap_blks,
                                   int rows, int start_pos,
                                   const float *rope_cs, int nrope,
                                   int64 *stats, int nstats) {
    (void)h; (void)arena_qkv; (void)off_qkv; (void)qkv_qtype; (void)arena_out; (void)off_out;
    (void)arena_norm; (void)off_q_norm; (void)off_k_norm; (void)off_idx_q_norm; (void)off_idx_k_norm;
    (void)scratch_arena; (void)state_arena; (void)off_x; (void)off_out_state; (void)kv_slot;
    (void)kv_cap; (void)qsa_cap_blks; (void)rows; (void)start_pos; (void)rope_cs; (void)nrope;
    (void)stats; (void)nstats;
    return 95;
}

int qstream_gqa_prefill(remote_handle64 h,
                        int kv_slot, int kv_cap,
                        int kv_dirty_start, int kv_dirty_count,
                        int arena_out, int off_out,
                        int scratch_arena,
                        int rows, int start_pos,
                        const float *queries, int nq,
                        const int *blk_off, int nboff,
                        const int *blk_len, int nblen,
                        const unsigned char *tok_pos_bytes, int ntpos,
                        const unsigned char *tok_mask, int ntmask,
                        float *result, int nres,
                        int64 *stats, int nstats) {
    (void)h; (void)kv_slot; (void)kv_cap; (void)kv_dirty_start; (void)kv_dirty_count;
    (void)arena_out; (void)off_out; (void)scratch_arena; (void)rows; (void)start_pos;
    (void)queries; (void)nq; (void)blk_off; (void)nboff; (void)blk_len; (void)nblen;
    (void)tok_pos_bytes; (void)ntpos; (void)tok_mask; (void)ntmask;
    (void)result; (void)nres; (void)stats; (void)nstats;
    return 95;
}

int qstream_gqa_prefill_state(remote_handle64 h,
                              int kv_slot, int kv_cap,
                              int kv_dirty_start, int kv_dirty_count,
                              int arena_out, int off_out,
                              int scratch_arena,
                              int state_arena, int off_out_state,
                              int rows, int start_pos,
                              const float *queries, int nq,
                              const int *blk_off, int nboff,
                              const int *blk_len, int nblen,
                              const unsigned char *tok_pos_bytes, int ntpos,
                              const unsigned char *tok_mask, int ntmask,
                              int64 *stats, int nstats) {
    (void)h; (void)kv_slot; (void)kv_cap; (void)kv_dirty_start; (void)kv_dirty_count;
    (void)arena_out; (void)off_out; (void)scratch_arena; (void)state_arena; (void)off_out_state;
    (void)rows; (void)start_pos; (void)queries; (void)nq; (void)blk_off; (void)nboff;
    (void)blk_len; (void)nblen; (void)tok_pos_bytes; (void)ntpos; (void)tok_mask; (void)ntmask;
    (void)stats; (void)nstats;
    return 95;
}

#endif
#endif
