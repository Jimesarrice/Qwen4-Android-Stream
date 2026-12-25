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
    void *p = HAP_mmap(NULL, bytes, HAP_PROT_READ, 0, fd, 0);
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

#if __HEXAGON_ARCH__ >= 81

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
    __fp16 k_tiles[2][GQA_CT * 8 * 1024];    // 256 KiB
    __fp16 v_tiles[2][GQA_CT * 8 * 1024];    // 256 KiB
    __fp16 s_tiles[GQA_RT * GQA_CT * 1024];  // 256 KiB
    __fp16 p_tiles[GQA_RT * GQA_CT * 1024];  // 256 KiB
    __fp16 d_tiles[GQA_RT * 1024];           // 32 KiB
    __fp16 scale_id[1024];                   // 2 KiB
    __fp16 scale_qk[1024];                   // 2 KiB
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
    GqaFaVtcm *vt;
    const float *queries;
    const unsigned char *k_base;
    const unsigned char *k_scale_base;
    const unsigned char *v_base;
    const unsigned char *v_scale_base;
    const unsigned char *tok_pos_bytes;
    const unsigned char *tok_mask;
    float *sc_context;
    int q_start, nq, kh, rows, start_pos, kv_cap;
    int boff, strip_start, kv_rows, buf, n_col_tiles, out_buf;
    int blen_pad, step, cur_r_tiles;
    int worker;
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
            const float *qrow = j->queries + (size_t)(j->q_start + q_rel) * 8192 + (size_t)(j->kh * 8) * 512;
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
                for (int ct = 0; ct < GQA_CT; ++ct)
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + ct) * 1024))[rp] = zero;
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
    HVX_Vector *dp0 = (HVX_Vector *)(vt->d_tiles + r0_a * 1024);
    HVX_Vector *dp1 = (HVX_Vector *)(vt->d_tiles + r0_b * 1024);
    for (int p = 0; p < 16; ++p) {
        dp0[p] = zero;
        dp1[p] = zero;
    }
    const HVX_Vector v_m_init = constant_sf(-65504.0f);
    *(HVX_Vector *)(vt->m_vec + 64 * w + 0) = v_m_init;
    *(HVX_Vector *)(vt->m_vec + 64 * w + 32) = v_m_init;
    *(HVX_Vector *)(vt->l_vec + 64 * w + 0) = zero;
    *(HVX_Vector *)(vt->l_vec + 64 * w + 32) = zero;
    qstream_token_done(j->done);
}

static inline void gqa_l2fetch_heads(const unsigned char *data, const unsigned char *scales,
                                     int token, uint32_t count) {
    if (!count) return;
    hex_l2fetch(data + (size_t)token * GQA_DATA_BYTES, count * GQA_DATA_BYTES, 1, 0);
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
    const int ct = j->worker;
    const int c_base = ct * 32;
    const int kv_rows = j->kv_rows;
    if (c_base >= kv_rows) {
        qstream_token_done(j->done);
        return;
    }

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
    __fp16 *kt_base = vt->k_tiles[j->buf] + (size_t)ct * 8 * 1024;
    const unsigned char *k_base = j->k_base;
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
            gqa_dequant_head(k_base + (size_t)tok0 * GQA_DATA_BYTES,
                             k_scale_base + (size_t)tok0 * sizeof(float), k0);
        } else {
            k0[0] = k0[1] = k0[2] = k0[3] = zero;
        }
        if (c1 < kv_rows) {
            const int idx1 = strip_start + c1;
            const int tok1 = (boff < 0) ? idx1 : ((int)tpb[2 * (boff + idx1)] | ((int)tpb[2 * (boff + idx1) + 1] << 8));
            gqa_dequant_head(k_base + (size_t)tok1 * GQA_DATA_BYTES,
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

    __fp16 *vt_base = vt->v_tiles[j->buf] + (size_t)ct * 8 * 1024;
    const unsigned char *v_base = j->v_base;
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
            gqa_dequant_head(v_base + (size_t)tok0 * GQA_DATA_BYTES,
                             v_scale_base + (size_t)tok0 * sizeof(float), v0);
        } else {
            v0[0] = v0[1] = v0[2] = v0[3] = zero;
        }
        if (c1 < kv_rows) {
            const int idx1 = strip_start + c1;
            const int tok1 = (boff < 0) ? idx1 : ((int)tpb[2 * (boff + idx1)] | ((int)tpb[2 * (boff + idx1) + 1] << 8));
            gqa_dequant_head(v_base + (size_t)tok1 * GQA_DATA_BYTES,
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
    gdn_scatter_sync(kt_base);
    qstream_token_done(j->done);
}

static void gqa_softmax_worker_legacy(void *opaque) {
    GqaWorkerJob *j = opaque;
    const int w = j->worker;
    if (8 * w >= j->nq) {
        qstream_token_done(j->done);
        return;
    }

    GqaFaVtcm *vt = j->vt;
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
            HVX_Vector *pt0 = (HVX_Vector *)(vt->p_tiles + (r0_a * GQA_CT + ct) * 1024);
            HVX_Vector *pt1 = (HVX_Vector *)(vt->p_tiles + (r0_b * GQA_CT + ct) * 1024);
            for (int rp = 0; rp < 16; ++rp) {
                pt0[rp] = zero;
                pt1[rp] = zero;
            }
        }
        if (j->step > 0) {
            const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);
            const HVX_Vector v_diag_off = *(const HVX_Vector *)gqa_diag_scatter_off;
            const HVX_VectorPred q_diag_mask = Q6_Q_vsetq_R(64);
            Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + r0_a * 1024), 2047, v_diag_off, v_one);
            if (r0_b < j->cur_r_tiles)
                Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + r0_b * 1024), 2047, v_diag_off, v_one);
            gdn_scatter_sync(vt->d_tiles + r0_a * 1024);
        }
        qstream_token_done(j->done);
        return;
    }

    const HVX_Vector m_prev_v0 = *(const HVX_Vector *)(vt->m_vec + 64 * w + 0);
    const HVX_Vector m_prev_v1 = *(const HVX_Vector *)(vt->m_vec + 64 * w + 32);
    const HVX_Vector l_prev_v0 = *(const HVX_Vector *)(vt->l_vec + 64 * w + 0);
    const HVX_Vector l_prev_v1 = *(const HVX_Vector *)(vt->l_vec + 64 * w + 32);

    HVX_Vector rowmax_acc_hf = gdn_f32_to_f16_linear(m_prev_v0, m_prev_v1);
    HVX_Vector rowsum_acc_f0 = zero;
    HVX_Vector rowsum_acc_f1 = zero;

    for (int qr = 0; qr < 8; ++qr) {
        const int q_rel = 8 * w + qr;
        if (q_rel >= j->nq)
            break;
        const int r0 = 2 * w + (qr >> 2);
        const int rp_base = (qr & 3) * 4;
        const uint8_t qbit = (uint8_t)(1u << qr);

        if (!(any_mask & qbit)) {
            for (int ct = 0; ct < n_col_tiles; ++ct) {
                HVX_Vector *pt = (HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + ct) * 1024);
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
                    const HVX_Vector tv0 = ((const HVX_Vector *)(vt->s_tiles + (r0 * GQA_CT + 2 * (ci_idx) + 0) * 1024))[rp]; \
                    const HVX_Vector tv1 = (2 * (ci_idx) + 1 < n_col_tiles) \
                        ? ((const HVX_Vector *)(vt->s_tiles + (r0 * GQA_CT + 2 * (ci_idx) + 1) * 1024))[rp] \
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

            const HVX_Vector v_m_prev0 = gqa_splat_f16_fast(vt->m_vec[row_even]);
            const HVX_Vector v_m_prev1 = gqa_splat_f16_fast(vt->m_vec[row_odd]);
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
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 0) * 1024))[rp] = Q6_V_lo_W(ps);
                    if (1 < n_col_tiles)
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 1) * 1024))[rp] = Q6_V_hi_W(ps);
                } else {
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 0) * 1024))[rp] = zero;
                    if (1 < n_col_tiles)
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 1) * 1024))[rp] = zero;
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
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 2) * 1024))[rp] = Q6_V_lo_W(ps);
                        if (3 < n_col_tiles)
                            ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 3) * 1024))[rp] = Q6_V_hi_W(ps);
                    } else {
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 2) * 1024))[rp] = zero;
                        if (3 < n_col_tiles)
                            ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 3) * 1024))[rp] = zero;
                    }
                }
            } else {
                for (int ct = 0; ct < n_col_tiles && ct < 4; ++ct)
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + ct) * 1024))[rp] = zero;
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
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 4) * 1024))[rp] = Q6_V_lo_W(ps);
                    if (5 < n_col_tiles)
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 5) * 1024))[rp] = Q6_V_hi_W(ps);
                } else {
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 4) * 1024))[rp] = zero;
                    if (5 < n_col_tiles)
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 5) * 1024))[rp] = zero;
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
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 6) * 1024))[rp] = Q6_V_lo_W(ps);
                        if (7 < n_col_tiles)
                            ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 7) * 1024))[rp] = Q6_V_hi_W(ps);
                    } else {
                        ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 6) * 1024))[rp] = zero;
                        if (7 < n_col_tiles)
                            ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + 7) * 1024))[rp] = zero;
                    }
                }
            } else {
                for (int ct = 4; ct < n_col_tiles; ++ct)
                    ((HVX_Vector *)(vt->p_tiles + (r0 * GQA_CT + ct) * 1024))[rp] = zero;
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
        Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + (2 * w + 0) * 1024), 2047, v_diag_off, d_hf);
        if (2 * w + 1 < j->cur_r_tiles)
            Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + (2 * w + 1) * 1024), 2047, v_diag_off,
                               Q6_V_vror_VR(d_hf, 64));
        gdn_scatter_sync(vt->d_tiles + (2 * w + 0) * 1024);
    }
    qstream_token_done(j->done);
}

// The QSA mask is byte-packed by query bit.  The legacy worker always calls
// the four-input exp2 polynomial for a complete pair of 64-token chunks,
// filling inactive inputs with zero and later discarding exp2(0).  On the
// long-context path a query usually activates only a subset of those chunks.
// This path keeps the same FP16 polynomial and the same FP32 reduction order,
// but evaluates only active chunks.  It is deliberately limited to QSA
// blocks (boff >= 0); causal/dense blocks continue to use the proven worker.
static inline HVX_Vector gqa_exp2_f16_fast(HVX_Vector x) {
    const HVX_Vector zero_v = Q6_V_vzero();
    const HVX_Vector half_hf_v = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector v_clamp_min = gdn_splat_f16(-24.0f);
    const HVX_Vector c_e5 = Q6_Vh_vsplat_R(0x090a);
    const HVX_Vector c_e4 = Q6_Vh_vsplat_R(0x157d);
    const HVX_Vector c_e3 = Q6_Vh_vsplat_R(0x20ed);
    const HVX_Vector c_e2 = Q6_Vh_vsplat_R(0x2b1b);
    const HVX_Vector c_e1 = Q6_Vh_vsplat_R(0x33b0);
    const HVX_Vector c_e0 = Q6_Vh_vsplat_R(0x398c);
    const HVX_Vector c_one = Q6_Vh_vsplat_R(0x3c00);

    x = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x);
    const HVX_Vector k = Q6_Vh_equals_Vhf(
        Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x, half_hf_v)));
    const HVX_Vector xf = Q6_Vqf16_vsub_VhfVhf(x, Q6_Vhf_equals_Vh(k));

    HVX_Vector y = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf, c_e5), c_e4);
    y = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y, xf), c_e3);
    y = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y, xf), c_e2);
    y = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y, xf), c_e1);
    y = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y, xf), c_e0);
    y = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y, xf), c_one));

    const HVX_Vector ye = Q6_Vh_vadd_VhVh(k, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y, 1), 11));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, ye), zero_v,
                         Q6_Vh_vadd_VhVh(y, Q6_Vh_vasl_VhR(k, 10)));
}

static inline void gqa_store_p_pair(__fp16 *p_tiles, int r0, int ci, int rp,
                                    int n_col_tiles, HVX_Vector p0, HVX_Vector p1) {
    const int c0 = 2 * ci;
    if (c0 >= n_col_tiles)
        return;
    const HVX_VectorPair ps = Q6_W_vshuff_VVR(p1, p0, -2);
    ((HVX_Vector *)(p_tiles + (r0 * GQA_CT + c0) * 1024))[rp] = Q6_V_lo_W(ps);
    if (c0 + 1 < n_col_tiles)
        ((HVX_Vector *)(p_tiles + (r0 * GQA_CT + c0 + 1) * 1024))[rp] = Q6_V_hi_W(ps);
}

static void gqa_softmax_worker_fast(void *opaque) {
    GqaWorkerJob *j = opaque;
    const int w = j->worker;
    if (8 * w >= j->nq) {
        qstream_token_done(j->done);
        return;
    }

    GqaFaVtcm *vt = j->vt;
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
        const int lim = kv_rows - ci * 64;
        q_v[ci] = lim >= 64 ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 2));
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

    const uint8_t any_mask = ci_mask[0] | ci_mask[1] | ci_mask[2] | ci_mask[3];
    if (!any_mask) {
        const int r0_a = 2 * w;
        const int r0_b = r0_a + 1;
        for (int ct = 0; ct < n_col_tiles; ++ct) {
            HVX_Vector *pt0 = (HVX_Vector *)(vt->p_tiles + (r0_a * GQA_CT + ct) * 1024);
            HVX_Vector *pt1 = (HVX_Vector *)(vt->p_tiles + (r0_b * GQA_CT + ct) * 1024);
            for (int rp = 0; rp < 16; ++rp) {
                pt0[rp] = zero;
                pt1[rp] = zero;
            }
        }
        if (j->step > 0) {
            const HVX_Vector v_one = Q6_Vh_vsplat_R(0x3c00);
            const HVX_Vector v_diag_off = *(const HVX_Vector *)gqa_diag_scatter_off;
            const HVX_VectorPred q_diag_mask = Q6_Q_vsetq_R(64);
            Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + r0_a * 1024), 2047, v_diag_off, v_one);
            if (r0_b < j->cur_r_tiles)
                Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + r0_b * 1024), 2047, v_diag_off, v_one);
            gdn_scatter_sync(vt->d_tiles + r0_a * 1024);
        }
        qstream_token_done(j->done);
        return;
    }

    const HVX_Vector m_prev_v0 = *(const HVX_Vector *)(vt->m_vec + 64 * w + 0);
    const HVX_Vector m_prev_v1 = *(const HVX_Vector *)(vt->m_vec + 64 * w + 32);
    const HVX_Vector l_prev_v0 = *(const HVX_Vector *)(vt->l_vec + 64 * w + 0);
    const HVX_Vector l_prev_v1 = *(const HVX_Vector *)(vt->l_vec + 64 * w + 32);
    HVX_Vector rowmax_acc_hf = gdn_f32_to_f16_linear(m_prev_v0, m_prev_v1);
    HVX_Vector rowsum_acc_f0 = zero;
    HVX_Vector rowsum_acc_f1 = zero;

    for (int qr = 0; qr < 8; ++qr) {
        const int q_rel = 8 * w + qr;
        if (q_rel >= j->nq)
            break;
        const int r0 = 2 * w + (qr >> 2);
        const int rp_base = (qr & 3) * 4;
        const uint8_t qbit = (uint8_t)(1u << qr);
        if (!(any_mask & qbit)) {
            for (int ci = 0; ci < n_ci; ++ci)
                for (int hp = 0; hp < 4; ++hp)
                    gqa_store_p_pair(vt->p_tiles, r0, ci, rp_base + hp, n_col_tiles, zero, zero);
            continue;
        }

        const int c_act0 = (ci_mask[0] & qbit) != 0;
        const int c_act1 = (ci_mask[1] & qbit) != 0;
        const int c_act2 = (ci_mask[2] & qbit) != 0;
        const int c_act3 = (ci_mask[3] & qbit) != 0;
        const int c_act[4] = {c_act0, c_act1, c_act2, c_act3};

        for (int hp = 0; hp < 4; ++hp) {
            const int rp = rp_base + hp;
            const int r_off = 8 * qr + 2 * hp;
            const int row_even = 64 * w + r_off;
            const int row_odd = row_even + 1;
            HVX_Vector s0[4], s1[4];
            HVX_VectorPred q_keep[4] = {all0, all0, all0, all0};
            for (int ci = 0; ci < 4; ++ci)
                s0[ci] = s1[ci] = v_neginf;
            HVX_Vector vmax0 = v_neginf;
            HVX_Vector vmax1 = v_neginf;

            for (int ci = 0; ci < n_ci; ++ci) {
                if (!c_act[ci])
                    continue;
                const HVX_Vector vbit = Q6_Vh_vsplat_R(qbit);
                q_keep[ci] = Q6_Q_and_QQ(q_v[ci],
                    Q6_Q_vcmp_eq_VhVh(Q6_V_vand_VV(m_vec[ci], vbit), vbit));
                const HVX_Vector *sp = (const HVX_Vector *)(vt->s_tiles + (r0 * GQA_CT + 2 * ci) * 1024) + rp;
                const HVX_VectorPair d = Q6_W_vdeal_VVR(sp[16], sp[0], -2);
                s0[ci] = Q6_V_vmux_QVV(q_keep[ci], Q6_V_lo_W(d), v_neginf);
                s1[ci] = Q6_V_vmux_QVV(q_keep[ci], Q6_V_hi_W(d), v_neginf);
                vmax0 = Q6_Vhf_vmax_VhfVhf(vmax0, s0[ci]);
                vmax1 = Q6_Vhf_vmax_VhfVhf(vmax1, s1[ci]);
            }

            const HVX_Vector v_m_prev0 = gqa_splat_f16_fast(vt->m_vec[row_even]);
            const HVX_Vector v_m_prev1 = gqa_splat_f16_fast(vt->m_vec[row_odd]);
            const HVX_Vector v_m_new0 = Q6_Vhf_vmax_VhfVhf(v_m_prev0, gqa_vreduce_max_f16(vmax0));
            const HVX_Vector v_m_new1 = Q6_Vhf_vmax_VhfVhf(v_m_prev1, gqa_vreduce_max_f16(vmax1));
            const HVX_VectorPred p_start = Q6_Q_vsetq_R(r_off * 2);
            const HVX_VectorPred p_mid = Q6_Q_vsetq_R((r_off + 1) * 2);
            const HVX_VectorPred p_end = Q6_Q_vsetq2_R((r_off + 2) * 2);
            rowmax_acc_hf = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_mid, p_start), v_m_new0, rowmax_acc_hf);
            rowmax_acc_hf = Q6_V_vmux_QVV(Q6_Q_and_QQn(p_end, p_mid), v_m_new1, rowmax_acc_hf);

            HVX_Vector acc0 = zero;
            HVX_Vector acc1 = zero;
            for (int ci = 0; ci < n_ci; ++ci) {
                if (!c_act[ci]) {
                    gqa_store_p_pair(vt->p_tiles, r0, ci, rp, n_col_tiles, zero, zero);
                    continue;
                }
                HVX_Vector p0 = gqa_exp2_f16_fast(Q6_Vhf_vsub_VhfVhf(s0[ci], v_m_new0));
                HVX_Vector p1 = gqa_exp2_f16_fast(Q6_Vhf_vsub_VhfVhf(s1[ci], v_m_new1));
                p0 = Q6_V_vand_QV(q_keep[ci], p0);
                p1 = Q6_V_vand_QV(q_keep[ci], p1);
                gqa_store_p_pair(vt->p_tiles, r0, ci, rp, n_col_tiles, p0, p1);
                const HVX_VectorPair f0 = Q6_Wsf_vcvt_Vhf(p0);
                const HVX_VectorPair f1 = Q6_Wsf_vcvt_Vhf(p1);
                const HVX_Vector z0 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f0), Q6_V_hi_W(f0));
                const HVX_Vector z1 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(f1), Q6_V_hi_W(f1));
                acc0 = (ci == 0) ? z0 : Q6_Vqf32_vadd_Vqf32Vqf32(acc0, z0);
                acc1 = (ci == 0) ? z1 : Q6_Vqf32_vadd_Vqf32Vqf32(acc1, z1);
            }

            const HVX_Vector rs0 = gqa_vreduce_sum_sf(Q6_Vsf_equals_Vqf32(acc0));
            const HVX_Vector rs1 = gqa_vreduce_sum_sf(Q6_Vsf_equals_Vqf32(acc1));
            const int local_r = r_off & 31;
            const HVX_VectorPred q_l_start = Q6_Q_vsetq_R(local_r * 4);
            const HVX_VectorPred q_mid = Q6_Q_vsetq_R((local_r + 1) * 4);
            const HVX_VectorPred q_end = Q6_Q_vsetq2_R((local_r + 2) * 4);
            const HVX_VectorPred q_l0 = Q6_Q_and_QQn(q_mid, q_l_start);
            const HVX_VectorPred q_l1 = Q6_Q_and_QQn(q_end, q_mid);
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
        Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + (2 * w + 0) * 1024), 2047, v_diag_off, d_hf);
        if (2 * w + 1 < j->cur_r_tiles)
            Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + (2 * w + 1) * 1024), 2047, v_diag_off,
                               Q6_V_vror_VR(d_hf, 64));
        gdn_scatter_sync(vt->d_tiles + (2 * w + 0) * 1024);
    }
    qstream_token_done(j->done);
}

static void gqa_softmax_worker(void *opaque) {
#if defined(QSTREAM_GQA_FAST_SOFTMAX) && QSTREAM_GQA_FAST_SOFTMAX
    GqaWorkerJob *j = opaque;
    if (j->boff >= 0) {
        gqa_softmax_worker_fast(opaque);
        return;
    }
#endif
    gqa_softmax_worker_legacy(opaque);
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
        const float *qrow = j->queries + (size_t)(j->q_start + q_rel) * 8192 + (size_t)(j->kh * 8) * 512;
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
            for (int d = 0; d < 8; ++d) {
                const HVX_Vector ot = ((const HVX_Vector *)(o_final + (size_t)(r0 * 8 + d) * 1024))[rp];
                const HVX_VectorPair ov = Q6_Wsf_vcvt_Vhf(ot);
                dst0[d] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(ov), v_inv0), sigmoid_sf(g0[d]));
                dst1[d] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(ov), v_inv1), sigmoid_sf(g1[d]));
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
    const int n_q_blks = (rows + query_rows - 1) / query_rows;
    if (!mem || !mem->gqa_kv[kv_slot].base || !mem->arenas[arena_out].base || !mem->arenas[scratch_arena].base)
        return 22;

    const size_t slab_stride = (size_t)kv_cap * GQA_HEAD_BYTES;
    if (4 * slab_stride > (size_t)mem->gqa_kv[kv_slot].bytes)
        return 22;

    const size_t out_w_bytes = dense_weight_bytes(HMX_QTYPE_Q4_0, 4096, 2048);
    const size_t need_scratch = (size_t)rows * 4096 * sizeof(float);
    if ((size_t)off_out + out_w_bytes > (size_t)mem->arenas[arena_out].bytes ||
        need_scratch > (size_t)mem->arenas[scratch_arena].bytes)
        return 22;

    const uint64_t t_start = HAP_perf_get_time_us();
    float *sc_context = (float *)mem->arenas[scratch_arena].base;

    // 1. Invalidate newly written vector and scale planes across k[0..1], v[0..1].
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

    compute_res_hmx_mutex_t mutex = {0};
    const int modern = HAP_compute_res_hmx_lock(mem->id) != 0;
    if (modern && (rc = HAP_compute_res_hmx_lock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex, 100000)))
        return rc;

    GqaFaVtcm *vt = (GqaFaVtcm *)(((uintptr_t)mem->base + 2047) & ~(uintptr_t)2047);
    for (int j = 0; j < 1024; ++j) {
        vt->scale_id[j] = (j < 64 && !(j & 1)) ? (__fp16)1.0f : (__fp16)0.0f;
        vt->scale_qk[j] = (j < 64 && !(j & 1)) ? (__fp16)(0.0625f * 1.4426950408889634f) : (__fp16)0.0f;
    }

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
        jobs[w].queries = queries;
        jobs[w].tok_pos_bytes = tok_pos_bytes;
        jobs[w].tok_mask = tok_mask;
        jobs[w].sc_context = sc_context;
        jobs[w].rows = rows;
        jobs[w].start_pos = start_pos;
        jobs[w].kv_cap = kv_cap;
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
            const unsigned char *ksb = kh ? slab_k1_scale : slab_k0_scale;
            const unsigned char *vsb = kh ? slab_v1_scale : slab_v0_scale;
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                jobs[w].k_base = kb;
                jobs[w].k_scale_base = ksb;
                jobs[w].v_base = vb;
                jobs[w].v_scale_base = vsb;
                jobs[w].q_start = q_start;
                jobs[w].nq = cur_nq;
                jobs[w].kh = kh;
                jobs[w].boff = boff;
                jobs[w].blen_pad = blen_pad;
                jobs[w].cur_r_tiles = cur_r_tiles;
            }

            PF_BEGIN(ptqload);
            run_gqa_workers(pool, gqa_q_load_worker, jobs, &wdone);
            qstream_token_wait(&wdone);
            PF_END(0, ptqload);

            if (n_strips > 0) {
                const int kv0 = blen < GQA_BC ? blen : GQA_BC;
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    jobs[w].strip_start = 0;
                    jobs[w].kv_rows = kv0;
                    jobs[w].buf = 0;
                }
                PF_BEGIN(ptkvfirst);
                run_gqa_workers(pool, gqa_kv_prep_worker, jobs, &wdone);
                qstream_token_wait(&wdone);
                PF_END(1, ptkvfirst);
            }

            for (int s = 0; s < n_strips; ++s) {
                ++total_strips;
                const int buf = s & 1;
                const int nbuf = buf ^ 1;
                const int strip_start = s * GQA_BC;
                const int kv_rows = blen - strip_start < GQA_BC ? blen - strip_start : GQA_BC;
                const int n_col_tiles = (kv_rows + 31) / 32;

                // HMX: S = Q * K^T * scale_qk
                {
                    const uint64_t th = HAP_perf_get_time_us();
                    PF_BEGIN(ptqk);
                    if (modern) mutex.lock(mutex.mutex);
                    gqa_hmx_qk(vt->q_tiles, vt->k_tiles[buf], vt->s_tiles, cur_r_tiles, n_col_tiles, vt->scale_qk);
                    if (modern) mutex.unlock(mutex.mutex);
                    fa_hmx_us += HAP_perf_get_time_us() - th;
                    PF_END(2, ptqk);
                }

                // HVX: online softmax -> p_tiles, d_tiles (if step > 0)
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    jobs[w].strip_start = strip_start;
                    jobs[w].kv_rows = kv_rows;
                    jobs[w].buf = buf;
                    jobs[w].n_col_tiles = n_col_tiles;
                    jobs[w].step = s;
                }
                PF_BEGIN(ptsoftmax);
                run_gqa_workers(pool, gqa_softmax_worker, jobs, &wdone);
                qstream_token_wait(&wdone);
                PF_END(3, ptsoftmax);

                // Overlap next strip KV prep on HVX with HMX O_update for current strip
                const int has_next = (s + 1 < n_strips);
                PF_BEGIN(ptkvnext);
                if (has_next) {
                    const int n_start = (s + 1) * GQA_BC;
                    const int n_kv = blen - n_start < GQA_BC ? blen - n_start : GQA_BC;
                    for (int w = 0; w < DENSE_WORKERS; ++w) {
                        jobs[w].strip_start = n_start;
                        jobs[w].kv_rows = n_kv;
                        jobs[w].buf = nbuf;
                    }
                    run_gqa_workers(pool, gqa_kv_prep_worker, jobs, &wdone);
                }

                {
                    const uint64_t th = HAP_perf_get_time_us();
                    PF_BEGIN(ptoupdate);
                    if (modern) mutex.lock(mutex.mutex);
                    gqa_hmx_o_update(vt->d_tiles, vt->o_tiles[buf], vt->p_tiles,
                                     vt->v_tiles[buf], vt->o_tiles[nbuf], cur_r_tiles, n_col_tiles, s, vt->scale_id);
                    if (modern) mutex.unlock(mutex.mutex);
                    fa_hmx_us += HAP_perf_get_time_us() - th;
                    PF_END(5, ptoupdate);
                }

                if (has_next) {
                    qstream_token_wait(&wdone);
                    PF_END(4, ptkvnext);
                }
            }

            const int out_buf = n_strips & 1;
            for (int w = 0; w < DENSE_WORKERS; ++w) jobs[w].out_buf = out_buf;
            PF_BEGIN(ptgate);
            run_gqa_workers(pool, gqa_o_store_gate_worker, jobs, &wdone);
            qstream_token_wait(&wdone);
            PF_END(6, ptgate);
        }
    }

    if (modern) HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex);
    else HAP_compute_res_hmx_unlock(mem->id);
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

#else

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

int qstream_gqa_qsa_map(remote_handle64 h, int slot, int fd, int bytes) {
    (void)h; (void)slot; (void)fd; (void)bytes; return 95;
}
int qstream_gqa_qsa_unmap(remote_handle64 h, int slot) {
    (void)h; (void)slot; return 95;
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
    (void)h; (void)arena_qkv; (void)off_qkv; (void)qkv_qtype; (void)arena_out; (void)off_out;
    (void)arena_norm; (void)off_q_norm; (void)off_k_norm; (void)off_idx_q_norm; (void)off_idx_k_norm;
    (void)scratch_arena; (void)state_arena; (void)off_x; (void)off_out_state; (void)kv_slot;
    (void)kv_cap; (void)qsa_cap_blks; (void)rows; (void)start_pos; (void)rope_cs; (void)nrope;
    (void)stats; (void)nstats;
    return 95;
}

#endif
#endif
