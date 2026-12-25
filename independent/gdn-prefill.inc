// Fused 1,024-row DSP HMX + HVX Chunked WY Gated Delta Net (BT=64, S_v=128, H=32) prefill kernel.
// Included inside hmx.c after moe-prefill.inc.
#ifndef GDN_PREFILL_INC
#define GDN_PREFILL_INC

#if __HEXAGON_ARCH__ >= 81

enum { GDN_BT = 64, GDN_SV = 128, GDN_H = 32, GDN_KH = 16, GDN_HEADS_BATCH = 8 };

typedef struct {
    float s_state[GDN_SV * GDN_SV];              // 64 KiB (FP32 recurrent state)
    __fp16 s_col_tiles[GDN_SV * GDN_SV];         // 32 KiB (S^T in HMX B-tiles)
    __fp16 s_update_tiles[GDN_SV * GDN_SV];      // 32 KiB
    float x_f32[GDN_BT * GDN_SV];                // 32 KiB (UDMA stage: x in p1a, z in p5)
    float v_f32[GDN_BT * GDN_SV];                // 32 KiB (UDMA stage: v in p3a, m in p5)
    __fp16 q_row_tiles[GDN_BT * GDN_SV];         // 16 KiB
    __fp16 q_prime_row_tiles[GDN_BT * GDN_SV];   // 16 KiB
    __fp16 k_row_tiles[GDN_BT * GDN_SV];         // 16 KiB
    __fp16 k_prime_row_tiles[GDN_BT * GDN_SV];   // 16 KiB
    __fp16 k_col_tiles[GDN_BT * GDN_SV];         // 16 KiB
    __fp16 v_inter_tiles[GDN_BT * GDN_SV];       // 16 KiB
    __fp16 o_inter_tiles[GDN_BT * GDN_SV];       // 16 KiB
    __fp16 v_prime_col_tiles[GDN_BT * GDN_SV];   // 16 KiB
    __fp16 delta_tiles[GDN_BT * GDN_SV];         // 16 KiB
    __fp16 o_intra_tiles[GDN_BT * GDN_SV];       // 16 KiB
    __fp16 d_row_tiles[GDN_SV * GDN_BT];         // 16 KiB
    __fp16 kk_tiles[GDN_BT * GDN_BT];            // 8 KiB
    __fp16 qk_tiles[GDN_BT * GDN_BT];            // 8 KiB
    __fp16 inv_row_tiles[GDN_BT * GDN_BT];       // 8 KiB
    __fp16 a_row_tiles[GDN_BT * GDN_BT];         // 8 KiB
    __fp16 decay_m[GDN_BT * GDN_BT];             // 8 KiB
    __fp16 decay_a[GDN_BT * GDN_BT];             // 8 KiB
    HVX_Vector vtcm_m[32];                       // 4 KiB
    HVX_Vector vtcm_tmp[32];                     // 4 KiB
    __fp16 l10_tile[1024];                       // 2 KiB
    __fp16 neg_a11_tile[1024];                   // 2 KiB
    __fp16 tmp10_tile[1024];                     // 2 KiB
    float g_f32[64];
    float b_f32[64];
    float lambda_init[64];
    float gamma_f32[64];
    __fp16 lambda_init_f16[64];
} GdnHeadVtcm __attribute__((aligned(2048)));

static const int32_t gdn_scatter_off[32] __attribute__((aligned(128))) = {
     0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,
     8 * 128,  9 * 128, 10 * 128, 11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128,
    16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128, 22 * 128, 23 * 128,
    24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

static inline void hex_l2fetch(const void *addr, uint32_t width, uint32_t height, uint32_t stride) {
    const uint64_t param = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | height;
    asm volatile("l2fetch(%0,%1)" :: "r"(addr), "r"(param));
}

static inline float gdn_rsqrt_f32(float x) {
    union { float f; uint32_t u; } v = { .f = x };
    v.u = 0x5f3759dfu - (v.u >> 1);
    float y = v.f;
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

static inline void gdn_scatter_sync(void *vtcm_addr) {
    asm volatile("vmem(%0+#0):scatter_release\n"
                 "v0 = vmem(%0+#0)\n" :: "r"(vtcm_addr) : "v0", "memory");
}

static inline HVX_Vector gdn_f16_mul(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_vmpy_VhfVhf(a, b);
}

static inline HVX_Vector gdn_f16_sub(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_vsub_VhfVhf(a, b);
}

static inline HVX_Vector gdn_f32_to_f16_linear(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
}

static inline HVX_VectorPair gdn_f16_to_f32_linear(HVX_Vector v) {
    return Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(v));
}

static inline HVX_Vector gdn_splat_f16(float x) {
    union { __fp16 f; uint16_t u; } v = { .f = (__fp16)x };
    return Q6_Vh_vsplat_R(v.u);
}

static inline HVX_Vector gdn_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, zero, 64));
    return Q6_Vsf_vadd_VsfVsf(v, carry_in);
}

static inline void gdn_exp2_f16x4(HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
                                  HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3) {
    const HVX_Vector zero_v = Q6_V_vzero();
    const HVX_Vector half_hf_v = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector v_clamp_min = gdn_splat_f16(-24.0f);
    const HVX_Vector c_e5 = Q6_Vh_vsplat_R(0x090a); // IEEE fp16 ln(2)^6 / 720 = 0.0001538
    const HVX_Vector c_e4 = Q6_Vh_vsplat_R(0x157d);
    const HVX_Vector c_e3 = Q6_Vh_vsplat_R(0x20ed);
    const HVX_Vector c_e2 = Q6_Vh_vsplat_R(0x2b1b);
    const HVX_Vector c_e1 = Q6_Vh_vsplat_R(0x33b0);
    const HVX_Vector c_e0 = Q6_Vh_vsplat_R(0x398c);
    const HVX_Vector c_one = Q6_Vh_vsplat_R(0x3c00);

    x0 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x0);
    x1 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x1);
    x2 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x2);
    x3 = Q6_Vhf_vmax_VhfVhf(v_clamp_min, x3);

    HVX_Vector k0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x0, half_hf_v)));
    HVX_Vector k1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x1, half_hf_v)));
    HVX_Vector k2 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x2, half_hf_v)));
    HVX_Vector k3 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x3, half_hf_v)));

    HVX_Vector xf0 = Q6_Vqf16_vsub_VhfVhf(x0, Q6_Vhf_equals_Vh(k0));
    HVX_Vector xf1 = Q6_Vqf16_vsub_VhfVhf(x1, Q6_Vhf_equals_Vh(k1));
    HVX_Vector xf2 = Q6_Vqf16_vsub_VhfVhf(x2, Q6_Vhf_equals_Vh(k2));
    HVX_Vector xf3 = Q6_Vqf16_vsub_VhfVhf(x3, Q6_Vhf_equals_Vh(k3));

    HVX_Vector y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf0, c_e5), c_e4);
    HVX_Vector y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf1, c_e5), c_e4);
    HVX_Vector y2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf2, c_e5), c_e4);
    HVX_Vector y3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(xf3, c_e5), c_e4);

    y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_e3);
    y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_e3);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xf2), c_e3);
    y3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xf3), c_e3);

    y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_e2);
    y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_e2);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xf2), c_e2);
    y3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xf3), c_e2);

    y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_e1);
    y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_e1);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xf2), c_e1);
    y3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xf3), c_e1);

    y0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_e0);
    y1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_e0);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xf2), c_e0);
    y3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xf3), c_e0);

    y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y0, xf0), c_one));
    y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y1, xf1), c_one));
    y2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y2, xf2), c_one));
    y3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(y3, xf3), c_one));

    HVX_Vector ye0 = Q6_Vh_vadd_VhVh(k0, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y0, 1), 11));
    HVX_Vector ye1 = Q6_Vh_vadd_VhVh(k1, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y1, 1), 11));
    HVX_Vector ye2 = Q6_Vh_vadd_VhVh(k2, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y2, 1), 11));
    HVX_Vector ye3 = Q6_Vh_vadd_VhVh(k3, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y3, 1), 11));

    *out0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, ye0), zero_v, Q6_Vh_vadd_VhVh(y0, Q6_Vh_vasl_VhR(k0, 10)));
    *out1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, ye1), zero_v, Q6_Vh_vadd_VhVh(y1, Q6_Vh_vasl_VhR(k1, 10)));
    *out2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, ye2), zero_v, Q6_Vh_vadd_VhVh(y2, Q6_Vh_vasl_VhR(k2, 10)));
    *out3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, ye3), zero_v, Q6_Vh_vadd_VhVh(y3, Q6_Vh_vasl_VhR(k3, 10)));
}

static inline void gdn_hmx_gemm(const __fp16 *act_tiles, const __fp16 *b_tiles, __fp16 *out_tiles,
                                int n_row_tiles, int n_col_tiles, int n_dot_tiles, int rowmajor_b,
                                __fp16 *scale) {
    const int col_k_stride = rowmajor_b ? (n_col_tiles * 1024) : 1024;
    const int col_c_stride = rowmajor_b ? 1024 : (n_dot_tiles * 1024);
    Q6_bias_mxmem2_A(scale);
    for (int rt = 0; rt < n_row_tiles; ++rt) {
        const __fp16 *a_ptr = act_tiles + rt * n_dot_tiles * 1024;
        for (int ct = 0; ct < n_col_tiles; ++ct) {
            const __fp16 *b_ptr = b_tiles + ct * col_c_stride;
            Q6_mxclracc_hf();
            for (int kt = 0; kt < n_dot_tiles; ++kt) {
                const __fp16 *at = a_ptr + kt * 1024;
                const __fp16 *bt = b_ptr + kt * col_k_stride;
                asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                             :: "r"(at), "r"(bt), "r"(2047) : "memory");
            }
            __fp16 *ot = out_tiles + (rt * n_col_tiles + ct) * 1024;
            asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(ot), "r"(0) : "memory");
        }
    }
}

enum { GDN_CONV_CB = 128 };

typedef struct {
    float *vtcm_buf; // 8 * GDN_CONV_CB * 128 floats (512 KiB) in VTCM
    float *conv_state;
    const float *conv_t;
    int g_base, valid_r, start_pos, worker;
    QstreamToken *done;
} GdnConvJob;

static void gdn_conv_worker(void *opaque) {
    GdnConvJob *j = opaque;
    const int g = j->g_base + j->worker;
    const int ch0 = g * 128;
    const int valid_r = j->valid_r;
    HVX_Vector f0[4], f1[4], f2[4], f3[4], s0[4], s1[4], s2[4];
    const HVX_Vector *pf0 = (const HVX_Vector *)(j->conv_t + 0 * 8192 + ch0);
    const HVX_Vector *pf1 = (const HVX_Vector *)(j->conv_t + 1 * 8192 + ch0);
    const HVX_Vector *pf2 = (const HVX_Vector *)(j->conv_t + 2 * 8192 + ch0);
    const HVX_Vector *pf3 = (const HVX_Vector *)(j->conv_t + 3 * 8192 + ch0);
    const HVX_UVector *ps0 = (const HVX_UVector *)(j->conv_state + 0 * 8192 + ch0);
    const HVX_UVector *ps1 = (const HVX_UVector *)(j->conv_state + 1 * 8192 + ch0);
    const HVX_UVector *ps2 = (const HVX_UVector *)(j->conv_state + 2 * 8192 + ch0);
    for (int v = 0; v < 4; ++v) {
        f0[v] = pf0[v]; f1[v] = pf1[v]; f2[v] = pf2[v]; f3[v] = pf3[v];
        s0[v] = ps0[v]; s1[v] = ps1[v]; s2[v] = ps2[v];
    }
    HVX_Vector *s_arr[3] = {s0, s1, s2};
    HVX_Vector *x_base = (HVX_Vector *)(j->vtcm_buf + (size_t)j->worker * GDN_CONV_CB * 128);
    int slot = j->start_pos % 3;
    for (int r = 0; r < valid_r; ++r) {
        const int s1_idx = (slot == 2) ? 0 : slot + 1;
        const int s2_idx = (s1_idx == 2) ? 0 : s1_idx + 1;
        HVX_Vector *st0 = s_arr[slot];
        HVX_Vector *st1 = s_arr[s1_idx];
        HVX_Vector *st2 = s_arr[s2_idx];
        HVX_Vector *x = x_base + r * 4;
        HVX_Vector qv[4];
        for (int v = 0; v < 4; ++v) {
            const HVX_Vector cur = x[v];
            HVX_Vector q = Q6_Vqf32_vmpy_VsfVsf(cur, f3[v]);
            q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_Vqf32_vmpy_VsfVsf(st0[v], f0[v]));
            q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_Vqf32_vmpy_VsfVsf(st1[v], f1[v]));
            q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_Vqf32_vmpy_VsfVsf(st2[v], f2[v]));
            st0[v] = cur;
            qv[v] = Q6_Vsf_equals_Vqf32(q);
        }
        HVX_Vector sg0, sg1, sg2, sg3;
        sigmoid_sf_quad(qv[0], qv[1], qv[2], qv[3], &sg0, &sg1, &sg2, &sg3);
        x[0] = Q6_Vsf_vmpy_VsfVsf(qv[0], sg0);
        x[1] = Q6_Vsf_vmpy_VsfVsf(qv[1], sg1);
        x[2] = Q6_Vsf_vmpy_VsfVsf(qv[2], sg2);
        x[3] = Q6_Vsf_vmpy_VsfVsf(qv[3], sg3);
        slot = s1_idx;
    }
    HVX_UVector *ds0 = (HVX_UVector *)(j->conv_state + 0 * 8192 + ch0);
    HVX_UVector *ds1 = (HVX_UVector *)(j->conv_state + 1 * 8192 + ch0);
    HVX_UVector *ds2 = (HVX_UVector *)(j->conv_state + 2 * 8192 + ch0);
    for (int v = 0; v < 4; ++v) {
        ds0[v] = s0[v]; ds1[v] = s1[v]; ds2[v] = s2[v];
    }
    qstream_token_done(j->done);
}

typedef struct {
    GdnHeadVtcm *hv[GDN_HEADS_BATCH];
    const float *sc_qkv;
    const float *sc_z;
    const float *sc_g;
    const float *sc_beta;
    float *sc_mid;
    float *delta_state;
    const HVX_Vector *norm_gamma; // 4 HVX vectors
    int head_base;
    int chunk_idx;
    int t_start;
    int valid_tokens;
    int n_chunks;
    int rows;
    int worker;
    QstreamToken *done;
} GdnWorkerJob;

static void gdn_pack_s_col_tiles(GdnHeadVtcm *hv) {
    const HVX_Vector v_scat_base = *(const HVX_Vector *)gdn_scatter_off;
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t pair_region = (size_t)(2 * 2048 - 1);
    for (int r0 = 0; r0 < 4; ++r0) {
        __fp16 *tile_base = hv->s_col_tiles + (size_t)r0 * 4 * 1024;
        for (int r = 0; r < 16; ++r) {
            const int local_r = 2 * r;
            const HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
            const HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            const float *p0 = hv->s_state + (size_t)(r0 * 32 + local_r + 0) * GDN_SV;
            const float *p1 = hv->s_state + (size_t)(r0 * 32 + local_r + 1) * GDN_SV;
            for (int d = 0; d < 2; ++d) {
                HVX_Vector vh0 = gdn_f32_to_f16_linear(*(const HVX_Vector *)(p0 + d * 64),
                                                       *(const HVX_Vector *)(p0 + d * 64 + 32));
                HVX_Vector vh1 = gdn_f32_to_f16_linear(*(const HVX_Vector *)(p1 + d * 64),
                                                       *(const HVX_Vector *)(p1 + d * 64 + 32));
                __fp16 *tb = tile_base + (size_t)(2 * d) * 1024;
                Q6_vscatter_RMVwV((size_t)tb, pair_region, v_off0, vh0);
                Q6_vscatter_RMVwV((size_t)tb, pair_region, v_off1, vh1);
            }
        }
    }
    gdn_scatter_sync(hv->s_col_tiles);
}

// Each batch has four K owners and four Q owners. Head state stays private.
enum { GDN_PAIRS = GDN_HEADS_BATCH / 2 };
_Static_assert(GDN_H == 2 * GDN_KH && GDN_HEADS_BATCH % 2 == 0 && GDN_KH % GDN_PAIRS == 0, "GDN pairing");
static inline int gdn_head_for_worker(int head_base, int w) {
    return head_base + w % GDN_PAIRS + (w / GDN_PAIRS) * GDN_KH;
}

static inline int gdn_head(const GdnWorkerJob *j) {
    return gdn_head_for_worker(j->head_base, j->worker);
}

static void gdn_hvx_init_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const int h = gdn_head(j);
    const float *src = j->delta_state + (size_t)h * GDN_SV * GDN_SV;
    HVX_Vector *dst = (HVX_Vector *)hv->s_state;
    const HVX_UVector *usrc = (const HVX_UVector *)src;
    for (int v = 0; v < GDN_SV * GDN_SV / 32; ++v)
        dst[v] = usrc[v];
    gdn_pack_s_col_tiles(hv);
    qstream_token_done(j->done);
}

static void gdn_hvx_store_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const int h = gdn_head(j);
    const HVX_Vector *src = (const HVX_Vector *)hv->s_state;
    HVX_UVector *dst = (HVX_UVector *)(j->delta_state + (size_t)h * GDN_SV * GDN_SV);
    for (int v = 0; v < GDN_SV * GDN_SV / 32; ++v)
        dst[v] = src[v];
    qstream_token_done(j->done);
}

static void gdn_pack_qk_tiles(__fp16 *dst_tiles, __fp16 *dst_prime_tiles, __fp16 *dst_col_tiles,
                              const float *src, int valid, const __fp16 *scale_per_row) {
    const HVX_Vector v_scat_base = *(const HVX_Vector *)gdn_scatter_off;
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t pair_region = (size_t)(2 * 2048 - 1);
    const uint32_t *scale_pairs = (const uint32_t *)scale_per_row;
    const HVX_Vector zero = Q6_V_vzero();

    for (int r = 0; r < 64; r += 2) {
        const int r0 = r / 32;
        const int local_r = r % 32;
        const int r1 = local_r / 2;
        const int has0 = r < valid;
        const int has1 = r + 1 < valid;
        const float *p0 = src + (size_t)(r + 0) * GDN_SV;
        const float *p1 = src + (size_t)(r + 1) * GDN_SV;

        const HVX_Vector a0 = has0 ? *(const HVX_Vector *)(p0 + 0) : zero;
        const HVX_Vector a1 = has0 ? *(const HVX_Vector *)(p0 + 32) : zero;
        const HVX_Vector a2 = has0 ? *(const HVX_Vector *)(p0 + 64) : zero;
        const HVX_Vector a3 = has0 ? *(const HVX_Vector *)(p0 + 96) : zero;
        const HVX_Vector b0 = has1 ? *(const HVX_Vector *)(p1 + 0) : zero;
        const HVX_Vector b1 = has1 ? *(const HVX_Vector *)(p1 + 32) : zero;
        const HVX_Vector b2 = has1 ? *(const HVX_Vector *)(p1 + 64) : zero;
        const HVX_Vector b3 = has1 ? *(const HVX_Vector *)(p1 + 96) : zero;

        HVX_Vector sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0, a0), Q6_Vqf32_vmpy_VsfVsf(a1, a1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a2, a2), Q6_Vqf32_vmpy_VsfVsf(a3, a3)));
        HVX_Vector sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(b0, b0), Q6_Vqf32_vmpy_VsfVsf(b1, b1)),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(b2, b2), Q6_Vqf32_vmpy_VsfVsf(b3, b3)));

        const float f0 = gdn_rsqrt_f32(fmaxf(hsum_sf(Q6_Vsf_equals_Vqf32(sq0)), 1e-12f));
        const float f1 = gdn_rsqrt_f32(fmaxf(hsum_sf(Q6_Vsf_equals_Vqf32(sq1)), 1e-12f));
        const HVX_Vector sc0 = constant_sf(f0);
        const HVX_Vector sc1 = constant_sf(f1);

        const HVX_Vector vh0 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a0, sc0), Q6_Vsf_vmpy_VsfVsf(b0, sc1));
        const HVX_Vector vh1 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a1, sc0), Q6_Vsf_vmpy_VsfVsf(b1, sc1));
        const HVX_Vector vh2 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a2, sc0), Q6_Vsf_vmpy_VsfVsf(b2, sc1));
        const HVX_Vector vh3 = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a3, sc0), Q6_Vsf_vmpy_VsfVsf(b3, sc1));

        __fp16 *r_base = dst_tiles + (size_t)r0 * 4 * 1024;
        ((HVX_Vector *)(r_base + 0 * 1024))[r1] = vh0;
        ((HVX_Vector *)(r_base + 1 * 1024))[r1] = vh1;
        ((HVX_Vector *)(r_base + 2 * 1024))[r1] = vh2;
        ((HVX_Vector *)(r_base + 3 * 1024))[r1] = vh3;

        if (dst_prime_tiles) {
            const HVX_Vector v_scale = Q6_V_vsplat_R(scale_pairs[r / 2]);
            __fp16 *p_base = dst_prime_tiles + (size_t)r0 * 4 * 1024;
            ((HVX_Vector *)(p_base + 0 * 1024))[r1] = gdn_f16_mul(vh0, v_scale);
            ((HVX_Vector *)(p_base + 1 * 1024))[r1] = gdn_f16_mul(vh1, v_scale);
            ((HVX_Vector *)(p_base + 2 * 1024))[r1] = gdn_f16_mul(vh2, v_scale);
            ((HVX_Vector *)(p_base + 3 * 1024))[r1] = gdn_f16_mul(vh3, v_scale);
        }

        if (dst_col_tiles) {
            const HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(local_r * 4));
            const HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
            __fp16 *c_base = dst_col_tiles + (size_t)r0 * 4 * 1024;
            HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
            Q6_vscatter_RMVwV((size_t)(c_base + 0 * 1024), pair_region, v_off0, Q6_V_lo_W(vp01));
            Q6_vscatter_RMVwV((size_t)(c_base + 0 * 1024), pair_region, v_off1, Q6_V_hi_W(vp01));
            HVX_VectorPair vp23 = Q6_W_vdeal_VVR(vh3, vh2, -2);
            Q6_vscatter_RMVwV((size_t)(c_base + 2 * 1024), pair_region, v_off0, Q6_V_lo_W(vp23));
            Q6_vscatter_RMVwV((size_t)(c_base + 2 * 1024), pair_region, v_off1, Q6_V_hi_W(vp23));
        }
    }
    if (dst_col_tiles)
        gdn_scatter_sync(dst_col_tiles);
    (void)zero;
}

static inline void gdn_dma_link_chain(hexagon_udma_descriptor_type0_t *desc, int count) {
    for (int i = 0; i + 1 < count; ++i)
        desc[i].next = &desc[i + 1];
    if (count > 0)
        desc[count - 1].next = NULL;
}

static inline void gdn_dma_start_chain(hexagon_udma_descriptor_type0_t *desc, int count) {
    for (int i = 0; i < count; i += (int)(128 / sizeof(*desc)))
        __asm__ volatile("release(%0):at" :: "r"(&desc[i]) : "memory");
    Q6_dmstart_A(desc);
    __asm__ volatile("" ::: "memory");
}

static inline int gdn_dma_wait_chain(const hexagon_udma_descriptor_type0_t *desc, int count) {
    const unsigned status = Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return (status & 3u) != HEXAGON_UDMA_DM0_STATUS_IDLE || !desc[count - 1].dstate ? 5 : 0;
}

static int gdn_dma_build_x(hexagon_udma_descriptor_type0_t *desc, GdnHeadVtcm *const *hv,
                           const float *sc_qkv, int rows, int head_base, int t_start, int valid) {
    const uint32_t bytes = (uint32_t)valid * 512u;
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        const int h = gdn_head_for_worker(head_base, w);
        const int kh = h % GDN_KH;
        const int own_k = w < GDN_PAIRS;
        const float *src = sc_qkv + ((size_t)(kh + (own_k ? GDN_KH : 0)) * rows + t_start) * GDN_SV;
        desc[w] = (hexagon_udma_descriptor_type0_t){
            .length = bytes,
            .srcbypass = 0,
            .dstbypass = 1,
            .src = (void *)src,
            .dst = hv[w]->x_f32,
        };
    }
    return GDN_HEADS_BATCH;
}

static int gdn_dma_build_v(hexagon_udma_descriptor_type0_t *desc, GdnHeadVtcm *const *hv,
                           const float *sc_qkv, int rows, int head_base, int t_start, int valid) {
    const uint32_t bytes = (uint32_t)valid * 512u;
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        const int h = gdn_head_for_worker(head_base, w);
        const float *src = sc_qkv + ((size_t)(32 + h) * rows + t_start) * GDN_SV;
        desc[w] = (hexagon_udma_descriptor_type0_t){
            .length = bytes,
            .srcbypass = 0,
            .dstbypass = 1,
            .src = (void *)src,
            .dst = hv[w]->v_f32,
        };
    }
    return GDN_HEADS_BATCH;
}

static int gdn_dma_build_z(hexagon_udma_descriptor_type0_t *desc, GdnHeadVtcm *const *hv,
                           const float *sc_z, int rows, int head_base, int t_start, int valid) {
    const uint32_t bytes = (uint32_t)valid * 512u;
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        const int h = gdn_head_for_worker(head_base, w);
        const float *src = sc_z + ((size_t)h * rows + t_start) * GDN_SV;
        desc[w] = (hexagon_udma_descriptor_type0_t){
            .length = bytes,
            .srcbypass = 0,
            .dstbypass = 1,
            .src = (void *)src,
            .dst = hv[w]->x_f32,
        };
    }
    return GDN_HEADS_BATCH;
}

static int gdn_dma_build_m(hexagon_udma_descriptor_type0_t *desc, GdnHeadVtcm *const *hv,
                           float *sc_mid, int rows, int head_base, int t_start, int valid) {
    const uint32_t bytes = (uint32_t)valid * 512u;
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        const int h = gdn_head_for_worker(head_base, w);
        float *dst = sc_mid + ((size_t)h * rows + t_start) * GDN_SV;
        desc[w] = (hexagon_udma_descriptor_type0_t){
            .length = bytes,
            .srcbypass = 1,
            .dstbypass = 0,
            .src = hv[w]->v_f32,
            .dst = dst,
        };
    }
    return GDN_HEADS_BATCH;
}

static void gdn_hvx_phase1a_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const int h = gdn_head(j);
    const int valid = j->valid_tokens;
    const int t_start = j->t_start;
    const int own_k = j->worker < GDN_PAIRS;

    for (int t = 0; t < valid; ++t) {
        const int r = t_start + t;
        hv->g_f32[t] = j->sc_g[(size_t)r * GDN_H + h];
        hv->b_f32[t] = j->sc_beta[(size_t)r * GDN_H + h];
    }
    const HVX_Vector zero = Q6_V_vzero();
    for (int t = valid; t < 64; ++t) {
        hv->g_f32[t] = 0.0f;
        hv->b_f32[t] = 0.0f;
    }

    const HVX_Vector v_g0 = *(const HVX_Vector *)(hv->g_f32 + 0);
    const HVX_Vector v_g1 = *(const HVX_Vector *)(hv->g_f32 + 32);
    HVX_Vector v_gam0 = gdn_prefix_scan_f32(v_g0, zero);
    float gbuf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)gbuf = v_gam0;
    HVX_Vector v_gam1 = gdn_prefix_scan_f32(v_g1, constant_sf(gbuf[31]));

    *(HVX_Vector *)(hv->gamma_f32 + 0) = v_gam0;
    *(HVX_Vector *)(hv->gamma_f32 + 32) = v_gam1;

    const HVX_Vector v_neg20 = constant_sf(-20.0f);
    const HVX_Vector v_log2e = constant_sf(1.4426950408889634f);
    HVX_Vector c0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_neg20, Q6_Vsf_vmin_VsfVsf(zero, v_gam0)), v_log2e);
    HVX_Vector c1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_neg20, Q6_Vsf_vmin_VsfVsf(zero, v_gam1)), v_log2e);
    HVX_Vector lam_f16, d1, d2, d3;
    gdn_exp2_f16x4(gdn_f32_to_f16_linear(c0, c1), zero, zero, zero, &lam_f16, &d1, &d2, &d3);
    (void)d1; (void)d2; (void)d3;
    *(HVX_Vector *)hv->lambda_init_f16 = lam_f16;
    float a63 = hv->gamma_f32[63];
    if (a63 > 0.f) a63 = 0.f; else if (a63 < -20.f) a63 = -20.f;
    hv->lambda_init[63] = expf(a63);

    if (own_k)
        gdn_pack_qk_tiles(hv->k_row_tiles, hv->k_prime_row_tiles, hv->k_col_tiles, hv->x_f32, valid, hv->lambda_init_f16);
    else
        gdn_pack_qk_tiles(hv->q_row_tiles, hv->q_prime_row_tiles, NULL, hv->x_f32, valid, hv->lambda_init_f16);
    qstream_token_done(j->done);
}

static inline HVX_Vector gdn_decay_row_f16(float gt, HVX_Vector v_gam0, HVX_Vector v_gam1,
                                           HVX_Vector v_zero, HVX_Vector v_neg20_sf) {
    const HVX_Vector vgt = constant_sf(gt);
    HVX_Vector d0 = Q6_Vsf_vmax_VsfVsf(v_neg20_sf, Q6_Vsf_vmin_VsfVsf(v_zero, Q6_Vsf_vsub_VsfVsf(vgt, v_gam0)));
    HVX_Vector d1 = Q6_Vsf_vmax_VsfVsf(v_neg20_sf, Q6_Vsf_vmin_VsfVsf(v_zero, Q6_Vsf_vsub_VsfVsf(vgt, v_gam1)));
    return gdn_f32_to_f16_linear(d0, d1);
}

static void gdn_hvx_phase1b_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];

    // Phase 1a published both normalized FP16 tiles. Apply this head's lambda
    // to its peer's tile while HMX consumes only the locally built primes.
    const int own_k = j->worker < GDN_PAIRS;
    const GdnHeadVtcm *peer = j->hv[(j->worker + GDN_PAIRS) % GDN_HEADS_BATCH];
    const HVX_Vector *src = (const HVX_Vector *)(own_k ? peer->q_row_tiles : peer->k_row_tiles);
    HVX_Vector *dst = (HVX_Vector *)(own_k ? hv->q_prime_row_tiles : hv->k_prime_row_tiles);
    const uint32_t *pairs = (const uint32_t *)hv->lambda_init_f16;
    for (int r = 0; r < GDN_BT / 2; ++r) {
        const HVX_Vector scale = Q6_V_vsplat_R(pairs[r]);
        const int base = (r / 16) * 64 + r % 16;
        for (int c = 0; c < 4; ++c)
            dst[base + c * 16] = gdn_f16_mul(src[base + c * 16], scale);
    }

    const float *gamma_f32 = hv->gamma_f32;
    const HVX_Vector v_gam0 = *(const HVX_Vector *)(hv->gamma_f32 + 0);
    const HVX_Vector v_gam1 = *(const HVX_Vector *)(hv->gamma_f32 + 32);
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_neg20_sf = constant_sf(-20.0f);
    const HVX_Vector v_log2e = gdn_splat_f16(1.4426950408889634f);
    const HVX_Vector v_one = gdn_splat_f16(1.0f);

    *(HVX_Vector *)(hv->decay_m + 0) = v_zero;
    *(HVX_Vector *)(hv->decay_a + 0) = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one);

    for (int t = 1; t <= 57; t += 4) {
        const int t0 = t + 0, t1 = t + 1, t2 = t + 2, t3 = t + 3;
        HVX_Vector d0 = gdn_decay_row_f16(gamma_f32[t0], v_gam0, v_gam1, v_zero, v_neg20_sf);
        HVX_Vector d1 = gdn_decay_row_f16(gamma_f32[t1], v_gam0, v_gam1, v_zero, v_neg20_sf);
        HVX_Vector d2 = gdn_decay_row_f16(gamma_f32[t2], v_gam0, v_gam1, v_zero, v_neg20_sf);
        HVX_Vector d3 = gdn_decay_row_f16(gamma_f32[t3], v_gam0, v_gam1, v_zero, v_neg20_sf);

        HVX_Vector e0, e1, e2, e3;
        gdn_exp2_f16x4(gdn_f16_mul(d0, v_log2e), gdn_f16_mul(d1, v_log2e),
                       gdn_f16_mul(d2, v_log2e), gdn_f16_mul(d3, v_log2e),
                       &e0, &e1, &e2, &e3);

        const HVX_VectorPred mlt0 = Q6_Q_vsetq2_R(2 * t0);
        const HVX_VectorPred mlt1 = Q6_Q_vsetq2_R(2 * t1);
        const HVX_VectorPred mlt2 = Q6_Q_vsetq2_R(2 * t2);
        const HVX_VectorPred mlt3 = Q6_Q_vsetq2_R(2 * t3);

        const HVX_Vector vm0 = Q6_V_vand_QV(mlt0, e0);
        const HVX_Vector vm1 = Q6_V_vand_QV(mlt1, e1);
        const HVX_Vector vm2 = Q6_V_vand_QV(mlt2, e2);
        const HVX_Vector vm3 = Q6_V_vand_QV(mlt3, e3);

        const HVX_VectorPred md0 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t0 + 1)), mlt0);
        const HVX_VectorPred md1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t1 + 1)), mlt1);
        const HVX_VectorPred md2 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t2 + 1)), mlt2);
        const HVX_VectorPred md3 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t3 + 1)), mlt3);

        *(HVX_Vector *)(hv->decay_m + t0 * 64) = vm0;
        *(HVX_Vector *)(hv->decay_a + t0 * 64) = Q6_V_vmux_QVV(md0, v_one, vm0);
        *(HVX_Vector *)(hv->decay_m + t1 * 64) = vm1;
        *(HVX_Vector *)(hv->decay_a + t1 * 64) = Q6_V_vmux_QVV(md1, v_one, vm1);
        *(HVX_Vector *)(hv->decay_m + t2 * 64) = vm2;
        *(HVX_Vector *)(hv->decay_a + t2 * 64) = Q6_V_vmux_QVV(md2, v_one, vm2);
        *(HVX_Vector *)(hv->decay_m + t3 * 64) = vm3;
        *(HVX_Vector *)(hv->decay_a + t3 * 64) = Q6_V_vmux_QVV(md3, v_one, vm3);
    }
    {
        HVX_Vector d0 = gdn_decay_row_f16(gamma_f32[61], v_gam0, v_gam1, v_zero, v_neg20_sf);
        HVX_Vector d1 = gdn_decay_row_f16(gamma_f32[62], v_gam0, v_gam1, v_zero, v_neg20_sf);
        HVX_Vector d2 = gdn_decay_row_f16(gamma_f32[63], v_gam0, v_gam1, v_zero, v_neg20_sf);
        HVX_Vector e0, e1, e2, e3;
        gdn_exp2_f16x4(gdn_f16_mul(d0, v_log2e), gdn_f16_mul(d1, v_log2e),
                       gdn_f16_mul(d2, v_log2e), v_zero, &e0, &e1, &e2, &e3);
        (void)e3;
        const HVX_VectorPred mlt0 = Q6_Q_vsetq2_R(2 * 61);
        const HVX_VectorPred mlt1 = Q6_Q_vsetq2_R(2 * 62);
        const HVX_VectorPred mlt2 = Q6_Q_vsetq2_R(2 * 63);
        const HVX_Vector vm0 = Q6_V_vand_QV(mlt0, e0);
        const HVX_Vector vm1 = Q6_V_vand_QV(mlt1, e1);
        const HVX_Vector vm2 = Q6_V_vand_QV(mlt2, e2);
        const HVX_VectorPred md0 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * 62), mlt0);
        const HVX_VectorPred md1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * 63), mlt1);
        const HVX_VectorPred md2 = Q6_Q_and_QQn(Q6_Q_vcmp_eq_VhVh(v_zero, v_zero), mlt2);
        *(HVX_Vector *)(hv->decay_m + 61 * 64) = vm0;
        *(HVX_Vector *)(hv->decay_a + 61 * 64) = Q6_V_vmux_QVV(md0, v_one, vm0);
        *(HVX_Vector *)(hv->decay_m + 62 * 64) = vm1;
        *(HVX_Vector *)(hv->decay_a + 62 * 64) = Q6_V_vmux_QVV(md1, v_one, vm1);
        *(HVX_Vector *)(hv->decay_m + 63 * 64) = vm2;
        *(HVX_Vector *)(hv->decay_a + 63 * 64) = Q6_V_vmux_QVV(md2, v_one, vm2);
    }
    qstream_token_done(j->done);
}

static void gdn_hvx_phase2_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const HVX_Vector v_one = gdn_splat_f16(1.0f);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq2_R(64);

    uint16_t beta_u16[64] __attribute__((aligned(128)));
    uint16_t l00[32][32] __attribute__((aligned(128)));
    uint16_t l11[32][32] __attribute__((aligned(128)));

    *(HVX_Vector *)beta_u16 = gdn_f32_to_f16_linear(*(const HVX_Vector *)(hv->b_f32 + 0),
                                                   *(const HVX_Vector *)(hv->b_f32 + 32));

    const HVX_Vector *kk00 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->kk_tiles + 0 * 1024);
    const HVX_Vector *kk01 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->kk_tiles + 1 * 1024);
    const HVX_Vector *kk10 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->kk_tiles + 2 * 1024);
    const HVX_Vector *kk11 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->kk_tiles + 3 * 1024);

    HVX_Vector *__restrict__ tile00 = (HVX_Vector *)(hv->inv_row_tiles + 0 * 1024);
    HVX_Vector *__restrict__ tile01 = (HVX_Vector *)(hv->inv_row_tiles + 1 * 1024);
    HVX_Vector *__restrict__ tile11 = (HVX_Vector *)(hv->inv_row_tiles + 3 * 1024);
    HVX_Vector *p_l10 = (HVX_Vector *)hv->l10_tile;
    HVX_Vector *p_neg_a11 = (HVX_Vector *)hv->neg_a11_tile;
    HVX_Vector *p_l00 = (HVX_Vector *)l00;
    HVX_Vector *p_l11 = (HVX_Vector *)l11;

    for (int r = 0; r < 16; ++r) tile01[r] = vzero;

    for (int r = 0; r < 16; ++r) {
        const int t0 = 2 * r, t1 = t0 + 1;
        HVX_VectorPair vp0 = Q6_W_vdeal_VVR(kk01[r], kk00[r], -2);
        HVX_Vector r0 = gdn_f16_mul(gdn_f16_mul(Q6_V_lo_W(vp0), *(const HVX_Vector *)(hv->decay_m + t0 * 64)),
                                    Q6_Vh_vsplat_R(beta_u16[t0]));
        HVX_Vector r1 = gdn_f16_mul(gdn_f16_mul(Q6_V_hi_W(vp0), *(const HVX_Vector *)(hv->decay_m + t1 * 64)),
                                    Q6_Vh_vsplat_R(beta_u16[t1]));
        p_l00[r] = Q6_V_vmux_QVV(q_mask64, r0, Q6_V_vror_VR(r1, 64));
    }
    for (int r = 0; r < 16; ++r) {
        const int t0 = 32 + 2 * r, t1 = t0 + 1;
        HVX_VectorPair vp1 = Q6_W_vdeal_VVR(kk11[r], kk10[r], -2);
        HVX_Vector r0 = gdn_f16_mul(gdn_f16_mul(Q6_V_lo_W(vp1), *(const HVX_Vector *)(hv->decay_m + t0 * 64)),
                                    Q6_Vh_vsplat_R(beta_u16[t0]));
        HVX_Vector r1 = gdn_f16_mul(gdn_f16_mul(Q6_V_hi_W(vp1), *(const HVX_Vector *)(hv->decay_m + t1 * 64)),
                                    Q6_Vh_vsplat_R(beta_u16[t1]));
        HVX_VectorPair vp_l10 = Q6_W_vshuff_VVR(r1, r0, -2);
        p_l10[r] = Q6_V_lo_W(vp_l10);
        p_l11[r] = Q6_V_vmux_QVV(q_mask64, Q6_V_vror_VR(r0, 64), r1);
    }

    HVX_Vector a_rows[32];
    a_rows[0] = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one);
    for (int t = 1; t < 32; ++t) {
        HVX_Vector acc0 = vzero, acc1 = vzero;
        int k = 0;
        for (; k + 1 < t; k += 2) {
            acc0 = Q6_Vqf16_vadd_Vqf16Vqf16(acc0, Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(l00[t][k + 0]), a_rows[k + 0]));
            acc1 = Q6_Vqf16_vadd_Vqf16Vqf16(acc1, Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(l00[t][k + 1]), a_rows[k + 1]));
        }
        if (k < t)
            acc0 = Q6_Vqf16_vadd_Vqf16Vqf16(acc0, Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(l00[t][k]), a_rows[k]));
        HVX_Vector v_inv = gdn_f16_sub(vzero, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(acc0, acc1)));
        HVX_VectorPred q_diag = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t + 1)), Q6_Q_vsetq2_R(2 * t));
        a_rows[t] = Q6_V_vand_QV(q_mask64, Q6_V_vmux_QVV(q_diag, v_one, v_inv));
    }
    for (int r = 0; r < 16; ++r) {
        HVX_VectorPair vp = Q6_W_vshuff_VVR(a_rows[2 * r + 1], a_rows[2 * r + 0], -2);
        tile00[r] = Q6_V_lo_W(vp);
    }

    a_rows[0] = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one);
    for (int t = 1; t < 32; ++t) {
        HVX_Vector acc0 = vzero, acc1 = vzero;
        int k = 0;
        for (; k + 1 < t; k += 2) {
            acc0 = Q6_Vqf16_vadd_Vqf16Vqf16(acc0, Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(l11[t][k + 0]), a_rows[k + 0]));
            acc1 = Q6_Vqf16_vadd_Vqf16Vqf16(acc1, Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(l11[t][k + 1]), a_rows[k + 1]));
        }
        if (k < t)
            acc0 = Q6_Vqf16_vadd_Vqf16Vqf16(acc0, Q6_Vqf16_vmpy_VhfVhf(Q6_Vh_vsplat_R(l11[t][k]), a_rows[k]));
        HVX_Vector v_inv = gdn_f16_sub(vzero, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(acc0, acc1)));
        HVX_VectorPred q_diag = Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t + 1)), Q6_Q_vsetq2_R(2 * t));
        a_rows[t] = Q6_V_vand_QV(q_mask64, Q6_V_vmux_QVV(q_diag, v_one, v_inv));
    }
    for (int r = 0; r < 16; ++r) {
        HVX_VectorPair vp = Q6_W_vshuff_VVR(a_rows[2 * r + 1], a_rows[2 * r + 0], -2);
        HVX_Vector t11 = Q6_V_lo_W(vp);
        tile11[r] = t11;
        p_neg_a11[r] = gdn_f16_sub(vzero, t11);
    }
    qstream_token_done(j->done);
}

static void gdn_hvx_phase3a_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const int valid = j->valid_tokens;
    const HVX_Vector zero = Q6_V_vzero();
    for (int r0 = 0; r0 < 2; ++r0) {
        const float *b_r0 = hv->b_f32 + r0 * 32;
        // Share each pair of beta broadcasts across all four 32-column tiles.
        for (int r = 0; r < 16; ++r) {
            const int t0 = r0 * 32 + 2 * r;
            const int has0 = t0 < valid;
            const int has1 = t0 + 1 < valid;
            const HVX_Vector beta0 = constant_sf(b_r0[2 * r]);
            const HVX_Vector beta1 = constant_sf(b_r0[2 * r + 1]);
            const HVX_Vector *v = (const HVX_Vector *)(hv->v_f32 + (size_t)t0 * GDN_SV);
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                const HVX_Vector *t_in = (const HVX_Vector *)(hv->v_inter_tiles + (r0 * 4 + c) * 1024);
                HVX_Vector *t_out = (HVX_Vector *)(hv->v_prime_col_tiles + (c * 2 + r0) * 1024);
                const HVX_VectorPair vi = Q6_Wsf_vcvt_Vhf(t_in[r]);
                const HVX_Vector v0 = has0 ? v[c] : zero;
                const HVX_Vector v1 = has1 ? v[c + 4] : zero;
                const HVX_Vector vp0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(v0, Q6_V_lo_W(vi)), beta0);
                const HVX_Vector vp1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(v1, Q6_V_hi_W(vi)), beta1);
                t_out[r] = Q6_Vhf_vcvt_VsfVsf(vp0, vp1);
            }
        }
    }
    qstream_token_done(j->done);
}

static void gdn_hvx_phase3b_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const HVX_Vector *qk00 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->qk_tiles + 0 * 1024);
    const HVX_Vector *qk01 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->qk_tiles + 1 * 1024);
    const HVX_Vector *qk10 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->qk_tiles + 2 * 1024);
    const HVX_Vector *qk11 = (const HVX_Vector *)(j->hv[j->worker % GDN_PAIRS]->qk_tiles + 3 * 1024);
    HVX_Vector *a00 = (HVX_Vector *)(hv->a_row_tiles + 0 * 1024);
    HVX_Vector *a01 = (HVX_Vector *)(hv->a_row_tiles + 1 * 1024);
    HVX_Vector *a10 = (HVX_Vector *)(hv->a_row_tiles + 2 * 1024);
    HVX_Vector *a11 = (HVX_Vector *)(hv->a_row_tiles + 3 * 1024);
    for (int r = 0; r < 16; ++r) {
        HVX_VectorPair vp0 = Q6_W_vdeal_VVR(qk01[r], qk00[r], -2);
        HVX_Vector r0 = gdn_f16_mul(Q6_V_lo_W(vp0), *(const HVX_Vector *)(hv->decay_a + (2 * r + 0) * 64));
        HVX_Vector r1 = gdn_f16_mul(Q6_V_hi_W(vp0), *(const HVX_Vector *)(hv->decay_a + (2 * r + 1) * 64));
        HVX_VectorPair pa0 = Q6_W_vshuff_VVR(r1, r0, -2);
        a00[r] = Q6_V_lo_W(pa0);
        a01[r] = Q6_V_hi_W(pa0);

        HVX_VectorPair vp1 = Q6_W_vdeal_VVR(qk11[r], qk10[r], -2);
        HVX_Vector r2 = gdn_f16_mul(Q6_V_lo_W(vp1), *(const HVX_Vector *)(hv->decay_a + (32 + 2 * r + 0) * 64));
        HVX_Vector r3 = gdn_f16_mul(Q6_V_hi_W(vp1), *(const HVX_Vector *)(hv->decay_a + (32 + 2 * r + 1) * 64));
        HVX_VectorPair pa1 = Q6_W_vshuff_VVR(r3, r2, -2);
        a10[r] = Q6_V_lo_W(pa1);
        a11[r] = Q6_V_hi_W(pa1);
    }
    qstream_token_done(j->done);
}

static void gdn_hvx_phase4_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const HVX_Vector vzero = Q6_V_vzero();
    const uint16_t *decay_last = (const uint16_t *)(hv->decay_a + 63 * 64);
    HVX_Vector *__restrict__ m = hv->vtcm_m;
    HVX_Vector *__restrict__ tmp = hv->vtcm_tmp;

    for (int col_half = 0; col_half < 2; ++col_half) {
        const int r0_base = col_half * 2;
        for (int c0 = 0; c0 < 2; ++c0) {
            const HVX_Vector *__restrict__ t0_in = (const HVX_Vector *)(hv->delta_tiles + (c0 * 4 + 2 * col_half + 0) * 1024);
            const HVX_Vector *__restrict__ t1_in = (const HVX_Vector *)(hv->delta_tiles + (c0 * 4 + 2 * col_half + 1) * 1024);
            for (int r = 0; r < 16; ++r) {
                const int s0 = c0 * 32 + 2 * r, s1 = s0 + 1;
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(t1_in[r], t0_in[r], -2);
                HVX_Vector d0 = ((decay_last[s0] & 0x7fffu) == 0u) ? vzero : gdn_f16_mul(Q6_V_lo_W(vp01), Q6_Vh_vsplat_R(decay_last[s0]));
                HVX_Vector d1 = ((decay_last[s1] & 0x7fffu) == 0u) ? vzero : gdn_f16_mul(Q6_V_hi_W(vp01), Q6_Vh_vsplat_R(decay_last[s1]));
                HVX_VectorPair p = Q6_W_vshuff_VVR(d1, d0, -4);
                tmp[2 * r + 0] = Q6_V_lo_W(p);
                tmp[2 * r + 1] = Q6_V_hi_W(p);
            }
            for (int b = 0; b < 32; b += 4) {
                HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[b + 2], tmp[b + 0], -8);
                HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[b + 3], tmp[b + 1], -8);
                m[b + 0] = Q6_V_lo_W(p0); m[b + 1] = Q6_V_hi_W(p0);
                m[b + 2] = Q6_V_lo_W(p1); m[b + 3] = Q6_V_hi_W(p1);
            }
            for (int b = 0; b < 32; b += 8) {
                for (int i = 0; i < 4; ++i) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(m[b + i + 4], m[b + i], -16);
                    tmp[b + 2 * i + 0] = Q6_V_lo_W(p);
                    tmp[b + 2 * i + 1] = Q6_V_hi_W(p);
                }
            }
            for (int b = 0; b < 32; b += 16) {
                for (int i = 0; i < 8; ++i) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[b + i + 8], tmp[b + i], -32);
                    m[b + 2 * i + 0] = Q6_V_lo_W(p);
                    m[b + 2 * i + 1] = Q6_V_hi_W(p);
                }
            }
            HVX_Vector *__restrict__ t0_out = (HVX_Vector *)(hv->d_row_tiles + ((r0_base + 0) * 2 + c0) * 1024);
            HVX_Vector *__restrict__ t1_out = (HVX_Vector *)(hv->d_row_tiles + ((r0_base + 1) * 2 + c0) * 1024);
            for (int i = 0; i < 8; ++i) {
                HVX_VectorPair p0 = Q6_W_vshuff_VVR(m[i + 16], m[i], -64);
                t0_out[2 * i + 0] = Q6_V_lo_W(p0);
                t0_out[2 * i + 1] = Q6_V_hi_W(p0);
                HVX_VectorPair p1 = Q6_W_vshuff_VVR(m[i + 24], m[i + 8], -64);
                t1_out[2 * i + 0] = Q6_V_lo_W(p1);
                t1_out[2 * i + 1] = Q6_V_hi_W(p1);
            }
        }
    }
    qstream_token_done(j->done);
}

static void gdn_hvx_phase5_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const HVX_Vector vscale = constant_sf(0.08838834765f);
    const HVX_Vector g0 = j->norm_gamma[0], g1 = j->norm_gamma[1], g2 = j->norm_gamma[2], g3 = j->norm_gamma[3];
    const int valid = j->valid_tokens;

    for (int t = 0; t < valid; ++t) {
        const int r0 = t / 32, r_rem = t % 32, p = r_rem / 2, is_hi = r_rem & 1;
        HVX_Vector o[4];
        for (int c = 0; c < 4; ++c) {
            const HVX_Vector ti = ((const HVX_Vector *)(hv->o_inter_tiles + (r0 * 4 + c) * 1024))[p];
            const HVX_Vector ta = ((const HVX_Vector *)(hv->o_intra_tiles + (r0 * 4 + c) * 1024))[p];
            const HVX_VectorPair pi = Q6_Wsf_vcvt_Vhf(ti);
            const HVX_VectorPair pa = Q6_Wsf_vcvt_Vhf(ta);
            const HVX_Vector vi = is_hi ? Q6_V_hi_W(pi) : Q6_V_lo_W(pi);
            const HVX_Vector va = is_hi ? Q6_V_hi_W(pa) : Q6_V_lo_W(pa);
            o[c] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(vi, va), vscale);
        }
        HVX_Vector sq = Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(o[0], o[0]), Q6_Vqf32_vmpy_VsfVsf(o[1], o[1])),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(o[2], o[2]), Q6_Vqf32_vmpy_VsfVsf(o[3], o[3])));
        const float factor = gdn_rsqrt_f32(hsum_sf(Q6_Vsf_equals_Vqf32(sq)) * (1.f / 128.f) + 1e-6f);
        const HVX_Vector vf = constant_sf(factor);
        const HVX_Vector *zp = (const HVX_Vector *)(hv->x_f32 + (size_t)t * GDN_SV);
        HVX_Vector *mp = (HVX_Vector *)(hv->v_f32 + (size_t)t * GDN_SV);
        HVX_Vector sig0, sig1, sig2, sig3;
        sigmoid_sf_quad(zp[0], zp[1], zp[2], zp[3], &sig0, &sig1, &sig2, &sig3);
        mp[0] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(o[0], Q6_Vsf_vmpy_VsfVsf(vf, g0)), sig0);
        mp[1] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(o[1], Q6_Vsf_vmpy_VsfVsf(vf, g1)), sig1);
        mp[2] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(o[2], Q6_Vsf_vmpy_VsfVsf(vf, g2)), sig2);
        mp[3] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(o[3], Q6_Vsf_vmpy_VsfVsf(vf, g3)), sig3);
    }
    qstream_token_done(j->done);
}

static void gdn_hvx_phase6_worker(void *opaque) {
    GdnWorkerJob *j = opaque;
    GdnHeadVtcm *hv = j->hv[j->worker];
    const HVX_Vector v_l_final = constant_sf(hv->lambda_init[63]);
    const HVX_Vector v_scat_base = *(const HVX_Vector *)gdn_scatter_off;
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const HVX_Vector v_scat_row2 = Q6_V_vsplat_R(8);
    const size_t pair_region = (size_t)(2 * 2048 - 1);
    const int need_pack = (j->chunk_idx + 1 < j->n_chunks);
    float *s_state = hv->s_state;

    for (int r0 = 0; r0 < 4; ++r0) {
        __fp16 *col_r0_base = hv->s_col_tiles + (size_t)r0 * 4 * 1024;
        for (int d = 0; d < 2; ++d) {
            const HVX_Vector *t0 = (const HVX_Vector *)(hv->s_update_tiles + (r0 * 4 + 2 * d + 0) * 1024);
            const HVX_Vector *t1 = (const HVX_Vector *)(hv->s_update_tiles + (r0 * 4 + 2 * d + 1) * 1024);
            __fp16 *col_tb = col_r0_base + (size_t)(2 * d) * 1024;
            HVX_Vector v_off0 = v_scat_base;
            HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_scat_base, v_scat_step);
            for (int r = 0; r < 16; ++r) {
                HVX_VectorPair p0 = Q6_Wsf_vcvt_Vhf(t0[r]);
                HVX_VectorPair p1 = Q6_Wsf_vcvt_Vhf(t1[r]);
                float *s0 = s_state + (size_t)(r0 * 32 + 2 * r + 0) * GDN_SV + d * 64;
                float *s1 = s_state + (size_t)(r0 * 32 + 2 * r + 1) * GDN_SV + d * 64;
                HVX_Vector s0_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(s0 + 0), v_l_final), Q6_V_lo_W(p0)));
                HVX_Vector s0_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(s0 + 32), v_l_final), Q6_V_lo_W(p1)));
                HVX_Vector s1_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(s1 + 0), v_l_final), Q6_V_hi_W(p0)));
                HVX_Vector s1_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(s1 + 32), v_l_final), Q6_V_hi_W(p1)));
                *(HVX_Vector *)(s0 + 0) = s0_lo;
                *(HVX_Vector *)(s0 + 32) = s0_hi;
                *(HVX_Vector *)(s1 + 0) = s1_lo;
                *(HVX_Vector *)(s1 + 32) = s1_hi;
                if (need_pack) {
                    HVX_Vector vh0 = gdn_f32_to_f16_linear(s0_lo, s0_hi);
                    HVX_Vector vh1 = gdn_f32_to_f16_linear(s1_lo, s1_hi);
                    Q6_vscatter_RMVwV((size_t)col_tb, pair_region, v_off0, vh0);
                    Q6_vscatter_RMVwV((size_t)col_tb, pair_region, v_off1, vh1);
                    v_off0 = Q6_Vw_vadd_VwVw(v_off0, v_scat_row2);
                    v_off1 = Q6_Vw_vadd_VwVw(v_off1, v_scat_row2);
                }
            }
        }
    }
    if (need_pack)
        gdn_scatter_sync(hv->s_col_tiles);
    qstream_token_done(j->done);
}

static inline void run_gdn_workers(QstreamPool pool, worker_callback_t fn, GdnWorkerJob *jobs,
                                   QstreamToken *done) {
    qstream_token_init(pool, done, GDN_HEADS_BATCH);
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        jobs[w].worker = w;
        jobs[w].done = done;
        if (qstream_submit(pool, (worker_pool_job_t){fn, jobs + w}))
            fn(jobs + w);
    }
}

static int gdn_prefill_impl(remote_handle64 h, HmxMemory *mem,
                            int arena_qkv, int off_qkv,
                            int arena_out, int off_out,
                            int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                            int scratch_arena,
                            int rows, int start_pos,
                            const float *x,
                            float *conv_state,
                            float *delta_state,
                            float *result,
                            int64 *stats) {
    if (!mem || !mem->arenas[arena_qkv].base || !mem->arenas[arena_out].base ||
        !mem->arenas[arena_param].base || !mem->arenas[scratch_arena].base)
        return 22;

    const size_t qkv_w_bytes = dense_weight_bytes(HMX_QTYPE_Q4_0, 2048, 12352);
    const size_t out_w_bytes = dense_weight_bytes(HMX_QTYPE_Q4_0, 4096, 2048);
    const size_t need_scratch = (size_t)rows * 16448 * sizeof(float);
    if ((size_t)off_qkv + qkv_w_bytes > (size_t)mem->arenas[arena_qkv].bytes ||
        (size_t)off_out + out_w_bytes > (size_t)mem->arenas[arena_out].bytes ||
        (size_t)off_conv + 4 * 8192 * sizeof(float) > (size_t)mem->arenas[arena_param].bytes ||
        (size_t)off_a + 32 * sizeof(float) > (size_t)mem->arenas[arena_param].bytes ||
        (size_t)off_bias + 32 * sizeof(float) > (size_t)mem->arenas[arena_param].bytes ||
        (size_t)off_norm + 128 * sizeof(float) > (size_t)mem->arenas[arena_param].bytes ||
        need_scratch > (size_t)mem->arenas[scratch_arena].bytes)
        return 22;

    const uint64_t t_start = HAP_perf_get_time_us();
    float *sc_qkv = (float *)mem->arenas[scratch_arena].base;
    float *sc_z = sc_qkv + (size_t)rows * 8192;
    float *sc_mid = sc_z + (size_t)rows * 4096;
    float *sc_g = sc_mid + (size_t)rows * 4096;
    float *sc_beta = sc_g + (size_t)rows * 32;

    const float *conv_t = (const float *)(mem->arenas[arena_param].base + off_conv);
    const float *decay_w = (const float *)(mem->arenas[arena_param].base + off_a);
    const float *bias_w = (const float *)(mem->arenas[arena_param].base + off_bias);
    const float *norm_w = (const float *)(mem->arenas[arena_param].base + off_norm);

    // Stage 1: Fused HMX QKV + Z + Alpha + Beta GEMM.
    const uint64_t t1 = HAP_perf_get_time_us();
    DenseOutTarget tgt1 = {
        .split_gdn = 1,
        .gdn_qkv = sc_qkv,
        .gdn_z = sc_z,
        .gdn_g = sc_g,
        .gdn_beta = sc_beta,
        .gdn_decay = decay_w,
        .gdn_bias = bias_w,
    };
    int rc = hmx_dense_gemm_core(h, mem, mem->arenas[arena_qkv].base + off_qkv,
                                 HMX_QTYPE_Q4_0, 2048, 12352, rows, x, &tgt1);
    if (rc) return rc;
    const uint64_t dt_qkv = HAP_perf_get_time_us() - t1;

    // Reserve VTCM once for both Stage 2 (1536 KiB triple-buffered conv ring) and Stage 3 (8 heads).
    const size_t head_stride = (sizeof(GdnHeadVtcm) + 2047) & ~(size_t)2047;
    const size_t gdn_vtcm = GDN_HEADS_BATCH * head_stride + 6144;
    rc = reserve(mem, (void *)(uintptr_t)h, (int)gdn_vtcm);
    if (rc) return rc;
    unsigned char *vbase = (unsigned char *)(((uintptr_t)mem->base + 2047) & ~(uintptr_t)2047);

    // Stage 2: Triple-buffered dispatcher-chained UDMA + 8-thread HVX conv1d (k=4) + SiLU in VTCM.
    const uint64_t t2 = HAP_perf_get_time_us();
    QstreamPool pool = qstream_gdn_pool(h);
    qurt_hvx_unlock();
    {
        const int conv_slot_floats = DENSE_WORKERS * GDN_CONV_CB * 128; // 512 KiB
        float *conv_ring[3] = {
            (float *)vbase + 0 * conv_slot_floats,
            (float *)vbase + 1 * conv_slot_floats,
            (float *)vbase + 2 * conv_slot_floats,
        };
        hexagon_udma_descriptor_type0_t cdma[DENSE_WORKERS * 2] __attribute__((aligned(128)));
        const int n_rb = (rows + GDN_CONV_CB - 1) / GDN_CONV_CB;
        const int n_gb = 64 / DENSE_WORKERS; // 8 group batches
        const int total_b = n_gb * n_rb;
        int cdma_rc = 0;

        // Prologue: load batch 0 into ring slot 0.
        {
            const int valid0 = rows < GDN_CONV_CB ? rows : GDN_CONV_CB;
            const uint32_t bytes0 = (uint32_t)valid0 * 512u;
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                cdma[w] = (hexagon_udma_descriptor_type0_t){
                    .length = bytes0, .srcbypass = 0, .dstbypass = 1,
                    .src = (void *)(sc_qkv + ((size_t)w * rows) * 128),
                    .dst = conv_ring[0] + (size_t)w * GDN_CONV_CB * 128};
            }
            gdn_dma_link_chain(cdma, DENSE_WORKERS);
            gdn_dma_start_chain(cdma, DENSE_WORKERS);
            if ((cdma_rc = gdn_dma_wait_chain(cdma, DENSE_WORKERS))) return cdma_rc;
        }

        GdnConvJob cjobs[DENSE_WORKERS];
        QstreamToken cdone;
        for (int idx = 0; idx < total_b; ++idx) {
            const int gb = (idx / n_rb) * DENSE_WORKERS;
            const int r0 = (idx % n_rb) * GDN_CONV_CB;
            const int valid_r = rows - r0 < GDN_CONV_CB ? rows - r0 : GDN_CONV_CB;
            const int cur_s = idx % 3;
            const int prv_s = (idx + 2) % 3;
            const int nxt_s = (idx + 1) % 3;

            qstream_token_init(pool, &cdone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                cjobs[w] = (GdnConvJob){conv_ring[cur_s], conv_state, conv_t, gb, valid_r, start_pos + r0, w, &cdone};
                if (qstream_submit(pool, (worker_pool_job_t){gdn_conv_worker, cjobs + w}))
                    gdn_conv_worker(cjobs + w);
            }
            int nd = 0;
            if (idx > 0) {
                const int pgb = ((idx - 1) / n_rb) * DENSE_WORKERS;
                const int pr0 = ((idx - 1) % n_rb) * GDN_CONV_CB;
                const int pval = rows - pr0 < GDN_CONV_CB ? rows - pr0 : GDN_CONV_CB;
                const uint32_t pbytes = (uint32_t)pval * 512u;
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    cdma[nd++] = (hexagon_udma_descriptor_type0_t){
                        .length = pbytes, .srcbypass = 1, .dstbypass = 0,
                        .src = conv_ring[prv_s] + (size_t)w * GDN_CONV_CB * 128,
                        .dst = sc_qkv + ((size_t)(pgb + w) * rows + pr0) * 128};
                }
            }
            if (idx + 1 < total_b) {
                const int ngb = ((idx + 1) / n_rb) * DENSE_WORKERS;
                const int nr0 = ((idx + 1) % n_rb) * GDN_CONV_CB;
                const int nval = rows - nr0 < GDN_CONV_CB ? rows - nr0 : GDN_CONV_CB;
                const uint32_t nbytes = (uint32_t)nval * 512u;
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    cdma[nd++] = (hexagon_udma_descriptor_type0_t){
                        .length = nbytes, .srcbypass = 0, .dstbypass = 1,
                        .src = (void *)(sc_qkv + ((size_t)(ngb + w) * rows + nr0) * 128),
                        .dst = conv_ring[nxt_s] + (size_t)w * GDN_CONV_CB * 128};
                }
            }
            if (nd > 0) {
                gdn_dma_link_chain(cdma, nd);
                gdn_dma_start_chain(cdma, nd);
            }
            qstream_token_wait(&cdone);
            if (nd > 0 && (cdma_rc = gdn_dma_wait_chain(cdma, nd))) return cdma_rc;
        }
        // Epilogue: flush final batch back to sc_qkv.
        {
            const int lidx = total_b - 1;
            const int lgb = (lidx / n_rb) * DENSE_WORKERS;
            const int lr0 = (lidx % n_rb) * GDN_CONV_CB;
            const int lval = rows - lr0 < GDN_CONV_CB ? rows - lr0 : GDN_CONV_CB;
            const uint32_t lbytes = (uint32_t)lval * 512u;
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                cdma[w] = (hexagon_udma_descriptor_type0_t){
                    .length = lbytes, .srcbypass = 1, .dstbypass = 0,
                    .src = conv_ring[lidx % 3] + (size_t)w * GDN_CONV_CB * 128,
                    .dst = sc_qkv + ((size_t)(lgb + w) * rows + lr0) * 128};
            }
            gdn_dma_link_chain(cdma, DENSE_WORKERS);
            gdn_dma_start_chain(cdma, DENSE_WORKERS);
            if ((cdma_rc = gdn_dma_wait_chain(cdma, DENSE_WORKERS))) return cdma_rc;
        }
    }
    const uint64_t dt_conv = HAP_perf_get_time_us() - t2;

    // Stage 3: Chunked WY GDN (BT=64, 8 heads per batch, HMX + HVX).
    const uint64_t t3 = HAP_perf_get_time_us();
    PF_ZERO(GDN_STAT_COUNT);
    PF_START(t3);
    uint64_t gdn_hmx_us = 0;

    compute_res_hmx_mutex_t mutex = {0};
    const int modern = HAP_compute_res_hmx_lock(mem->id) != 0;
    if (modern && (rc = HAP_compute_res_hmx_lock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex, 100000)))
        return rc;
    if (modern) mutex.lock(mutex.mutex);
    qurt_hvx_unlock();

    __fp16 *scale = (__fp16 *)(vbase + GDN_HEADS_BATCH * head_stride);
    for (int j = 0; j < 128; ++j) scale[j] = (j < 64 && !(j & 1)) ? 1.f : 0.f;
    HVX_Vector *norm_gamma = (HVX_Vector *)(scale + 128);
    memcpy(norm_gamma, norm_w, 128 * sizeof(float));
    qurt_hvx_unlock();

    const int n_chunks = (rows + GDN_BT - 1) / GDN_BT;
    GdnWorkerJob jobs[GDN_HEADS_BATCH];
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        jobs[w].hv[w] = NULL;
    }
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        GdnHeadVtcm *p = (GdnHeadVtcm *)(vbase + (size_t)w * head_stride);
        for (int k = 0; k < GDN_HEADS_BATCH; ++k) jobs[k].hv[w] = p;
    }
    for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
        jobs[w].sc_qkv = sc_qkv;
        jobs[w].sc_z = sc_z;
        jobs[w].sc_g = sc_g;
        jobs[w].sc_beta = sc_beta;
        jobs[w].sc_mid = sc_mid;
        jobs[w].delta_state = delta_state;
        jobs[w].norm_gamma = norm_gamma;
        jobs[w].n_chunks = n_chunks;
        jobs[w].rows = rows;
    }

    hexagon_udma_descriptor_type0_t dma_desc[GDN_HEADS_BATCH] __attribute__((aligned(128)));
    const int first_valid = rows < GDN_BT ? rows : GDN_BT;
    int dma_rc = 0;
    int x_inflight = 0;
    int has_m = 0, m_hb = 0, m_t = 0, m_valid = 0;
    QstreamToken wdone;
    for (int hb = 0; hb < GDN_KH; hb += GDN_PAIRS) {
        const int is_last_hb = (hb + GDN_PAIRS >= GDN_KH);
        for (int w = 0; w < GDN_HEADS_BATCH; ++w) jobs[w].head_base = hb;
        run_gdn_workers(pool, gdn_hvx_init_worker, jobs, &wdone);
        if (hb == 0) {
            x_inflight = gdn_dma_build_x(dma_desc, jobs[0].hv, sc_qkv, rows, hb, 0, first_valid);
            gdn_dma_link_chain(dma_desc, x_inflight);
            gdn_dma_start_chain(dma_desc, x_inflight);
        }
        qstream_token_wait(&wdone);
        if (x_inflight) {
            if ((dma_rc = gdn_dma_wait_chain(dma_desc, x_inflight))) break;
            x_inflight = 0;
        }
        PF_LAP(0);

        for (int c = 0; c < n_chunks; ++c) {
            const int t_start = c * GDN_BT;
            const int valid = rows - t_start < GDN_BT ? rows - t_start : GDN_BT;
            for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
                jobs[w].chunk_idx = c;
                jobs[w].t_start = t_start;
                jobs[w].valid_tokens = valid;
            }

            // Phase 1a overlapped with previous chunk's M DMA out (hv->v_f32 -> sc_mid).
            run_gdn_workers(pool, gdn_hvx_phase1a_worker, jobs, &wdone);
            int nm_dma = 0;
            if (has_m) {
                nm_dma = gdn_dma_build_m(dma_desc, jobs[0].hv, sc_mid, rows, m_hb, m_t, m_valid);
                gdn_dma_link_chain(dma_desc, nm_dma);
                gdn_dma_start_chain(dma_desc, nm_dma);
            }
            qstream_token_wait(&wdone);
            if (nm_dma) {
                if ((dma_rc = gdn_dma_wait_chain(dma_desc, nm_dma))) break;
                has_m = 0;
            }
            PF_LAP(1);

            // Start V DMA into hv->v_f32 here and keep it running across BOTH Phase 1b+hmx and Phase 2+hmx.
            run_gdn_workers(pool, gdn_hvx_phase1b_worker, jobs, &wdone);
            const int nv_dma = gdn_dma_build_v(dma_desc, jobs[0].hv, sc_qkv, rows, hb, t_start, valid);
            gdn_dma_link_chain(dma_desc, nv_dma);
            gdn_dma_start_chain(dma_desc, nv_dma);
            {
                const uint64_t th = HAP_perf_get_time_us();
                for (int w = 0; w < GDN_PAIRS; ++w) {
                    GdnHeadVtcm *k = jobs[0].hv[w];
                    GdnHeadVtcm *q = jobs[0].hv[w + GDN_PAIRS];
                    gdn_hmx_gemm(k->k_row_tiles, k->k_col_tiles, k->kk_tiles, 2, 2, 4, 0, scale);
                    gdn_hmx_gemm(q->q_row_tiles, k->k_col_tiles, k->qk_tiles, 2, 2, 4, 0, scale);
                    gdn_hmx_gemm(k->k_prime_row_tiles, k->s_col_tiles, k->v_inter_tiles, 2, 4, 4, 0, scale);
                    gdn_hmx_gemm(q->q_prime_row_tiles, q->s_col_tiles, q->o_inter_tiles, 2, 4, 4, 0, scale);
                }
                gdn_hmx_us += HAP_perf_get_time_us() - th;
            }
            qstream_token_wait(&wdone);
            PF_LAP(2);

            // private projections of peer-derived primes; wait V DMA before Phase 3a reads hv->v_f32.
            run_gdn_workers(pool, gdn_hvx_phase2_worker, jobs, &wdone);
            {
                const uint64_t th = HAP_perf_get_time_us();
                for (int w = 0; w < GDN_PAIRS; ++w) {
                    GdnHeadVtcm *k = jobs[0].hv[w];
                    GdnHeadVtcm *q = jobs[0].hv[w + GDN_PAIRS];
                    gdn_hmx_gemm(q->k_prime_row_tiles, q->s_col_tiles, q->v_inter_tiles, 2, 4, 4, 0, scale);
                    gdn_hmx_gemm(k->q_prime_row_tiles, k->s_col_tiles, k->o_inter_tiles, 2, 4, 4, 0, scale);
                }
                gdn_hmx_us += HAP_perf_get_time_us() - th;
            }
            qstream_token_wait(&wdone);
            if ((dma_rc = gdn_dma_wait_chain(dma_desc, nv_dma))) break;
            PF_LAP(3);

            // HMX Batch 3: A10 = (-A11) * (L10 * A00), overlapped with HVX Phase 3a (v_prime = beta * (v - v_inter)).
            run_gdn_workers(pool, gdn_hvx_phase3a_worker, jobs, &wdone);
            {
                const uint64_t th = HAP_perf_get_time_us();
                for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
                    GdnHeadVtcm *hv = jobs[0].hv[w];
                    gdn_hmx_gemm(hv->l10_tile, hv->inv_row_tiles + 0 * 1024, hv->tmp10_tile, 1, 1, 1, 0, scale);
                    gdn_hmx_gemm(hv->neg_a11_tile, hv->tmp10_tile, hv->inv_row_tiles + 2 * 1024, 1, 1, 1, 0, scale);
                }
                gdn_hmx_us += HAP_perf_get_time_us() - th;
            }
            qstream_token_wait(&wdone);
            PF_LAP(4);

            // HMX Batch 4: delta = inv * v_prime, overlapped with HVX Phase 3b (a_row_tiles = qk * decay_a).
            run_gdn_workers(pool, gdn_hvx_phase3b_worker, jobs, &wdone);
            {
                const uint64_t th = HAP_perf_get_time_us();
                for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
                    GdnHeadVtcm *hv = jobs[0].hv[w];
                    gdn_hmx_gemm(hv->inv_row_tiles, hv->v_prime_col_tiles, hv->delta_tiles, 2, 4, 2, 0, scale);
                }
                gdn_hmx_us += HAP_perf_get_time_us() - th;
            }
            qstream_token_wait(&wdone);
            PF_LAP(5);

            // HMX Batch 5: o_intra = A * delta (rowmajor B), overlapped with HVX Phase 4 and chained Z DMA.
            run_gdn_workers(pool, gdn_hvx_phase4_worker, jobs, &wdone);
            const int nz_dma = gdn_dma_build_z(dma_desc, jobs[0].hv, sc_z, rows, hb, t_start, valid);
            gdn_dma_link_chain(dma_desc, nz_dma);
            gdn_dma_start_chain(dma_desc, nz_dma);
            {
                const uint64_t th = HAP_perf_get_time_us();
                for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
                    GdnHeadVtcm *hv = jobs[0].hv[w];
                    gdn_hmx_gemm(hv->a_row_tiles, hv->delta_tiles, hv->o_intra_tiles, 2, 4, 2, 1, scale);
                }
                gdn_hmx_us += HAP_perf_get_time_us() - th;
            }
            qstream_token_wait(&wdone);
            if ((dma_rc = gdn_dma_wait_chain(dma_desc, nz_dma))) break;
            PF_LAP(6);

            // HMX Batch 6: s_update = d_row * k_row (rowmajor B), overlapped with HVX Phase 5 (norm + z gate -> hv->v_f32).
            run_gdn_workers(pool, gdn_hvx_phase5_worker, jobs, &wdone);
            {
                const uint64_t th = HAP_perf_get_time_us();
                for (int w = 0; w < GDN_HEADS_BATCH; ++w) {
                    GdnHeadVtcm *hv = jobs[0].hv[w];
                    gdn_hmx_gemm(hv->d_row_tiles, jobs[0].hv[w % GDN_PAIRS]->k_row_tiles, hv->s_update_tiles, 4, 4, 2, 1, scale);
                }
                gdn_hmx_us += HAP_perf_get_time_us() - th;
            }
            qstream_token_wait(&wdone);
            PF_LAP(7);

            // Phase 6 overlapped with ONLY next X DMA (current M DMA deferred to next Phase 1a, or store on final chunk).
            run_gdn_workers(pool, gdn_hvx_phase6_worker, jobs, &wdone);
            int m_last_dma = 0;
            if (c + 1 < n_chunks) {
                has_m = 1; m_hb = hb; m_t = t_start; m_valid = valid;
                const int nt = (c + 1) * GDN_BT;
                const int nv = rows - nt < GDN_BT ? rows - nt : GDN_BT;
                x_inflight = gdn_dma_build_x(dma_desc, jobs[0].hv, sc_qkv, rows, hb, nt, nv);
                gdn_dma_link_chain(dma_desc, x_inflight);
                gdn_dma_start_chain(dma_desc, x_inflight);
            } else if (!is_last_hb) {
                has_m = 1; m_hb = hb; m_t = t_start; m_valid = valid;
                x_inflight = gdn_dma_build_x(dma_desc, jobs[0].hv, sc_qkv, rows, hb + GDN_PAIRS, 0, first_valid);
                gdn_dma_link_chain(dma_desc, x_inflight);
                gdn_dma_start_chain(dma_desc, x_inflight);
            } else {
                has_m = 0;
                m_last_dma = gdn_dma_build_m(dma_desc, jobs[0].hv, sc_mid, rows, hb, t_start, valid);
                gdn_dma_link_chain(dma_desc, m_last_dma);
                gdn_dma_start_chain(dma_desc, m_last_dma);
            }
            qstream_token_wait(&wdone);
            if (c + 1 < n_chunks) {
                if ((dma_rc = gdn_dma_wait_chain(dma_desc, x_inflight))) break;
                x_inflight = 0;
            }
            PF_LAP(8);
            if (m_last_dma) {
                run_gdn_workers(pool, gdn_hvx_store_worker, jobs, &wdone);
                qstream_token_wait(&wdone);
                if ((dma_rc = gdn_dma_wait_chain(dma_desc, m_last_dma))) break;
                PF_LAP(9);
            }
        }
        if (dma_rc) break;

        if (!is_last_hb) {
            run_gdn_workers(pool, gdn_hvx_store_worker, jobs, &wdone);
            qstream_token_wait(&wdone);
            PF_LAP(9);
        }
    }

    if (modern) mutex.unlock(mutex.mutex);
    if (modern) HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex);
    else HAP_compute_res_hmx_unlock(mem->id);
    qurt_hvx_unlock();
    if (dma_rc) return dma_rc;
    const uint64_t dt_gdn = HAP_perf_get_time_us() - t3;

    // Stage 4: HMX ssm_out projection (head-major sc_mid -> result).
    const uint64_t t4 = HAP_perf_get_time_us();
    DenseOutTarget tgt4 = {.split_gdn = 0, .head_major_in = 1, .output = result};
    rc = hmx_dense_gemm_core(h, mem, mem->arenas[arena_out].base + off_out,
                             HMX_QTYPE_Q4_0, 4096, 2048, rows, sc_mid, &tgt4);
    if (rc) return rc;
    const uint64_t dt_out = HAP_perf_get_time_us() - t4;
    stats[0] = (int64)dt_qkv;
    stats[1] = (int64)dt_conv;
    stats[2] = (int64)(dt_gdn > gdn_hmx_us ? dt_gdn - gdn_hmx_us : 0);
    stats[3] = (int64)gdn_hmx_us;
    stats[4] = (int64)dt_out;
    stats[5] = (int64)(HAP_perf_get_time_us() - t_start);
    return 0;
}

int qstream_gdn_prefill(remote_handle64 h,
                        int arena_qkv, int off_qkv,
                        int arena_out, int off_out,
                        int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                        int scratch_arena,
                        int rows, int start_pos,
                        const float *x, int nx,
                        float *conv_state, int nconv,
                        float *delta_state, int ndelta,
                        float *result, int nres,
                        int64 *stats, int nstats) {
    if (arena_qkv < 0 || arena_qkv >= HMX_MAX_ARENAS ||
        arena_out < 0 || arena_out >= HMX_MAX_ARENAS ||
        arena_param < 0 || arena_param >= HMX_MAX_ARENAS ||
        scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
        off_qkv < 0 || (off_qkv & 127) || off_out < 0 || (off_out & 127) ||
        off_conv < 0 || (off_conv & 127) || off_a < 0 || (off_a & 127) ||
        off_bias < 0 || (off_bias & 127) || off_norm < 0 || (off_norm & 127) ||
        rows < 1 || rows > 1024 || start_pos < 0 ||
        !x || nx != rows * 2048 || !conv_state || nconv != 3 * 8192 ||
        !delta_state || ndelta != 32 * 128 * 128 || !result || nres != rows * 2048 ||
        !stats || nstats != GDN_STAT_COUNT)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    return gdn_prefill_impl(h, mem, arena_qkv, off_qkv, arena_out, off_out,
                            arena_param, off_conv, off_a, off_bias, off_norm, scratch_arena,
                            rows, start_pos, x, conv_state, delta_state, result, stats);
}

int qstream_gdn_prefill_state(remote_handle64 h,
                              int arena_qkv, int off_qkv,
                              int arena_out, int off_out,
                              int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                              int scratch_arena,
                              int state_arena, int state_off_x, int state_off_out,
                              int rows, int start_pos,
                              float *conv_state, int nconv,
                              float *delta_state, int ndelta,
                              int64 *stats, int nstats) {
    if (arena_qkv < 0 || arena_qkv >= HMX_MAX_ARENAS ||
        arena_out < 0 || arena_out >= HMX_MAX_ARENAS ||
        arena_param < 0 || arena_param >= HMX_MAX_ARENAS ||
        scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        off_qkv < 0 || (off_qkv & 127) || off_out < 0 || (off_out & 127) ||
        off_conv < 0 || (off_conv & 127) || off_a < 0 || (off_a & 127) ||
        off_bias < 0 || (off_bias & 127) || off_norm < 0 || (off_norm & 127) ||
        state_off_x < 0 || (state_off_x & 127) || state_off_out < 0 || (state_off_out & 127) ||
        rows < 1 || rows > 1024 || start_pos < 0 ||
        !conv_state || nconv != 3 * 8192 || !delta_state || ndelta != 32 * 128 * 128 ||
        !stats || nstats != GDN_STAT_COUNT)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[state_arena].base)
        return 22;
    const size_t st_bytes = (size_t)mem->arenas[state_arena].bytes;
    if ((size_t)state_off_x + (size_t)rows * 2048 * sizeof(float) > st_bytes ||
        (size_t)state_off_out + (size_t)rows * 2048 * sizeof(float) > st_bytes)
        return 22;
    const float *x = (const float *)(mem->arenas[state_arena].base + state_off_x);
    float *result = (float *)(mem->arenas[state_arena].base + state_off_out);
    return gdn_prefill_impl(h, mem, arena_qkv, off_qkv, arena_out, off_out,
                            arena_param, off_conv, off_a, off_bias, off_norm, scratch_arena,
                            rows, start_pos, x, conv_state, delta_state, result, stats);
}

int qstream_gdn_prefill_state_res(remote_handle64 h,
                                  int arena_qkv, int off_qkv,
                                  int arena_out, int off_out,
                                  int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                                  int scratch_arena,
                                  int state_arena, int state_off_x, int state_off_out,
                                  int gdn_state_arena, int off_conv_state, int off_delta_state,
                                  int rows, int start_pos,
                                  int64 *stats, int nstats) {
    if (arena_qkv < 0 || arena_qkv >= HMX_MAX_ARENAS ||
        arena_out < 0 || arena_out >= HMX_MAX_ARENAS ||
        arena_param < 0 || arena_param >= HMX_MAX_ARENAS ||
        scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        gdn_state_arena < 0 || gdn_state_arena >= HMX_MAX_ARENAS ||
        off_qkv < 0 || (off_qkv & 127) || off_out < 0 || (off_out & 127) ||
        off_conv < 0 || (off_conv & 127) || off_a < 0 || (off_a & 127) ||
        off_bias < 0 || (off_bias & 127) || off_norm < 0 || (off_norm & 127) ||
        state_off_x < 0 || (state_off_x & 127) || state_off_out < 0 || (state_off_out & 127) ||
        off_conv_state < 0 || (off_conv_state & 127) || off_delta_state < 0 || (off_delta_state & 127) ||
        rows < 1 || rows > 1024 || start_pos < 0 ||
        !stats || nstats != GDN_STAT_COUNT)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[state_arena].base || !mem->arenas[gdn_state_arena].base)
        return 22;
    const size_t st_bytes = (size_t)mem->arenas[state_arena].bytes;
    const size_t gs_bytes = (size_t)mem->arenas[gdn_state_arena].bytes;
    if ((size_t)state_off_x + (size_t)rows * 2048 * sizeof(float) > st_bytes ||
        (size_t)state_off_out + (size_t)rows * 2048 * sizeof(float) > st_bytes ||
        (size_t)off_conv_state + (size_t)3 * 8192 * sizeof(float) > gs_bytes ||
        (size_t)off_delta_state + (size_t)32 * 128 * 128 * sizeof(float) > gs_bytes)
        return 22;
    const float *x = (const float *)(mem->arenas[state_arena].base + state_off_x);
    float *result = (float *)(mem->arenas[state_arena].base + state_off_out);
    float *conv_state = (float *)(mem->arenas[gdn_state_arena].base + off_conv_state);
    float *delta_state = (float *)(mem->arenas[gdn_state_arena].base + off_delta_state);
    return gdn_prefill_impl(h, mem, arena_qkv, off_qkv, arena_out, off_out,
                            arena_param, off_conv, off_a, off_bias, off_norm, scratch_arena,
                            rows, start_pos, x, conv_state, delta_state, result, stats);
}

int qstream_gdn_state_sync(remote_handle64 h, int gdn_state_arena, int bytes, int dir) {
    if (gdn_state_arena < 0 || gdn_state_arena >= HMX_MAX_ARENAS || bytes <= 0 || (dir != 0 && dir != 1))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[gdn_state_arena].base || (size_t)bytes > (size_t)mem->arenas[gdn_state_arena].bytes)
        return 22;
    return qurt_mem_cache_clean((qurt_addr_t)mem->arenas[gdn_state_arena].base, (qurt_size_t)bytes,
                                dir == 0 ? QURT_MEM_CACHE_INVALIDATE : QURT_MEM_CACHE_FLUSH_INVALIDATE,
                                QURT_MEM_DCACHE);
}

#else

int qstream_gdn_prefill_state_res(remote_handle64 h,
                                  int arena_qkv, int off_qkv,
                                  int arena_out, int off_out,
                                  int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                                  int scratch_arena,
                                  int state_arena, int state_off_x, int state_off_out,
                                  int gdn_state_arena, int off_conv_state, int off_delta_state,
                                  int rows, int start_pos,
                                  int64 *stats, int nstats) {
    (void)h; (void)arena_qkv; (void)off_qkv; (void)arena_out; (void)off_out;
    (void)arena_param; (void)off_conv; (void)off_a; (void)off_bias; (void)off_norm;
    (void)scratch_arena; (void)state_arena; (void)state_off_x; (void)state_off_out;
    (void)gdn_state_arena; (void)off_conv_state; (void)off_delta_state;
    (void)rows; (void)start_pos; (void)stats; (void)nstats;
    return 95;
}

int qstream_gdn_state_sync(remote_handle64 h, int gdn_state_arena, int bytes, int dir) {
    (void)h; (void)gdn_state_arena; (void)bytes; (void)dir;
    return 95;
}
int qstream_gdn_prefill(remote_handle64 h,
                        int arena_qkv, int off_qkv,
                        int arena_out, int off_out,
                        int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                        int scratch_arena,
                        int rows, int start_pos,
                        const float *x, int nx,
                        float *conv_state, int nconv,
                        float *delta_state, int ndelta,
                        float *result, int nres,
                        int64 *stats, int nstats) {
    (void)h; (void)arena_qkv; (void)off_qkv; (void)arena_out; (void)off_out;
    (void)arena_param; (void)off_conv; (void)off_a; (void)off_bias; (void)off_norm;
    (void)scratch_arena; (void)rows; (void)start_pos; (void)x; (void)nx;
    (void)conv_state; (void)nconv; (void)delta_state; (void)ndelta;
    (void)result; (void)nres; (void)stats; (void)nstats;
    return 95;
}
int qstream_gdn_prefill_state(remote_handle64 h,
                              int arena_qkv, int off_qkv,
                              int arena_out, int off_out,
                              int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                              int scratch_arena,
                              int state_arena, int state_off_x, int state_off_out,
                              int rows, int start_pos,
                              float *conv_state, int nconv,
                              float *delta_state, int ndelta,
                              int64 *stats, int nstats) {
    (void)h; (void)arena_qkv; (void)off_qkv; (void)arena_out; (void)off_out;
    (void)arena_param; (void)off_conv; (void)off_a; (void)off_bias; (void)off_norm;
    (void)scratch_arena; (void)state_arena; (void)state_off_x; (void)state_off_out;
    (void)rows; (void)start_pos; (void)conv_state; (void)nconv;
    (void)delta_state; (void)ndelta; (void)stats; (void)nstats;
    return 95;
}
#endif
#endif
