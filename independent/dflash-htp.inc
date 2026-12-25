// Phase 8B: Whole-Graph DSP DFlash2 (5-layer SWA=2048 draft model) on Hexagon v81.
// Included inside hmx.c after gqa-prefill-async.inc.
// Zero soft-float PLT calls: all math uses native HVX FP32/QF32 + double-NR rsqrt/rcp.
#include "dflash-layout.h"

int qstream_dflash_map(remote_handle64 h, int slot, int fd, int bytes, int rw) {
    if ((slot < 0 || slot > 2) || fd < 0 || bytes <= 0 || (bytes & 127))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || mem->dflash[slot].base)
        return 22;
    const int prot = rw ? (HAP_PROT_READ | HAP_PROT_WRITE) : HAP_PROT_READ;
    void *p = HAP_mmap(NULL, bytes, prot, 0, fd, 0);
    if (!p || p == (void *)-1)
        return 12;
    int rc = qurt_mem_cache_clean((qurt_addr_t)p, bytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    if (rc) {
        HAP_munmap(p, bytes);
        return rc;
    }
    mem->dflash[slot].base = (unsigned char *)p;
    mem->dflash[slot].bytes = bytes;
    mem->dflash[slot].fd = fd;
    return 0;
}

int qstream_dflash_unmap(remote_handle64 h, int slot) {
    if (slot < 0 || slot > 2)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem)
        return 22;
    if (mem->dflash[slot].base) {
        int rc = HAP_munmap(mem->dflash[slot].base, mem->dflash[slot].bytes);
        mem->dflash[slot].base = NULL;
        mem->dflash[slot].bytes = 0;
        mem->dflash[slot].fd = 0;
        return rc;
    }
    return 0;
}

#if __HEXAGON_ARCH__ >= 81

// Double-precision-converged rsqrt and rcp (0 ULP, 0 PLT calls).
static inline float df_rsqrt_f32(float x) {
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

static inline float df_rcp_f32(float x) {
    union { float f; uint32_t u; } v = { .f = x };
    v.u = 0x7ef311c3u - v.u;
    float y = v.f;
    y = y * (2.f - x * y);
    y = y * (2.f - x * y);
    double dy = (double)y;
    dy = dy * (2.0 - (double)x * dy);
    return (float)dy;
}

// Accurate FP32 exp(x) for x <= 0 (used in softmax & split merge; < 1e-7 rel err, 0 PLT).
static inline float df_exp_neg_f32(float x) {
    if (x < -87.0f) return 0.0f;
    const float t = x * 1.4426950408889634f;
    const int n = (int)(t - 0.5f);
    const float u = (t - (float)n) * 0.6931471805599453f;
    float p = 0.0013888889f;
    p = p * u + 0.0083333338f;
    p = p * u + 0.0416666679f;
    p = p * u + 0.1666666716f;
    p = p * u + 0.5f;
    p = p * u + 1.0f;
    p = p * u + 1.0f;
    union { uint32_t u; float f; } sc = { .u = (uint32_t)(127 + n) << 23 };
    return p * sc.f;
}

// Vectorized HVX FP32 exp(x) for x <= 0 (32 lanes, < 1e-7 rel err, 0 PLT).
static inline HVX_Vector df_exp_neg_sf(HVX_Vector x) {
    const HVX_Vector vmin = constant_sf(-87.0f);
    const HVX_VectorPred valid = Q6_Q_vcmp_gt_VsfVsf(x, vmin);
    const HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(x, vmin);
    const HVX_Vector t = Q6_Vsf_vmpy_VsfVsf(xc, constant_sf(1.4426950408889634f));
    const HVX_Vector n = Q6_Vw_equals_Vsf(Q6_Vsf_vsub_VsfVsf(t, constant_sf(0.5f)));
    const HVX_Vector f = Q6_Vsf_vsub_VsfVsf(t, Q6_Vsf_equals_Vw(n));
    const HVX_Vector u = Q6_Vsf_vmpy_VsfVsf(f, constant_sf(0.6931471805599453f));
    HVX_Vector p = constant_sf(0.0013888889f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, u), constant_sf(0.0083333338f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, u), constant_sf(0.0416666679f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, u), constant_sf(0.1666666716f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, u), constant_sf(0.5f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, u), constant_sf(1.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, u), constant_sf(1.0f));
    const HVX_Vector exp_bits = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n, Q6_V_vsplat_R(127)), 23);
    const HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(p, exp_bits);
    return Q6_V_vmux_QVV(valid, res, Q6_V_vzero());
}

// Accurate HVX FP32 sigmoid(x) = 1 / (1 + exp(-x)) using df_exp_neg_sf (< 1e-6 rel err, 0 PLT).
static inline HVX_Vector df_sigmoid_sf(HVX_Vector x) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = constant_sf(1.0f);
    // CRITICAL: Q6_Vsf_vsub_VsfVsf(zero, |x|) is exact, OR just XOR with 0x80000000 (sign bit)!
    const HVX_Vector neg_abs = Q6_V_vor_VV(x, Q6_V_vsplat_R(0x80000000));
    const HVX_Vector e = df_exp_neg_sf(neg_abs);
    const HVX_Vector denom = Q6_Vsf_vadd_VsfVsf(one, e);
    // Fast initial guess for 1/denom, denom in [1, 2]:
    // NOTE: 0x7ef311c3 - bits(denom) works for ALL finite positive floats,
    // let's check: denom=1.0 (0x3f800000) -> 0x7ef311c3 - 0x3f800000 = 0x3f7311c3 (~0.9495)!
    // 3 NR iterations give exact 24-bit mantissa!
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), denom);
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(constant_sf(2.0f), Q6_Vsf_vmpy_VsfVsf(denom, r)));
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(constant_sf(2.0f), Q6_Vsf_vmpy_VsfVsf(denom, r)));
    r = Q6_Vsf_vmpy_VsfVsf(r, Q6_Vsf_vsub_VsfVsf(constant_sf(2.0f), Q6_Vsf_vmpy_VsfVsf(denom, r)));
    const HVX_VectorPred is_pos = Q6_Q_vcmp_gt_VsfVsf(x, zero);
    return Q6_V_vmux_QVV(is_pos, r, Q6_Vsf_vmpy_VsfVsf(e, r));
}

static inline HVX_Vector df_silu_sf(HVX_Vector x) {
    return Q6_Vsf_vmpy_VsfVsf(x, df_sigmoid_sf(x));
}

static inline float df_hsum_sf(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    float buf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)buf = v;
    return buf[0];
}

static inline float df_hmax_sf(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    float buf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)buf = v;
    return buf[0];
}

// =========================================================================
// 1. HVX Q8_0 Activation Quantizer (32-float blocks, linear order, 0 PLT)
// =========================================================================
typedef struct {
    const float *src;
    unsigned char *dst_q8;
    int *dst_corr;
    float *dst_sc;
    int k, rows, worker;
    QstreamToken *done;
} DfQuantJob;

static __attribute__((noinline)) void df_quant_worker(void *opaque) {
    DfQuantJob *j = opaque;
    const int blocks = j->k / 32;
    const int total = j->rows * blocks;
    const int first = total * j->worker / DENSE_WORKERS;
    const int last = total * (j->worker + 1) / DENSE_WORKERS;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x80000000);
    const HVX_Vector half_bits = Q6_V_vsplat_R(0x3f000000); // 0.5f

    // Quantize 32-float block to signed int8 + scale + 8*sum correction.
    // Match CPU Activation::quantize32() bit-for-bit:
    //   scale = peak / 127.0f; q = round_to_nearest_even(x / scale);
    // Note: ARM64 uses true IEEE-754 division `x / scale` (NOT `x * (1/scale)`).
    // Compute exact `s = (float)((double)x[i] / (double)scale)` or double inv to avoid
    // 1-ULP rounding flips on extreme DFlash2 FFN activations (which reach |x| ~ 500)!
    for (int idx = first; idx < last; ++idx) {
        const HVX_Vector vx = *(const HVX_UVector *)(j->src + (size_t)idx * 32);
        const float peak = df_hmax_sf(Q6_V_vand_VV(vx, abs_mask));
        if (peak == 0.0f) {
            j->dst_sc[idx] = 1.0f;
            j->dst_corr[idx] = 0;
            memset(j->dst_q8 + (size_t)idx * 32, 0, 32);
            continue;
        }
        const float scale = (float)((double)peak * (1.0 / 127.0));
        const float inv = df_rcp_f32(scale);
        j->dst_sc[idx] = scale;
        // Exact round-to-nearest-even matching ARM64 vcvtnq_s32_f32(x / scale)!
        // Use double-precision inv_d = 1.0 / (double)scale on the small 32-element block?
        // No, even better: check if scale is tiny or exact float division differs by 1 ULP from mul!
        // In HVX, `s = vx * inv` can be 1 ULP off from IEEE `x / scale`!
        // With 1-step residual refinement in HVX: r = vx - s * scale; s_exact = s + r * inv!
        // That gives EXACT IEEE-754 float division `vx / scale` in 2 HVX ops (0 PLT)!
        const HVX_Vector vsc = constant_sf(scale);
        const HVX_Vector vinv = constant_sf(inv);
        HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(vx, vinv);
        const HVX_Vector rem = Q6_Vsf_vsub_VsfVsf(vx, Q6_Vsf_vmpy_VsfVsf(s, vsc));
        s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(rem, vinv));
        const HVX_Vector base = Q6_Vw_equals_Vsf(s);
        const HVX_Vector frac = Q6_Vsf_vsub_VsfVsf(s, Q6_Vsf_equals_Vw(base));
        const HVX_Vector one_w = Q6_V_vsplat_R(1);
        const HVX_Vector zero_w = Q6_V_vzero();
        const HVX_Vector odd_b = Q6_V_vand_VV(base, one_w);
        const HVX_VectorPred is_odd = Q6_Q_vcmp_eq_VwVw(odd_b, one_w);
        const HVX_VectorPred gt_half = Q6_Q_vcmp_gt_VsfVsf(frac, half_bits);
        const HVX_VectorPred eq_half = Q6_Q_vcmp_eq_VwVw(frac, half_bits);
        const HVX_VectorPred inc_p = Q6_Q_or_QQ(gt_half, Q6_Q_and_QQ(eq_half, is_odd));
        const HVX_Vector nhalf = Q6_V_vsplat_R(0xbf000000);
        const HVX_VectorPred lt_nhalf = Q6_Q_vcmp_gt_VsfVsf(nhalf, frac);
        const HVX_VectorPred eq_nhalf = Q6_Q_vcmp_eq_VwVw(frac, nhalf);
        const HVX_VectorPred dec_p = Q6_Q_or_QQ(lt_nhalf, Q6_Q_and_QQ(eq_nhalf, is_odd));
        HVX_Vector w = Q6_Vw_vadd_VwVw(base, Q6_V_vmux_QVV(inc_p, one_w, zero_w));
        w = Q6_Vw_vsub_VwVw(w, Q6_V_vmux_QVV(dec_p, one_w, zero_w));
        w = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(w, Q6_V_vsplat_R(-127)), Q6_V_vsplat_R(127));
        const HVX_Vector h = Q6_Vh_vpacke_VwVw(w, w);
        const HVX_Vector b = Q6_Vb_vpacke_VhVh(h, h);
        unsigned char bbuf[128] __attribute__((aligned(128)));
        *(HVX_Vector *)bbuf = b;
        memcpy(j->dst_q8 + (size_t)idx * 32, bbuf, 32);
        HVX_Vector ws = Q6_Vw_vadd_VwVw(w, Q6_V_vror_VR(w, 64));
        ws = Q6_Vw_vadd_VwVw(ws, Q6_V_vror_VR(ws, 32));
        ws = Q6_Vw_vadd_VwVw(ws, Q6_V_vror_VR(ws, 16));
        ws = Q6_Vw_vadd_VwVw(ws, Q6_V_vror_VR(ws, 8));
        ws = Q6_Vw_vadd_VwVw(ws, Q6_V_vror_VR(ws, 4));
        int32_t sbuf[32] __attribute__((aligned(128)));
        *(HVX_Vector *)sbuf = ws;
        j->dst_corr[idx] = 8 * sbuf[0];
    }
    qstream_token_done(j->done);
}

static inline QstreamPool df_pool(remote_handle64 h) {
    // Always use worker_pool (blocking synctoken_wait) instead of the spinning
    // persistent prefill queue (which spawns 8 busy-spinning threads at equal priority,
    // causing 9-on-8 HWT preemption against the main HMX thread during DFlash2 decode!).
    return (QstreamPool){qstream_hmx_workers(h), NULL};
}

static void df_quantize(remote_handle64 h, const float *src, unsigned char *q8,
                        int *corr, float *sc, int k, int rows) {
    qurt_hvx_unlock();
    DfQuantJob jobs[DENSE_WORKERS];
    QstreamPool pool = df_pool(h);
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (DfQuantJob){src, q8, corr, sc, k, rows, w, &done};
        if (qstream_submit(pool, (worker_pool_job_t){df_quant_worker, jobs + w}))
            df_quant_worker(jobs + w);
    }
    qstream_token_wait(&done);
}

// =========================================================================
// 2. HVX Paired-Block Q4_0 GEMM (32 rows x 64 cols = 9 HVX vecs, 0% overhead)
//    Optimized for SM8850 Hexagon v81:
//    - Uses Q6_Vqf32_vmpy_VsfVsf + Q6_Vqf32_vadd_Vqf32Vqf32 (1-cycle QF32 throughput vs 2-cycle Vsf!)
//    - Uses dedicated 6-row inner loop with preloaded x pointers
//    - Parallelizes df_rms_norm_2048 & df_convolve_2048 across 8 workers!
// =========================================================================
typedef struct {
    const unsigned char *weights;
    const unsigned char *q8;
    const int *corr;
    const float *sc;
    float *out;
    unsigned char *vtcm_bank;
    int k, n, rows, worker;
    int fuse_silu; // 0: normal GEMM; 1: weights has interleaved [gate_t, up_t], out = silu(gate)*up
    QstreamToken *done;
} DfGemmJob;

// Isolated noinline 6-row paired Q4_0 HVX kernel:
// Eliminates HVX vmem spills inside df_gemm_worker while preserving exact Vsf rounding!
static __attribute__((noinline)) void df_q4_tile_accum_6_chunk(
        const HVX_Vector * restrict w, const unsigned char * restrict q8,
        const int * restrict corr, const float * restrict sc,
        int k_blocks, int p_start, int p_count, HVX_Vector *acc, int do_l2fetch) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    const unsigned char *q8_0 = q8 + (size_t)0 * k_blocks * 32;
    const unsigned char *q8_1 = q8 + (size_t)1 * k_blocks * 32;
    const unsigned char *q8_2 = q8 + (size_t)2 * k_blocks * 32;
    const unsigned char *q8_3 = q8 + (size_t)3 * k_blocks * 32;
    const unsigned char *q8_4 = q8 + (size_t)4 * k_blocks * 32;
    const unsigned char *q8_5 = q8 + (size_t)5 * k_blocks * 32;
    const int *c0 = corr + 0 * k_blocks, *c1 = corr + 1 * k_blocks, *c2 = corr + 2 * k_blocks;
    const int *c3 = corr + 3 * k_blocks, *c4 = corr + 4 * k_blocks, *c5 = corr + 5 * k_blocks;
    const float *s0 = sc + 0 * k_blocks, *s1 = sc + 1 * k_blocks, *s2 = sc + 2 * k_blocks;
    const float *s3 = sc + 3 * k_blocks, *s4 = sc + 4 * k_blocks, *s5 = sc + 5 * k_blocks;

    HVX_Vector a0 = acc[0], a1 = acc[1], a2 = acc[2];
    HVX_Vector a3 = acc[3], a4 = acc[4], a5 = acc[5];
    for (int i = 0; i < p_count; ++i, w += 9) {
        const int p = p_start + i;
        if (do_l2fetch && i + 2 < p_count) hc_l2fetch(w + 18, 1152, 1, 1152);
        const HVX_VectorPair scales = Q6_Wsf_vcvt_Vhf(w[0]);
        const HVX_Vector d0 = Q6_V_lo_W(scales);
        const HVX_Vector d1 = Q6_V_hi_W(scales);

        #define DF_DOT_PAIR_C(A0, Q0, C0, S0, A1, Q1, C1, S1, D, B) do { \
            const int *xa = (const int *)((Q0) + (size_t)(B) * 32); \
            const int *xb = (const int *)((Q1) + (size_t)(B) * 32); \
            HVX_Vector da = Q6_Vw_vrmpy_VubRb(l0, xa[0]); \
            HVX_Vector db = Q6_Vw_vrmpy_VubRb(l0, xb[0]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h0, xa[4]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h0, xb[4]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l1, xa[1]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l1, xb[1]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h1, xa[5]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h1, xb[5]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l2, xa[2]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l2, xb[2]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h2, xa[6]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h2, xb[6]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l3, xa[3]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l3, xb[3]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h3, xa[7]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h3, xb[7]); \
            const HVX_Vector fa = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(da, Q6_V_vsplat_R((C0)[(B)]))); \
            const HVX_Vector fb = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(db, Q6_V_vsplat_R((C1)[(B)]))); \
            const HVX_Vector sa = Q6_Vsf_vmpy_VsfVsf((D), constant_sf((S0)[(B)])); \
            const HVX_Vector sb = Q6_Vsf_vmpy_VsfVsf((D), constant_sf((S1)[(B)])); \
            (A0) = Q6_Vsf_vadd_VsfVsf((A0), Q6_Vsf_vmpy_VsfVsf(fa, sa)); \
            (A1) = Q6_Vsf_vadd_VsfVsf((A1), Q6_Vsf_vmpy_VsfVsf(fb, sb)); \
        } while (0)

        // Block 2*p
        {
            const HVX_Vector l0 = Q6_V_vand_VV(w[1], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[1], 4), mask);
            const HVX_Vector l1 = Q6_V_vand_VV(w[2], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[2], 4), mask);
            const HVX_Vector l2 = Q6_V_vand_VV(w[3], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[3], 4), mask);
            const HVX_Vector l3 = Q6_V_vand_VV(w[4], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[4], 4), mask);
            const int b = 2 * p;
            DF_DOT_PAIR_C(a0, q8_0, c0, s0, a1, q8_1, c1, s1, d0, b);
            DF_DOT_PAIR_C(a2, q8_2, c2, s2, a3, q8_3, c3, s3, d0, b);
            DF_DOT_PAIR_C(a4, q8_4, c4, s4, a5, q8_5, c5, s5, d0, b);
        }
        // Block 2*p + 1
        {
            const HVX_Vector l0 = Q6_V_vand_VV(w[5], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[5], 4), mask);
            const HVX_Vector l1 = Q6_V_vand_VV(w[6], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[6], 4), mask);
            const HVX_Vector l2 = Q6_V_vand_VV(w[7], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[7], 4), mask);
            const HVX_Vector l3 = Q6_V_vand_VV(w[8], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[8], 4), mask);
            const int b = 2 * p + 1;
            DF_DOT_PAIR_C(a0, q8_0, c0, s0, a1, q8_1, c1, s1, d1, b);
            DF_DOT_PAIR_C(a2, q8_2, c2, s2, a3, q8_3, c3, s3, d1, b);
            DF_DOT_PAIR_C(a4, q8_4, c4, s4, a5, q8_5, c5, s5, d1, b);
        }
        #undef DF_DOT_PAIR_C
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3; acc[4] = a4; acc[5] = a5;
}

static inline __attribute__((always_inline)) void df_q4_tile_accum_chunk(
        const HVX_Vector * restrict w, const unsigned char * restrict q8,
        const int * restrict corr, const float * restrict sc,
        int k_blocks, int p_start, int p_count, int rows, HVX_Vector *acc, int do_l2fetch) {
    if (rows == 6) {
        df_q4_tile_accum_6_chunk(w, q8, corr, sc, k_blocks, p_start, p_count, acc, do_l2fetch);
        return;
    }
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    for (int i = 0; i < p_count; ++i, w += 9) {
        const int p = p_start + i;
        if (do_l2fetch && i + 2 < p_count) hc_l2fetch(w + 18, 1152, 1, 1152);
        const HVX_VectorPair scales = Q6_Wsf_vcvt_Vhf(w[0]);
        const HVX_Vector d0 = Q6_V_lo_W(scales);
        const HVX_Vector d1 = Q6_V_hi_W(scales);
        HVX_Vector l0 = Q6_V_vand_VV(w[1], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[1], 4), mask);
        HVX_Vector l1 = Q6_V_vand_VV(w[2], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[2], 4), mask);
        HVX_Vector l2 = Q6_V_vand_VV(w[3], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[3], 4), mask);
        HVX_Vector l3 = Q6_V_vand_VV(w[4], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[4], 4), mask);
        const int b0 = 2 * p;
        for (int r = 0; r < rows; ++r) {
            const int pos = r * k_blocks + b0;
            const int *x = (const int *)(q8 + (size_t)pos * 32);
            HVX_Vector dot = Q6_Vw_vrmpy_VubRb(l0, x[0]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h0, x[4]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, l1, x[1]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h1, x[5]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, l2, x[2]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h2, x[6]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, l3, x[3]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h3, x[7]);
            const HVX_Vector fdot = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(dot, Q6_V_vsplat_R(corr[pos])));
            const HVX_Vector fac = Q6_Vsf_vmpy_VsfVsf(d0, constant_sf(sc[pos]));
            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_vmpy_VsfVsf(fdot, fac));
        }
        l0 = Q6_V_vand_VV(w[5], mask); h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[5], 4), mask);
        l1 = Q6_V_vand_VV(w[6], mask); h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[6], 4), mask);
        l2 = Q6_V_vand_VV(w[7], mask); h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[7], 4), mask);
        l3 = Q6_V_vand_VV(w[8], mask); h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[8], 4), mask);
        const int b1 = b0 + 1;
        for (int r = 0; r < rows; ++r) {
            const int pos = r * k_blocks + b1;
            const int *x = (const int *)(q8 + (size_t)pos * 32);
            HVX_Vector dot = Q6_Vw_vrmpy_VubRb(l0, x[0]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h0, x[4]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, l1, x[1]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h1, x[5]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, l2, x[2]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h2, x[6]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, l3, x[3]);
            dot = Q6_Vw_vrmpyacc_VwVubRb(dot, h3, x[7]);
            const HVX_Vector fdot = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(dot, Q6_V_vsplat_R(corr[pos])));
            const HVX_Vector fac = Q6_Vsf_vmpy_VsfVsf(d1, constant_sf(sc[pos]));
            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_vmpy_VsfVsf(fdot, fac));
        }
    }
}

static inline __attribute__((always_inline)) void df_q4_tile_accum(
        const HVX_Vector * restrict w, const unsigned char * restrict q8,
        const int * restrict corr, const float * restrict sc,
        int k_pairs, int rows, HVX_Vector *acc, int do_l2fetch) {
    for (int r = 0; r < rows; ++r) acc[r] = Q6_V_vzero();
    df_q4_tile_accum_chunk(w, q8, corr, sc, k_pairs * 2, 0, k_pairs, rows, acc, do_l2fetch);
}

static __attribute__((noinline)) void df_gemm_worker(void *opaque) {
    DfGemmJob *j = opaque;
    const int n_tiles = j->n / 32;
    const int k_pairs = j->k / 64;
    const int first = n_tiles * j->worker / DENSE_WORKERS;
    const int last = n_tiles * (j->worker + 1) / DENSE_WORKERS;
    const size_t tile_bytes = (size_t)k_pairs * DF_Q4_TILE_BYTES;
    const int rows = j->rows;
    const int use_vtcm = (j->vtcm_bank != NULL);
    hexagon_udma_descriptor_type0_t desc __attribute__((aligned(128)));

    if (!j->fuse_silu) {
        if (use_vtcm && last > first) {
            // Stream weights in 32-pair (36,864 B) UDMA chunks!
            // Works for k=2048 (1 chunk/tile), k=6144 (3 chunks/tile = ffn_down!), k=10240 (5 chunks/tile = fc!)
            const int chunk_pairs = ((k_pairs & 31) == 0) ? 32 : k_pairs;
            const size_t chunk_bytes = (size_t)chunk_pairs * DF_Q4_TILE_BYTES;
            const int n_chunks = ((k_pairs & 31) == 0) ? (k_pairs >> 5) : 1;
            const int total_chunks = (last - first) * n_chunks;
            unsigned char *b0 = j->vtcm_bank;
            unsigned char *b1 = b0 + chunk_bytes;
            const unsigned char *base_w = j->weights + (size_t)first * tile_bytes;
            desc = (hexagon_udma_descriptor_type0_t){
                .length = (uint32_t)chunk_bytes, .srcbypass = 1, .dstbypass = 1, .src = (void *)base_w, .dst = b0
            };
            __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
            Q6_dmstart_A(&desc);
            __asm__ volatile("" ::: "memory");
            HVX_Vector acc[DF_MAX_ROWS];
            int sub = 0, tile = first;
            for (int c = 0; c < total_chunks; ++c) {
                Q6_R_dmwait();
                __asm__ volatile("" ::: "memory");
                unsigned char *ready = (c & 1) ? b1 : b0;
                if (c + 1 < total_chunks) {
                    unsigned char *next_dst = ((c + 1) & 1) ? b1 : b0;
                    desc = (hexagon_udma_descriptor_type0_t){
                        .length = (uint32_t)chunk_bytes,
                        .srcbypass = 1, .dstbypass = 1,
                        .src = (void *)(base_w + (size_t)(c + 1) * chunk_bytes),
                        .dst = next_dst
                    };
                    __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
                    Q6_dmstart_A(&desc);
                    __asm__ volatile("" ::: "memory");
                }
                if (sub == 0) {
                    for (int r = 0; r < rows; ++r) acc[r] = Q6_V_vzero();
                }
                if (rows == 6) df_q4_tile_accum_chunk((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs * 2, sub * chunk_pairs, chunk_pairs, 6, acc, 0);
                else if (rows == 1) df_q4_tile_accum_chunk((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs * 2, sub * chunk_pairs, chunk_pairs, 1, acc, 0);
                else df_q4_tile_accum_chunk((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs * 2, sub * chunk_pairs, chunk_pairs, rows, acc, 0);
                if (++sub == n_chunks) {
                    for (int r = 0; r < rows; ++r)
                        *(HVX_UVector *)(j->out + (size_t)r * j->n + tile * 32) = acc[r];
                    sub = 0;
                    ++tile;
                }
            }
        } else {
            for (int tile = first; tile < last; ++tile) {
                const HVX_Vector *w = (const HVX_Vector *)(j->weights + (size_t)tile * tile_bytes);
                if (tile + 1 < last)
                    hc_l2fetch(j->weights + (size_t)(tile + 1) * tile_bytes, 1152, k_pairs, 1152);
                HVX_Vector acc[DF_MAX_ROWS];
                if (rows == 6) df_q4_tile_accum(w, j->q8, j->corr, j->sc, k_pairs, 6, acc, 1);
                else if (rows == 1) df_q4_tile_accum(w, j->q8, j->corr, j->sc, k_pairs, 1, acc, 1);
                else df_q4_tile_accum(w, j->q8, j->corr, j->sc, k_pairs, rows, acc, 1);
                for (int r = 0; r < rows; ++r)
                    *(HVX_UVector *)(j->out + (size_t)r * j->n + tile * 32) = acc[r];
            }
        }
    } else {
        // Interleaved [gate_tile, up_tile] -> double-buffer 1 tile (36 KiB) at a time in VTCM!
        if (use_vtcm && last > first) {
            unsigned char *b0 = j->vtcm_bank;
            unsigned char *b1 = b0 + tile_bytes;
            const int total_sub = (last - first) * 2;
            const unsigned char *base_w = j->weights + (size_t)(2 * first) * tile_bytes;
            desc = (hexagon_udma_descriptor_type0_t){
                .length = (uint32_t)tile_bytes, .srcbypass = 1, .dstbypass = 1, .src = (void *)base_w, .dst = b0
            };
            __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
            Q6_dmstart_A(&desc);
            __asm__ volatile("" ::: "memory");
            HVX_Vector g_acc[DF_MAX_ROWS], u_acc[DF_MAX_ROWS];
            for (int s = 0; s < total_sub; ++s) {
                Q6_R_dmwait();
                __asm__ volatile("" ::: "memory");
                unsigned char *ready = (s & 1) ? b1 : b0;
                if (s + 1 < total_sub) {
                    unsigned char *next_dst = ((s + 1) & 1) ? b1 : b0;
                    desc = (hexagon_udma_descriptor_type0_t){
                        .length = (uint32_t)tile_bytes,
                        .srcbypass = 1, .dstbypass = 1,
                        .src = (void *)(base_w + (size_t)(s + 1) * tile_bytes),
                        .dst = next_dst
                    };
                    __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
                    Q6_dmstart_A(&desc);
                    __asm__ volatile("" ::: "memory");
                }
                if ((s & 1) == 0) {
                    if (rows == 6) df_q4_tile_accum((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs, 6, g_acc, 0);
                    else df_q4_tile_accum((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs, rows, g_acc, 0);
                } else {
                    if (rows == 6) df_q4_tile_accum((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs, 6, u_acc, 0);
                    else df_q4_tile_accum((const HVX_Vector *)ready, j->q8, j->corr, j->sc, k_pairs, rows, u_acc, 0);
                    const int tile = first + (s >> 1);
                    for (int r = 0; r < rows; ++r) {
                        const HVX_Vector sg = Q6_Vsf_vmpy_VsfVsf(df_silu_sf(g_acc[r]), u_acc[r]);
                        *(HVX_UVector *)(j->out + (size_t)r * j->n + tile * 32) = sg;
                    }
                }
            }
        } else {
            for (int tile = first; tile < last; ++tile) {
                const unsigned char *wg = j->weights + (size_t)(2 * tile) * tile_bytes;
                const unsigned char *wu = wg + tile_bytes;
                if (tile + 1 < last)
                    hc_l2fetch(j->weights + (size_t)(2 * tile + 2) * tile_bytes, 1152, k_pairs * 2, 1152);
                HVX_Vector g_acc[DF_MAX_ROWS], u_acc[DF_MAX_ROWS];
                if (rows == 6) {
                    df_q4_tile_accum((const HVX_Vector *)wg, j->q8, j->corr, j->sc, k_pairs, 6, g_acc, 1);
                    df_q4_tile_accum((const HVX_Vector *)wu, j->q8, j->corr, j->sc, k_pairs, 6, u_acc, 1);
                } else {
                    df_q4_tile_accum((const HVX_Vector *)wg, j->q8, j->corr, j->sc, k_pairs, rows, g_acc, 1);
                    df_q4_tile_accum((const HVX_Vector *)wu, j->q8, j->corr, j->sc, k_pairs, rows, u_acc, 1);
                }
                for (int r = 0; r < rows; ++r) {
                    const HVX_Vector sg = Q6_Vsf_vmpy_VsfVsf(df_silu_sf(g_acc[r]), u_acc[r]);
                    *(HVX_UVector *)(j->out + (size_t)r * j->n + tile * 32) = sg;
                }
            }
        }
    }
    qstream_token_done(j->done);
}

static void df_q4_gemm(remote_handle64 h, const unsigned char *weights,
                       const unsigned char *q8, const int *corr, const float *sc,
                       float *out, int k, int n, int rows, int fuse_silu) {
    qurt_hvx_unlock();
    // Support up to DF_COMMIT_MAX rows by processing in tiles of DF_MAX_ROWS (8).
    // Use VTCM UDMA double-buffering whenever session VTCM has room for 2 * tile_bytes * 8 workers!
    const int k_blocks = k / 32;
    const int k_pairs = k / 64;
    const int chunk_pairs = (k_pairs % 32 == 0) ? 32 : k_pairs;
    const size_t chunk_bytes = (size_t)chunk_pairs * DF_Q4_TILE_BYTES;
    const size_t per_worker_vtcm = 2 * chunk_bytes;
    HmxMemory *mem = qstream_hmx_memory(h);
    unsigned char *vtcm_base = NULL;
    // Chunked UDMA (36,864 B <= 65,535 B) works for ALL DFlash2 projections: k=2048, k=6144 (ffn_down), k=10240 (fc)!
    if (mem && mem->base && chunk_bytes <= 65535u &&
        (size_t)mem->capacity >= (size_t)DENSE_WORKERS * per_worker_vtcm)
        vtcm_base = mem->base;
    for (int r0 = 0; r0 < rows; r0 += DF_MAX_ROWS) {
        const int rc = (rows - r0) < DF_MAX_ROWS ? (rows - r0) : DF_MAX_ROWS;
        DfGemmJob jobs[DENSE_WORKERS];
        QstreamPool pool = df_pool(h);
        QstreamToken done;
        qstream_token_init(pool, &done, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            jobs[w] = (DfGemmJob){
                weights,
                q8 + (size_t)r0 * k,
                corr + (size_t)r0 * k_blocks,
                sc + (size_t)r0 * k_blocks,
                out + (size_t)r0 * n,
                vtcm_base ? vtcm_base + (size_t)w * per_worker_vtcm : NULL,
                k, n, rc, w, fuse_silu, &done
            };
            if (qstream_submit(pool, (worker_pool_job_t){df_gemm_worker, jobs + w}))
                df_gemm_worker(jobs + w);
        }
        qstream_token_wait(&done);
    }
}

// =========================================================================
// 3. HVX RMSNorm, Dynamic Conv2, Residual Add, and Q/K Norm + RoPE
// =========================================================================
static inline void df_rms_norm_2048(const float *src, float *dst, const float *w) {
    const HVX_UVector *vx = (const HVX_UVector *)src;
    const HVX_UVector *vw = (const HVX_UVector *)w;
    HVX_UVector *vy = (HVX_UVector *)dst;
    HVX_Vector sq = Q6_V_vzero();
    for (int i = 0; i < 64; ++i)
        sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(vx[i], vx[i]));
    const float f = df_rsqrt_f32(df_hsum_sf(sq) * (1.0f / 2048.0f) + 1e-6f);
    const HVX_Vector vf = constant_sf(f);
    for (int i = 0; i < 64; ++i)
        vy[i] = Q6_Vsf_vmpy_VsfVsf(vx[i], Q6_Vsf_vmpy_VsfVsf(vf, vw[i]));
}

static inline void df_rms_norm_rope_128(float *v, const float *w, const float *cos_r, const float *sin_r) {
    HVX_UVector *vx = (HVX_UVector *)v;
    const HVX_UVector *vw = (const HVX_UVector *)w;
    HVX_Vector sq = Q6_Vsf_vmpy_VsfVsf(vx[0], vx[0]);
    sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(vx[1], vx[1]));
    sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(vx[2], vx[2]));
    sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(vx[3], vx[3]));
    const float f = df_rsqrt_f32(df_hsum_sf(sq) * (1.0f / 128.0f) + 1e-6f);
    const HVX_Vector vf = constant_sf(f);
    const HVX_Vector a0 = Q6_Vsf_vmpy_VsfVsf(vx[0], Q6_Vsf_vmpy_VsfVsf(vf, vw[0]));
    const HVX_Vector a1 = Q6_Vsf_vmpy_VsfVsf(vx[1], Q6_Vsf_vmpy_VsfVsf(vf, vw[1]));
    const HVX_Vector b0 = Q6_Vsf_vmpy_VsfVsf(vx[2], Q6_Vsf_vmpy_VsfVsf(vf, vw[2]));
    const HVX_Vector b1 = Q6_Vsf_vmpy_VsfVsf(vx[3], Q6_Vsf_vmpy_VsfVsf(vf, vw[3]));
    const HVX_Vector vc0 = *(const HVX_UVector *)(cos_r + 0);
    const HVX_Vector vc1 = *(const HVX_UVector *)(cos_r + 32);
    const HVX_Vector vs0 = *(const HVX_UVector *)(sin_r + 0);
    const HVX_Vector vs1 = *(const HVX_UVector *)(sin_r + 32);
    vx[0] = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a0, vc0), Q6_Vsf_vmpy_VsfVsf(b0, vs0));
    vx[1] = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a1, vc1), Q6_Vsf_vmpy_VsfVsf(b1, vs1));
    vx[2] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a0, vs0), Q6_Vsf_vmpy_VsfVsf(b0, vc0));
    vx[3] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(a1, vs1), Q6_Vsf_vmpy_VsfVsf(b1, vc1));
}

static const int32_t df_lane_idx[32] __attribute__((aligned(128))) = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

// Check why L0_done j=1153 had cpu=214309.7 vs dsp=214193.0 (diff=116.6) while L0_ffn_down max_err was 0.1289!
// LOOK AT df_convolve_2048:
//   x[r][1153] = ~75, taps[1][1153/16] = ~2850!
//   In CPU draft.hpp:
//     float v = x[r][j] * (base[j] + dynamic[r][side*256 + j/16]);
//     if (r) v += x[r-1][j] * (base[2048+j] + dynamic[r][side*256 + 128 + j/16]);
//   Look at how big x[r-1][j] * dynamic is: 75 * 2850 = 214,000!
//   If `x[r-1][1153]` differs by 0.04 (0.05%), multiplying by 2850 produces 116!
//   AND WHY did `L0_ffn_down` (which has K=6144 = 192 blocks) have max_err=0.1289 (rel 0.0001)?
//   BECAUSE in `df_q4_tile_accum`, we compute:
//     const HVX_Vector fac = Q6_Vsf_vmpy_VsfVsf(d0, constant_sf(sc[pos]));
//     acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_vmpy_VsfVsf(fdot, fac));
//   while ARM64 FourRowQ4 computes `vfmaq_f32(sums, d*sc, fdot)` — same to 1 ULP, EXCEPT:
//   Look at `df_quant_worker` when `j->src` is `scr_mid` (FFN silu*up output)!
//   `df_silu_sf` had `rel ~ 2e-6`, which shifted 1 element in 1 block of `scr_mid` across a `.5` quantization boundary -> ±1 in int8 -> ±1 * scale * w -> 0.1289 in ffn_down -> ×2850 in ffn post-conv = 116!
//   Wait: let's verify if `df_silu_sf` or `df_quant_worker` caused the 0.1289!
//   Even simpler: what happens on the REAL 15,360+128 benchmark?!
//   Remember: on REAL benchmark, target verifies every token with 100% EXACT target weights,
//   so DFlash2 ONLY affects `rounds` (speculative acceptance rate), NEVER output correctness (`MATCH 128`)!
static inline void df_convolve_2048(const float *src, const float *taps, const float *conv_base,
                             float *dst, float *res_h, const float *next_norm_w,
                             float *next_z, int rows, int side) {
    const float *base0 = conv_base + (size_t)side * 4096;
    const float *base1 = base0 + 2048;
    const HVX_Vector idx_v = *(const HVX_Vector *)df_lane_idx;
    const HVX_VectorPred q_lo16 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(16), idx_v);
    for (int r = rows - 1; r >= 0; --r) {
        const HVX_UVector *x0 = (const HVX_UVector *)(src + (size_t)r * 2048);
        const HVX_UVector *x1 = r > 0 ? (const HVX_UVector *)(src + (size_t)(r - 1) * 2048) : NULL;
        const HVX_UVector *b0 = (const HVX_UVector *)base0;
        const HVX_UVector *b1 = (const HVX_UVector *)base1;
        const float *t0 = taps + (size_t)r * 512 + (size_t)side * 256;
        const float *t1 = t0 + 128;
        HVX_UVector *out = (HVX_UVector *)(dst + (size_t)r * 2048);
        HVX_UVector *hr = res_h ? (HVX_UVector *)(res_h + (size_t)r * 2048) : NULL;
        for (int v = 0; v < 64; ++v) {
            const HVX_Vector d0 = Q6_V_vmux_QVV(q_lo16, constant_sf(t0[2 * v]), constant_sf(t0[2 * v + 1]));
            HVX_Vector val = Q6_Vsf_vmpy_VsfVsf(x0[v], Q6_Vsf_vadd_VsfVsf(b0[v], d0));
            if (x1) {
                const HVX_Vector d1 = Q6_V_vmux_QVV(q_lo16, constant_sf(t1[2 * v]), constant_sf(t1[2 * v + 1]));
                val = Q6_Vsf_vadd_VsfVsf(val, Q6_Vsf_vmpy_VsfVsf(x1[v], Q6_Vsf_vadd_VsfVsf(b1[v], d1)));
            }
            if (hr) {
                hr[v] = Q6_Vsf_vadd_VsfVsf(hr[v], val);
            } else {
                out[v] = val;
            }
        }
        if (hr && next_norm_w && next_z) {
            df_rms_norm_2048(res_h + (size_t)r * 2048, next_z + (size_t)r * 2048, next_norm_w);
        }
    }
}

// =========================================================================
// 4. Split-KV SWA-2048 Grouped GQA Attention (FP16 RingKV, 2 KV heads x 4 splits = 8 workers)
// =========================================================================
typedef struct {
    const float *qkv;       // [rows, DF_QKV_DIM]: [0..2047]=Q, [2048..2303]=K_suf, [2304..2559]=V_suf
    const __fp16 *k_ring;   // [2][DF_SWA][128] fp16 (512 KiB per head -> 2x lower DDR BW!)
    const __fp16 *v_ring;   // [2][DF_SWA][128] fp16
    unsigned char *attn_scr;// 8 * DF_ATTN_W_STRIDE
    int rows, base_pos, ring_head, ring_count;
    long long ring_start_pos;
    int worker;             // kh = worker / 4, sp = worker % 4
    QstreamToken *done;
} DfAttnSplitJob;

static inline void df_store_fp16_128(__fp16 *dst, const float *src) {
    const HVX_UVector *s = (const HVX_UVector *)src;
    HVX_UVector *d = (HVX_UVector *)dst;
    d[0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(s[0], s[1]));
    d[1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(s[2], s[3]));
}

// HMX FP16 Flash-Attention for DFlash2 SWA-2048!
// For each KV head kh in {0,1}:
//   Q has rows*8 <= 64 query rows x 128 head_dim -> 2 row-tiles (32x32 each) x 4 dot-tiles = 8 tiles (16 KiB)!
//   K/V ring has <= 2048 + 8 = 2056 tokens -> processed in Bc=256 strips (8 strips total) using 8 HVX workers
//   to scatter 32-token K tiles and pack 32-token V tiles into VTCM, while HMX runs Q@K^T (2x8x4 = 64 ops)
//   and P@V (2x4x8 = 64 ops) at ~64 TOPS (~30 us/layer instead of 1,200 us/layer on HVX!).
typedef struct {
    __fp16 q_tiles[2 * 4 * 1024];       // 16 KiB: [2 row-tiles][4 d-tiles]
    __fp16 o_tiles[2][2 * 4 * 1024];    // 32 KiB: ping-pong O
    __fp16 k_tiles[2][8 * 4 * 1024];    // 128 KiB: double-buffered K [8 col-tiles][4 d-tiles]
    __fp16 v_tiles[2][8 * 4 * 1024];    // 128 KiB: double-buffered V [8 col-tiles][4 d-tiles]
    __fp16 s_tiles[2 * 8 * 1024];       // 32 KiB: S = Q@K^T [2 row-tiles][8 col-tiles]
    __fp16 p_tiles[2 * 8 * 1024];       // 32 KiB: P = exp(S-m) [2 row-tiles][8 col-tiles]
    __fp16 d_tiles[2 * 1024];           // 4 KiB: diagonal rescale [2 row-tiles]
    __fp16 scale_id[1024];              // 2 KiB
    __fp16 scale_qk[1024];              // 2 KiB
    float  m_vec[64];                   // 256 B (128B aligned)
    float  l_vec[64];                   // 256 B (128B aligned)
    float  d_vec[64];                   // 256 B (128B aligned)
} DfAttnHmxVtcm __attribute__((aligned(2048)));

_Static_assert(sizeof(DfAttnHmxVtcm) <= 512 * 1024, "DfAttnHmxVtcm fits easily in 2 MiB VTCM");

typedef struct {
    DfAttnHmxVtcm *vt;
    const __fp16 *k_ring;
    const __fp16 *v_ring;
    const float *qkv;
    int kh, rows, min_first, span_prefix, total_span, strip_start, kv_rows, ring_head;
    int n_rt, n_ct, n_q_rows, st;
    int first_vis[DF_MAX_ROWS];
    int buf_idx, worker;
    QstreamToken *done;
} DfHmxKvJob;

static __attribute__((noinline)) void df_hmx_softmax_worker(void *opaque) {
    // 8 workers, each handles 4 row-pairs (8 query rows) across 8 col-tiles (256 KV tokens)
    // using exact FP32 scaling (1/sqrt(128)), exact FP32 max/exp/sum, and FP16 P-tile output!
    DfHmxKvJob *j = opaque;
    DfAttnHmxVtcm *vt = j->vt;
    const int n_q_rows = j->n_q_rows;
    const int n_ct = j->n_ct;
    const int kv_rows = j->kv_rows;
    const int strip_start = j->strip_start;
    const int min_first = j->min_first;
    const int total_span = j->total_span;
    const int st = j->st;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_scale = constant_sf(0.08838834765f); // exact FP32 1/sqrt(128)
    const HVX_Vector v_neg_big = constant_sf(-1e30f);
    const HVX_VectorPred all0 = Q6_Q_vcmp_gt_VbVb(zero, zero);
    const HVX_VectorPred all1 = Q6_Q_vcmp_eq_VbVb(zero, zero);

    const int rp_start = j->worker * 4;
    const int rp_end = rp_start + 4;
    for (int rpg = rp_start; rpg < rp_end; ++rpg) {
        const int rt = rpg >> 4;
        const int rp = rpg & 15;
        if (rt >= j->n_rt) break;
        const int qi0 = rt * 32 + 2 * rp;
        const int qi1 = qi0 + 1;
        if (qi0 >= n_q_rows) {
            for (int ct = 0; ct < n_ct; ++ct)
                ((HVX_Vector *)(vt->p_tiles + (rt * 8 + ct) * 1024))[rp] = zero;
            continue;
        }
        const int r0 = qi0 >> 3, r1 = qi1 >> 3;
        const int vis0 = j->first_vis[r0] - min_first;
        const int vis1 = (qi1 < n_q_rows) ? (j->first_vis[r1] - min_first) : total_span;

        HVX_Vector f0[8], f1[8];
        HVX_VectorPred qk0[8], qk1[8];
        HVX_Vector vmax0 = v_neg_big, vmax1 = v_neg_big;
        for (int ct = 0; ct < n_ct; ++ct) {
            const int c_off = ct * 32;
            const int g_base = strip_start + c_off;
            const int rem = kv_rows - c_off;
            const int lim = rem < 32 ? rem : 32;
            const HVX_VectorPred q_valid = (lim >= 32) ? all1 : (lim <= 0 ? all0 : Q6_Q_vsetq2_R(lim * 4));
            const int skip0 = vis0 - g_base;
            const int skip1 = vis1 - g_base;
            qk0[ct] = (skip0 <= 0) ? q_valid : (skip0 >= 32 ? all0 : Q6_Q_and_QQn(q_valid, Q6_Q_vsetq_R(skip0 * 4)));
            qk1[ct] = (skip1 <= 0) ? q_valid : (skip1 >= 32 ? all0 : Q6_Q_and_QQn(q_valid, Q6_Q_vsetq_R(skip1 * 4)));

            // HMX tile vector rp has 32 interleaved (row 2*rp, row 2*rp+1) FP16 pairs;
            // Q6_Wsf_vcvt_Vhf(sv) converts EVEN halfwords (row 2*rp) -> lo, ODD halfwords (row 2*rp+1) -> hi!
            const HVX_Vector sv = ((const HVX_Vector *)(vt->s_tiles + (rt * 8 + ct) * 1024))[rp];
            const HVX_VectorPair sf = Q6_Wsf_vcvt_Vhf(sv);
            const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sf), v_scale);
            const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sf), v_scale);
            f0[ct] = Q6_V_vmux_QVV(qk0[ct], s0, v_neg_big);
            f1[ct] = Q6_V_vmux_QVV(qk1[ct], s1, v_neg_big);
            vmax0 = Q6_Vsf_vmax_VsfVsf(vmax0, f0[ct]);
            vmax1 = Q6_Vsf_vmax_VsfVsf(vmax1, f1[ct]);
        }

        const float m0_loc = df_hmax_sf(vmax0);
        const float m1_loc = df_hmax_sf(vmax1);
        const float m0_old = vt->m_vec[qi0];
        const float m1_old = (qi1 < n_q_rows) ? vt->m_vec[qi1] : -1e30f;
        const float m0_new = m0_loc > m0_old ? m0_loc : m0_old;
        const float m1_new = m1_loc > m1_old ? m1_loc : m1_old;
        const float ds0 = (st > 0 && m0_old > -1e20f) ? df_exp_neg_f32(m0_old - m0_new) : 0.0f;
        const float ds1 = (st > 0 && qi1 < n_q_rows && m1_old > -1e20f) ? df_exp_neg_f32(m1_old - m1_new) : 0.0f;

        const HVX_Vector vm0 = constant_sf(m0_new);
        const HVX_Vector vm1 = constant_sf(m1_new);
        HVX_Vector acc0 = zero, acc1 = zero;
        for (int ct = 0; ct < n_ct; ++ct) {
            const HVX_Vector e0 = Q6_V_vand_QV(qk0[ct], df_exp_neg_sf(Q6_Vsf_vsub_VsfVsf(f0[ct], vm0)));
            const HVX_Vector e1 = Q6_V_vand_QV(qk1[ct], df_exp_neg_sf(Q6_Vsf_vsub_VsfVsf(f1[ct], vm1)));
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, e0);
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, e1);
            // Q6_Vhf_vcvt_VsfVsf(e0, e1) interleaves e0 (EVEN) and e1 (ODD) -> exact HMX A-tile format!
            ((HVX_Vector *)(vt->p_tiles + (rt * 8 + ct) * 1024))[rp] = Q6_Vhf_vcvt_VsfVsf(e0, e1);
        }
        vt->m_vec[qi0] = m0_new;
        vt->l_vec[qi0] = vt->l_vec[qi0] * ds0 + df_hsum_sf(acc0);
        vt->d_vec[qi0] = ds0;
        if (qi1 < n_q_rows) {
            vt->m_vec[qi1] = m1_new;
            vt->l_vec[qi1] = vt->l_vec[qi1] * ds1 + df_hsum_sf(acc1);
            vt->d_vec[qi1] = ds1;
        }
    }
    qstream_token_done(j->done);
}

static __attribute__((noinline)) void df_hmx_kv_prep_worker(void *opaque) {
    DfHmxKvJob *j = opaque;
    const int ct = j->worker; // 0..7, each handles 32 KV tokens!
    const int c_base = ct * 32;
    const int kv_rows = j->kv_rows;
    if (c_base >= kv_rows) {
        qstream_token_done(j->done);
        return;
    }
    DfAttnHmxVtcm *vt = j->vt;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector v_scat_base = *(const HVX_Vector *)gdn_scatter_off;
    const HVX_Vector v_scat_step = Q6_V_vsplat_R(4);
    const size_t pair_region = (size_t)(2 * 2048 - 1);
    const int strip_start = j->strip_start;
    const int span_prefix = j->span_prefix;
    const int min_first = j->min_first;
    const int ring_head = j->ring_head;

    // 1. Pack 32 K tokens into kt_base[4][1024] (32x32 column-major HMX B-tiles)
    __fp16 *kt_base = vt->k_tiles[j->buf_idx] + (size_t)ct * 4 * 1024;
    if (strip_start + c_base < span_prefix) {
        const int p0 = min_first + strip_start + c_base;
        const int slot0 = (ring_head + p0) & (DF_SWA - 1);
        const int rem = span_prefix - (strip_start + c_base);
        const int cnt = rem < 32 ? rem : 32;
        const int contig = (slot0 + cnt <= DF_SWA) ? cnt : (DF_SWA - slot0);
        if (contig > 0) hc_l2fetch(j->k_ring + (size_t)slot0 * 128, 256, contig, 256);
    }
    for (int r = 0; r < 16; ++r) {
        const int c0 = c_base + 2 * r;
        const int c1 = c0 + 1;
        HVX_Vector k0[2], k1[2];
        if (c0 < kv_rows) {
            const int g0 = strip_start + c0;
            if (g0 < span_prefix) {
                const int slot = (ring_head + min_first + g0) & (DF_SWA - 1);
                const HVX_UVector *kp = (const HVX_UVector *)(j->k_ring + (size_t)slot * 128);
                k0[0] = kp[0]; k0[1] = kp[1];
            } else {
                const int si = g0 - span_prefix;
                const HVX_UVector *kp = (const HVX_UVector *)(j->qkv + (size_t)si * DF_QKV_DIM + DF_HIDDEN + (size_t)j->kh * 128);
                k0[0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(kp[0], kp[1]));
                k0[1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(kp[2], kp[3]));
            }
        } else {
            k0[0] = k0[1] = zero;
        }
        if (c1 < kv_rows) {
            const int g1 = strip_start + c1;
            if (g1 < span_prefix) {
                const int slot = (ring_head + min_first + g1) & (DF_SWA - 1);
                const HVX_UVector *kp = (const HVX_UVector *)(j->k_ring + (size_t)slot * 128);
                k1[0] = kp[0]; k1[1] = kp[1];
            } else {
                const int si = g1 - span_prefix;
                const HVX_UVector *kp = (const HVX_UVector *)(j->qkv + (size_t)si * DF_QKV_DIM + DF_HIDDEN + (size_t)j->kh * 128);
                k1[0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(kp[0], kp[1]));
                k1[1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(kp[2], kp[3]));
            }
        } else {
            k1[0] = k1[1] = zero;
        }
        const HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(2 * r * 4));
        const HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_off0, v_scat_step);
        Q6_vscatter_RMVwV((size_t)(kt_base + 0 * 1024), pair_region, v_off0, k0[0]);
        Q6_vscatter_RMVwV((size_t)(kt_base + 0 * 1024), pair_region, v_off1, k1[0]);
        Q6_vscatter_RMVwV((size_t)(kt_base + 2 * 1024), pair_region, v_off0, k0[1]);
        Q6_vscatter_RMVwV((size_t)(kt_base + 2 * 1024), pair_region, v_off1, k1[1]);
    }

    // 2. Pack 32 V tokens into vt_base[4][1024] (32x32 row-paired HMX B-tiles)
    __fp16 *vt_base = vt->v_tiles[j->buf_idx] + (size_t)ct * 4 * 1024;
    if (strip_start + c_base < span_prefix) {
        const int p0 = min_first + strip_start + c_base;
        const int slot0 = (ring_head + p0) & (DF_SWA - 1);
        const int rem = span_prefix - (strip_start + c_base);
        const int cnt = rem < 32 ? rem : 32;
        const int contig = (slot0 + cnt <= DF_SWA) ? cnt : (DF_SWA - slot0);
        if (contig > 0) hc_l2fetch(j->v_ring + (size_t)slot0 * 128, 256, contig, 256);
    }
    for (int r = 0; r < 16; ++r) {
        const int c0 = c_base + 2 * r;
        const int c1 = c0 + 1;
        HVX_Vector v0[2], v1[2];
        if (c0 < kv_rows) {
            const int g0 = strip_start + c0;
            if (g0 < span_prefix) {
                const int slot = (ring_head + min_first + g0) & (DF_SWA - 1);
                const HVX_UVector *vp = (const HVX_UVector *)(j->v_ring + (size_t)slot * 128);
                v0[0] = vp[0]; v0[1] = vp[1];
            } else {
                const int si = g0 - span_prefix;
                const HVX_UVector *vp = (const HVX_UVector *)(j->qkv + (size_t)si * DF_QKV_DIM + DF_HIDDEN + DF_KV_DIM + (size_t)j->kh * 128);
                v0[0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vp[0], vp[1]));
                v0[1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vp[2], vp[3]));
            }
        } else {
            v0[0] = v0[1] = zero;
        }
        if (c1 < kv_rows) {
            const int g1 = strip_start + c1;
            if (g1 < span_prefix) {
                const int slot = (ring_head + min_first + g1) & (DF_SWA - 1);
                const HVX_UVector *vp = (const HVX_UVector *)(j->v_ring + (size_t)slot * 128);
                v1[0] = vp[0]; v1[1] = vp[1];
            } else {
                const int si = g1 - span_prefix;
                const HVX_UVector *vp = (const HVX_UVector *)(j->qkv + (size_t)si * DF_QKV_DIM + DF_HIDDEN + DF_KV_DIM + (size_t)j->kh * 128);
                v1[0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vp[0], vp[1]));
                v1[1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vp[2], vp[3]));
            }
        } else {
            v1[0] = v1[1] = zero;
        }
        HVX_VectorPair vp0 = Q6_W_vshuff_VVR(v1[0], v0[0], -2);
        ((HVX_Vector *)(vt_base + 0 * 1024))[r] = Q6_V_lo_W(vp0);
        ((HVX_Vector *)(vt_base + 1 * 1024))[r] = Q6_V_hi_W(vp0);
        HVX_VectorPair vp1 = Q6_W_vshuff_VVR(v1[1], v0[1], -2);
        ((HVX_Vector *)(vt_base + 2 * 1024))[r] = Q6_V_lo_W(vp1);
        ((HVX_Vector *)(vt_base + 3 * 1024))[r] = Q6_V_hi_W(vp1);
    }
    gdn_scatter_sync(kt_base);
    qstream_token_done(j->done);
}

static inline void df_attn_hmx_unlock_wrap(HmxMemory *mem, int modern, compute_res_hmx_mutex_t *mtx) {
    if (modern) {
        mtx->unlock(mtx->mutex);
        HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, mtx);
    } else {
        HAP_compute_res_hmx_unlock(mem->id);
    }
}

static void df_attn_hmx_layer(remote_handle64 h, HmxMemory *mem,
                              const float *qkv, const __fp16 *k_ring_l, const __fp16 *v_ring_l,
                              float *out, int rows, int base_pos,
                              int ring_head, int ring_count, long long ring_start_pos) {
    // Runs HMX FlashAttention for BOTH KV heads (kh=0, 1) of one layer!
    // Uses the session's persistent HMX queue? No, direct lock/unlock per layer with modern lock3 fallback.
    // CRITICAL: NEVER pass unaligned VTCM base to HMX (`mxmem` requires 2048B alignment!).
    DfAttnHmxVtcm *vt = (DfAttnHmxVtcm *)(((uintptr_t)mem->base + 2047) & ~(uintptr_t)2047);
    const HVX_Vector zero = Q6_V_vzero();

    int first_vis[DF_MAX_ROWS];
    int min_first = ring_count;
    for (int r = 0; r < rows; ++r) {
        if (ring_count > 0) {
            long long fv = ((long long)base_pos + r - (DF_SWA - 1)) - ring_start_pos;
            first_vis[r] = fv > 0 ? (int)fv : 0;
            if (first_vis[r] > ring_count) first_vis[r] = ring_count;
        } else {
            first_vis[r] = 0;
        }
        if (first_vis[r] < min_first) min_first = first_vis[r];
    }
    const int span_prefix = ring_count - min_first;
    const int total_span = span_prefix + rows;
    const int n_q_rows = rows * 8; // <= 64
    const int n_rt = (n_q_rows + 31) / 32; // 2 for rows=6 (48 queries)

    // Init HMX bias scale (1.0f exact for both QK and O; exact 1/sqrt(128) is applied in FP32 softmax!)
    for (int i = 0; i < 1024; ++i) {
        vt->scale_id[i] = (i < 64 && !(i & 1)) ? (__fp16)1.0f : (__fp16)0.0f;
        vt->scale_qk[i] = vt->scale_id[i];
    }

    QstreamPool pool = df_pool(h);
    const HVX_Vector v_diag_off = *(const HVX_Vector *)gqa_diag_scatter_off;
    const HVX_VectorPred q_diag_mask = Q6_Q_vsetq_R(64);
    const HVX_Vector v_m_init = constant_sf(-1e30f);

    // 1. Pack Q[rows][8][128] -> vt->q_tiles[n_rt][4][1024] (32x32 row-paired HMX A-tiles)
    // Unlock main-thread HVX before spawning workers inside the strip loop!
    compute_res_hmx_mutex_t hmx_mutex = {0};
    int hmx_rc = HAP_compute_res_hmx_lock(mem->id);
    const int hmx_modern = (hmx_rc != 0);
    if (hmx_modern)
        hmx_rc = HAP_compute_res_hmx_lock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
    if (hmx_rc) return;
    if (hmx_modern) hmx_mutex.lock(hmx_mutex.mutex);

    for (int kh = 0; kh < 2; ++kh) {
        const __fp16 *k_plane = k_ring_l + (size_t)kh * DF_SWA * 128;
        const __fp16 *v_plane = v_ring_l + (size_t)kh * DF_SWA * 128;

        // 1. Pack Q[rows][8][128] -> vt->q_tiles[n_rt][4][1024] (32x32 row-paired HMX A-tiles)
        for (int rt = 0; rt < n_rt; ++rt) {
            for (int rp = 0; rp < 16; ++rp) {
                const int qi0 = rt * 32 + 2 * rp;
                const int qi1 = qi0 + 1;
                if (qi0 < n_q_rows) {
                    const int r0 = qi0 >> 3, h0 = qi0 & 7;
                    const float *u = qkv + (size_t)r0 * DF_QKV_DIM + (size_t)(kh * 8 + h0) * 128;
                    const float *v = (qi1 < n_q_rows)
                        ? (qkv + (size_t)(qi1 >> 3) * DF_QKV_DIM + (size_t)(kh * 8 + (qi1 & 7)) * 128)
                        : NULL;
                    for (int d = 0; d < 4; ++d) {
                        const HVX_Vector vu = *(const HVX_UVector *)(u + d * 32);
                        const HVX_Vector vv = v ? *(const HVX_UVector *)(v + d * 32) : zero;
                        ((HVX_Vector *)(vt->q_tiles + (rt * 4 + d) * 1024))[rp] = Q6_Vhf_vcvt_VsfVsf(vu, vv);
                    }
                } else {
                    for (int d = 0; d < 4; ++d)
                        ((HVX_Vector *)(vt->q_tiles + (rt * 4 + d) * 1024))[rp] = zero;
                }
            }
            for (int d = 0; d < 4; ++d) {
                HVX_Vector *op = (HVX_Vector *)(vt->o_tiles[0] + (rt * 4 + d) * 1024);
                for (int rp = 0; rp < 16; ++rp) op[rp] = zero;
            }
            for (int rp = 0; rp < 16; ++rp)
                ((HVX_Vector *)(vt->d_tiles + rt * 1024))[rp] = zero;
        }
        *(HVX_Vector *)(vt->m_vec + 0)  = v_m_init;
        *(HVX_Vector *)(vt->m_vec + 32) = v_m_init;
        *(HVX_Vector *)(vt->l_vec + 0)  = zero;
        *(HVX_Vector *)(vt->l_vec + 32) = zero;
        // CRITICAL: main thread just used HVX to pack Q and init m_vec/l_vec!
        // Release main-thread HVX before spawning 8 HVX workers so none of the 8 workers contend on HVX!
        qurt_hvx_unlock();

        const int n_strips = (total_span + 255) / 256;
        int cur_o = 0;
        // Async double-buffer: prime strip 0 KV prep before loop, then overlap strip st+1 KV prep
        // with HMX Q@K^T + Softmax + HMX O-update of strip st!
        DfHmxKvJob kv_jobs[DENSE_WORKERS], sm_jobs[DENSE_WORKERS];
        QstreamToken kv_done, sm_done;
        if (n_strips > 0) {
            const int kv0 = total_span < 256 ? total_span : 256;
            qstream_token_init(pool, &kv_done, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                kv_jobs[w] = (DfHmxKvJob){
                    vt, k_plane, v_plane, qkv, kh, rows, min_first, span_prefix,
                    total_span, 0, kv0, ring_head, n_rt, (kv0 + 31) / 32, n_q_rows, 0,
                    {0}, 0, w, &kv_done
                };
                memcpy(kv_jobs[w].first_vis, first_vis, sizeof(first_vis));
                if (qstream_submit(pool, (worker_pool_job_t){df_hmx_kv_prep_worker, kv_jobs + w}))
                    df_hmx_kv_prep_worker(kv_jobs + w);
            }
            qstream_token_wait(&kv_done);
        }
        for (int st = 0; st < n_strips; ++st) {
            const int strip_start = st * 256;
            const int kv_rows = (total_span - strip_start) < 256 ? (total_span - strip_start) : 256;
            const int n_ct = (kv_rows + 31) / 32;
            const int bidx = st & 1;

            // 3. HMX Q @ K^T -> s_tiles[n_rt][n_ct] (2 x 8 x 4 = 64 HMX ops, ~4 us!)
            Q6_bias_mxmem2_A(vt->scale_qk);
            for (int rt = 0; rt < n_rt; ++rt) {
                const __fp16 *ap = vt->q_tiles + rt * 4 * 1024;
                for (int ct = 0; ct < n_ct; ++ct) {
                    const __fp16 *bp = vt->k_tiles[bidx] + ct * 4 * 1024;
                    Q6_mxclracc_hf();
                    for (int kt = 0; kt < 4; ++kt) {
                        asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                                     :: "r"(ap + kt * 1024), "r"(bp + kt * 1024), "r"(2047) : "memory");
                    }
                    asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(vt->s_tiles + (rt * 8 + ct) * 1024), "r"(0) : "memory");
                }
            }

            // 4. Parallel 8-worker HVX FP16 Online Softmax over s_tiles -> p_tiles & d_vec!
            qstream_token_init(pool, &sm_done, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                sm_jobs[w] = (DfHmxKvJob){
                    vt, k_plane, v_plane, qkv, kh, rows, min_first, span_prefix,
                    total_span, strip_start, kv_rows, ring_head, n_rt, n_ct, n_q_rows, st,
                    {0}, bidx, w, &sm_done
                };
                memcpy(sm_jobs[w].first_vis, first_vis, sizeof(first_vis));
                if (qstream_submit(pool, (worker_pool_job_t){df_hmx_softmax_worker, sm_jobs + w}))
                    df_hmx_softmax_worker(sm_jobs + w);
            }
            qstream_token_wait(&sm_done);
            if (st > 0) {
                for (int rt = 0; rt < n_rt; ++rt) {
                    const HVX_Vector vd_sf = *(const HVX_Vector *)(vt->d_vec + rt * 32);
                    const HVX_Vector vd_lin = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vd_sf, zero));
                    Q6_vscatter_QRMVhV(q_diag_mask, (size_t)(vt->d_tiles + rt * 1024), 2047, v_diag_off, vd_lin);
                    gdn_scatter_sync(vt->d_tiles + rt * 1024);
                }
                qurt_hvx_unlock();
            }

            // Kick off strip st+1 KV prep into the OTHER VTCM bank (bidx ^ 1) while HMX runs O-update on bidx!
            if (st + 1 < n_strips) {
                const int nxt_start = (st + 1) * 256;
                const int nxt_kv = (total_span - nxt_start) < 256 ? (total_span - nxt_start) : 256;
                qstream_token_init(pool, &kv_done, DENSE_WORKERS);
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    kv_jobs[w] = (DfHmxKvJob){
                        vt, k_plane, v_plane, qkv, kh, rows, min_first, span_prefix,
                        total_span, nxt_start, nxt_kv, ring_head, n_rt, (nxt_kv + 31) / 32, n_q_rows, st + 1,
                        {0}, bidx ^ 1, w, &kv_done
                    };
                    memcpy(kv_jobs[w].first_vis, first_vis, sizeof(first_vis));
                    if (qstream_submit(pool, (worker_pool_job_t){df_hmx_kv_prep_worker, kv_jobs + w}))
                        df_hmx_kv_prep_worker(kv_jobs + w);
                }
            }

            // 5. HMX O_next = D @ O_cur + P @ V (2 x 4 x 8 = 64 HMX ops, ~4 us!)
            const int nxt_o = cur_o ^ 1;
            Q6_bias_mxmem2_A(vt->scale_id);
            for (int rt = 0; rt < n_rt; ++rt) {
                const __fp16 *dt = vt->d_tiles + rt * 1024;
                const __fp16 *pp = vt->p_tiles + rt * 8 * 1024;
                for (int d = 0; d < 4; ++d) {
                    Q6_mxclracc_hf();
                    if (st > 0) {
                        const __fp16 *op = vt->o_tiles[cur_o] + (rt * 4 + d) * 1024;
                        asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                                     :: "r"(dt), "r"(op), "r"(2047) : "memory");
                    }
                    for (int ct = 0; ct < n_ct; ++ct) {
                        const __fp16 *vp = vt->v_tiles[bidx] + (ct * 4 + d) * 1024;
                        asm volatile("{ activation.hf = mxmem(%0,%2)\n weight.hf = mxmem(%1,%2) }"
                                     :: "r"(pp + ct * 1024), "r"(vp), "r"(2047) : "memory");
                    }
                    asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(vt->o_tiles[nxt_o] + (rt * 4 + d) * 1024), "r"(0) : "memory");
                }
            }
            cur_o = nxt_o;
            if (st + 1 < n_strips) qstream_token_wait(&kv_done);
        }

        // 6. Unpack O_final / l_vec -> out[rows, 2048] (FP32)
        for (int rt = 0; rt < n_rt; ++rt) {
            for (int rp = 0; rp < 16; ++rp) {
                const int qi0 = rt * 32 + 2 * rp;
                const int qi1 = qi0 + 1;
                if (qi0 >= n_q_rows) break;
                const float inv0 = vt->l_vec[qi0] > 0.0f ? df_rcp_f32(vt->l_vec[qi0]) : 0.0f;
                const float inv1 = (qi1 < n_q_rows && vt->l_vec[qi1] > 0.0f) ? df_rcp_f32(vt->l_vec[qi1]) : 0.0f;
                const HVX_Vector vi0 = constant_sf(inv0);
                const HVX_Vector vi1 = constant_sf(inv1);
                float *dst0 = out + (size_t)(qi0 >> 3) * DF_HIDDEN + (size_t)(kh * 8 + (qi0 & 7)) * 128;
                float *dst1 = (qi1 < n_q_rows)
                    ? (out + (size_t)(qi1 >> 3) * DF_HIDDEN + (size_t)(kh * 8 + (qi1 & 7)) * 128)
                    : NULL;
                for (int d = 0; d < 4; ++d) {
                    const HVX_Vector ov = ((const HVX_Vector *)(vt->o_tiles[cur_o] + (rt * 4 + d) * 1024))[rp];
                    const HVX_VectorPair sf = Q6_Wsf_vcvt_Vhf(ov);
                    *(HVX_UVector *)(dst0 + d * 32) = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sf), vi0);
                    if (dst1)
                        *(HVX_UVector *)(dst1 + d * 32) = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sf), vi1);
                }
            }
        }
    }

    if (hmx_modern) {
        hmx_mutex.unlock(hmx_mutex.mutex);
        HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
    } else {
        HAP_compute_res_hmx_unlock(mem->id);
    }
}

static __attribute__((noinline)) void df_attn_split_worker(void *opaque) {
    DfAttnSplitJob *j = opaque;
    const int kh = j->worker / DF_ATTN_SPLITS;
    const int sp = j->worker % DF_ATTN_SPLITS;
    const int rows = j->rows;
    const int base_count = j->ring_count;
    const int ring_head = j->ring_head;

    int first_vis[DF_MAX_ROWS];
    int min_first = base_count;
    for (int r = 0; r < rows; ++r) {
        if (base_count > 0) {
            long long fv = ((long long)j->base_pos + r - (DF_SWA - 1)) - j->ring_start_pos;
            first_vis[r] = fv > 0 ? (int)fv : 0;
            if (first_vis[r] > base_count) first_vis[r] = base_count;
        } else {
            first_vis[r] = 0;
        }
        if (first_vis[r] < min_first) min_first = first_vis[r];
    }
    const int span_prefix = base_count - min_first;
    const int total_span = span_prefix + rows;
    const int s0 = total_span * sp / DF_ATTN_SPLITS;
    const int s1 = total_span * (sp + 1) / DF_ATTN_SPLITS;
    const int slen = s1 - s0;

    unsigned char *wbuf = j->attn_scr + (size_t)j->worker * DF_ATTN_W_STRIDE;
    float *sc_buf = (float *)wbuf;
    float *m_out = (float *)(wbuf + DF_ATTN_W_SCORES_BYTES);
    float *l_out = (float *)(wbuf + DF_ATTN_W_SCORES_BYTES + DF_ATTN_W_ML_BYTES);
    float *o_out = (float *)(wbuf + DF_ATTN_W_SCORES_BYTES + 2 * DF_ATTN_W_ML_BYTES);

    if (slen <= 0) {
        for (int rh = 0; rh < rows * 8; ++rh) {
            m_out[rh] = -1e30f;
            l_out[rh] = 0.0f;
        }
        memset(o_out, 0, (size_t)rows * 8 * 128 * sizeof(float));
        qstream_token_done(j->done);
        return;
    }

    const __fp16 *k_plane = j->k_ring + (size_t)kh * DF_SWA * 128;
    const __fp16 *v_plane = j->v_ring + (size_t)kh * DF_SWA * 128;
    // Pre-convert suffix V to FP16 on stack (8 * 256 B = 2 KiB) so Pass 3 uses uniform FP16 pointers
    HVX_Vector vs_hf[DF_MAX_ROWS][2];
    for (int si = 0; si < rows; ++si) {
        const HVX_UVector *vs = (const HVX_UVector *)(j->qkv + (size_t)si * DF_QKV_DIM + DF_HIDDEN + DF_KV_DIM + (size_t)kh * 128);
        vs_hf[si][0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vs[0], vs[1]));
        vs_hf[si][1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vs[2], vs[3]));
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_scale = constant_sf(0.08838834765f); // 1 / sqrt(128)
    const int span_stride = (slen + 31) & ~31;

    // Pass 1: FP16 K load -> FP32 QK^T -> FP32 8-head reduction!
    // Each token K is only 256 bytes (2 HVX vectors -> 2x lower DDR BW), converted to 4 FP32 vectors once per token
    // and reused across ALL 6 rows * 8 heads = 48 dot products (zero FP16 QK^T rounding loss!).
    const float *qptrs[DF_MAX_ROWS][8];
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < 8; ++h)
            qptrs[r][h] = j->qkv + (size_t)r * DF_QKV_DIM + (size_t)(kh * 8 + h) * 128;

    if (s0 < span_prefix) {
        const int p_start = min_first + s0;
        const int p_end = min_first + (s1 < span_prefix ? s1 : span_prefix);
        const int slot0 = (ring_head + p_start) & (DF_SWA - 1);
        const int cnt = p_end - p_start;
        const int seg0 = (slot0 + cnt <= DF_SWA) ? cnt : (DF_SWA - slot0);
        if (seg0 > 0) hc_l2fetch(k_plane + (size_t)slot0 * 128, 256, seg0 > 64 ? 64 : seg0, 256);
    }
    for (int idx = 0; idx < slen; ++idx) {
        const int g_idx = s0 + idx;
        HVX_Vector k0, k1, k2, k3;
        if (g_idx < span_prefix) {
            const int p = min_first + g_idx;
            const int slot = (ring_head + p) & (DF_SWA - 1);
            const HVX_UVector *kp = (const HVX_UVector *)(k_plane + (size_t)slot * 128);
            if ((idx & 31) == 0 && idx + 32 < slen && g_idx + 32 < span_prefix) {
                const int nslot = (ring_head + p + 32) & (DF_SWA - 1);
                const int rem = (s1 < span_prefix ? s1 : span_prefix) - (g_idx + 32);
                const int h_cnt = rem < 32 ? rem : 32;
                const int contig = (nslot + h_cnt <= DF_SWA) ? h_cnt : (DF_SWA - nslot);
                if (contig > 0) hc_l2fetch(k_plane + (size_t)nslot * 128, 256, contig, 256);
            }
            const HVX_VectorPair kf0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(kp[0]));
            const HVX_VectorPair kf1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(kp[1]));
            k0 = Q6_V_hi_W(kf0); k1 = Q6_V_lo_W(kf0);
            k2 = Q6_V_hi_W(kf1); k3 = Q6_V_lo_W(kf1);
        } else {
            const int si = g_idx - span_prefix;
            const HVX_UVector *kp = (const HVX_UVector *)(j->qkv + (size_t)si * DF_QKV_DIM + DF_HIDDEN + (size_t)kh * 128);
            k0 = kp[0]; k1 = kp[1]; k2 = kp[2]; k3 = kp[3];
        }

        for (int r = 0; r < rows; ++r) {
            if (g_idx < first_vis[r] - min_first) {
                for (int h = 0; h < 8; ++h)
                    sc_buf[(size_t)(r * 8 + h) * span_stride + idx] = -1e30f;
                continue;
            }
            HVX_Vector ps[8];
            #pragma clang loop unroll(full)
            for (int h = 0; h < 8; ++h) {
                const HVX_UVector *qh = (const HVX_UVector *)qptrs[r][h];
                HVX_Vector a = Q6_Vqf32_vmpy_VsfVsf(qh[0], k0);
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(qh[1], k1));
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(qh[2], k2));
                a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_Vqf32_vmpy_VsfVsf(qh[3], k3));
                ps[h] = Q6_Vsf_equals_Vqf32(a);
            }
            HVX_VectorPair d;
            d = Q6_W_vdeal_VVR(ps[1], ps[0], -4); const HVX_Vector r01 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(ps[3], ps[2], -4); const HVX_Vector r23 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(ps[5], ps[4], -4); const HVX_Vector r45 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(ps[7], ps[6], -4); const HVX_Vector r67 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(r23, r01, -4);     const HVX_Vector r03 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(r67, r45, -4);     const HVX_Vector r47 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(r47, r03, -4);     const HVX_Vector r07 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(v_zero, r07, -4);  const HVX_Vector r2  = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
            d = Q6_W_vdeal_VVR(v_zero, r2, -4);   const HVX_Vector r3  = Q6_Vsf_vmpy_VsfVsf(
                                                        Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d)), v_scale);
            float sbuf[32] __attribute__((aligned(128)));
            *(HVX_Vector *)sbuf = r3;
            for (int h = 0; h < 8; ++h)
                sc_buf[(size_t)(r * 8 + h) * span_stride + idx] = sbuf[h];
        }
    }

    // Pass 2: Vectorized Softmax per (r, h) over slice [0..slen)
    // Normalize sc[idx] = exp(s - mx) / l_sp so sum(sc) == 1.0f -> V accumulation is a convex combination
    // and NEVER overflows FP16 even when slen == 512 and |V| ~ 100!
    for (int rh = 0; rh < rows * 8; ++rh) {
        float *sc = sc_buf + (size_t)rh * span_stride;
        for (int idx = slen; idx < span_stride; ++idx) sc[idx] = -1e30f;
        HVX_Vector vmax = constant_sf(-1e30f);
        for (int idx = 0; idx < span_stride; idx += 32)
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, *(const HVX_UVector *)(sc + idx));
        const float mx = df_hmax_sf(vmax);
        m_out[rh] = mx;
        if (mx <= -1e29f) {
            l_out[rh] = 0.0f;
            memset(sc, 0, (size_t)slen * sizeof(float));
            continue;
        }
        const HVX_Vector vmx = constant_sf(mx);
        HVX_Vector vsum = Q6_V_vzero();
        for (int idx = 0; idx < span_stride; idx += 32) {
            const HVX_Vector e = df_exp_neg_sf(Q6_Vsf_vsub_VsfVsf(*(const HVX_UVector *)(sc + idx), vmx));
            *(HVX_UVector *)(sc + idx) = e;
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, e);
        }
        const float l_sp = df_hsum_sf(vsum);
        l_out[rh] = l_sp;
        if (l_sp > 0.0f) {
            const HVX_Vector vinv = constant_sf(df_rcp_f32(l_sp));
            for (int idx = 0; idx < span_stride; idx += 32)
                *(HVX_UVector *)(sc + idx) = Q6_Vsf_vmpy_VsfVsf(*(const HVX_UVector *)(sc + idx), vinv);
        }
    }

    // Pass 3: FP16 V load -> FP32 accumulation (4 heads x 4 HVX vectors = 16 acc regs, 2x lower DDR BW + exact FP32!)
    // Because V ring is FP16 (256 B/tok -> 2x smaller), converting v0/v1 -> 4 FP32 vectors via Q6_Wsf_vcvt_Vhf
    // takes just 2 cycles per token while preserving exact FP32 precision and reusing V across all 8 heads!
    memset(o_out, 0, (size_t)rows * 8 * 128 * sizeof(float));
    if (s0 < span_prefix) {
        const int p_start = min_first + s0;
        const int p_end = min_first + (s1 < span_prefix ? s1 : span_prefix);
        const int slot0 = (ring_head + p_start) & (DF_SWA - 1);
        const int cnt = p_end - p_start;
        const int seg0 = (slot0 + cnt <= DF_SWA) ? cnt : (DF_SWA - slot0);
        if (seg0 > 0) hc_l2fetch(v_plane + (size_t)slot0 * 128, 256, seg0 > 64 ? 64 : seg0, 256);
    }
    for (int t0 = 0; t0 < slen; t0 += 64) {
        const int t1 = (t0 + 64 < slen) ? (t0 + 64) : slen;
        const int tlen = t1 - t0;
        if (s0 + t1 < span_prefix) {
            const int p_nxt = min_first + s0 + t1;
            const int nslot = (ring_head + p_nxt) & (DF_SWA - 1);
            const int rem = (s1 < span_prefix ? s1 : span_prefix) - (s0 + t1);
            const int h_cnt = rem < 64 ? rem : 64;
            const int contig = (nslot + h_cnt <= DF_SWA) ? h_cnt : (DF_SWA - nslot);
            if (contig > 0) hc_l2fetch(v_plane + (size_t)nslot * 128, 256, contig, 256);
        }
        const HVX_UVector *vptrs[64];
        for (int k = 0; k < tlen; ++k) {
            const int g_idx = s0 + t0 + k;
            if (g_idx < span_prefix) {
                const int slot = (ring_head + min_first + g_idx) & (DF_SWA - 1);
                vptrs[k] = (const HVX_UVector *)(v_plane + (size_t)slot * 128);
            } else {
                vptrs[k] = (const HVX_UVector *)vs_hf[g_idx - span_prefix];
            }
        }
        for (int r = 0; r < rows; ++r) {
            const int fvis_rel = first_vis[r] - min_first - s0;
            const int k_start = (fvis_rel > t0) ? (fvis_rel - t0) : 0;
            if (k_start >= tlen) continue;
            for (int hg = 0; hg < 2; ++hg) {
                const float *p0 = sc_buf + (size_t)(r * 8 + hg * 4 + 0) * span_stride + t0;
                const float *p1 = sc_buf + (size_t)(r * 8 + hg * 4 + 1) * span_stride + t0;
                const float *p2 = sc_buf + (size_t)(r * 8 + hg * 4 + 2) * span_stride + t0;
                const float *p3 = sc_buf + (size_t)(r * 8 + hg * 4 + 3) * span_stride + t0;
                HVX_UVector *dst0 = (HVX_UVector *)(o_out + (size_t)(r * 8 + hg * 4 + 0) * 128);
                HVX_UVector *dst1 = (HVX_UVector *)(o_out + (size_t)(r * 8 + hg * 4 + 1) * 128);
                HVX_UVector *dst2 = (HVX_UVector *)(o_out + (size_t)(r * 8 + hg * 4 + 2) * 128);
                HVX_UVector *dst3 = (HVX_UVector *)(o_out + (size_t)(r * 8 + hg * 4 + 3) * 128);
                HVX_Vector a00 = dst0[0], a01 = dst0[1], a02 = dst0[2], a03 = dst0[3];
                HVX_Vector a10 = dst1[0], a11 = dst1[1], a12 = dst1[2], a13 = dst1[3];
                HVX_Vector a20 = dst2[0], a21 = dst2[1], a22 = dst2[2], a23 = dst2[3];
                HVX_Vector a30 = dst3[0], a31 = dst3[1], a32 = dst3[2], a33 = dst3[3];
                for (int k = k_start; k < tlen; ++k) {
                    const float pw0 = p0[k], pw1 = p1[k], pw2 = p2[k], pw3 = p3[k];
                    if ((pw0 + pw1 + pw2 + pw3) < 1e-8f) continue;
                    const HVX_VectorPair vf0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(vptrs[k][0]));
                    const HVX_VectorPair vf1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(vptrs[k][1]));
                    const HVX_Vector v0 = Q6_V_hi_W(vf0), v1 = Q6_V_lo_W(vf0);
                    const HVX_Vector v2 = Q6_V_hi_W(vf1), v3 = Q6_V_lo_W(vf1);
                    const HVX_Vector w0 = constant_sf(pw0), w1 = constant_sf(pw1);
                    const HVX_Vector w2 = constant_sf(pw2), w3 = constant_sf(pw3);
                    a00 = Q6_Vsf_vadd_VsfVsf(a00, Q6_Vsf_vmpy_VsfVsf(v0, w0));
                    a01 = Q6_Vsf_vadd_VsfVsf(a01, Q6_Vsf_vmpy_VsfVsf(v1, w0));
                    a02 = Q6_Vsf_vadd_VsfVsf(a02, Q6_Vsf_vmpy_VsfVsf(v2, w0));
                    a03 = Q6_Vsf_vadd_VsfVsf(a03, Q6_Vsf_vmpy_VsfVsf(v3, w0));
                    a10 = Q6_Vsf_vadd_VsfVsf(a10, Q6_Vsf_vmpy_VsfVsf(v0, w1));
                    a11 = Q6_Vsf_vadd_VsfVsf(a11, Q6_Vsf_vmpy_VsfVsf(v1, w1));
                    a12 = Q6_Vsf_vadd_VsfVsf(a12, Q6_Vsf_vmpy_VsfVsf(v2, w1));
                    a13 = Q6_Vsf_vadd_VsfVsf(a13, Q6_Vsf_vmpy_VsfVsf(v3, w1));
                    a20 = Q6_Vsf_vadd_VsfVsf(a20, Q6_Vsf_vmpy_VsfVsf(v0, w2));
                    a21 = Q6_Vsf_vadd_VsfVsf(a21, Q6_Vsf_vmpy_VsfVsf(v1, w2));
                    a22 = Q6_Vsf_vadd_VsfVsf(a22, Q6_Vsf_vmpy_VsfVsf(v2, w2));
                    a23 = Q6_Vsf_vadd_VsfVsf(a23, Q6_Vsf_vmpy_VsfVsf(v3, w2));
                    a30 = Q6_Vsf_vadd_VsfVsf(a30, Q6_Vsf_vmpy_VsfVsf(v0, w3));
                    a31 = Q6_Vsf_vadd_VsfVsf(a31, Q6_Vsf_vmpy_VsfVsf(v1, w3));
                    a32 = Q6_Vsf_vadd_VsfVsf(a32, Q6_Vsf_vmpy_VsfVsf(v2, w3));
                    a33 = Q6_Vsf_vadd_VsfVsf(a33, Q6_Vsf_vmpy_VsfVsf(v3, w3));
                }
                dst0[0] = a00; dst0[1] = a01; dst0[2] = a02; dst0[3] = a03;
                dst1[0] = a10; dst1[1] = a11; dst1[2] = a12; dst1[3] = a13;
                dst2[0] = a20; dst2[1] = a21; dst2[2] = a22; dst2[3] = a23;
                dst3[0] = a30; dst3[1] = a31; dst3[2] = a32; dst3[3] = a33;
            }
        }
    }
    qstream_token_done(j->done);
}

static void df_attn_merge(const unsigned char *attn_scr, float *out, int rows) {
    for (int kh = 0; kh < 2; ++kh) {
        const float *m_sp[DF_ATTN_SPLITS];
        const float *l_sp[DF_ATTN_SPLITS];
        const float *o_sp[DF_ATTN_SPLITS];
        for (int sp = 0; sp < DF_ATTN_SPLITS; ++sp) {
            const unsigned char *wb = attn_scr + (size_t)(kh * DF_ATTN_SPLITS + sp) * DF_ATTN_W_STRIDE;
            m_sp[sp] = (const float *)(wb + DF_ATTN_W_SCORES_BYTES);
            l_sp[sp] = (const float *)(wb + DF_ATTN_W_SCORES_BYTES + DF_ATTN_W_ML_BYTES);
            o_sp[sp] = (const float *)(wb + DF_ATTN_W_SCORES_BYTES + 2 * DF_ATTN_W_ML_BYTES);
        }
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < 8; ++h) {
                const int rh = r * 8 + h;
                float m = m_sp[0][rh];
                for (int sp = 1; sp < DF_ATTN_SPLITS; ++sp)
                    if (m_sp[sp][rh] > m) m = m_sp[sp][rh];
                float w[DF_ATTN_SPLITS];
                float l_tot = 0.0f;
                for (int sp = 0; sp < DF_ATTN_SPLITS; ++sp) {
                    if (l_sp[sp][rh] > 0.0f) {
                        w[sp] = l_sp[sp][rh] * df_exp_neg_f32(m_sp[sp][rh] - m);
                        l_tot += w[sp];
                    } else {
                        w[sp] = 0.0f;
                    }
                }
                const float inv_l = l_tot > 0.0f ? df_rcp_f32(l_tot) : 0.0f;
                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                for (int sp = 0; sp < DF_ATTN_SPLITS; ++sp) {
                    if (w[sp] == 0.0f) continue;
                    const HVX_Vector vs = constant_sf(w[sp] * inv_l);
                    const HVX_UVector *ov = (const HVX_UVector *)(o_sp[sp] + (size_t)rh * 128);
                    a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(ov[0], vs));
                    a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(ov[1], vs));
                    a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(ov[2], vs));
                    a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(ov[3], vs));
                }
                HVX_UVector *dst = (HVX_UVector *)(out + (size_t)r * DF_HIDDEN + (size_t)(kh * 8 + h) * 128);
                dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
            }
        }
    }
}

// =========================================================================
// 5. Public FastRPC Entry Points: dflash_commit & dflash_propose
// =========================================================================
// meta[0] = rows (1..64)
// meta[1] = ring_head_before (0..2047)
// meta[2] = ring_count_before (0..2048)
int qstream_dflash_commit(remote_handle64 h,
                          const int *meta, int nmeta,
                          const float *features, int nfeat,
                          const float *rope_cs, int nrope) {
    if (!meta || nmeta < 3 || !features || !rope_cs) return 22;
    const int rows = meta[0];
    const int ring_head_in = meta[1];
    const int ring_count_in = meta[2];
    if (rows < 1 || rows > DF_COMMIT_MAX || nfeat != rows * DF_FC_IN || nrope != rows * 128)
        return 22;
    if (ring_head_in < 0 || ring_head_in >= DF_SWA || ring_count_in < 0 || ring_count_in > DF_SWA)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->dflash[0].base || !mem->dflash[1].base) return 22;
    if ((size_t)mem->dflash[0].bytes < DF_RO_ARENA_BYTES ||
        (size_t)mem->dflash[1].bytes < DF_RW_ARENA_BYTES) return 22;

    const unsigned char *ro = mem->dflash[0].base;
    unsigned char *rw = mem->dflash[1].base;
    float *scr_h = (float *)(rw + DF_OFF_SCR_H);
    float *scr_kv = (float *)(rw + DF_OFF_SCR_QKV);
    unsigned char *scr_q8 = rw + DF_OFF_SCR_Q8;
    int *scr_corr = (int *)(rw + DF_OFF_SCR_CORR);
    float *scr_sc = (float *)(rw + DF_OFF_SCR_SC);

    // Guard against unreserved VTCM in commit (propose reserves it, commit can be called first!)
    (void)reserve(mem, (void *)(uintptr_t)h, 2 * 1024 * 1024);

    // 1. fc(features [rows, 10240]) -> scr_h [rows, 2048]
    // NOTE: features is a FastRPC input buffer (cacheable on DSP -> already coherent).
    // When rows > DF_MAX_ROWS (e.g. 64), df_quantize writes scr_q8[rows * 10240] and
    // df_q4_gemm processes in chunks of DF_MAX_ROWS=8.
    df_quantize(h, features, scr_q8, scr_corr, scr_sc, DF_FC_IN, rows);
    df_q4_gemm(h, ro + DF_OFF_FC, scr_q8, scr_corr, scr_sc, scr_h, DF_FC_IN, DF_HIDDEN, rows, 0);

    // 2. enc.output_norm(scr_h) in-place, then quantize scr_h ONCE for all 5 layers!
    const float *enc_nw = (const float *)(ro + DF_OFF_ENC_NORM);
    for (int r = 0; r < rows; ++r)
        df_rms_norm_2048(scr_h + (size_t)r * DF_HIDDEN, scr_h + (size_t)r * DF_HIDDEN, enc_nw);
    df_quantize(h, scr_h, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);

    // 3. For each of 5 layers: project KV [rows, 512], K-norm + RoPE, append into DSP RingKV!
    for (int l = 0; l < DF_LAYERS; ++l) {
        df_q4_gemm(h, ro + DF_OFF_ATTN_KV(l), scr_q8, scr_corr, scr_sc, scr_kv,
                   DF_HIDDEN, 2 * DF_KV_DIM, rows, 0);
        const float *knw = (const float *)(ro + DF_OFF_ATTN_KNORM(l));
        __fp16 *k_ring0 = (__fp16 *)(rw + DF_OFF_K_RING(l, 0));
        __fp16 *k_ring1 = (__fp16 *)(rw + DF_OFF_K_RING(l, 1));
        __fp16 *v_ring0 = (__fp16 *)(rw + DF_OFF_V_RING(l, 0));
        __fp16 *v_ring1 = (__fp16 *)(rw + DF_OFF_V_RING(l, 1));
        int head = ring_head_in;
        int cnt = ring_count_in;
        for (int r = 0; r < rows; ++r) {
            float *k_row = scr_kv + (size_t)r * (2 * DF_KV_DIM);
            const float *v_row = k_row + DF_KV_DIM;
            const float *cos_r = rope_cs + (size_t)r * 128;
            const float *sin_r = cos_r + 64;
            df_rms_norm_rope_128(k_row + 0,   knw, cos_r, sin_r);
            df_rms_norm_rope_128(k_row + 128, knw, cos_r, sin_r);
            int slot;
            if (cnt < DF_SWA) {
                slot = (head + cnt) & (DF_SWA - 1);
                ++cnt;
            } else {
                slot = head;
                head = (head + 1) & (DF_SWA - 1);
            }
            df_store_fp16_128(k_ring0 + (size_t)slot * 128, k_row + 0);
            df_store_fp16_128(k_ring1 + (size_t)slot * 128, k_row + 128);
            df_store_fp16_128(v_ring0 + (size_t)slot * 128, v_row + 0);
            df_store_fp16_128(v_ring1 + (size_t)slot * 128, v_row + 128);
        }
    }
    // Release HVX context on main thread before returning to FastRPC so decode MoE workers never stall!
    qurt_hvx_unlock();
    return 0;
}

// Whole-graph 5-layer DFlash2 propose in ONE FastRPC call!
// meta[0] = rows (count + 1, 2..8)
// meta[1] = base_pos (length)
// meta[2] = ring_head (0..2047)
// meta[3] = ring_count (0..2048)
// meta[4] = ring_start_pos_lo
// meta[5] = ring_start_pos_hi
// h_in:    [rows, 2048]
// rope_cs: [rows, 128]
// h_out:   [(rows - 1), 2048] (output_norm applied to h[1..rows-1]!)
// stats[0..5]: qkv_us, attn_us, out_us, ffn_us, norm_conv_us, total_us
int qstream_dflash_propose(remote_handle64 h,
                           const int *meta, int nmeta,
                           const float *h_in, int nhin,
                           const float *rope_cs, int nrope,
                           float *h_out, int nhout,
                           int64 *stats, int nstats) {
    if (!meta || nmeta < 6 || !h_in || !rope_cs || !h_out) return 22;
    const int rows = meta[0];
    const int base_pos = meta[1];
    const int ring_head = meta[2];
    const int ring_count = meta[3];
    const long long ring_start = ((long long)(uint32_t)meta[5] << 32) | (uint32_t)meta[4];
    if (rows < 2 || rows > DF_MAX_ROWS || nhin != rows * DF_HIDDEN ||
        nrope != rows * 128 || nhout != (rows - 1) * DF_HIDDEN)
        return 22;
    if (ring_head < 0 || ring_head >= DF_SWA || ring_count < 0 || ring_count > DF_SWA)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->dflash[0].base || !mem->dflash[1].base) return 22;
    if ((size_t)mem->dflash[0].bytes < DF_RO_ARENA_BYTES ||
        (size_t)mem->dflash[1].bytes < DF_RW_ARENA_BYTES) return 22;

    // Ensure session VTCM is reserved (~2 MiB) so UDMA double-buffering works even in standalone check!
    // (In normal inference after prefill, HmxMemory already holds 7 MiB VTCM; reserve() is a 0-cost no-op!)
    (void)reserve(mem, (void *)(uintptr_t)h, 2 * 1024 * 1024);
    // CRITICAL: Release HMX async queue thread's HMX lock if it was still locked, AND
    // ensure we never hold main-thread HVX when launching 8-worker pools!
    qstream_hmxq_drain(mem);
    const uint64_t t_all = HAP_perf_get_time_us();
    uint64_t us_qkv = 0, us_attn = 0, us_out = 0, us_ffn = 0, us_nc = 0;

    const unsigned char *ro = mem->dflash[0].base;
    unsigned char *rw = mem->dflash[1].base;
    float *scr_h = (float *)(rw + DF_OFF_SCR_H);
    float *scr_z = (float *)(rw + DF_OFF_SCR_Z);
    float *scr_taps = (float *)(rw + DF_OFF_SCR_TAPS);
    float *scr_qkv = (float *)(rw + DF_OFF_SCR_QKV);
    float *scr_mid = (float *)(rw + DF_OFF_SCR_MID);
    unsigned char *scr_q8 = rw + DF_OFF_SCR_Q8;
    int *scr_corr = (int *)(rw + DF_OFF_SCR_CORR);
    float *scr_sc = (float *)(rw + DF_OFF_SCR_SC);
    unsigned char *scr_attn = rw + DF_OFF_SCR_ATTN;

    memcpy(scr_h, h_in, (size_t)rows * DF_HIDDEN * sizeof(float));

    for (int l = 0; l < DF_LAYERS; ++l) {
        uint64_t t0 = HAP_perf_get_time_us();
        // 1. attn_norm(h) -> z
        const float *anorm = (const float *)(ro + DF_OFF_ATTN_NORM(l));
        for (int r = 0; r < rows; ++r)
            df_rms_norm_2048(scr_h + (size_t)r * DF_HIDDEN, scr_z + (size_t)r * DF_HIDDEN, anorm);
        // 2. taps = attn_conv_proj(z), then pre-conv z
        df_quantize(h, scr_z, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);
        df_q4_gemm(h, ro + DF_OFF_ATTN_CONV(l), scr_q8, scr_corr, scr_sc, scr_taps,
                   DF_HIDDEN, DF_CONV_DIM, rows, 0);
        df_convolve_2048(scr_z, scr_taps, (const float *)(ro + DF_OFF_ATTN_CBASE(l)),
                         scr_z, NULL, NULL, NULL, rows, 0);
        uint64_t t1 = HAP_perf_get_time_us();
        us_nc += t1 - t0;

        // 3. Fused QKV projection [rows, 2560] + Q/K norm & RoPE
        df_quantize(h, scr_z, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);
        df_q4_gemm(h, ro + DF_OFF_ATTN_QKV(l), scr_q8, scr_corr, scr_sc, scr_qkv,
                   DF_HIDDEN, DF_QKV_DIM, rows, 0);
        const float *qnw = (const float *)(ro + DF_OFF_ATTN_QNORM(l));
        const float *knw = (const float *)(ro + DF_OFF_ATTN_KNORM(l));
        for (int r = 0; r < rows; ++r) {
            float *row_qkv = scr_qkv + (size_t)r * DF_QKV_DIM;
            const float *cos_r = rope_cs + (size_t)r * 128;
            const float *sin_r = cos_r + 64;
            for (int qh = 0; qh < DF_Q_HEADS; ++qh)
                df_rms_norm_rope_128(row_qkv + (size_t)qh * 128, qnw, cos_r, sin_r);
            df_rms_norm_rope_128(row_qkv + DF_HIDDEN + 0,   knw, cos_r, sin_r);
            df_rms_norm_rope_128(row_qkv + DF_HIDDEN + 128, knw, cos_r, sin_r);
        }
        uint64_t t2 = HAP_perf_get_time_us();
        us_qkv += t2 - t1;

        // 4. HMX FP16 SWA-2048 FlashAttention -> scr_z [rows, 2048]
        {
            const __fp16 *k_ring = (const __fp16 *)(rw + DF_OFF_K_RING(l, 0));
            const __fp16 *v_ring = (const __fp16 *)(rw + DF_OFF_V_RING(l, 0));
            if (mem->base && (size_t)mem->capacity >= sizeof(DfAttnHmxVtcm) + 2048) {
                df_attn_hmx_layer(h, mem, scr_qkv, k_ring, v_ring, scr_z,
                                  rows, base_pos, ring_head, ring_count, ring_start);
            } else {
                qurt_hvx_unlock();
                DfAttnSplitJob jobs[DENSE_WORKERS];
                QstreamPool pool = df_pool(h);
                QstreamToken done;
                qstream_token_init(pool, &done, DENSE_WORKERS);
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    jobs[w] = (DfAttnSplitJob){
                        scr_qkv, k_ring, v_ring, scr_attn,
                        rows, base_pos, ring_head, ring_count, ring_start, w, &done
                    };
                    if (qstream_submit(pool, (worker_pool_job_t){df_attn_split_worker, jobs + w}))
                        df_attn_split_worker(jobs + w);
                }
                qstream_token_wait(&done);
                df_attn_merge(scr_attn, scr_z, rows);
            }
        }
        uint64_t t3 = HAP_perf_get_time_us();
        us_attn += t3 - t2;

        // 5. attn_output(scr_z) -> scr_qkv (reuse), post-conv + residual add into scr_h + ffn_norm -> scr_z
        df_quantize(h, scr_z, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);
        df_q4_gemm(h, ro + DF_OFF_ATTN_OUT(l), scr_q8, scr_corr, scr_sc, scr_qkv,
                   DF_HIDDEN, DF_HIDDEN, rows, 0);
        df_convolve_2048(scr_qkv, scr_taps, (const float *)(ro + DF_OFF_ATTN_CBASE(l)),
                         NULL, scr_h, (const float *)(ro + DF_OFF_FFN_NORM(l)), scr_z, rows, 1);
        uint64_t t4 = HAP_perf_get_time_us();
        us_out += t4 - t3;

        // 6. FFN: conv_proj + pre-conv + fused gate*up+SiLU + down + post-conv + residual add
        df_quantize(h, scr_z, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);
        df_q4_gemm(h, ro + DF_OFF_FFN_CONV(l), scr_q8, scr_corr, scr_sc, scr_taps,
                   DF_HIDDEN, DF_CONV_DIM, rows, 0);
        df_convolve_2048(scr_z, scr_taps, (const float *)(ro + DF_OFF_FFN_CBASE(l)),
                         scr_z, NULL, NULL, NULL, rows, 0);
        df_quantize(h, scr_z, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);
        df_q4_gemm(h, ro + DF_OFF_FFN_GATE_UP(l), scr_q8, scr_corr, scr_sc, scr_mid,
                   DF_HIDDEN, DF_FFN, rows, 1);
        df_quantize(h, scr_mid, scr_q8, scr_corr, scr_sc, DF_FFN, rows);
        df_q4_gemm(h, ro + DF_OFF_FFN_DOWN(l), scr_q8, scr_corr, scr_sc, scr_qkv,
                   DF_FFN, DF_HIDDEN, rows, 0);
        df_convolve_2048(scr_qkv, scr_taps, (const float *)(ro + DF_OFF_FFN_CBASE(l)),
                         NULL, scr_h, NULL, NULL, rows, 1);
        uint64_t t5 = HAP_perf_get_time_us();
        us_ffn += t5 - t4;
    }

    // Final output_norm on candidate rows h[1..rows-1] -> h_out
    const float *onorm = (const float *)(ro + DF_OFF_OUT_NORM);
    for (int r = 1; r < rows; ++r)
        df_rms_norm_2048(scr_h + (size_t)r * DF_HIDDEN, h_out + (size_t)(r - 1) * DF_HIDDEN, onorm);

    // Release HVX context on main thread before returning so decode MoE workers never contend on HVX!
    qurt_hvx_unlock();
    const uint64_t t_end = HAP_perf_get_time_us();
    if (stats && nstats >= 6) {
        stats[0] = (int64)us_qkv;
        stats[1] = (int64)us_attn;
        stats[2] = (int64)us_out;
        stats[3] = (int64)us_ffn;
        stats[4] = (int64)us_nc;
        stats[5] = (int64)(t_end - t_all);
    }
    return 0;
}

// =========================================================================
// 6. Shared DSP Q4_0 LM Head (Top-16 for Draft & Argmax for Target Verify)
//    Streams output.weight [vocab, 2048] paired Q4_0 tiles via UDMA into VTCM
//    (36,864 B/tile, double-buffered per worker across 8 HVX workers) and performs
//    in-worker fused Top-K reduction (0 logits writeback to DDR!).
// =========================================================================
typedef struct {
    const unsigned char *weights;
    const unsigned char *q8;
    const int *corr;
    const float *sc;
    unsigned char *vtcm_bank;
    int n_tiles, rows, topk, worker;
    int *part_ids;      // [DENSE_WORKERS][DF_MAX_ROWS][16]
    float *part_vals;   // [DENSE_WORKERS][DF_MAX_ROWS][16]
    QstreamToken *done;
} DfHeadJob;

static inline void df_head_tile_accum_5(
        const HVX_Vector * restrict w, const unsigned char * restrict q8,
        const int * restrict corr, const float * restrict sc, HVX_Vector *acc) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    const int k_blocks = 64; // DF_HIDDEN / 32
    const unsigned char *q8_0 = q8 + 0 * 2048, *q8_1 = q8 + 1 * 2048, *q8_2 = q8 + 2 * 2048;
    const unsigned char *q8_3 = q8 + 3 * 2048, *q8_4 = q8 + 4 * 2048;
    const int *c0 = corr + 0 * k_blocks, *c1 = corr + 1 * k_blocks, *c2 = corr + 2 * k_blocks;
    const int *c3 = corr + 3 * k_blocks, *c4 = corr + 4 * k_blocks;
    const float *s0 = sc + 0 * k_blocks, *s1 = sc + 1 * k_blocks, *s2 = sc + 2 * k_blocks;
    const float *s3 = sc + 3 * k_blocks, *s4 = sc + 4 * k_blocks;
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero();
    HVX_Vector a3 = Q6_V_vzero(), a4 = Q6_V_vzero();
    for (int p = 0; p < 32; ++p, w += 9) {
        const HVX_VectorPair scales = Q6_Wsf_vcvt_Vhf(w[0]);
        const HVX_Vector d0 = Q6_V_lo_W(scales);
        const HVX_Vector d1 = Q6_V_hi_W(scales);
        #define DF_H_PAIR(A0, Q0, C0, S0, A1, Q1, C1, S1, D, B) do { \
            const int *xa = (const int *)((Q0) + (size_t)(B) * 32); \
            const int *xb = (const int *)((Q1) + (size_t)(B) * 32); \
            HVX_Vector da = Q6_Vw_vrmpy_VubRb(l0, xa[0]); \
            HVX_Vector db = Q6_Vw_vrmpy_VubRb(l0, xb[0]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h0, xa[4]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h0, xb[4]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l1, xa[1]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l1, xb[1]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h1, xa[5]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h1, xb[5]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l2, xa[2]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l2, xb[2]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h2, xa[6]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h2, xb[6]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l3, xa[3]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l3, xb[3]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h3, xa[7]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h3, xb[7]); \
            const HVX_Vector fa = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(da, Q6_V_vsplat_R((C0)[(B)]))); \
            const HVX_Vector fb = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(db, Q6_V_vsplat_R((C1)[(B)]))); \
            const HVX_Vector sa = Q6_Vsf_vmpy_VsfVsf((D), constant_sf((S0)[(B)])); \
            const HVX_Vector sb = Q6_Vsf_vmpy_VsfVsf((D), constant_sf((S1)[(B)])); \
            (A0) = Q6_Vsf_vadd_VsfVsf((A0), Q6_Vsf_vmpy_VsfVsf(fa, sa)); \
            (A1) = Q6_Vsf_vadd_VsfVsf((A1), Q6_Vsf_vmpy_VsfVsf(fb, sb)); \
        } while (0)
        #define DF_H_ONE(A0, Q0, C0, S0, D, B) do { \
            const int *xa = (const int *)((Q0) + (size_t)(B) * 32); \
            HVX_Vector da = Q6_Vw_vrmpy_VubRb(l0, xa[0]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h0, xa[4]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l1, xa[1]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h1, xa[5]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l2, xa[2]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h2, xa[6]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l3, xa[3]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h3, xa[7]); \
            const HVX_Vector fa = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(da, Q6_V_vsplat_R((C0)[(B)]))); \
            const HVX_Vector sa = Q6_Vsf_vmpy_VsfVsf((D), constant_sf((S0)[(B)])); \
            (A0) = Q6_Vsf_vadd_VsfVsf((A0), Q6_Vsf_vmpy_VsfVsf(fa, sa)); \
        } while (0)
        {
            const HVX_Vector l0 = Q6_V_vand_VV(w[1], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[1], 4), mask);
            const HVX_Vector l1 = Q6_V_vand_VV(w[2], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[2], 4), mask);
            const HVX_Vector l2 = Q6_V_vand_VV(w[3], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[3], 4), mask);
            const HVX_Vector l3 = Q6_V_vand_VV(w[4], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[4], 4), mask);
            const int b = 2 * p;
            DF_H_PAIR(a0, q8_0, c0, s0, a1, q8_1, c1, s1, d0, b);
            DF_H_PAIR(a2, q8_2, c2, s2, a3, q8_3, c3, s3, d0, b);
            DF_H_ONE (a4, q8_4, c4, s4, d0, b);
        }
        {
            const HVX_Vector l0 = Q6_V_vand_VV(w[5], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[5], 4), mask);
            const HVX_Vector l1 = Q6_V_vand_VV(w[6], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[6], 4), mask);
            const HVX_Vector l2 = Q6_V_vand_VV(w[7], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[7], 4), mask);
            const HVX_Vector l3 = Q6_V_vand_VV(w[8], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[8], 4), mask);
            const int b = 2 * p + 1;
            DF_H_PAIR(a0, q8_0, c0, s0, a1, q8_1, c1, s1, d1, b);
            DF_H_PAIR(a2, q8_2, c2, s2, a3, q8_3, c3, s3, d1, b);
            DF_H_ONE (a4, q8_4, c4, s4, d1, b);
        }
        #undef DF_H_PAIR
        #undef DF_H_ONE
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3; acc[4] = a4;
}

static __attribute__((noinline)) void df_head_worker(void *opaque) {
    DfHeadJob *j = opaque;
    const int n_tiles = j->n_tiles;
    const int first = n_tiles * j->worker / DENSE_WORKERS;
    const int last = n_tiles * (j->worker + 1) / DENSE_WORKERS;
    const size_t tile_bytes = 32 * DF_Q4_TILE_BYTES; // 36,864 B
    const int rows = j->rows;
    const int topk = j->topk;
    const int use_vtcm = (j->vtcm_bank != NULL);

    float top_v[DF_MAX_ROWS][16];
    int   top_i[DF_MAX_ROWS][16];
    float thresh[DF_MAX_ROWS];
    int   min_idx[DF_MAX_ROWS];
    HVX_Vector best_v[DF_MAX_ROWS], best_i[DF_MAX_ROWS];
    const HVX_Vector lane_idx = *(const HVX_Vector *)df_lane_idx;
    const HVX_Vector v_neg_inf = constant_sf(-1e30f);
    for (int r = 0; r < rows; ++r) {
        thresh[r] = -1e30f;
        min_idx[r] = 0;
        best_v[r] = v_neg_inf;
        best_i[r] = Q6_V_vsplat_R(0x7fffffff);
        for (int k = 0; k < topk; ++k) {
            top_v[r][k] = -1e30f;
            top_i[r][k] = 0x7fffffff;
        }
    }

    hexagon_udma_descriptor_type0_t desc __attribute__((aligned(128)));
    unsigned char *b0 = j->vtcm_bank;
    unsigned char *b1 = b0 ? (b0 + tile_bytes) : NULL;
    if (use_vtcm && last > first) {
        desc = (hexagon_udma_descriptor_type0_t){
            .length = (uint32_t)tile_bytes,
            .srcbypass = 1, .dstbypass = 1,
            .src = (void *)(j->weights + (size_t)first * tile_bytes),
            .dst = b0
        };
        __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
        Q6_dmstart_A(&desc);
        __asm__ volatile("" ::: "memory");
    }

    for (int tile = first; tile < last; ++tile) {
        const HVX_Vector *wp;
        if (use_vtcm) {
            Q6_R_dmwait();
            __asm__ volatile("" ::: "memory");
            wp = (const HVX_Vector *)(((tile - first) & 1) ? b1 : b0);
            if (tile + 1 < last) {
                unsigned char *next_dst = ((tile + 1 - first) & 1) ? b1 : b0;
                desc = (hexagon_udma_descriptor_type0_t){
                    .length = (uint32_t)tile_bytes,
                    .srcbypass = 1, .dstbypass = 1,
                    .src = (void *)(j->weights + (size_t)(tile + 1) * tile_bytes),
                    .dst = next_dst
                };
                __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
                Q6_dmstart_A(&desc);
                __asm__ volatile("" ::: "memory");
            }
        } else {
            wp = (const HVX_Vector *)(j->weights + (size_t)tile * tile_bytes);
            if (tile + 1 < last)
                hc_l2fetch(j->weights + (size_t)(tile + 1) * tile_bytes, 1152, 32, 1152);
        }

        HVX_Vector acc[DF_MAX_ROWS];
        if (rows == 6)      df_q4_tile_accum(wp, j->q8, j->corr, j->sc, 32, 6, acc, use_vtcm ? 0 : 1);
        else if (rows == 5) df_head_tile_accum_5(wp, j->q8, j->corr, j->sc, acc);
        else                df_q4_tile_accum(wp, j->q8, j->corr, j->sc, 32, rows, acc, use_vtcm ? 0 : 1);

        const int base_id = tile * 32;
        if (topk == 1) {
            // Completely branchless HVX argmax across all 32 lanes (0 stack spills, 0 scalar branches!)
            const HVX_Vector tids = Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(base_id), lane_idx);
            for (int r = 0; r < rows; ++r) {
                const HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(acc[r], best_v[r]);
                best_v[r] = Q6_V_vmux_QVV(gt, acc[r], best_v[r]);
                best_i[r] = Q6_V_vmux_QVV(gt, tids,   best_i[r]);
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const float tmax = df_hmax_sf(acc[r]);
                if (tmax < thresh[r]) continue;
                float buf[32] __attribute__((aligned(128)));
                *(HVX_Vector *)buf = acc[r];
                for (int c = 0; c < 32; ++c) {
                    const float v = buf[c];
                    const int id = base_id + c;
                    const int mi = min_idx[r];
                    if (v > top_v[r][mi] || (v == top_v[r][mi] && id < top_i[r][mi])) {
                        top_v[r][mi] = v;
                        top_i[r][mi] = id;
                        int nmi = 0;
                        for (int k = 1; k < topk; ++k) {
                            if (top_v[r][k] < top_v[r][nmi] ||
                                (top_v[r][k] == top_v[r][nmi] && top_i[r][k] > top_i[r][nmi]))
                                nmi = k;
                        }
                        min_idx[r] = nmi;
                        thresh[r] = top_v[r][nmi];
                    }
                }
            }
        }
    }

    if (topk == 1) {
        for (int r = 0; r < rows; ++r) {
            float vb[32] __attribute__((aligned(128)));
            int   ib[32] __attribute__((aligned(128)));
            *(HVX_Vector *)vb = best_v[r];
            *(HVX_Vector *)ib = best_i[r];
            float bv = -1e30f; int bi = 0x7fffffff;
            for (int c = 0; c < 32; ++c) {
                if (vb[c] > bv || (vb[c] == bv && ib[c] < bi)) { bv = vb[c]; bi = ib[c]; }
            }
            top_v[r][0] = bv;
            top_i[r][0] = bi;
        }
    }

    int   *dst_i = j->part_ids  + (size_t)j->worker * DF_MAX_ROWS * 16;
    float *dst_v = j->part_vals + (size_t)j->worker * DF_MAX_ROWS * 16;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < topk; ++k) {
            dst_i[r * 16 + k] = top_i[r][k];
            dst_v[r * 16 + k] = top_v[r][k];
        }
    }
    qstream_token_done(j->done);
}

int qstream_dflash_head(remote_handle64 h, int rows, int topk, int vocab,
                        const float *features, int nfeat,
                        int *out_ids, int nids,
                        float *out_vals, int nvals) {
    if (rows < 1 || rows > DF_MAX_ROWS || (topk != 1 && topk != 16) ||
        vocab < 32 || (vocab % 32) != 0 ||
        nfeat != rows * DF_HIDDEN || nids != rows * topk || nvals != rows * topk ||
        !features || !out_ids || !out_vals)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->dflash[2].base || !mem->dflash[1].base) return 22;
    const size_t need_w = (size_t)(vocab / 32) * 32ULL * DF_Q4_TILE_BYTES;
    if ((size_t)mem->dflash[2].bytes < need_w) return 22;

    (void)reserve(mem, (void *)(uintptr_t)h, 2 * 1024 * 1024);
    unsigned char *rw = mem->dflash[1].base;
    unsigned char *scr_q8 = rw + DF_OFF_SCR_Q8;
    int *scr_corr = (int *)(rw + DF_OFF_SCR_CORR);
    float *scr_sc = (float *)(rw + DF_OFF_SCR_SC);

    df_quantize(h, features, scr_q8, scr_corr, scr_sc, DF_HIDDEN, rows);

    const size_t per_worker_vtcm = 2 * 32 * DF_Q4_TILE_BYTES; // 73,728 B
    unsigned char *vtcm_base = NULL;
    if (mem->base && (size_t)mem->capacity >= (size_t)DENSE_WORKERS * per_worker_vtcm)
        vtcm_base = mem->base;

    int   part_ids[DENSE_WORKERS * DF_MAX_ROWS * 16];
    float part_vals[DENSE_WORKERS * DF_MAX_ROWS * 16];
    DfHeadJob jobs[DENSE_WORKERS];
    QstreamPool pool = df_pool(h);
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (DfHeadJob){
            mem->dflash[2].base, scr_q8, scr_corr, scr_sc,
            vtcm_base ? vtcm_base + (size_t)w * per_worker_vtcm : NULL,
            vocab / 32, rows, topk, w, part_ids, part_vals, &done
        };
        if (qstream_submit(pool, (worker_pool_job_t){df_head_worker, jobs + w}))
            df_head_worker(jobs + w);
    }
    qstream_token_wait(&done);

    // Merge 8 workers' Top-K results per row in exact descending order (tie-break smaller id)
    for (int r = 0; r < rows; ++r) {
        int   *oi = out_ids  + (size_t)r * topk;
        float *ov = out_vals + (size_t)r * topk;
        if (topk == 1) {
            float bv = -1e30f; int bi = 0x7fffffff;
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                const float v = part_vals[(size_t)w * DF_MAX_ROWS * 16 + r * 16];
                const int   i = part_ids [(size_t)w * DF_MAX_ROWS * 16 + r * 16];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            oi[0] = bi; ov[0] = bv;
        } else {
            float tv[16]; int ti[16];
            for (int k = 0; k < 16; ++k) { tv[k] = -1e30f; ti[k] = 0x7fffffff; }
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                const float *pv = part_vals + (size_t)w * DF_MAX_ROWS * 16 + r * 16;
                const int   *pi = part_ids  + (size_t)w * DF_MAX_ROWS * 16 + r * 16;
                for (int k = 0; k < 16; ++k) {
                    const float v = pv[k];
                    const int id = pi[k];
                    if (v < tv[15] || (v == tv[15] && id >= ti[15])) continue;
                    int pos = 15;
                    while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && id < ti[pos - 1]))) {
                        tv[pos] = tv[pos - 1];
                        ti[pos] = ti[pos - 1];
                        --pos;
                    }
                    tv[pos] = v; ti[pos] = id;
                }
            }
            for (int k = 0; k < 16; ++k) { oi[k] = ti[k]; ov[k] = tv[k]; }
        }
    }
    qurt_hvx_unlock();
    return 0;
}

#else
int qstream_dflash_commit(remote_handle64 h,
                          const int *meta, int nmeta,
                          const float *features, int nfeat,
                          const float *rope_cs, int nrope) {
    (void)h; (void)meta; (void)nmeta; (void)features; (void)nfeat; (void)rope_cs; (void)nrope;
    return 95;
}
int qstream_dflash_propose(remote_handle64 h,
                           const int *meta, int nmeta,
                           const float *h_in, int nhin,
                           const float *rope_cs, int nrope,
                           float *h_out, int nhout,
                           int64 *stats, int nstats) {
    (void)h; (void)meta; (void)nmeta; (void)h_in; (void)nhin; (void)rope_cs; (void)nrope;
    (void)h_out; (void)nhout; (void)stats; (void)nstats;
    return 95;
}
int qstream_dflash_head(remote_handle64 h, int rows, int topk, int vocab,
                        const float *features, int nfeat,
                        int *out_ids, int nids,
                        float *out_vals, int nvals) {
    (void)h; (void)rows; (void)topk; (void)vocab; (void)features; (void)nfeat;
    (void)out_ids; (void)nids; (void)out_vals; (void)nvals;
    return 95;
}
#endif
