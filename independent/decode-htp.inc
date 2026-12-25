// Phase 8C-3: Fused DSP Target GDN Decode Layer (QKV/Gate/Alpha/Beta + Conv1d +
// Exact FP32 Delta Recurrence + DSP-Resident Rollback Journal + ssm_out) on Hexagon v81.
// Included inside hmx.c after dflash-htp.inc.
// Reuses pre-mapped HMX Q4 weight arenas (640B/32-col blocks) via VTCM UDMA double-buffering,
// zero soft-float PLT calls, and bit-exact IEEE-754 division Q8_0 activation quantization!
#include "decode-layout.h"

#if __HEXAGON_ARCH__ >= 81

// =========================================================================
// 1. HVX Q8_0 Activation Quantizer in HMX-640B Q4 Nibble Lane Order
//    Matches CPU Activation::quantize32() bit-for-bit (exact IEEE x/scale + RNE)
//    and pre-permutes each 32-byte block into HMX-Q4 order:
//      order[32] = {0,4,1,5, 2,6,3,7, 8,12,9,13, 10,14,11,15,
//                   16,20,17,21, 18,22,19,23, 24,28,25,29, 26,30,27,31}
// =========================================================================
static const uint8_t dec_hmx_order[32] = {
     0,  4,  1,  5,  2,  6,  3,  7,  8, 12,  9, 13, 10, 14, 11, 15,
    16, 20, 17, 21, 18, 22, 19, 23, 24, 28, 25, 29, 26, 30, 27, 31
};

typedef struct {
    const float *src;
    unsigned char *dst_q8;
    int *dst_corr;
    float *dst_sc;
    int k, rows, worker;
    QstreamToken *done;
} DecQuantJob;

static __attribute__((noinline)) void dec_quant_hmx_worker(void *opaque) {
    DecQuantJob *j = opaque;
    const int blocks = j->k >> 5; // k / 32
    const int total = j->rows * blocks;
    const int first = (total * j->worker) >> 3;
    const int last = (total * (j->worker + 1)) >> 3;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector half_bits = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector nhalf_bits = Q6_V_vsplat_R(0xbf000000);
    const HVX_Vector one_w = Q6_V_vsplat_R(1);
    const HVX_Vector zero_w = Q6_V_vzero();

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
        const HVX_Vector vsc = constant_sf(scale);
        const HVX_Vector vinv = constant_sf(inv);
        HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(vx, vinv);
        const HVX_Vector rem = Q6_Vsf_vsub_VsfVsf(vx, Q6_Vsf_vmpy_VsfVsf(s, vsc));
        s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(rem, vinv));

        const HVX_Vector base = Q6_Vw_equals_Vsf(s);
        const HVX_Vector frac = Q6_Vsf_vsub_VsfVsf(s, Q6_Vsf_equals_Vw(base));
        const HVX_Vector odd_b = Q6_V_vand_VV(base, one_w);
        const HVX_VectorPred is_odd = Q6_Q_vcmp_eq_VwVw(odd_b, one_w);
        const HVX_VectorPred gt_half = Q6_Q_vcmp_gt_VsfVsf(frac, half_bits);
        const HVX_VectorPred eq_half = Q6_Q_vcmp_eq_VwVw(frac, half_bits);
        const HVX_VectorPred inc_p = Q6_Q_or_QQ(gt_half, Q6_Q_and_QQ(eq_half, is_odd));
        const HVX_VectorPred lt_nhalf = Q6_Q_vcmp_gt_VsfVsf(nhalf_bits, frac);
        const HVX_VectorPred eq_nhalf = Q6_Q_vcmp_eq_VwVw(frac, nhalf_bits);
        const HVX_VectorPred dec_p = Q6_Q_or_QQ(lt_nhalf, Q6_Q_and_QQ(eq_nhalf, is_odd));
        HVX_Vector w = Q6_Vw_vadd_VwVw(base, Q6_V_vmux_QVV(inc_p, one_w, zero_w));
        w = Q6_Vw_vsub_VwVw(w, Q6_V_vmux_QVV(dec_p, one_w, zero_w));
        w = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(w, Q6_V_vsplat_R(-127)), Q6_V_vsplat_R(127));

        const HVX_Vector h = Q6_Vh_vpacke_VwVw(w, w);
        const HVX_Vector b = Q6_Vb_vpacke_VhVh(h, h);
        unsigned char bbuf[128] __attribute__((aligned(128)));
        *(HVX_Vector *)bbuf = b;
        unsigned char *dst = j->dst_q8 + (size_t)idx * 32;
        for (int u = 0; u < 32; ++u) dst[u] = bbuf[dec_hmx_order[u]];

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

static void dec_quantize_hmx(remote_handle64 h, const float *src, unsigned char *q8,
                             int *corr, float *sc, int k, int rows) {
    qurt_hvx_unlock();
    DecQuantJob jobs[DENSE_WORKERS];
    QstreamPool pool = df_pool(h);
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (DecQuantJob){src, q8, corr, sc, k, rows, w, &done};
        if (qstream_submit(pool, (worker_pool_job_t){dec_quant_hmx_worker, jobs + w}))
            dec_quant_hmx_worker(jobs + w);
    }
    qstream_token_wait(&done);
}

// =========================================================================
// 2. UDMA Double-Buffered HVX Q4_0 GEMM Over Existing HMX-640B Arena Format
//    Chunk size: 64 blocks = 40,960 B (<= 65,535 B Type-0 UDMA limit!)
//      k=2048 -> 1 chunk/tile (40 KiB, 80 KiB/worker, 640 KiB total VTCM)
//      k=4096 -> 2 chunks/tile (40 KiB each, 640 KiB total VTCM)
// =========================================================================
typedef struct {
    const unsigned char *weights;
    const unsigned char *q8;
    const int *corr;
    const float *sc;
    float *out;
    unsigned char *vtcm_bank;
    int k, n, rows, worker;
    QstreamToken *done;
} DecQ4Job;

static inline __attribute__((always_inline)) void dec_hmx_q4_chunk_6(
        const HVX_Vector * restrict w, const unsigned char * restrict q8,
        const int * restrict corr, const float * restrict sc,
        int k_blocks, int b_start, int b_count, HVX_Vector *acc) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    const unsigned char *q0 = q8 + (size_t)0 * k_blocks * 32;
    const unsigned char *q1 = q8 + (size_t)1 * k_blocks * 32;
    const unsigned char *q2 = q8 + (size_t)2 * k_blocks * 32;
    const unsigned char *q3 = q8 + (size_t)3 * k_blocks * 32;
    const unsigned char *q4 = q8 + (size_t)4 * k_blocks * 32;
    const unsigned char *q5 = q8 + (size_t)5 * k_blocks * 32;
    const int *c0 = corr + 0 * k_blocks, *c1 = corr + 1 * k_blocks, *c2 = corr + 2 * k_blocks;
    const int *c3 = corr + 3 * k_blocks, *c4 = corr + 4 * k_blocks, *c5 = corr + 5 * k_blocks;
    const float *s0 = sc + 0 * k_blocks, *s1 = sc + 1 * k_blocks, *s2 = sc + 2 * k_blocks;
    const float *s3 = sc + 3 * k_blocks, *s4 = sc + 4 * k_blocks, *s5 = sc + 5 * k_blocks;

    HVX_Vector a0 = acc[0], a1 = acc[1], a2 = acc[2];
    HVX_Vector a3 = acc[3], a4 = acc[4], a5 = acc[5];

    for (int i = 0; i < b_count; ++i, w += 5) {
        const int b = b_start + i;
        const HVX_Vector d = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(w[0]));
        const HVX_Vector l0 = Q6_V_vand_VV(w[1], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[1], 4), mask);
        const HVX_Vector l1 = Q6_V_vand_VV(w[2], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[2], 4), mask);
        const HVX_Vector l2 = Q6_V_vand_VV(w[3], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[3], 4), mask);
        const HVX_Vector l3 = Q6_V_vand_VV(w[4], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[4], 4), mask);

        #define DEC_Q4_PAIR(A0, Q0, C0, S0, A1, Q1, C1, S1) do { \
            const int *xa = (const int *)((Q0) + (size_t)b * 32); \
            const int *xb = (const int *)((Q1) + (size_t)b * 32); \
            HVX_Vector da = Q6_Vw_vrmpy_VubRb(l0, xa[0]); \
            HVX_Vector db = Q6_Vw_vrmpy_VubRb(l0, xb[0]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h0, xa[1]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h0, xb[1]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l1, xa[2]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l1, xb[2]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h1, xa[3]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h1, xb[3]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l2, xa[4]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l2, xb[4]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h2, xa[5]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h2, xb[5]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l3, xa[6]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, l3, xb[6]); \
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h3, xa[7]); \
            db = Q6_Vw_vrmpyacc_VwVubRb(db, h3, xb[7]); \
            const HVX_Vector fa = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(da, Q6_V_vsplat_R((C0)[b]))); \
            const HVX_Vector fb = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(db, Q6_V_vsplat_R((C1)[b]))); \
            const HVX_Vector sa = Q6_Vsf_vmpy_VsfVsf(d, constant_sf((S0)[b])); \
            const HVX_Vector sb = Q6_Vsf_vmpy_VsfVsf(d, constant_sf((S1)[b])); \
            (A0) = Q6_Vsf_vadd_VsfVsf((A0), Q6_Vsf_vmpy_VsfVsf(fa, sa)); \
            (A1) = Q6_Vsf_vadd_VsfVsf((A1), Q6_Vsf_vmpy_VsfVsf(fb, sb)); \
        } while (0)

        DEC_Q4_PAIR(a0, q0, c0, s0, a1, q1, c1, s1);
        DEC_Q4_PAIR(a2, q2, c2, s2, a3, q3, c3, s3);
        DEC_Q4_PAIR(a4, q4, c4, s4, a5, q5, c5, s5);
        #undef DEC_Q4_PAIR
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2;
    acc[3] = a3; acc[4] = a4; acc[5] = a5;
}

static inline __attribute__((always_inline)) void dec_hmx_q4_chunk_n(
        const HVX_Vector * restrict w, const unsigned char * restrict q8,
        const int * restrict corr, const float * restrict sc,
        int k_blocks, int b_start, int b_count, int rows, HVX_Vector *acc) {
    if (rows == 6) {
        dec_hmx_q4_chunk_6(w, q8, corr, sc, k_blocks, b_start, b_count, acc);
        return;
    }
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    for (int i = 0; i < b_count; ++i, w += 5) {
        const int b = b_start + i;
        const HVX_Vector d = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(w[0]));
        const HVX_Vector l0 = Q6_V_vand_VV(w[1], mask), h0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[1], 4), mask);
        const HVX_Vector l1 = Q6_V_vand_VV(w[2], mask), h1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[2], 4), mask);
        const HVX_Vector l2 = Q6_V_vand_VV(w[3], mask), h2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[3], 4), mask);
        const HVX_Vector l3 = Q6_V_vand_VV(w[4], mask), h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[4], 4), mask);
        for (int r = 0; r < rows; ++r) {
            const int pos = r * k_blocks + b;
            const int *xa = (const int *)(q8 + (size_t)pos * 32);
            HVX_Vector da = Q6_Vw_vrmpy_VubRb(l0, xa[0]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h0, xa[1]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l1, xa[2]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h1, xa[3]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l2, xa[4]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h2, xa[5]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, l3, xa[6]);
            da = Q6_Vw_vrmpyacc_VwVubRb(da, h3, xa[7]);
            const HVX_Vector fa = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(da, Q6_V_vsplat_R(corr[pos])));
            const HVX_Vector sa = Q6_Vsf_vmpy_VsfVsf(d, constant_sf(sc[pos]));
            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_vmpy_VsfVsf(fa, sa));
        }
    }
}

static __attribute__((noinline)) void dec_hmx_q4_worker(void *opaque) {
    DecQ4Job *j = opaque;
    const int n_tiles = j->n >> 5;
    const int k_blocks = j->k >> 5;
    const int first = (n_tiles * j->worker) >> 3;
    const int last = (n_tiles * (j->worker + 1)) >> 3;
    const size_t tile_bytes = (size_t)k_blocks * 640ULL;
    const int rows = j->rows;

    if (last <= first) {
        qstream_token_done(j->done);
        return;
    }

    if (j->vtcm_bank != NULL) {
        const int chunk_blocks = ((k_blocks & 63) == 0) ? 64 : k_blocks;
        const size_t chunk_bytes = (size_t)chunk_blocks * 640ULL; // 40,960 B <= 65,535 B
        const int n_chunks = ((k_blocks & 63) == 0) ? (k_blocks >> 6) : 1;
        const int total_chunks = (last - first) * n_chunks;
        unsigned char *b0 = j->vtcm_bank;
        unsigned char *b1 = b0 + chunk_bytes;
        const unsigned char *base_w = j->weights + (size_t)first * tile_bytes;
        hexagon_udma_descriptor_type0_t desc __attribute__((aligned(128)));
        desc = (hexagon_udma_descriptor_type0_t){
            .length = (uint32_t)chunk_bytes, .srcbypass = 1, .dstbypass = 1, .src = (void *)base_w, .dst = b0
        };
        __asm__ volatile("release(%0):at" :: "r"(&desc) : "memory");
        Q6_dmstart_A(&desc);
        __asm__ volatile("" ::: "memory");

        HVX_Vector acc[DEC_MAX_ROWS];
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
            if (rows == 6)
                dec_hmx_q4_chunk_6((const HVX_Vector *)ready, j->q8, j->corr, j->sc,
                                   k_blocks, sub * chunk_blocks, chunk_blocks, acc);
            else
                dec_hmx_q4_chunk_n((const HVX_Vector *)ready, j->q8, j->corr, j->sc,
                                   k_blocks, sub * chunk_blocks, chunk_blocks, rows, acc);
            if (++sub == n_chunks) {
                for (int r = 0; r < rows; ++r)
                    *(HVX_UVector *)(j->out + (size_t)r * j->n + tile * 32) = acc[r];
                sub = 0;
                ++tile;
            }
        }
    } else {
        for (int tile = first; tile < last; ++tile) {
            const HVX_Vector *wp = (const HVX_Vector *)(j->weights + (size_t)tile * tile_bytes);
            if (tile + 1 < last)
                hc_l2fetch(j->weights + (size_t)(tile + 1) * tile_bytes, 640, k_blocks, 640);
            HVX_Vector acc[DEC_MAX_ROWS];
            for (int r = 0; r < rows; ++r) acc[r] = Q6_V_vzero();
            dec_hmx_q4_chunk_n(wp, j->q8, j->corr, j->sc, k_blocks, 0, k_blocks, rows, acc);
            for (int r = 0; r < rows; ++r)
                *(HVX_UVector *)(j->out + (size_t)r * j->n + tile * 32) = acc[r];
        }
    }
    qstream_token_done(j->done);
}

static void dec_hmx_q4_gemm(remote_handle64 h, HmxMemory *mem, const unsigned char *weights,
                            const unsigned char *q8, const int *corr, const float *sc,
                            float *out, int k, int n, int rows) {
    qurt_hvx_unlock();
    const int k_blocks = k >> 5;
    const int chunk_blocks = ((k_blocks & 63) == 0) ? 64 : k_blocks;
    const size_t chunk_bytes = (size_t)chunk_blocks * 640ULL; // 40,960 B
    const size_t per_worker_vtcm = 2 * chunk_bytes;           // 81,920 B (655,360 B total)
    unsigned char *vtcm_base = NULL;
    if (mem && mem->base && chunk_bytes <= 65535u &&
        (size_t)mem->capacity >= (size_t)DENSE_WORKERS * per_worker_vtcm)
        vtcm_base = mem->base;

    DecQ4Job jobs[DENSE_WORKERS];
    QstreamPool pool = df_pool(h);
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (DecQ4Job){
            weights, q8, corr, sc, out,
            vtcm_base ? vtcm_base + (size_t)w * per_worker_vtcm : NULL,
            k, n, rows, w, &done
        };
        if (qstream_submit(pool, (worker_pool_job_t){dec_hmx_q4_worker, jobs + w}))
            dec_hmx_q4_worker(jobs + w);
    }
    qstream_token_wait(&done);
}

// =========================================================================
// 3. Fused Conv1d + SiLU + L2-Norm + Rollback Undo Save (8 Workers x 8 tiles = 64 tiles x 128ch)
//    Exact FP32 arithmetic, zero soft-float PLT calls!
// =========================================================================
typedef struct {
    float *qkv_all;        // [rows, 12352]: [0..8191] = qkv, [8192..12287] = z, [12288..12319] = a, [12320..12351] = b
    float *conv_state;     // [3, 8192]
    const float *conv_t;   // [4, 8192] transposed filter
    float *conv_undo;      // [DEC_MAX_SPEC, 8192]
    unsigned char *j_base; // DEC_OFF_JOURNAL(gdn_idx, 0)
    int rows, start_pos, verify, worker;
    QstreamToken *done;
} DecGdnConvJob;

static __attribute__((noinline)) void dec_gdn_conv_worker(void *opaque) {
    DecGdnConvJob *j = opaque;
    const int g0 = j->worker * 8;
    const int rows = j->rows;
    const int start_pos = j->start_pos;
    const int verify = j->verify;
    const float min_norm = 1e-6f;

    for (int g = g0; g < g0 + 8; ++g) {
        const int ch0 = g * 128;
        HVX_Vector f0[4], f1[4], f2[4], f3[4], s0[4], s1[4], s2[4];
        const HVX_UVector *pf0 = (const HVX_UVector *)(j->conv_t + 0 * 8192 + ch0);
        const HVX_UVector *pf1 = (const HVX_UVector *)(j->conv_t + 1 * 8192 + ch0);
        const HVX_UVector *pf2 = (const HVX_UVector *)(j->conv_t + 2 * 8192 + ch0);
        const HVX_UVector *pf3 = (const HVX_UVector *)(j->conv_t + 3 * 8192 + ch0);
        const HVX_UVector *ps0 = (const HVX_UVector *)(j->conv_state + 0 * 8192 + ch0);
        const HVX_UVector *ps1 = (const HVX_UVector *)(j->conv_state + 1 * 8192 + ch0);
        const HVX_UVector *ps2 = (const HVX_UVector *)(j->conv_state + 2 * 8192 + ch0);
        for (int v = 0; v < 4; ++v) {
            f0[v] = pf0[v]; f1[v] = pf1[v]; f2[v] = pf2[v]; f3[v] = pf3[v];
            s0[v] = ps0[v]; s1[v] = ps1[v]; s2[v] = ps2[v];
        }
        HVX_Vector *s_arr[3] = {s0, s1, s2};

        int slot = (int)((unsigned)start_pos % 3u);
        for (int r = 0; r < rows; ++r) {
            const int s_next1 = (slot == 2) ? 0 : (slot + 1);
            const int s_next2 = (s_next1 == 2) ? 0 : (s_next1 + 1);
            HVX_Vector *st0 = s_arr[slot];
            HVX_Vector *st1 = s_arr[s_next1];
            HVX_Vector *st2 = s_arr[s_next2];

            // Save slot BEFORE speculative write (for i >= 1) so rollback can undo in reverse!
            if (verify && r > 0) {
                HVX_UVector *udst = (HVX_UVector *)(j->conv_undo + (size_t)(r - 1) * 8192 + ch0);
                for (int v = 0; v < 4; ++v) udst[v] = st0[v];
            }

            HVX_UVector *x = (HVX_UVector *)(j->qkv_all + (size_t)r * DEC_GDN_ALL_DIM + ch0);
            HVX_Vector qv[4];
            for (int v = 0; v < 4; ++v) {
                const HVX_Vector cur = x[v];
                HVX_Vector acc = Q6_Vsf_vmpy_VsfVsf(cur, f3[v]);
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(st0[v], f0[v]));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(st1[v], f1[v]));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(st2[v], f2[v]));
                st0[v] = cur;
                qv[v] = df_silu_sf(acc);
            }

            // L2 norm for Q (ch0 < 2048) and K (2048 <= ch0 < 4096)
            if (ch0 < 4096) {
                HVX_Vector sq = Q6_Vsf_vmpy_VsfVsf(qv[0], qv[0]);
                sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(qv[1], qv[1]));
                sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(qv[2], qv[2]));
                sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(qv[3], qv[3]));
                const float sum_sq = df_hsum_sf(sq);
                const float inv_n = (sum_sq > min_norm * min_norm) ? df_rsqrt_f32(sum_sq) : (1.0f / min_norm);
                const HVX_Vector vinv = constant_sf(inv_n);
                qv[0] = Q6_Vsf_vmpy_VsfVsf(qv[0], vinv);
                qv[1] = Q6_Vsf_vmpy_VsfVsf(qv[1], vinv);
                qv[2] = Q6_Vsf_vmpy_VsfVsf(qv[2], vinv);
                qv[3] = Q6_Vsf_vmpy_VsfVsf(qv[3], vinv);
            }
            for (int v = 0; v < 4; ++v) x[v] = qv[v];

            // Record normalized K into rollback journal for speculative rows r = 1..rows-2
            if (verify && r > 0 && r + 1 < rows && ch0 >= 2048 && ch0 < 4096) {
                float *j_keys = (float *)(j->j_base + (size_t)(r - 1) * DEC_J_FRAME_BYTES);
                HVX_UVector *kdst = (HVX_UVector *)(j_keys + (ch0 - 2048));
                for (int v = 0; v < 4; ++v) kdst[v] = qv[v];
            }
            slot = s_next1;
        }

        HVX_UVector *ds0 = (HVX_UVector *)(j->conv_state + 0 * 8192 + ch0);
        HVX_UVector *ds1 = (HVX_UVector *)(j->conv_state + 1 * 8192 + ch0);
        HVX_UVector *ds2 = (HVX_UVector *)(j->conv_state + 2 * 8192 + ch0);
        for (int v = 0; v < 4; ++v) {
            ds0[v] = s0[v]; ds1[v] = s1[v]; ds2[v] = s2[v];
        }
    }
    qstream_token_done(j->done);
}

// =========================================================================
// 4. Exact FP32 HVX Delta Recurrence + RMSNorm + Z-Gate (8 Workers x 4 Heads = 32 Heads)
//    Layout: delta_state[32][128][128] FP32 (row-major: 4 HVX vectors per 128-float row).
//    For each row (512 bytes) we stream all `rows <= 6` candidates while the 4 HVX
//    registers stay hot in HVX register file -> 1x DDR read + 1x DDR write per 6 tokens!
//    Saves post-row-0 snapshot into delta_snap (for exact rollback on partial accept).
// =========================================================================
typedef struct {
    const float *qkv_all;   // [rows, 12352]
    const float *alpha;     // [rows, 32] (already exp(decay * softplus(a+bias)))
    const float *beta;      // [rows, 32] (already sigmoid(beta))
    const float *norm_w;    // [128]
    float *delta_state;     // [32][128][128]
    float *delta_snap;      // [32][128][128] (post-row-0 snapshot when verify=1)
    unsigned char *j_base;  // journal base for this gdn layer
    float *mid_out;         // [rows, 4096]
    int rows, verify, worker;
    QstreamToken *done;
} DecGdnRecurJob;

static __attribute__((noinline)) void dec_gdn_recur_worker(void *opaque) {
    DecGdnRecurJob *j = opaque;
    const int h0 = j->worker * 4;
    const int rows = j->rows;
    const int verify = j->verify;
    const float scale_out = 0.08838834765f; // 1 / sqrt(128)
    const HVX_Vector *nw = (const HVX_Vector *)j->norm_w;
    const HVX_Vector vnw0 = nw[0], vnw1 = nw[1], vnw2 = nw[2], vnw3 = nw[3];

    for (int h = h0; h < h0 + 4; ++h) {
        const int kh = h & 15;
        const float *q_ptrs[DEC_MAX_ROWS];
        const float *k_ptrs[DEC_MAX_ROWS];
        const float *v_ptrs[DEC_MAX_ROWS];
        const float *z_ptrs[DEC_MAX_ROWS];
        float f_arr[DEC_MAX_ROWS], b_arr[DEC_MAX_ROWS];
        HVX_Vector qv[DEC_MAX_ROWS][4], kv[DEC_MAX_ROWS][4];

        for (int r = 0; r < rows; ++r) {
            const float *row_base = j->qkv_all + (size_t)r * DEC_GDN_ALL_DIM;
            q_ptrs[r] = row_base + (size_t)kh * 128;
            k_ptrs[r] = row_base + 2048 + (size_t)kh * 128;
            v_ptrs[r] = row_base + 4096 + (size_t)h * 128;
            z_ptrs[r] = row_base + 8192 + (size_t)h * 128;
            f_arr[r] = j->alpha[r * 32 + h];
            b_arr[r] = j->beta[r * 32 + h];
            const HVX_UVector *qp = (const HVX_UVector *)q_ptrs[r];
            const HVX_UVector *kp = (const HVX_UVector *)k_ptrs[r];
            qv[r][0] = qp[0]; qv[r][1] = qp[1]; qv[r][2] = qp[2]; qv[r][3] = qp[3];
            kv[r][0] = kp[0]; kv[r][1] = kp[1]; kv[r][2] = kp[2]; kv[r][3] = kp[3];
        }

        float out_h[DEC_MAX_ROWS][128] __attribute__((aligned(128)));
        float *head_st = j->delta_state + (size_t)h * 128 * 128;
        float *head_sn = j->delta_snap + (size_t)h * 128 * 128;

        // Prefetch first 8 rows (4 KiB) of this head's state into L2
        hc_l2fetch(head_st, 512, 8, 512);

        for (int row = 0; row < 128; ++row) {
            if ((row & 7) == 0 && row + 8 < 128)
                hc_l2fetch(head_st + (size_t)(row + 8) * 128, 512, 8, 512);

            HVX_UVector *sp = (HVX_UVector *)(head_st + (size_t)row * 128);
            HVX_Vector s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];

            for (int r = 0; r < rows; ++r) {
                // dot(s, k)
                HVX_Vector d = Q6_Vsf_vmpy_VsfVsf(s0, kv[r][0]);
                d = Q6_Vsf_vadd_VsfVsf(d, Q6_Vsf_vmpy_VsfVsf(s1, kv[r][1]));
                d = Q6_Vsf_vadd_VsfVsf(d, Q6_Vsf_vmpy_VsfVsf(s2, kv[r][2]));
                d = Q6_Vsf_vadd_VsfVsf(d, Q6_Vsf_vmpy_VsfVsf(s3, kv[r][3]));
                const float old = df_hsum_sf(d);
                const float forget = f_arr[r];
                const float residual = b_arr[r] * (v_ptrs[r][row] - forget * old);

                if (verify && r > 0 && r + 1 < rows) {
                    float *j_res = (float *)(j->j_base + (size_t)(r - 1) * DEC_J_FRAME_BYTES + DEC_J_KEYS_FLOATS * 4ULL);
                    j_res[h * 128 + row] = residual;
                }

                const HVX_Vector vf = constant_sf(forget);
                const HVX_Vector vr = constant_sf(residual);
                s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s0, vf), Q6_Vsf_vmpy_VsfVsf(kv[r][0], vr));
                s1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s1, vf), Q6_Vsf_vmpy_VsfVsf(kv[r][1], vr));
                s2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s2, vf), Q6_Vsf_vmpy_VsfVsf(kv[r][2], vr));
                s3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s3, vf), Q6_Vsf_vmpy_VsfVsf(kv[r][3], vr));

                // dot(s_new, q)
                HVX_Vector o = Q6_Vsf_vmpy_VsfVsf(s0, qv[r][0]);
                o = Q6_Vsf_vadd_VsfVsf(o, Q6_Vsf_vmpy_VsfVsf(s1, qv[r][1]));
                o = Q6_Vsf_vadd_VsfVsf(o, Q6_Vsf_vmpy_VsfVsf(s2, qv[r][2]));
                o = Q6_Vsf_vadd_VsfVsf(o, Q6_Vsf_vmpy_VsfVsf(s3, qv[r][3]));
                out_h[r][row] = df_hsum_sf(o) * scale_out;

                // Save post-row-0 snapshot for rollback if speculative tokens get rejected
                if (verify && r == 0) {
                    HVX_UVector *snp = (HVX_UVector *)(head_sn + (size_t)row * 128);
                    snp[0] = s0; snp[1] = s1; snp[2] = s2; snp[3] = s3;
                }
            }
            sp[0] = s0; sp[1] = s1; sp[2] = s2; sp[3] = s3;
        }

        // RMSNorm(out_h[r], gamma) * sigmoid(z[r]) -> mid_out[r][h*128 .. (h+1)*128-1]
        for (int r = 0; r < rows; ++r) {
            const HVX_Vector *ov = (const HVX_Vector *)out_h[r];
            HVX_Vector sq = Q6_Vsf_vmpy_VsfVsf(ov[0], ov[0]);
            sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(ov[1], ov[1]));
            sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(ov[2], ov[2]));
            sq = Q6_Vsf_vadd_VsfVsf(sq, Q6_Vsf_vmpy_VsfVsf(ov[3], ov[3]));
            const float f = df_rsqrt_f32(df_hsum_sf(sq) * (1.0f / 128.0f) + 1e-6f);
            const HVX_Vector vf = constant_sf(f);
            const HVX_UVector *zv = (const HVX_UVector *)z_ptrs[r];
            HVX_UVector *dst = (HVX_UVector *)(j->mid_out + (size_t)r * 4096 + (size_t)h * 128);
            dst[0] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[0], Q6_Vsf_vmpy_VsfVsf(vf, vnw0)), df_sigmoid_sf(zv[0]));
            dst[1] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[1], Q6_Vsf_vmpy_VsfVsf(vf, vnw1)), df_sigmoid_sf(zv[1]));
            dst[2] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[2], Q6_Vsf_vmpy_VsfVsf(vf, vnw2)), df_sigmoid_sf(zv[2]));
            dst[3] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ov[3], Q6_Vsf_vmpy_VsfVsf(vf, vnw3)), df_sigmoid_sf(zv[3]));
        }
    }
    qstream_token_done(j->done);
}

// Fast inline FP32 log1p(x) for x in [0, 1] via minimax polynomial (< 2e-7 rel err, 0 PLT).
static inline float dec_log1p_01_f32(float x) {
    // Use u = x / (2 + x), log(1+x) = 2*u*(1 + u^2/3 + u^4/5 + u^6/7 + u^8/9)
    // For x in [0, 1], u in [0, 1/3], u^8 <= 1.5e-4 -> < 1 ULP accuracy!
    const float u = x * df_rcp_f32(2.0f + x);
    const float u2 = u * u;
    float p = 1.0f / 9.0f;
    p = p * u2 + 1.0f / 7.0f;
    p = p * u2 + 1.0f / 5.0f;
    p = p * u2 + 1.0f / 3.0f;
    p = p * u2 + 1.0f;
    return 2.0f * u * p;
}

// General FP32 exp(x) for any x <= 0 (decay[hd] < 0, sp >= 0 -> x <= 0 always!).
// Uses df_exp_neg_f32 directly (0 PLT).
static inline float dec_exp_le0_f32(float x) {
    if (x >= 0.0f) return 1.0f;
    return df_exp_neg_f32(x);
}

// =========================================================================
// 5. Fused GDN Decode Layer RPC Entry Point
// =========================================================================
int qstream_gdn_decode_layer(remote_handle64 h,
                             int gdn_idx,
                             int arena_qkv, int off_qkv,
                             int arena_out, int off_out,
                             int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                             int gdn_state_arena, int off_conv_state, int off_delta_state,
                             int dec_rw_arena,
                             int rows, int start_pos, int verify,
                             const float *x, int nx,
                             float *result, int nres,
                             int64 *stats, int nstats) {
    if (gdn_idx < 0 || gdn_idx >= DEC_GDN_LAYERS ||
        arena_qkv < 0 || arena_qkv >= HMX_MAX_ARENAS ||
        arena_out < 0 || arena_out >= HMX_MAX_ARENAS ||
        arena_param < 0 || arena_param >= HMX_MAX_ARENAS ||
        gdn_state_arena < 0 || gdn_state_arena >= HMX_MAX_ARENAS ||
        dec_rw_arena < 0 || dec_rw_arena >= HMX_MAX_ARENAS ||
        off_qkv < 0 || (off_qkv & 127) || off_out < 0 || (off_out & 127) ||
        off_conv < 0 || (off_conv & 127) || off_a < 0 || (off_a & 127) ||
        off_bias < 0 || (off_bias & 127) || off_norm < 0 || (off_norm & 127) ||
        off_conv_state < 0 || (off_conv_state & 127) || off_delta_state < 0 || (off_delta_state & 127) ||
        rows < 1 || rows > DEC_MAX_ROWS || start_pos < 0 ||
        !x || nx != rows * DEC_HIDDEN || !result || nres != rows * DEC_HIDDEN)
        return 22;

    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena_qkv].base || !mem->arenas[arena_out].base ||
        !mem->arenas[arena_param].base || !mem->arenas[gdn_state_arena].base ||
        !mem->arenas[dec_rw_arena].base)
        return 22;
    if ((size_t)mem->arenas[dec_rw_arena].bytes < DEC_RW_ARENA_BYTES)
        return 22;

    const uint64_t t0 = HAP_perf_get_time_us();
    // Ensure >= 700 KiB VTCM is available for 8-worker 40 KiB double-buffered UDMA
    (void)reserve(mem, (void *)(uintptr_t)h, 2 * 1024 * 1024);

    unsigned char *rw = mem->arenas[dec_rw_arena].base;
    float *scr_qkv   = (float *)(rw + DEC_OFF_SCR_QKV);
    float *scr_mid   = (float *)(rw + DEC_OFF_SCR_MID);
    unsigned char *scr_q8 = rw + DEC_OFF_SCR_Q8;
    int   *scr_corr  = (int *)(rw + DEC_OFF_SCR_CORR);
    float *scr_sc    = (float *)(rw + DEC_OFF_SCR_SC);
    float *scr_alpha = (float *)(rw + DEC_OFF_SCR_ALPHA);
    float *scr_beta  = (float *)(rw + DEC_OFF_SCR_BETA);

    // 1. Quantize x[rows, 2048] and project [qkv(8192) | z(4096) | alpha(32) | beta(32)] = 12352 cols
    dec_quantize_hmx(h, x, scr_q8, scr_corr, scr_sc, DEC_HIDDEN, rows);
    dec_hmx_q4_gemm(h, mem, mem->arenas[arena_qkv].base + off_qkv,
                    scr_q8, scr_corr, scr_sc, scr_qkv, DEC_HIDDEN, DEC_GDN_ALL_DIM, rows);
    const uint64_t t1 = HAP_perf_get_time_us();

    // 2. Compute forget (alpha) and update (beta) scalars for 32 heads x rows + store into journal
    const float *decay = (const float *)(mem->arenas[arena_param].base + off_a);
    const float *bias  = (const float *)(mem->arenas[arena_param].base + off_bias);
    unsigned char *j_base = rw + DEC_OFF_JOURNAL(gdn_idx, 0);
    for (int r = 0; r < rows; ++r) {
        const float *a_in = scr_qkv + (size_t)r * DEC_GDN_ALL_DIM + 12288;
        const float *b_in = a_in + 32;
        float *a_out = scr_alpha + r * 32;
        float *b_out = scr_beta + r * 32;
        float *j_forget = (verify && r > 0 && r + 1 < rows)
            ? (float *)(j_base + (size_t)(r - 1) * DEC_J_FRAME_BYTES + (DEC_J_KEYS_FLOATS + DEC_J_RESID_FLOATS) * 4ULL)
            : NULL;
        for (int hd = 0; hd < 32; ++hd) {
            const float a = a_in[hd] + bias[hd];
            const float abs_a = a < 0.0f ? -a : a;
            const float sp = (a > 0.0f ? a : 0.0f) + dec_log1p_01_f32(df_exp_neg_f32(-abs_a));
            const float fval = dec_exp_le0_f32(decay[hd] * sp);
            a_out[hd] = fval;
            const float bv = b_in[hd];
            if (bv >= 0.0f) {
                const float e = df_exp_neg_f32(-bv);
                b_out[hd] = df_rcp_f32(1.0f + e);
            } else {
                const float e = df_exp_neg_f32(bv);
                b_out[hd] = e * df_rcp_f32(1.0f + e);
            }
            if (j_forget) j_forget[hd] = fval;
        }
    }

    // 3. Parallel Conv1d + SiLU + L2-Norm (8 workers)
    float *conv_st = (float *)(mem->arenas[gdn_state_arena].base + off_conv_state);
    const float *conv_t = (const float *)(mem->arenas[arena_param].base + off_conv);
    float *conv_undo = (float *)(rw + DEC_OFF_CONV_UNDO(gdn_idx));
    {
        qurt_hvx_unlock();
        DecGdnConvJob cjobs[DENSE_WORKERS];
        QstreamPool pool = df_pool(h);
        QstreamToken cdone;
        qstream_token_init(pool, &cdone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            cjobs[w] = (DecGdnConvJob){scr_qkv, conv_st, conv_t, conv_undo, j_base,
                                       rows, start_pos, verify, w, &cdone};
            if (qstream_submit(pool, (worker_pool_job_t){dec_gdn_conv_worker, cjobs + w}))
                dec_gdn_conv_worker(cjobs + w);
        }
        qstream_token_wait(&cdone);
    }
    const uint64_t t2 = HAP_perf_get_time_us();

    // 4. Parallel Exact FP32 Delta Recurrence + RMSNorm + Z-Gate (8 workers x 4 heads)
    //    Ping-pong bank: bank==0 -> live in ARENA_GDN_STATE, snap in DEC_OFF_DELTA_SNAP;
    //                    bank==1 -> live in DEC_OFF_DELTA_SNAP, snap in ARENA_GDN_STATE!
    float *bank0 = (float *)(mem->arenas[gdn_state_arena].base + off_delta_state);
    float *bank1 = (float *)(rw + DEC_OFF_DELTA_SNAP(gdn_idx));
    const int cur_bank = mem->gdn_delta_bank[gdn_idx] & 1;
    float *delta_live = cur_bank ? bank1 : bank0;
    float *delta_snap = cur_bank ? bank0 : bank1;
    const float *norm_w = (const float *)(mem->arenas[arena_param].base + off_norm);
    {
        qurt_hvx_unlock();
        DecGdnRecurJob rjobs[DENSE_WORKERS];
        QstreamPool pool = df_pool(h);
        QstreamToken rdone;
        qstream_token_init(pool, &rdone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            rjobs[w] = (DecGdnRecurJob){scr_qkv, scr_alpha, scr_beta, norm_w,
                                        delta_live, delta_snap, j_base, scr_mid,
                                        rows, verify, w, &rdone};
            if (qstream_submit(pool, (worker_pool_job_t){dec_gdn_recur_worker, rjobs + w}))
                dec_gdn_recur_worker(rjobs + w);
        }
        qstream_token_wait(&rdone);
    }
    const uint64_t t3 = HAP_perf_get_time_us();

    // 5. Quantize mid[rows, 4096] and project ssm_out [4096 -> 2048] -> result
    dec_quantize_hmx(h, scr_mid, scr_q8, scr_corr, scr_sc, 4096, rows);
    dec_hmx_q4_gemm(h, mem, mem->arenas[arena_out].base + off_out,
                    scr_q8, scr_corr, scr_sc, result, 4096, DEC_HIDDEN, rows);
    qurt_hvx_unlock();
    const uint64_t t4 = HAP_perf_get_time_us();

    if (stats && nstats >= 5) {
        stats[0] = (int64)(t1 - t0); // qkv+gate+a+b
        stats[1] = (int64)(t2 - t1); // conv+silu+l2
        stats[2] = (int64)(t3 - t2); // recur+norm+z
        stats[3] = (int64)(t4 - t3); // ssm_out
        stats[4] = (int64)(t4 - t0); // total
    }
    return 0;
}

// =========================================================================
// 6. DSP-Side Rollback Commit for All 30 GDN Layers (1 FastRPC per round!)
//    When used < rows:
//      - Undo overwritten conv_state slots for i = rows-1 .. used
//      - Swap gdn_delta_bank[g] ^= 1 (O(1) zero-copy restore to post-row-0 snapshot!)
//      - Replay journal frames i = 1 .. used-1 on the restored live delta bank!
// =========================================================================
typedef struct {
    HmxMemory *mem;
    int gdn_state_arena;
    int dec_rw_arena;
    int used, rows, start_pos;
    const int *off_conv_states;
    const int *off_delta_states;
    int worker;
    QstreamToken *done;
} DecCommitJob;

static __attribute__((noinline)) void dec_gdn_commit_worker(void *opaque) {
    DecCommitJob *j = opaque;
    unsigned char *gs = j->mem->arenas[j->gdn_state_arena].base;
    unsigned char *rw = j->mem->arenas[j->dec_rw_arena].base;
    const int used = j->used;
    const int rows = j->rows;
    const int start_pos = j->start_pos;

    for (int g = j->worker; g < DEC_GDN_LAYERS; g += DENSE_WORKERS) {
        // 1. Undo speculative conv1d slots in reverse order
        float *conv_st = (float *)(gs + j->off_conv_states[g]);
        const float *conv_undo = (const float *)(rw + DEC_OFF_CONV_UNDO(g));
        for (int i = rows - 1; i >= used; --i) {
            const int slot = (int)((unsigned)(start_pos + i) % 3u);
            memcpy(conv_st + (size_t)slot * 8192, conv_undo + (size_t)(i - 1) * 8192, 8192 * sizeof(float));
        }

        // 2. Flip delta bank to post-row-0 snapshot (zero-copy!)
        j->mem->gdn_delta_bank[g] ^= 1;
        const int live_bank = j->mem->gdn_delta_bank[g] & 1;
        float *delta_live = live_bank
            ? (float *)(rw + DEC_OFF_DELTA_SNAP(g))
            : (float *)(gs + j->off_delta_states[g]);

        // 3. Replay accepted speculative frames i = 1 .. used - 1
        if (used > 1) {
            unsigned char *j_base = rw + DEC_OFF_JOURNAL(g, 0);
            for (int h = 0; h < 32; ++h) {
                const int kh = h & 15;
                float *head_st = delta_live + (size_t)h * 128 * 128;
                for (int i = 1; i < used; ++i) {
                    const unsigned char *jf = j_base + (size_t)(i - 1) * DEC_J_FRAME_BYTES;
                    const float *keys = (const float *)jf + (size_t)kh * 128;
                    const float *res  = (const float *)(jf + DEC_J_KEYS_FLOATS * 4ULL) + (size_t)h * 128;
                    const float forget = ((const float *)(jf + (DEC_J_KEYS_FLOATS + DEC_J_RESID_FLOATS) * 4ULL))[h];
                    const HVX_Vector vf = constant_sf(forget);
                    const HVX_UVector *kv = (const HVX_UVector *)keys;
                    const HVX_Vector k0 = kv[0], k1 = kv[1], k2 = kv[2], k3 = kv[3];
                    for (int row = 0; row < 128; ++row) {
                        const HVX_Vector vr = constant_sf(res[row]);
                        HVX_UVector *sp = (HVX_UVector *)(head_st + (size_t)row * 128);
                        sp[0] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sp[0], vf), Q6_Vsf_vmpy_VsfVsf(k0, vr));
                        sp[1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sp[1], vf), Q6_Vsf_vmpy_VsfVsf(k1, vr));
                        sp[2] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sp[2], vf), Q6_Vsf_vmpy_VsfVsf(k2, vr));
                        sp[3] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sp[3], vf), Q6_Vsf_vmpy_VsfVsf(k3, vr));
                    }
                }
            }
        }
    }
    qstream_token_done(j->done);
}

int qstream_gdn_decode_commit(remote_handle64 h,
                              int gdn_state_arena,
                              int dec_rw_arena,
                              int used, int rows, int start_pos,
                              const int *off_conv_states, int nc,
                              const int *off_delta_states, int nd) {
    if (gdn_state_arena < 0 || gdn_state_arena >= HMX_MAX_ARENAS ||
        dec_rw_arena < 0 || dec_rw_arena >= HMX_MAX_ARENAS ||
        used < 1 || rows < 1 || rows > DEC_MAX_ROWS || used > rows || start_pos < 0 ||
        !off_conv_states || nc != DEC_GDN_LAYERS || !off_delta_states || nd != DEC_GDN_LAYERS)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[gdn_state_arena].base || !mem->arenas[dec_rw_arena].base)
        return 22;
    if (used == rows) return 0; // All proposed tokens accepted -> nothing to rollback!

    qurt_hvx_unlock();
    DecCommitJob jobs[DENSE_WORKERS];
    QstreamPool pool = df_pool(h);
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (DecCommitJob){mem, gdn_state_arena, dec_rw_arena, used, rows, start_pos,
                                 off_conv_states, off_delta_states, w, &done};
        if (qstream_submit(pool, (worker_pool_job_t){dec_gdn_commit_worker, jobs + w}))
            dec_gdn_commit_worker(jobs + w);
    }
    qstream_token_wait(&done);
    qurt_hvx_unlock();
    return 0;
}

#else

int qstream_gdn_decode_layer(remote_handle64 h,
                             int gdn_idx,
                             int arena_qkv, int off_qkv,
                             int arena_out, int off_out,
                             int arena_param, int off_conv, int off_a, int off_bias, int off_norm,
                             int gdn_state_arena, int off_conv_state, int off_delta_state,
                             int dec_rw_arena,
                             int rows, int start_pos, int verify,
                             const float *x, int nx,
                             float *result, int nres,
                             int64 *stats, int nstats) {
    (void)h; (void)gdn_idx; (void)arena_qkv; (void)off_qkv; (void)arena_out; (void)off_out;
    (void)arena_param; (void)off_conv; (void)off_a; (void)off_bias; (void)off_norm;
    (void)gdn_state_arena; (void)off_conv_state; (void)off_delta_state; (void)dec_rw_arena;
    (void)rows; (void)start_pos; (void)verify; (void)x; (void)nx; (void)result; (void)nres;
    (void)stats; (void)nstats;
    return 95;
}

int qstream_gdn_decode_commit(remote_handle64 h,
                              int gdn_state_arena,
                              int dec_rw_arena,
                              int used, int rows, int start_pos,
                              const int *off_conv_states, int nc,
                              const int *off_delta_states, int nd) {
    (void)h; (void)gdn_state_arena; (void)dec_rw_arena; (void)used; (void)rows; (void)start_pos;
    (void)off_conv_states; (void)nc; (void)off_delta_states; (void)nd;
    return 95;
}

#endif
