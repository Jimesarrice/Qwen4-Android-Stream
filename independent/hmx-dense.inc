// Generalized Dense HMX GEMM (Q4_0 / Q2_K / FP16) + Fused 4-Stream HC Mix on Hexagon v81.
// Uses pre-mapped static DDR weight arenas + on-DSP HVX FP32<->FP16 tile pack/unpack.
#include "shape.h"
#include "worker_pool.h"
#include "HAP_perf.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

extern worker_pool_context_t qstream_hmx_workers(remote_handle64 h);

static int arena_map_impl(remote_handle64 h, int slot, int fd, int bytes, int prot) {
    if (slot < 0 || slot >= HMX_MAX_ARENAS || fd < 0 || bytes <= 0 || (bytes & 127))
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || mem->arenas[slot].base)
        return 22;
    void *p = HAP_mmap(NULL, bytes, prot, 0, fd, 0);
    if (!p || p == (void *)-1)
        return 12;
    int rc = qurt_mem_cache_clean((qurt_addr_t)p, bytes, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    if (rc) {
        HAP_munmap(p, bytes);
        return rc;
    }
    mem->arenas[slot].base = (unsigned char *)p;
    mem->arenas[slot].bytes = bytes;
    mem->arenas[slot].fd = fd;
    return 0;
}

int qstream_hmx_arena_map(remote_handle64 h, int slot, int fd, int bytes) {
    return arena_map_impl(h, slot, fd, bytes, HAP_PROT_READ);
}

int qstream_hmx_arena_map_rw(remote_handle64 h, int slot, int fd, int bytes) {
    return arena_map_impl(h, slot, fd, bytes, HAP_PROT_READ | HAP_PROT_WRITE);
}

int qstream_hmx_arena_unmap(remote_handle64 h, int slot) {
    if (slot < 0 || slot >= HMX_MAX_ARENAS)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem)
        return 22;
    if (mem->arenas[slot].base) {
        int rc = HAP_munmap(mem->arenas[slot].base, mem->arenas[slot].bytes);
        mem->arenas[slot].base = NULL;
        mem->arenas[slot].bytes = 0;
        mem->arenas[slot].fd = 0;
        return rc;
    }
    return 0;
}

// Append-only RPC, independent of the DSP ISA revision.
int qstream_hmx_weight_formats(remote_handle64 h, int hc_qtype, int shexp_qtype) {
    if ((hc_qtype != 0 && hc_qtype != 1) || (shexp_qtype != 0 && shexp_qtype != 1)) return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem) return 22;
    mem->hc_q4 = hc_qtype == 0;
    mem->shexp_q4 = shexp_qtype == 0;
    return 0;
}

#if __HEXAGON_ARCH__ >= 81
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

enum { HMX_QTYPE_Q4_0 = 0, HMX_QTYPE_Q2_K = 1, HMX_QTYPE_F16 = 2, DENSE_WORKERS = 8 };

static inline HVX_Vector sigmoid_sf(HVX_Vector v) {
    const HVX_Vector max_exp = constant_sf(85.0f);
    const HVX_Vector min_exp = constant_sf(-85.0f);
    const HVX_Vector one = constant_sf(1.0f);
    HVX_Vector g = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v, min_exp), max_exp),
                                        constant_sf(0.5f * 1.442695022f));
    HVX_Vector in_int = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g));
    HVX_Vector x = Q6_Vqf32_vsub_Vqf32Vsf(g, Q6_Vsf_equals_Vw(in_int));
    HVX_Vector xx = Q6_Vqf32_vmpy_Vqf32Vqf32(x, x);

    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx), Q6_V_vsplat_R(0x3e8d74bd));
    v1 = Q6_Vqf32_vadd_Vqf32Vsf(v1, Q6_V_vsplat_R(0x3fb8aa3b));
    HVX_Vector v2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x), Q6_V_vsplat_R(0x3d009076));
    v2 = Q6_Vqf32_vmpy_Vqf32Vqf32(v2, xx);
    v2 = Q6_Vqf32_vadd_Vqf32Vqf32(v2, x);

    HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(v2, v1));
    v3 = Q6_Vw_vaslacc_VwVwR(v3, in_int, 24);
    HVX_Vector v4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(v2, v1));
    HVX_Vector v5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v3, v4));

    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EEEEBB3), v5);
    for (int i = 0; i < 2; ++i) {
        const HVX_Vector rv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, v5));
        r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r, r), Q6_Vqf32_vmpy_VsfVsf(r, rv)));
    }
    HVX_Vector sig = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, r));
    sig = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v), sig, one);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v, min_exp), sig, Q6_V_vzero());
}

static inline void sigmoid_sf_pair(HVX_Vector v0, HVX_Vector v1, HVX_Vector *out0, HVX_Vector *out1) {
    const HVX_Vector max_exp = constant_sf(85.0f);
    const HVX_Vector min_exp = constant_sf(-85.0f);
    const HVX_Vector one = constant_sf(1.0f);
    const HVX_Vector half_log2e = constant_sf(0.5f * 1.442695022f);
    const HVX_Vector c_b0 = Q6_V_vsplat_R(0x3e8d74bd);
    const HVX_Vector c_b1 = Q6_V_vsplat_R(0x3fb8aa3b);
    const HVX_Vector c_b2 = Q6_V_vsplat_R(0x3d009076);
    const HVX_Vector c_rs = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector zero = Q6_V_vzero();

    HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, min_exp), max_exp), half_log2e);
    HVX_Vector g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v1, min_exp), max_exp), half_log2e);
    HVX_Vector in_int0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
    HVX_Vector in_int1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(in_int0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(in_int1));
    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
    HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);

    HVX_Vector u0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), c_b0), c_b1);
    HVX_Vector u1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), c_b0), c_b1);
    HVX_Vector w0 = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), c_b2), xx0), x0);
    HVX_Vector w1 = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), c_b2), xx1), x1);

    HVX_Vector t3_0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(w0, u0)), in_int0, 24);
    HVX_Vector t3_1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(w1, u1)), in_int1, 24);
    HVX_Vector t4_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(w0, u0));
    HVX_Vector t4_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(w1, u1));
    HVX_Vector t5_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t3_0, t4_0));
    HVX_Vector t5_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t3_1, t4_1));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(c_rs, t5_0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(c_rs, t5_1);
    for (int i = 0; i < 2; ++i) {
        const HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, t5_0));
        const HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, t5_1));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
    }
    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3_0, r0));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3_1, r1));
    s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v0), s0, one);
    s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v1), s1, one);
    *out0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v0, min_exp), s0, zero);
    *out1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v1, min_exp), s1, zero);
}

static inline void sigmoid_sf_quad(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
                                   HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3) {
    const HVX_Vector max_exp = constant_sf(85.0f);
    const HVX_Vector min_exp = constant_sf(-85.0f);
    const HVX_Vector one = constant_sf(1.0f);
    const HVX_Vector half_log2e = constant_sf(0.5f * 1.442695022f);
    const HVX_Vector c_b0 = Q6_V_vsplat_R(0x3e8d74bd);
    const HVX_Vector c_b1 = Q6_V_vsplat_R(0x3fb8aa3b);
    const HVX_Vector c_b2 = Q6_V_vsplat_R(0x3d009076);
    const HVX_Vector c_rs = Q6_V_vsplat_R(0x7EEEEBB3);
    const HVX_Vector zero = Q6_V_vzero();

    HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, min_exp), max_exp), half_log2e);
    HVX_Vector g1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v1, min_exp), max_exp), half_log2e);
    HVX_Vector g2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v2, min_exp), max_exp), half_log2e);
    HVX_Vector g3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v3, min_exp), max_exp), half_log2e);

    HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g0));
    HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g1));
    HVX_Vector i2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g2));
    HVX_Vector i3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(g3));

    HVX_Vector x0 = Q6_Vqf32_vsub_Vqf32Vsf(g0, Q6_Vsf_equals_Vw(i0));
    HVX_Vector x1 = Q6_Vqf32_vsub_Vqf32Vsf(g1, Q6_Vsf_equals_Vw(i1));
    HVX_Vector x2 = Q6_Vqf32_vsub_Vqf32Vsf(g2, Q6_Vsf_equals_Vw(i2));
    HVX_Vector x3 = Q6_Vqf32_vsub_Vqf32Vsf(g3, Q6_Vsf_equals_Vw(i3));

    HVX_Vector xx0 = Q6_Vqf32_vmpy_Vqf32Vqf32(x0, x0);
    HVX_Vector xx1 = Q6_Vqf32_vmpy_Vqf32Vqf32(x1, x1);
    HVX_Vector xx2 = Q6_Vqf32_vmpy_Vqf32Vqf32(x2, x2);
    HVX_Vector xx3 = Q6_Vqf32_vmpy_Vqf32Vqf32(x3, x3);

    HVX_Vector u0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx0), c_b0), c_b1);
    HVX_Vector u1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx1), c_b0), c_b1);
    HVX_Vector u2 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx2), c_b0), c_b1);
    HVX_Vector u3 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(xx3), c_b0), c_b1);

    HVX_Vector w0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x0), c_b2), xx0), x0);
    HVX_Vector w1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x1), c_b2), xx1), x1);
    HVX_Vector w2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x2), c_b2), xx2), x2);
    HVX_Vector w3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(x3), c_b2), xx3), x3);

    HVX_Vector t3_0 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(w0, u0)), i0, 24);
    HVX_Vector t3_1 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(w1, u1)), i1, 24);
    HVX_Vector t3_2 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(w2, u2)), i2, 24);
    HVX_Vector t3_3 = Q6_Vw_vaslacc_VwVwR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(w3, u3)), i3, 24);

    HVX_Vector t5_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t3_0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(w0, u0))));
    HVX_Vector t5_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t3_1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(w1, u1))));
    HVX_Vector t5_2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t3_2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(w2, u2))));
    HVX_Vector t5_3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(t3_3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(w3, u3))));

    HVX_Vector r0 = Q6_Vw_vsub_VwVw(c_rs, t5_0);
    HVX_Vector r1 = Q6_Vw_vsub_VwVw(c_rs, t5_1);
    HVX_Vector r2 = Q6_Vw_vsub_VwVw(c_rs, t5_2);
    HVX_Vector r3 = Q6_Vw_vsub_VwVw(c_rs, t5_3);

    #pragma clang loop unroll(full)
    for (int it = 0; it < 2; ++it) {
        HVX_Vector rv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, t5_0));
        HVX_Vector rv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, t5_1));
        HVX_Vector rv2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, t5_2));
        HVX_Vector rv3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, t5_3));
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, r0), Q6_Vqf32_vmpy_VsfVsf(r0, rv0)));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, r1), Q6_Vqf32_vmpy_VsfVsf(r1, rv1)));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, r2), Q6_Vqf32_vmpy_VsfVsf(r2, rv2)));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, r3), Q6_Vqf32_vmpy_VsfVsf(r3, rv3)));
    }

    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3_0, r0));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3_1, r1));
    HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3_2, r2));
    HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t3_3, r3));

    s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v0), s0, one);
    s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v1), s1, one);
    s2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v2), s2, one);
    s3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(max_exp, v3), s3, one);

    *out0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v0, min_exp), s0, zero);
    *out1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v1, min_exp), s1, zero);
    *out2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v2, min_exp), s2, zero);
    *out3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v3, min_exp), s3, zero);
}

static inline void hc_l2fetch(const void *addr, uint32_t width, uint32_t height, uint32_t stride) {
    const uint64_t param = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | height;
    asm volatile("l2fetch(%0,%1)" :: "r"(addr), "r"(param));
}

static inline float hc_rsqrt_f32(float x) {
    union { float f; uint32_t u; } v = { .f = x };
    v.u = 0x5f3759dfu - (v.u >> 1);
    float y = v.f;
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    y = y * (1.5f - 0.5f * x * y * y);
    return y;
}

static inline HVX_Vector silu_sf(HVX_Vector x) {
    return Q6_Vsf_vmpy_VsfVsf(x, sigmoid_sf(x));
}

static inline float hsum_sf(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    float buf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)buf = v;
    return buf[0];
}

typedef struct {
    const float *input;
    HVX_Vector *dst;
    int rc, m_pad, k, head_major, r0, total_rows, worker;
    QstreamToken *done;
} DensePackJob;

static __attribute__((noinline)) void dense_pack_worker(void *opaque) {
    DensePackJob *j = opaque;
    const HVX_Vector zero = Q6_V_vzero();
    if (j->head_major) {
        const int k_blocks = j->k / 32;
        for (int h = j->worker; h < 32; h += DENSE_WORKERS) {
            const float *hbase = j->input + (size_t)h * j->total_rows * 128 + (size_t)j->r0 * 128;
            for (int r = 0; r < j->m_pad; r += 2) {
                HVX_Vector *dst = j->dst + ((size_t)(r / 32) * k_blocks + 4 * h) * 16 + (r % 32) / 2;
                if (r >= j->rc) {
                    for (int c = 0; c < 4; ++c) dst[c * 16] = zero;
                    continue;
                }
                const HVX_Vector *u = (const HVX_Vector *)(hbase + (size_t)r * 128);
                if (r + 1 < j->rc) {
                    const HVX_Vector *v = (const HVX_Vector *)(hbase + (size_t)(r + 1) * 128);
                    for (int c = 0; c < 4; ++c)
                        dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u[c], v[c]);
                } else {
                    for (int c = 0; c < 4; ++c)
                        dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u[c], zero);
                }
            }
        }
        qstream_token_done(j->done);
        return;
    }
    const int k_blocks = j->k / 32;
    for (int r = 2 * j->worker; r < j->m_pad; r += 2 * DENSE_WORKERS) {
        HVX_Vector *dst = j->dst + (r / 32 * k_blocks) * 16 + (r % 32) / 2;
        if (r >= j->rc) {
            for (int c = 0; c < k_blocks; ++c) dst[c * 16] = zero;
            continue;
        }
        const HVX_UVector *u = (const HVX_UVector *)(j->input + (size_t)r * j->k);
        if (r + 1 < j->rc) {
            const HVX_UVector *v = (const HVX_UVector *)(j->input + (size_t)(r + 1) * j->k);
            for (int c = 0; c < k_blocks; ++c)
                dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u[c], v[c]);
        } else {
            for (int c = 0; c < k_blocks; ++c)
                dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u[c], zero);
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const unsigned char *weights;
    unsigned char *bank;
    int qtype, k, cur_tiles, worker;
    QstreamToken *done;
} DenseExpandJob;

static const __fp16 q2_k_fp16_lut[64] __attribute__((aligned(128))) = {
    0, 0, 1, 0, 2, 0, 3, 0,
};

static inline void expand_q2_block(const HVX_Vector *__restrict__ p, HVX_Vector *__restrict__ out) {
    const HVX_Vector nib = Q6_V_vsplat_R(15), mask_03 = Q6_Vb_vsplat_R(0x03);
    const HVX_Vector vlut = *(const HVX_Vector *)q2_k_fp16_lut;
    const HVX_Vector pd = p[20];
    const HVX_Vector pm = p[21];
    for (int t = 0; t < 4; ++t) {
        HVX_VectorPair h = Q6_Wuh_vunpack_Vub(p[16 + t]);
        HVX_VectorPair l = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h));
        HVX_VectorPair hi = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
        HVX_Vector f[4] = {Q6_V_lo_W(l), Q6_V_hi_W(l), Q6_V_lo_W(hi), Q6_V_hi_W(hi)};
        for (int g = 0; g < 4; ++g) {
            const HVX_Vector sc = dup_product(Q6_V_vand_VV(f[g], nib), pd);
            const HVX_Vector mn = dup_product(Q6_Vuw_vlsr_VuwR(f[g], 4), pm);
            const HVX_Vector vs = Q6_Vb_vshuff_Vb(Q6_Vh_vdeal_Vh(p[t * 4 + g]));
            const HVX_VectorPair fp0 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(vs, mask_03), vlut, 0);
            const HVX_VectorPair fp1 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs, 2), mask_03), vlut, 0);
            const HVX_VectorPair fp2 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(vs, 4), mask_03), vlut, 0);
            const HVX_VectorPair fp3 = Q6_Wh_vlut16_VbVhR(Q6_Vub_vlsr_VubR(vs, 6), vlut, 0);
            out[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp0), sc), mn));
            out[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp0), sc), mn));
            out[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp1), sc), mn));
            out[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp1), sc), mn));
            out[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp2), sc), mn));
            out[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp2), sc), mn));
            out[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(fp3), sc), mn));
            out[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(fp3), sc), mn));
            out += 8;
        }
    }
}

static inline void expand_q4_hmx_block(const HVX_Vector *__restrict__ src, HVX_Vector *__restrict__ dst) {
#if defined(QSTREAM_HMX_Q4_VLUT) && __HEXAGON_ARCH__ >= 81
    // Q4_0 tile layout is four raw 128B vectors.  Keep the exact
    // vshuff/vlut order used by the upstream tiled dequantizer; changing the
    // order changes the 32x32 tile even when the nibble values are correct.
    static const __fp16 q4_hmx_lut[64] __attribute__((aligned(128))) = {
        -8, 0, -7, 0, -6, 0, -5, 0, -4, 0, -3, 0, -2, 0, -1, 0,
         0, 0,  1, 0,  2, 0,  3, 0,  4, 0,  5, 0,  6, 0,  7, 0,
    };
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut = *(const HVX_Vector *)q4_hmx_lut;
    const HVX_Vector scale = src[0];
    for (int i = 0; i < 4; ++i) {
        const HVX_Vector vq = src[1 + i];
        const HVX_Vector lo = Q6_V_vand_VV(vq, mask_h4);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(vq, 4);
        const HVX_VectorPair sh = Q6_W_vshuff_VVR(hi, lo, -1);
        const HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhR(
            Q6_Vb_vshuff_Vb(Q6_V_lo_W(sh)), lut, 0);
        const HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhR(
            Q6_Vb_vshuff_Vb(Q6_V_hi_W(sh)), lut, 0);
        const int d = i * 4;
        dst[d + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p0), scale));
        dst[d + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p0), scale));
        dst[d + 2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(p1), scale));
        dst[d + 3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(p1), scale));
    }
#else
    const HVX_Vector mask = Q6_V_vsplat_R(0x000f000f);
    const HVX_Vector bias = Q6_V_vsplat_R(0x00080008);
    const HVX_Vector scale = src[0];
    for (int i = 0; i < 4; ++i) {
        HVX_Vector v = src[1 + i];
        #pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            HVX_Vector x = Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(v, mask), bias));
            dst[4 * i + q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, scale));
            v = Q6_Vuh_vlsr_VuhR(v, 4);
        }
    }
#endif
}

static inline void hc_expand_up(const unsigned char *src, unsigned char *dst, int qtype, int worker) {
    for (int k = 0; k < 2; ++k) {
        const int i = 2 * worker + k;
        if (qtype == HMX_QTYPE_Q2_K) {
            expand_q2_block((const HVX_Vector *)(src + (size_t)i * PANEL_BYTES),
                            (HVX_Vector *)(dst + (size_t)i * 256 * 64));
        } else {
            for (int b = 0; b < 8; ++b)
                expand_q4_hmx_block((const HVX_Vector *)(src + (size_t)(i * 8 + b) * 640),
                                   (HVX_Vector *)(dst + (size_t)i * 256 * 64 + (size_t)b * 2048));
        }
    }
}

static __attribute__((noinline)) void dense_expand_worker(void *opaque) {
    DenseExpandJob *j = opaque;
    const int k = j->k;
    if (j->qtype == HMX_QTYPE_Q4_0) {
        const int kb = k / 32;
        const int total = j->cur_tiles * kb;
        const int u0 = (total * j->worker) / DENSE_WORKERS;
        const int u1 = (total * (j->worker + 1)) / DENSE_WORKERS;
        const HVX_Vector mask = Q6_V_vsplat_R(0x000f000f);
        const HVX_Vector bias = Q6_V_vsplat_R(0x00080008);
        for (int u = u0, ti = u0 / kb, b = u0 % kb; u < u1; ++u) {
            const HVX_Vector *__restrict__ src = (const HVX_Vector *)(j->weights + (size_t)(ti * kb + b) * 640);
            HVX_Vector *__restrict__ dst = (HVX_Vector *)(j->bank + (size_t)ti * k * 64 + (size_t)b * 2048);
            const HVX_Vector scale = src[0];
            for (int i = 0; i < 4; ++i) {
                HVX_Vector v = src[1 + i];
                #pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    HVX_Vector x = Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(v, mask), bias));
                    dst[4 * i + q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, scale));
                    v = Q6_Vuh_vlsr_VuhR(v, 4);
                }
            }
            if (++b == kb) { b = 0; ++ti; }
        }
    } else if (j->qtype == HMX_QTYPE_Q2_K) {
        const int kb = k / 256;
        const int total = j->cur_tiles * kb;
        const int u0 = (total * j->worker) / DENSE_WORKERS;
        const int u1 = (total * (j->worker + 1)) / DENSE_WORKERS;
        for (int u = u0, ti = u0 / kb, b = u0 % kb; u < u1; ++u) {
            const HVX_Vector *p = (const HVX_Vector *)(j->weights + (size_t)(ti * kb + b) * PANEL_BYTES);
            HVX_Vector *out = (HVX_Vector *)(j->bank + (size_t)ti * k * 64 + (size_t)b * 16384);
            expand_q2_block(p, out);
            if (++b == kb) { b = 0; ++ti; }
        }
    } else {
        const size_t n_vecs = (size_t)j->cur_tiles * k / 2;
        const size_t u0 = (n_vecs * j->worker) / DENSE_WORKERS;
        const size_t u1 = (n_vecs * (j->worker + 1)) / DENSE_WORKERS;
        const HVX_Vector *src = (const HVX_Vector *)j->weights;
        HVX_Vector *dst = (HVX_Vector *)j->bank;
        for (size_t u = u0; u < u1; ++u)
            dst[u] = src[u];
    }
    qstream_token_done(j->done);
}

static size_t dense_weight_bytes(int qtype, int k, int n) {
    if (qtype == HMX_QTYPE_Q4_0) return (size_t)(n / 32) * (k / 32) * 640;
    if (qtype == HMX_QTYPE_Q2_K) return (size_t)(n / 32) * (k / 256) * PANEL_BYTES;
    if (qtype == 3) return (size_t)(9216 / 32) * (k / 32) * 640 + (size_t)(n - 9216) * k * 2;
    return (size_t)n * k * 2;
}

static void start_dense_expand(QstreamPool pool, DenseExpandJob *jobs, QstreamToken *done,
                               const unsigned char *w, unsigned char *bank, int qtype, int k, int cur_tiles) {
    qstream_token_init(pool, done, DENSE_WORKERS);
    for (int i = 0; i < DENSE_WORKERS; ++i) {
        jobs[i] = (DenseExpandJob){w, bank, qtype, k, cur_tiles, i, done};
        if (qstream_submit(pool, (worker_pool_job_t){dense_expand_worker, jobs + i}))
            dense_expand_worker(jobs + i);
    }
}

static inline void hmx_matmul_tile(const unsigned char *act, const unsigned char *w,
                                   unsigned char *tile, __fp16 *scale, int k_bytes) {
    Q6_mxclracc_hf();
    Q6_bias_mxmem2_A(scale);
    for (int off = 0; off < k_bytes; off += 65536) {
        int left = k_bytes - off;
        int range = (left > 65536 ? 65536 : left) - 1;
        asm volatile("{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }"
                     :: "r"(act + off), "r"(w + off), "r"(range) : "memory");
    }
    asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(tile), "r"(0) : "memory");
}

static inline void hmx_matmul_tile_nobias(const unsigned char *act, const unsigned char *w,
                                          unsigned char *tile, int k_bytes) {
    Q6_mxclracc_hf();
    for (int off = 0; off < k_bytes; off += 65536) {
        int left = k_bytes - off;
        int range = (left > 65536 ? 65536 : left) - 1;
        asm volatile("{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }"
                     :: "r"(act + off), "r"(w + off), "r"(range) : "memory");
    }
    asm volatile("mxmem(%0,%1):after.hf = acc" :: "r"(tile), "r"(0) : "memory");
}

typedef struct {
    int split_gdn;
    int head_major_in;
    float *output;
    float *gdn_qkv;
    float *gdn_z;
    float *gdn_g;
    float *gdn_beta;
    const float *gdn_decay;
    const float *gdn_bias;
    int output_stride;
} DenseOutTarget;

typedef struct {
    const unsigned char *w_next;
    unsigned char *bank_next;
    int qtype, k, next_tiles;
    const unsigned char *tile_prev;
    int prev_col, prev_tiles, r_tiles, r0, rc_rows, rows, n;
    const DenseOutTarget *tgt;
    int worker;
    QstreamToken *done;
} DenseWriteExpandJob;

static inline void dense_write_stripe_tile(const DenseOutTarget *tgt, int n, int r_tiles, int cur_tiles,
                                           int col, int r0, int rc_rows, int total_rows, int rt, int ti,
                                           const unsigned char *tile_buf) {
    const int r_base = r0 + rt * 32;
    const int valid = r0 + rc_rows - r_base;
    const int pairs = valid >= 32 ? 16 : (valid + 1) / 2;
    const HVX_Vector *tp = (const HVX_Vector *)(tile_buf + (size_t)(rt * cur_tiles + ti) * 2048);
    if (!tgt->split_gdn) {
        const int stride = tgt->output_stride ? tgt->output_stride : n;
        for (int p = 0; p < pairs; ++p) {
            const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(tp[p]);
            float *row0 = tgt->output + (size_t)(r_base + 2 * p) * stride + col + ti * 32;
            *(HVX_UVector *)row0 = Q6_V_lo_W(vp);
            if (r_base + 2 * p + 1 < r0 + rc_rows) {
                float *row1 = row0 + stride;
                *(HVX_UVector *)row1 = Q6_V_hi_W(vp);
            }
        }
        return;
    }
    const int gcol = col + ti * 32;
    if (gcol < 8192) {
        const int grp = gcol >> 7;
        const int sub = gcol & 127;
        float *gbase = tgt->gdn_qkv + (size_t)grp * total_rows * 128 + sub;
        for (int p = 0; p < pairs; ++p) {
            const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(tp[p]);
            float *row0 = gbase + (size_t)(r_base + 2 * p) * 128;
            *(HVX_Vector *)row0 = Q6_V_lo_W(vp);
            if (r_base + 2 * p + 1 < r0 + rc_rows)
                *(HVX_Vector *)(row0 + 128) = Q6_V_hi_W(vp);
        }
    } else if (gcol < 12288) {
        const int hd = (gcol - 8192) >> 7;
        const int sub = (gcol - 8192) & 127;
        float *zbase = tgt->gdn_z + (size_t)hd * total_rows * 128 + sub;
        for (int p = 0; p < pairs; ++p) {
            const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(tp[p]);
            float *row0 = zbase + (size_t)(r_base + 2 * p) * 128;
            *(HVX_Vector *)row0 = Q6_V_lo_W(vp);
            if (r_base + 2 * p + 1 < r0 + rc_rows)
                *(HVX_Vector *)(row0 + 128) = Q6_V_hi_W(vp);
        }
    } else if (gcol == 12288) {
        // alpha -> g = decay * softplus(alpha + bias)
        const HVX_Vector decay = *(const HVX_Vector *)tgt->gdn_decay;
        const HVX_Vector bias = *(const HVX_Vector *)tgt->gdn_bias;
        float buf0[32] __attribute__((aligned(128)));
        float buf1[32] __attribute__((aligned(128)));
        for (int p = 0; p < pairs; ++p) {
            const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(tp[p]);
            *(HVX_Vector *)buf0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(vp), bias);
            float *g0 = tgt->gdn_g + (size_t)(r_base + 2 * p) * 32;
            for (int h = 0; h < 32; ++h) {
                const float a = buf0[h];
                const float sp = (a > 0.f ? a : 0.f) + log1pf(expf(-fabsf(a)));
                g0[h] = tgt->gdn_decay[h] * sp;
            }
            if (r_base + 2 * p + 1 < r0 + rc_rows) {
                *(HVX_Vector *)buf1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(vp), bias);
                float *g1 = g0 + 32;
                for (int h = 0; h < 32; ++h) {
                    const float a = buf1[h];
                    const float sp = (a > 0.f ? a : 0.f) + log1pf(expf(-fabsf(a)));
                    g1[h] = tgt->gdn_decay[h] * sp;
                }
            }
        }
        (void)decay;
    } else {
        // beta -> sigmoid(beta)
        for (int p = 0; p < pairs; ++p) {
            const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(tp[p]);
            float *b0 = tgt->gdn_beta + (size_t)(r_base + 2 * p) * 32;
            *(HVX_Vector *)b0 = sigmoid_sf(Q6_V_lo_W(vp));
            if (r_base + 2 * p + 1 < r0 + rc_rows)
                *(HVX_Vector *)(b0 + 32) = sigmoid_sf(Q6_V_hi_W(vp));
        }
    }
}

static __attribute__((noinline)) void dense_write_expand_worker(void *opaque) {
    DenseWriteExpandJob *j = opaque;
    if (j->tile_prev && j->prev_tiles > 0) {
        if (j->tgt->split_gdn && j->prev_col == 12288 && j->prev_tiles == 2) {
            for (int rt = j->worker; rt < j->r_tiles; rt += DENSE_WORKERS) {
                dense_write_stripe_tile(j->tgt, j->n, j->r_tiles, 2, 12288,
                                        j->r0, j->rc_rows, j->rows, rt, 0, j->tile_prev);
                dense_write_stripe_tile(j->tgt, j->n, j->r_tiles, 2, 12288,
                                        j->r0, j->rc_rows, j->rows, rt, 1, j->tile_prev);
            }
        } else {
            const int total_out = j->r_tiles * j->prev_tiles;
            for (int u = j->worker; u < total_out; u += DENSE_WORKERS) {
                const int rt = u / j->prev_tiles;
                const int ti = u % j->prev_tiles;
                dense_write_stripe_tile(j->tgt, j->n, j->r_tiles, j->prev_tiles,
                                        j->prev_col, j->r0, j->rc_rows, j->rows, rt, ti, j->tile_prev);
            }
        }
    }
    if (j->w_next && j->next_tiles > 0) {
        const int k = j->k;
        if (j->qtype == HMX_QTYPE_Q4_0) {
            const int kb = k / 32;
            const int total = j->next_tiles * kb;
            const int u0 = (total * j->worker) / DENSE_WORKERS;
            const int u1 = (total * (j->worker + 1)) / DENSE_WORKERS;
            const HVX_Vector mask = Q6_V_vsplat_R(0x000f000f);
            const HVX_Vector bias = Q6_V_vsplat_R(0x00080008);
            for (int u = u0, ti = u0 / kb, b = u0 % kb; u < u1; ++u) {
                const HVX_Vector *__restrict__ src = (const HVX_Vector *)(j->w_next + (size_t)(ti * kb + b) * 640);
                HVX_Vector *__restrict__ dst = (HVX_Vector *)(j->bank_next + (size_t)ti * k * 64 + (size_t)b * 2048);
                const HVX_Vector scale = src[0];
                for (int i = 0; i < 4; ++i) {
                    HVX_Vector v = src[1 + i];
                    #pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        HVX_Vector x = Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(v, mask), bias));
                        dst[4 * i + q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(x, scale));
                        v = Q6_Vuh_vlsr_VuhR(v, 4);
                    }
                }
                if (++b == kb) { b = 0; ++ti; }
            }
        } else if (j->qtype == HMX_QTYPE_Q2_K) {
            const int kb = k / 256;
            const int total = j->next_tiles * kb;
            const int u0 = (total * j->worker) / DENSE_WORKERS;
            const int u1 = (total * (j->worker + 1)) / DENSE_WORKERS;
            for (int u = u0, ti = u0 / kb, b = u0 % kb; u < u1; ++u) {
                const HVX_Vector *p = (const HVX_Vector *)(j->w_next + (size_t)(ti * kb + b) * PANEL_BYTES);
                HVX_Vector *out = (HVX_Vector *)(j->bank_next + (size_t)ti * k * 64 + (size_t)b * 16384);
                expand_q2_block(p, out);
                if (++b == kb) { b = 0; ++ti; }
            }
        } else {
            const size_t n_vecs = (size_t)j->next_tiles * k / 2;
            const size_t u0 = (n_vecs * j->worker) / DENSE_WORKERS;
            const size_t u1 = (n_vecs * (j->worker + 1)) / DENSE_WORKERS;
            const HVX_Vector *src = (const HVX_Vector *)j->w_next;
            HVX_Vector *dst = (HVX_Vector *)j->bank_next;
            for (size_t u = u0; u < u1; ++u)
                dst[u] = src[u];
        }
    }
    qstream_token_done(j->done);
}

static int hmx_dense_gemm_core(remote_handle64 h, HmxMemory *mem, const unsigned char *w_base,
                               int qtype, int k, int n, int rows, const float *input,
                               const DenseOutTarget *tgt) {
    if (qtype == 3) {
        if (k != 2048 || n != 9856 || tgt->split_gdn) return 22;
        DenseOutTarget part = *tgt;
        part.output_stride = n;
        int rc = hmx_dense_gemm_core(h, mem, w_base, HMX_QTYPE_Q4_0, k, 9216, rows, input, &part);
        if (rc) return rc;
        part.output += 9216;
        return hmx_dense_gemm_core(h, mem, w_base + dense_weight_bytes(HMX_QTYPE_Q4_0, k, 9216),
                                   HMX_QTYPE_F16, k, 640, rows, input, &part);
    }
    int stripe_cols = (k <= 2048 && rows <= 512) ? 256 : (k <= 4096 ? 128 : 64);
    if (stripe_cols > n) stripe_cols = n;
    const int bank_bytes = stripe_cols * k * 2;
    const int max_a_bytes = (k <= 2048 && rows <= 512) ? 2 * 1024 * 1024 : 4 * 1024 * 1024;
    int m_chunk = (max_a_bytes / (k * 2)) & ~31;
    if (m_chunk < 32) m_chunk = 32;
    if (m_chunk > ((rows + 31) & ~31)) m_chunk = (rows + 31) & ~31;
    const int max_rt = m_chunk / 32;
    const int out_tile_bytes = max_rt * (stripe_cols / 32) * 2048;

    int rc = reserve(mem, (void *)(uintptr_t)h, m_chunk * k * 2 + 2 * bank_bytes + 2 * out_tile_bytes + 4096);
    if (rc) return rc;
    compute_res_hmx_mutex_t mutex = {0};
    int modern = HAP_compute_res_hmx_lock(mem->id) != 0;
    if (modern && (rc = HAP_compute_res_hmx_lock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex, 100000)))
        return rc;
    if (modern) mutex.lock(mutex.mutex);
    qurt_hvx_unlock();

    unsigned char *a = mem->base;
    unsigned char *banks[2] = {a + m_chunk * k * 2, a + m_chunk * k * 2 + bank_bytes};
    unsigned char *out_tiles[2] = {banks[1] + bank_bytes, banks[1] + bank_bytes + out_tile_bytes};
    __fp16 *scale = (__fp16 *)(out_tiles[1] + out_tile_bytes);
    for (volatile int j = 0; j < 128; ++j) scale[j] = (j < 64 && !(j & 1)) ? 1.f : 0.f;
    qurt_hvx_unlock();

    QstreamPool pool = qstream_pool(h);
    const int k_bytes = k * 64;
    const size_t tile_w_bytes = dense_weight_bytes(qtype, k, 32);

    for (int r0 = 0; r0 < rows; r0 += m_chunk) {
        const int rc_rows = rows - r0 < m_chunk ? rows - r0 : m_chunk;
        const int m_pad = (rc_rows + 31) & ~31;
        const int r_tiles = m_pad / 32;

        DensePackJob pjobs[DENSE_WORKERS];
        QstreamToken pdone;
        qstream_token_init(pool, &pdone, DENSE_WORKERS);
        for (int i = 0; i < DENSE_WORKERS; ++i) {
            pjobs[i] = (DensePackJob){tgt->head_major_in ? input : input + (size_t)r0 * k,
                                      (HVX_Vector *)a, rc_rows, m_pad, k, tgt->head_major_in, r0, rows, i, &pdone};
            if (qstream_submit(pool, (worker_pool_job_t){dense_pack_worker, pjobs + i}))
                dense_pack_worker(pjobs + i);
        }
        qstream_token_wait(&pdone);

        DenseExpandJob ejobs[DENSE_WORKERS];
        DenseWriteExpandJob wejobs[DENSE_WORKERS];
        QstreamToken edone;
        const int n_stripes = (n + stripe_cols - 1) / stripe_cols;
        const int first_cols = n < stripe_cols ? n : stripe_cols;
        start_dense_expand(pool, ejobs, &edone, w_base, banks[0], qtype, k, first_cols / 32);
        qstream_token_wait(&edone);

        int prev_col = 0, prev_tiles = 0;
        const unsigned char *prev_tbuf = NULL;
        for (int s = 0; s < n_stripes; ++s) {
            const int col = s * stripe_cols;
            const int cur_cols = n - col < stripe_cols ? n - col : stripe_cols;
            const int cur_tiles = cur_cols / 32;
            const unsigned char *next_w = NULL;
            unsigned char *next_bank = NULL;
            int next_tiles = 0;
            if (s + 1 < n_stripes) {
                const int ncol = (s + 1) * stripe_cols;
                const int n_cols = n - ncol < stripe_cols ? n - ncol : stripe_cols;
                next_w = w_base + (size_t)(ncol / 32) * tile_w_bytes;
                next_bank = banks[(s + 1) & 1];
                next_tiles = n_cols / 32;
            }
            if (prev_tbuf || next_w) {
                qstream_token_init(pool, &edone, DENSE_WORKERS);
                for (int w = 0; w < DENSE_WORKERS; ++w) {
                    wejobs[w] = (DenseWriteExpandJob){
                        next_w, next_bank, qtype, k, next_tiles,
                        prev_tbuf, prev_col, prev_tiles, r_tiles, r0, rc_rows, rows, n, tgt, w, &edone};
                    if (qstream_submit(pool, (worker_pool_job_t){dense_write_expand_worker, wejobs + w}))
                        dense_write_expand_worker(wejobs + w);
                }
            }
            Q6_bias_mxmem2_A(scale);
            for (int rt = 0; rt < r_tiles; ++rt) {
                for (int i = 0; i < cur_tiles; ++i)
                    hmx_matmul_tile_nobias(a + (size_t)rt * k_bytes, banks[s & 1] + (size_t)i * k_bytes,
                                           out_tiles[s & 1] + (size_t)(rt * cur_tiles + i) * 2048, k_bytes);
            }
            if (prev_tbuf || next_w)
                qstream_token_wait(&edone);
            prev_tbuf = out_tiles[s & 1];
            prev_col = col;
            prev_tiles = cur_tiles;
        }
        if (prev_tbuf) {
            qstream_token_init(pool, &edone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                wejobs[w] = (DenseWriteExpandJob){
                    NULL, NULL, qtype, k, 0,
                    prev_tbuf, prev_col, prev_tiles, r_tiles, r0, rc_rows, rows, n, tgt, w, &edone};
                if (qstream_submit(pool, (worker_pool_job_t){dense_write_expand_worker, wejobs + w}))
                    dense_write_expand_worker(wejobs + w);
            }
            qstream_token_wait(&edone);
        }
    }

    if (modern) mutex.unlock(mutex.mutex);
    if (modern) HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex);
    else HAP_compute_res_hmx_unlock(mem->id);
    return 0;
}

int qstream_hmx_dense_gemm(remote_handle64 h, int arena, int offset, int qtype, int k, int n, int rows,
                           const float *input, int nx, float *output, int ny) {
    if (arena < 0 || arena >= HMX_MAX_ARENAS || offset < 0 || (offset & 127) ||
        qtype < 0 || qtype > 3 || (qtype == 3 && (k != 2048 || n != 9856)) || k < 32 || k % 32 || n < 32 || n % 32 ||
        (qtype == HMX_QTYPE_Q2_K && k % 256) || rows < 1 || rows > 1024 ||
        nx != rows * k || ny != rows * n || !input || !output)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena].base)
        return 22;
    const size_t w_bytes = dense_weight_bytes(qtype, k, n);
    if ((size_t)offset + w_bytes > (size_t)mem->arenas[arena].bytes)
        return 22;
    DenseOutTarget tgt = {.split_gdn = 0, .output = output};
    return hmx_dense_gemm_core(h, mem, mem->arenas[arena].base + offset, qtype, k, n, rows, input, &tgt);
}

static inline void hc_dma_link_and_start(hexagon_udma_descriptor_type0_t *desc, int count) {
    for (int i = 0; i + 1 < count; ++i)
        desc[i].next = &desc[i + 1];
    desc[count - 1].next = NULL;
    __asm__ volatile("release(%0):at" :: "r"(desc) : "memory");
    Q6_dmstart_A(desc);
    __asm__ volatile("" ::: "memory");
}

static inline int hc_dma_wait_chain(const hexagon_udma_descriptor_type0_t *desc, int count) {
    const unsigned status = Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return (status & 3u) != HEXAGON_UDMA_DM0_STATUS_IDLE || !desc[count - 1].dstate ? 5 : 0;
}

static inline void hc_dma1_start(hexagon_udma_descriptor_type1_t *desc) {
    desc->next = NULL;
    __asm__ volatile("release(%0):at" :: "r"(desc) : "memory");
    Q6_dmstart_A(desc);
    __asm__ volatile("" ::: "memory");
}

static inline int hc_dma1_wait(const hexagon_udma_descriptor_type1_t *desc) {
    const unsigned status = Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    return (status & 3u) != HEXAGON_UDMA_DM0_STATUS_IDLE || !desc->dstate ? 5 : 0;
}

typedef struct {
    float *x_vtcm;          // 16 * 8192 floats (512 KiB) in VTCM
    const float *sub_vtcm;  // 16 * 2048 floats (128 KiB) in VTCM (when combine_prev)
    const float *prev_inj;  // 16 * 4 floats
    const float *norm_w;    // 8192 floats in VTCM
    HVX_Vector *z_tile;
    int r_base, valid_rows, m_pad_b, combine_prev, worker;
    QstreamToken *done;
} HcNormJob;

static __attribute__((noinline)) void hc_norm_worker(void *opaque) {
    HcNormJob *j = opaque;
    const HVX_Vector zero = Q6_V_vzero();
    const int combine_prev = j->combine_prev;
    const int r_loc = 2 * j->worker;
    if (r_loc >= j->m_pad_b) {
        qstream_token_done(j->done);
        return;
    }
    const int r_glob = j->r_base + r_loc;
    HVX_Vector *dst_base = j->z_tile + (size_t)(r_glob / 32) * (256 * 16) + (r_glob % 32) / 2;
    if (r_loc >= j->valid_rows) {
        for (int c = 0; c < 256; ++c) dst_base[c * 16] = zero;
        qstream_token_done(j->done);
        return;
    }
    const int has1 = (r_loc + 1 < j->valid_rows);
    float *h0_vtcm = j->x_vtcm + (size_t)r_loc * 8192;
    float *h1_vtcm = has1 ? (j->x_vtcm + (size_t)(r_loc + 1) * 8192) : NULL;
    const HVX_Vector *sub0 = combine_prev ? (const HVX_Vector *)(j->sub_vtcm + (size_t)r_loc * 2048) : NULL;
    const HVX_Vector *sub1 = (combine_prev && has1) ? (const HVX_Vector *)(j->sub_vtcm + (size_t)(r_loc + 1) * 2048) : NULL;
    const float *inj0_row = combine_prev ? (j->prev_inj + (size_t)r_loc * 4) : NULL;
    const float *inj1_row = (combine_prev && has1) ? (j->prev_inj + (size_t)(r_loc + 1) * 4) : NULL;

    for (int s = 0; s < 4; ++s) {
        HVX_Vector *x0 = (HVX_Vector *)(h0_vtcm + s * 2048);
        const HVX_Vector *nw = (const HVX_Vector *)(j->norm_w + s * 2048);
        HVX_Vector acc0 = zero, acc1 = zero;
        if (has1) {
            HVX_Vector *x1 = (HVX_Vector *)(h1_vtcm + s * 2048);
            if (combine_prev) {
                const HVX_Vector is0 = constant_sf(inj0_row[s]);
                const HVX_Vector is1 = constant_sf(inj1_row[s]);
                for (int c = 0; c < 64; ++c) {
                    const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(x0[c], Q6_Vsf_vmpy_VsfVsf(is0, sub0[c]));
                    const HVX_Vector v1 = Q6_Vsf_vadd_VsfVsf(x1[c], Q6_Vsf_vmpy_VsfVsf(is1, sub1[c]));
                    x0[c] = v0;
                    x1[c] = v1;
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(v0, v0));
                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vmpy_VsfVsf(v1, v1));
                }
            } else {
                for (int c = 0; c < 64; ++c) {
                    const HVX_Vector v0 = x0[c];
                    const HVX_Vector v1 = x1[c];
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(v0, v0));
                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vmpy_VsfVsf(v1, v1));
                }
            }
            const HVX_Vector f0 = constant_sf(hc_rsqrt_f32(hsum_sf(acc0) * (1.f / 2048.f) + 1e-6f));
            const HVX_Vector f1 = constant_sf(hc_rsqrt_f32(hsum_sf(acc1) * (1.f / 2048.f) + 1e-6f));
            HVX_Vector *dst = dst_base + s * 64 * 16;
            for (int c = 0; c < 64; ++c) {
                const HVX_Vector w = nw[c];
                const HVX_Vector u = Q6_Vsf_vmpy_VsfVsf(x0[c], Q6_Vsf_vmpy_VsfVsf(f0, w));
                const HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x1[c], Q6_Vsf_vmpy_VsfVsf(f1, w));
                dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u, v);
            }
        } else {
            if (combine_prev) {
                const HVX_Vector is0 = constant_sf(inj0_row[s]);
                for (int c = 0; c < 64; ++c) {
                    const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(x0[c], Q6_Vsf_vmpy_VsfVsf(is0, sub0[c]));
                    x0[c] = v0;
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(v0, v0));
                }
            } else {
                for (int c = 0; c < 64; ++c) {
                    const HVX_Vector v0 = x0[c];
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(v0, v0));
                }
            }
            const HVX_Vector f0 = constant_sf(hc_rsqrt_f32(hsum_sf(acc0) * (1.f / 2048.f) + 1e-6f));
            HVX_Vector *dst = dst_base + s * 64 * 16;
            for (int c = 0; c < 64; ++c) {
                const HVX_Vector u = Q6_Vsf_vmpy_VsfVsf(x0[c], Q6_Vsf_vmpy_VsfVsf(f0, nw[c]));
                dst[c * 16] = Q6_Vhf_vcvt_VsfVsf(u, zero);
            }
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const unsigned char *down_out_buf;
    unsigned char *low_tile;
    float *inject;
    const unsigned char *w_up;
    unsigned char *up_bank0;
    int r0, rc_rows, r_tiles, worker;
    QstreamToken *done;
    int qtype;
} HcPass2PostJob;

static __attribute__((noinline)) void hc_pass2_post_worker(void *opaque) {
    HcPass2PostJob *j = opaque;
    const int w = j->worker;
    const HVX_Vector quarter = constant_sf(0.25f);
    for (int rt = 0; rt < j->r_tiles; ++rt) {
        const HVX_Vector *src = (const HVX_Vector *)(j->down_out_buf + (size_t)(w * j->r_tiles + rt) * 2048);
        HVX_Vector *dst = (HVX_Vector *)j->low_tile + (size_t)(rt * 8 + w) * 16;
        for (int p = 0; p < 16; ++p) {
            const HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(src[p]);
            const HVX_Vector lo = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(vp), quarter);
            const HVX_Vector hi = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(vp), quarter);
            HVX_Vector slo, shi;
            sigmoid_sf_pair(lo, hi, &slo, &shi);
            dst[p] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lo, slo), Q6_Vsf_vmpy_VsfVsf(hi, shi));
        }
    }
    if (w < j->r_tiles) {
        const __fp16 *tp = (const __fp16 *)(j->down_out_buf + (size_t)(8 * j->r_tiles + w) * 2048);
        const int r_base = w * 32;
        const int valid = j->rc_rows - r_base < 32 ? j->rc_rows - r_base : 32;
        for (int r = 0; r < valid; ++r) {
            float *dst_inj = j->inject + (size_t)(j->r0 + r_base + r) * 4;
            for (int c = 0; c < 4; ++c) {
                const float v = (float)tp[(r / 2) * 64 + c * 2 + (r & 1)];
                dst_inj[c] = 2.f / (1.f + expf(-0.25f * v));
            }
        }
    }
    hc_expand_up(j->w_up, j->up_bank0, j->qtype, w);
    qstream_token_done(j->done);
}

typedef struct {
    const unsigned char *up_out_buf;
    const unsigned char *z_tile;
    HVX_Vector *out_acc;
    float *out_chunk;
    const unsigned char *next_w_up;
    unsigned char *next_up_bank;
    int prev_col_block, prev_stream, rc_rows, r_tiles, worker;
    QstreamToken *done;
    int qtype;
} HcPass3Job;

static __attribute__((noinline)) void hc_pass3_worker(void *opaque) {
    HcPass3Job *j = opaque;
    if (j->up_out_buf) {
        const HVX_Vector quarter = constant_sf(0.25f);
        const int prev_cb = j->prev_col_block;
        const int prev_s = j->prev_stream;
        const int prev_gtile_base = prev_s * 64 + prev_cb * 16;
        const int first_stream = (prev_s == 0);
        const int last_stream = (prev_s == 3);
        for (int k = 0; k < 2; ++k) {
            const int i = 2 * j->worker + k;
            const int col_tile = prev_gtile_base + i;
            const int col_out_base = (prev_cb * 16 + i) * 32; (void)col_out_base;
            for (int rt = 0; rt < j->r_tiles; ++rt) {
                const HVX_Vector *__restrict__ up_p = (const HVX_Vector *)(j->up_out_buf + (size_t)(i * j->r_tiles + rt) * 2048);
                const HVX_Vector *__restrict__ zp = (const HVX_Vector *)j->z_tile + (size_t)(rt * 256 + col_tile) * 16;
                HVX_Vector *__restrict__ out_acc = j->out_acc + i;
                const int rc_rows = j->rc_rows;
                const int r_base = rt * 32;
                const int valid = rc_rows - r_base;
                const int pairs = valid >= 32 ? 16 : (valid + 1) / 2;
                int p = 0;
                for (; p + 1 < pairs; p += 2) {
                    const HVX_VectorPair uvp0 = Q6_Wsf_vcvt_Vhf(up_p[p]);
                    const HVX_VectorPair uvp1 = Q6_Wsf_vcvt_Vhf(up_p[p + 1]);
                    const HVX_VectorPair zvp0 = Q6_Wsf_vcvt_Vhf(zp[p]);
                    const HVX_VectorPair zvp1 = Q6_Wsf_vcvt_Vhf(zp[p + 1]);
                    HVX_Vector sig0, sig1, sig2, sig3;
                    sigmoid_sf_quad(Q6_V_lo_W(uvp0), Q6_V_hi_W(uvp0), Q6_V_lo_W(uvp1), Q6_V_hi_W(uvp1),
                                    &sig0, &sig1, &sig2, &sig3);
                    const int r0 = r_base + 2 * p;
                    HVX_Vector *__restrict__ oa = out_acc + (size_t)r0 * 16;
                    const HVX_Vector prod0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(zvp0), sig0);
                    const HVX_Vector prod1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(zvp0), sig1);
                    const HVX_Vector prod2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(zvp1), sig2);
                    const HVX_Vector acc0 = first_stream ? prod0 : Q6_Vsf_vadd_VsfVsf(oa[0], prod0);
                    const HVX_Vector acc1 = first_stream ? prod1 : Q6_Vsf_vadd_VsfVsf(oa[16], prod1);
                    const HVX_Vector acc2 = first_stream ? prod2 : Q6_Vsf_vadd_VsfVsf(oa[32], prod2);
                    if (last_stream) {
                        oa[0] = Q6_Vsf_vmpy_VsfVsf(acc0, quarter);
                        oa[16] = Q6_Vsf_vmpy_VsfVsf(acc1, quarter);
                        oa[32] = Q6_Vsf_vmpy_VsfVsf(acc2, quarter);
                    } else {
                        oa[0] = acc0;
                        oa[16] = acc1;
                        oa[32] = acc2;
                    }
                    if (r0 + 3 < rc_rows) {
                        const HVX_Vector prod3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(zvp1), sig3);
                        const HVX_Vector acc3 = first_stream ? prod3 : Q6_Vsf_vadd_VsfVsf(oa[48], prod3);
                        oa[48] = last_stream ? Q6_Vsf_vmpy_VsfVsf(acc3, quarter) : acc3;
                    }
                }
                for (; p < pairs; ++p) {
                    const HVX_VectorPair uvp = Q6_Wsf_vcvt_Vhf(up_p[p]);
                    const HVX_VectorPair zvp = Q6_Wsf_vcvt_Vhf(zp[p]);
                    HVX_Vector sig0, sig1;
                    sigmoid_sf_pair(Q6_V_lo_W(uvp), Q6_V_hi_W(uvp), &sig0, &sig1);
                    const int r_even = r_base + 2 * p;
                    HVX_Vector *__restrict__ oa = out_acc + (size_t)r_even * 16;
                    const HVX_Vector prod0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(zvp), sig0);
                    const HVX_Vector acc0 = first_stream ? prod0 : Q6_Vsf_vadd_VsfVsf(oa[0], prod0);
                    oa[0] = last_stream ? Q6_Vsf_vmpy_VsfVsf(acc0, quarter) : acc0;
                    if (r_even + 1 < rc_rows) {
                        const HVX_Vector prod1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(zvp), sig1);
                        const HVX_Vector acc1 = first_stream ? prod1 : Q6_Vsf_vadd_VsfVsf(oa[16], prod1);
                        oa[16] = last_stream ? Q6_Vsf_vmpy_VsfVsf(acc1, quarter) : acc1;
                    }
                }
            }
        }
    }
    if (j->next_w_up) {
        hc_expand_up(j->next_w_up, j->next_up_bank, j->qtype, j->worker);
    }
    qstream_token_done(j->done);
}

typedef struct {
    float *hidden;
    const float *sub;
    const float *inj;
    int rows, worker;
    QstreamToken *done;
} StateCombineJob;

static __attribute__((noinline)) void state_combine_worker(void *opaque) {
    StateCombineJob *j = opaque;
    if (j->worker < j->rows)
        hc_l2fetch(j->hidden + (size_t)j->worker * 8192, 16384, 2, 16384);
    for (int r = j->worker; r < j->rows; r += DENSE_WORKERS) {
        const int nr = r + DENSE_WORKERS;
        if (nr < j->rows)
            hc_l2fetch(j->hidden + (size_t)nr * 8192, 16384, 2, 16384);
        float *hrow = j->hidden + (size_t)r * 8192;
        const HVX_UVector *srow = (const HVX_UVector *)(j->sub + (size_t)r * 2048);
        const float *irow = j->inj + (size_t)r * 4;
        for (int s = 0; s < 4; ++s) {
            const HVX_Vector w = constant_sf(irow[s]);
            HVX_UVector *hs = (HVX_UVector *)(hrow + s * 2048);
            for (int c = 0; c < 64; ++c)
                hs[c] = Q6_Vsf_vadd_VsfVsf(hs[c], Q6_Vsf_vmpy_VsfVsf(w, srow[c]));
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    const float *logits;
    int *route_ids;
    float *route_probs;
    int rows, worker;
    QstreamToken *done;
} RouterTop8Job;

static __attribute__((noinline)) void router_top8_worker(void *opaque) {
    RouterTop8Job *j = opaque;
    for (int r = j->worker; r < j->rows; r += DENSE_WORKERS) {
        const float *scores = j->logits + (size_t)r * 256;
        int ids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        float vals[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        for (int e = 0; e < 256; ++e) {
            const float s = scores[e];
            if (s > vals[7]) {
                int pos = 7;
                while (pos > 0 && s > vals[pos - 1]) {
                    vals[pos] = vals[pos - 1];
                    ids[pos] = ids[pos - 1];
                    --pos;
                }
                vals[pos] = s;
                ids[pos] = e;
            }
        }
        const float m0 = vals[0];
        float sum = 0.f;
        float probs[8];
        for (int k = 0; k < 8; ++k) {
            probs[k] = expf(vals[k] - m0);
            sum += probs[k];
        }
        const float inv = 1.f / sum;
        for (int k = 0; k < 8; ++k) {
            j->route_ids[(size_t)r * 8 + k] = ids[k];
            j->route_probs[(size_t)r * 8 + k] = probs[k] * inv;
        }
    }
    qstream_token_done(j->done);
}


static int hc_mix_core(remote_handle64 h, HmxMemory *mem,
                       const unsigned char *w_down_inj, const unsigned char *w_up, const float *norm_w,
                       int rows, float *hidden_rw, const float *hidden_ro,
                       const float *prev_sub, float *inject, float *out, int combine_prev) {
    const int m_chunk = 256;
    const int z_bytes = m_chunk * 8192 * 2;          // 4 MiB
    const int low_bytes = m_chunk * 256 * 2;         // 128 KiB
    const int down_bank_bytes = 64 * 8192 * 2;       // 1 MiB
    const int down_out_bytes = 9 * 8 * 2048;         // 144 KiB
    const int pass2_bytes = 2 * down_bank_bytes + down_out_bytes; // 2192 KiB
    const int up_bank_bytes = 16 * 256 * 64;         // 256 KiB per bank (16 col-tiles = 512 cols)
    const int up_out_bytes = 16 * 8 * 2048;          // 256 KiB per buf (16 tiles * 8 r_tiles * 2 KiB)
    const int out_acc_bytes = m_chunk * 512 * 4;     // 512 KiB (512 cols)
    const int pass3_bytes = 2 * up_bank_bytes + 2 * up_out_bytes + 2 * out_acc_bytes; // 2048 KiB <= pass2_bytes (2192 KiB)
    const int pass_span = pass2_bytes > pass3_bytes ? pass2_bytes : pass3_bytes;
    const int norm_w_vtcm_bytes = 8192 * (int)sizeof(float); // 32 KiB
    const int norm_v_vtcm_bytes = DENSE_WORKERS * 128 * 128;   // 128 KiB (reuses pass_base during Pass 1)
    int rc = reserve(mem, (void *)(uintptr_t)h, z_bytes + low_bytes + pass_span + norm_w_vtcm_bytes + 8192);
    if (rc) return rc;

    compute_res_hmx_mutex_t mutex = {0};
    int modern = HAP_compute_res_hmx_lock(mem->id) != 0;
    if (modern && (rc = HAP_compute_res_hmx_lock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex, 100000)))
        return rc;
    if (modern) mutex.lock(mutex.mutex);
    qurt_hvx_unlock();

    unsigned char *z_tile = mem->base;
    unsigned char *low_tile = z_tile + z_bytes;
    unsigned char *pass_base = low_tile + low_bytes;
    unsigned char *down_banks[2] = {pass_base, pass_base + down_bank_bytes};
    unsigned char *down_out_buf = pass_base + 2 * down_bank_bytes;
    unsigned char *up_banks[2] = {pass_base, pass_base + up_bank_bytes};
    unsigned char *up_out_bufs[2] = {up_banks[1] + up_bank_bytes, up_banks[1] + up_bank_bytes + up_out_bytes};
    HVX_Vector *out_acc[2] = {
        (HVX_Vector *)(up_out_bufs[1] + up_out_bytes),
        (HVX_Vector *)(up_out_bufs[1] + up_out_bytes + out_acc_bytes),
    };
    hexagon_udma_descriptor_type1_t hc_out_dma __attribute__((aligned(128)));
    unsigned char *tail = pass_base + pass_span;
    __fp16 *scale = (__fp16 *)(tail);
    for (volatile int j = 0; j < 128; ++j) scale[j] = (j < 64 && !(j & 1)) ? 1.f : 0.f;
    // Place norm_w_vtcm after tail so it persists across all m_chunks; reuse pass_base (2192 KiB) for Pass 1 triple-buffered UDMA (1920 KiB).
    float *norm_w_vtcm = (float *)(tail + 2048);
    (void)norm_v_vtcm_bytes;
    float *norm_x_ring[3] = {
        (float *)(pass_base + 0 * 512 * 1024),
        (float *)(pass_base + 1 * 512 * 1024),
        (float *)(pass_base + 2 * 512 * 1024),
    };
    float *norm_s_ring[3] = {
        (float *)(pass_base + 1536 * 1024 + 0 * 128 * 1024),
        (float *)(pass_base + 1536 * 1024 + 1 * 128 * 1024),
        (float *)(pass_base + 1536 * 1024 + 2 * 128 * 1024),
    };
    hexagon_udma_descriptor_type0_t hc_dma[4] __attribute__((aligned(128)));
    int hc_dma_rc = 0;
    memcpy(norm_w_vtcm, norm_w, (size_t)norm_w_vtcm_bytes);
    qurt_hvx_unlock();

    QstreamPool pool = qstream_pool(h);
    const int hc_qtype = mem->hc_q4 ? HMX_QTYPE_Q4_0 : HMX_QTYPE_Q2_K;
    const size_t down_tile_bytes = dense_weight_bytes(hc_qtype, 8192, 32);
    const size_t up_tile_bytes = dense_weight_bytes(hc_qtype, 256, 32);

    for (int r0 = 0; r0 < rows; r0 += m_chunk) {
        const int rc_rows = rows - r0 < m_chunk ? rows - r0 : m_chunk;
        const int m_pad = (rc_rows + 31) & ~31;
        const int r_tiles = m_pad / 32;

        // Pass 1: Triple-buffered dispatcher-chained UDMA + in-place combine_prev + Grouped RMSNorm -> z_tile.
        {
            const int n_batches = (m_pad + 15) / 16;
            const float *hb = combine_prev ? hidden_rw : hidden_ro;
            HcNormJob njobs[DENSE_WORKERS];
            QstreamToken ndone;
            // Prologue: load batch 0 into ring slot 0.
            {
                const int valid0 = rc_rows < 16 ? rc_rows : 16;
                int nd = 0;
                hc_dma[nd++] = (hexagon_udma_descriptor_type0_t){
                    .length = (uint32_t)valid0 * 32768u, .srcbypass = 1, .dstbypass = 1,
                    .src = (void *)(hb + (size_t)r0 * 8192), .dst = norm_x_ring[0]};
                if (combine_prev) {
                    hc_dma[nd++] = (hexagon_udma_descriptor_type0_t){
                        .length = (uint32_t)valid0 * 8192u, .srcbypass = 0, .dstbypass = 1,
                        .src = (void *)(prev_sub + (size_t)r0 * 2048), .dst = norm_s_ring[0]};
                }
                hc_dma_link_and_start(hc_dma, nd);
                if ((hc_dma_rc = hc_dma_wait_chain(hc_dma, nd))) break;
            }
            for (int b = 0; b < n_batches; ++b) {
                const int br = b * 16;
                const int valid_b = rc_rows - br < 16 ? (rc_rows - br > 0 ? rc_rows - br : 0) : 16;
                const int pad_b = m_pad - br < 16 ? m_pad - br : 16;
                const int cur_s = b % 3;
                const int prv_s = (b + 2) % 3;
                const int nxt_s = (b + 1) % 3;
                qstream_token_init(pool, &ndone, DENSE_WORKERS);
                for (int i = 0; i < DENSE_WORKERS; ++i) {
                    njobs[i] = (HcNormJob){
                        norm_x_ring[cur_s],
                        combine_prev ? norm_s_ring[cur_s] : NULL,
                        combine_prev ? inject + (size_t)(r0 + br) * 4 : NULL,
                        norm_w_vtcm, (HVX_Vector *)z_tile, br, valid_b, pad_b, combine_prev, i, &ndone};
                    if (qstream_submit(pool, (worker_pool_job_t){hc_norm_worker, njobs + i}))
                        hc_norm_worker(njobs + i);
                }
                int nd = 0;
                if (combine_prev && b > 0) {
                    const int pbr = (b - 1) * 16;
                    const int pval = rc_rows - pbr < 16 ? (rc_rows - pbr > 0 ? rc_rows - pbr : 0) : 16;
                    if (pval > 0) {
                        hc_dma[nd++] = (hexagon_udma_descriptor_type0_t){
                            .length = (uint32_t)pval * 32768u, .srcbypass = 1, .dstbypass = 1,
                            .src = norm_x_ring[prv_s], .dst = hidden_rw + (size_t)(r0 + pbr) * 8192};
                    }
                }
                if (b + 1 < n_batches) {
                    const int nbr = (b + 1) * 16;
                    const int nval = rc_rows - nbr < 16 ? (rc_rows - nbr > 0 ? rc_rows - nbr : 0) : 16;
                    if (nval > 0) {
                        hc_dma[nd++] = (hexagon_udma_descriptor_type0_t){
                            .length = (uint32_t)nval * 32768u, .srcbypass = 1, .dstbypass = 1,
                            .src = (void *)(hb + (size_t)(r0 + nbr) * 8192), .dst = norm_x_ring[nxt_s]};
                        if (combine_prev) {
                            hc_dma[nd++] = (hexagon_udma_descriptor_type0_t){
                                .length = (uint32_t)nval * 8192u, .srcbypass = 0, .dstbypass = 1,
                                .src = (void *)(prev_sub + (size_t)(r0 + nbr) * 2048), .dst = norm_s_ring[nxt_s]};
                        }
                    }
                }
                if (nd > 0) hc_dma_link_and_start(hc_dma, nd);
                qstream_token_wait(&ndone);
                if (nd > 0 && (hc_dma_rc = hc_dma_wait_chain(hc_dma, nd))) break;
            }
            if (hc_dma_rc) break;
            // Epilogue: flush final batch back to hidden_rw if combine_prev.
            if (combine_prev && n_batches > 0) {
                const int lb = n_batches - 1;
                const int lbr = lb * 16;
                const int lval = rc_rows - lbr < 16 ? (rc_rows - lbr > 0 ? rc_rows - lbr : 0) : 16;
                if (lval > 0) {
                    hc_dma[0] = (hexagon_udma_descriptor_type0_t){
                        .length = (uint32_t)lval * 32768u, .srcbypass = 1, .dstbypass = 1,
                        .src = norm_x_ring[lb % 3], .dst = hidden_rw + (size_t)(r0 + lbr) * 8192};
                    hc_dma_link_and_start(hc_dma, 1);
                    if ((hc_dma_rc = hc_dma_wait_chain(hc_dma, 1))) break;
                }
            }
        }

        // Pass 2: down [8192,256] + inject [8192,4] (N=288 -> 9 tiles, stripes of 64,64,64,64,32).
        DenseExpandJob ejobs[DENSE_WORKERS];
        QstreamToken edone;
        start_dense_expand(pool, ejobs, &edone, w_down_inj, down_banks[0], hc_qtype, 8192, 2);
        for (int s = 0; s < 5; ++s) {
            const int tile_start = s * 2;
            const int cur_tiles = (9 - tile_start < 2) ? 1 : 2;
            qstream_token_wait(&edone);
            if (s + 1 < 5) {
                const int nstart = (s + 1) * 2;
                const int ntiles = (9 - nstart < 2) ? 1 : 2;
                start_dense_expand(pool, ejobs, &edone, w_down_inj + (size_t)nstart * down_tile_bytes,
                                   down_banks[(s + 1) & 1], hc_qtype, 8192, ntiles);
            }
            Q6_bias_mxmem2_A(scale);
            for (int i = 0; i < cur_tiles; ++i) {
                const int gtile = tile_start + i;
                const unsigned char *w = down_banks[s & 1] + (size_t)i * 8192 * 64;
                for (int rt = 0; rt < r_tiles; ++rt) {
                    hmx_matmul_tile_nobias(z_tile + (size_t)rt * 8192 * 64, w,
                                           down_out_buf + (size_t)(gtile * r_tiles + rt) * 2048, 8192 * 64);
                }
            }
        }

        // Pass 2->3 transition: convert down -> low_tile, down[8] -> inject, expand step-0 up tiles into up_banks[0].
        HcPass2PostJob p2jobs[DENSE_WORKERS];
        qstream_token_init(pool, &edone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            p2jobs[w] = (HcPass2PostJob){down_out_buf, low_tile, inject, w_up, up_banks[0],
                                         r0, rc_rows, r_tiles, w, &edone, hc_qtype};
            if (qstream_submit(pool, (worker_pool_job_t){hc_pass2_post_worker, p2jobs + w}))
                hc_pass2_post_worker(p2jobs + w);
        }
        qstream_token_wait(&edone);

        // Pass 3: 4 col_blocks x 4 streams (16 steps x 16 tiles = 512 cols) with true HMX/HVX overlap
        // and double-buffered out_acc asynchronous 2D UDMA writeback to out_chunk.
        HcPass3Job p3jobs[DENSE_WORKERS];
        float *out_chunk = out + (size_t)r0 * 2048;
        int out_dma_pending = 0;
        for (int step = 0; step < 16; ++step) {
            const unsigned char *prev_up_out = (step > 0) ? up_out_bufs[(step - 1) & 1] : NULL;
            const int prev_cb = (step - 1) >> 2;
            const int prev_s = (step - 1) & 3;
            const unsigned char *next_w_up = NULL;
            unsigned char *next_up_bank = NULL;
            if (step + 1 < 16) {
                const int nstep = step + 1;
                const int ncb = nstep >> 2;
                const int ns = nstep & 3;
                const int ngtile = ns * 64 + ncb * 16;
                next_w_up = w_up + (size_t)ngtile * up_tile_bytes;
                next_up_bank = up_banks[nstep & 1];
            }
            qstream_token_init(pool, &edone, DENSE_WORKERS);
            for (int w = 0; w < DENSE_WORKERS; ++w) {
                p3jobs[w] = (HcPass3Job){
                    prev_up_out, z_tile, out_acc[prev_cb & 1], out_chunk, next_w_up, next_up_bank,
                    prev_cb, prev_s, rc_rows, r_tiles, w, &edone, hc_qtype};
                if (qstream_submit(pool, (worker_pool_job_t){hc_pass3_worker, p3jobs + w}))
                    hc_pass3_worker(p3jobs + w);
            }
            Q6_bias_mxmem2_A(scale);
            for (int rt = 0; rt < r_tiles; ++rt) {
                for (int i = 0; i < 16; ++i) {
                    hmx_matmul_tile_nobias(low_tile + (size_t)rt * 256 * 64,
                                           up_banks[step & 1] + (size_t)i * 256 * 64,
                                           up_out_bufs[step & 1] + (size_t)(i * r_tiles + rt) * 2048,
                                           256 * 64);
                }
            }
            qstream_token_wait(&edone);
            if (prev_up_out && prev_s == 3) {
                if (out_dma_pending) {
                    if ((hc_dma_rc = hc_dma1_wait(&hc_out_dma))) break;
                    out_dma_pending = 0;
                }
                hc_out_dma = (hexagon_udma_descriptor_type1_t){
                    .desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE1,
                    .srcbypass = 1, .dstbypass = 0,
                    .src = out_acc[prev_cb & 1],
                    .dst = out_chunk + (size_t)prev_cb * 512,
                    .roiwidth = 2048,
                    .roiheight = (unsigned int)rc_rows,
                    .srcstride = 2048,
                    .dststride = 8192,
                };
                hc_dma1_start(&hc_out_dma);
                out_dma_pending = 1;
            }
        }
        if (hc_dma_rc) {
            if (out_dma_pending) (void)hc_dma1_wait(&hc_out_dma);
            break;
        }
        // Drain final Pass 3 step (col_block=3, stream=3).
        qstream_token_init(pool, &edone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            p3jobs[w] = (HcPass3Job){
                up_out_bufs[15 & 1], z_tile, out_acc[1], out_chunk, NULL, NULL,
                3, 3, rc_rows, r_tiles, w, &edone, hc_qtype};
            if (qstream_submit(pool, (worker_pool_job_t){hc_pass3_worker, p3jobs + w}))
                hc_pass3_worker(p3jobs + w);
        }
        qstream_token_wait(&edone);
        if (out_dma_pending) {
            if ((hc_dma_rc = hc_dma1_wait(&hc_out_dma))) break;
            out_dma_pending = 0;
        }
        hc_out_dma = (hexagon_udma_descriptor_type1_t){
            .desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE1,
            .srcbypass = 1, .dstbypass = 0,
            .src = out_acc[1],
            .dst = out_chunk + (size_t)3 * 512,
            .roiwidth = 2048,
            .roiheight = (unsigned int)rc_rows,
            .srcstride = 2048,
            .dststride = 8192,
        };
        hc_dma1_start(&hc_out_dma);
        if ((hc_dma_rc = hc_dma1_wait(&hc_out_dma))) break;
    }

    if (modern) mutex.unlock(mutex.mutex);
    if (modern) HAP_compute_res_hmx_unlock3(mem->id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex);
    else HAP_compute_res_hmx_unlock(mem->id);
    return hc_dma_rc;
}

int qstream_hmx_hc_mix(remote_handle64 h, int arena_q2, int off_down_inj, int off_up,
                       int arena_norm, int off_norm, int rows,
                       const float *hidden, int nh, float *out, int no, float *inject, int ni) {
    if (arena_q2 < 0 || arena_q2 >= HMX_MAX_ARENAS || arena_norm < 0 || arena_norm >= HMX_MAX_ARENAS ||
        off_down_inj < 0 || (off_down_inj & 127) || off_up < 0 || (off_up & 127) ||
        off_norm < 0 || (off_norm & 127) || rows < 1 || rows > 1024 ||
        nh != rows * 8192 || no != rows * 2048 || ni != rows * 4 || !hidden || !out || !inject)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena_q2].base || !mem->arenas[arena_norm].base)
        return 22;
    const int hc_qtype = mem->hc_q4 ? HMX_QTYPE_Q4_0 : HMX_QTYPE_Q2_K;
    const size_t down_inj_bytes = dense_weight_bytes(hc_qtype, 8192, 288);
    const size_t up_bytes = dense_weight_bytes(hc_qtype, 256, 8192);
    if ((size_t)off_down_inj + down_inj_bytes > (size_t)mem->arenas[arena_q2].bytes ||
        (size_t)off_up + up_bytes > (size_t)mem->arenas[arena_q2].bytes ||
        (size_t)off_norm + 8192 * sizeof(float) > (size_t)mem->arenas[arena_norm].bytes)
        return 22;
    return hc_mix_core(h, mem,
                       mem->arenas[arena_q2].base + off_down_inj,
                       mem->arenas[arena_q2].base + off_up,
                       (const float *)(mem->arenas[arena_norm].base + off_norm),
                       rows, NULL, hidden, NULL, inject, out, 0);
}

int qstream_state_sync(remote_handle64 h, int state_arena, int off_hidden, int off_sub, int off_inj,
                       int rows, int do_combine, int flush_row0, int flush_rows, int dir) {
    if (state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        off_hidden < 0 || (off_hidden & 127) || off_sub < 0 || (off_sub & 127) || off_inj < 0 || (off_inj & 127) ||
        rows < 1 || rows > 1024 || (dir != 0 && dir != 1) ||
        flush_row0 < 0 || flush_rows < 0 || flush_row0 + flush_rows > rows)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[state_arena].base)
        return 22;
    const size_t arena_bytes = (size_t)mem->arenas[state_arena].bytes;
    if ((size_t)off_hidden + (size_t)rows * 8192 * sizeof(float) > arena_bytes ||
        (do_combine && ((size_t)off_sub + (size_t)rows * 2048 * sizeof(float) > arena_bytes ||
                        (size_t)off_inj + (size_t)rows * 4 * sizeof(float) > arena_bytes)))
        return 22;

    float *dsp_hidden = (float *)(mem->arenas[state_arena].base + off_hidden);
    if (dir == 0) {
        return qurt_mem_cache_clean((qurt_addr_t)dsp_hidden, (qurt_size_t)((size_t)rows * 8192 * sizeof(float)),
                                    QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }
    if (do_combine) {
        const float *dsp_sub = (const float *)(mem->arenas[state_arena].base + off_sub);
        const float *dsp_inj = (const float *)(mem->arenas[state_arena].base + off_inj);
        QstreamPool pool = qstream_pool(h);
        qurt_hvx_unlock();
        StateCombineJob jobs[DENSE_WORKERS];
        QstreamToken done;
        qstream_token_init(pool, &done, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            jobs[w] = (StateCombineJob){dsp_hidden, dsp_sub, dsp_inj, rows, w, &done};
            if (qstream_submit(pool, (worker_pool_job_t){state_combine_worker, jobs + w}))
                state_combine_worker(jobs + w);
        }
        qstream_token_wait(&done);
    }
    if (flush_rows > 0) {
        return qurt_mem_cache_clean((qurt_addr_t)(dsp_hidden + (size_t)flush_row0 * 8192),
                                    (qurt_size_t)((size_t)flush_rows * 8192 * sizeof(float)),
                                    QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
    return 0;
}

int qstream_hmx_hc_mix_state(remote_handle64 h, int arena_q2, int off_down_inj, int off_up,
                             int arena_norm, int off_norm,
                             int state_arena, int off_hidden, int off_x, int off_sub, int off_inj,
                             int scratch_arena, int router_arena, int off_router,
                             int rows, int flags,
                             int *route_ids, int nroute_ids, float *route_probs, int nroute_probs) {
    const int combine_prev = (flags & 1) != 0;
    const int inv_hidden_in = (flags & 2) != 0;
    const int do_router = (flags & 4) != 0;
    if (arena_q2 < 0 || arena_q2 >= HMX_MAX_ARENAS || arena_norm < 0 || arena_norm >= HMX_MAX_ARENAS ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        off_down_inj < 0 || (off_down_inj & 127) || off_up < 0 || (off_up & 127) ||
        off_norm < 0 || (off_norm & 127) ||
        off_hidden < 0 || (off_hidden & 127) || off_x < 0 || (off_x & 127) ||
        off_sub < 0 || (off_sub & 127) || off_inj < 0 || (off_inj & 127) ||
        rows < 1 || rows > 1024 ||
        (do_router && (scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
                       router_arena < 0 || router_arena >= HMX_MAX_ARENAS ||
                       off_router < 0 || (off_router & 127) ||
                       !route_ids || nroute_ids != rows * 8 || !route_probs || nroute_probs != rows * 8)))
        return 22;

    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena_q2].base || !mem->arenas[arena_norm].base || !mem->arenas[state_arena].base)
        return 22;
    const int hc_qtype = mem->hc_q4 ? HMX_QTYPE_Q4_0 : HMX_QTYPE_Q2_K;
    const size_t down_inj_bytes = dense_weight_bytes(hc_qtype, 8192, 288);
    const size_t up_bytes = dense_weight_bytes(hc_qtype, 256, 8192);
    if ((size_t)off_down_inj + down_inj_bytes > (size_t)mem->arenas[arena_q2].bytes ||
        (size_t)off_up + up_bytes > (size_t)mem->arenas[arena_q2].bytes ||
        (size_t)off_norm + 8192 * sizeof(float) > (size_t)mem->arenas[arena_norm].bytes)
        return 22;
    const size_t st_bytes = (size_t)mem->arenas[state_arena].bytes;
    if ((size_t)off_hidden + (size_t)rows * 8192 * sizeof(float) > st_bytes ||
        (size_t)off_x + (size_t)rows * 2048 * sizeof(float) > st_bytes ||
        (size_t)off_inj + (size_t)rows * 4 * sizeof(float) > st_bytes ||
        (combine_prev && (size_t)off_sub + (size_t)rows * 2048 * sizeof(float) > st_bytes))
        return 22;

    float *dsp_hidden = (float *)(mem->arenas[state_arena].base + off_hidden);
    float *dsp_x = (float *)(mem->arenas[state_arena].base + off_x);
    const float *dsp_sub = (const float *)(mem->arenas[state_arena].base + off_sub);
    float *dsp_inj = (float *)(mem->arenas[state_arena].base + off_inj);

    if (inv_hidden_in) {
        int rc = qurt_mem_cache_clean((qurt_addr_t)dsp_hidden, (qurt_size_t)((size_t)rows * 8192 * sizeof(float)),
                                      QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        if (rc) return rc;
    }

    int rc = hc_mix_core(h, mem,
                         mem->arenas[arena_q2].base + off_down_inj,
                         mem->arenas[arena_q2].base + off_up,
                         (const float *)(mem->arenas[arena_norm].base + off_norm),
                         rows, dsp_hidden, dsp_hidden, combine_prev ? dsp_sub : NULL, dsp_inj, dsp_x, combine_prev);
    if (rc) return rc;

    if (do_router) {
        if (!mem->arenas[scratch_arena].base || !mem->arenas[router_arena].base)
            return 22;
        const size_t rw_bytes = dense_weight_bytes(HMX_QTYPE_F16, 2048, 256);
        if ((size_t)off_router + rw_bytes > (size_t)mem->arenas[router_arena].bytes ||
            (size_t)rows * 256 * sizeof(float) > (size_t)mem->arenas[scratch_arena].bytes)
            return 22;
        float *sc_logits = (float *)mem->arenas[scratch_arena].base;
        DenseOutTarget tgt = {.split_gdn = 0, .output = sc_logits};
        rc = hmx_dense_gemm_core(h, mem, mem->arenas[router_arena].base + off_router,
                                 HMX_QTYPE_F16, 2048, 256, rows, dsp_x, &tgt);
        if (rc) return rc;
        QstreamPool pool = qstream_pool(h);
        RouterTop8Job rjobs[DENSE_WORKERS];
        QstreamToken rdone;
        qstream_token_init(pool, &rdone, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            rjobs[w] = (RouterTop8Job){sc_logits, route_ids, route_probs, rows, w, &rdone};
            if (qstream_submit(pool, (worker_pool_job_t){router_top8_worker, rjobs + w}))
                router_top8_worker(rjobs + w);
        }
        qstream_token_wait(&rdone);
    }
    return 0;
}

int qstream_hmx_dense_gemm_from_state(remote_handle64 h, int arena, int offset, int qtype, int k, int n, int rows,
                                      int state_arena, int state_off, float *output, int ny) {
    if (arena < 0 || arena >= HMX_MAX_ARENAS || offset < 0 || (offset & 127) ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS || state_off < 0 || (state_off & 127) ||
        qtype < 0 || qtype > 3 || (qtype == 3 && (k != 2048 || n != 9856)) || k < 32 || k % 32 || n < 32 || n % 32 ||
        (qtype == HMX_QTYPE_Q2_K && k % 256) || rows < 1 || rows > 1024 ||
        ny != rows * n || !output)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena].base || !mem->arenas[state_arena].base)
        return 22;
    const size_t w_bytes = dense_weight_bytes(qtype, k, n);
    if ((size_t)offset + w_bytes > (size_t)mem->arenas[arena].bytes ||
        (size_t)state_off + (size_t)rows * k * sizeof(float) > (size_t)mem->arenas[state_arena].bytes)
        return 22;
    const float *input = (const float *)(mem->arenas[state_arena].base + state_off);
    DenseOutTarget tgt = {.split_gdn = 0, .output = output};
    return hmx_dense_gemm_core(h, mem, mem->arenas[arena].base + offset, qtype, k, n, rows, input, &tgt);
}

// =========================================================================
// Phase 7D: DSP blk.1 PLE Apply (HMX Q4 key/value GEMM + HVX norm/gate/conv)
// Eliminates Layer-1 64 MiB Host<->DSP hidden round-trip and CPU Q4 PLE!
// =========================================================================
static inline float ple_exact_rsqrt_f32(float x) {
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

static inline float ple_exact_sqrt_f32(float x) {
    if (x <= 0.f) return 0.f;
    return x * ple_exact_rsqrt_f32(x);
}

static inline float ple_hsum_sf(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    float buf[32] __attribute__((aligned(128)));
    *(HVX_Vector *)buf = v;
    return buf[0];
}

typedef struct {
    float *hidden;           // [rows, 8192]
    const float *sub;        // [rows, 2048] (optional if do_combine)
    const float *inj;        // [rows, 4]
    float *kv_out;           // [rows, 10240]: [0..8191]=key IN -> overwritten with hist OUT!, [8192..10239]=value
    const float *kg, *qg, *cg;
    int rows, do_combine, worker;
    QstreamToken *done;
} PlePass1Job;

static __attribute__((noinline)) void ple_pass1_worker(void *opaque) {
    PlePass1Job *j = opaque;
    const float inv_hidden = 1.0f / 2048.0f;
    const float inv_sqrt_hidden = 0.02209708691207961f; // 1.0f / sqrtf(2048.0f)
    for (int i = j->worker; i < j->rows; i += DENSE_WORKERS) {
        float *h_row = j->hidden + (size_t)i * 8192;
        float *kv_row = j->kv_out + (size_t)i * 10240;
        const float *vp = kv_row + 8192;
        float *hist_row = kv_row; // in-place reuse of [0..8191] per stream after reading key[s]!
        const HVX_UVector *sub_v = j->do_combine ? (const HVX_UVector *)(j->sub + (size_t)i * 2048) : NULL;
        const float *inj_r = j->do_combine ? (j->inj + (size_t)i * 4) : NULL;

        for (int s = 0; s < 4; ++s) {
            const int base = s * 2048;
            HVX_UVector *hd = (HVX_UVector *)(h_row + base);
            const HVX_UVector *kd = (const HVX_UVector *)(kv_row + base);
            const HVX_UVector *kgv = (const HVX_UVector *)(j->kg + base);
            const HVX_UVector *qgv = (const HVX_UVector *)(j->qg + base);
            const HVX_UVector *cgv = (const HVX_UVector *)(j->cg + base);

            // Step A: optional combine of layer 0 residual into hidden[i][base..] + sum of squares of query & key
            HVX_Vector sum_k = Q6_V_vzero();
            HVX_Vector sum_q = Q6_V_vzero();
            if (j->do_combine) {
                const HVX_Vector vinj = constant_sf(inj_r[s]);
                for (int v = 0; v < 64; ++v) {
                    const HVX_Vector qv = Q6_Vsf_vadd_VsfVsf(hd[v], Q6_Vsf_vmpy_VsfVsf(sub_v[v], vinj));
                    hd[v] = qv;
                    const HVX_Vector kv = kd[v];
                    sum_q = Q6_Vsf_vadd_VsfVsf(sum_q, Q6_Vsf_vmpy_VsfVsf(qv, qv));
                    sum_k = Q6_Vsf_vadd_VsfVsf(sum_k, Q6_Vsf_vmpy_VsfVsf(kv, kv));
                }
            } else {
                for (int v = 0; v < 64; ++v) {
                    const HVX_Vector qv = hd[v];
                    const HVX_Vector kv = kd[v];
                    sum_q = Q6_Vsf_vadd_VsfVsf(sum_q, Q6_Vsf_vmpy_VsfVsf(qv, qv));
                    sum_k = Q6_Vsf_vadd_VsfVsf(sum_k, Q6_Vsf_vmpy_VsfVsf(kv, kv));
                }
            }
            const float fk = ple_exact_rsqrt_f32(ple_hsum_sf(sum_k) * inv_hidden + 1e-6f);
            const float fq = ple_exact_rsqrt_f32(ple_hsum_sf(sum_q) * inv_hidden + 1e-6f);
            const HVX_Vector vfk = constant_sf(fk);
            const HVX_Vector vfq = constant_sf(fq);

            // Step B: dot(norm(key, kg), norm(query, qg))
            HVX_Vector dot_acc = Q6_V_vzero();
            for (int v = 0; v < 64; ++v) {
                const HVX_Vector nk = Q6_Vsf_vmpy_VsfVsf(kd[v], Q6_Vsf_vmpy_VsfVsf(vfk, kgv[v]));
                const HVX_Vector nq = Q6_Vsf_vmpy_VsfVsf(hd[v], Q6_Vsf_vmpy_VsfVsf(vfq, qgv[v]));
                dot_acc = Q6_Vsf_vadd_VsfVsf(dot_acc, Q6_Vsf_vmpy_VsfVsf(nk, nq));
            }
            const float score = ple_hsum_sf(dot_acc) * inv_sqrt_hidden;
            const float abs_s = score < 0.f ? -score : score;
            const float clamped = abs_s > 1e-6f ? abs_s : 1e-6f;
            float rt = ple_exact_sqrt_f32(clamped);
            if (score < 0.f) rt = -rt;
            const float gate = 1.0f / (1.0f + expf(-rt));
            const HVX_Vector vgate = constant_sf(gate);

            // Step C: val = vp * gate; hidden += val; norm(val, cg) -> hist_row
            const HVX_UVector *vv = (const HVX_UVector *)vp;
            HVX_UVector *hstv = (HVX_UVector *)(hist_row + base);
            HVX_Vector sum_h = Q6_V_vzero();
            for (int v = 0; v < 64; ++v) {
                const HVX_Vector val = Q6_Vsf_vmpy_VsfVsf(vv[v], vgate);
                hstv[v] = val;
                hd[v] = Q6_Vsf_vadd_VsfVsf(hd[v], val);
                sum_h = Q6_Vsf_vadd_VsfVsf(sum_h, Q6_Vsf_vmpy_VsfVsf(val, val));
            }
            const float fc = ple_exact_rsqrt_f32(ple_hsum_sf(sum_h) * inv_hidden + 1e-6f);
            const HVX_Vector vfc = constant_sf(fc);
            for (int v = 0; v < 64; ++v)
                hstv[v] = Q6_Vsf_vmpy_VsfVsf(hstv[v], Q6_Vsf_vmpy_VsfVsf(vfc, cgv[v]));
        }
    }
    qstream_token_done(j->done);
}

typedef struct {
    float *hidden;           // [rows, 8192]
    const float *hist;       // [rows, 8192]
    const float *prev_hist;  // [10, 8192] (ring buffer indexed by past % 10)
    const float *filter;     // [4, 8192] FP32 transposed (tap-major: tap k at k*8192 + j)
    int rows, start_pos, worker;
    QstreamToken *done;
} PlePass2Job;

static __attribute__((noinline)) void ple_pass2_worker(void *opaque) {
    PlePass2Job *j = opaque;
    const HVX_UVector *f0 = (const HVX_UVector *)(j->filter + 0 * 8192);
    const HVX_UVector *f1 = (const HVX_UVector *)(j->filter + 1 * 8192);
    const HVX_UVector *f2 = (const HVX_UVector *)(j->filter + 2 * 8192);
    const HVX_UVector *f3 = (const HVX_UVector *)(j->filter + 3 * 8192);
    for (int i = j->worker; i < j->rows; i += DENSE_WORKERS) {
        const int pos = j->start_pos + i;
        const HVX_UVector *src[4];
        for (int k = 0; k < 4; ++k) {
            const int past = pos - 3 * (3 - k);
            if (past < 0) src[k] = NULL;
            else if (past < j->start_pos) src[k] = (const HVX_UVector *)(j->prev_hist + (size_t)(past % 10) * 8192);
            else src[k] = (const HVX_UVector *)(j->hist + (size_t)(past - j->start_pos) * 10240);
        }
        HVX_UVector *dst = (HVX_UVector *)(j->hidden + (size_t)i * 8192);
        for (int v = 0; v < 256; v += 2) {
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
            if (src[0]) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(src[0][v], f0[v]));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(src[0][v + 1], f0[v + 1]));
            }
            if (src[1]) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(src[1][v], f1[v]));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(src[1][v + 1], f1[v + 1]));
            }
            if (src[2]) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(src[2][v], f2[v]));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(src[2][v + 1], f2[v + 1]));
            }
            if (src[3]) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(src[3][v], f3[v]));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(src[3][v + 1], f3[v + 1]));
            }
            HVX_Vector s0, s1;
            sigmoid_sf_pair(a0, a1, &s0, &s1);
            dst[v]     = Q6_Vsf_vadd_VsfVsf(dst[v], Q6_Vsf_vmpy_VsfVsf(a0, s0));
            dst[v + 1] = Q6_Vsf_vadd_VsfVsf(dst[v + 1], Q6_Vsf_vmpy_VsfVsf(a1, s1));
        }
    }
    qstream_token_done(j->done);
}

int qstream_ple_apply_state(remote_handle64 h,
                            int arena_q4, int off_ple_kv,
                            int arena_param,
                            int off_norm_key, int off_norm_query,
                            int off_norm_conv, int off_conv_filter,
                            int scratch_arena,
                            int state_arena, int off_hidden, int off_sub, int off_inj,
                            int rows, int start_pos, int do_combine,
                            const float *ple_emb, int nemb,
                            float *ple_hist, int nhist) {
    if (arena_q4 < 0 || arena_q4 >= HMX_MAX_ARENAS || off_ple_kv < 0 || (off_ple_kv & 127) ||
        arena_param < 0 || arena_param >= HMX_MAX_ARENAS ||
        off_norm_key < 0 || (off_norm_key & 127) || off_norm_query < 0 || (off_norm_query & 127) ||
        off_norm_conv < 0 || (off_norm_conv & 127) || off_conv_filter < 0 || (off_conv_filter & 127) ||
        scratch_arena < 0 || scratch_arena >= HMX_MAX_ARENAS ||
        state_arena < 0 || state_arena >= HMX_MAX_ARENAS ||
        off_hidden < 0 || (off_hidden & 127) || off_sub < 0 || (off_sub & 127) || off_inj < 0 || (off_inj & 127) ||
        rows < 1 || rows > 1024 || start_pos < 0 ||
        !ple_emb || nemb != rows * 2048 || !ple_hist || nhist != 10 * 8192)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    if (!mem || !mem->arenas[arena_q4].base || !mem->arenas[arena_param].base ||
        !mem->arenas[scratch_arena].base || !mem->arenas[state_arena].base)
        return 22;
    const size_t kv_w_bytes = dense_weight_bytes(HMX_QTYPE_Q4_0, 2048, 10240);
    const size_t sc_kv_bytes = (size_t)rows * 10240 * sizeof(float);
    const size_t st_bytes = (size_t)mem->arenas[state_arena].bytes;
    if ((size_t)off_ple_kv + kv_w_bytes > (size_t)mem->arenas[arena_q4].bytes ||
        sc_kv_bytes > (size_t)mem->arenas[scratch_arena].bytes ||
        (size_t)off_hidden + (size_t)rows * 8192 * sizeof(float) > st_bytes ||
        (do_combine && ((size_t)off_sub + (size_t)rows * 2048 * sizeof(float) > st_bytes ||
                        (size_t)off_inj + (size_t)rows * 4 * sizeof(float) > st_bytes)))
        return 22;

    // 1. HMX Q4 GEMM: ple_emb [rows, 2048] -> [ple_key(8192), ple_value(2048)] in scratch_arena (40 MiB <= 64.25 MiB!)
    float *sc_kv = (float *)mem->arenas[scratch_arena].base;
    DenseOutTarget tgt = {.split_gdn = 0, .output = sc_kv};
    int rc = hmx_dense_gemm_core(h, mem, mem->arenas[arena_q4].base + off_ple_kv,
                                 HMX_QTYPE_Q4_0, 2048, 10240, rows, ple_emb, &tgt);
    if (rc) return rc;

    float *dsp_hidden = (float *)(mem->arenas[state_arena].base + off_hidden);
    const float *dsp_sub = (const float *)(mem->arenas[state_arena].base + off_sub);
    const float *dsp_inj = (const float *)(mem->arenas[state_arena].base + off_inj);
    const float *kg = (const float *)(mem->arenas[arena_param].base + off_norm_key);
    const float *qg = (const float *)(mem->arenas[arena_param].base + off_norm_query);
    const float *cg = (const float *)(mem->arenas[arena_param].base + off_norm_conv);
    const float *flt = (const float *)(mem->arenas[arena_param].base + off_conv_filter);

    QstreamPool pool = qstream_pool(h);
    qurt_hvx_unlock();

    // 2. Pass 1: optional layer-0 combine + norm/dot/gate + value residual + in-place norm(hist) into sc_kv[row, 0..8191]
    {
        PlePass1Job p1[DENSE_WORKERS];
        QstreamToken d1;
        qstream_token_init(pool, &d1, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            p1[w] = (PlePass1Job){dsp_hidden, dsp_sub, dsp_inj, sc_kv, kg, qg, cg,
                                  rows, do_combine, w, &d1};
            if (qstream_submit(pool, (worker_pool_job_t){ple_pass1_worker, p1 + w}))
                ple_pass1_worker(p1 + w);
        }
        qstream_token_wait(&d1);
    }

    // 3. Pass 2: causal dilated depthwise conv1d + SiLU residual into dsp_hidden (stride 10240 in sc_kv)
    {
        PlePass2Job p2[DENSE_WORKERS];
        QstreamToken d2;
        qstream_token_init(pool, &d2, DENSE_WORKERS);
        for (int w = 0; w < DENSE_WORKERS; ++w) {
            p2[w] = (PlePass2Job){dsp_hidden, sc_kv, ple_hist, flt, rows, start_pos, w, &d2};
            if (qstream_submit(pool, (worker_pool_job_t){ple_pass2_worker, p2 + w}))
                ple_pass2_worker(p2 + w);
        }
        qstream_token_wait(&d2);
    }

    // 4. Update 10-row ple_hist ring buffer with last <=10 rows of sc_kv[row, 0..8191]
    const int tail_start = rows > 10 ? rows - 10 : 0;
    for (int i = tail_start; i < rows; ++i) {
        memcpy(ple_hist + (size_t)((start_pos + i) % 10) * 8192,
               sc_kv + (size_t)i * 10240, 8192 * sizeof(float));
    }
    return 0;
}

int qstream_hmx_arena_map_rw(remote_handle64 h, int slot, int fd, int bytes);

#else
int qstream_ple_apply_state(remote_handle64 h,
                            int arena_q4, int off_ple_kv,
                            int arena_param,
                            int off_norm_key, int off_norm_query,
                            int off_norm_conv, int off_conv_filter,
                            int scratch_arena,
                            int state_arena, int off_hidden, int off_sub, int off_inj,
                            int rows, int start_pos, int do_combine,
                            const float *ple_emb, int nemb,
                            float *ple_hist, int nhist) {
    (void)h; (void)arena_q4; (void)off_ple_kv; (void)arena_param;
    (void)off_norm_key; (void)off_norm_query; (void)off_norm_conv; (void)off_conv_filter;
    (void)scratch_arena; (void)state_arena; (void)off_hidden; (void)off_sub; (void)off_inj;
    (void)rows; (void)start_pos; (void)do_combine; (void)ple_emb; (void)nemb; (void)ple_hist; (void)nhist;
    return 95;
}
int qstream_hmx_dense_gemm(remote_handle64 h, int arena, int offset, int qtype, int k, int n, int rows,
                           const float *input, int nx, float *output, int ny) {
    (void)h; (void)arena; (void)offset; (void)qtype; (void)k; (void)n; (void)rows;
    (void)input; (void)nx; (void)output; (void)ny;
    return 95;
}
int qstream_hmx_hc_mix(remote_handle64 h, int arena_q2, int off_down_inj, int off_up,
                       int arena_norm, int off_norm, int rows,
                       const float *hidden, int nh, float *out, int no, float *inject, int ni) {
    (void)h; (void)arena_q2; (void)off_down_inj; (void)off_up; (void)arena_norm; (void)off_norm;
    (void)rows; (void)hidden; (void)nh; (void)out; (void)no; (void)inject; (void)ni;
    return 95;
}
int qstream_state_sync(remote_handle64 h, int state_arena, int off_hidden, int off_sub, int off_inj,
                       int rows, int do_combine, int flush_row0, int flush_rows, int dir) {
    (void)h; (void)state_arena; (void)off_hidden; (void)off_sub; (void)off_inj;
    (void)rows; (void)do_combine; (void)flush_row0; (void)flush_rows; (void)dir;
    return 95;
}
int qstream_hmx_hc_mix_state(remote_handle64 h, int arena_q2, int off_down_inj, int off_up,
                             int arena_norm, int off_norm,
                             int state_arena, int off_hidden, int off_x, int off_sub, int off_inj,
                             int scratch_arena, int router_arena, int off_router,
                             int rows, int flags,
                             int *route_ids, int nroute_ids, float *route_probs, int nroute_probs) {
    (void)h; (void)arena_q2; (void)off_down_inj; (void)off_up; (void)arena_norm; (void)off_norm;
    (void)state_arena; (void)off_hidden; (void)off_x; (void)off_sub; (void)off_inj;
    (void)scratch_arena; (void)router_arena; (void)off_router; (void)rows; (void)flags;
    (void)route_ids; (void)nroute_ids; (void)route_probs; (void)nroute_probs;
    return 95;
}
int qstream_hmx_dense_gemm_from_state(remote_handle64 h, int arena, int offset, int qtype, int k, int n, int rows,
                                      int state_arena, int state_off, float *output, int ny) {
    (void)h; (void)arena; (void)offset; (void)qtype; (void)k; (void)n; (void)rows;
    (void)state_arena; (void)state_off; (void)output; (void)ny;
    return 95;
}
#endif
