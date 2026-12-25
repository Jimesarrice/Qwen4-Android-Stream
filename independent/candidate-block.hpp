#pragma once
#include "batch.hpp"
#include <optional>
#include <atomic>
#include <omp.h>
#include <sys/auxv.h>
#include <asm/hwcap.h>

inline bool parallel_pack = false, q2_tiles = false;
inline bool layer_pack = false;
inline std::atomic<size_t> pack_teams_saved{0};
inline std::atomic<size_t> pack_calls{0}, q2_tile_calls{0};
inline bool projection_i8mm = false;
inline bool reuse_q4_rows = false, reuse_q2_rows = false;
// Count physical products separately from OpenMP teams launched.
inline std::atomic<size_t> reuse_q4_teams{0}, reuse_q2_teams{0}, reuse_saved_teams{0};
inline std::atomic<size_t> i8mm_calls{0};
inline bool has_i8mm() {
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
}

inline int projection_weight = 100;
inline std::atomic<size_t> weighted_projections{0};

// Only change row ownership. The two fastest cores are first in the pinned team.
// On SM8850 (2 Oryon Prime @ 4.6GHz + 4 Perf @ 3.6GHz), projection_weight=100 leaves
// Prime cores idle waiting for Perf cores at the static barrier. Default to 125 when
// pinned to 6 heterogeneous cores unless overridden by QSTREAM_PROJECTION_WEIGHT.
template<class F>
inline void projection_rows(int rows, const F &fn) {
    if (projection_weight == 100 || rows < 64) {
#pragma omp parallel for schedule(static) if (rows >= 64)
        for (int row = 0; row < rows; ++row) fn(row);
        return;
    }
    weighted_projections.fetch_add(1, std::memory_order_relaxed);
#pragma omp parallel
    {
        const int t = omp_get_thread_num(), nt = omp_get_num_threads();
        auto units = [](int n) { return 100 * n + (projection_weight - 100) * std::min(n, 2); };
        const int first = int(int64_t(rows) * units(t) / units(nt));
        const int last = int(int64_t(rows) * units(t + 1) / units(nt));
        for (int row = first; row < last; ++row) fn(row);
    }
}

// The gate has 256 FP32 rows. Keep two independent dot products per
// candidate in registers, with the same four-lane accumulation as project_rows.
inline bool route_tiles = false, direct_pairs = false;
inline std::atomic<size_t> route_tile_calls{0}, direct_pair_calls{0};
template<int N>
inline BatchRows route_product(const Tensor &w, const BatchRows &x) {
    BatchRows y(N, Vec(w.rows));
    const float *inputs[N];
    for (int i = 0; i < N; ++i) {
        if (int(x[i].size()) != w.cols) throw std::runtime_error("router width");
        inputs[i] = x[i].data();
    }
    route_tile_calls.fetch_add(1, std::memory_order_relaxed);
    // 4-row fused FP32 router product: shares every activation load across 4 router rows
    // (cutting activation loads 2x vs 2-row pair) while keeping exact 4-lane vfmaq order!
    projection_rows(w.rows / 4, [&](int quad) {
        const float *r0 = reinterpret_cast<const float *>(w.data) + (4 * quad + 0) * 2048;
        const float *r1 = r0 + 2048, *r2 = r1 + 2048, *r3 = r2 + 2048;
        float32x4_t s0[N] = {}, s1[N] = {}, s2[N] = {}, s3[N] = {};
        for (int j = 0; j < 2048; j += 4) {
            if ((j & 63) == 0 && j + 64 < 2048) {
                __builtin_prefetch(r0 + j + 64, 0, 0);
                __builtin_prefetch(r1 + j + 64, 0, 0);
                __builtin_prefetch(r2 + j + 64, 0, 0);
                __builtin_prefetch(r3 + j + 64, 0, 0);
            }
            const float32x4_t w0 = vld1q_f32(r0 + j), w1 = vld1q_f32(r1 + j);
            const float32x4_t w2 = vld1q_f32(r2 + j), w3 = vld1q_f32(r3 + j);
#pragma clang loop unroll(full)
            for (int i = 0; i < N; ++i) {
                const float32x4_t inp = vld1q_f32(inputs[i] + j);
                s0[i] = vfmaq_f32(s0[i], inp, w0);
                s1[i] = vfmaq_f32(s1[i], inp, w1);
                s2[i] = vfmaq_f32(s2[i], inp, w2);
                s3[i] = vfmaq_f32(s3[i], inp, w3);
            }
        }
        for (int i = 0; i < N; ++i) {
            y[i][quad * 4 + 0] = vaddvq_f32(s0[i]);
            y[i][quad * 4 + 1] = vaddvq_f32(s1[i]);
            y[i][quad * 4 + 2] = vaddvq_f32(s2[i]);
            y[i][quad * 4 + 3] = vaddvq_f32(s3[i]);
        }
    });
    return y;
}
inline BatchRows route_projection(const Tensor &w, const BatchRows &x) {
    if (x.size() > 8) return project_tiles(x, [&](const BatchRows &tile) { return route_projection(w, tile); });
    if (route_tiles && w.kind == 0 && w.cols == 2048 && w.rows == 256) {
        switch (x.size()) {
            case 2: return route_product<2>(w, x);
            case 3: return route_product<3>(w, x);
            case 4: return route_product<4>(w, x);
            case 5: return route_product<5>(w, x);
            case 6: return route_product<6>(w, x);
            case 7: return route_product<7>(w, x);
            case 8: return route_product<8>(w, x);
        }
    }
    return project_rows(w, x);
}
inline bool uses_pairs(const Tensor &w) {
    return projection_i8mm && w.kind == 2 && w.rows >= 128 && !(w.rows & 1);
}

// Four speculative positions occupy the four SDOT lanes. We transpose the
// small activation block once and leave quantized weights in their mapped GGUF.
class CandidateBlockInput {
    friend class LayerInput;
    struct Group {
        int8x16_t words[4];
        float32x4_t scale, sum;
    };
    std::vector<Group> groups;
    int count, cols, packs;

    // Each worker owns complete 32-column blocks, including both halves and
    // all candidate lanes. No scratch activation vectors or shared lane stores.
    void quantize_block(const Vec *x, int b) {
        for (int t = 0; t < packs; ++t) {
            int8x16_t q[4][2] = {};
            float32x4_t scale = {};
            for (int i = 0; i < std::min(4, count - t * 4); ++i)
                scale[i] = Activation::quantize32(x[t * 4 + i].data() + b * 32, q[i]);
            if (groups.empty()) {
                // SMMLA consumes two eight-byte slices. No SDOT transpose or
                // Q2 sums are needed when every consumer uses this layout.
                auto &dst = paired[b * packs + t];
                dst.scale = scale;
                for (int h = 0; h < 2; ++h)
                    for (int k = 0; k < 2; ++k) {
                        auto a = vreinterpretq_s64_s8(q[2*k][h]);
                        auto b1 = vreinterpretq_s64_s8(q[2*k+1][h]);
                        dst.x[2*h][k] = vreinterpretq_s8_s64(vzip1q_s64(a, b1));
                        dst.x[2*h+1][k] = vreinterpretq_s8_s64(vzip2q_s64(a, b1));
                    }
                continue;
            }
            for (int h = 0; h < 2; ++h) {
                auto &dst = groups[(b * 2 + h) * packs + t];
                auto a = vreinterpretq_s32_s8(q[0][h]), c = vreinterpretq_s32_s8(q[2][h]);
                auto d = vreinterpretq_s32_s8(q[1][h]), e = vreinterpretq_s32_s8(q[3][h]);
                auto ac = vzipq_s32(a, c), de = vzipq_s32(d, e);
                for (int k = 0; k < 2; ++k) {
                    dst.words[k*2] = vreinterpretq_s8_s32(vzip1q_s32(ac.val[k], de.val[k]));
                    dst.words[k*2+1] = vreinterpretq_s8_s32(vzip2q_s32(ac.val[k], de.val[k]));
                }
                dst.scale = scale;
                for (int i = 0; i < 4; ++i) dst.sum[i] = float(vaddlvq_s8(q[i][h]));
            }
        }
    }

    static int32x4_t dot16(int32x4_t dot, const Group &input, int8x16_t q) {
        dot = vdotq_laneq_s32(dot, input.words[0], q, 0);
        dot = vdotq_laneq_s32(dot, input.words[1], q, 1);
        dot = vdotq_laneq_s32(dot, input.words[2], q, 2);
        return vdotq_laneq_s32(dot, input.words[3], q, 3);
    }

    // Each pair of 8-byte activation slices is the right operand of one
    // 2x2 product. Keep the weights in their original Q4_0 file layout.
    struct PairBlock {
        int8x16_t x[4][2];
        float32x4_t scale;
    };
    mutable std::vector<PairBlock> paired;
    void pack_pairs() const {
        if (!paired.empty()) return;
        paired.resize(size_t(cols / 32) * packs);
        for (int b = 0; b < cols / 32; ++b)
            for (int t = 0; t < packs; ++t) {
                auto &dst = paired[b * packs + t];
                for (int k = 0; k < 4; ++k) {
                    const auto &src = groups[(b * 2 + k / 2) * packs + t];
                    auto a = vreinterpretq_s32_s8(src.words[(k % 2) * 2]);
                    auto b1 = vreinterpretq_s32_s8(src.words[(k % 2) * 2 + 1]);
                    dst.x[k][0] = vreinterpretq_s8_s32(vzip1q_s32(a, b1));
                    dst.x[k][1] = vreinterpretq_s8_s32(vzip2q_s32(a, b1));
                }
                dst.scale = groups[b * 2 * packs + t].scale;
            }
    }
    template<int Packs>
    __attribute__((target("i8mm"), noinline))
    void pair_product(const Tensor &w, int row, Vec *out) const {
        const size_t stride = size_t(cols / 32) * 18;
        const uint8_t *a = w.data + size_t(row) * stride, *b = a + stride;
        float32x4_t sum0[Packs] = {}, sum1[Packs] = {};
        auto *in = paired.data();
        for (int col = 0; col < cols; col += 32, a += 18, b += 18, in += Packs) {
            if (col + 128 < cols) {
                __builtin_prefetch(a + 72, 0, 0);
                __builtin_prefetch(b + 72, 0, 0);
            }
            auto qa = vld1q_u8(a + 2), qb = vld1q_u8(b + 2);
            auto x = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qa), vreinterpretq_u64_u8(qb)));
            auto y = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qa), vreinterpretq_u64_u8(qb)));
            const uint8x16_t m = vdupq_n_u8(15), off = vdupq_n_u8(8);
            int8x16_t weights[4] = {
                vreinterpretq_s8_u8(vsubq_u8(vandq_u8(x,m),off)), vreinterpretq_s8_u8(vsubq_u8(vandq_u8(y,m),off)),
                vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(x,4),off)), vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(y,4),off))};
            for (int t = 0; t < Packs; ++t) {
                int32x4_t lo = {}, hi = {};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    lo = vmmlaq_s32(lo, weights[k], in[t].x[k][0]);
                    hi = vmmlaq_s32(hi, weights[k], in[t].x[k][1]);
                }
                auto d0 = vcombine_s32(vget_low_s32(lo), vget_low_s32(hi));
                auto d1 = vcombine_s32(vget_high_s32(lo), vget_high_s32(hi));
                sum0[t] = vfmaq_f32(sum0[t], vmulq_n_f32(in[t].scale,half_at(a)), vcvtq_f32_s32(d0));
                sum1[t] = vfmaq_f32(sum1[t], vmulq_n_f32(in[t].scale,half_at(b)), vcvtq_f32_s32(d1));
            }
        }
        store_row(out, row, sum0);
        store_row(out, row + 1, sum1);
    }
    // 0-ULP L1-pre-unpacked 4-row (quad) x 2-tile (16-row) Q4_0 I8MM batch product.
    // Unpacks 4 weight rows ONCE for the entire batch and shares every activation load across 4 output rows!
    __attribute__((target("i8mm"), noinline))
    static void quad_product_batch_2p(const Tensor &w, int row, const CandidateBlockInput *tiles, size_t ntiles, Vec *out) {
        const int cols = tiles[0].cols;
        const int nblocks = cols >> 5;
        const size_t stride = size_t(nblocks) * 18;
        const uint8_t *a = w.data + size_t(row) * stride, *b = a + stride;
        const uint8_t *c = b + stride, *d = c + stride;
        const uint8x16_t m = vdupq_n_u8(15), off = vdupq_n_u8(8);
        constexpr int MAX_BLOCKS = 256;
        if (nblocks <= MAX_BLOCKS) {
            int8x16_t w0_buf[MAX_BLOCKS][4], w1_buf[MAX_BLOCKS][4];
            float ha_buf[MAX_BLOCKS], hb_buf[MAX_BLOCKS], hc_buf[MAX_BLOCKS], hd_buf[MAX_BLOCKS];
            for (int bl = 0; bl < nblocks; ++bl, a += 18, b += 18, c += 18, d += 18) {
                auto qa = vld1q_u8(a + 2), qb = vld1q_u8(b + 2);
                auto qc = vld1q_u8(c + 2), qd = vld1q_u8(d + 2);
                auto x0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qa), vreinterpretq_u64_u8(qb)));
                auto y0 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qa), vreinterpretq_u64_u8(qb)));
                auto x1 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qc), vreinterpretq_u64_u8(qd)));
                auto y1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qc), vreinterpretq_u64_u8(qd)));
                w0_buf[bl][0] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(x0, m), off));
                w0_buf[bl][1] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(y0, m), off));
                w0_buf[bl][2] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(x0, 4), off));
                w0_buf[bl][3] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(y0, 4), off));
                w1_buf[bl][0] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(x1, m), off));
                w1_buf[bl][1] = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(y1, m), off));
                w1_buf[bl][2] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(x1, 4), off));
                w1_buf[bl][3] = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(y1, 4), off));
                ha_buf[bl] = half_at(a); hb_buf[bl] = half_at(b);
                hc_buf[bl] = half_at(c); hd_buf[bl] = half_at(d);
            }
            size_t ti = 0;
            for (; ti + 2 <= ntiles; ti += 2) {
                if (tiles[ti].packs != 2 || tiles[ti+1].packs != 2) break;
                const auto *in0 = tiles[ti+0].paired.data();
                const auto *in1 = tiles[ti+1].paired.data();
                float32x4_t sa0 = {}, sb0 = {}, sc0 = {}, sd0 = {};
                float32x4_t sa1 = {}, sb1 = {}, sc1 = {}, sd1 = {};
                float32x4_t ta0 = {}, tb0 = {}, tc0 = {}, td0 = {};
                float32x4_t ta1 = {}, tb1 = {}, tc1 = {}, td1 = {};
                for (int bl = 0; bl < nblocks; ++bl, in0 += 2, in1 += 2) {
                    const int8x16_t u0 = w0_buf[bl][0], u1 = w0_buf[bl][1], u2 = w0_buf[bl][2], u3 = w0_buf[bl][3];
                    const int8x16_t v0 = w1_buf[bl][0], v1 = w1_buf[bl][1], v2 = w1_buf[bl][2], v3 = w1_buf[bl][3];
                    const float ha = ha_buf[bl], hb = hb_buf[bl], hc = hc_buf[bl], hd = hd_buf[bl];
                    #define STEP_QT(in_p, p, oa, ob, oc, od) do { \
                        const PairBlock &pb = (in_p)[p]; \
                        const int8x16_t ix00=pb.x[0][0], ix01=pb.x[0][1], ix10=pb.x[1][0], ix11=pb.x[1][1]; \
                        const int8x16_t ix20=pb.x[2][0], ix21=pb.x[2][1], ix30=pb.x[3][0], ix31=pb.x[3][1]; \
                        int32x4_t lo0 = {}, hi0 = {}, lo1 = {}, hi1 = {}; \
                        lo0 = vmmlaq_s32(lo0, u0, ix00); hi0 = vmmlaq_s32(hi0, u0, ix01); \
                        lo0 = vmmlaq_s32(lo0, u1, ix10); hi0 = vmmlaq_s32(hi0, u1, ix11); \
                        lo0 = vmmlaq_s32(lo0, u2, ix20); hi0 = vmmlaq_s32(hi0, u2, ix21); \
                        lo0 = vmmlaq_s32(lo0, u3, ix30); hi0 = vmmlaq_s32(hi0, u3, ix31); \
                        lo1 = vmmlaq_s32(lo1, v0, ix00); hi1 = vmmlaq_s32(hi1, v0, ix01); \
                        lo1 = vmmlaq_s32(lo1, v1, ix10); hi1 = vmmlaq_s32(hi1, v1, ix11); \
                        lo1 = vmmlaq_s32(lo1, v2, ix20); hi1 = vmmlaq_s32(hi1, v2, ix21); \
                        lo1 = vmmlaq_s32(lo1, v3, ix30); hi1 = vmmlaq_s32(hi1, v3, ix31); \
                        const float32x4_t sc = pb.scale; \
                        oa = vfmaq_f32(oa, vmulq_n_f32(sc, ha), vcvtq_f32_s32(vcombine_s32(vget_low_s32(lo0), vget_low_s32(hi0)))); \
                        ob = vfmaq_f32(ob, vmulq_n_f32(sc, hb), vcvtq_f32_s32(vcombine_s32(vget_high_s32(lo0), vget_high_s32(hi0)))); \
                        oc = vfmaq_f32(oc, vmulq_n_f32(sc, hc), vcvtq_f32_s32(vcombine_s32(vget_low_s32(lo1), vget_low_s32(hi1)))); \
                        od = vfmaq_f32(od, vmulq_n_f32(sc, hd), vcvtq_f32_s32(vcombine_s32(vget_high_s32(lo1), vget_high_s32(hi1)))); \
                    } while (0)
                    STEP_QT(in0, 0, sa0, sb0, sc0, sd0);
                    STEP_QT(in0, 1, sa1, sb1, sc1, sd1);
                    STEP_QT(in1, 0, ta0, tb0, tc0, td0);
                    STEP_QT(in1, 1, ta1, tb1, tc1, td1);
                    #undef STEP_QT
                }
                float32x4_t za[2]={sa0,sa1}, zb[2]={sb0,sb1}, zc[2]={sc0,sc1}, zd[2]={sd0,sd1};
                float32x4_t wa[2]={ta0,ta1}, wb[2]={tb0,tb1}, wc[2]={tc0,tc1}, wd[2]={td0,td1};
                tiles[ti+0].store_row(out + 8*(ti+0), row+0, za); tiles[ti+0].store_row(out + 8*(ti+0), row+1, zb);
                tiles[ti+0].store_row(out + 8*(ti+0), row+2, zc); tiles[ti+0].store_row(out + 8*(ti+0), row+3, zd);
                tiles[ti+1].store_row(out + 8*(ti+1), row+0, wa); tiles[ti+1].store_row(out + 8*(ti+1), row+1, wb);
                tiles[ti+1].store_row(out + 8*(ti+1), row+2, wc); tiles[ti+1].store_row(out + 8*(ti+1), row+3, wd);
            }
            for (; ti < ntiles; ++ti) {
                auto *dst = out + 8 * ti;
                if (tiles[ti].packs == 2) tiles[ti].quad_product<2>(w, row, dst);
                else tiles[ti].quad_product<1>(w, row, dst);
            }
            return;
        }
        for (size_t ti = 0; ti < ntiles; ++ti) {
            auto *dst = out + 8 * ti;
            if (tiles[ti].packs == 2) tiles[ti].quad_product<2>(w, row, dst);
            else tiles[ti].quad_product<1>(w, row, dst);
        }
    }

    // 4-row fused Q4_0 I8MM product: shares every activation pair load across 4 adjacent rows,
    // cutting activation register loads 2x and hiding smmla latency on Oryon cores!
    template<int Packs>
    __attribute__((target("i8mm"), noinline))
    void quad_product(const Tensor &w, int row, Vec *out) const {
        const size_t stride = size_t(cols / 32) * 18;
        const uint8_t *a = w.data + size_t(row) * stride, *b = a + stride;
        const uint8_t *c = b + stride, *d = c + stride;
        float32x4_t s0[Packs] = {}, s1[Packs] = {}, s2[Packs] = {}, s3[Packs] = {};
        auto *in = paired.data();
        const uint8x16_t m = vdupq_n_u8(15), off = vdupq_n_u8(8);
        for (int col = 0; col < cols; col += 32, a += 18, b += 18, c += 18, d += 18, in += Packs) {
            if (col + 128 < cols) {
                __builtin_prefetch(a + 72, 0, 0);
                __builtin_prefetch(b + 72, 0, 0);
                __builtin_prefetch(c + 72, 0, 0);
                __builtin_prefetch(d + 72, 0, 0);
            }
            auto qa = vld1q_u8(a + 2), qb = vld1q_u8(b + 2);
            auto qc = vld1q_u8(c + 2), qd = vld1q_u8(d + 2);
            auto x0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qa), vreinterpretq_u64_u8(qb)));
            auto y0 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qa), vreinterpretq_u64_u8(qb)));
            auto x1 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(qc), vreinterpretq_u64_u8(qd)));
            auto y1 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(qc), vreinterpretq_u64_u8(qd)));
            int8x16_t w0[4] = {
                vreinterpretq_s8_u8(vsubq_u8(vandq_u8(x0,m),off)), vreinterpretq_s8_u8(vsubq_u8(vandq_u8(y0,m),off)),
                vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(x0,4),off)), vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(y0,4),off))};
            int8x16_t w1[4] = {
                vreinterpretq_s8_u8(vsubq_u8(vandq_u8(x1,m),off)), vreinterpretq_s8_u8(vsubq_u8(vandq_u8(y1,m),off)),
                vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(x1,4),off)), vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(y1,4),off))};
            const float ha = half_at(a), hb = half_at(b), hc = half_at(c), hd = half_at(d);
            for (int t = 0; t < Packs; ++t) {
                int32x4_t lo0 = {}, hi0 = {}, lo1 = {}, hi1 = {};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int8x16_t ix0 = in[t].x[k][0], ix1 = in[t].x[k][1];
                    lo0 = vmmlaq_s32(lo0, w0[k], ix0);
                    hi0 = vmmlaq_s32(hi0, w0[k], ix1);
                    lo1 = vmmlaq_s32(lo1, w1[k], ix0);
                    hi1 = vmmlaq_s32(hi1, w1[k], ix1);
                }
                const float32x4_t sc = in[t].scale;
                s0[t] = vfmaq_f32(s0[t], vmulq_n_f32(sc, ha), vcvtq_f32_s32(vcombine_s32(vget_low_s32(lo0), vget_low_s32(hi0))));
                s1[t] = vfmaq_f32(s1[t], vmulq_n_f32(sc, hb), vcvtq_f32_s32(vcombine_s32(vget_high_s32(lo0), vget_high_s32(hi0))));
                s2[t] = vfmaq_f32(s2[t], vmulq_n_f32(sc, hc), vcvtq_f32_s32(vcombine_s32(vget_low_s32(lo1), vget_low_s32(hi1))));
                s3[t] = vfmaq_f32(s3[t], vmulq_n_f32(sc, hd), vcvtq_f32_s32(vcombine_s32(vget_high_s32(lo1), vget_high_s32(hi1))));
            }
        }
        store_row(out, row,     s0);
        store_row(out, row + 1, s1);
        store_row(out, row + 2, s2);
        store_row(out, row + 3, s3);
    }
    template<int Packs>
    BatchRows multiply_q4(const Tensor &w) const {
        BatchRows out(count, Vec(w.rows));
        if (uses_pairs(w)) {
            pack_pairs();
            i8mm_calls.fetch_add(1, std::memory_order_relaxed);
            if ((w.rows & 3) == 0 && w.rows >= 256) {
                projection_rows(w.rows / 4, [&](int quad) { quad_product<Packs>(w, quad * 4, out.data()); });
            } else {
                projection_rows(w.rows / 2, [&](int pair) { pair_product<Packs>(w, pair * 2, out.data()); });
            }
            return out;
        }
        projection_rows(w.rows, [&](int row) {
            float32x4_t total[Packs] = {};
            const Group *input = groups.data();
            auto block = w.data + size_t(row) * w.stride();
            for (int col = 0; col < cols; col += 32, block += 18, input += 2 * Packs) {
                auto raw = vld1q_u8(block + 2);
                auto lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(15))), vdupq_n_s8(8));
                auto hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));
                float d = half_at(block);
                for (int tile = 0; tile < Packs; ++tile) {
                    auto dot = dot16(vdupq_n_s32(0), input[tile], lo);
                    dot = dot16(dot, input[Packs + tile], hi);
                    auto scale = vmulq_n_f32(input[tile].scale, d);
                    total[tile] = vfmaq_f32(total[tile], scale, vcvtq_f32_s32(dot));
                }
            }
            store_row(out.data(), row, total);
        });
        return out;
    }
    template<int Packs>
    void store_row(Vec *out, int row, const float32x4_t (&total)[Packs]) const {
        float lanes[Packs * 4];
        for (int tile = 0; tile < Packs; ++tile)
            vst1q_f32(lanes + tile * 4, total[tile]);
        for (int i = 0; i < count; ++i)
            out[i][row] = lanes[i];
    }
    // A Q2_K block contains two 128-column halves. Decode four scales and
    // biases together and use constant shifts without regrouping the FMAs.
    template<int Packs>
    void q2_dot(const Tensor &w, int row, float32x4_t (&total)[Packs]) const {
        auto block = w.data + size_t(row) * w.stride();
        const Group *input = groups.data();
        const uint8x16_t mask3 = vdupq_n_u8(3);
        const uint32x4_t mask15 = vdupq_n_u32(15);
        for (int col = 0; col < cols; col += 256, block += 84) {
            if (col + 256 < cols) __builtin_prefetch(block + 84, 0, 0);
            float d = half_at(block + 80), m = half_at(block + 82);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                auto meta = vmovl_u8(vld1_u8(block + 8 * h));
                auto even = vld1q_u8(block + 16 + h * 32);
                auto odd = vld1q_u8(block + 32 + h * 32);
                // Extract all 8 2-bit slices with constant immediate shifts (no vshlq_u8!)
                int8x16_t q_arr[8];
                q_arr[0] = vreinterpretq_s8_u8(vandq_u8(even, mask3));
                q_arr[1] = vreinterpretq_s8_u8(vandq_u8(odd, mask3));
                q_arr[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(even, 2), mask3));
                q_arr[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(odd, 2), mask3));
                q_arr[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(even, 4), mask3));
                q_arr[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(odd, 4), mask3));
                q_arr[6] = vreinterpretq_s8_u8(vshrq_n_u8(even, 6));
                q_arr[7] = vreinterpretq_s8_u8(vshrq_n_u8(odd, 6));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto s = vmovl_u16(j ? vget_high_u16(meta) : vget_low_u16(meta));
                    auto sc = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s, mask15)), d);
                    auto bias = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s, 4)), -m);
                    float sc_arr[4], bias_arr[4];
                    vst1q_f32(sc_arr, sc);
                    vst1q_f32(bias_arr, bias);
#pragma unroll
                    for (int k = 0; k < 4; ++k, input += Packs) {
                        const int8x16_t q = q_arr[j * 4 + k];
                        const float sck = sc_arr[k], bk = bias_arr[k];
                        for (int t = 0; t < Packs; ++t) {
                            auto dot = dot16(vdupq_n_s32(0), input[t], q);
                            auto v = vfmaq_n_f32(vmulq_n_f32(input[t].sum, bk), vcvtq_f32_s32(dot), sck);
                            total[t] = vfmaq_f32(total[t], input[t].scale, v);
                        }
                    }
                }
            }
        }
    }
    // 2-row fused Q2_K dot product: shares every Group activation load across two adjacent
    // output rows, halving activation L1/L2 traffic while keeping exact per-row FMA order!
    template<int Packs>
    void q2_dot2(const Tensor &w, int row, float32x4_t (&tot0)[Packs], float32x4_t (&tot1)[Packs]) const {
        const uint8_t *b0 = w.data + size_t(row) * w.stride();
        const uint8_t *b1 = b0 + w.stride();
        const Group *input = groups.data();
        const uint8x16_t mask3 = vdupq_n_u8(3);
        const uint32x4_t mask15 = vdupq_n_u32(15);
        for (int col = 0; col < cols; col += 256, b0 += 84, b1 += 84) {
            if (col + 256 < cols) {
                __builtin_prefetch(b0 + 84, 0, 0);
                __builtin_prefetch(b1 + 84, 0, 0);
            }
            const float d0 = half_at(b0 + 80), m0 = half_at(b0 + 82);
            const float d1 = half_at(b1 + 80), m1 = half_at(b1 + 82);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                auto meta0 = vmovl_u8(vld1_u8(b0 + 8 * h));
                auto meta1 = vmovl_u8(vld1_u8(b1 + 8 * h));
                auto ev0 = vld1q_u8(b0 + 16 + h * 32), od0 = vld1q_u8(b0 + 32 + h * 32);
                auto ev1 = vld1q_u8(b1 + 16 + h * 32), od1 = vld1q_u8(b1 + 32 + h * 32);
                int8x16_t q0[8], q1[8];
                q0[0] = vreinterpretq_s8_u8(vandq_u8(ev0, mask3));
                q0[1] = vreinterpretq_s8_u8(vandq_u8(od0, mask3));
                q0[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev0, 2), mask3));
                q0[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od0, 2), mask3));
                q0[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev0, 4), mask3));
                q0[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od0, 4), mask3));
                q0[6] = vreinterpretq_s8_u8(vshrq_n_u8(ev0, 6));
                q0[7] = vreinterpretq_s8_u8(vshrq_n_u8(od0, 6));
                q1[0] = vreinterpretq_s8_u8(vandq_u8(ev1, mask3));
                q1[1] = vreinterpretq_s8_u8(vandq_u8(od1, mask3));
                q1[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev1, 2), mask3));
                q1[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od1, 2), mask3));
                q1[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev1, 4), mask3));
                q1[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od1, 4), mask3));
                q1[6] = vreinterpretq_s8_u8(vshrq_n_u8(ev1, 6));
                q1[7] = vreinterpretq_s8_u8(vshrq_n_u8(od1, 6));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto s0 = vmovl_u16(j ? vget_high_u16(meta0) : vget_low_u16(meta0));
                    auto s1 = vmovl_u16(j ? vget_high_u16(meta1) : vget_low_u16(meta1));
                    float sc0[4], bi0[4], sc1[4], bi1[4];
                    vst1q_f32(sc0, vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s0, mask15)), d0));
                    vst1q_f32(bi0, vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s0, 4)), -m0));
                    vst1q_f32(sc1, vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s1, mask15)), d1));
                    vst1q_f32(bi1, vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s1, 4)), -m1));
#pragma unroll
                    for (int k = 0; k < 4; ++k, input += Packs) {
                        const int8x16_t wq0 = q0[j * 4 + k], wq1 = q1[j * 4 + k];
                        const float ksc0 = sc0[k], kbi0 = bi0[k], ksc1 = sc1[k], kbi1 = bi1[k];
                        for (int t = 0; t < Packs; ++t) {
                            const Group &in = input[t];
                            auto dot0 = dot16(vdupq_n_s32(0), in, wq0);
                            auto dot1 = dot16(vdupq_n_s32(0), in, wq1);
                            auto v0 = vfmaq_n_f32(vmulq_n_f32(in.sum, kbi0), vcvtq_f32_s32(dot0), ksc0);
                            auto v1 = vfmaq_n_f32(vmulq_n_f32(in.sum, kbi1), vcvtq_f32_s32(dot1), ksc1);
                            tot0[t] = vfmaq_f32(tot0[t], in.scale, v0);
                            tot1[t] = vfmaq_f32(tot1[t], in.scale, v1);
                        }
                    }
                }
            }
        }
    }
    // 4-row fused Q2_K dot product: shares every Group activation load across four adjacent
    // output rows, cutting activation L1/L2 traffic 4x while keeping exact per-row FMA order!
    template<int Packs>
    void q2_dot4(const Tensor &w, int row,
                 float32x4_t (&tot0)[Packs], float32x4_t (&tot1)[Packs],
                 float32x4_t (&tot2)[Packs], float32x4_t (&tot3)[Packs]) const {
        const size_t st = w.stride();
        const uint8_t *b0 = w.data + size_t(row) * st;
        const uint8_t *b1 = b0 + st, *b2 = b1 + st, *b3 = b2 + st;
        const Group *input = groups.data();
        const uint8x16_t mask3 = vdupq_n_u8(3);
        const uint32x4_t mask15 = vdupq_n_u32(15);
        for (int col = 0; col < cols; col += 256, b0 += 84, b1 += 84, b2 += 84, b3 += 84) {
            if (col + 256 < cols) {
                __builtin_prefetch(b0 + 84, 0, 0);
                __builtin_prefetch(b1 + 84, 0, 0);
                __builtin_prefetch(b2 + 84, 0, 0);
                __builtin_prefetch(b3 + 84, 0, 0);
            }
            const float d0 = half_at(b0 + 80), m0 = half_at(b0 + 82);
            const float d1 = half_at(b1 + 80), m1 = half_at(b1 + 82);
            const float d2 = half_at(b2 + 80), m2 = half_at(b2 + 82);
            const float d3 = half_at(b3 + 80), m3 = half_at(b3 + 82);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                auto meta0 = vmovl_u8(vld1_u8(b0 + 8 * h));
                auto meta1 = vmovl_u8(vld1_u8(b1 + 8 * h));
                auto meta2 = vmovl_u8(vld1_u8(b2 + 8 * h));
                auto meta3 = vmovl_u8(vld1_u8(b3 + 8 * h));
                auto ev0 = vld1q_u8(b0 + 16 + h * 32), od0 = vld1q_u8(b0 + 32 + h * 32);
                auto ev1 = vld1q_u8(b1 + 16 + h * 32), od1 = vld1q_u8(b1 + 32 + h * 32);
                auto ev2 = vld1q_u8(b2 + 16 + h * 32), od2 = vld1q_u8(b2 + 32 + h * 32);
                auto ev3 = vld1q_u8(b3 + 16 + h * 32), od3 = vld1q_u8(b3 + 32 + h * 32);
                int8x16_t q0[8], q1[8], q2[8], q3[8];
                q0[0] = vreinterpretq_s8_u8(vandq_u8(ev0, mask3));              q0[1] = vreinterpretq_s8_u8(vandq_u8(od0, mask3));
                q0[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev0, 2), mask3)); q0[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od0, 2), mask3));
                q0[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev0, 4), mask3)); q0[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od0, 4), mask3));
                q0[6] = vreinterpretq_s8_u8(vshrq_n_u8(ev0, 6));                  q0[7] = vreinterpretq_s8_u8(vshrq_n_u8(od0, 6));
                q1[0] = vreinterpretq_s8_u8(vandq_u8(ev1, mask3));              q1[1] = vreinterpretq_s8_u8(vandq_u8(od1, mask3));
                q1[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev1, 2), mask3)); q1[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od1, 2), mask3));
                q1[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev1, 4), mask3)); q1[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od1, 4), mask3));
                q1[6] = vreinterpretq_s8_u8(vshrq_n_u8(ev1, 6));                  q1[7] = vreinterpretq_s8_u8(vshrq_n_u8(od1, 6));
                q2[0] = vreinterpretq_s8_u8(vandq_u8(ev2, mask3));              q2[1] = vreinterpretq_s8_u8(vandq_u8(od2, mask3));
                q2[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev2, 2), mask3)); q2[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od2, 2), mask3));
                q2[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev2, 4), mask3)); q2[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od2, 4), mask3));
                q2[6] = vreinterpretq_s8_u8(vshrq_n_u8(ev2, 6));                  q2[7] = vreinterpretq_s8_u8(vshrq_n_u8(od2, 6));
                q3[0] = vreinterpretq_s8_u8(vandq_u8(ev3, mask3));              q3[1] = vreinterpretq_s8_u8(vandq_u8(od3, mask3));
                q3[2] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev3, 2), mask3)); q3[3] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od3, 2), mask3));
                q3[4] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(ev3, 4), mask3)); q3[5] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(od3, 4), mask3));
                q3[6] = vreinterpretq_s8_u8(vshrq_n_u8(ev3, 6));                  q3[7] = vreinterpretq_s8_u8(vshrq_n_u8(od3, 6));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto s0 = vmovl_u16(j ? vget_high_u16(meta0) : vget_low_u16(meta0));
                    auto s1 = vmovl_u16(j ? vget_high_u16(meta1) : vget_low_u16(meta1));
                    auto s2 = vmovl_u16(j ? vget_high_u16(meta2) : vget_low_u16(meta2));
                    auto s3 = vmovl_u16(j ? vget_high_u16(meta3) : vget_low_u16(meta3));
                    float sc0[4], bi0[4], sc1[4], bi1[4], sc2[4], bi2[4], sc3[4], bi3[4];
                    vst1q_f32(sc0, vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s0, mask15)), d0));
                    vst1q_f32(bi0, vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s0, 4)), -m0));
                    vst1q_f32(sc1, vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s1, mask15)), d1));
                    vst1q_f32(bi1, vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s1, 4)), -m1));
                    vst1q_f32(sc2, vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s2, mask15)), d2));
                    vst1q_f32(bi2, vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s2, 4)), -m2));
                    vst1q_f32(sc3, vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s3, mask15)), d3));
                    vst1q_f32(bi3, vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s3, 4)), -m3));
#pragma unroll
                    for (int k = 0; k < 4; ++k, input += Packs) {
                        const int8x16_t wq0 = q0[j * 4 + k], wq1 = q1[j * 4 + k];
                        const int8x16_t wq2 = q2[j * 4 + k], wq3 = q3[j * 4 + k];
                        const float ksc0 = sc0[k], kbi0 = bi0[k], ksc1 = sc1[k], kbi1 = bi1[k];
                        const float ksc2 = sc2[k], kbi2 = bi2[k], ksc3 = sc3[k], kbi3 = bi3[k];
                        for (int t = 0; t < Packs; ++t) {
                            const Group &in = input[t];
                            auto dot0 = dot16(vdupq_n_s32(0), in, wq0);
                            auto dot1 = dot16(vdupq_n_s32(0), in, wq1);
                            auto dot2 = dot16(vdupq_n_s32(0), in, wq2);
                            auto dot3 = dot16(vdupq_n_s32(0), in, wq3);
                            auto v0 = vfmaq_n_f32(vmulq_n_f32(in.sum, kbi0), vcvtq_f32_s32(dot0), ksc0);
                            auto v1 = vfmaq_n_f32(vmulq_n_f32(in.sum, kbi1), vcvtq_f32_s32(dot1), ksc1);
                            auto v2 = vfmaq_n_f32(vmulq_n_f32(in.sum, kbi2), vcvtq_f32_s32(dot2), ksc2);
                            auto v3 = vfmaq_n_f32(vmulq_n_f32(in.sum, kbi3), vcvtq_f32_s32(dot3), ksc3);
                            tot0[t] = vfmaq_f32(tot0[t], in.scale, v0);
                            tot1[t] = vfmaq_f32(tot1[t], in.scale, v1);
                            tot2[t] = vfmaq_f32(tot2[t], in.scale, v2);
                            tot3[t] = vfmaq_f32(tot3[t], in.scale, v3);
                        }
                    }
                }
            }
        }
    }
    template<int Packs>
    void q2_product(const Tensor &w, int row, Vec *out) const {
        float32x4_t total[Packs] = {};
        q2_dot(w, row, total);
        store_row(out, row, total);
    }
    template<int Packs>
    BatchRows tiled_q2(const Tensor &w) const {
        q2_tile_calls.fetch_add(1, std::memory_order_relaxed);
        BatchRows out(count, Vec(w.rows));
        if ((w.rows & 3) == 0 && w.rows >= 64) {
            projection_rows(w.rows / 4, [&](int quad) {
                float32x4_t t0[Packs] = {}, t1[Packs] = {}, t2[Packs] = {}, t3[Packs] = {};
                q2_dot4(w, quad * 4, t0, t1, t2, t3);
                store_row(out.data(), quad * 4,     t0);
                store_row(out.data(), quad * 4 + 1, t1);
                store_row(out.data(), quad * 4 + 2, t2);
                store_row(out.data(), quad * 4 + 3, t3);
            });
        } else if ((w.rows & 1) == 0) {
            projection_rows(w.rows / 2, [&](int pair) {
                float32x4_t t0[Packs] = {}, t1[Packs] = {};
                q2_dot2(w, pair * 2, t0, t1);
                store_row(out.data(), pair * 2, t0);
                store_row(out.data(), pair * 2 + 1, t1);
            });
        } else {
            projection_rows(w.rows, [&](int row) {
                q2_product<Packs>(w, row, out.data());
            });
        }
        return out;
    }
    template<int Packs>
    BatchRows multiply_q2(const Tensor &w) const {
        BatchRows out(count, Vec(w.rows));
        projection_rows(w.rows, [&](int row) {
            float32x4_t total[Packs] = {};
            auto block = w.data + size_t(row) * w.stride();
            const Group *input = groups.data();
            for (int col = 0; col < cols; col += 256, block += 84) {
                float d = half_at(block + 80), m = half_at(block + 82);
                for (int g = 0; g < 16; ++g) {
                    auto bits = vld1q_u8(block + 16 + (g / 8) * 32 + (g % 2) * 16);
                    auto q = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bits, vdupq_n_s8(-2 * (g / 2 % 4))),
                                                           vdupq_n_u8(3)));
                    float sc = d * (block[g] & 15), bias = m * (block[g] >> 4);
                    for (int tile = 0; tile < Packs; ++tile, ++input) {
                        auto dot = dot16(vdupq_n_s32(0), *input, q);
                        auto value = vfmaq_n_f32(vmulq_n_f32(input->sum, -bias), vcvtq_f32_s32(dot), sc);
                        total[tile] = vfmaq_f32(total[tile], input->scale, value);
                    }
                }
            }
            store_row(out.data(), row, total);
        });
        return out;
    }

  public:
    explicit CandidateBlockInput(const BatchRows &x, bool pair_only = false)
        : CandidateBlockInput(x.data(), x.size(), pair_only) {}
    CandidateBlockInput(const Vec *x, size_t n, bool pair_only, bool defer_pack = false)
        : count(int(n)), cols(n && x ? int(x[0].size()) : 0), packs((count + 3) / 4) {
        if (n > 8 || !cols || cols % 256)
            throw std::runtime_error("unsupported candidate block shape");
        if (direct_pairs && parallel_pack && projection_i8mm && pair_only) {
            paired.resize(size_t(cols / 32) * packs);
            direct_pair_calls.fetch_add(1, std::memory_order_relaxed);
        } else groups.resize(size_t(cols / 16) * packs);
        if (parallel_pack) {
            for (int i = 0; i < count; ++i)
                if (int(x[i].size()) != cols) throw std::runtime_error("mismatched candidate rows");
            pack_calls.fetch_add(1, std::memory_order_relaxed);
            if (defer_pack) return;
            if (cols * count >= 8192) {
#pragma omp parallel for schedule(static)
                for (int b = 0; b < cols / 32; ++b) quantize_block(x, b);
            } else {
                for (int b = 0; b < cols / 32; ++b) quantize_block(x, b);
            }
            return;
        }
        for (int i = 0; i < count; ++i) {
            if (int(x[i].size()) != cols)
                throw std::runtime_error("mismatched candidate rows");
            Activation a(x[i]);
            for (int g = 0; g < cols / 16; ++g) {
                auto &dst = groups[g * packs + i / 4];
                int lane = i % 4;
                for (int j = 0; j < 4; ++j)
                    memcpy(reinterpret_cast<int8_t *>(&dst.words[j]) + 4 * lane, a.bytes.data() + 16 * g + 4 * j, 4);
                dst.scale[lane] = a.scales[g / 2];
                dst.sum[lane] = float(a.sums[g]);
            }
        }
    }
    // One worker owns eight full rows. Repack its scratch in place, so the
    // four-stream gate never needs an 8192-column intermediate or a barrier.
    static BatchRows hc_prefill(const Tensor &down, const Tensor &inject, const Tensor &up,
                                const BatchRows &z, BatchRows &inj) {
        const int n = int(z.size());
        if (!parallel_pack || !n || n % 8 || down.kind != 10 || inject.kind != 10 || up.kind != 10 ||
            down.cols != 8192 || down.rows != 256 || inject.cols != 8192 || inject.rows != 4 ||
            up.cols != 256 || up.rows != 8192)
            throw std::runtime_error("HC prefill shape");
        for (auto &r : z) if (r.size() != 8192) throw std::runtime_error("HC prefill streams");
        BatchRows out(n, Vec(2048));
        inj.assign(n, Vec(4));
        const int workers = std::min(n/8, omp_get_max_threads());
        // Allocate outside OpenMP. defer_pack leaves the scratch ready to fill.
        std::vector<BatchRows> low(workers, BatchRows(8, Vec(256)));
        std::vector<CandidateBlockInput> wide, narrow;
        wide.reserve(workers);
        narrow.reserve(workers);
        for (int i = 0; i < workers; ++i) {
            wide.emplace_back(z.data(), 8, false, true);
            narrow.emplace_back(low[i].data(), 8, false, true);
        }
        pack_calls.fetch_add(2*(n/8 - workers), std::memory_order_relaxed);
        q2_tile_calls.fetch_add(3*(n/8), std::memory_order_relaxed);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for (int first = 0; first < n; first += 8) {
            int id = omp_get_thread_num();
            auto &x = wide[id], &y = narrow[id];
            auto &b = low[id];
            for (int k = 0; k < 256; ++k) x.quantize_block(z.data()+first, k);
            for (int j = 0; j < 256; ++j) x.q2_product<2>(down, j, b.data());
            for (int j = 0; j < 4; ++j) x.q2_product<2>(inject, j, inj.data()+first);
            for (int i = 0; i < 8; ++i) {
                for (float &v : b[i]) v = silu(.25f*v);
                for (float &v : inj[first+i]) v = 2*sigmoid(.25f*v);
            }
            for (int k = 0; k < 8; ++k) y.quantize_block(b.data(), k);
            for (int j = 0; j < 8192; ++j) {
                float32x4_t total[2] = {};
                y.q2_dot(up, j, total);
                float lanes[8];
                vst1q_f32(lanes, total[0]);
                vst1q_f32(lanes+4, total[1]);
                for (int i = 0; i < 8; ++i)
                    out[first+i][j%2048] += .25f*z[first+i][j]*sigmoid(lanes[i]);
            }
        }
        return out;
    }
    // The four inject rows share the same quantized input as the 256 down
    // rows. Pair even the short matrix and run both in one OpenMP region.
    BatchRows hc_q4_down(const Tensor &down, const Tensor &inject, BatchRows &inj) const {
        if (!projection_i8mm || down.kind != 2 || inject.kind != 2 ||
            cols != 8192 || down.cols != cols || inject.cols != cols ||
            down.rows != 256 || inject.rows != 4)
            throw std::runtime_error("Q4 HC input shape");
        pack_pairs();
        BatchRows low(count, Vec(256));
        inj.assign(count, Vec(4));
        i8mm_calls.fetch_add(2, std::memory_order_relaxed);
        projection_rows(130, [&](int pair) {
            const bool extra = pair >= 128;
            const Tensor &w = extra ? inject : down;
            const int row = 2 * (extra ? pair - 128 : pair);
            Vec *dst = extra ? inj.data() : low.data();
            if (packs == 1) pair_product<1>(w, row, dst);
            else pair_product<2>(w, row, dst);
            for (int r = 0; r < count; ++r)
                for (int j = row; j < row + 2; ++j) {
                    float v = dst[r][j] * .25f;
                    dst[r][j] = extra ? 2 * sigmoid(v) : silu(v);
                }
        });
        return low;
    }
    // One team owns both projections, even for disjoint GGUF sections.
    BatchRows hc_down(const Tensor &down, const Tensor &inject, BatchRows &inj) const {
        if (groups.empty() || down.kind != 10 || inject.kind != 10 || cols != down.cols ||
            cols != inject.cols || inject.rows != 4 || down.rows != 256)
            throw std::runtime_error("HC input shape");
        BatchRows low(count, Vec(down.rows));
        inj.assign(count, Vec(inject.rows));
        q2_tile_calls.fetch_add(2, std::memory_order_relaxed);
        // 4-row fused Q2_K down + inject (65 quads: 64 down quads + 1 inject quad)
        projection_rows(65, [&](int quad) {
            const bool extra = quad >= 64;
            const auto &w = extra ? inject : down;
            const int row = extra ? 0 : 4 * quad;
            auto dst = extra ? inj.data() : low.data();
            if (packs == 1) {
                float32x4_t t0[1] = {}, t1[1] = {}, t2[1] = {}, t3[1] = {};
                q2_dot4<1>(w, row, t0, t1, t2, t3);
                store_row(dst, row, t0); store_row(dst, row + 1, t1);
                store_row(dst, row + 2, t2); store_row(dst, row + 3, t3);
            } else {
                float32x4_t t0[2] = {}, t1[2] = {}, t2[2] = {}, t3[2] = {};
                q2_dot4<2>(w, row, t0, t1, t2, t3);
                store_row(dst, row, t0); store_row(dst, row + 1, t1);
                store_row(dst, row + 2, t2); store_row(dst, row + 3, t3);
            }
            for (int i = 0; i < count; ++i) {
                for (int r = row; r < row + 4; ++r) {
                    float x = dst[i][r] * .25f;
                    dst[i][r] = extra ? 2 * sigmoid(x) : silu(x);
                }
            }
        });
        return low;
    }
    // Preserve the four scalar additions in order without materializing the gate.
    // Process quads of 4 adjacent channels via q2_dot4 to cut activation loads 4x!
    template<int Packs>
    BatchRows hc_gate(const Tensor &up, const BatchRows &z) const {
        if (packs != Packs || groups.empty() || up.kind != 10 || up.cols != cols ||
            up.rows != 8192 || int(z.size()) != count)
            throw std::runtime_error("HC output shape");
        for (auto &row : z) if (int(row.size()) != up.rows) throw std::runtime_error("HC streams");
        constexpr int width = 2048;
        BatchRows out(count, Vec(width));
        q2_tile_calls.fetch_add(1, std::memory_order_relaxed);
        projection_rows(width / 4, [&](int quad) {
            const int j = quad * 4;
            for (int stream = 0; stream < 4; ++stream) {
                const int index = stream * width + j;
                float32x4_t t0[Packs] = {}, t1[Packs] = {}, t2[Packs] = {}, t3[Packs] = {};
                q2_dot4<Packs>(up, index, t0, t1, t2, t3);
                float l0[Packs * 4], l1[Packs * 4], l2[Packs * 4], l3[Packs * 4];
                for (int t = 0; t < Packs; ++t) {
                    vst1q_f32(l0 + t * 4, t0[t]);
                    vst1q_f32(l1 + t * 4, t1[t]);
                    vst1q_f32(l2 + t * 4, t2[t]);
                    vst1q_f32(l3 + t * 4, t3[t]);
                }
                for (int i = 0; i < count; ++i) {
                    out[i][j]     += .25f * z[i][index]     * sigmoid(l0[i]);
                    out[i][j + 1] += .25f * z[i][index + 1] * sigmoid(l1[i]);
                    out[i][j + 2] += .25f * z[i][index + 2] * sigmoid(l2[i]);
                    out[i][j + 3] += .25f * z[i][index + 3] * sigmoid(l3[i]);
                }
            }
        });
        return out;
    }
    bool compatible(const Tensor &w) const { return !groups.empty() || uses_pairs(w); }
    BatchRows project_q4_pairs(const Tensor &w) const {
        if (w.kind != 2 || w.cols != cols || (w.rows & 1))
            throw std::runtime_error("incompatible paired Q4 shape");
        pack_pairs();
        BatchRows out(count, Vec(w.rows));
        if (w.rows >= 32 && (w.rows & 3) == 0) {
#pragma omp parallel for schedule(static)
            for (int quad = 0; quad < w.rows / 4; ++quad) {
                if (packs == 1) quad_product<1>(w, quad * 4, out.data());
                else quad_product<2>(w, quad * 4, out.data());
            }
        } else {
            for (int pair = 0; pair < w.rows / 2; ++pair) {
                if (packs == 1) pair_product<1>(w, pair * 2, out.data());
                else pair_product<2>(w, pair * 2, out.data());
            }
        }
        return out;
    }
    BatchRows project(const Tensor &w) const {
        if (!compatible(w)) throw std::runtime_error("paired activation layout");
        if (w.cols != cols || (w.kind != 2 && w.kind != 10))
            throw std::runtime_error("incompatible block projection");
        if (w.kind == 2)
            return packs == 1 ? multiply_q4<1>(w) : multiply_q4<2>(w);
        if (q2_tiles) return packs == 1 ? tiled_q2<1>(w) : tiled_q2<2>(w);
        return packs == 1 ? multiply_q2<1>(w) : multiply_q2<2>(w);
    }
};

// Store transposed inputs only. Compatible gate/up, QKV/gate or Q/K/V
// consumers share the same transpose for every physical tile.
class LayerInput {
    std::vector<CandidateBlockInput> tiles;
    size_t count;
  public:
    explicit LayerInput(const BatchRows &x, bool pairs = false) : count(x.size()) {
        if (!count) throw std::runtime_error("empty layer input");
        tiles.reserve((count + 7) / 8);
        const bool batch = layer_pack && parallel_pack && count >= 16 && x.front().size() >= 1024;
        for (size_t i = 0; i < count; i += 8) {
            if (batch && x[i].size() != x.front().size()) throw std::runtime_error("inconsistent tile width");
            tiles.emplace_back(x.data() + i, std::min<size_t>(8, count - i), pairs, batch);
        }
        if (batch) {
            // Allocate and validate before entering OpenMP. Each task writes a
            // disjoint quantized 32-column block in one physical tile.
            const int blocks = tiles.front().cols / 32;
            const int tasks = int(tiles.size()) * blocks;
            const auto full = count / 8;
            const auto tail = count % 8;
            pack_teams_saved.fetch_add(full + (tail * x.front().size() >= 8192) - 1,
                                       std::memory_order_relaxed);
#pragma omp parallel for schedule(static)
            for (int k = 0; k < tasks; ++k) {
                const int i = k / blocks;
                tiles[i].quantize_block(x.data()+8*i, k%blocks);
            }
        }
    }
    bool compatible(const Tensor &w) const { return tiles.front().compatible(w); }
    BatchRows project(const Tensor &w) const {
        const bool q4 = reuse_q4_rows && uses_pairs(w);
        const bool q2 = reuse_q2_rows && q2_tiles && w.kind == 10 && w.rows >= 64;
        if (tiles.size() > 1 && (q4 || q2)) {
            // Finish lazy layout changes before the team reads any tile.
            for (const auto &tile : tiles) {
                if (tile.cols != w.cols || !tile.compatible(w))
                    throw std::runtime_error("incompatible layer projection");
                if (q4) tile.pack_pairs();
            }
            BatchRows out(count, Vec(w.rows));
            reuse_saved_teams.fetch_add(tiles.size()-1, std::memory_order_relaxed);
            // Each worker owns disjoint output columns across the entire batch.
            // Revisit a short strip of weights while it is still in L1.
            if (q4) {
                reuse_q4_teams.fetch_add(1, std::memory_order_relaxed);
                i8mm_calls.fetch_add(tiles.size(), std::memory_order_relaxed);
                if ((w.rows & 3) == 0 && w.rows >= 256) {
                    projection_rows(w.rows / 4, [&](int quad) {
                        CandidateBlockInput::quad_product_batch_2p(w, 4 * quad, tiles.data(), tiles.size(), out.data());
                    });
                } else {
                    projection_rows(w.rows / 2, [&](int pair) {
                        for (size_t i = 0; i < tiles.size(); ++i) {
                            auto *dst = out.data() + 8*i;
                            if (tiles[i].packs == 2) tiles[i].pair_product<2>(w, 2*pair, dst);
                            else tiles[i].pair_product<1>(w, 2*pair, dst);
                        }
                    });
                }
            } else {
                reuse_q2_teams.fetch_add(1, std::memory_order_relaxed);
                q2_tile_calls.fetch_add(tiles.size(), std::memory_order_relaxed);
                projection_rows(w.rows, [&](int row) {
                    for (size_t i = 0; i < tiles.size(); ++i) {
                        auto *dst = out.data() + 8*i;
                        if (tiles[i].packs == 2) tiles[i].q2_product<2>(w, row, dst);
                        else tiles[i].q2_product<1>(w, row, dst);
                    }
                });
            }
            return out;
        }
        BatchRows out;
        out.reserve(count);
        for (auto &tile : tiles) {
            auto y = tile.project(w);
            for (auto &r : y) out.emplace_back(std::move(r));
        }
        return out;
    }
};

// Reuse one activation transpose across compatible projections. Explicit
// acceleration backends retain their normal dispatch priority.
class CandidateProjections {
    const BatchRows &rows;
    std::optional<CandidateBlockInput> packed;
    std::optional<LayerInput> layer;
    size_t *counter;
  public:
    CandidateProjections(const BatchRows &x, size_t *calls) : rows(x), counter(calls) {}
    BatchRows operator()(const Tensor &w) {
        if (!counter || rows.size() < 2 || w.cols % 256 ||
            (w.kind != 2 && w.kind != 10) || use_dense_q4(w) || has_cpu_panel(w) ||
            (hmx_projection && w.kind == 2 && w.cols == 2048 && w.rows == 8192) ||
            (gpu_projection && (w.rows >= 16384 || gpu_dense)))
            return project_rows(w, rows);
        if (rows.size() > 8) {
            if (!layer || !layer->compatible(w)) layer.emplace(rows, uses_pairs(w));
            *counter += (rows.size() + 7) / 8;
            return layer->project(w);
        }
        if (!packed || !packed->compatible(w)) packed.emplace(rows, uses_pairs(w));
        ++*counter;
        return packed->project(w);
    }
};
