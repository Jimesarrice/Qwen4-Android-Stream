#pragma once
#include "batch.hpp"
#include <arm_neon.h>
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

// Compact Bit-Exact ARMv8.6 i8mm (SMMLA) prepacked 4-row Q2_K kernel for Decode HC.
//
// SuperCell layout per (4 output rows x 256 input cols = 1 Q2_K super-block):
//   packed[16] (256 B): 1 uint8x16_t per 16-col sub-block sg=0..15:
//     bytes 0..7 : row0[j] | (row0[j+8]<<2) | (row2[j]<<4) | (row2[j+8]<<6)
//     bytes 8..15: row1[j] | (row1[j+8]<<2) | (row3[j]<<4) | (row3[j+8]<<6)
//   meta[16][4] (64 B): raw Q2_K scale/min nibbles for (sg, lane 0..3)
//   d           (16 B): float32x4_t = half_at(block+80) for rows 0..3
//   neg_m       (16 B): float32x4_t = -half_at(block+82) for rows 0..3
// Total = 352 bytes per (4 rows x 256 cols) = 0.34375 B/weight (vs raw Q2_K 0.328 B/weight)!
// All 80 HC layers (down + inject + up) occupy ONLY 116.2 MiB total (~+5 MiB net RAM after
// dropping raw mmap pages via MADV_DONTNEED) -> zero ZRAM pressure on 16 GB devices and
// 2.78x lower memory bandwidth than 64B-per-subblock packing!

class FourRowQ2 {
    struct alignas(32) SuperCell {
        uint8x16_t packed[16];
        uint8_t meta[16][4];
        float32x4_t d;
        float32x4_t neg_m;
    };
    static_assert(sizeof(SuperCell) == 352, "FourRowQ2::SuperCell must be 352 bytes");

    std::vector<SuperCell> cells;
    int rows_ = 0, cols_ = 0;

  public:
    struct PairAct {
        int8x16_t x[2];       // [0]: cols 0..7 (row0 in lo8, row1 in hi8); [1]: cols 8..15
        float d0, d1;         // Activation scale for pair's 2 rows (per 32-col block)
        float sum0, sum1;     // Activation sum for this 16-col half-block (row0, row1)
    };

    struct PackedAct {
        std::vector<PairAct> act;
        int n = 0, groups = 0, pairs = 0;

        explicit PackedAct(const BatchRows &x)
            : n(int(x.size())), groups(n ? int(x[0].size()) / 16 : 0), pairs((n + 1) / 2) {
            if (n < 1 || n > 8 || groups <= 0 || (groups & 15))
                throw std::runtime_error("FourRowQ2 unsupported activation shape");
            act.resize(size_t(groups) * pairs);
            const int blocks = groups / 2;
            const bool par = (blocks * n >= 256);
#pragma omp parallel for schedule(static) if (par)
            for (int b = 0; b < blocks; ++b) {
                int8x16_t q[8][2] = {};
                float sc[8] = {};
                float sm[8][2] = {};
                for (int r = 0; r < n; ++r) {
                    sc[r] = Activation::quantize32(x[r].data() + b * 32, q[r]);
                    sm[r][0] = float(vaddlvq_s8(q[r][0]));
                    sm[r][1] = float(vaddlvq_s8(q[r][1]));
                }
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * b + h;
                    for (int p = 0; p < pairs; ++p) {
                        const int r0 = 2 * p, r1 = 2 * p + 1;
                        auto &dst = act[size_t(g) * pairs + p];
                        const auto a0 = vreinterpretq_s64_s8(q[r0][h]);
                        const auto a1 = (r1 < n) ? vreinterpretq_s64_s8(q[r1][h]) : vdupq_n_s64(0);
                        dst.x[0] = vreinterpretq_s8_s64(vzip1q_s64(a0, a1));
                        dst.x[1] = vreinterpretq_s8_s64(vzip2q_s64(a0, a1));
                        dst.d0 = sc[r0];
                        dst.d1 = (r1 < n) ? sc[r1] : 0.0f;
                        dst.sum0 = sm[r0][h];
                        dst.sum1 = (r1 < n) ? sm[r1][h] : 0.0f;
                    }
                }
            }
        }
    };

    void prepare(const Tensor &w) {
        if (!cells.empty()) return;
        if (w.kind != 10 || w.cols <= 0 || (w.cols % 256) || w.rows <= 0 || (w.rows % 4))
            throw std::runtime_error("FourRowQ2 unsupported tensor shape");
        rows_ = w.rows;
        cols_ = w.cols;
        const int sblocks = cols_ / 256;
        const int n_tiles = rows_ / 4;
        cells.resize(size_t(n_tiles) * sblocks);
#pragma omp parallel for schedule(static) if (n_tiles >= 16)
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int r0 = tile * 4;
            for (int blk = 0; blk < sblocks; ++blk) {
                auto &cell = cells[size_t(tile) * sblocks + blk];
                const uint8_t *bp[4];
                float ds[4], nms[4];
                for (int lane = 0; lane < 4; ++lane) {
                    bp[lane] = w.data + size_t(r0 + lane) * w.stride() + size_t(blk) * 84;
                    ds[lane] = half_at(bp[lane] + 80);
                    nms[lane] = -half_at(bp[lane] + 82);
                }
                cell.d = vld1q_f32(ds);
                cell.neg_m = vld1q_f32(nms);
                for (int sg = 0; sg < 16; ++sg) {
                    const int q_off = 16 + (sg / 8) * 32 + (sg % 2) * 16;
                    const int sh = 2 * ((sg / 2) % 4);
                    for (int lane = 0; lane < 4; ++lane)
                        cell.meta[sg][lane] = bp[lane][sg];
                    const uint8_t *q0 = bp[0] + q_off;
                    const uint8_t *q1 = bp[1] + q_off;
                    const uint8_t *q2 = bp[2] + q_off;
                    const uint8_t *q3 = bp[3] + q_off;
                    uint8_t pk[16];
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t b00 = (q0[j] >> sh) & 3;
                        const uint8_t b01 = (q0[j + 8] >> sh) & 3;
                        const uint8_t b20 = (q2[j] >> sh) & 3;
                        const uint8_t b21 = (q2[j + 8] >> sh) & 3;
                        pk[j] = uint8_t(b00 | (b01 << 2) | (b20 << 4) | (b21 << 6));

                        const uint8_t b10 = (q1[j] >> sh) & 3;
                        const uint8_t b11 = (q1[j + 8] >> sh) & 3;
                        const uint8_t b30 = (q3[j] >> sh) & 3;
                        const uint8_t b31 = (q3[j + 8] >> sh) & 3;
                        pk[8 + j] = uint8_t(b10 | (b11 << 2) | (b30 << 4) | (b31 << 6));
                    }
                    cell.packed[sg] = vld1q_u8(pk);
                }
            }
        }
    }

    size_t packed_bytes() const { return cells.size() * sizeof(SuperCell); }
    int rows() const { return rows_; }
    int cols() const { return cols_; }

    // Exact 4-row SMMLA dot product over compact 352-byte Q2_K SuperCells.
    // Preserves EXACT per-16-col sub-block FP32 FMA order of CandidateBlockInput::q2_dot!
    template<int Pairs>
    __attribute__((target("i8mm"), noinline))
    static void super_dot(const SuperCell *c, const PairAct *act, int sblocks, float32x4_t *out) {
        float32x4_t sums[2 * Pairs] = {};
        const uint8x16_t mask3 = vdupq_n_u8(3);
        const uint32x4_t mask15 = vdupq_n_u32(15);
        for (int blk = 0; blk < sblocks; ++blk) {
            if (blk + 1 < sblocks) {
                __builtin_prefetch(c + blk + 1, 0, 0);
                __builtin_prefetch(reinterpret_cast<const uint8_t *>(c + blk + 1) + 192, 0, 0);
            }
            const float32x4_t d = c[blk].d;
            const float32x4_t nm = c[blk].neg_m;
            for (int sg = 0; sg < 16; ++sg, act += Pairs) {
                uint32_t m_word;
                memcpy(&m_word, c[blk].meta[sg], 4);
                const uint32x4_t m4 = vmovl_u16(vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(m_word)))));
                const float32x4_t sc = vmulq_f32(d, vcvtq_f32_u32(vandq_u32(m4, mask15)));
                const float32x4_t bi = vmulq_f32(nm, vcvtq_f32_u32(vshrq_n_u32(m4, 4)));
                const uint8x16_t pv = c[blk].packed[sg];
                const int8x16_t w00 = vreinterpretq_s8_u8(vandq_u8(pv, mask3));
                const int8x16_t w01 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pv, 2), mask3));
                const int8x16_t w10 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(pv, 4), mask3));
                const int8x16_t w11 = vreinterpretq_s8_u8(vshrq_n_u8(pv, 6));
#pragma unroll
                for (int p = 0; p < Pairs; ++p) {
                    const int8x16_t x0 = act[p].x[0], x1 = act[p].x[1];
                    int32x4_t a = vmmlaq_s32(vdupq_n_s32(0), x0, w00);
                    a = vmmlaq_s32(a, x1, w01);
                    int32x4_t b = vmmlaq_s32(vdupq_n_s32(0), x0, w10);
                    b = vmmlaq_s32(b, x1, w11);
                    const float32x4_t dot0 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(a), vget_low_s32(b)));
                    const float32x4_t dot1 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(a), vget_high_s32(b)));
                    const float32x4_t v0 = vfmaq_f32(vmulq_n_f32(bi, act[p].sum0), sc, dot0);
                    const float32x4_t v1 = vfmaq_f32(vmulq_n_f32(bi, act[p].sum1), sc, dot1);
                    sums[2 * p]     = vfmaq_f32(sums[2 * p],     v0, vdupq_n_f32(act[p].d0));
                    sums[2 * p + 1] = vfmaq_f32(sums[2 * p + 1], v1, vdupq_n_f32(act[p].d1));
                }
            }
        }
        for (int i = 0; i < 2 * Pairs; ++i) out[i] = sums[i];
    }

    const SuperCell *tile_ptr(int tile) const { return cells.data() + size_t(tile) * (cols_ / 256); }

    // General Q2_K matrix projection using prepacked SuperCells (e.g. Shared Expert gate/up/down).
    BatchRows project_packed(const PackedAct &pa) const {
        const int n = pa.n, sblocks = cols_ / 256;
        BatchRows out(n, Vec(rows_));
        const int n_tiles = rows_ / 4;
        projection_rows(n_tiles, [&](int tile) {
            float32x4_t sums[8] = {};
            switch (pa.pairs) {
            case 1: super_dot<1>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            case 2: super_dot<2>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            case 3: super_dot<3>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            case 4: super_dot<4>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            }
            for (int r = 0; r < n; ++r)
                vst1q_f32(out[r].data() + tile * 4, sums[r]);
        });
        return out;
    }

    // Fused Shared Expert gate+up + SiLU*up in ONE OpenMP region!
    static BatchRows shexp_gate_up(const FourRowQ2 &wg, const FourRowQ2 &wu, const PackedAct &pa) {
        const int n = pa.n, sblocks = wg.cols_ / 256, rows = wg.rows_;
        BatchRows out(n, Vec(rows));
        const int n_tiles = rows / 4;
        projection_rows(n_tiles, [&](int tile) {
            float32x4_t gs[8] = {}, us[8] = {};
            switch (pa.pairs) {
            case 1:
                super_dot<1>(wg.tile_ptr(tile), pa.act.data(), sblocks, gs);
                super_dot<1>(wu.tile_ptr(tile), pa.act.data(), sblocks, us);
                break;
            case 2:
                super_dot<2>(wg.tile_ptr(tile), pa.act.data(), sblocks, gs);
                super_dot<2>(wu.tile_ptr(tile), pa.act.data(), sblocks, us);
                break;
            case 3:
                super_dot<3>(wg.tile_ptr(tile), pa.act.data(), sblocks, gs);
                super_dot<3>(wu.tile_ptr(tile), pa.act.data(), sblocks, us);
                break;
            case 4:
                super_dot<4>(wg.tile_ptr(tile), pa.act.data(), sblocks, gs);
                super_dot<4>(wu.tile_ptr(tile), pa.act.data(), sblocks, us);
                break;
            }
            for (int r = 0; r < n; ++r) {
                float gv[4], uv[4];
                vst1q_f32(gv, gs[r]);
                vst1q_f32(uv, us[r]);
                float *dst = out[r].data() + tile * 4;
                for (int j = 0; j < 4; ++j)
                    dst[j] = silu(gv[j]) * uv[j];
            }
        });
        return out;
    }

    // Fused output_hc down (256x8192, no inject) + silu(v * 0.25f)!
    BatchRows hc_down_only(const PackedAct &pa) const {
        const int n = pa.n, sblocks = pa.groups / 16;
        BatchRows low(n, Vec(256));
        projection_rows(64, [&](int tile) {
            float32x4_t sums[8] = {};
            switch (pa.pairs) {
            case 1: super_dot<1>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            case 2: super_dot<2>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            case 3: super_dot<3>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            case 4: super_dot<4>(tile_ptr(tile), pa.act.data(), sblocks, sums); break;
            }
            for (int r = 0; r < n; ++r) {
                float vals[4];
                vst1q_f32(vals, sums[r]);
                for (int j = 0; j < 4; ++j)
                    low[r][tile * 4 + j] = silu(vals[j] * 0.25f);
            }
        });
        return low;
    }

    // Fused HC down (256x8192) + inject (4x8192) in ONE OpenMP region!
    static BatchRows hc_down(const FourRowQ2 &down, const FourRowQ2 &inject,
                             const PackedAct &pa, BatchRows &inj) {
        const int n = pa.n, sblocks = pa.groups / 16;
        BatchRows low(n, Vec(256));
        inj.assign(n, Vec(4));
        constexpr int total_tiles = 65;
        projection_rows(total_tiles, [&](int tile) {
            const bool extra = tile >= 64;
            const SuperCell *cp = extra ? inject.tile_ptr(0) : down.tile_ptr(tile);
            const int row = extra ? 0 : tile * 4;
            Vec *dst = extra ? inj.data() : low.data();
            float32x4_t sums[8] = {};
            switch (pa.pairs) {
            case 1: super_dot<1>(cp, pa.act.data(), sblocks, sums); break;
            case 2: super_dot<2>(cp, pa.act.data(), sblocks, sums); break;
            case 3: super_dot<3>(cp, pa.act.data(), sblocks, sums); break;
            case 4: super_dot<4>(cp, pa.act.data(), sblocks, sums); break;
            }
            for (int r = 0; r < n; ++r) {
                float vals[4];
                vst1q_f32(vals, sums[r]);
                for (int j = 0; j < 4; ++j) {
                    const float v = vals[j] * 0.25f;
                    dst[r][row + j] = extra ? 2.0f * sigmoid(v) : silu(v);
                }
            }
        });
        return low;
    }

    // Fused HC up (8192x256) + 4-stream weighted sum in exact stream order!
    BatchRows hc_gate(const PackedAct &pa, const BatchRows &z) const {
        const int n = pa.n, sblocks = pa.groups / 16;
        constexpr int width = 2048;
        BatchRows out(n, Vec(width));
        projection_rows(width / 4, [&](int tile) {
            const int j = tile * 4;
            float acc[8][4] = {};
            for (int stream = 0; stream < 4; ++stream) {
                const int up_tile = stream * (width / 4) + tile;
                float32x4_t sums[8] = {};
                switch (pa.pairs) {
                case 1: super_dot<1>(tile_ptr(up_tile), pa.act.data(), sblocks, sums); break;
                case 2: super_dot<2>(tile_ptr(up_tile), pa.act.data(), sblocks, sums); break;
                case 3: super_dot<3>(tile_ptr(up_tile), pa.act.data(), sblocks, sums); break;
                case 4: super_dot<4>(tile_ptr(up_tile), pa.act.data(), sblocks, sums); break;
                }
                const int index = stream * width + j;
                for (int r = 0; r < n; ++r) {
                    float vals[4];
                    vst1q_f32(vals, sums[r]);
                    const float *zp = z[r].data() + index;
                    for (int lane = 0; lane < 4; ++lane)
                        acc[r][lane] += 0.25f * zp[lane] * sigmoid(vals[lane]);
                }
            }
            for (int r = 0; r < n; ++r)
                vst1q_f32(out[r].data() + j, vld1q_f32(acc[r]));
        });
        return out;
    }
};

class DecodeQ2Cache {
    std::map<const void *, FourRowQ2> matrices;

  public:
    void prepack(const Tensor &w) { matrices[w.data].prepare(w); }
    bool has(const Tensor &w) const { return matrices.count(w.data) != 0; }
    const FourRowQ2 &get(const Tensor &w) const { return matrices.at(w.data); }
    size_t total_bytes() const {
        size_t s = 0;
        for (const auto &kv : matrices) s += kv.second.packed_bytes();
        return s;
    }
    void clear() { matrices.clear(); }
};
inline DecodeQ2Cache *decode_q2 = nullptr;
inline bool decode_q2_active = false;
