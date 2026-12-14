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
    projection_rows(w.rows / 2, [&](int pair) {
        const float *a = reinterpret_cast<const float *>(w.data) + 2 * pair * 2048;
        float32x4_t lo[N] = {}, hi[N] = {};
        for (int j = 0; j < 2048; j += 4) {
            auto u = vld1q_f32(a + j), v = vld1q_f32(a + 2048 + j);
#pragma clang loop unroll(full)
            for (int i = 0; i < N; ++i) {
                auto input = vld1q_f32(inputs[i] + j);
                lo[i] = vfmaq_f32(lo[i], input, u);
                hi[i] = vfmaq_f32(hi[i], input, v);
            }
        }
        for (int i = 0; i < N; ++i) {
            y[i][pair * 2] = vaddvq_f32(lo[i]);
            y[i][pair * 2 + 1] = vaddvq_f32(hi[i]);
        }
    });
    return y;
}
inline BatchRows route_projection(const Tensor &w, const BatchRows &x) {
    if (x.size() > 8) return project_tiles(x, [&](const BatchRows &tile) { return route_projection(w, tile); });
    if (route_tiles && w.kind == 0 && w.cols == 2048 && w.rows == 256) {
        switch (x.size()) {
            case 4: return route_product<4>(w, x);
            case 6: return route_product<6>(w, x);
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
    template<int Packs>
    BatchRows multiply_q4(const Tensor &w) const {
        BatchRows out(count, Vec(w.rows));
        if (uses_pairs(w)) {
            pack_pairs();
            i8mm_calls.fetch_add(1, std::memory_order_relaxed);
            projection_rows(w.rows / 2, [&](int pair) { pair_product<Packs>(w, pair * 2, out.data()); });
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
        for (int col = 0; col < cols; col += 256, block += 84) {
            float d = half_at(block + 80), m = half_at(block + 82);
            for (int h = 0; h < 2; ++h) {
                auto meta = vmovl_u8(vld1_u8(block + 8 * h));
                auto even = vld1q_u8(block + 16 + h * 32);
                auto odd = vld1q_u8(block + 32 + h * 32);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto s = vmovl_u16(j ? vget_high_u16(meta) : vget_low_u16(meta));
                    auto sc = vmulq_n_f32(vcvtq_f32_u32(vandq_u32(s, vdupq_n_u32(15))), d);
                    auto bias = vmulq_n_f32(vcvtq_f32_u32(vshrq_n_u32(s, 4)), -m);
#pragma unroll
                    for (int k = 0; k < 4; ++k, input += Packs) {
                        auto bits = (k & 1) ? odd : even;
                        auto q = vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bits, vdupq_n_s8(-4*j-2*(k/2))), vdupq_n_u8(3)));
                        for (int t = 0; t < Packs; ++t) {
                            auto dot = dot16(vdupq_n_s32(0), input[t], q);
                            auto v = vfmaq_n_f32(vmulq_n_f32(input[t].sum, bias[k]), vcvtq_f32_s32(dot), sc[k]);
                            total[t] = vfmaq_f32(total[t], input[t].scale, v);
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
        projection_rows(w.rows, [&](int row) {
            q2_product<Packs>(w, row, out.data());
        });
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
    // One team owns both projections, even for disjoint GGUF sections.
    BatchRows hc_down(const Tensor &down, const Tensor &inject, BatchRows &inj) const {
        if (groups.empty() || down.kind != 10 || inject.kind != 10 || cols != down.cols ||
            cols != inject.cols || inject.rows != 4 || down.rows != 256)
            throw std::runtime_error("HC input shape");
        BatchRows low(count, Vec(down.rows));
        inj.assign(count, Vec(inject.rows));
        q2_tile_calls.fetch_add(2, std::memory_order_relaxed);
        projection_rows(down.rows + inject.rows, [&](int index) {
            bool extra = index >= down.rows;
            const auto &w = extra ? inject : down;
            int row = extra ? index - down.rows : index;
            auto dst = extra ? inj.data() : low.data();
            if (packs == 1) q2_product<1>(w, row, dst);
            else q2_product<2>(w, row, dst);
            for (int i = 0; i < count; ++i) {
                float x = dst[i][row] * .25f;
                dst[i][row] = extra ? 2 * sigmoid(x) : silu(x);
            }
        });
        return low;
    }
    // Preserve the four scalar additions in order without materializing the gate.
    template<int Packs>
    BatchRows hc_gate(const Tensor &up, const BatchRows &z) const {
        if (packs != Packs || groups.empty() || up.kind != 10 || up.cols != cols ||
            up.rows != 8192 || int(z.size()) != count)
            throw std::runtime_error("HC output shape");
        for (auto &row : z) if (int(row.size()) != up.rows) throw std::runtime_error("HC streams");
        constexpr int width = 2048;
        BatchRows out(count, Vec(width));
        q2_tile_calls.fetch_add(1, std::memory_order_relaxed);
        projection_rows(width, [&](int j) {
            for (int stream = 0; stream < 4; ++stream) {
                const int index = stream * width + j;
                float32x4_t total[Packs] = {};
                q2_dot(up, index, total);
                float lanes[Packs * 4];
                for (int t = 0; t < Packs; ++t) vst1q_f32(lanes + t * 4, total[t]);
                for (int i = 0; i < count; ++i)
                    out[i][j] += .25f * z[i][index] * sigmoid(lanes[i]);
            }
        });
        return out;
    }
    bool compatible(const Tensor &w) const { return !groups.empty() || uses_pairs(w); }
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
                projection_rows(w.rows / 2, [&](int pair) {
                    for (size_t i = 0; i < tiles.size(); ++i) {
                        auto *dst = out.data() + 8*i;
                        if (tiles[i].packs == 2) tiles[i].pair_product<2>(w, 2*pair, dst);
                        else tiles[i].pair_product<1>(w, 2*pair, dst);
                    }
                });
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
