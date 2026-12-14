#pragma once
#include <algorithm>
#include <array>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace q8_gqa {
constexpr int dim = 256, kv_heads = 2, q_heads = 16;
struct Head { int8_t data[dim]; float scale; };
static_assert(sizeof(Head) == 260, "unexpected Q8 head layout");

inline Head pack(const float *x) {
    float32x4_t vmax = vdupq_n_f32(0);
    for (int d = 0; d < dim; d += 4)
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + d)));
    const float peak = vmaxvq_f32(vmax);
    Head q{};
    if (peak == 0.f) return q;
    q.scale = peak / 127.f;
    const float inv = 1.f / q.scale;
    for (int d = 0; d < dim; d += 16) {
        auto quant = [&](int j) { return vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + d + j), inv)); };
        int16x8_t a = vcombine_s16(vqmovn_s32(quant(0)), vqmovn_s32(quant(4)));
        int16x8_t b = vcombine_s16(vqmovn_s32(quant(8)), vqmovn_s32(quant(12)));
        vst1q_s8(q.data + d, vcombine_s8(vqmovn_s16(a), vqmovn_s16(b)));
    }
    return q;
}

struct Cache {
    std::array<std::vector<Head>, kv_heads> k, v;
    size_t size() const { return k[0].size(); }
    size_t bytes() const {
        size_t total = 0;
        for (int h = 0; h < kv_heads; ++h) total += (k[h].size() + v[h].size()) * sizeof(Head);
        return total;
    }
    void reserve(size_t tokens) {
        for (int h = 0; h < kv_heads; ++h) { k[h].reserve(tokens); v[h].reserve(tokens); }
    }
    void truncate(size_t tokens) {
        for (int h = 0; h < kv_heads; ++h) { k[h].resize(tokens); v[h].resize(tokens); }
    }
    void append(const float *keys, const float *values) {
        for (int h = 0; h < kv_heads; ++h) {
            k[h].push_back(pack(keys + h * dim));
            v[h].push_back(pack(values + h * dim));
        }
    }
    const int8_t *key_data(int h, int t) const { return k[h][t].data; }
    float key_scale(int h, int t) const { return k[h][t].scale; }
    const int8_t *value_data(int h, int t) const { return v[h][t].data; }
    float value_scale(int h, int t) const { return v[h][t].scale; }
};

// Experimental structure-of-arrays KV layout: each token's 256-byte vector
// is contiguous with a fixed alignment phase; scales live separately.
struct SplitCache {
    std::array<std::vector<int8_t>, kv_heads> k, v;
    std::array<std::vector<float>, kv_heads> ks, vs;
    size_t size() const { return ks[0].size(); }
    size_t bytes() const {
        size_t total = 0;
        for (int h = 0; h < kv_heads; ++h)
            total += k[h].size() + v[h].size() + (ks[h].size() + vs[h].size()) * sizeof(float);
        return total;
    }
    void reserve(size_t tokens) {
        for (int h = 0; h < kv_heads; ++h) {
            k[h].reserve(tokens * dim); v[h].reserve(tokens * dim);
            ks[h].reserve(tokens); vs[h].reserve(tokens);
        }
    }
    void truncate(size_t tokens) {
        for (int h = 0; h < kv_heads; ++h) {
            k[h].resize(tokens * dim); v[h].resize(tokens * dim);
            ks[h].resize(tokens); vs[h].resize(tokens);
        }
    }
    void append(const float *keys, const float *values) {
        for (int h = 0; h < kv_heads; ++h) {
            const Head key = pack(keys + h * dim), value = pack(values + h * dim);
            k[h].insert(k[h].end(), key.data, key.data + dim);
            v[h].insert(v[h].end(), value.data, value.data + dim);
            ks[h].push_back(key.scale); vs[h].push_back(value.scale);
        }
    }
    const int8_t *key_data(int h, int t) const { return k[h].data() + size_t(t) * dim; }
    float key_scale(int h, int t) const { return ks[h][t]; }
    const int8_t *value_data(int h, int t) const { return v[h].data() + size_t(t) * dim; }
    float value_scale(int h, int t) const { return vs[h][t]; }
};

inline float32x4_t exp_approx4(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-80.f));
    x = vminq_f32(x, vdupq_n_f32(0.f));
    const float32x4_t z = vmulq_n_f32(x, 1.4426950408889634f);
    const int32x4_t n = vcvtq_s32_f32(z);
    const float32x4_t y = vsubq_f32(x, vmulq_n_f32(vcvtq_f32_s32(n), 0.6931471805599453f));
    float32x4_t p = vdupq_n_f32(1.f / 3628800.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 362880.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f / 40320.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f / 5040.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f / 720.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f / 120.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f / 24.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.f), p, y);
    const uint32x4_t exponent = vshlq_n_u32(
        vreinterpretq_u32_s32(vaddq_s32(n, vdupq_n_s32(127))), 23);
    return vmulq_f32(p, vreinterpretq_f32_u32(exponent));
}

template <int Heads, bool FastExp, typename KV, int ValueUnroll = 1, int PrefetchDistance = 0>
inline void group_impl(const Head (&q)[Heads], const KV &kv, int tokens, int kh, float *out) {
    static_assert(Heads == 2 || Heads == 4 || Heads == 8,
                  "Q8 GQA supports pairs or groups of four or eight");
    thread_local std::vector<float> scratch;
    scratch.resize(size_t(Heads) * tokens);
    float peak[Heads];
    float query_scale[Heads];
    float *scores[Heads];
    for (int h = 0; h < Heads; ++h) {
        peak[h] = -std::numeric_limits<float>::infinity();
        query_scale[h] = q[h].scale * 0.0625f;
        scores[h] = scratch.data() + size_t(h) * tokens;
    }
    for (int t = 0; t < tokens; ++t) {
        if constexpr (PrefetchDistance > 0) {
            if (t + PrefetchDistance < tokens)
                for (int d = 0; d < dim; d += 64)
                    __builtin_prefetch(kv.key_data(kh, t + PrefetchDistance) + d, 0, 0);
        }
        const int8_t *k = kv.key_data(kh, t);
        int32x4_t acc[Heads][2]{};
        for (int d = 0; d < dim; d += 32) {
            int8x16_t k0 = vld1q_s8(k + d), k1 = vld1q_s8(k + d + 16);
            for (int h = 0; h < Heads; ++h) {
                acc[h][0] = vdotq_s32(acc[h][0], k0, vld1q_s8(q[h].data + d));
                acc[h][1] = vdotq_s32(acc[h][1], k1, vld1q_s8(q[h].data + d + 16));
            }
        }
        for (int h = 0; h < Heads; ++h) {
            const float score = vaddvq_s32(vaddq_s32(acc[h][0], acc[h][1])) *
                                (query_scale[h] * kv.key_scale(kh, t));
            scores[h][t] = score;
            peak[h] = std::max(peak[h], score);
        }
    }
    float denominator[Heads]{};
    if constexpr (FastExp) {
        for (int h = 0; h < Heads; ++h) {
            // Keep denominator accumulation in token order, matching the scalar
            // path while vectorizing only exp. This limits output drift that can
            // otherwise change greedy token selection on near-tie logits.
            int t = 0;
            for (; t + 4 <= tokens; t += 4) {
                const float32x4_t delta = vsubq_f32(vld1q_f32(scores[h] + t), vdupq_n_f32(peak[h]));
                const float32x4_t p = exp_approx4(delta);
                float probabilities[4];
                vst1q_f32(probabilities, p);
                for (int j = 0; j < 4; ++j) {
                    denominator[h] += probabilities[j];
                    scores[h][t + j] = probabilities[j] * kv.value_scale(kh, t + j);
                }
            }
            for (; t < tokens; ++t) {
                const float p = std::exp(scores[h][t] - peak[h]);
                denominator[h] += p;
                scores[h][t] = p * kv.value_scale(kh, t);
            }
        }
    } else {
        for (int t = 0; t < tokens; ++t) {
            const float scale = kv.value_scale(kh, t);
            for (int h = 0; h < Heads; ++h) {
                const float p = std::exp(scores[h][t] - peak[h]);
                denominator[h] += p;
                scores[h][t] = p * scale;
            }
        }
    }
    float32x4_t y[Heads][dim / 4]{};
    constexpr int tile = 64;
    for (int begin = 0; begin < tokens; begin += tile) {
        const int end = std::min(begin + tile, tokens);
        for (int d = 0; d < dim; d += 16) {
            float32x4_t acc[Heads][4];
            for (int h = 0; h < Heads; ++h) std::copy_n(y[h] + d / 4, 4, acc[h]);
            if constexpr (ValueUnroll == 1) {
                for (int t = begin; t < end; ++t) {
                    if constexpr (PrefetchDistance > 0) {
                        if ((d & 63) == 0 && t + PrefetchDistance < end)
                            __builtin_prefetch(kv.value_data(kh, t + PrefetchDistance) + d, 0, 0);
                    }
                    int8x16_t bytes = vld1q_s8(kv.value_data(kh, t) + d);
                    int16x8_t lo = vmovl_s8(vget_low_s8(bytes)), hi = vmovl_high_s8(bytes);
                    float32x4_t f[4] = {
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vcvtq_f32_s32(vmovl_high_s16(lo)),
                        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vcvtq_f32_s32(vmovl_high_s16(hi))};
                    for (int h = 0; h < Heads; ++h) {
                        for (int j = 0; j < 4; ++j)
                            acc[h][j] = vfmaq_n_f32(acc[h][j], f[j], scores[h][t]);
                    }
                }
            } else {
                static_assert(ValueUnroll == 2 || ValueUnroll == 4,
                              "Q8 value unroll supports factors two or four");
                for (int t = begin; t < end; t += ValueUnroll) {
                    const int count = std::min(ValueUnroll, end - t);
                    float32x4_t values[ValueUnroll][4];
                    for (int u = 0; u < count; ++u) {
                        const int8x16_t bytes = vld1q_s8(kv.value_data(kh, t + u) + d);
                        const int16x8_t lo = vmovl_s8(vget_low_s8(bytes));
                        const int16x8_t hi = vmovl_high_s8(bytes);
                        values[u][0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
                        values[u][1] = vcvtq_f32_s32(vmovl_high_s16(lo));
                        values[u][2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
                        values[u][3] = vcvtq_f32_s32(vmovl_high_s16(hi));
                    }
                    // Retain each head's original token reduction order. The
                    // unroll only exposes independent loads/conversions earlier.
                    for (int h = 0; h < Heads; ++h)
                        for (int u = 0; u < count; ++u)
                            for (int j = 0; j < 4; ++j)
                                acc[h][j] = vfmaq_n_f32(acc[h][j], values[u][j], scores[h][t + u]);
                }
            }
            for (int h = 0; h < Heads; ++h) std::copy_n(acc[h], 4, y[h] + d / 4);
        }
    }
    for (int h = 0; h < Heads; ++h) {
        const float inv = 1.f / denominator[h];
        for (int d = 0; d < dim / 4; ++d)
            vst1q_f32(out + h * dim + d * 4, vmulq_n_f32(y[h][d], inv));
    }
}

template <int Heads, typename KV>
inline void group(const Head (&q)[Heads], const KV &kv, int tokens, int kh, float *out) {
    group_impl<Heads, false>(q, kv, tokens, kh, out);
}

template <int Heads, typename KV>
inline void group_fast_exp(const Head (&q)[Heads], const KV &kv, int tokens, int kh, float *out) {
    group_impl<Heads, true>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void pair(const Head (&q)[2], const KV &kv, int tokens, int kh, float *out) {
    group<2>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void pair_fast_exp(const Head (&q)[2], const KV &kv, int tokens, int kh, float *out) {
    group_fast_exp<2>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void group4(const Head (&q)[4], const KV &kv, int tokens, int kh, float *out) {
    group<4>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void group4_unroll2(const Head (&q)[4], const KV &kv, int tokens, int kh, float *out) {
    group_impl<4, false, KV, 2>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void group4_prefetch8(const Head (&q)[4], const KV &kv, int tokens, int kh, float *out) {
    group_impl<4, false, KV, 1, 8>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void group4_prefetch4(const Head (&q)[4], const KV &kv, int tokens, int kh, float *out) {
    group_impl<4, false, KV, 1, 4>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void group4_prefetch16(const Head (&q)[4], const KV &kv, int tokens, int kh, float *out) {
    group_impl<4, false, KV, 1, 16>(q, kv, tokens, kh, out);
}

template <int Distance, typename KV, typename Rows, typename Finish>
inline void scan_group4_prefetch(const Rows &queries, int stride, const KV &kv, int start,
                                 Rows &output, Finish finish) {
    static_assert(Distance == 4 || Distance == 8 || Distance == 16,
                  "Q8 prefetch distance must be 4, 8, or 16 tokens");
    const bool group_four = queries.size() > 1;
    const int groups = group_four ? q_heads / 4 : q_heads / 2;
    const int tasks = int(queries.size()) * groups;
#pragma omp parallel for schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int row = task / groups, head = task % groups * (group_four ? 4 : 2);
        if (!group_four) {
            const float *query = queries[row].data() + head * stride;
            const Head q[2] = {pack(query), pack(query + stride)};
            pair(q, kv, start + row + 1, head / 8, output[row].data() + head * dim);
            finish(row, head); finish(row, head + 1);
        } else {
            const float *query = queries[row].data() + head * stride;
            const Head q[4] = {pack(query), pack(query + stride),
                               pack(query + 2 * stride), pack(query + 3 * stride)};
            if constexpr (Distance == 4)
                group4_prefetch4(q, kv, start + row + 1, head / 8,
                                 output[row].data() + head * dim);
            else if constexpr (Distance == 8)
                group4_prefetch8(q, kv, start + row + 1, head / 8,
                                 output[row].data() + head * dim);
            else
                group4_prefetch16(q, kv, start + row + 1, head / 8,
                                  output[row].data() + head * dim);
            for (int h = 0; h < 4; ++h) finish(row, head + h);
        }
    }
}

template <typename KV>
inline void group4_fast_exp(const Head (&q)[4], const KV &kv, int tokens, int kh, float *out) {
    group_fast_exp<4>(q, kv, tokens, kh, out);
}

template <typename KV>
inline void group8(const Head (&q)[8], const KV &kv, int tokens, int kh, float *out) {
    group<8>(q, kv, tokens, kh, out);
}


template <typename KV, typename Rows, typename Finish>
inline void scan(const Rows &queries, int stride, const KV &kv, int start, Rows &output, Finish finish) {
    constexpr int groups = q_heads / 2;
    const int tasks = int(queries.size()) * groups;
#pragma omp parallel for schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int row = task / groups, head = task % groups * 2;
        const float *query = queries[row].data() + head * stride;
        const Head q[2] = {pack(query), pack(query + stride)};
        pair(q, kv, start + row + 1, head / 8, output[row].data() + head * dim);
        finish(row, head); finish(row, head + 1);
    }
}

template <typename KV, typename Rows, typename Finish>
inline void scan_fast_exp(const Rows &queries, int stride, const KV &kv, int start,
                          Rows &output, Finish finish) {
    constexpr int groups = q_heads / 2;
    const int tasks = int(queries.size()) * groups;
#pragma omp parallel for schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int row = task / groups, head = task % groups * 2;
        const float *query = queries[row].data() + head * stride;
        const Head q[2] = {pack(query), pack(query + stride)};
        pair_fast_exp(q, kv, start + row + 1, head / 8, output[row].data() + head * dim);
        finish(row, head); finish(row, head + 1);
    }
}

template <typename KV, typename Rows, typename Finish>
inline void scan_group4(const Rows &queries, int stride, const KV &kv, int start,
                        Rows &output, Finish finish) {
    const bool group_four = queries.size() > 1;
    const int groups = group_four ? q_heads / 4 : q_heads / 2;
    const int tasks = int(queries.size()) * groups;
#pragma omp parallel for schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int row = task / groups, head = task % groups * (group_four ? 4 : 2);
        // Keep decode parallelism: with one row, the pair path exposes twice as many tasks.
        if (!group_four) {
            const float *query = queries[row].data() + head * stride;
            const Head q[2] = {pack(query), pack(query + stride)};
            pair(q, kv, start + row + 1, head / 8, output[row].data() + head * dim);
            finish(row, head); finish(row, head + 1);
        } else {
            const float *query = queries[row].data() + head * stride;
            const Head q[4] = {pack(query), pack(query + stride),
                               pack(query + 2 * stride), pack(query + 3 * stride)};
            group4(q, kv, start + row + 1, head / 8, output[row].data() + head * dim);
            for (int h = 0; h < 4; ++h) finish(row, head + h);
        }
    }
}

template <typename KV, typename Rows, typename Finish>
inline void scan_group4_fast_exp(const Rows &queries, int stride, const KV &kv, int start,
                                 Rows &output, Finish finish) {
    const bool group_four = queries.size() > 1;
    const int groups = group_four ? q_heads / 4 : q_heads / 2;
    const int tasks = int(queries.size()) * groups;
#pragma omp parallel for schedule(static)
    for (int task = 0; task < tasks; ++task) {
        const int row = task / groups, head = task % groups * (group_four ? 4 : 2);
        if (!group_four) {
            const float *query = queries[row].data() + head * stride;
            const Head q[2] = {pack(query), pack(query + stride)};
            pair_fast_exp(q, kv, start + row + 1, head / 8,
                          output[row].data() + head * dim);
            finish(row, head); finish(row, head + 1);
        } else {
            const float *query = queries[row].data() + head * stride;
            const Head q[4] = {pack(query), pack(query + stride),
                               pack(query + 2 * stride), pack(query + 3 * stride)};
            group4_fast_exp(q, kv, start + row + 1, head / 8,
                            output[row].data() + head * dim);
            for (int h = 0; h < 4; ++h) finish(row, head + h);
        }
    }
}
} // namespace q8_gqa
