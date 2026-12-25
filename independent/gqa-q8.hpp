#pragma once
#include "qsa-indexer.hpp"
#include <algorithm>
#include <array>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace q8_gqa {
constexpr int dim = 256, kv_heads = 2, q_heads = 16;
struct Head { int8_t data[dim]; float scale; };
static_assert(sizeof(Head) == 260, "unexpected Q8 head layout");

struct HeadBuf {
    std::vector<Head> own;
    Head *ext = nullptr;
    int8_t *ext_data = nullptr;
    float *ext_scale = nullptr;
    size_t ext_len = 0, ext_cap = 0;

    Head *data() { return ext ? ext : own.data(); }
    const Head *data() const { return ext ? ext : own.data(); }
    bool is_external() const { return ext != nullptr || ext_data != nullptr; }
    size_t size() const { return is_external() ? ext_len : own.size(); }
    size_t capacity() const { return is_external() ? ext_cap : own.capacity(); }
    Head &operator[](size_t i) {
        if (ext_data) throw std::runtime_error("Q8 KV split storage has no Head reference");
        return data()[i];
    }
    const Head &operator[](size_t i) const {
        if (ext_data) throw std::runtime_error("Q8 KV split storage has no Head reference");
        return data()[i];
    }
    const int8_t *vector(size_t i) const { return ext_data ? ext_data + i * dim : data()[i].data; }
    float scale(size_t i) const { return ext_data ? ext_scale[i] : data()[i].scale; }
    void set(size_t i, const Head &v) {
        if (ext_data) {
            std::memcpy(ext_data + i * dim, v.data, dim);
            ext_scale[i] = v.scale;
        } else data()[i] = v;
    }
    Head get(size_t i) const {
        if (!ext_data) return data()[i];
        Head v{};
        std::memcpy(v.data, ext_data + i * dim, dim);
        v.scale = ext_scale[i];
        return v;
    }
    void reserve(size_t cap) { if (!is_external()) own.reserve(cap); }
    void resize(size_t n) {
        if (!is_external()) { own.resize(n); return; }
        if (n > ext_cap) throw std::runtime_error("Q8 KV external slab capacity exceeded");
        if (n > ext_len) {
            if (ext_data) {
                std::memset(ext_data + ext_len * dim, 0, (n - ext_len) * dim);
                std::fill(ext_scale + ext_len, ext_scale + n, 0.f);
            } else std::fill(ext + ext_len, ext + n, Head{});
        }
        ext_len = n;
    }
    void set_len_external(size_t n) {
        if (!is_external()) throw std::runtime_error("Q8 KV set_len_external requires external slab");
        if (n > ext_cap) throw std::runtime_error("Q8 KV external slab capacity exceeded");
        ext_len = n;
    }
    void push_back(const Head &v) {
        if (!is_external()) { own.push_back(v); return; }
        if (ext_len >= ext_cap) throw std::runtime_error("Q8 KV external slab capacity exceeded");
        set(ext_len++, v);
    }
    void attach(Head *p, size_t cap) {
        const size_t cur = size();
        if (cur > cap) throw std::runtime_error("Q8 KV attach smaller than current size");
        if (cur > 0 && (ext != p || ext_data))
            for (size_t i = 0; i < cur; ++i) p[i] = get(i);
        ext = p;
        ext_data = nullptr;
        ext_scale = nullptr;
        ext_len = cur;
        ext_cap = cap;
        if (!own.empty()) {
            std::vector<Head>().swap(own);
        }
    }
    void attach_split(int8_t *vectors, float *scales, size_t cap) {
        const size_t cur = size();
        if (cur > cap) throw std::runtime_error("Q8 KV split attach smaller than current size");
        if (cur > 0 && (ext_data != vectors || ext_scale != scales))
            for (size_t i = 0; i < cur; ++i) {
                const Head v = get(i);
                std::memcpy(vectors + i * dim, v.data, dim);
                scales[i] = v.scale;
            }
        ext = nullptr;
        ext_data = vectors;
        ext_scale = scales;
        ext_len = cur;
        ext_cap = cap;
        if (!own.empty()) std::vector<Head>().swap(own);
    }
    void detach_to_owned() {
        if (!is_external()) return;
        own.resize(ext_len);
        for (size_t i = 0; i < ext_len; ++i) own[i] = get(i);
        ext = nullptr;
        ext_data = nullptr;
        ext_scale = nullptr;
        ext_len = 0;
        ext_cap = 0;
    }
};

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
    std::array<HeadBuf, kv_heads> k, v;
    size_t size() const { return k[0].size(); }
    size_t capacity() const { return k[0].capacity(); }
    bool is_external() const { return k[0].is_external(); }
    size_t bytes() const {
        size_t total = 0;
        for (int h = 0; h < kv_heads; ++h) total += (k[h].size() + v[h].size()) * sizeof(Head);
        return total;
    }
    void attach_external(Head *base, size_t cap) {
        for (int h = 0; h < kv_heads; ++h) k[h].attach(base + size_t(h) * cap, cap);
        for (int h = 0; h < kv_heads; ++h) v[h].attach(base + size_t(kv_heads + h) * cap, cap);
    }
    // Each head owns a cap*260-byte region: cap contiguous 256-byte vectors,
    // followed by cap FP32 scales. This preserves total storage while aligning
    // every token vector for the DSP's 128-byte HVX fetches.
    void attach_external_split(uint8_t *base, size_t cap) {
        const size_t head_stride = cap * sizeof(Head);
        for (int h = 0; h < kv_heads; ++h) {
            uint8_t *p = base + size_t(h) * head_stride;
            k[h].attach_split(reinterpret_cast<int8_t *>(p),
                              reinterpret_cast<float *>(p + cap * dim), cap);
        }
        for (int h = 0; h < kv_heads; ++h) {
            uint8_t *p = base + size_t(kv_heads + h) * head_stride;
            v[h].attach_split(reinterpret_cast<int8_t *>(p),
                              reinterpret_cast<float *>(p + cap * dim), cap);
        }
    }
    void detach_to_owned() {
        for (int h = 0; h < kv_heads; ++h) { k[h].detach_to_owned(); v[h].detach_to_owned(); }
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
    void resize(size_t tokens) {
        for (int h = 0; h < kv_heads; ++h) { k[h].resize(tokens); v[h].resize(tokens); }
    }
    void advance_external(size_t tokens) {
        for (int h = 0; h < kv_heads; ++h) { k[h].set_len_external(tokens); v[h].set_len_external(tokens); }
    }
    void write_at(size_t pos, const float *keys, const float *values) {
        for (int h = 0; h < kv_heads; ++h) {
            k[h].set(pos, pack(keys + h * dim));
            v[h].set(pos, pack(values + h * dim));
        }
    }
    const int8_t *key_data(int h, int t) const { return k[h].vector(size_t(t)); }
    float key_scale(int h, int t) const { return k[h].scale(size_t(t)); }
    const int8_t *value_data(int h, int t) const { return v[h].vector(size_t(t)); }
    float value_scale(int h, int t) const { return v[h].scale(size_t(t)); }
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

// Two adjacent rows x four heads share each key load. Each row keeps its
// original softmax order. Only the second row may see the final KV entry.
template <typename KV>
inline void group4_two_queries(const Head (&q)[8], const KV &kv, int tokens, int kh,
                               float *first, float *second) {
    thread_local std::vector<std::array<float,8>> scores;
    if (scores.size() < size_t(tokens)) scores.resize(tokens);
    float peak[8], scale[8], denom[8]{};
    for (int h=0; h<8; ++h) {
        peak[h] = -std::numeric_limits<float>::infinity();
        scale[h] = q[h].scale * 0.0625f;
    }
    for (int t=0; t<tokens; ++t) {
        const auto *k = kv.key_data(kh,t);
        int32x4_t dot[8]{};
        for (int d=0; d<dim; d+=16) {
            const auto key = vld1q_s8(k+d);
            for (int h=0; h<8; ++h)
                dot[h] = vdotq_s32(dot[h], key, vld1q_s8(q[h].data+d));
        }
        const float ks = kv.key_scale(kh,t);
        for (int h=0; h<8; ++h) {
            const float s = vaddvq_s32(dot[h]) * (scale[h]*ks);
            scores[t][h] = s;
            if (h>=4 || t+1<tokens) peak[h] = std::max(peak[h],s);
        }
    }
    for (int t=0; t<tokens; ++t) {
        const float vs = kv.value_scale(kh,t);
        for (int h=0; h<8; ++h) {
            const float p = h<4 && t+1==tokens ? 0.f : std::exp(scores[t][h]-peak[h]);
            denom[h] += p;
            scores[t][h] = p*vs;
        }
    }
    // 8 columns keep 16 accumulators live. Load each group of four
    // probabilities contiguously and share the widened V across all heads.
    float32x4_t y[8][dim/4]{};
    for (int tile=0; tile<tokens; tile+=64) {
        const int end = std::min(tile+64,tokens);
        for (int d=0; d<dim; d+=8) {
            float32x4_t acc[8][2];
            for (int h=0; h<8; ++h) std::copy_n(y[h]+d/4,2,acc[h]);
            for (int t=tile; t<end; ++t) {
                const auto v = vmovl_s8(vld1_s8(kv.value_data(kh,t)+d));
                const auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
                const auto hi = vcvtq_f32_s32(vmovl_high_s16(v));
                for (int h=0; h<8; ++h) {
                    acc[h][0] = vfmaq_n_f32(acc[h][0], lo, scores[t][h]);
                    acc[h][1] = vfmaq_n_f32(acc[h][1], hi, scores[t][h]);
                }
            }
            for (int h=0; h<8; ++h) std::copy_n(acc[h],2,y[h]+d/4);
        }
    }
    for (int h=0; h<8; ++h) {
        float *out = (h<4 ? first : second) + (h%4)*dim;
        const float inv = 1.f/denom[h];
        for (int d=0; d<dim/4; ++d) vst1q_f32(out+4*d, vmulq_n_f32(y[h][d],inv));
    }
}

template <typename KV, typename Rows, typename Finish>
inline void scan_two_queries(const Rows &queries, int stride, const KV &kv, int start,
                             Rows &output, Finish finish) {
    if (queries.size()<2) return scan_group4(queries,stride,kv,start,output,finish);
    constexpr int groups=q_heads/4;
    const int tasks = ((int(queries.size())+1)/2)*groups;
#pragma omp parallel for schedule(static)
    for (int task=0; task<tasks; ++task) {
        const int r=2*(task/groups), head=4*(task%groups);
        const bool paired = r+1<int(queries.size());
        if (paired) {
            Head q[8];
            for (int h=0; h<8; ++h)
                q[h] = pack(queries[r+h/4].data()+(head+h%4)*stride);
            group4_two_queries(q,kv,start+r+2,head/8,output[r].data()+head*dim,
                               output[r+1].data()+head*dim);
        } else {
            Head q[4];
            for (int h=0; h<4; ++h) q[h] = pack(queries[r].data()+(head+h)*stride);
            group4(q,kv,start+r+1,head/8,output[r].data()+head*dim);
        }
        for (int h=0; h<4; ++h) {
            finish(r,head+h);
            if (paired) finish(r+1,head+h);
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

template <typename KV>
inline void pair_qsa(const Head (&q)[2], const KV &kv, const int32_t *blocks, int n_blocks,
                     int tail_start, int tail_len, int kh, float *out) {
    const int total = n_blocks * qsa::ratio + tail_len;
    thread_local std::vector<float> s0, s1;
    thread_local std::vector<int32_t> toks;
    if (int(s0.size()) < total) {
        s0.resize(total);
        s1.resize(total);
        toks.resize(total);
    }
    int idx = 0;
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int base = blocks[bi] * qsa::ratio;
        toks[idx++] = base;
        toks[idx++] = base + 1;
        toks[idx++] = base + 2;
        toks[idx++] = base + 3;
    }
    for (int u = 0; u < tail_len; ++u) toks[idx++] = tail_start + u;

    float peak0 = -std::numeric_limits<float>::infinity();
    float peak1 = -std::numeric_limits<float>::infinity();
    const float qs0 = q[0].scale * 0.0625f;
    const float qs1 = q[1].scale * 0.0625f;
    for (int i = 0; i < total; ++i) {
        if (i + 4 < total) {
            const int8_t *pk = kv.key_data(kh, toks[i + 4]);
            __builtin_prefetch(pk, 0, 0);
            __builtin_prefetch(pk + 128, 0, 0);
        }
        const int t = toks[i];
        const int8_t *k = kv.key_data(kh, t);
        int32x4_t acc00{}, acc01{}, acc10{}, acc11{};
        for (int d = 0; d < dim; d += 32) {
            const int8x16_t k0 = vld1q_s8(k + d), k1 = vld1q_s8(k + d + 16);
            acc00 = vdotq_s32(acc00, k0, vld1q_s8(q[0].data + d));
            acc01 = vdotq_s32(acc01, k1, vld1q_s8(q[0].data + d + 16));
            acc10 = vdotq_s32(acc10, k0, vld1q_s8(q[1].data + d));
            acc11 = vdotq_s32(acc11, k1, vld1q_s8(q[1].data + d + 16));
        }
        const float ks = kv.key_scale(kh, t);
        const float sc0 = vaddvq_s32(vaddq_s32(acc00, acc01)) * (qs0 * ks);
        const float sc1 = vaddvq_s32(vaddq_s32(acc10, acc11)) * (qs1 * ks);
        s0[i] = sc0;
        s1[i] = sc1;
        peak0 = std::max(peak0, sc0);
        peak1 = std::max(peak1, sc1);
    }

    float den0 = 0.f, den1 = 0.f;
    for (int i = 0; i < total; ++i) {
        const float vs = kv.value_scale(kh, toks[i]);
        const float p0 = std::exp(s0[i] - peak0);
        const float p1 = std::exp(s1[i] - peak1);
        den0 += p0;
        den1 += p1;
        s0[i] = p0 * vs;
        s1[i] = p1 * vs;
    }

    float32x4_t y0[dim / 4]{}, y1[dim / 4]{};
    constexpr int tile = 64;
    for (int begin = 0; begin < total; begin += tile) {
        const int end = std::min(begin + tile, total);
        for (int d = 0; d < dim; d += 16) {
            float32x4_t a0[4], a1[4];
            std::copy_n(y0 + d / 4, 4, a0);
            std::copy_n(y1 + d / 4, 4, a1);
            for (int i = begin; i < end; ++i) {
                if ((d & 63) == 0 && i + 4 < end)
                    __builtin_prefetch(kv.value_data(kh, toks[i + 4]) + d, 0, 0);
                const int8x16_t bytes = vld1q_s8(kv.value_data(kh, toks[i]) + d);
                const int16x8_t lo = vmovl_s8(vget_low_s8(bytes));
                const int16x8_t hi = vmovl_high_s8(bytes);
                const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
                const float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(lo));
                const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
                const float32x4_t f3 = vcvtq_f32_s32(vmovl_high_s16(hi));
                const float w0 = s0[i], w1 = s1[i];
                a0[0] = vfmaq_n_f32(a0[0], f0, w0);
                a0[1] = vfmaq_n_f32(a0[1], f1, w0);
                a0[2] = vfmaq_n_f32(a0[2], f2, w0);
                a0[3] = vfmaq_n_f32(a0[3], f3, w0);
                a1[0] = vfmaq_n_f32(a1[0], f0, w1);
                a1[1] = vfmaq_n_f32(a1[1], f1, w1);
                a1[2] = vfmaq_n_f32(a1[2], f2, w1);
                a1[3] = vfmaq_n_f32(a1[3], f3, w1);
            }
            std::copy_n(a0, 4, y0 + d / 4);
            std::copy_n(a1, 4, y1 + d / 4);
        }
    }
    const float inv0 = 1.f / den0, inv1 = 1.f / den1;
    for (int d = 0; d < dim / 4; ++d) {
        vst1q_f32(out + d * 4, vmulq_n_f32(y0[d], inv0));
        vst1q_f32(out + dim + d * 4, vmulq_n_f32(y1[d], inv1));
    }
}

template <typename KV, typename Rows, typename Finish>
inline void scan_qsa_decode(const Rows &queries, int stride, const KV &kv, int start,
                            const qsa::Selection *sels, Rows &output, Finish finish) {
    if (sels[0].dense) {
        scan(queries, stride, kv, start, output, finish);
        return;
    }
    constexpr int groups = q_heads / 2;
#pragma omp parallel for schedule(static)
    for (int group = 0; group < groups; ++group) {
        const int head = group * 2;
        const float *query = queries[0].data() + head * stride;
        const Head q[2] = {pack(query), pack(query + stride)};
        pair_qsa(q, kv, sels[0].blocks.data(), sels[0].n_blocks,
                 sels[0].tail_start, sels[0].tail_len, head / 8,
                 output[0].data() + head * dim);
        finish(0, head);
        finish(0, head + 1);
    }
}
} // namespace q8_gqa
