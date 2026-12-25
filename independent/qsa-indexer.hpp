#pragma once
#include "math.hpp"
#include <algorithm>
#include <array>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace qsa {
constexpr int ratio = 4;
constexpr int idx_dim = 128;
constexpr int idx_heads = 4;
constexpr int top_k_tokens = 2048;
constexpr int top_k_blocks = top_k_tokens / ratio; // 512
constexpr int dense_limit = top_k_tokens + ratio - 1; // 2051
constexpr int rot_half = 32; // n_rot = 64

struct Head128 {
    int8_t data[idx_dim];
    float scale;
};
static_assert(sizeof(Head128) == 132, "unexpected QSA Q8 block layout");

inline Head128 pack128(const float *x) {
    float32x4_t vmax = vdupq_n_f32(0);
    for (int d = 0; d < idx_dim; d += 4)
        vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(x + d)));
    const float peak = vmaxvq_f32(vmax);
    Head128 q{};
    if (peak == 0.f) return q;
    q.scale = peak / 127.f;
    const float inv = 1.f / q.scale;
    for (int d = 0; d < idx_dim; d += 16) {
        auto quant = [&](int j) { return vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + d + j), inv)); };
        int16x8_t a = vcombine_s16(vqmovn_s32(quant(0)), vqmovn_s32(quant(4)));
        int16x8_t b = vcombine_s16(vqmovn_s32(quant(8)), vqmovn_s32(quant(12)));
        vst1q_s8(q.data + d, vcombine_s8(vqmovn_s16(a), vqmovn_s16(b)));
    }
    return q;
}

inline void rope64_cs(float *v, const float *c, const float *s) {
    for (int j = 0; j < rot_half; j += 4) {
        float32x4_t left = vld1q_f32(v + j);
        float32x4_t right = vld1q_f32(v + j + rot_half);
        float32x4_t cv = vld1q_f32(c + j);
        float32x4_t sv = vld1q_f32(s + j);
        vst1q_f32(v + j, vsubq_f32(vmulq_f32(left, cv), vmulq_f32(right, sv)));
        vst1q_f32(v + j + rot_half, vaddq_f32(vmulq_f32(right, cv), vmulq_f32(left, sv)));
    }
}

inline void compute_rope_cs(int pos, float *c, float *s) {
    for (int j = 0; j < rot_half; ++j) {
        float a = pos * std::pow(1e7f, -j / 32.f);
        c[j] = std::cos(a);
        s[j] = std::sin(a);
    }
}

inline void rope64(float *v, int pos) {
    float c[rot_half], s[rot_half];
    compute_rope_cs(pos, c, s);
    rope64_cs(v, c, s);
}

struct Selection {
    std::array<int32_t, top_k_blocks> blocks{};
    int n_blocks = 0;
    int tail_start = 0;
    int tail_len = 0;
    bool dense = true;
};

struct Cache {
    std::vector<Head128> blk_k;
    // Keep last 16 raw un-pooled k rows so speculative rollback (<= 7 tokens)
    // can rebuild partial block tails without storing full-history raw keys.
    std::array<std::array<float, idx_dim>, 16> raw_ring{};
    size_t n_tokens = 0;

    void reserve(size_t max_tokens) { blk_k.reserve(max_tokens / ratio + 1); }
    size_t size() const { return n_tokens; }
    size_t bytes() const { return blk_k.size() * sizeof(Head128) + sizeof(raw_ring); }

    void truncate(size_t pos) {
        if (pos > n_tokens || n_tokens - pos > 12)
            throw std::runtime_error("QSA cache rollback out of ring window");
        n_tokens = pos;
        blk_k.resize(pos / ratio);
    }

    void append_batch(const std::vector<Vec> &k_raw_rows, int start, const float *k_norm_w) {
        if (n_tokens != size_t(start))
            throw std::runtime_error("QSA cache length mismatch");
        const int n = int(k_raw_rows.size());
        if (n <= 0) return;
        const int prev_full = int(n_tokens) / ratio;
        const int total = start + n;
        const int new_full = total / ratio;
        blk_k.resize(new_full);

        // First handle any blocks whose tokens span prior raw_ring and this batch.
        const int split_blk_end = std::min(new_full, (start + ratio - 1) / ratio);
        for (int b = prev_full; b < split_blk_end; ++b) {
            float pooled[idx_dim]{};
            for (int r = 0; r < ratio; ++r) {
                const int p = b * ratio + r;
                const float *src = p < start ? raw_ring[p & 15].data() : k_raw_rows[p - start].data();
                for (int d = 0; d < idx_dim; ++d) pooled[d] += src[d];
            }
            for (int d = 0; d < idx_dim; ++d) pooled[d] *= 0.25f;
            norm(pooled, idx_dim, k_norm_w);
            rope64(pooled, b * ratio);
            blk_k[b] = pack128(pooled);
        }

        // Remaining completed blocks fall entirely within k_raw_rows.
        if (new_full > split_blk_end) {
            const int todo = new_full - split_blk_end;
#pragma omp parallel for schedule(static) if (todo >= 8)
            for (int b = split_blk_end; b < new_full; ++b) {
                const int base = b * ratio - start;
                float pooled[idx_dim];
                const float *r0 = k_raw_rows[base + 0].data();
                const float *r1 = k_raw_rows[base + 1].data();
                const float *r2 = k_raw_rows[base + 2].data();
                const float *r3 = k_raw_rows[base + 3].data();
                for (int d = 0; d < idx_dim; d += 4) {
                    // A complete block inside a verification batch must use
                    // the same summation order as four single-token appends.
                    float32x4_t s = vaddq_f32(vld1q_f32(r0 + d), vld1q_f32(r1 + d));
                    if (n <= 8) s = vaddq_f32(vaddq_f32(s, vld1q_f32(r2 + d)), vld1q_f32(r3 + d));
                    else s = vaddq_f32(s, vaddq_f32(vld1q_f32(r2 + d), vld1q_f32(r3 + d)));
                    vst1q_f32(pooled + d, vmulq_n_f32(s, 0.25f));
                }
                norm(pooled, idx_dim, k_norm_w);
                rope64(pooled, b * ratio);
                blk_k[b] = pack128(pooled);
            }
        }

        const int ring_start = std::max(start, total - 16);
        for (int p = ring_start; p < total; ++p)
            std::copy_n(k_raw_rows[p - start].data(), idx_dim, raw_ring[p & 15].data());
        n_tokens = size_t(total);
    }

    // Strided overload for zero-copy reading directly from DSP io_out buffer.
    void append_batch_strided(const float *k_base, size_t row_stride, int n, int start,
                              const float *k_norm_w, const float *rope_cs = nullptr) {
        if (n_tokens != size_t(start))
            throw std::runtime_error("QSA cache length mismatch");
        if (n <= 0) return;
        const int prev_full = int(n_tokens) / ratio;
        const int total = start + n;
        const int new_full = total / ratio;
        blk_k.resize(new_full);

        const int split_blk_end = std::min(new_full, (start + ratio - 1) / ratio);
        for (int b = prev_full; b < split_blk_end; ++b) {
            float pooled[idx_dim]{};
            for (int r = 0; r < ratio; ++r) {
                const int p = b * ratio + r;
                const float *src = p < start ? raw_ring[p & 15].data() : (k_base + size_t(p - start) * row_stride);
                for (int d = 0; d < idx_dim; ++d) pooled[d] += src[d];
            }
            for (int d = 0; d < idx_dim; ++d) pooled[d] *= 0.25f;
            norm(pooled, idx_dim, k_norm_w);
            rope64(pooled, b * ratio);
            blk_k[b] = pack128(pooled);
        }

        if (new_full > split_blk_end) {
            const int todo = new_full - split_blk_end;
#pragma omp parallel for schedule(static) if (todo >= 8)
            for (int b = split_blk_end; b < new_full; ++b) {
                const int base = b * ratio - start;
                float pooled[idx_dim];
                const float *r0 = k_base + size_t(base + 0) * row_stride;
                const float *r1 = k_base + size_t(base + 1) * row_stride;
                const float *r2 = k_base + size_t(base + 2) * row_stride;
                const float *r3 = k_base + size_t(base + 3) * row_stride;
                for (int d = 0; d < idx_dim; d += 4) {
                    float32x4_t s = vaddq_f32(vld1q_f32(r0 + d), vld1q_f32(r1 + d));
                    if (n <= 8) s = vaddq_f32(vaddq_f32(s, vld1q_f32(r2 + d)), vld1q_f32(r3 + d));
                    else s = vaddq_f32(s, vaddq_f32(vld1q_f32(r2 + d), vld1q_f32(r3 + d)));
                    vst1q_f32(pooled + d, vmulq_n_f32(s, 0.25f));
                }
                norm(pooled, idx_dim, k_norm_w);
                if (rope_cs) rope64_cs(pooled, rope_cs + size_t(base) * 64, rope_cs + size_t(base) * 64 + 32);
                else rope64(pooled, b * ratio);
                blk_k[b] = pack128(pooled);
            }
        }

        const int ring_start = std::max(start, total - 16);
        for (int p = ring_start; p < total; ++p)
            std::copy_n(k_base + size_t(p - start) * row_stride, idx_dim, raw_ring[p & 15].data());
        n_tokens = size_t(total);
    }
};

__attribute__((target("i8mm"), noinline))
inline void score_blocks_i8mm(const Head128 (&qh)[idx_heads], const Head128 *blk_k,
                              int first_blk, int end_blk, float *scores) {
    alignas(64) int8x16_t query[idx_dim / 8][2];
    for (int d = 0; d < idx_dim; d += 8) {
        query[d / 8][0] = vcombine_s8(vld1_s8(qh[0].data + d), vld1_s8(qh[1].data + d));
        query[d / 8][1] = vcombine_s8(vld1_s8(qh[2].data + d), vld1_s8(qh[3].data + d));
    }
    const float qs[4] = {qh[0].scale, qh[1].scale, qh[2].scale, qh[3].scale};
    const float32x4_t zero = vdupq_n_f32(0.f);
    int b = first_blk;
    for (; b + 8 <= end_blk; b += 8) {
        int32x4_t acc[4][2]{};
        for (int d = 0; d < idx_dim; d += 8) {
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const auto k = vcombine_s8(vld1_s8(blk_k[b + 2 * i].data + d),
                                           vld1_s8(blk_k[b + 2 * i + 1].data + d));
                acc[i][0] = vmmlaq_s32(acc[i][0], k, query[d / 8][0]);
                acc[i][1] = vmmlaq_s32(acc[i][1], k, query[d / 8][1]);
            }
        }
        for (int i = 0; i < 4; ++i) {
            const float bs0 = blk_k[b + 2 * i].scale;
            const float bs1 = blk_k[b + 2 * i + 1].scale;
            const auto d0_01 = vcvtq_f32_s32(acc[i][0]);
            const auto d0_23 = vcvtq_f32_s32(acc[i][1]);
            const float32x4_t sc0 = {qs[0] * bs0, qs[1] * bs0, qs[2] * bs0, qs[3] * bs0};
            const float32x4_t sc1 = {qs[0] * bs1, qs[1] * bs1, qs[2] * bs1, qs[3] * bs1};
            const float32x4_t v0 = vmaxq_f32(zero, vmulq_f32(vcombine_f32(vget_low_f32(d0_01), vget_low_f32(d0_23)), sc0));
            const float32x4_t v1 = vmaxq_f32(zero, vmulq_f32(vcombine_f32(vget_high_f32(d0_01), vget_high_f32(d0_23)), sc1));
            scores[b + 2 * i] = vaddvq_f32(v0);
            scores[b + 2 * i + 1] = vaddvq_f32(v1);
        }
    }
    for (; b < end_blk; ++b) {
        int32x4_t acc[4]{};
        for (int d = 0; d < idx_dim; d += 16) {
            const int8x16_t kv = vld1q_s8(blk_k[b].data + d);
            for (int h = 0; h < idx_heads; ++h)
                acc[h] = vdotq_s32(acc[h], kv, vld1q_s8(qh[h].data + d));
        }
        float sum = 0.f;
        const float bs = blk_k[b].scale;
        for (int h = 0; h < idx_heads; ++h) {
            const float s = float(vaddvq_s32(acc[h])) * (qs[h] * bs);
            if (s > 0.f) sum += s;
        }
        scores[b] = sum;
    }
}

inline void prepare_query_heads_cs(const float *q_row, const float *c, const float *s, const float *q_norm_w,
                                   Head128 (&qh)[idx_heads]) {
    float tmp[idx_dim];
    for (int h = 0; h < idx_heads; ++h) {
        std::copy_n(q_row + h * idx_dim, idx_dim, tmp);
        norm(tmp, idx_dim, q_norm_w);
        rope64_cs(tmp, c, s);
        qh[h] = pack128(tmp);
    }
}

inline void prepare_query_heads(const float *q_row, int pos, const float *q_norm_w,
                                Head128 (&qh)[idx_heads]) {
    float c[rot_half], s[rot_half];
    compute_rope_cs(pos, c, s);
    prepare_query_heads_cs(q_row, c, s, q_norm_w, qh);
}

// Keep normalization/rotation in one compiled call site for one-row decode
// and speculative verification. Small rounding changes can swap block 512.
__attribute__((noinline)) inline void decode_heads(const float *q, int pos, const float *norm,
                                                   Head128 (&out)[idx_heads]) {
    prepare_query_heads(q, pos, norm, out);
}

inline void select_decode_rows(const Cache &cache, const std::vector<Vec> &queries, int start,
                               const float *norm, std::vector<Selection> &sels) {
    const int n = int(queries.size());
    const int stride = (start + n) / ratio;
    constexpr int chunk = 256;
    const int chunks = (stride + chunk - 1) / chunk;
    struct Scratch {
        Head128 q[idx_heads];
        int n_full;
    } work[8];
    thread_local std::vector<float> scores;
    thread_local std::vector<int32_t> order;
    scores.resize(n * stride);
    order.resize(n * stride);
    auto *values = scores.data();
    auto *ids = order.data();
    for (int r = 0; r < n; ++r) {
        const int full = work[r].n_full = (start + r + 1) / ratio;
        sels[r].dense = full <= top_k_blocks;
        if (sels[r].dense) continue;
        sels[r].n_blocks = top_k_blocks;
        sels[r].tail_start = full * ratio;
        sels[r].tail_len = start + r + 1 - full * ratio;
        decode_heads(queries[r].data(), start+r, norm, work[r].q);
    }
    // Only the score ranges are distributed. Each output row owns a
    // disjoint scratch slice and sees exactly its causal prefix.
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int i = 0; i < n * chunks; ++i) {
            const int r = i / chunks, first = (i % chunks) * chunk;
            const int end = std::min(first + chunk, work[r].n_full);
            if (sels[r].dense || first >= end) continue;
            score_blocks_i8mm(work[r].q, cache.blk_k.data(), first, end, values + r*stride);
            for (int b = first; b < end; ++b) ids[r*stride + b] = b;
        }
#pragma omp for schedule(static)
        for (int r = 0; r < n; ++r) {
            if (sels[r].dense) continue;
            int32_t *p = ids + r*stride;
            const float *s = values + r*stride;
            std::nth_element(p, p + top_k_blocks, p + work[r].n_full,
                            [s](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
            std::sort(p, p + top_k_blocks);
            std::copy_n(p, top_k_blocks, sels[r].blocks.begin());
        }
    }
}

__attribute__((noinline)) inline void select_blocks(const Cache &cache, const std::vector<Vec> &q_rows, int start,
                          const float *q_norm_w, std::vector<Selection> &sels) {
    const int n = int(q_rows.size());
    sels.resize(n);
    if (start + n <= dense_limit) {
        for (int r = 0; r < n; ++r) sels[r].dense = true;
        return;
    }
    if (n > 1 && n <= 8 && !getenv("QSTREAM_NO_QSA_PARALLEL_SELECT")) {
        select_decode_rows(cache, q_rows, start, q_norm_w, sels);
        return;
    }
    if (n > 1 && n <= 8 && getenv("QSTREAM_QSA_SERIAL_SELECT")) {
        std::vector<Selection> one;
        for (int r = 0; r < n; ++r) {
            select_blocks(cache, {q_rows[r]}, start + r, q_norm_w, one);
            sels[r] = one[0];
        }
        return;
    }
    if (n == 1) {
        const int pos = start;
        const int n_full = (pos + 1) / ratio;
        const int tail_start = n_full * ratio;
        const int tail_len = (pos + 1) - tail_start;
        if (n_full <= top_k_blocks) {
            sels[0].dense = true;
            return;
        }
        sels[0].dense = false;
        sels[0].n_blocks = top_k_blocks;
        sels[0].tail_start = tail_start;
        sels[0].tail_len = tail_len;
        Head128 qh[idx_heads];
        decode_heads(q_rows[0].data(), pos, q_norm_w, qh);
        thread_local std::vector<float> scores;
        thread_local std::vector<int32_t> idx;
        scores.resize(n_full);
        idx.resize(n_full);
        float *scores_ptr = scores.data();
        int32_t *idx_ptr = idx.data();
        const Head128 *blk_ptr = cache.blk_k.data();
        constexpr int chunk_blk = 256;
        const int n_chunks = (n_full + chunk_blk - 1) / chunk_blk;
#pragma omp parallel for schedule(static) if (n_full >= 1024)
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int b0 = ch * chunk_blk;
            const int b1 = std::min(n_full, b0 + chunk_blk);
            score_blocks_i8mm(qh, blk_ptr, b0, b1, scores_ptr);
            for (int b = b0; b < b1; ++b) idx_ptr[b] = b;
        }
        std::nth_element(idx.begin(), idx.begin() + top_k_blocks, idx.end(),
                         [&](int a, int b) {
                             return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
                         });
        std::copy_n(idx.begin(), top_k_blocks, sels[0].blocks.begin());
        std::sort(sels[0].blocks.begin(), sels[0].blocks.end());
        return;
    }

#pragma omp parallel for schedule(dynamic, 4)
    for (int r = 0; r < n; ++r) {
        const int pos = start + r;
        const int n_full = (pos + 1) / ratio;
        const int tail_start = n_full * ratio;
        const int tail_len = (pos + 1) - tail_start;
        if (n_full <= top_k_blocks) {
            sels[r].dense = true;
            continue;
        }
        sels[r].dense = false;
        sels[r].n_blocks = top_k_blocks;
        sels[r].tail_start = tail_start;
        sels[r].tail_len = tail_len;
        Head128 qh[idx_heads];
        prepare_query_heads(q_rows[r].data(), pos, q_norm_w, qh);
        thread_local std::vector<float> scores;
        thread_local std::vector<int32_t> idx;
        if (int(scores.size()) < n_full) scores.resize(n_full);
        if (int(idx.size()) < n_full) idx.resize(n_full);
        score_blocks_i8mm(qh, cache.blk_k.data(), 0, n_full, scores.data());
        for (int b = 0; b < n_full; ++b) idx[b] = b;
        std::nth_element(idx.begin(), idx.begin() + top_k_blocks, idx.begin() + n_full,
                         [&](int a, int b) {
                             return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
                         });
        std::copy_n(idx.begin(), top_k_blocks, sels[r].blocks.begin());
    std::sort(sels[r].blocks.begin(), sels[r].blocks.end());
    }
}

__attribute__((noinline)) inline void select_blocks_strided(const Cache &cache, const float *q_base,
                          size_t row_stride, int n, int start,
                          const float *q_norm_w, std::vector<Selection> &sels,
                          const float *rope_cs = nullptr) {
    sels.resize(n);
    if (start + n <= dense_limit) {
        for (int r = 0; r < n; ++r) sels[r].dense = true;
        return;
    }
#pragma omp parallel for schedule(dynamic, 4)
    for (int r = 0; r < n; ++r) {
        const int pos = start + r;
        const int n_full = (pos + 1) / ratio;
        const int tail_start = n_full * ratio;
        const int tail_len = (pos + 1) - tail_start;
        if (n_full <= top_k_blocks) {
            sels[r].dense = true;
            continue;
        }
        sels[r].dense = false;
        sels[r].n_blocks = top_k_blocks;
        sels[r].tail_start = tail_start;
        sels[r].tail_len = tail_len;
        Head128 qh[idx_heads];
        if (rope_cs) {
            const float *c = rope_cs + size_t(r) * 64;
            const float *s = c + 32;
            prepare_query_heads_cs(q_base + size_t(r) * row_stride, c, s, q_norm_w, qh);
        } else {
            prepare_query_heads(q_base + size_t(r) * row_stride, pos, q_norm_w, qh);
        }
        thread_local std::vector<float> scores;
        thread_local std::vector<int32_t> idx;
        if (int(scores.size()) < n_full) scores.resize(n_full);
        if (int(idx.size()) < n_full) idx.resize(n_full);
        score_blocks_i8mm(qh, cache.blk_k.data(), 0, n_full, scores.data());
        for (int b = 0; b < n_full; ++b) idx[b] = b;
        std::nth_element(idx.begin(), idx.begin() + top_k_blocks, idx.begin() + n_full,
                         [&](int a, int b) {
                             return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
                         });
        std::copy_n(idx.begin(), top_k_blocks, sels[r].blocks.begin());
        std::sort(sels[r].blocks.begin(), sels[r].blocks.end());
    }
}
} // namespace qsa
