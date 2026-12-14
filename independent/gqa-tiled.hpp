#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace tiled_gqa {
using Quad = float __attribute__((vector_size(16)));
inline Quad load(const float *p) {
    Quad v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
// [token][2 KV heads][256 channels]. Each task owns adjacent query heads
// from the same KV head. No global scratch and no reads beyond the causal end.
template <int Heads>
inline void group(const float *query, int stride, const float *keys, const float *values,
                  int tokens, int first_head, float *out) {
    static_assert(Heads == 2 || Heads == 4);
    constexpr int tile = 32;
    const int offset = (first_head / 8) * 256;
    Quad accum[Heads][64]{};
    float peak[Heads], den[Heads]{};
    std::fill_n(peak, Heads, -std::numeric_limits<float>::infinity());
    for (int begin = 0; begin < tokens; begin += tile) {
        const int size = std::min(tile, tokens - begin);
        float scores[Heads][tile], next[Heads];
        std::copy_n(peak, Heads, next);
        for (int i = 0; i < size; ++i) {
            const float *k = keys + (begin + i) * 512 + offset;
            Quad dots[Heads][4]{};
            for (int d = 0; d < 256; d += 16) {
                for (int j = 0; j < 4; ++j) {
                    const Quad kv = load(k + d + 4 * j);
                    for (int h = 0; h < Heads; ++h)
                        dots[h][j] += kv * load(query + h * stride + d + 4 * j);
                }
            }
            for (int h = 0; h < Heads; ++h) {
                Quad z = (dots[h][0] + dots[h][1]) + (dots[h][2] + dots[h][3]);
                float score = ((z[0] + z[1]) + (z[2] + z[3])) * 0.0625f;
                scores[h][i] = score;
                next[h] = std::max(next[h], score);
            }
        }
        for (int h = 0; h < Heads; ++h) {
            if (begin && next[h] > peak[h]) {
                float scale = std::exp(peak[h] - next[h]);
                den[h] *= scale;
                for (Quad &v : accum[h]) v *= scale;
            }
            peak[h] = next[h];
            float sum = 0;
            for (int i = 0; i < size; ++i) {
                scores[h][i] = std::exp(scores[h][i] - peak[h]);
                sum += scores[h][i];
            }
            den[h] += sum;
        }
        // Keep four vectors per head in registers across the value tile.
        for (int d = 0; d < 64; d += 4) {
            Quad partial[Heads][4];
            for (int h = 0; h < Heads; ++h)
                std::copy_n(accum[h] + d, 4, partial[h]);
            for (int i = 0; i < size; ++i) {
                const float *v = values + (begin + i) * 512 + offset + d * 4;
                for (int j = 0; j < 4; ++j) {
                    Quad x = load(v + 4 * j);
                    for (int h = 0; h < Heads; ++h)
                        partial[h][j] += x * scores[h][i];
                }
            }
            for (int h = 0; h < Heads; ++h)
                std::copy_n(partial[h], 4, accum[h] + d);
        }
    }
    for (int h = 0; h < Heads; ++h) {
        const float inv = 1.f / den[h];
        for (int j = 0; j < 64; ++j) {
            Quad x = accum[h][j] * inv;
            std::memcpy(out + h * 256 + 4 * j, &x, sizeof(x));
        }
    }
}

// One parallel region per candidate block. The last rows are speculative
// and must never be visible to earlier queries, even after a cache rollback.
template <int Heads, typename Rows, typename Finish>
inline void scan(const Rows &queries, int stride, const float *keys, const float *values,
                 int start, Rows &output, Finish finish) {
    constexpr int groups = 16 / Heads;
    const int tasks = int(queries.size()) * groups;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < tasks; ++t) {
        const int row = t / groups, head = (t % groups) * Heads;
        group<Heads>(queries[row].data() + head * stride, stride, keys, values,
                     start + row + 1, head, output[row].data() + head * 256);
        for (int j = 0; j < Heads; ++j) finish(row, head + j);
    }
}
} // namespace tiled_gqa
