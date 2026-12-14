#pragma once
#include "gqa-tiled.hpp"
#include <limits>
#include <vector>

namespace exact_gqa {
using tiled_gqa::Quad;
using tiled_gqa::load;
template <int Heads>
inline void group(const float *query, int stride, const float *keys, const float *values,
                  int tokens, int first_head, float *output) {
    static_assert(Heads == 2 || Heads == 4);
    const int offset = (first_head / 8) * 256;
    std::vector<float> scores(size_t(Heads) * tokens);
    float peak[Heads];
    std::fill_n(peak, Heads, -std::numeric_limits<float>::infinity());
    for (int i = 0; i < tokens; ++i) {
        const float *k = keys + i * 512 + offset;
        float dots[Heads]{};
        // Preserve the reference kernel's channel-ordered FP32 reduction.
        // Load each K scalar once, then reuse it across its grouped Q heads.
        for (int d = 0; d < 256; ++d) {
            const float kv = k[d];
            for (int h = 0; h < Heads; ++h)
                dots[h] += query[h * stride + d] * kv;
        }
        for (int h = 0; h < Heads; ++h) {
            const float score = dots[h] * 0.0625f;
            scores[size_t(h) * tokens + i] = score;
            if (score > peak[h]) peak[h] = score;
        }
    }
    for (int h = 0; h < Heads; ++h) {
        float *row = scores.data() + size_t(h) * tokens;
        float den = 0.f;
        for (int i = 0; i < tokens; ++i) {
            row[i] = std::exp(row[i] - peak[h]);
            den += row[i];
        }
        for (int d = 0; d < 256; d += 4) {
            Quad acc{};
            for (int i = 0; i < tokens; ++i) {
                const float weight = row[i] / den;
                const float *v = values + i * 512 + offset + d;
                acc += load(v) * weight;
            }
            std::memcpy(output + h * 256 + d, &acc, sizeof(acc));
        }
    }
}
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
} // namespace exact_gqa
