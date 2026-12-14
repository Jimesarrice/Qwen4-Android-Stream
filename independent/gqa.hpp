#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

inline void gqa_head(const float *q, const float *keys, const float *values,
                     int tokens, int head, float *output) {
    const int group_offset = head / 8 * 256;
    std::vector<float> scores(tokens);
    for (int i = 0; i < tokens; ++i) {
        const float *k = keys + i * 512 + group_offset;
        scores[i] = std::inner_product(q, q + 256, k, 0.f) * 0.0625f;
    }
    float peak = *std::max_element(scores.begin(), scores.end()), den = 0;
    for (auto &score : scores) {
        score = std::exp(score - peak);
        den += score;
    }
    for (int i = 0; i < tokens; ++i) {
        const float *v = values + i * 512 + group_offset;
        for (int j = 0; j < 256; ++j)
            output[j] += scores[i] / den * v[j];
    }
}
