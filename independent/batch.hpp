#pragma once
#include "math.hpp"
#include "hmx.hpp"
using BatchRows = std::vector<Vec>;

// Keep the hardware projection width fixed while a complete layer can
// see many more rows. The tail uses exactly the original short-row kernel.
template<class F> inline BatchRows project_tiles(const BatchRows &x, F project) {
    BatchRows out;
    out.reserve(x.size());
    for (size_t i = 0; i < x.size(); i += 8) {
        BatchRows tile(x.begin() + i, x.begin() + std::min(i + 8, x.size()));
        auto y = project(tile);
        for (auto &r : y) out.emplace_back(std::move(r));
    }
    return out;
}

// Share one weight load and Q2/Q4 unpack across prompt or verification rows.
inline BatchRows project_rows(const Tensor &t, const BatchRows &x) {
    int n = int(x.size());
    if (n > 8) return project_tiles(x, [&](const BatchRows &part) { return project_rows(t, part); });
    if ((t.kind == 0 || t.kind == 1) && n >= 2 && n <= 8) {
        BatchRows result(n, Vec(t.rows));
        for (const auto &input : x)
            if (int(input.size()) != t.cols || t.cols % 4)
                throw std::runtime_error("FP32 batch dimensions");
#pragma omp parallel for schedule(static) if (t.rows >= 64)
        for (int row = 0; row < t.rows; ++row) {
            const uint8_t *w = t.data + size_t(row) * t.stride();
            float32x4_t sums[8] = {};
            for (int j = 0; j < t.cols; j += 4) {
                auto weights = t.kind == 0 ? vld1q_f32(reinterpret_cast<const float *>(w) + j) :
                    vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16 *>(w) + j));
                for (int i = 0; i < n; ++i)
                    sums[i] = vfmaq_f32(sums[i], vld1q_f32(x[i].data() + j), weights);
            }
            for (int i = 0; i < n; ++i)
                result[i][row] = vaddvq_f32(sums[i]);
        }
        return result;
    }
    if (n <= 8 && use_dense_q4(t)) return project_dense_q4(t, x);
    if (hmx_projection && n >= 2 && t.kind == 2 && t.cols == 2048 && t.rows == 8192)
        return hmx_projection->run(t, x);
    if (n < 2 || n > 8 || (t.kind != 2 && t.kind != 10) ||
        (gpu_projection && (t.rows >= 16384 || gpu_dense))) {
        BatchRows y;
        for (const auto &r : x)
            y.push_back(t.project(r));
        return y;
    }
    std::vector<Activation> input;
    for (auto &r : x)
        input.emplace_back(r);
    BatchRows y(n, Vec(t.rows));
    if(has_cpu_panel(t)) {cpu_panels->project(t,input,y);return y;}
    size_t pitch = t.stride();
#pragma omp parallel for schedule(static)
    for (int row = 0; row < t.rows; ++row) {
        float sums[8] = {};
        const uint8_t *p = t.data + size_t(row) * pitch;
        if (t.kind == 2) {
            for (int i = 0; i < t.cols; i += 32, p += 18) {
                uint8x16_t raw = vld1q_u8(p + 2);
                int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(15))), vdupq_n_s8(8));
                int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), vdupq_n_s8(8));
                float d = half_at(p);
                for (int r = 0; r < n; ++r) {
                    auto v = &input[r].bytes[i];
                    auto acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(v));
                    acc = vdotq_s32(acc, hi, vld1q_s8(v + 16));
                    sums[r] += d * input[r].scales[i / 32] * vaddvq_s32(acc);
                }
            }
        } else {
            for (int i = 0; i < t.cols; i += 256, p += 84) {
                float d = half_at(p + 80), m = half_at(p + 82);
                for (int g = 0; g < 16; ++g) {
                    int k = i + g * 16;
                    auto raw = vld1q_u8(p + 16 + g / 8 * 32 + g % 2 * 16);
                    auto q = vreinterpretq_s8_u8(
                        vandq_u8(vshlq_u8(raw, vdupq_n_s8(-2 * (g / 2 % 4))), vdupq_n_u8(3)));
                    float sc = d * (p[g] & 15), bias = m * (p[g] >> 4);
                    for (int r = 0; r < n; ++r) {
                        int dot = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q, vld1q_s8(&input[r].bytes[k])));
                        sums[r] += input[r].scales[k / 32] * (sc * dot - bias * input[r].sums[k / 16]);
                    }
                }
            }
        }
        for (int r = 0; r < n; ++r)
            y[r][row] = sums[r];
    }
    return y;
}
