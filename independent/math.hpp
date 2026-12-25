#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "gpu.hpp"

using Vec = std::vector<float>;
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }
inline float half_at(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return h;
}
struct Activation {
    std::vector<int8_t> bytes;
    std::vector<int> sums;
    Vec scales;
    static inline float quantize32(const float *x, int8x16_t (&out)[2]) {
        float32x4_t peak4 = vdupq_n_f32(0);
        for (int j = 0; j < 32; j += 4)
            peak4 = vmaxq_f32(peak4, vabsq_f32(vld1q_f32(x + j)));
        float peak = vmaxvq_f32(peak4), scale = peak > 0 ? peak / 127.f : 1.f;
        for (int half = 0; half < 2; ++half) {
            const float *p = x + half * 16;
            int16x8_t a =
                vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p), vdupq_n_f32(scale)))),
                             vmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p + 4), vdupq_n_f32(scale)))));
            int16x8_t b =
                vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p + 8), vdupq_n_f32(scale)))),
                             vmovn_s32(vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p + 12), vdupq_n_f32(scale)))));
            out[half] = vcombine_s8(vmovn_s16(a), vmovn_s16(b));
        }
        return scale;
    }
    explicit Activation(const Vec &x) : bytes(x.size()), sums(x.size() / 16), scales(x.size() / 32) {
        for (size_t i = 0; i < x.size(); i += 32) {
            int8x16_t halves[2];
            scales[i / 32] = quantize32(x.data() + i, halves);
            for (int half = 0; half < 2; ++half) {
                int8x16_t q = halves[half];
                vst1q_s8(bytes.data() + i + half * 16, q);
                sums[i / 16 + half] = vaddlvq_s8(q);
            }
        }
    }
};
struct Tensor;
inline bool use_dense_q4(const Tensor &w);
inline std::vector<Vec> project_dense_q4(const Tensor &w, const std::vector<Vec> &x);
inline bool has_cpu_panel(const Tensor &t);
inline Vec panel_row(const Tensor &t, Activation a);
struct Tensor {
    int cols, rows, kind;
    const uint8_t *data;
    size_t stride() const {
        switch (kind) {
        case 0:
        case 26: // GGML I32 storage, accessed explicitly by its consumer
            return size_t(cols) * 4;
        case 1:
            return size_t(cols) * 2;
        case 2:
            if (cols % 32 == 0)
                return size_t(cols / 32) * 18;
            break;
        case 8: // GGUF Q8_0: fp16 scale followed by 32 signed bytes
            if (cols % 32 == 0)
                return size_t(cols / 32) * 34;
            break;
        case 10:
            if (cols % 256 == 0)
                return size_t(cols / 256) * 84;
            break;
        }
        throw std::runtime_error("unsupported GGUF row");
    }
    Vec row(int r = 0) const {
        if (r < 0 || r >= rows)
            throw std::runtime_error("GGUF row outside tensor");
        const uint8_t *p = data + r * stride();
        Vec v(cols);
        if (kind == 0)
            memcpy(v.data(), p, cols * 4);
        else if (kind == 1)
            for (int j = 0; j < cols; ++j)
                v[j] = half_at(p + j * 2);
        else if (kind == 2) {
            for (int c = 0; c < cols; c += 32, p += 18)
                for (int j = 0; j < 32; ++j)
                    v[c + j] = half_at(p) * (((p[2 + j % 16] >> (j / 16 * 4)) & 15) - 8);
        } else if (kind == 8) {
            for (int c = 0; c < cols; c += 32, p += 34) {
                const float scale = half_at(p);
                const auto *q = reinterpret_cast<const int8_t *>(p + 2);
                for (int j = 0; j < 32; ++j)
                    v[c + j] = scale * q[j];
            }
        } else
            throw std::runtime_error("unsupported embedding type");
        return v;
    }
    float quantized_dot(const uint8_t *p, const Activation &a) const {
        float res = 0;
        if (kind == 2) {
            for (int i = 0; i < cols; i += 32, p += 18) {
                uint8x16_t raw = vld1q_u8(p + 2);
                int8x16_t low = vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(15)));
                int8x16_t high = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
                int32x4_t z = vdotq_s32(vdupq_n_s32(0), low, vld1q_s8(&a.bytes[i]));
                z = vdotq_s32(z, high, vld1q_s8(&a.bytes[i + 16]));
                res += half_at(p) * a.scales[i / 32] *
                       (vaddvq_s32(z) - 8 * (a.sums[i / 16] + a.sums[i / 16 + 1]));
            }
        } else if (kind == 8) {
            for (int i = 0; i < cols; i += 32, p += 34) {
                const auto *q = reinterpret_cast<const int8_t *>(p + 2);
                int32x4_t z = vdotq_s32(vdupq_n_s32(0), vld1q_s8(q), vld1q_s8(&a.bytes[i]));
                z = vdotq_s32(z, vld1q_s8(q + 16), vld1q_s8(&a.bytes[i + 16]));
                res += half_at(p) * a.scales[i / 32] * vaddvq_s32(z);
            }
        } else if (kind == 10) {
            for (int i = 0; i < cols; i += 256, p += 84) {
                float scale = half_at(p + 80), bias = half_at(p + 82);
                for (int g = 0; g < 16; ++g) {
                    int k = i + 16 * g;
                    uint8x16_t raw = vld1q_u8(p + 16 + 32 * (g / 8) + 16 * (g % 2));
                    uint8x16_t q = vandq_u8(vshlq_u8(raw, vdupq_n_s8(-2 * ((g / 2) % 4))), vdupq_n_u8(3));
                    int z =
                        vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(q), vld1q_s8(&a.bytes[k])));
                    res += a.scales[k / 32] * ((p[g] & 15) * scale * z - (p[g] >> 4) * bias * a.sums[k / 16]);
                }
            }
        } else
            throw std::runtime_error("unsupported projection type");
        return res;
    }
    Vec project(const Vec &x) const {
        if ((int)x.size() != cols || cols % 32)
            throw std::runtime_error("projection dimensions");
        if (use_dense_q4(*this))
            return std::move(project_dense_q4(*this, {x}).front());
        if (kind == 0 || kind == 1) {
            Vec y(rows);
#pragma omp parallel for schedule(static) if (rows >= 64)
            for (int i = 0; i < rows; ++i) {
                float32x4_t acc = vdupq_n_f32(0);
                if (kind == 0) {
                    const float *w = reinterpret_cast<const float *>(data) + size_t(i) * cols;
                    for (int j = 0; j < cols; j += 4)
                        acc = vfmaq_f32(acc, vld1q_f32(x.data() + j), vld1q_f32(w + j));
                } else {
                    const auto *w = reinterpret_cast<const float16_t *>(data) + size_t(i) * cols;
                    for (int j = 0; j < cols; j += 4)
                        acc = vfmaq_f32(acc, vld1q_f32(x.data() + j), vcvt_f32_f16(vld1_f16(w + j)));
                }
                y[i] = vaddvq_f32(acc);
            }
            return y;
        }
        Activation a(x);
        if (gpu_projection && kind == 2 && cols <= 10240 && rows % 64 == 0 &&
            (rows >= 16384 || (gpu_dense && rows >= 512 && cols >= 1024))) {
            std::vector<uint8_t> packed(cols + a.scales.size() * sizeof(float));
            memcpy(packed.data(), a.bytes.data(), cols);
            memcpy(packed.data() + cols, a.scales.data(), a.scales.size() * sizeof(float));
            return gpu_projection->run(data, cols, rows, packed.data(), packed.size());
        }
        if (has_cpu_panel(*this))
            return panel_row(*this, std::move(a));
        size_t pitch = stride();
        Vec y(rows);
#pragma omp parallel for schedule(static) if (rows >= 64)
        for (int i = 0; i < rows; ++i)
            y[i] = quantized_dot(data + pitch * i, a);
        return y;
    }
};
inline void norm(float *x, int n, const float *weight, bool rms = true) {
    float sum = 0;
    for (int j = 0; j < n; ++j)
        sum += x[j] * x[j];
    float factor = rms ? 1.f / std::sqrt(sum / n + 1e-6f) : 1.f / std::max(std::sqrt(sum), 1e-6f);
    for (int j = 0; j < n; ++j)
        x[j] *= factor * (weight ? weight[j] : 1.f);
}

#include "panels.hpp"
#include "vocab.hpp"
