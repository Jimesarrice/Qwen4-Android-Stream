#include "ple-vulkan.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Each output row selects a different signed BF16 input. This makes every
// output exactly checkable, including the split between key and value rows.
int main(int argc, char **argv) {
    constexpr int width = 2048, keys = 8192, values = 2048;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({64u << 20, nullptr, false}), ggml_free);
    auto *key = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, width, keys);
    auto *value = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_BF16, width, values);
    if (argc == 2 && std::strcmp(argv[1], "single") == 0) {
        for (auto *w : {key, value}) {
            auto *weights = static_cast<ggml_bf16_t *>(w->data);
            uint32_t state = w == key ? 42 : 51;
            for (int64_t i = 0; i < ggml_nelements(w); ++i) {
                state = state * 1664525u + 1013904223u;
                weights[i] = ggml_fp32_to_bf16((int(state >> 16) - 32768) * 0.000001f);
            }
        }
        unsetenv("Q4_PLE_SINGLE");
        auto baseline = PleVulkan::create(key, value);
        setenv("Q4_PLE_SINGLE", "1", 1);
        auto single = PleVulkan::create(key, value);
        if (!baseline || !single) return 1;
        auto *x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
        auto *out = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, keys + values);
        out->src[0] = x;
        std::vector<float> ref(keys + values);
        for (int pass = 0; pass < 12; ++pass) {
            for (int i = 0; i < width; ++i)
                static_cast<float *>(x->data)[i] = std::sin(float(i * 17 + pass * 31) * 0.003f);
            double us[2];
            for (int j = 0; j < 2; ++j) {
                int index = (j + pass) % 2;
                auto &gpu = index ? single : baseline;
                auto start = std::chrono::steady_clock::now();
                PleVulkan::compute(out, 0, 1, gpu.get());
                us[index] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
                if (!gpu->active()) return 2;
                auto *y = static_cast<float *>(out->data);
                if (!std::all_of(y, y + ref.size(), [](float a) { return std::isfinite(a); })) return 3;
                if (j == 0) std::copy_n(y, ref.size(), ref.begin());
                else if (std::memcmp(y, ref.data(), ref.size()*sizeof(float))) return 4;
            }
            std::printf("pass=%d exact=%zu baseline_us=%.1f single_us=%.1f\n", pass, ref.size(), us[0], us[1]);
        }
        return 0;
    }
    if (argc != 1) return 2;
    auto column = [](int row) { return (row * 67 + row / 113) % width; };
    for (int row = 0; row < keys + values; ++row) {
        auto *w = row < keys ? key : value;
        auto *data = static_cast<ggml_bf16_t *>(w->data) + size_t(row < keys ? row : row-keys) * width;
        for (int i = 0; i < width; ++i) data[i] = {};
        data[column(row)] = ggml_fp32_to_bf16(row % 2 ? -1 : 1);
    }
    auto gpu = PleVulkan::create(key, value);
    if (!gpu) return 1;
    for (int tokens : {1, 3, 4, 5, 38, 64, 65, 127, 128, 129, 255, PleVulkan::max_tokens}) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> batch(
            ggml_init({16u << 20, nullptr, false}), ggml_free);
        auto *input = ggml_new_tensor_2d(batch.get(), GGML_TYPE_F32, width, tokens);
        auto *out = ggml_new_tensor_2d(batch.get(), GGML_TYPE_F32, keys+values, tokens);
        out->src[0] = input;
        auto *x = static_cast<float *>(input->data);
        for (int i = 0; i < tokens*width; ++i) x[i] = float((i*13 % 1009)-503) / 7;
        PleVulkan::compute(out, 0, 1, gpu.get());
        if (!gpu->active()) return 2;
        for (int t = 0; t < tokens; ++t) {
            for (int row = 0; row < keys+values; ++row) {
                float ref = ggml_bf16_to_fp32(ggml_fp32_to_bf16(x[t*width + column(row)]));
                int dst = row < keys ? t*keys + row : tokens*keys + t*values + row-keys;
                if (static_cast<float *>(out->data)[dst] != (row % 2 ? -ref : ref)) {
                    fprintf(stderr, "Mismatch for tokens=%d token=%d row=%d\n", tokens, t, row);
                    return 3;
                }
            }
        }
        printf("PASS tokens=%d outputs=%d\n", tokens, tokens*(keys+values));
    }
}
