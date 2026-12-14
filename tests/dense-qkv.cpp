#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// Compare one real Q4_K QKV projection in the default and interleaved CPU formats.
int main(int argc, char **argv) {
    if (argc != 3) return 2; // shard path and absolute tensor offset from GGUFReader
    ggml_backend_load_all_from_path(".");
    auto cpu = ggml_backend_init_by_name("CPU", nullptr);
    GGML_ASSERT(cpu);
    auto dev = ggml_backend_get_device(cpu);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto extra = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    auto threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    GGML_ASSERT(extra && threads);
    threads(cpu, 4);
    ggml_backend_buffer_type_t packed = nullptr;
    for (auto p = extra(dev); p && *p; ++p)
        if (!std::strcmp(ggml_backend_buft_name(*p), "CPU_REPACK")) packed = *p;
    GGML_ASSERT(packed);
    constexpr int width = 2048, rows = 12288;
    auto weights = ggml_init({1 << 16, nullptr, true});
    auto reordered = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_K, width, rows);
    auto wb = ggml_backend_alloc_ctx_tensors_from_buft(weights, packed);
    GGML_ASSERT(wb && reordered->extra);
    auto ctx = ggml_init({1 << 18, nullptr, true});
    auto plain = ggml_dup_tensor(ctx, reordered);
    auto input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    ggml_tensor *out[] = {ggml_mul_mat(ctx, plain, input), ggml_mul_mat(ctx, reordered, input)};
    ggml_cgraph *graphs[2];
    for (int i = 0; i < 2; ++i) {
        graphs[i] = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graphs[i], out[i]);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(buf);
    std::vector<char> bytes(ggml_nbytes(plain));
    std::ifstream shard(argv[1], std::ios::binary);
    shard.seekg(std::stoll(argv[2]));
    GGML_ASSERT(shard.read(bytes.data(), bytes.size()));
    for (auto *w : {plain, reordered}) ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    std::vector<float> activation(width), a(rows), b(rows);
    for (int trial = 0; trial < 12; ++trial) {
        for (int j = 0; j < width; ++j)
            activation[j] = std::sin(j * 0.015 + trial) + std::cos(j * 0.37 - trial);
        ggml_backend_tensor_set(input, activation.data(), 0, ggml_nbytes(input));
        double us[2];
        for (int order = 0; order < 2; ++order) {
            const int i = (trial + order) % 2;
            const auto start = std::chrono::steady_clock::now();
            for (int k = 0; k < 8; ++k)
                GGML_ASSERT(ggml_backend_graph_compute(cpu, graphs[i]) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(cpu);
            us[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 8;
            ggml_backend_tensor_get(out[i], i ? b.data() : a.data(), 0, ggml_nbytes(out[i]));
        }
        float max_error = 0;
        for (int j = 0; j < rows; ++j) {
            const float delta = std::abs(a[j] - b[j]);
            GGML_ASSERT(std::isfinite(delta) && delta <= 1e-4f * (1 + std::abs(a[j])));
            max_error = std::max(delta, max_error);
        }
        std::printf("%d plain_us=%.3f repack_us=%.3f max_abs=%.9g\n", trial, us[0], us[1], max_error);
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_free(weights);
    ggml_backend_free(cpu);
}
