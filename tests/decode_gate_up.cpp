#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// Read eight real experts from each GGUF tensor. Keep their original IDs/strides.
// Offsets are tensor data offsets from GGUFReader, in bytes within each shard.
int main(int argc, char **argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: q4-gate-up-check IQ2_S|IQ3_XXS gate.gguf offset up.gguf offset\n");
        return 2;
    }
    const std::string name = argv[1];
    GGML_ASSERT(name == "IQ2_S" || name == "IQ3_XXS");
    const auto type = name == "IQ2_S" ? GGML_TYPE_IQ2_S : GGML_TYPE_IQ3_XXS;
    constexpr int width = 2048, rows = 512;
    const std::array<int32_t, 8> experts{31, 4, 227, 29, 17, 155, 99, 2};
    ggml_backend_load_all_from_path(".");
    auto cpu = ggml_backend_init_by_name("CPU", nullptr);
    GGML_ASSERT(cpu);
    auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto set_threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_n_threads");
    GGML_ASSERT(set_threads);
    set_threads(cpu, 4);

    auto ctx = ggml_init({1 << 18, nullptr, true});
    auto gate = ggml_new_tensor_3d(ctx, type, width, rows, 256);
    auto up = ggml_dup_tensor(ctx, gate);
    auto both = ggml_new_tensor_3d(ctx, type, width, 2 * rows, 256);
    auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, 1);
    auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts.size(), 1);
    auto g = ggml_mul_mat_id(ctx, gate, input, ids);
    auto u = ggml_mul_mat_id(ctx, up, input, ids);
    auto gu = ggml_mul_mat_id(ctx, both, input, ids);
    auto separate = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(separate, g);
    ggml_build_forward_expand(separate, u);
    auto fused = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(fused, gu);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(buffer);

    std::vector<char> bytes(gate->nb[2]);
    for (int projection = 0; projection < 2; ++projection) {
        const int arg = 2 + 2 * projection;
        std::ifstream shard(argv[arg], std::ios::binary);
        const auto offset = std::stoull(argv[arg + 1]);
        auto weight = projection == 0 ? gate : up;
        for (const int e : experts) {
            shard.seekg(offset + e * bytes.size());
            GGML_ASSERT(shard.read(bytes.data(), bytes.size()));
            ggml_backend_tensor_set(weight, bytes.data(), e * weight->nb[2], bytes.size());
            ggml_backend_tensor_set(both, bytes.data(), e * both->nb[2] + projection * bytes.size(), bytes.size());
        }
    }
    std::array<float, width> activation;
    for (int i = 0; i < width; ++i) activation[i] = std::sin(i * 0.013);
    ggml_backend_tensor_set(input, activation.data(), 0, sizeof(activation));
    ggml_backend_tensor_set(ids, experts.data(), 0, sizeof(experts));
    auto run = [&](ggml_cgraph *graph) {
        GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu);
    };
    run(separate);
    run(fused);
    std::vector<float> gates(rows * experts.size()), ups(gates.size()), joined(2 * gates.size());
    ggml_backend_tensor_get(g, gates.data(), 0, ggml_nbytes(g));
    ggml_backend_tensor_get(u, ups.data(), 0, ggml_nbytes(u));
    ggml_backend_tensor_get(gu, joined.data(), 0, ggml_nbytes(gu));
    for (size_t k = 0; k < experts.size(); ++k) {
        const auto pair = joined.data() + 2 * rows * k;
        GGML_ASSERT(std::memcmp(pair, gates.data() + rows * k, rows * sizeof(float)) == 0);
        GGML_ASSERT(std::memcmp(pair + rows, ups.data() + rows * k, rows * sizeof(float)) == 0);
    }
    GGML_ASSERT(std::all_of(joined.begin(), joined.end(), [](float v) { return std::isfinite(v); }));
    for (int repeat = 0; repeat < 4; ++repeat) {
        for (bool combine : {false, true, true, false}) {
            const auto start = std::chrono::steady_clock::now();
            constexpr int runs = 8;
            for (int i = 0; i < runs; ++i) run(combine ? fused : separate);
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            std::printf("%s,%d,%s,%d,%zu,%.6f\n", name.c_str(), repeat, combine ? "fused" : "separate", runs, joined.size(), elapsed.count() / runs);
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}
