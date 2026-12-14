#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "iq2-ready-order.h"
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using Ready = void (*)(const ggml_tensor *, int, void *);
static void ready(const ggml_tensor *, int expert, void *data) {
    auto *counts = static_cast<std::atomic<int> *>(data);
    GGML_ASSERT(expert >= 0 && expert < 256);
    ++counts[expert];
}
int main(int argc, char **argv) {
    const bool order_trial = argc == 3 && std::string(argv[2]) == "order";
    GGML_ASSERT(argc == 2 || order_trial || (argc == 3 && std::string(argv[2]) == "teams"));
    const bool team_trial = argc == 3;
    const char *team_env = std::getenv("Q4_IQ2_TEAM");
    const bool tiles = team_env && std::string(team_env) == "tiles";
    const int team_size = team_env ? std::atoi(team_env) : 0;
    GGML_ASSERT(!team_trial || team_size == 0 || team_size == 1 || team_size == 2);
    ggml_backend_load_all_from_path(".");
    auto cpu = ggml_backend_init_by_name("CPU", nullptr);
    GGML_ASSERT(cpu);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
    auto hook = (void (*)(Ready, void *))ggml_backend_reg_get_proc_address(reg, "ggml_cpu_set_expert_ready_hook");
    auto threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    GGML_ASSERT(hook && threads);
    std::array<std::atomic<int>, 256> counters{};
    hook(ready, counters.data());
    std::array<int32_t, 8> ids{31, 4, -1, 29, 4, 155, 99, 2};
    for (int layer : {0, 8}) for (int proj : {0, 2}) {
        const int width = proj ? 512 : 2048, height = proj ? 2048 : 512, activations = proj ? 8 : 1;
        if (team_trial && layer != 0) continue;
        const auto type = team_trial ? GGML_TYPE_IQ2_XXS : layer == 0 ? (proj ? GGML_TYPE_IQ3_XXS : GGML_TYPE_IQ2_S)
                                     : (proj ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ3_XXS);
        auto ctx = ggml_init({1 << 18, nullptr, true});
        auto w = ggml_new_tensor_3d(ctx, type, width, height, 256);
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, activations);
        auto routes = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
        auto y = ggml_mul_mat_id(ctx, w, x, routes);
        auto graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, y);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        GGML_ASSERT(buffer);
        std::vector<char> bytes(w->nb[2]);
        const std::string file = team_trial ? "w" + std::to_string(width)
                                            : "layer" + std::to_string(layer) + ".iq" + std::to_string(proj);
        std::ifstream input(std::string(argv[1]) + "/" + file, std::ios::binary);
        GGML_ASSERT(input.read(bytes.data(), bytes.size()));
        for (int e : ids) {
            if (e < 0) continue;
            // Permute whole quantized rows to distinguish experts with the same input.
            const size_t offset = (e % height) * w->nb[1], base = size_t(e) * w->nb[2];
            ggml_backend_tensor_set(w, bytes.data()+offset, base, bytes.size()-offset);
            ggml_backend_tensor_set(w, bytes.data(), base+bytes.size()-offset, offset);
        }
        std::vector<float> a(width * activations), ref(height * 8), got(ref.size());
        for (size_t i = 0; i < a.size(); ++i) a[i] = std::sin(i*0.013);
        ggml_backend_tensor_set(x, a.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(routes, ids.data(), 0, sizeof(ids));
        for (int n : {4, 6}) {
            if (team_trial && n != 4) continue;
            threads(cpu, n);
            unsetenv("Q4_DECODE_SLOTS");
            if (team_trial) hook(nullptr, nullptr);
            GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, ref.data(), 0, ggml_nbytes(y));
            for (auto &count : counters) count = 0;
            if (team_trial) hook(ready, counters.data());
            else setenv("Q4_DECODE_SLOTS", "1", 1);
            if (order_trial) {
                auto set_query = (void (*)(q4_ready_query))ggml_backend_reg_get_proc_address(reg, "q4_set_ready_query");
                GGML_ASSERT(set_query);
                set_query([](const ggml_tensor *, const uint8_t *selected, int count, void *) -> uint32_t {
                    const std::array<uint8_t, 6> expected{2, 4, 29, 31, 99, 155};
                    GGML_ASSERT(count == 6 && !std::memcmp(selected, expected.data(), count));
                    return 0b101010;
                });
            }
            std::fill(got.begin(), got.end(), NAN);
            ggml_backend_tensor_set(y, got.data(), 0, ggml_nbytes(y));
            GGML_ASSERT(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
            GGML_ASSERT(std::memcmp(ref.data(), got.data(), ggml_nbytes(y)) == 0);
            for (float value : got) GGML_ASSERT(std::isfinite(value));
            for (int e = 0; e < 256; ++e) {
                int expected = 0;
                for (int id : ids) expected += id == e;
                if (team_trial) expected = team_size ? expected * team_size : (expected ? n : 0);
                if (team_trial && tiles) {
                    expected = 0;
                    for (int id : ids) if (id == e) expected += height / 128;
                }
                GGML_ASSERT(counters[e] == expected);
            }
            std::printf("layer=%d proj=%d threads=%d exact=%zu\n", layer, proj, n, got.size());
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    hook(nullptr, nullptr);
    ggml_backend_free(cpu);
}
