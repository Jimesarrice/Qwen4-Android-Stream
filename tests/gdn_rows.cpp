// Write every defined attention output and rollback plane for bytewise A/B testing.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    ggml_backend_load_all_from_path(".");
    auto backend = ggml_backend_init_by_name("CPU", nullptr);
    if (!backend) return 1;
    auto file = std::fopen(argv[1], "wb");
    if (!file) return 1;
    uint32_t rng = 17;
    for (int width : {1, 2, 5, 6, 8, 9}) {
        for (int slots : {1, 4, 8}) {
            auto ctx = ggml_init({1 << 20, nullptr, true});
            constexpr int dim = 128, heads = 4;
            auto tensor = [&](int x, int y, int z) {
                return ggml_new_tensor_3d(ctx, GGML_TYPE_F32, x, y, z);
            };
            std::array<ggml_tensor *, 6> args = {tensor(dim, 2, width), tensor(dim, 2, width),
                tensor(dim, heads, width), tensor(1, heads, width), tensor(1, heads, width),
                tensor(dim, dim, heads)};
            auto out = ggml_gated_delta_net(ctx, args[0], args[1], args[2], args[3], args[4], args[5], slots);
            auto graph = ggml_new_graph_custom(ctx, 32, false);
            ggml_build_forward_expand(graph, out);
            auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (!buffer) return 1;
            for (auto input : args) {
                std::vector<float> values(ggml_nelements(input));
                for (auto &v : values) {
                    rng = rng * 1664525u + 1013904223u;
                    v = (int(rng >> 16) - 32768) / 262144.f;
                }
                ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
            }
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
            std::vector<float> result(dim * heads * width + std::min(slots, width) * dim * dim * heads);
            ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
            if (std::fwrite(result.data(), sizeof(float), result.size(), file) != result.size()) return 1;
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
    return std::fclose(file) != 0;
}
