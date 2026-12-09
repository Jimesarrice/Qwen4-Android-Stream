#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

// Called only in the probe build. Isolate logits so its input is still live,
// and top-k so its strided ID view has been filled. Ignore model warm-up.
static bool q4_capture_route(ggml_tensor *node, bool ask) {
    const char *directory = std::getenv("Q4_ROUTE_CAPTURE");
    if (!directory) return false;
    for (int layer : {0, 8}) {
        const std::string suffix = "-" + std::to_string(layer);
        const bool gate = node->name == "ffn_moe_logits" + suffix;
        if (!gate && node->name != "ffn_moe_topk" + suffix) continue;
        auto *t = gate ? node->src[1] : node;
        if (!t || t->ne[1] != 128) return false;
        if (ask) return true;
        if (t->ne[0] != (gate ? 2048 : 8) || t->nb[0] != 4 ||
            t->type != (gate ? GGML_TYPE_F32 : GGML_TYPE_I32))
            throw std::runtime_error("unexpected route capture layout");
        const auto path = std::string(directory) + "/layer" + std::to_string(layer) +
                          (gate ? ".f32" : ".ids");
        FILE *f = std::fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot create route capture");
        std::vector<char> row(t->ne[0] * 4);
        for (int i = 0; i < t->ne[1]; ++i) {
            ggml_backend_tensor_get(t, row.data(), i * t->nb[1], row.size());
            if (std::fwrite(row.data(), 1, row.size(), f) != row.size()) {
                std::fclose(f);
                throw std::runtime_error("short route capture");
            }
        }
        if (std::fclose(f)) throw std::runtime_error("route capture flush failed");
        return true;
    }
    return false;
}
