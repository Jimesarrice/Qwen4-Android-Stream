#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <array>
#include <memory>

// Weights and backend belong to the expert and outlive every dispatch.
class ExpertDispatch {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx{ggml_init({65536, nullptr, true}), ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> scratch{nullptr, ggml_backend_buffer_free};
    ggml_backend_t backend;
    ggml_tensor *input, *output;
    ggml_cgraph *graph;
public:
    ExpertDispatch(ggml_backend_t backend, const std::array<ggml_tensor *, 3> &weights, int rows)
        : backend(backend) {
        GGML_ASSERT(ctx && rows > 0);
        input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2048, rows);
        auto *gate = ggml_mul_mat(ctx.get(), weights[0], input);
        auto *up = ggml_mul_mat(ctx.get(), weights[1], input);
        auto *act = ggml_swiglu_split(ctx.get(), gate, up);
        output = ggml_mul_mat(ctx.get(), weights[2], act);
        graph = ggml_new_graph_custom(ctx.get(), 32, false);
        ggml_build_forward_expand(graph, output);
        scratch.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        GGML_ASSERT(scratch);
        for (auto *op : {gate, up, act, output}) GGML_ASSERT(ggml_backend_supports_op(backend, op));
    }
    void run(const float *src, float *dst) {
        ggml_backend_tensor_set(input, src, 0, ggml_nbytes(input));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(output, dst, 0, ggml_nbytes(output));
    }
};
