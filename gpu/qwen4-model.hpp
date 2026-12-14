#pragma once
#include "models/models.h"
#include "ple-vulkan.hpp"
#include <mutex>

// Keep immutable GPU weights across prompt and decode graphs, and drop them
// when the backing model is unloaded or replaced.
struct qwen4_android_model final : llama_model_qwen4exp {
    using llama_model_qwen4exp::llama_model_qwen4exp;
    mutable std::once_flag gpu_init;
    mutable std::shared_ptr<PleVulkan> ple_gpu;
#ifdef Q4_ROUTED_EXPERIMENT
    mutable std::once_flag routed_init[40];
    mutable std::shared_ptr<class RoutedExpert> routed[40];
    mutable std::once_flag routed_pool_init[40];
    mutable std::shared_ptr<class RoutedExpertPool> routed_pool[40];
#endif
};
