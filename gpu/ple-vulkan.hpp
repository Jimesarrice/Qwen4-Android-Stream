#pragma once
#include "ggml.h"
#include <memory>

// The Qwen4 model owns this compute device, its immutable weights and scratch.
class PleVulkan {
public:
    static constexpr int max_tokens = 256;
    static std::shared_ptr<PleVulkan> create(const ggml_tensor *key, const ggml_tensor *value);
    ~PleVulkan();
    bool active() const;
    static void compute(ggml_tensor *out, int ith, int nth, void *state);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    PleVulkan();
};
