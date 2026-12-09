#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "routed-policy.hpp"
#include "expert-dispatch.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

// An opt-in diagnostic for the two sidecars prepared by prepare_expert_probe.py.
// Dispatch width follows actual hits. Single-token scratch can be retained per expert.
class RoutedExpert {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    using Clock = std::chrono::steady_clock;
    static double elapsed(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
    }
    int layer, expert;
    std::string device;
    Backend backend{nullptr, ggml_backend_free};
    Context weights{nullptr, ggml_free};
    Buffer buffer{nullptr, ggml_backend_buffer_free};
    std::array<ggml_tensor *, 3> w;
    std::mutex lock;
    std::unique_ptr<ExpertDispatch> single;
    bool reuse_single = false;
    int captured = 0;
    static int id_at(const ggml_tensor *ids, int t, int k) {
        return *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) +
                                                  t * ids->nb[1] + k * ids->nb[0]);
    }
public:
    RoutedExpert(int il, const std::string &dir, const std::string &name)
        : layer(il), expert(q4_routing::expert_for(il)), device(name) {
        const char *reuse = std::getenv("Q4_ROUTED_REUSE");
        reuse_single = reuse && std::strcmp(reuse, "1") == 0;
        auto start = Clock::now();
        if (name != "CPU" && name != "HTP0") throw std::runtime_error("invalid routed backend");
        backend.reset(ggml_backend_init_by_name(name.c_str(), nullptr));
        if (!backend) throw std::runtime_error("missing routed backend " + name);
        if (name == "CPU") {
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
            auto threads = (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (!threads) throw std::runtime_error("missing CPU thread setter");
            threads(backend.get(), 4);
        }
        weights.reset(ggml_init({65536, nullptr, true}));
        GGML_ASSERT(weights);
        const bool q40 = q4_routing::weight_trial();
        const int width = q40 && il == 0 ? 320 : 512;
        for (int i = 0; i < 3; ++i) {
            bool down = i == 2;
            auto type = down ? (il == 0 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K) : GGML_TYPE_Q3_K;
            w[i] = ggml_new_tensor_2d(weights.get(), q40 ? GGML_TYPE_Q4_0 : type,
                                      down ? width : 2048, down ? 2048 : width);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(weights.get(), backend.get()));
        if (!buffer) throw std::runtime_error("cannot allocate resident expert");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int i = 0; i < 3; ++i) {
            std::string folder = q40 ? dir + (il == 0 ? "/Q4_0-ridge-320" : "/Q4_0-512") : dir;
            std::string path = folder + "/layer" + std::to_string(il) + ".q" + std::to_string(i);
            if (q4_routing::decode_ranked())
                path = dir + "/layer" + std::to_string(il) + ".expert" + std::to_string(expert) + ".q" + std::to_string(i);
            std::ifstream f(path, std::ios::binary);
            std::vector<char> bytes(ggml_nbytes(w[i]));
            if (!f.read(bytes.data(), bytes.size()) || f.peek() != EOF)
                throw std::runtime_error("invalid sidecar " + path);
            ggml_backend_tensor_set(w[i], bytes.data(), 0, bytes.size());
        }
        ggml_backend_synchronize(backend.get());
        if (q40) std::fprintf(stderr, "q4-weight: layer=%d expert=%d Q4_0 inner=%d\n", il, expert, width);
        std::fprintf(stderr, "q4-routed: layer=%d device=%s init_ms=%.3f\n", il, name.c_str(), elapsed(start));
    }
    static void mask(ggml_tensor *dst, int ith, int, void *opaque) {
        if (ith != 0) return;
        auto *self = static_cast<RoutedExpert *>(opaque);
        auto *out = static_cast<int32_t *>(dst->data);
        int hits = 0;
        for (int t = 0; t < dst->ne[1]; ++t) {
            for (int k = 0; k < dst->ne[0]; ++k) {
                int id = id_at(dst->src[0], t, k);
                *out++ = id;
                hits += id == self->expert;
            }
        }
        if (hits >= q4_routing::min_hits()) {
            auto *begin = static_cast<int32_t *>(dst->data);
            std::replace(begin, out, self->expert, -1);
        }
    }
    static void merge(ggml_tensor *dst, int ith, int, void *opaque) {
        if (ith != 0) return;
        static_cast<RoutedExpert *>(opaque)->execute(dst);
    }
private:
    void execute(ggml_tensor *dst) {
        std::lock_guard<std::mutex> hold(lock);
        auto start = Clock::now();
        const auto *ordinary = dst->src[0], *src = dst->src[1], *ids = dst->src[2], *masked = dst->src[3];
        GGML_ASSERT(ggml_is_contiguous(ordinary) && ggml_is_contiguous(dst));
        GGML_ASSERT(dst->data == ordinary->data);
        std::vector<int> slots;
        std::vector<float> inputs;
        int hits = 0;
        for (int t = 0; t < ids->ne[1]; ++t) {
            for (int k = 0; k < ids->ne[0]; ++k) {
                if (id_at(ids, t, k) != expert) continue;
                ++hits;
                if (id_at(masked, t, k) != -1) continue;
                slots.push_back(t * ids->ne[0] + k);
                auto *row = reinterpret_cast<const float *>(static_cast<const char *>(src->data) + t*src->nb[2]);
                inputs.insert(inputs.end(), row, row+2048);
            }
        }
        if (slots.empty()) {
            GGML_ASSERT(hits < q4_routing::min_hits());
            std::fprintf(stderr, "q4-routed: layer=%d expert=%d device=IQ hits=%d\n", layer, expert, hits);
            return;
        }
        if (q4_routing::weight_trial())
            std::fprintf(stderr, "q4-weight: layer=%d width=%lld replaced=%d\n", layer, (long long)ids->ne[1], hits);
        GGML_ASSERT(slots.size() == static_cast<size_t>(hits) && hits >= q4_routing::min_hits());
        const bool decode = ids->ne[1] == 1;
        if (decode && captured < 32) {
            if (const char *dir = std::getenv("Q4_ROUTED_CAPTURE_INPUTS")) {
                const auto path = std::string(dir) + "/layer" + std::to_string(layer) + ".f32";
                std::ofstream file(path, std::ios::binary | (captured ? std::ios::app : std::ios::trunc));
                file.write(reinterpret_cast<const char *>(inputs.data()), 2048*sizeof(float));
                file.close();
                if (file.fail())
                    throw std::runtime_error("cannot capture expert input " + path);
                ++captured;
            }
        }
        std::vector<float> output(inputs.size());
        if (decode && reuse_single) {
            GGML_ASSERT(hits == 1);
            if (!single) {
                single = std::make_unique<ExpertDispatch>(backend.get(), w, 1);
                std::fprintf(stderr, "q4-reuse: layer=%d expert=%d single graph allocated\n", layer, expert);
            }
            single->run(inputs.data(), output.data());
        } else {
            ExpertDispatch dispatch(backend.get(), w, hits);
            dispatch.run(inputs.data(), output.data());
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            auto *target = static_cast<float *>(dst->data) + slots[i]*2048;
            for (int j = 0; j < 2048; ++j)
                GGML_ASSERT(target[j] == 0 && std::isfinite(output[i*2048+j]));
            std::memcpy(target, output.data()+i*2048, 2048*sizeof(float));
        }
        std::fprintf(stderr, "q4-routed: layer=%d expert=%d device=%s hits=%zu merge_ms=%.3f\n",
                     layer, expert, device.c_str(), slots.size(), elapsed(start));
    }
};
