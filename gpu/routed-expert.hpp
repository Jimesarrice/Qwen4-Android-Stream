#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "routed-policy.hpp"
#include "expert-dispatch.hpp"
#include "async-expert.hpp"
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
    std::unique_ptr<AsyncExpert> async;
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
        const char *parallel = std::getenv("Q4_ROUTED_ASYNC");
        if (reuse_single && name == "HTP0" && parallel && !std::strcmp(parallel,"1"))
            async = std::make_unique<AsyncExpert>(backend.get(), w, lock);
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
            if (self->async && dst->ne[1]==1 && hits==1 && dst->src[1])
                self->async->submit(dst->data, dst->src[1]->data);
        }
    }
    static void merge(ggml_tensor *dst, int ith, int, void *opaque) {
        if (ith != 0) return;
        static_cast<RoutedExpert *>(opaque)->execute(dst);
    }
private:
    void execute(ggml_tensor *dst) {
        auto start = Clock::now();
        const auto *ordinary = dst->src[0], *src = dst->src[1], *ids = dst->src[2], *masked = dst->src[3];
        std::array<float,2048> early_output;
        const bool early = async && ids->ne[1]==1 && async->take(masked->data,src->data,early_output);
        std::lock_guard<std::mutex> hold(lock);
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
        if (early) {
            GGML_ASSERT(hits == 1);
            std::memcpy(output.data(),early_output.data(),sizeof(early_output));
            std::fprintf(stderr,"q4-async: layer=%d merged=1\n",layer);
        } else if (decode && reuse_single) {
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

// A decode-only pool of fixed Q4_0 expert slots. All selected experts are
// removed from the ordinary CPU MoE path in one mask operation, then their
// single-token work can overlap the remaining CPU experts.
class RoutedExpertPool {
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
    using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;
    using Clock = std::chrono::steady_clock;
    struct Entry {
        int expert = -1;
        Context weights{nullptr, ggml_free};
        Buffer buffer{nullptr, ggml_backend_buffer_free};
        std::array<ggml_tensor *, 3> w{};
        std::unique_ptr<ExpertDispatch> single;
        std::unique_ptr<AsyncExpert> async;
    };

    int layer;
    std::string device;
    Backend backend{nullptr, ggml_backend_free};
    std::mutex backend_lock;
    std::vector<std::unique_ptr<Entry>> entries;
    bool async_enabled = false;

    static int id_at(const ggml_tensor *ids, int t, int k) {
        return *reinterpret_cast<const int32_t *>(static_cast<const char *>(ids->data) +
                                                  t * ids->nb[1] + k * ids->nb[0]);
    }
    static double elapsed(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
    }
    static std::vector<int> read_experts(const std::string &path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open expert pool " + path);
        std::vector<int> result;
        int expert;
        while (f >> expert) {
            if (expert < 0 || expert >= 256)
                throw std::runtime_error("invalid expert in " + path);
            if (std::find(result.begin(), result.end(), expert) == result.end())
                result.push_back(expert);
        }
        if (result.empty())
            throw std::runtime_error("empty expert pool " + path);
        return result;
    }

    void run_sync(Entry &entry, const float *input, float *output) {
        std::lock_guard<std::mutex> guard(backend_lock);
        if (!entry.single)
            entry.single = std::make_unique<ExpertDispatch>(backend.get(), entry.w, 1);
        entry.single->run(input, output);
    }

public:
    RoutedExpertPool(int il, const std::string &dir, const std::string &name)
        : layer(il), device(name) {
        auto start = Clock::now();
        if (name != "CPU" && name != "HTP0")
            throw std::runtime_error("invalid routed pool backend");
        backend.reset(ggml_backend_init_by_name(name.c_str(), nullptr));
        if (!backend)
            throw std::runtime_error("missing routed pool backend " + name);
        if (name == "CPU") {
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
            auto threads = (ggml_backend_set_n_threads_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (!threads) throw std::runtime_error("missing CPU thread setter");
            threads(backend.get(), 4);
        }
        const std::string list = dir + "/layer" + std::to_string(il) + ".experts";
        for (int expert : read_experts(list)) {
            auto entry = std::make_unique<Entry>();
            entry->expert = expert;
            entry->weights = Context(ggml_init({65536, nullptr, true}), ggml_free);
            if (!entry->weights) throw std::runtime_error("expert pool context allocation failed");
            for (int i = 0; i < 3; ++i) {
                const bool down = i == 2;
                entry->w[i] = ggml_new_tensor_2d(entry->weights.get(), GGML_TYPE_Q4_0,
                                                down ? 512 : 2048, down ? 2048 : 512);
            }
            entry->buffer = Buffer(ggml_backend_alloc_ctx_tensors(entry->weights.get(), backend.get()),
                                   ggml_backend_buffer_free);
            if (!entry->buffer) throw std::runtime_error("expert pool buffer allocation failed");
            ggml_backend_buffer_set_usage(entry->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (int i = 0; i < 3; ++i) {
                const std::string path = dir + "/layer" + std::to_string(il) +
                                         ".expert" + std::to_string(expert) +
                                         ".q" + std::to_string(i);
                std::ifstream f(path, std::ios::binary);
                std::vector<char> bytes(ggml_nbytes(entry->w[i]));
                if (!f.read(bytes.data(), bytes.size()) || f.peek() != EOF)
                    throw std::runtime_error("invalid expert pool sidecar " + path);
                ggml_backend_tensor_set(entry->w[i], bytes.data(), 0, bytes.size());
            }
            entries.push_back(std::move(entry));
        }
        ggml_backend_synchronize(backend.get());
        const char *env = std::getenv("Q4_ROUTED_ASYNC");
        async_enabled = env && std::strcmp(env, "1") == 0 && name == "HTP0";
        if (async_enabled) {
            for (auto &entry : entries)
                entry->async = std::make_unique<AsyncExpert>(backend.get(), entry->w, backend_lock);
        }
        std::fprintf(stderr, "q4-pool: layer=%d device=%s experts=%zu init_ms=%.3f async=%d\n",
                     layer, device.c_str(), entries.size(), elapsed(start), int(async_enabled));
    }

    static void mask(ggml_tensor *dst, int ith, int, void *opaque) {
        if (ith != 0) return;
        auto *self = static_cast<RoutedExpertPool *>(opaque);
        auto *out = static_cast<int32_t *>(dst->data);
        std::vector<int> hits(self->entries.size(), 0);
        for (int t = 0; t < dst->ne[1]; ++t)
            for (int k = 0; k < dst->ne[0]; ++k) {
                const int id = id_at(dst->src[0], t, k);
                for (size_t i = 0; i < self->entries.size(); ++i)
                    hits[i] += id == self->entries[i]->expert;
            }
        for (int t = 0; t < dst->ne[1]; ++t) {
            for (int k = 0; k < dst->ne[0]; ++k) {
                const int id = id_at(dst->src[0], t, k);
                *out++ = id;
                for (size_t i = 0; i < self->entries.size(); ++i)
                    if (hits[i] >= q4_routing::min_hits() && id == self->entries[i]->expert) {
                        out[-1] = -1;
                        break;
                    }
            }
        }
        if (dst->ne[1] != 1 || !self->async_enabled || !dst->src[1]) return;
        for (size_t i = 0; i < self->entries.size(); ++i)
            if (hits[i] == 1)
                self->entries[i]->async->submit(dst->data, dst->src[1]->data);
    }

    static void merge(ggml_tensor *dst, int ith, int, void *opaque) {
        if (ith != 0) return;
        static_cast<RoutedExpertPool *>(opaque)->execute(dst);
    }

private:
    void execute(ggml_tensor *dst) {
        const auto *src = dst->src[1];
        const auto *ids = dst->src[2];
        const auto *masked = dst->src[3];
        GGML_ASSERT(ggml_is_contiguous(dst) && dst->data == dst->src[0]->data);
        const auto start = Clock::now();
        int total = 0, async_hits = 0;
        for (auto &entry : entries) {
            std::vector<int> slots;
            for (int t = 0; t < ids->ne[1]; ++t)
                for (int k = 0; k < ids->ne[0]; ++k)
                    if (id_at(ids, t, k) == entry->expert &&
                        *reinterpret_cast<const int32_t *>(static_cast<const char *>(masked->data) +
                                                            t * masked->nb[1] + k * masked->nb[0]) == -1)
                        slots.push_back(t * ids->ne[0] + k);
            if (slots.empty()) continue;
            ++total;
            const float *input = reinterpret_cast<const float *>(src->data);
            std::array<float, 2048> output{};
            if (async_enabled && slots.size() == 1 &&
                entry->async->take(masked->data, src->data, output)) {
                ++async_hits;
            } else {
                run_sync(*entry, input, output.data());
            }
            for (int slot : slots) {
                auto *target = static_cast<float *>(dst->data) + slot * 2048;
                for (int j = 0; j < 2048; ++j)
                    GGML_ASSERT(target[j] == 0 && std::isfinite(output[j]));
                std::memcpy(target, output.data(), sizeof(output));
            }
        }
        std::fprintf(stderr, "q4-pool: layer=%d experts=%d async=%d merge_ms=%.3f\n",
                     layer, total, async_hits, elapsed(start));
    }
};
