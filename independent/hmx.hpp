#pragma once
#include "qstream.h"
#include "rpcmem.h"
#include <map>
#include <vector>
#include <cstdio>
#include <chrono>

class HmxProjection {
    struct Panel {
        unsigned char *data;
        bool mapped;
        size_t bytes;
    };
    std::map<const void *, Panel> weights;
    remote_handle64 handle;
    __fp16 *input = nullptr, *output = nullptr;
    int input_capacity = 0, output_capacity = 0;
    static void reserve(__fp16 *&ptr, int &capacity, int bytes) {
        if (capacity >= bytes)
            return;
        auto next = (__fp16 *)rpcmem_alloc_def(bytes);
        if (!next)
            throw std::bad_alloc();
        if (ptr)
            rpcmem_free(ptr);
        ptr = next;
        capacity = bytes;
    }
    long calls = 0;
    size_t mapped_bytes = 0;
    double seconds = 0;

  public:
    explicit HmxProjection(remote_handle64 h) : handle(h) {}
    ~HmxProjection() {
        for (auto &w : weights) {
            auto &p = w.second;
            if (!p.mapped || !fastrpc_munmap(3, rpcmem_to_fd(p.data), p.data, p.bytes))
                rpcmem_free(p.data);
        }
        if (input)
            rpcmem_free(input);
        if (output)
            rpcmem_free(output);
        fprintf(stderr, "hmx_projections=%ld hmx_rpc_s=%.3f\n", calls, seconds);
    }
    std::vector<Vec> run(const Tensor &w, const std::vector<Vec> &x) {
        // Keep the routed Q2 matrices compressed. For large dense Q4
        // matrices split the persistent mapping into <=8 MiB buffers so the
        // RPC transport can submit individual mappings without a large copy.
        constexpr size_t max_bytes = 8 * 1024 * 1024;
        int group = int(max_bytes / (2 * w.cols)) / 64 * 64;
        if (group >= 64 && w.rows > group) {
            std::vector<Vec> all(x.size(), Vec(w.rows));
            for (int r = 0; r < w.rows; r += group) {
                int count = std::min(group, w.rows - r);
                Tensor sub{w.cols, count, w.kind, w.data + w.stride() * r};
                auto y = run(sub, x);
                for (size_t row = 0; row < x.size(); ++row)
                    std::copy(y[row].begin(), y[row].end(), all[row].begin() + r);
            }
            return all;
        }
        int k = w.cols, n = w.rows, rows = x.size();
        if (w.kind != 2 || k % 64 || n % 64 || rows > 32 || rows < 1)
            throw std::runtime_error("unsupported HMX projection");
        auto it = weights.find(w.data);
        if (it == weights.end()) {
            auto mem = (unsigned char *)rpcmem_alloc_def(k * n * 2);
            if (!mem)
                throw std::runtime_error("HMX weight allocation failed");
            auto half = (__fp16 *)mem;
#pragma omp parallel for schedule(static)
            for (int tile = 0; tile < n / 32; ++tile) {
                for (int row = 0; row < 32; ++row) {
                    Vec values = w.row(tile * 32 + row);
                    for (int j = 0; j < k; ++j)
                        half[(size_t(tile) * k + j / 2 * 2) * 32 + 2 * row + j % 2] = values[j];
                }
            }
            size_t bytes = size_t(k) * n * 2;
            // Leave DSP virtual address space for the layer-major expert cache.
            bool mapped = mapped_bytes + bytes <= 64 * 1024 * 1024 &&
                          fastrpc_mmap(3, rpcmem_to_fd(mem), mem, 0, bytes, FASTRPC_MAP_STATIC) == 0;
            if (mapped)
                mapped_bytes += bytes;
            it = weights.emplace(w.data, Panel{mem, mapped, bytes}).first;
        }
        reserve(input, input_capacity, 32 * k * 2);
        reserve(output, output_capacity, rows * n * 2);
        auto in = input, out = output;
        memset(in, 0, 32 * k * 2);
        for (int r = 0; r < rows; ++r)
            for (int j = 0; j < k; ++j) {
                size_t at = (j / 32) * 1024 + (r / 2) * 64 + (j % 32) * 2 + (r % 2);
                in[at] = x[r][j];
            }
        auto begin = std::chrono::steady_clock::now();
        int rc = qstream_hmx(handle, it->second.data, k * n * 2, (unsigned char *)in, 32 * k * 2, k, n, rows,
                             (unsigned char *)out, rows * n * 2);
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        ++calls;
        std::vector<Vec> result(rows, Vec(n));
        if (!rc)
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < n; ++j)
                    result[r][j] = out[r * n + j];
        if (rc)
            throw std::runtime_error("HMX projection error " + std::to_string(rc));
        return result;
    }
};
inline HmxProjection *hmx_projection = nullptr;
