#pragma once
#include "qstream.h"
#include "rpcmem.h"
#include <map>

// Permanent read-only DMA weights. Consecutive 32-output rows are arranged
// for HVX vrmpy so that a single activation word broadcasts to every row.
class DspDense {
    struct Matrix {
        uint8_t *data;
        size_t bytes;
        int fd;
    };
    std::map<const uint8_t *, Matrix> cache;
    remote_handle64 handle;
    Matrix &prepare(const Tensor &w) {
        auto it = cache.find(w.data);
        if (it != cache.end())
            return it->second;
        size_t bytes = size_t(w.rows / 32) * (w.cols / 32) * 640;
        auto ptr = static_cast<uint8_t *>(rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, bytes));
        if (!ptr)
            throw std::runtime_error("dense DSP weights allocation failed");
        int fd = rpcmem_to_fd(ptr);
        for (int tile = 0; tile < w.rows / 32; ++tile) {
            for (int block = 0; block < w.cols / 32; ++block) {
                alignas(128) uint8_t cell[640];
                for (int row = 0; row < 32; ++row) {
                    auto p = w.data + (32 * tile + row) * w.stride() + block * 18;
                    float scale = half_at(p);
                    memcpy(cell + 512 + 4 * row, &scale, 4);
                    for (int part = 0; part < 4; ++part)
                        memcpy(cell + 128 * part + 4 * row, p + 2 + 4 * part, 4);
                }
                memcpy(ptr + (size_t(tile) * (w.cols / 32) + block) * 640, cell, 640);
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (fastrpc_mmap(3, fd, ptr, 0, bytes, FASTRPC_MAP_FD)) {
            rpcmem_free(ptr);
            throw std::runtime_error("cannot map dense DSP weights");
        }
        return cache.emplace(w.data, Matrix{ptr, bytes, fd}).first->second;
    }

  public:
    explicit DspDense(remote_handle64 h) : handle(h) {}
    ~DspDense() {
        for (auto &entry : cache) {
            auto &m = entry.second;
            if (!fastrpc_munmap(3, m.fd, m.data, m.bytes))
                rpcmem_free(m.data);
        }
    }
    std::vector<Vec> apply(const Tensor &w, const std::vector<Vec> &rows) {
        auto &m = prepare(w);
        std::vector<uint8_t> input;
        Vec scales;
        std::vector<int> correction;
        for (const auto &r : rows) {
            Activation a(r);
            input.insert(input.end(), a.bytes.begin(), a.bytes.end());
            for (size_t b = 0; b < a.scales.size(); ++b)
                correction.push_back(8 * (a.sums[2 * b] + a.sums[2 * b + 1]));
            scales.insert(scales.end(), a.scales.begin(), a.scales.end());
        }
        auto sums = reinterpret_cast<const uint8_t *>(correction.data());
        input.insert(input.end(), sums, sums + correction.size() * sizeof(int));
        Vec out(rows.size() * w.rows);
        int rc = qstream_dense_q4(handle, m.fd, w.cols, w.rows, rows.size(), input.data(), input.size(),
                                  scales.data(), scales.size(), out.data(), out.size());
        if (rc)
            throw std::runtime_error("dense DSP error " + std::to_string(rc));
        std::vector<Vec> result;
        for (size_t i = 0; i < rows.size(); ++i)
            result.emplace_back(out.begin() + i * w.rows, out.begin() + (i + 1) * w.rows);
        return result;
    }
};
