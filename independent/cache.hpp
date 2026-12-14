#pragma once
#include "qstream.h"
#include "expert-layout.hpp"
#include "rpcmem.h"
#include <array>
#include <cerrno>
#include <stdexcept>
#include <unistd.h>
#include <chrono>
#include <memory>
#include <vector>
#include <exception>
#include <omp.h>
#include <cstdio>

class PackedCache {
    struct Entry {
        uint8_t *ptr = nullptr;
        int id = -1, last = -1;
    };
    std::array<std::vector<Entry>, 40> banks;
    std::array<uint8_t *, 40> slabs{};
    int tick = 0, capacity;
    const bool panels = getenv("QSTREAM_VECTOR_WEIGHTS") != nullptr;
    size_t stride() const { return panels ? PANEL_EXPERT : EXPERT_BYTES; }
    const bool packed_file = getenv("QSTREAM_PACKED_DIR") != nullptr;
    std::vector<uint8_t> scratch;
    int readers = 1;
    const bool persistent = getenv("QSTREAM_STATIC_MAP") != nullptr;
    long hits = 0, misses = 0;
    double reads = 0, compute = 0;
    using Time = std::chrono::steady_clock;

  public:
    explicit PackedCache(int per_layer) : capacity(per_layer) {
        if (capacity < TOP || capacity > EXPERTS)
            throw std::runtime_error("cache size outside [8,256]");
        if (const char *r = getenv("QSTREAM_READERS"))
            readers = std::stoi(r);
        if (readers < 1 || readers > 4)
            throw std::runtime_error("reader count must be 1..4");
        if (panels && !packed_file)
            scratch.resize(size_t(readers) * EXPERT_BYTES);
        for (auto &b : banks)
            b.resize(capacity);
    }
    ~PackedCache() {
        for (size_t l = 0; l < banks.size(); ++l) {
            if (slabs[l]) {
                if (!fastrpc_munmap(3, rpcmem_to_fd(slabs[l]), slabs[l], size_t(capacity) * stride()))
                    rpcmem_free(slabs[l]);
            } else
                for (auto &e : banks[l])
                    if (e.ptr)
                        rpcmem_free(e.ptr);
        }
    }
    void report() const {
        fprintf(stderr, "expert_hits=%ld misses=%ld read_s=%.3f expert_rpc_s=%.3f\n", hits, misses, reads,
                compute);
    }
    int apply(remote_handle64 h, int layer, int fd, const int *ids, const float *prob, const float *x,
              float *y) {
        ++tick;
        auto &bank = banks.at(layer);
        if (persistent && !slabs[layer]) {
            size_t bytes = size_t(capacity) * stride();
            auto slab = (uint8_t *)rpcmem_alloc_def(bytes);
            if (!slab)
                throw std::runtime_error("could not allocate layer slab");
            int rc = fastrpc_mmap(3, rpcmem_to_fd(slab), slab, 0, bytes, FASTRPC_MAP_STATIC);
            if (rc) {
                rpcmem_free(slab);
                throw std::runtime_error("persistent layer mapping " + std::to_string(rc));
            }
            slabs[layer] = slab;
            for (int i = 0; i < capacity; ++i)
                bank[i].ptr = slab + size_t(i) * stride();
        }
        std::array<Entry *, TOP> resolved{};
        auto start = Time::now();
        for (int i = 0; i < TOP; ++i) {
            for (auto &e : bank)
                if (e.id == ids[i]) {
                    resolved[i] = &e;
                    e.last = tick;
                    ++hits;
                    break;
                }
        }
        std::array<int, TOP> missing{};
        int count = 0;
        for (int i = 0; i < TOP; ++i)
            if (!resolved[i]) {
                auto it = std::min_element(bank.begin(), bank.end(),
                                           [](auto &a, auto &b) { return a.last < b.last; });
                if (!it->ptr) {
                    it->ptr = (uint8_t *)rpcmem_alloc_def(stride());
                    if (!it->ptr)
                        throw std::runtime_error("compact expert cache allocation failed");
                }
                it->id = -1;
                missing[count++] = i;
                it->last = tick;
                resolved[i] = &*it;
                ++misses;
            }
        auto fill = [&](int n, int worker) {
            int i = missing[n];
            auto tmp = scratch.empty() ? nullptr : scratch.data() + size_t(worker) * EXPERT_BYTES;
            read_expert(fd, ids[i], resolved[i]->ptr, tmp, packed_file);
        };
        if (readers > 1 && count > 1) {
            std::array<std::exception_ptr, TOP> failures{};
#pragma omp parallel for num_threads(std::min(readers, count)) schedule(static)
            for (int n = 0; n < count; ++n) {
                try {
                    fill(n, omp_get_thread_num());
                } catch (...) {
                    failures[n] = std::current_exception();
                }
            }
            for (int n = 0; n < count; ++n)
                if (failures[n])
                    std::rethrow_exception(failures[n]);
        } else {
            for (int n = 0; n < count; ++n)
                fill(n, 0);
        }
        for (int n = 0; n < count; ++n)
            resolved[missing[n]]->id = ids[missing[n]];
        auto loaded = Time::now();
        int rc = qstream_packed(h, resolved[0]->ptr, stride(), resolved[1]->ptr, stride(), resolved[2]->ptr,
                                stride(), resolved[3]->ptr, stride(), resolved[4]->ptr, stride(),
                                resolved[5]->ptr, stride(), resolved[6]->ptr, stride(), resolved[7]->ptr,
                                stride(), prob, TOP, x, HIDDEN, y, HIDDEN);
        reads += std::chrono::duration<double>(loaded - start).count();
        compute += std::chrono::duration<double>(Time::now() - loaded).count();
        return rc;
    }
};
