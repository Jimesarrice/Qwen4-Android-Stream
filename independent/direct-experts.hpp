#pragma once
#include "shape.h"
#include <array>
#include <algorithm>
#include <new>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

// Optional packed-shard reader. Keep DMA buffers out of the filesystem's
// page-pinning path. Each demand worker owns its scratch and counters until join.
class DirectExperts {
    using Clock = std::chrono::steady_clock;
    struct alignas(64) Worker {
        void *scratch = nullptr;
        int cache_layer = -1, cache_first = -1, cache_count = 0;
        size_t ok = 0, fallback = 0, errors = 0;
        double read_s = 0, copy_s = 0;
        ~Worker() { std::free(scratch); }
    };
    std::array<Worker,9> workers{};
    std::array<int,40> shards;
    static int fetch(int fd, int id, void *out) {
        ssize_t n;
        do { n = pread(fd, out, PANEL_EXPERT, off_t(id) * PANEL_EXPERT); }
        while (n < 0 && errno == EINTR);
        return n == PANEL_EXPERT ? 0 : n < 0 ? errno : EIO;
    }
    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now()-start).count();
    }
  public:
    DirectExperts() { shards.fill(-1); }
    DirectExperts(const DirectExperts &) = delete;
    ~DirectExperts() { for (int fd : shards) if (fd >= 0) close(fd); }
    void open_shards(const std::string &dir, int count) {
        static_assert(PANEL_EXPERT % 4096 == 0, "unaligned panel");
        auto start = Clock::now();
        if (count < 1 || count > int(workers.size())) throw std::invalid_argument("bad direct worker count");
        const size_t alignment = std::max(4096, getpagesize());
        const int ahead = std::clamp(getenv("QSTREAM_EXPERT_READ_AHEAD") ?
                                     std::atoi(getenv("QSTREAM_EXPERT_READ_AHEAD")) : 1, 1, 8);
        const size_t scratch_bytes = size_t(PANEL_EXPERT) * size_t(ahead);
        for (int w=0; w<count; ++w)
            if (posix_memalign(&workers[w].scratch, alignment, scratch_bytes)) throw std::bad_alloc();
        int error = 0, ready = 0;
        for (int l=0; l<int(shards.size()); ++l) {
            char name[40];
            snprintf(name, sizeof name, "/layer_%03d.qsp", l);
            int fd = open((dir+name).c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (fd < 0) { error = errno; break; }
            shards[l] = fd;
            if (l == 0 && (error = fetch(fd, 0, workers[0].scratch))) break;
            ++ready;
        }
        if (error) {
            for (int &fd : shards) if (fd >= 0) { close(fd); fd = -1; }
            ready = 0;
        }
        fprintf(stderr, "direct_probe layers=%d error=%d alignment=%zu bytes=%d read_ahead=%d init_s=%.6f\n",
                ready, error, alignment, PANEL_EXPERT, ahead, elapsed(start));
    }
    bool read(int layer, int id, int worker, uint8_t *destination) {
        auto &w = workers[worker];
        if (shards[layer] < 0) { ++w.fallback; return false; }
        const int ahead = std::clamp(getenv("QSTREAM_EXPERT_READ_AHEAD") ?
                                     std::atoi(getenv("QSTREAM_EXPERT_READ_AHEAD")) : 1, 1, 8);
        const uint8_t *src = nullptr;
        if (ahead > 1 && w.cache_layer == layer && id >= w.cache_first &&
            id < w.cache_first + w.cache_count) {
            src = static_cast<const uint8_t *>(w.scratch) + size_t(id - w.cache_first) * PANEL_EXPERT;
        } else {
            auto start = Clock::now();
            const int count = std::min(ahead, EXPERTS - id);
            ssize_t n;
            do { n = pread(shards[layer], w.scratch, size_t(count) * PANEL_EXPERT,
                           off_t(id) * PANEL_EXPERT); }
            while (n < 0 && errno == EINTR);
            const int error = n == ssize_t(size_t(count) * PANEL_EXPERT) ? 0 : n < 0 ? errno : EIO;
            w.read_s += elapsed(start);
            if (error) {
                w.cache_layer = -1; w.cache_count = 0;
                if (!w.errors++) fprintf(stderr,"direct_read_error worker=%d layer=%d error=%d\n",worker,layer,error);
                ++w.fallback;
                return false;
            }
            w.cache_layer = layer; w.cache_first = id; w.cache_count = count;
            src = static_cast<const uint8_t *>(w.scratch);
        }
        auto start = Clock::now();
        memcpy(destination, src, PANEL_EXPERT);
        w.copy_s += elapsed(start);
        ++w.ok;
        return true;
    }
    void report(const char *phase) const {
        size_t ok=0, fallback=0, errors=0;
        double read_s=0, copy_s=0;
        for (const auto &w : workers) {
            ok+=w.ok; fallback+=w.fallback; errors+=w.errors;
            read_s+=w.read_s; copy_s+=w.copy_s;
        }
        fprintf(stderr,"%s direct_io ok=%zu fallback=%zu errors=%zu read_s=%.6f copy_s=%.6f\n",
                phase, ok, fallback, errors, read_s, copy_s);
    }
};
