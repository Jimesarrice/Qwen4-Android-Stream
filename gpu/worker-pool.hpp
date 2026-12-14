#pragma once
#include <cstdlib>
#include <cstdio>

#include "worker-pool.h"

// Owned by one CPU backend, just like that backend's graph workspace.
// An externally supplied thread pool always takes precedence.
class Q4WorkerPool {
    ggml_threadpool_t pool = nullptr;
    int capacity = 0;
    int wait_ms = -1;
public:
    Q4WorkerPool() {
        const char *s = std::getenv("Q4_WORKER_WAIT_MS");
        if (s && *s) {
            char *end;
            const long n = std::strtol(s, &end, 10);
            if (!*end && n >= 0 && n <= 200) wait_ms = static_cast<int>(n);
        }
    }
    Q4WorkerPool(const Q4WorkerPool &) = delete;
    ~Q4WorkerPool() { if (pool) ggml_threadpool_free(pool); }

    void attach(ggml_cplan &plan) {
        if (wait_ms < 0 || plan.threadpool || plan.n_threads < 2) return;
        if (capacity < plan.n_threads) {
            if (pool) ggml_threadpool_free(pool);
            pool = q4_worker_pool_new(plan.n_threads, wait_ms);
            capacity = pool ? plan.n_threads : 0;
            if (pool) std::fprintf(stderr, "q4-worker-pool: threads=%d wait_ms=%d\n", capacity, wait_ms);
        }
        plan.threadpool = pool;
    }
};
