// The upstream ready check also observes pause, shutdown and graph generation.
// Check those every spin, amortizing the monotonic-clock read across 64 spins.
if (threadpool->q4_wait_ms >= 0) {
    if (!threadpool->q4_wait_ms) return ggml_graph_compute_thread_ready(state) && state->pending;
    const int64_t until = ggml_time_us() + 1000LL * threadpool->q4_wait_ms;
    do {
        for (unsigned i = 0; i < 64; ++i) {
            if (ggml_graph_compute_thread_ready(state)) return state->pending;
            ggml_thread_cpu_relax();
        }
    } while (ggml_time_us() < until);
    return false;
}
