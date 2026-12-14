// Included inside enable_overlap_hook(). The CPU backend invokes this
// snapshot with the same source pointer as the blocking readiness hook.
auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
auto reg = ggml_backend_dev_backend_reg(cpu);
auto set_query = (void (*)(q4_ready_query))ggml_backend_reg_get_proc_address(reg, "q4_set_ready_query");
if (set_query) {
    set_query([](const ggml_tensor *w, const uint8_t *ids, int n, void *data) -> uint32_t {
        auto &s = *static_cast<ExpertStreamSource *>(data);
        const void *key = w;
        auto it = std::lower_bound(s.texp_.begin(), s.texp_.end(), key,
                [](const std::pair<const void *, uint32_t> &a, const void *k) { return a.first < k; });
        if (it == s.texp_.end() || it->first != key ||
            int(it->second >> 8) != s.cur_il_.load(std::memory_order_relaxed)) return 0;
        size_t base = (it->second & 255u) * size_t(s.n_expert_);
        uint32_t gen = s.async_gen_.load(std::memory_order_relaxed), mask = 0;
        for (int i = 0; i < n; ++i) {
            if (ids[i] < s.n_expert_ && s.ready_[base + ids[i]].gen.load(std::memory_order_acquire) == gen)
                mask |= 1u << i;
        }
        return mask;
    });
}
