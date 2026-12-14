// One head belongs to one worker. Keep a state row hot through every position
// of a short verification block, preserving ggml's per-row arithmetic order.
static const bool use_rows = [] {
    const char *value = std::getenv("Q4_GDN_ROWS");
    return value && std::strcmp(value, "1") == 0;
}();
if (use_rows && !kda && S_v == 128 && n_seqs == 1 && n_tokens <= 8) {
    static std::once_flag single, multi;
    std::call_once(n_tokens == 1 ? single : multi, [=] {
        std::fprintf(stderr, "q4-gdn-rows: positions=%lld snapshots=%lld\n",
                     (long long) n_tokens, (long long) K);
    });
    struct Position {
        const float *q, *k, *v;
        float decay, beta;
    };
    Position positions[8];
    for (int t = 0; t < n_tokens; ++t) {
        positions[t] = {
            (const float *)((const char *)src_q->data + iq1 * nbq1 + t * nbq2),
            (const float *)((const char *)src_k->data + ik1 * nbk1 + t * nbk2),
            (const float *)((const char *)src_v->data + iv1 * nbv1 + t * nbv2),
            expf(*(const float *)((const char *)src_g->data + iv1 * nbg1 + t * nbg2)),
            *(const float *)((const char *)src_beta->data + iv1 * nbb1 + t * nbb2),
        };
    }
    for (int j = 0; j < S_v; ++j) {
        const int64_t offset = (iv1 * S_v + j) * S_v;
        float *row = state_out_base + offset;
        std::memcpy(row, state_in_base + offset, S_v * sizeof(float));
        for (int t = 0; t < n_tokens; ++t) {
            const auto &p = positions[t];
            ggml_vec_scale_f32(S_v, row, p.decay);
            float sum;
            ggml_vec_dot_f32(S_v, &sum, 0, row, 0, p.k, 0, 1);
            ggml_vec_mad_f32(S_v, row, p.k, (p.v[j] - sum) * p.beta);
            ggml_vec_dot_f32(S_v, &sum, 0, row, 0, p.q, 0, 1);
            attn_out_base[(t * H + iv1) * S_v + j] = sum * scale;
            const int64_t slot = n_tokens - 1 - t;
            if (slot > 0 && slot < K) {
                std::memcpy(row + slot * state_size_per_snap, row, S_v * sizeof(float));
            }
        }
    }
    continue;
}
