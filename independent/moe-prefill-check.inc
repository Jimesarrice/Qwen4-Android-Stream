// Self-check for pipelined 1,024-row HMX+HVX MoE prefill kernel against 100% HVX & legacy fd_block.
void check_moe_prefill(const std::vector<int> &ids) {
    check(ids.size() >= 1024 && block && block->uses_moe_prefill(),
          "check_moe_prefill requires >= 1024 prompt ids and --moe-prefill");
    auto rel_err = [](const BatchRows &ref, const BatchRows &got) {
        double d2 = 0, r2 = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            for (size_t j = 0; j < ref[i].size(); ++j) {
                double e = double(ref[i][j]) - got[i][j];
                d2 += e * e;
                r2 += double(ref[i][j]) * ref[i][j];
            }
        return std::sqrt(d2 / std::max(r2, 1e-30));
    };

    for (int m : {128, 1024}) {
        BatchRows hidden(m, Vec(4 * HIDDEN));
        for (int i = 0; i < m; ++i) {
            Vec v = t("token_embd.weight").row(ids[i]);
            for (int j = 0; j < 4; ++j)
                std::copy(v.begin(), v.end(), hidden[i].begin() + j * HIDDEN);
        }
        BatchRows inject;
        auto routed = hmx_dense ? hmx_dense->hc_mix(0, true, hidden, inject) : mixes("blk.0.hc_ffn", hidden, inject);
        auto route_scores = hmx_dense ? hmx_dense->project_router(0, routed)
                                      : route_projection(t("blk.0.ffn_gate_inp.weight"), routed);
        std::vector<Route> routes;
        routes.reserve(m);
        for (const Vec &scores : route_scores) {
            std::array<int, EXPERTS> eids;
            std::iota(eids.begin(), eids.end(), 0);
            std::partial_sort(eids.begin(), eids.begin() + TOP, eids.end(),
                              [&](int a, int b) { return scores[a] > scores[b]; });
            Route r;
            float sum = 0;
            for (int j = 0; j < TOP; ++j) {
                r.ids[j] = eids[j];
                sum += r.probability[j] = std::exp(scores[eids[j]] - scores[eids[0]]);
            }
            for (auto &v : r.probability)
                v /= sum;
            routes.push_back(r);
        }

        const auto t_ref = Clock::now();
        BatchRows ref_hvx = block->forward_moe_prefill(handle, 0, files[0], files[1], false, routed, routes, 1025);
        const double ref_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ref).count();

        const auto t_hmx = Clock::now();
        BatchRows got = block->forward_moe_prefill(handle, 0, files[0], files[1], false, routed, routes);
        const double tot_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_hmx).count();

        double r_hvx = rel_err(ref_hvx, got);
        double r_blk = -1.0;
        if (m == 128) {
            BatchRows ref_blk = block->forward(handle, 0, files[0], routed, routes, true, nullptr, nullptr);
            r_blk = rel_err(ref_blk, got);
        }
        fprintf(stderr, "check moe_prefill rows=%d ref_ms=%.3f hmx_mix_ms=%.3f rel_vs_hvx=%.6f rel_vs_blk=%.6f\n",
                m, ref_ms, tot_ms, r_hvx, r_blk);
        block->report("check");
        check(r_hvx < 0.03 && (r_blk < 0 || r_blk < 0.03), "MoE prefill HMX mismatch");
        if (hmx_dense) {
            auto shared = projections(routed);
            auto gates = shared(t("blk.0.ffn_gate_shexp.weight"));
            auto ups = shared(t("blk.0.ffn_up_shexp.weight"));
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < WIDTH; ++j)
                    gates[i][j] = silu(gates[i][j]) * ups[i][j];
            auto srows = projections(gates)(t("blk.0.ffn_down_shexp.weight"));
            Vec sg = vector("blk.0.ffn_gate_inp_shexp.weight");
            BatchRows ref_fused = ref_hvx;
            for (int i = 0; i < m; ++i) {
                float w = sigmoid(std::inner_product(sg.begin(), sg.end(), routed[i].begin(), 0.f));
                for (int j = 0; j < HIDDEN; ++j)
                    ref_fused[i][j] += w * srows[i][j];
            }
            const auto t_f = Clock::now();
            BatchRows got_fused = block->forward_moe_prefill(
                handle, 0, files[0], files[1], false, routed, routes, -1,
                hmx_dense->shexp_arena(), hmx_dense->shexp_offset(0),
                hmx_dense->sgate_arena(), hmx_dense->sgate_offset(0));
            const double fused_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_f).count();
            const double r_fused = rel_err(ref_fused, got_fused);
            fprintf(stderr, "check moe_prefill_shexp rows=%d fused_ms=%.3f rel_vs_fused=%.6f\n", m, fused_ms, r_fused);
            check(r_fused < 0.03, "MoE prefill fused shared expert mismatch");
        }
    }
    if (getenv("QSTREAM_MOE_COLD_AHEAD")) {
        // Force all resident and staged slots to be used. Layer 2 and 4
        // share a bank, so a stale mapping is observable after the wrap.
        BatchRows input(128);
        std::vector<Route> routes(128);
        for (int i = 0; i < 128; ++i) {
            input[i] = t("token_embd.weight").row(ids[i]);
            for (int j = 0; j < TOP; ++j) {
                routes[i].ids[j] = i < 32 ? i * TOP + j : 192 + (i * TOP + j) % 64;
                routes[i].probability[j] = 1.f / TOP;
            }
        }
        block->prime_moe_layer(2, files[2]);
        std::array<BatchRows, 3> warm;
        for (int l = 2; l <= 4; ++l)
            warm[l - 2] = block->forward_moe_prefill(handle, l, files[l], files[l+1], false, input, routes);
        block->drain_moe_prefill();
        for (int l = 2; l <= 4; ++l) {
            auto ref = block->forward_moe_prefill(handle, l, files[l], files[l+1], false, input, routes, 1025);
            const double err = rel_err(ref, warm[l - 2]);
            fprintf(stderr, "check moe_cold layer=%d rel=%.7f\n", l, err);
            check(err < 0.03, "cold prefetch mismatch");
            auto again = block->forward_moe_prefill(handle, l, files[l], files[l+1], false, input, routes);
            check(again == warm[l - 2], "cold prefetch changed HMX output");
        }
        block->drain_moe_prefill();
        block->report("cold_check");
        if (memory_policy.cap > MemoryPolicy::floor_slots) {
            const int smaller = memory_policy.cap - 16;
            block->shrink_idle(handle, smaller);
            block->prime_moe_layer(2, files[2]);
            auto again = block->forward_moe_prefill(handle, 2, files[2], files[3], false, input, routes);
            check(again == warm[0], "resized staging changed HMX output");
            fprintf(stderr, "check moe_resize slots=%d->%d all_experts=256 exact=1\n",
                    memory_policy.cap, smaller);
        }
    }
    fprintf(stderr, "check_moe_prefill PASS\n");
}
