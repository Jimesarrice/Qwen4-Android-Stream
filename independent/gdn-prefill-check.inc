// Self-check for fused DSP HMX+HVX Chunked WY GDN prefill kernel against exact CPU reference.
void check_gdn_prefill(const std::vector<int> &ids) {
    check(ids.size() >= 1024 && hmx_dense, "check_gdn_prefill requires >= 1024 prompt ids and --hmx-dense");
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
    auto vec_rel = [](const Vec &ref, const Vec &got) {
        double d2 = 0, r2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double e = double(ref[i]) - got[i];
            d2 += e * e;
            r2 += double(ref[i]) * ref[i];
        }
        return std::sqrt(d2 / std::max(r2, 1e-30));
    };
    auto make_x = [&](int offset, int m) {
        BatchRows hidden(m, Vec(4 * HIDDEN));
        for (int i = 0; i < m; ++i) {
            Vec v = t("token_embd.weight").row(ids[offset + i]);
            for (int j = 0; j < 4; ++j)
                std::copy(v.begin(), v.end(), hidden[i].begin() + j * HIDDEN);
        }
        BatchRows inject;
        return hmx_dense->hc_mix(0, false, hidden, inject);
    };

    const string p = "blk.0.";
    for (int m : {33, 64, 69, 127, 128, 1024}) {
        auto x = make_x(0, m);
        State st_ref, st_dsp;
        Batch b{0, std::vector<Frame>(m), std::vector<int>(m, -1)};
        const auto t_ref = Clock::now();
        auto qkv_ref = project_rows(t(p + "attn_qkv.weight"), x);
        auto z_ref = project_rows(t(p + "attn_gate.weight"), x);
        auto a_ref = project_rows(t(p + "ssm_alpha.weight"), x);
        auto b_ref = project_rows(t(p + "ssm_beta.weight"), x);
        states[0] = std::move(st_ref);
        auto out_ref = linear_block(p, 0, x, qkv_ref, z_ref, b, false, std::move(a_ref), std::move(b_ref));
        st_ref = std::move(states[0]);
        const double ref_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ref).count();

        const auto t_dsp = Clock::now();
        auto out_dsp = hmx_dense->gdn_prefill(0, 0, x, st_dsp.conv, st_dsp.delta);
        const double dsp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dsp).count();

        double r_out = rel_err(out_ref, out_dsp);
        double r_conv = vec_rel(st_ref.conv, st_dsp.conv);
        double r_delta = vec_rel(st_ref.delta, st_dsp.delta);
        fprintf(stderr, "check gdn_prefill rows=%d ref_ms=%.3f dsp_ms=%.3f rel_out=%.6f rel_conv=%.6f rel_delta=%.6f\n",
                m, ref_ms, dsp_ms, r_out, r_conv, r_delta);
        if (!(r_out < 0.03 && r_conv < 0.02 && r_delta < 0.03)) {
            hmx_dense->report("fail");
            fprintf(stderr, "diag raw=%lld/%lld/%lld/%lld/%lld/%lld first_out=%.6f first_delta=%.6f\n",
                    (long long)hmx_dense->gdn_pf_us[0], (long long)hmx_dense->gdn_pf_us[1],
                    (long long)hmx_dense->gdn_pf_us[2], (long long)hmx_dense->gdn_pf_us[3],
                    (long long)hmx_dense->gdn_pf_us[4], (long long)hmx_dense->gdn_pf_us[5],
                    out_dsp[0][0], st_dsp.delta[0]);
        }
        check(r_out < 0.03 && r_conv < 0.02 && r_delta < 0.03, "GDN prefill HMX mismatch");
    }

    // Two-chunk continuity check: 0..512 then 512..1024
    for (int split : {512, 451}) {
    State st_ref2, st_dsp2;
    for (int c = 0; c < 2; ++c) {
        const int off = c * split;
        const int m = c ? 1024 - split : split;
        auto x = make_x(off, m);
        Batch b{off, std::vector<Frame>(m), std::vector<int>(m, -1)};
        auto qkv_ref = project_rows(t(p + "attn_qkv.weight"), x);
        auto z_ref = project_rows(t(p + "attn_gate.weight"), x);
        auto a_ref = project_rows(t(p + "ssm_alpha.weight"), x);
        auto b_ref = project_rows(t(p + "ssm_beta.weight"), x);
        states[0] = std::move(st_ref2);
        auto out_ref = linear_block(p, 0, x, qkv_ref, z_ref, b, false, std::move(a_ref), std::move(b_ref));
        st_ref2 = std::move(states[0]);

        auto out_dsp = hmx_dense->gdn_prefill(0, off, x, st_dsp2.conv, st_dsp2.delta);
        double r_out = rel_err(out_ref, out_dsp);
        double r_conv = vec_rel(st_ref2.conv, st_dsp2.conv);
        double r_delta = vec_rel(st_ref2.delta, st_dsp2.delta);
        fprintf(stderr, "check gdn_prefill_cont rows=%d chunk=%d rel_out=%.6f rel_conv=%.6f rel_delta=%.6f\n",
                m, c, r_out, r_conv, r_delta);
        check(r_out < 0.03 && r_conv < 0.02 && r_delta < 0.03, "GDN prefill continuity mismatch");
    }
    }
    hmx_dense->report("check");
    fprintf(stderr, "check_gdn_prefill PASS\n");
}
