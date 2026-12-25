// Self-check for HmxDense kernels across rows = {6, 128, 512} against CPU & FP32 references.
void check_hmx_dense(const std::vector<int> &ids) {
    check(ids.size() >= 512 && hmx_dense, "check_hmx_dense requires >= 512 prompt ids and QSTREAM_HMX_DENSE=1");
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
    auto fp_sample_err = [](const Tensor &w, const BatchRows &x, const BatchRows &out, int col_off = 0) {
        double d2 = 0, r2 = 0;
        const int m = int(x.size());
        for (int i = 0; i < 256; ++i) {
            int r = (i * 71 + i / 9) % m;
            int c = (i * 947 + i / 5) % w.rows;
            Vec wr = w.row(c);
            double exp_v = std::inner_product(wr.begin(), wr.end(), x[r].begin(), 0.0);
            double err = exp_v - out[r][col_off + c];
            d2 += err * err;
            r2 += exp_v * exp_v;
        }
        return std::sqrt(d2 / std::max(r2, 1e-30));
    };

    if (q4_hc && t("blk.0.hc_attn_down.weight").kind == 2) {
        for (int n = 2; n <= 8; ++n) {
            BatchRows sample(n, Vec(4 * HIDDEN));
            for (int r = 0; r < n; ++r)
                for (int s = 0; s < 4; ++s) {
                    Vec v = t("token_embd.weight").row(ids[(r * 37 + s * 11) % 512]);
                    std::copy(v.begin(), v.end(), sample[r].begin() + s * HIDDEN);
                }
            for (const char *prefix : {"blk.0.hc_attn", "blk.1.hc_ffn", "blk.39.hc_ffn"}) {
                BatchRows ref_inj, got_inj;
                auto ref = mixes(prefix, sample, ref_inj, true);
                auto before = q4_mixes;
                auto got = mixes(prefix, sample, got_inj);
                check(q4_mixes == before + 1 && ref == got && ref_inj == got_inj, "Q4 HC I8MM parity");
            }
            fprintf(stderr, "check hc_q4_i8mm rows=%d exact=1\n", n);
        }
    }
    const std::vector<int> check_rows = getenv("QSTREAM_HVX_NARROW")
        ? std::vector<int>{1, 2, 4, 6, 128, 512} : std::vector<int>{6, 128, 512};
    for (int m : check_rows) {
        BatchRows hidden(m, Vec(4 * HIDDEN));
        for (int i = 0; i < m; ++i) {
            Vec v = t("token_embd.weight").row(ids[i]);
            for (int j = 0; j < 4; ++j) std::copy(v.begin(), v.end(), hidden[i].begin() + j * HIDDEN);
        }

        // 1. HC mix (blk.0.hc_attn)
        {
            BatchRows inj_cpu, inj_hmx, y_cpu, y_hmx;
            auto t0 = Clock::now();
            y_cpu = mixes("blk.0.hc_attn", hidden, inj_cpu);
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            y_hmx = hmx_dense->hc_mix(0, false, hidden, inj_hmx);
            double hmx_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            double r_out = rel_err(y_cpu, y_hmx), r_inj = rel_err(inj_cpu, inj_hmx);
            fprintf(stderr, "check hc_attn rows=%d cpu_ms=%.3f hmx_ms=%.3f rel_out=%.6f rel_inj=%.6f "
                    "out0=%.4f/%.4f inj0=%.4f/%.4f\n",
                    m, cpu_ms, hmx_ms, r_out, r_inj, y_cpu[0][0], y_hmx[0][0], inj_cpu[0][0], inj_hmx[0][0]);
            check(r_out < 0.03 && r_inj < 0.03, "HC mix HMX mismatch");
        }

        BatchRows inj;
        BatchRows x = hmx_dense->hc_mix(0, false, hidden, inj);

        // 2. GDN qkv + gate (blk.0)
        {
            BatchRows q_cpu, z_cpu, q_hmx, z_hmx;
            const auto &wq = t("blk.0.attn_qkv.weight"), &wg = t("blk.0.attn_gate.weight");
            auto t0 = Clock::now();
            if (m <= 8) {
                CandidateBlockInput in(x, uses_pairs(wq) && uses_pairs(wg));
                q_cpu = in.project(wq);
                z_cpu = in.project(wg);
            } else {
                LayerInput in(x, uses_pairs(wq) && uses_pairs(wg));
                q_cpu = in.project(wq);
                z_cpu = in.project(wg);
            }
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            hmx_dense->project_gdn_qkv_gate(0, x, q_hmx, z_hmx);
            double hmx_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            double rq = fp_sample_err(wq, x, q_hmx), rz = fp_sample_err(wg, x, z_hmx);
            fprintf(stderr, "check gdn_qkv_gate rows=%d cpu_ms=%.3f hmx_ms=%.3f fp_q=%.6f fp_z=%.6f\n",
                    m, cpu_ms, hmx_ms, rq, rz);
            check(rq < 0.008 && rz < 0.008, "GDN qkv_gate HMX mismatch");
            if (hmx_dense->use_narrow(m)) {
                const double cq = rel_err(q_cpu, q_hmx), cz = rel_err(z_cpu, z_hmx);
                fprintf(stderr, "check hvx_narrow rows=%d cpu_rel_q=%.8f cpu_rel_z=%.8f\n", m, cq, cz);
                check(cq < 5e-5 && cz < 5e-5, "GDN HVX narrow CPU mismatch");
            }
        }

        // 3. GDN ssm_out (blk.0, 4096->2048)
        {
            BatchRows in4096(m, Vec(4096));
            for (int i = 0; i < m; ++i) {
                std::copy_n(x[i].begin(), 2048, in4096[i].begin());
                std::copy_n(x[i].begin(), 2048, in4096[i].begin() + 2048);
            }
            const auto &wo = t("blk.0.ssm_out.weight");
            auto t0 = Clock::now();
            BatchRows y_cpu = projections(in4096)(wo);
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            BatchRows y_hmx = hmx_dense->project_gdn_out(0, in4096);
            double hmx_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            double fp = fp_sample_err(wo, in4096, y_hmx), r = rel_err(y_cpu, y_hmx);
            fprintf(stderr, "check gdn_out rows=%d cpu_ms=%.3f hmx_ms=%.3f rel=%.6f fp_rel=%.6f\n",
                    m, cpu_ms, hmx_ms, r, fp);
            check(hmx_dense->use_narrow(m) ? r < 5e-5 : fp < 0.008, "GDN ssm_out projection mismatch");
        }

        // 4. GQA q+k+v+idx (blk.3) & attn_output
        {
            BatchRows q_hmx, k_hmx, v_hmx, iq_hmx, ik_hmx;
            const auto &wq = t("blk.3.attn_q.weight"), &wk = t("blk.3.attn_k.weight"),
                       &wv = t("blk.3.attn_v.weight"), &wiq = t("blk.3.indexer.q_proj.weight"),
                       &wik = t("blk.3.indexer.k_proj.weight");
            BatchRows q_cpu, k_cpu, v_cpu, iq_cpu, ik_cpu;
            auto t0 = Clock::now();
            {
                auto p = projections(x);
                q_cpu = p(wq); k_cpu = p(wk); v_cpu = p(wv); iq_cpu = p(wiq); ik_cpu = p(wik);
            }
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            hmx_dense->project_gqa_qkv(3, x, q_hmx, k_hmx, v_hmx, iq_hmx, ik_hmx, true, true);
            double hmx_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            double rq = fp_sample_err(wq, x, q_hmx), rk = fp_sample_err(wk, x, k_hmx),
                   rv = fp_sample_err(wv, x, v_hmx), riq = fp_sample_err(wiq, x, iq_hmx),
                   rik = fp_sample_err(wik, x, ik_hmx);
            fprintf(stderr, "check gqa_qkv_idx rows=%d cpu_ms=%.3f hmx_ms=%.3f fp_q=%.5f k=%.5f v=%.5f iq=%.5f ik=%.5f\n",
                    m, cpu_ms, hmx_ms, rq, rk, rv, riq, rik);
            if (hmx_dense->use_narrow(m)) {
                double cpu_rel = std::max({rel_err(q_cpu, q_hmx), rel_err(k_cpu, k_hmx),
                    rel_err(v_cpu, v_hmx), rel_err(iq_cpu, iq_hmx), rel_err(ik_cpu, ik_hmx)});
                fprintf(stderr, "check hvx_narrow_gqa rows=%d cpu_rel=%.8f\n", m, cpu_rel);
                check(cpu_rel < 5e-5, "GQA HVX narrow CPU mismatch");
            } else check(std::max({rq, rk, rv, riq, rik}) < 0.008, "GQA qkv_idx HMX mismatch");
        }

        // 5. Router (blk.0.ffn_gate_inp, 2048->256 FP16)
        {
            const auto &wr = t("blk.0.ffn_gate_inp.weight");
            auto t0 = Clock::now();
            BatchRows y_cpu = route_projection(wr, x);
            double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            t0 = Clock::now();
            BatchRows y_hmx = hmx_dense->project_router(0, x);
            double hmx_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            double r = rel_err(y_cpu, y_hmx);
            int top_hits = 0;
            for (int row = 0; row < m; ++row) {
                std::array<int, EXPERTS> a, b;
                std::iota(a.begin(), a.end(), 0);
                std::iota(b.begin(), b.end(), 0);
                std::partial_sort(a.begin(), a.begin() + TOP, a.end(),
                                  [&](int u, int v) { return y_cpu[row][u] > y_cpu[row][v]; });
                std::partial_sort(b.begin(), b.begin() + TOP, b.end(),
                                  [&](int u, int v) { return y_hmx[row][u] > y_hmx[row][v]; });
                for (int i = 0; i < TOP; ++i)
                    for (int j = 0; j < TOP; ++j)
                        if (a[i] == b[j]) { ++top_hits; break; }
            }
            double top_recall = double(top_hits) / (m * TOP);
            fprintf(stderr, "check router rows=%d cpu_ms=%.3f hmx_ms=%.3f rel=%.6f top8=%.4f\n",
                    m, cpu_ms, hmx_ms, r, top_recall);
            check(r < 0.005 && top_recall >= 0.98, "Router HMX mismatch");
        }

        // 6. ARENA_STATE end-to-end: upload -> hc_mix_state -> gdn_prefill_state -> hc_mix_state(combine_prev=1, do_router=1) -> sync_hidden_to_host
        {
            BatchRows h_ref = hidden;
            BatchRows inj0, x_ref = hmx_dense->hc_mix(0, false, h_ref, inj0);
            Vec c_ref, d_ref, c_st, d_st;
            BatchRows gdn_ref = hmx_dense->gdn_prefill(0, 0, x_ref, c_ref, d_ref);
            // DSP combine intentionally rounds multiply and add separately.
            // ARM combine() contracts to FMA, whose tiny difference can cross
            // the following FP16 norm/HC boundary. Match the tested arithmetic
            // explicitly while retaining the existing probability tolerance.
            for (int r = 0; r < m; ++r)
                for (int s = 0; s < 4; ++s)
                    for (int j = 0; j < HIDDEN; ++j) {
                        volatile float product = inj0[r][s] * gdn_ref[r][j];
                        h_ref[r][s * HIDDEN + j] += product;
                    }
            BatchRows inj1, ffn_ref = hmx_dense->hc_mix(0, true, h_ref, inj1);
            BatchRows logits_ref = hmx_dense->project_router(0, ffn_ref);

            BatchRows h_got;
            bool pending = false;
            hmx_dense->upload_hidden(hidden);
            hmx_dense->hc_mix_state(0, false, m, pending, false);
            hmx_dense->gdn_prefill_state(0, 0, m, c_st, d_st);
            pending = true;
            hmx_dense->hc_mix_state(0, true, m, pending, true);
            const int *got_ids = hmx_dense->route_ids_buf();
            const float *got_probs = hmx_dense->route_probs_buf();
            hmx_dense->sync_hidden_to_host(m, pending, 0, m, h_got);

            double r_h = rel_err(h_ref, h_got);
            double d_c2 = 0, r_c2 = 0, d_d2 = 0, r_d2 = 0;
            for (size_t i = 0; i < c_ref.size(); ++i) {
                double e = double(c_ref[i]) - c_st[i]; d_c2 += e * e; r_c2 += double(c_ref[i]) * c_ref[i];
            }
            for (size_t i = 0; i < d_ref.size(); ++i) {
                double e = double(d_ref[i]) - d_st[i]; d_d2 += e * e; r_d2 += double(d_ref[i]) * d_ref[i];
            }
            int exact_top8 = 0;
            double max_prob_err = 0;
            for (int r = 0; r < m; ++r) {
                std::array<int, EXPERTS> ids;
                std::iota(ids.begin(), ids.end(), 0);
                std::partial_sort(ids.begin(), ids.begin() + TOP, ids.end(),
                                  [&](int a, int b) {
                                      return logits_ref[r][a] != logits_ref[r][b] ? logits_ref[r][a] > logits_ref[r][b] : a < b;
                                  });
                float sum = 0, p_ref[TOP];
                for (int j = 0; j < TOP; ++j)
                    sum += p_ref[j] = std::exp(logits_ref[r][ids[j]] - logits_ref[r][ids[0]]);
                for (int j = 0; j < TOP; ++j) {
                    p_ref[j] /= sum;
                    if (ids[j] == got_ids[r * TOP + j]) ++exact_top8;
                    max_prob_err = std::max(max_prob_err, std::abs(double(p_ref[j]) - got_probs[r * TOP + j]));
                }
            }
            double top8_match = double(exact_top8) / (m * TOP);
            if (max_prob_err >= 1e-4) {
                BatchRows split_h = hidden;
                for (int r = 0; r < m; ++r)
                    for (int s = 0; s < 4; ++s)
                        for (int j = 0; j < HIDDEN; ++j) {
                            volatile float product = inj0[r][s] * gdn_ref[r][j];
                            split_h[r][s * HIDDEN + j] += product;
                        }
                size_t differing = 0, split_differing = 0;
                double max_h = 0, max_split_h = 0;
                for (int r = 0; r < m; ++r)
                    for (int j = 0; j < 4 * HIDDEN; ++j) {
                        differing += h_ref[r][j] != h_got[r][j];
                        split_differing += split_h[r][j] != h_got[r][j];
                        max_h = std::max(max_h, std::abs(double(h_ref[r][j]) - h_got[r][j]));
                        max_split_h = std::max(max_split_h, std::abs(double(split_h[r][j]) - h_got[r][j]));
                    }
                std::vector<int> saved_ids(got_ids, got_ids + m * TOP);
                Vec saved_probs(got_probs, got_probs + m * TOP);
                BatchRows replay_inj, replay_x = hmx_dense->hc_mix(0, true, h_got, replay_inj);
                BatchRows replay_logits = hmx_dense->project_router(0, replay_x);
                double replay_prob_err = 0;
                int replay_top = 0;
                for (int r = 0; r < m; ++r) {
                    std::array<int, EXPERTS> order;
                    std::iota(order.begin(), order.end(), 0);
                    std::partial_sort(order.begin(), order.begin() + TOP, order.end(),
                        [&](int a, int b) { return replay_logits[r][a] != replay_logits[r][b]
                            ? replay_logits[r][a] > replay_logits[r][b] : a < b; });
                    float p[TOP], sum = 0;
                    for (int j = 0; j < TOP; ++j)
                        sum += p[j] = std::exp(replay_logits[r][order[j]] - replay_logits[r][order[0]]);
                    for (int j = 0; j < TOP; ++j) {
                        replay_top += order[j] == saved_ids[r * TOP + j];
                        replay_prob_err = std::max(replay_prob_err,
                            std::abs(double(p[j] / sum) - saved_probs[r * TOP + j]));
                    }
                }
                fprintf(stderr, "state_pipe_diag rows=%d rel_h=%.12g h_diff=%zu max_h=%.9g "
                    "split_diff=%zu split_max=%.9g replay_top=%.6f replay_prob=%.9g\n",
                    m, r_h, differing, max_h, split_differing, max_split_h,
                    double(replay_top) / (m * TOP), replay_prob_err);
            }
            fprintf(stderr, "check state_pipe rows=%d rel_h=%.6f rel_conv=%.6f rel_delta=%.6f top8=%.4f p_err=%.6g\n",
                    m, r_h, std::sqrt(d_c2 / std::max(r_c2, 1e-30)), std::sqrt(d_d2 / std::max(r_d2, 1e-30)),
                    top8_match, max_prob_err);
            check(r_h < 1e-4 && top8_match == 1.0 && max_prob_err < 1e-4, "ARENA_STATE pipeline mismatch");
        }
        // 7. DSP blk.1 PLE apply_state vs CPU ple_apply_batch (two consecutive chunks testing ring history!)
        if (m == 512 && hmx_dense->can_dsp_ple()) {
            const int chunk_n = 256;
            std::array<Vec, 10> hist_cpu{}, hist_dsp{};
            std::array<int, 2> prev_tok = {248044, 248044};
            for (int c = 0; c < 2; ++c) {
                const int st = c * chunk_n;
                BatchRows h_cpu(chunk_n, Vec(4 * HIDDEN));
                BatchRows emb_in(chunk_n);
                for (int i = 0; i < chunk_n; ++i) {
                    Vec e = t("token_embd.weight").row(ids[st + i]);
                    for (int s = 0; s < 4; ++s)
                        std::copy(e.begin(), e.end(), h_cpu[i].begin() + s * HIDDEN);
                    auto pr = ple_indices(ids[st + i], prev_tok);
                    prev_tok[1] = ids[st + i] == 248044 ? 248044 : prev_tok[0];
                    prev_tok[0] = ids[st + i];
                    emb_in[i] = ple_embedding(pr);
                }
                BatchRows h_dsp = h_cpu;
                auto t0 = Clock::now();
                auto ple_proj = projections(emb_in);
                auto keys = ple_proj(t("blk.1.ple_key.weight"));
                auto values = ple_proj(t("blk.1.ple_value.weight"));
                auto saved_hist = ple_history;
                ple_history = hist_cpu;
                ple_apply_batch("blk.1.", keys, values, h_cpu, st);
                hist_cpu = ple_history;
                ple_history = saved_hist;
                double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

                hmx_dense->upload_hidden(h_dsp);
                bool pend = false;
                auto t1 = Clock::now();
                hmx_dense->ple_apply_state(chunk_n, st, pend, emb_in, hist_dsp);
                double dsp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
                hmx_dense->sync_hidden_to_host(chunk_n, pend, 0, chunk_n, h_dsp);

                double r_ple = rel_err(h_cpu, h_dsp);
                double r_hist = 0.0;
                for (int s = 0; s < 10; ++s) {
                    if (hist_cpu[s].size() == 8192 && hist_dsp[s].size() == 8192) {
                        double d2 = 0, r2 = 0;
                        for (int j = 0; j < 8192; ++j) {
                            double e = double(hist_cpu[s][j]) - hist_dsp[s][j];
                            d2 += e * e;
                            r2 += double(hist_cpu[s][j]) * hist_cpu[s][j];
                        }
                        r_hist = std::max(r_hist, std::sqrt(d2 / std::max(r2, 1e-30)));
                    }
                }
                fprintf(stderr, "check ple_state c=%d rows=%d cpu_ms=%.3f dsp_ms=%.3f rel_h=%.6f rel_hist=%.6f\n",
                        c, chunk_n, cpu_ms, dsp_ms, r_ple, r_hist);
                check(r_ple < 0.008 && r_hist < 0.008, "DSP PLE apply_state mismatch");
            }
        }
    }
    fprintf(stderr, "check_hmx_dense PASS\n");
}
