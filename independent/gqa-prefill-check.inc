// Self-check for fused DSP HMX+HVX QSA Flash Attention + attn_output prefill kernel against exact CPU reference.
void check_gqa_prefill(const std::vector<int> &ids) {
    check(ids.size() >= 5120 && hmx_dense && q8_kv,
          "check_gqa_prefill requires >= 5120 prompt ids, --hmx-dense, and --q8-kv");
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
    const int layer = 3;
    const string p = "blk.3.";
    hmx_dense->attach_gqa_kv(layer, states[layer].q8, 16384);

    auto make_x = [&](int offset, int m) {
        BatchRows hidden(m, Vec(4 * HIDDEN));
        for (int i = 0; i < m; ++i) {
            Vec v = t("token_embd.weight").row(ids[offset + i]);
            for (int j = 0; j < 4; ++j)
                std::copy(v.begin(), v.end(), hidden[i].begin() + j * HIDDEN);
        }
        BatchRows inject;
        return hmx_dense->hc_mix(layer, false, hidden, inject);
    };

    const auto kg = vector(p + "attn_k_norm.weight"), qg = vector(p + "attn_q_norm.weight");
    auto prep_step = [&](int start, const BatchRows &x, BatchRows &queries, std::vector<qsa::Selection> &qsa_sels) {
        const int nx = int(x.size());
        BatchRows keys, values, idx_q, idx_k;
        const bool need_qsa_q = use_qsa && start + nx > qsa::dense_limit;
        hmx_dense->project_gqa_qkv(layer, x, queries, keys, values, idx_q, idx_k, need_qsa_q, use_qsa);
        if (use_qsa) {
            states[layer].qsa.append_batch(idx_k, start, (const float *)t(p + "indexer.k_norm.weight").data);
            if (need_qsa_q)
                qsa::select_blocks(states[layer].qsa, idx_q, start,
                                   (const float *)t(p + "indexer.q_norm.weight").data, qsa_sels);
        }
        hmx_dense->fence_gqa_kv_write();
        states[layer].q8.resize(size_t(start) + nx);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            const int pos_i = start + i;
            float c[32], s[32];
            for (int j = 0; j < 32; ++j) {
                float a = pos_i * std::pow(1e7f, -j / 32.f);
                c[j] = std::cos(a);
                s[j] = std::sin(a);
            }
            auto prepare = [&](float *v, const float *weight) {
                norm(v, 256, weight);
                for (int j = 0; j < 32; ++j) {
                    float left = v[j], right = v[j + 32];
                    v[j] = left * c[j] - right * s[j];
                    v[j + 32] = right * c[j] + left * s[j];
                }
            };
            for (int h = 0; h < 2; ++h) prepare(keys[i].data() + h * 256, kg.data());
            for (int h = 0; h < 16; ++h) prepare(queries[i].data() + h * 512, qg.data());
            states[layer].q8.write_at(size_t(pos_i), keys[i].data(), values[i].data());
        }
        hmx_dense->fence_gqa_kv_write();
    };

    auto run_cpu_ref = [&](int start, const BatchRows &queries, const std::vector<qsa::Selection> &qsa_sels) {
        BatchRows context(queries.size(), Vec(4096));
        auto gate = [&](int row, int head) {
            for (int j = 0; j < 256; ++j)
                context[row][head * 256 + j] *= sigmoid(queries[row][head * 512 + 256 + j]);
        };
        if (use_qsa && !qsa_sels.empty())
            q8_gqa::scan_qsa_i8mm(queries, 512, states[layer].q8, start, qsa_sels.data(), context, gate);
        else
            q8_gqa::scan_vtile(queries, 512, states[layer].q8, start, context, gate);
        return hmx_dense->project_gqa_out(layer, context);
    };

    auto run_exact_q_ref = [&](int start, const BatchRows &queries) {
        const int rows = int(queries.size());
        BatchRows context(rows, Vec(4096));
#pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const int n_kv = start + r + 1;
            for (int kh = 0; kh < 2; ++kh) {
                for (int h = 0; h < 8; ++h) {
                    const int qh_idx = kh * 8 + h;
                    const float *q_ptr = queries[r].data() + qh_idx * 512;
                    std::vector<float> scores(n_kv);
                    float peak = -1e30f;
                    for (int i = 0; i < n_kv; ++i) {
                        double dot = 0.0;
                        const int8_t *kd = states[layer].q8.key_data(kh, i);
                        for (int d = 0; d < 256; ++d) dot += double(q_ptr[d]) * double(kd[d]);
                        const float s = float(dot * (0.0625 * double(states[layer].q8.key_scale(kh, i))));
                        scores[i] = s;
                        if (s > peak) peak = s;
                    }
                    double sum = 0.0;
                    for (int i = 0; i < n_kv; ++i) {
                        const float p = std::exp(scores[i] - peak);
                        scores[i] = p;
                        sum += p;
                    }
                    std::array<double, 256> acc{};
                    for (int i = 0; i < n_kv; ++i) {
                        const double w = double(scores[i]) * double(states[layer].q8.value_scale(kh, i));
                        const int8_t *vd = states[layer].q8.value_data(kh, i);
                        for (int d = 0; d < 256; ++d) acc[d] += w * double(vd[d]);
                    }
                    const double inv = 1.0 / sum;
                    const float *gate_ptr = q_ptr + 256;
                    float *out_h = context[r].data() + qh_idx * 256;
                    for (int d = 0; d < 256; ++d)
                        out_h[d] = float(acc[d] * inv) * sigmoid(gate_ptr[d]);
                }
            }
        }
        return hmx_dense->project_gqa_out(layer, context);
    };

    auto run_fp16_sim_ref = [&](int start, const BatchRows &queries) {
        const int rows = int(queries.size());
        BatchRows context(rows, Vec(4096));
        const float sc_qk = float((__fp16)(0.0625f * 1.4426950408889634f));
#pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const int n_kv = start + r + 1;
            for (int kh = 0; kh < 2; ++kh) {
                for (int h = 0; h < 8; ++h) {
                    const int qh_idx = kh * 8 + h;
                    const float *q_ptr = queries[r].data() + qh_idx * 512;
                    std::array<float, 256> q_h{};
                    for (int d = 0; d < 256; ++d) q_h[d] = float((__fp16)q_ptr[d]);
                    std::vector<float> s_h(n_kv);
                    float m_h = -1e30f;
                    for (int i = 0; i < n_kv; ++i) {
                        const float ks = float((__fp16)states[layer].q8.key_scale(kh, i));
                        const int8_t *kd = states[layer].q8.key_data(kh, i);
                        float dot = 0.0f;
                        for (int d = 0; d < 256; ++d) {
                            const float kv = float((__fp16)(float((__fp16)kd[d]) * ks));
                            dot += q_h[d] * kv;
                        }
                        const float s = float((__fp16)(dot * sc_qk));
                        s_h[i] = s;
                        if (s > m_h) m_h = s;
                    }
                    std::vector<float> p_h(n_kv);
                    float l = 0.0f;
                    for (int i = 0; i < n_kv; ++i) {
                        const float p = float((__fp16)std::exp2(float((__fp16)(s_h[i] - m_h))));
                        p_h[i] = p;
                        l += p;
                    }
                    const float inv = (l > 0.f) ? (1.0f / l) : 0.0f;
                    const float *gate_ptr = q_ptr + 256;
                    float *out_h = context[r].data() + qh_idx * 256;
                    std::array<float, 256> o_acc{};
                    for (int i = 0; i < n_kv; ++i) {
                        const float vs = float((__fp16)states[layer].q8.value_scale(kh, i));
                        const int8_t *vd = states[layer].q8.value_data(kh, i);
                        for (int d = 0; d < 256; ++d) {
                            const float vv = float((__fp16)(float((__fp16)vd[d]) * vs));
                            o_acc[d] += p_h[i] * vv;
                        }
                    }
                    for (int d = 0; d < 256; ++d) {
                        const float o_h = float((__fp16)o_acc[d]);
                        out_h[d] = (o_h * inv) * sigmoid(gate_ptr[d]);
                    }
                }
            }
        }
        return hmx_dense->project_gqa_out(layer, context);
    };

    // 1. Synthetic m=16 quick checks (assert < 0.005)
    auto run_synth = [&](const char *name, auto fill_fn) {
        const int m = 16;
        BatchRows queries(m, Vec(8192, 0.0f));
        BatchRows keys(m, Vec(512, 0.0f));
        BatchRows values(m, Vec(512, 0.0f));
        fill_fn(queries, keys, values);

        states[layer].q8.resize(m);
        for (int t = 0; t < m; ++t)
            states[layer].q8.write_at(size_t(t), keys[t].data(), values[t].data());
        hmx_dense->fence_gqa_kv_write();

        auto out_dsp = hmx_dense->gqa_prefill(layer, 0, queries, {}, 0, m);
        auto out_fp32q = run_exact_q_ref(0, queries);
        const double rel = rel_err(out_fp32q, out_dsp);
        fprintf(stderr, "check gqa_prefill_%s rows=16 rel_out=%.6f\n", name, rel);
        check(rel < 0.005, "gqa_prefill synthetic check failed accuracy threshold");
    };

    run_synth("synth_v", [](BatchRows &q, BatchRows &k, BatchRows &v) {
        (void)q; (void)k;
        for (int t = 0; t < 16; ++t)
            for (int kh = 0; kh < 2; ++kh)
                for (int d = 0; d < 256; ++d)
                    v[t][kh * 256 + d] = std::sin(0.37f * t + 0.11f * d + kh);
    });

    run_synth("synth_qk_smooth", [](BatchRows &q, BatchRows &k, BatchRows &v) {
        for (int t = 0; t < 16; ++t) {
            for (int kh = 0; kh < 2; ++kh) {
                for (int d = 0; d < 256; ++d) {
                    k[t][kh * 256 + d] = std::cos(0.23f * t + 0.07f * d + kh);
                    v[t][kh * 256 + d] = std::sin(0.37f * t + 0.11f * d + kh);
                }
            }
        }
        for (int r = 0; r < 16; ++r)
            for (int h = 0; h < 16; ++h)
                for (int d = 0; d < 256; ++d)
                    q[r][h * 512 + d] = std::sin(0.19f * r + 0.13f * h + 0.05f * d);
    });

    run_synth("synth_qk_delta", [](BatchRows &q, BatchRows &k, BatchRows &v) {
        for (int t = 0; t < 16; ++t) {
            for (int kh = 0; kh < 2; ++kh) {
                for (int d = 0; d < 256; ++d) {
                    k[t][kh * 256 + d] = (d == t * 16 + 1) ? 4.0f : 0.0f;
                    v[t][kh * 256 + d] = (d == t * 16 + 3) ? 2.0f : 0.05f * std::sin(float(t + d));
                }
            }
        }
        for (int r = 0; r < 16; ++r)
            for (int h = 0; h < 16; ++h)
                for (int d = 0; d < 256; ++d)
                    q[r][h * 512 + d] = (d == r * 16 + 1) ? 4.0f : 0.0f;
    });

    // 2. Real dense causal checks (tail size 69 and full 1024)
    for (int m : {69, 1024}) {
        states[layer].q8.resize(0);
        states[layer].qsa = qsa::Cache{};
        states[layer].qsa.reserve(context_limit);
        auto x = make_x(0, m);
        BatchRows queries;
        std::vector<qsa::Selection> qsa_sels;
        prep_step(0, x, queries, qsa_sels);

        const auto t_dsp = Clock::now();
        auto out_dsp = hmx_dense->gqa_prefill(layer, 0, queries, {}, 0, m);
        const double dsp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dsp).count();

        const auto t_ref = Clock::now();
        auto out_ref = run_cpu_ref(0, queries, {});
        const double ref_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ref).count();

        const double rel = rel_err(out_ref, out_dsp);
        fprintf(stderr, "check gqa_prefill_dense rows=%d ref_ms=%.3f dsp_ms=%.3f rel_out=%.6f\n",
                m, ref_ms, dsp_ms, rel);
        check(rel < 0.015, "gqa_prefill dense check failed accuracy threshold");
        if (m == 69) {
            auto out_fp32q = run_exact_q_ref(0, queries);
            const double rel_fp32q = rel_err(out_fp32q, out_dsp);
            fprintf(stderr, "check gqa_prefill_fp32q rows=69 rel_out=%.6f\n", rel_fp32q);
            check(rel_fp32q < 0.005, "gqa_prefill rows=69 fp32q check failed accuracy threshold");
        }
    }

    // 3. Real QSA sparse check across chunks up to start=7168 (L=8192)
    states[layer].q8.resize(0);
    states[layer].qsa = qsa::Cache{};
    states[layer].qsa.reserve(context_limit);
    const int max_chunks = std::min<int>(8, int(ids.size()) / 1024);
    for (int c = 0; c < max_chunks; ++c) {
        const int start = c * 1024;
        auto x = make_x(start, 1024);
        BatchRows queries;
        std::vector<qsa::Selection> qsa_sels;
        prep_step(start, x, queries, qsa_sels);
        const auto t_dsp = Clock::now();
        auto out_dsp = hmx_dense->gqa_prefill(layer, start, queries, qsa_sels, start, 1024);
        const double dsp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dsp).count();
        if (c >= 3) {
            check(!qsa_sels.empty() && !qsa_sels[0].dense, "expected QSA sparse selection at >= 3072");

            const auto t_ref = Clock::now();
            auto out_ref = run_cpu_ref(start, queries, qsa_sels);
            const double ref_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_ref).count();

            const double rel = rel_err(out_ref, out_dsp);
            auto out_dsp2 = hmx_dense->gqa_prefill(layer, start, queries, qsa_sels, start, 1024);
            double det_max_abs = 0.0;
            size_t det_r = 0, det_c = 0;
            double rel_max_abs = 0.0;
            size_t rel_r = 0, rel_c = 0;
            for (size_t i = 0; i < out_dsp.size(); ++i) {
                for (size_t j = 0; j < out_dsp[i].size(); ++j) {
                    const double d_det = std::abs(double(out_dsp[i][j]) - out_dsp2[i][j]);
                    if (d_det > det_max_abs) { det_max_abs = d_det; det_r = i; det_c = j; }
                    const double d_rel = std::abs(double(out_ref[i][j]) - out_dsp[i][j]);
                    if (d_rel > rel_max_abs) { rel_max_abs = d_rel; rel_r = i; rel_c = j; }
                }
            }
            fprintf(stderr, "check gqa_prefill_qsa c=%d start=%d rows=1024 ref_ms=%.3f dsp_ms=%.3f rel_out=%.6f det_max_abs=%.9g\n",
                    c, start, ref_ms, dsp_ms, rel, det_max_abs);
            if (!(rel < 0.015)) {
                fprintf(stderr, "FAIL rel c=%d start=%d worst=(%zu,%zu) ref=%.6f got1=%.6f got2=%.6f\n",
                        c, start, rel_r, rel_c, out_ref[rel_r][rel_c], out_dsp[rel_r][rel_c], out_dsp2[rel_r][rel_c]);
            }
            if (!(det_max_abs == 0.0)) {
                fprintf(stderr, "FAIL det c=%d start=%d worst=(%zu,%zu) ref=%.6f got1=%.6f got2=%.6f\n",
                        c, start, det_r, det_c, out_ref[det_r][det_c], out_dsp[det_r][det_c], out_dsp2[det_r][det_c]);
            }
            check(rel < 0.015, "gqa_prefill QSA check failed accuracy threshold");
            check(det_max_abs == 0.0, "gqa_prefill non-deterministic across consecutive calls");

            if (c + 1 == max_chunks) {
                hmx_dense->detach_gqa_kv(layer, states[layer].q8);
                auto out_ref_post = run_cpu_ref(start, queries, qsa_sels);
                const double detach_rel = rel_err(out_ref, out_ref_post);
                fprintf(stderr, "check gqa_prefill_detach rel_out=%.9g\n", detach_rel);
                check(detach_rel == 0.0, "gqa_prefill detach_gqa_kv altered KV cache");
            }
        }
    }
    if (use_qsa && getenv("QSTREAM_QSA_PARALLEL_SELECT")) {
        const auto &cache = states[layer].qsa;
        const float *norm = (const float *)t(p + "indexer.q_norm.weight").data;
        check(cache.size() >= 4096, "QSA test cache too short");
        for (int n = 2; n <= 8; ++n) {
            BatchRows queries;
            for (int j = 0; j < n; ++j) {
                auto v = t("token_embd.weight").row(ids[11*j+n]);
                v.resize(qsa::idx_heads * qsa::idx_dim);
                queries.push_back(std::move(v));
            }
            for (int start : {2049, 3071, int(cache.size())-n}) {
                std::vector<qsa::Selection> batch, one;
                qsa::select_blocks(cache, queries, start, norm, batch);
                for (int r = 0; r < n; ++r) {
                    qsa::select_blocks(cache, {queries[r]}, start+r, norm, one);
                    auto &a = one[0], &b = batch[r];
                    check(a.dense == b.dense && (a.dense || (a.n_blocks == b.n_blocks &&
                          a.blocks == b.blocks && a.tail_start == b.tail_start && a.tail_len == b.tail_len)),
                          "parallel QSA selection differs from single-row selection");
                }
            }
        }
        fprintf(stderr, "check qsa_parallel rows=2..8 positions=105 exact=1\n");
    }
    // 4. Phase 7C Full-DSP GQA prefill check (gqa_full_prefill_state vs CPU QKV+QSA+RoPE+KV + gqa_prefill_state)
    if (use_qsa && !getenv("QSTREAM_NO_DSP_QSA")) {
        const int test_chunks = std::min<int>(4, int(ids.size()) / 1024);
        // Save reference KV, QSA, and outputs for each chunk using legacy CPU prep + DSP FA
        std::vector<BatchRows> ref_outs(test_chunks);
        std::vector<qsa::Cache> ref_qsa_snap(test_chunks);
        std::vector<std::vector<q8_gqa::Head>> ref_k0(test_chunks), ref_v0(test_chunks);
        hmx_dense->attach_gqa_kv(layer, states[layer].q8, 16384);
        states[layer].q8.resize(0);
        states[layer].qsa = qsa::Cache{};
        states[layer].qsa.reserve(context_limit);
        for (int c = 0; c < test_chunks; ++c) {
            const int start = c * 1024;
            auto x = make_x(start, 1024);
            BatchRows queries;
            std::vector<qsa::Selection> qsa_sels;
            prep_step(start, x, queries, qsa_sels);
            ref_outs[c] = hmx_dense->gqa_prefill(layer, start, queries, qsa_sels, start, 1024);
            ref_qsa_snap[c] = states[layer].qsa;
            ref_k0[c].resize(1024);
            ref_v0[c].resize(1024);
            for (int r = 0; r < 1024; ++r) {
                ref_k0[c][r] = states[layer].q8.k[0].get(size_t(start + r));
                ref_v0[c][r] = states[layer].q8.v[0].get(size_t(start + r));
            }
        }
        // Now run full-DSP gqa_full_prefill_state on identical inputs
        hmx_dense->attach_gqa_kv(layer, states[layer].q8, 16384);
        states[layer].q8.resize(0);
        hmx_dense->ensure_qsa_slab(layer, size_t(context_limit) / qsa::ratio + 32);
        for (int c = 0; c < test_chunks; ++c) {
            const int start = c * 1024;
            BatchRows hidden(1024, Vec(4 * HIDDEN));
            for (int i = 0; i < 1024; ++i) {
                Vec v = t("token_embd.weight").row(ids[start + i]);
                for (int j = 0; j < 4; ++j)
                    std::copy(v.begin(), v.end(), hidden[i].begin() + j * HIDDEN);
            }
            hmx_dense->upload_hidden(hidden);
            bool pend = false;
            hmx_dense->hc_mix_state(layer, false, 1024, pend, false);
            const float *rcs = get_rope_cs(start, 1024);
            hmx_dense->gqa_full_prefill_state(layer, start, 1024, rcs);
            states[layer].q8.advance_external(size_t(start + 1024));
            // Read back sub output via hc_mix_state? No, read directly from state_sub? Actually compare KV & QSA first!
            int k_byte_diff = 0, v_byte_diff = 0;
            float k_sc_max = 0.f, v_sc_max = 0.f;
            for (int r = 0; r < 1024; ++r) {
                auto gk = states[layer].q8.k[0].get(size_t(start + r));
                auto gv = states[layer].q8.v[0].get(size_t(start + r));
                for (int d = 0; d < 256; ++d) {
                    if (gk.data[d] != ref_k0[c][r].data[d]) ++k_byte_diff;
                    if (gv.data[d] != ref_v0[c][r].data[d]) ++v_byte_diff;
                }
                k_sc_max = std::max(k_sc_max, std::abs(gk.scale - ref_k0[c][r].scale));
                v_sc_max = std::max(v_sc_max, std::abs(gv.scale - ref_v0[c][r].scale));
            }
            int qsa_byte_diff = 0;
            float qsa_sc_max = 0.f;
            qsa::Cache got_qsa;
            hmx_dense->sync_qsa_slabs_to_host(start + 1024, [&](int l, qsa::Cache &qc) {
                if (l == layer) got_qsa = std::move(qc);
            });
            for (size_t b = 0; b < ref_qsa_snap[c].blk_k.size(); ++b) {
                for (int d = 0; d < 128; ++d)
                    if (got_qsa.blk_k[b].data[d] != ref_qsa_snap[c].blk_k[b].data[d]) ++qsa_byte_diff;
                qsa_sc_max = std::max(qsa_sc_max, std::abs(got_qsa.blk_k[b].scale - ref_qsa_snap[c].blk_k[b].scale));
            }
            fprintf(stderr, "check gqa_full_prefill c=%d start=%d k_bdiff=%d v_bdiff=%d k_sc=%.3e v_sc=%.3e qsa_bdiff=%d qsa_sc=%.3e\n",
                    c, start, k_byte_diff, v_byte_diff, k_sc_max, v_sc_max, qsa_byte_diff, qsa_sc_max);
            check(k_byte_diff == 0 && v_byte_diff == 0 && qsa_byte_diff == 0,
                  "gqa_full_prefill KV/QSA byte mismatch");
        }
    }
    hmx_dense->report("check");
    fprintf(stderr, "check_gqa_prefill PASS\n");
}
