#include "math.hpp"
#include "cache.hpp"
#include "draft.hpp"
#include "block.hpp"
#include "batch.hpp"
#include "worker.hpp"
#include "dsp-dense.hpp"
#include "candidate-block.hpp"
#include "gqa.hpp"
#include "gqa-tiled.hpp"
#include "gqa-exact.hpp"
#include "gqa-q8.hpp"
#include "gpu-gqa.hpp"
#include "prefill-pacer.hpp"
#include "qstream.h"
#include "shape.h"
#include "rpcmem.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <omp.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using std::string;
static void check(bool ok, const string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
constexpr int short_context = 2048;
constexpr int experimental_context = 131072 + 128;

// Bind only the compute team. I/O and DSP dispatch threads already exist.
static void pin_compute_team(const string &list, int threads) {
    std::istringstream input(list);
    std::vector<int> cores;
    cpu_set_t allowed;
    check(!sched_getaffinity(0, sizeof allowed, &allowed), "cannot read CPU affinity");
    string part;
    while (std::getline(input, part, ',')) {
        size_t used = 0;
        int cpu = std::stoi(part, &used);
        check(used == part.size() && cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed),
              "CPU unavailable or repeated: " + part);
        CPU_CLR(cpu, &allowed);
        cores.push_back(cpu);
    }
    check(int(cores.size()) == threads && list.back() != ',', "expected one CPU per thread");
    omp_set_dynamic(0);
    int pinned = 0;
#pragma omp parallel reduction(+:pinned)
    {
        int cpu = cores[omp_get_thread_num()];
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu, &mask);
        if (!sched_setaffinity(0, sizeof mask, &mask) && sched_getcpu() == cpu)
            ++pinned;
    }
    check(pinned == threads, "failed to bind all compute threads");
    fprintf(stderr, "compute_affinity cores=%s pinned=%d\n", list.c_str(), pinned);
}

static long peak_rss_kib() {
    rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_maxrss : -1;
}

static long available_kib() {
    std::ifstream mem("/proc/meminfo");
    string line;
    while (std::getline(mem, line))
        if (line.rfind("MemAvailable:", 0) == 0)
            return std::stol(line.substr(13));
    return -1;
}
struct State {
    Vec conv, delta, k, v;
    q8_gqa::Cache q8;
};
struct DeltaUpdate {
    Vec keys, residual;
    std::array<float, 32> forget{};
};
struct Slot {
    int layer = -1, expert = -1, age = 0;
};
class Engine {
    std::unique_ptr<SplitGqa> split;
    std::map<string, Tensor> tensors;
    std::array<int, 40> files{};
    std::array<State, 40> states;
    // Each verification batch owns its snapshot until commit. Recycle the
    // other FP32 buffer once the accepted state is known.
    std::array<Vec, 40> spare_delta;
    // Only one verification can be outstanding. Keep overwritten ring slots
    // until commit, then reuse their storage without clearing or reallocating.
    std::array<Vec, 40> conv_undo;
    const bool journal_conv = getenv("QSTREAM_JOURNAL_CONV") != nullptr;
    const bool four_gdn = getenv("QSTREAM_FOUR_GDN") != nullptr;
    uint64_t saved_slots = 0, restored_slots = 0, four_blocks = 0;
    std::array<Slot, SLOTS> slots;
    std::array<uint64_t, 3> multipliers;
    std::array<unsigned, 16> offsets, sizes;
    std::array<int, 2> previous{248044, 248044};
    std::array<Vec, 10> ple_history;
    uint8_t *mapping = nullptr, *upload = nullptr;
    size_t length = 0;
    remote_handle64 handle = 0;
    bool qos_enabled = false;
    void request_latency() {
        const char *mode = getenv("QSTREAM_RPC_QOS");
        if (!mode || !strcmp(mode, "off")) return;
        remote_rpc_control_latency request{};
        request.latency = 100;
        if (!strcmp(mode, "pm")) request.enable = RPC_PM_QOS;
        else if (!strcmp(mode, "adaptive")) request.enable = RPC_ADAPTIVE_QOS;
        else if (!strcmp(mode, "poll")) {
            request.enable = RPC_POLL_QOS;
            const char *us = getenv("QSTREAM_RPC_POLL_US");
            int poll = us ? std::stoi(us) : 1500;
            check(poll >= 1 && poll <= 10000, "poll duration outside 1..10000 us");
            request.latency = poll;
        } else throw std::invalid_argument("unknown RPC latency mode");
        int rc = remote_handle64_control(handle, DSPRPC_CONTROL_LATENCY, &request, sizeof request);
        fprintf(stderr, "rpc_qos mode=%s us=%u rc=%d\n", mode, request.latency, rc);
        check(!rc, "RPC latency request failed");
        qos_enabled = true;
    }
    int epoch = 0, position = 0;
    const int context_limit;
    const bool tiled_attention = getenv("QSTREAM_TILED_GQA") != nullptr;
    const bool exact_attention = getenv("QSTREAM_EXACT_GQA") != nullptr;
    const bool q8_kv = getenv("QSTREAM_Q8_KV") != nullptr;
    const bool q8_group = getenv("QSTREAM_Q8_GROUP") != nullptr;
    const bool q8_fast_exp = getenv("QSTREAM_Q8_FAST_EXP") != nullptr;
    const int q8_prefetch = getenv("QSTREAM_Q8_PREFETCH") ? std::stoi(getenv("QSTREAM_Q8_PREFETCH")) : 0;
    const bool profile = getenv("QSTREAM_TIMING") != nullptr;
    const bool lookahead_eval = getenv("QSTREAM_LOOKAHEAD_EVAL") != nullptr;
    const bool lookahead_prefetch = getenv("QSTREAM_LOOKAHEAD_PREFETCH") != nullptr;
    const bool lookahead_multirow = getenv("QSTREAM_LOOKAHEAD_MULTIROW") != nullptr;
    std::array<uint64_t, 40> lookahead_rows{}, lookahead_hit8{}, lookahead_hit16{}, lookahead_hit32{};
    double lookahead_predict_s = 0;
    const bool measure_hot = getenv("QSTREAM_PREFILL_HOT") != nullptr;
    struct PredictionStats { int predicted = 0, hits = 0, first = 0; };
    static constexpr std::array<int,6> hot_sizes{8,16,32,48,64,80};
    const bool first_bias = getenv("QSTREAM_PREFILL_FIRST") != nullptr;
    std::array<PredictionStats, hot_sizes.size()> hot_stats{};
    int hot_layers = 0, hot_total = 0, hot_first = 0;
    double hot_seconds = 0;
    enum Stage { Embedding, AttentionMix, Attention, ExpertMix, Experts, Head, StageCount };
    std::array<double, StageCount> phase_seconds{};
    double route_s = 0, shared_s = 0, join_s = 0, worker_tail_s = 0, cpu_tail_s = 0;
    int verify_spin_us = 0;
    const bool adaptive_wait = getenv("QSTREAM_ADAPTIVE_WAIT") != nullptr;
    int spin_left = 0, spin_windows = 0, spin_calls = 0;
    bool tiled_prediction = false, prefill_head_ahead = false;
    struct Handoff {
        int calls = 0, polled = 0, slow = 0, stalled = 0;
        double submit = 0, start = 0, resume = 0, longest = 0, slow_s = 0;
    } handoff;
    double gdn_prepare_s = 0, gdn_conv_s = 0, gdn_recur_s = 0, gdn_output_s = 0;
    double qkv_s = 0, gdn_s = 0, gqa_s = 0, commit_s = 0;
    unsigned long long ple_read_bytes = 0;
    long ple_major_faults = 0;
    double ple_lookup_s = 0, ple_gather_s = 0;
    double exposed_read_s = 0, exposed_rpc_s = 0;
    Clock::time_point stamp() const { return profile ? Clock::now() : Clock::time_point{}; }
    static double elapsed(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    }
    void finish_stage(Stage stage, Clock::time_point &start) {
        if (profile) {
            auto end = Clock::now();
            phase_seconds[stage] += std::chrono::duration<double>(end - start).count();
            start = end;
        }
    }
    std::unique_ptr<PackedCache> cache;
    std::unique_ptr<BlockCache> block;
    std::unique_ptr<ExpertWorker> worker, ple_worker;
    bool vector_state = false;
    const bool block_gdn = getenv("QSTREAM_BLOCK_GDN") != nullptr;
    // Experimental candidate-major traversal for recurrent updates. This keeps
    // each candidate's q/k/v rows contiguous in the CPU cache and allows the
    // first accepted-state snapshot to be copied as one contiguous head slab.
    const bool bulk_gdn = getenv("QSTREAM_BULK_GDN") != nullptr;
    const bool fused_hc = getenv("QSTREAM_FUSED_HC") != nullptr;
    uint64_t fused_mixes = 0;
    const bool parallel_hc = getenv("QSTREAM_PARALLEL_HC") != nullptr;
    const bool parallel_conv = getenv("QSTREAM_PARALLEL_CONV") != nullptr;
    uint64_t parallel_mixes = 0, parallel_convolutions = 0;
    const bool block_hc = getenv("QSTREAM_BLOCK_HC") != nullptr;
    const bool block_ple = getenv("QSTREAM_BLOCK_PLE") != nullptr;
    const bool advise_ple = getenv("QSTREAM_ADVISE_PLE") != nullptr;
    size_t ple_advice_count = 0, ple_advice_errors = 0;
    double ple_advice_s = 0;
    const bool parallel_ple = getenv("QSTREAM_PARALLEL_PLE") != nullptr;
    const bool block_projections = getenv("QSTREAM_BLOCK_PROJECTIONS") != nullptr;
    size_t projection_count = 0;
    CandidateProjections projections(const BatchRows &x) {
        return CandidateProjections(x, block_projections ? &projection_count : nullptr);
    }
    const bool block_q4 = getenv("QSTREAM_BLOCK_Q4") != nullptr;
    std::unique_ptr<FourRowQ4> vocabulary;
    std::unique_ptr<HmxProjection> hmx;
    std::unique_ptr<DspDense> dsp_dense;
    Tensor const &t(const string &key) const { return tensors.at(key); }
    Vec proj(const string &key, const Vec &x) const { return t(key + ".weight").project(x); }
    Vec vector(const string &key) const { return t(key).row(); }
    static void combine(Vec &h, const Vec &y, const Vec &inj) {
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < HIDDEN; ++j)
                h[s * HIDDEN + j] += inj[s] * y[j];
    }
    Vec mix(const string &prefix, const Vec &h, Vec *injection) {
        Vec z = h, gamma = vector(prefix + "_norm.weight");
        for (int s = 0; s < 4; ++s)
            norm(&z[s * HIDDEN], HIDDEN, &gamma[s * HIDDEN]);
        Vec bottleneck = proj(prefix + "_down", z);
        for (auto &v : bottleneck)
            v = silu(v * 0.25f);
        Vec g = proj(prefix + "_up", bottleneck), out(HIDDEN);
        for (int j = 0; j < 4 * HIDDEN; ++j)
            out[j % HIDDEN] += 0.25f * z[j] * sigmoid(g[j]);
        if (injection) {
            *injection = proj(prefix + "_inject", z);
            for (auto &w : *injection)
                w = 2 * sigmoid(w * 0.25f);
        }
        return out;
    }
    BatchRows mixes(const string &p, const BatchRows &hidden, BatchRows &injection) {
        Vec gamma = vector(p + "_norm.weight");
        BatchRows z = hidden;
        const int rows = int(z.size());
        const bool use_team = parallel_hc && rows > 1;
        if (use_team) {
            ++parallel_mixes;
#pragma omp parallel for schedule(static)
            for (int k = 0; k < 4 * rows; ++k) {
                int offset = (k % 4) * HIDDEN;
                norm(z[k / 4].data() + offset, HIDDEN, gamma.data() + offset);
            }
        } else {
            for (auto &r : z)
                for (int i = 0; i < 4; ++i)
                    norm(r.data() + i * HIDDEN, HIDDEN, gamma.data() + i * HIDDEN);
        }
        const auto &down = t(p + "_down.weight"), &up = t(p + "_up.weight"), &inject = t(p + "_inject.weight");
        bool packed = block_hc && z.size() >= 2 &&
                      down.kind == 10 && up.kind == 10 && inject.kind == 10;
        if (fused_hc && packed && use_team && q2_tiles && rows <= 8 && down.rows == 256 &&
            down.cols == 8192 && inject.rows == 4 && up.rows == 8192) {
            ++fused_mixes;
            auto low = CandidateBlockInput(z).hc_down(down, inject, injection);
            CandidateBlockInput input(low);
            return rows <= 4 ? input.hc_gate<1>(up, z) : input.hc_gate<2>(up, z);
        }
        BatchRows low, inj;
        if (packed && rows > 8) {
            LayerInput input(z);
            low = input.project(down);
            inj = input.project(inject);
        } else if (packed) {
            CandidateBlockInput input(z);
            low = input.project(down);
            inj = input.project(inject);
        } else {
            low = project_rows(down, z);
            inj = project_rows(inject, z);
        }
        for (auto &r : low)
            for (float &v : r)
                v = silu(v * .25f);
        auto gate = !packed ? project_rows(up, low) : rows > 8 ? LayerInput(low).project(up)
                                                              : CandidateBlockInput(low).project(up);
        for (auto &r : inj)
            for (float &v : r)
                v = 2 * sigmoid(v * .25f);
        injection = std::move(inj);
        BatchRows out(z.size(), Vec(HIDDEN));
        if (use_team) {
            // Each tile owns its output. Keep all four additions in stream order.
            constexpr int tile = 128;
            static_assert(HIDDEN % tile == 0);
#pragma omp parallel for schedule(static)
            for (int k = 0; k < rows * (HIDDEN / tile); ++k) {
                int i = k / (HIDDEN / tile), first = k % (HIDDEN / tile) * tile;
                for (int stream = 0; stream < 4; ++stream)
                    for (int j = first; j < first + tile; ++j) {
                        const int index = stream * HIDDEN + j;
                        out[i][j] += 0.25f * z[i][index] * sigmoid(gate[i][index]);
                    }
            }
        } else {
            for (size_t i = 0; i < z.size(); ++i)
                for (int j = 0; j < 4 * HIDDEN; ++j)
                    out[i][j % HIDDEN] += 0.25f * z[i][j] * sigmoid(gate[i][j]);
        }
        return out;
    }
    static void convolve(Vec &qkv, State &state, int position, const float *filter, DeltaUpdate *journal) {
        state.conv.resize(3 * qkv.size());
        int slot = position % 3;
        for (size_t j = 0; j < qkv.size(); ++j) {
            float cur = qkv[j], v = cur * filter[4 * j + 3];
            for (int k = 0; k < 3; ++k)
                v += filter[4 * j + k] * state.conv[((slot + k) % 3) * qkv.size() + j];
            state.conv[slot * qkv.size() + j] = cur;
            qkv[j] = silu(v);
        }
        for (int i = 0; i < 32; ++i)
            norm(&qkv[i * 128], 128, nullptr, false);
        if (journal) {
            journal->keys.assign(qkv.begin() + 2048, qkv.begin() + 4096);
            journal->residual.resize(4096);
        }
    }
    float update_row(float *row, const float *q, const float *k, float v, float forget, float update,
                     float *saved) const {
        float old = 0, score = 0;
        if (vector_state) {
            float32x4_t dot = vdupq_n_f32(0);
            for (int n = 0; n < 128; n += 4)
                dot = vfmaq_f32(dot, vld1q_f32(row + n), vld1q_f32(k + n));
            old = vaddvq_f32(dot);
        } else
            for (int n = 0; n < 128; ++n)
                old += row[n] * k[n];
        float residual = update * (v - forget * old);
        if (saved)
            *saved = residual;
        if (vector_state) {
            float32x4_t dot = vdupq_n_f32(0);
            for (int n = 0; n < 128; n += 4) {
                auto value = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(row + n), forget), vld1q_f32(k + n), residual);
                vst1q_f32(row + n, value);
                dot = vfmaq_f32(dot, value, vld1q_f32(q + n));
            }
            score = vaddvq_f32(dot);
        } else
            for (int n = 0; n < 128; ++n) {
                row[n] = forget * row[n] + residual * k[n];
                score += row[n] * q[n];
            }
        return score * 0.08838834765f;
    }
    Vec linear(const string &p, const Vec &x, State &state, Vec qkv = {}, Vec z = {},
               DeltaUpdate *journal = nullptr) {
        if (qkv.empty())
            qkv = proj(p + "attn_qkv", x);
        if (z.empty())
            z = proj(p + "attn_gate", x);
        Vec beta = proj(p + "ssm_beta", x), alpha = proj(p + "ssm_alpha", x);
        Vec bias = vector(p + "ssm_dt.bias"), decay = vector(p + "ssm_a"),
            gamma = vector(p + "ssm_norm.weight");
        convolve(qkv, state, position, (const float *)t(p + "ssm_conv1d.weight").data, journal);
        state.delta.resize(32 * 128 * 128);
        Vec output(4096);
#pragma omp parallel for schedule(static)
        for (int head = 0; head < 32; ++head) {
            float *d = &state.delta[head * 128 * 128];
            const float *q = &qkv[(head % 16) * 128], *k = q + 2048, *v = &qkv[4096 + head * 128];
            float a = alpha[head] + bias[head];
            float forget = std::exp(decay[head] * (std::max(a, 0.f) + std::log1p(std::exp(-std::abs(a)))));
            if (journal)
                journal->forget[head] = forget;
            float update = sigmoid(beta[head]);
            for (int j = 0; j < 128; ++j) {
                float *row = d + j * 128;
                output[head * 128 + j] = update_row(row, q, k, v[j], forget, update,
                                                    journal ? &journal->residual[head * 128 + j] : nullptr);
            }
            norm(&output[head * 128], 128, gamma.data());
            for (int i = head * 128; i < (head + 1) * 128; ++i)
                output[i] *= sigmoid(z[i]);
        }
        return proj(p + "ssm_out", output);
    }
    void rotate(float *v) const {
        for (int j = 0; j < 32; ++j) {
            float a = position * std::pow(1e7f, -j / 32.f), c = std::cos(a), s = std::sin(a);
            float left = v[j], right = v[j + 32];
            v[j] = left * c - right * s;
            v[j + 32] = right * c + left * s;
        }
    }
    Vec attention_context(const string &p, Vec &query, Vec &key, const Vec &value, State &state) {
        Vec kg = vector(p + "attn_k_norm.weight"), qg = vector(p + "attn_q_norm.weight");
        for (int j = 0; j < 2; ++j) {
            norm(&key[j * 256], 256, kg.data());
            rotate(&key[j * 256]);
        }
        state.k.insert(state.k.end(), key.begin(), key.end());
        state.v.insert(state.v.end(), value.begin(), value.end());
        Vec y(4096);
#pragma omp parallel for schedule(static)
        for (int head = 0; head < 16; ++head) {
            float *q = &query[head * 512];
            norm(q, 256, qg.data());
            rotate(q);
            gqa_head(q, state.k.data(), state.v.data(), position + 1, head, y.data() + head * 256);
            for (int j = 0; j < 256; ++j)
                y[head * 256 + j] *= sigmoid(q[256 + j]);
        }
        return y;
    }
    BatchRows attention_block(const string &p, const BatchRows &x, State &state, int start) {
        auto qkv = projections(x);
        auto queries = qkv(t(p + "attn_q.weight"));
        auto keys = qkv(t(p + "attn_k.weight"));
        auto values = qkv(t(p + "attn_v.weight"));
        BatchRows context;
        if (tiled_attention || q8_kv) {
            check(!exact_attention || !q8_kv, "Q8 KV and exact GQA are mutually exclusive");
            if (q8_kv)
                check(state.q8.size() == size_t(start), "Q8 GQA cache length mismatch");
            else
                check(state.k.size() == size_t(start) * 512 && state.v.size() == state.k.size(),
                  "GQA cache length mismatch");
            const auto kg = vector(p + "attn_k_norm.weight"), qg = vector(p + "attn_q_norm.weight");
            context.resize(x.size(), Vec(4096));
            for (int i = 0; i < int(x.size()); ++i) {
                position = start + i;
                float c[32], s[32];
                for (int j = 0; j < 32; ++j) {
                    float a = position * std::pow(1e7f, -j / 32.f);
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
                if (q8_kv)
                    state.q8.append(keys[i].data(), values[i].data());
                else {
                    state.k.insert(state.k.end(), keys[i].begin(), keys[i].end());
                    state.v.insert(state.v.end(), values[i].begin(), values[i].end());
                }
            }
            auto gate = [&](int row, int head) {
                for (int j = 0; j < 256; ++j)
                    context[row][head * 256 + j] *= sigmoid(queries[row][head * 512 + 256 + j]);
            };
            if (q8_kv) {
                if (split && x.size()>1) {
                    split->run(queries,state.q8,start,context,gate);
                } else if (q8_group) {
                    if (q8_prefetch == 4)
                        q8_gqa::scan_group4_prefetch<4>(queries, 512, state.q8, start, context, gate);
                    else if (q8_prefetch == 8)
                        q8_gqa::scan_group4_prefetch<8>(queries, 512, state.q8, start, context, gate);
                    else if (q8_prefetch == 16)
                        q8_gqa::scan_group4_prefetch<16>(queries, 512, state.q8, start, context, gate);
                    else if (q8_fast_exp)
                        q8_gqa::scan_group4_fast_exp(queries, 512, state.q8, start, context, gate);
                    else
                        q8_gqa::scan_group4(queries, 512, state.q8, start, context, gate);
                } else if (q8_fast_exp) {
                    q8_gqa::scan_fast_exp(queries, 512, state.q8, start, context, gate);
                } else {
                    q8_gqa::scan(queries, 512, state.q8, start, context, gate);
                }
            }
            else if (exact_attention) {
                if (x.size() == 1)
                    exact_gqa::scan<2>(queries, 512, state.k.data(), state.v.data(), start, context, gate);
                else
                    exact_gqa::scan<4>(queries, 512, state.k.data(), state.v.data(), start, context, gate);
            } else if (x.size() == 1)
                tiled_gqa::scan<2>(queries, 512, state.k.data(), state.v.data(), start, context, gate);
            else
                tiled_gqa::scan<4>(queries, 512, state.k.data(), state.v.data(), start, context, gate);
            return projections(context)(t(p + "attn_output.weight"));
        }
        context.reserve(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            position = start + int(i);
            context.push_back(attention_context(p, queries[i], keys[i], values[i], state));
        }
        return projections(context)(t(p + "attn_output.weight"));
    }
    using PleIndices = std::array<int, 16>;
    PleIndices ple_indices(int token, const std::array<int, 2> &history) const {
        PleIndices rows;
        uint64_t hash = uint64_t(token) * multipliers[0];
        for (int group = 0; group < 2; ++group) {
            hash ^= uint64_t(history[group]) * multipliers[group + 1];
            for (int i = group * 8; i < (group + 1) * 8; ++i)
                rows[i] = offsets[i] + hash % sizes[i];
        }
        return rows;
    }
    Vec ple_embedding(const PleIndices &rows) const {
        Vec emb;
        emb.reserve(HIDDEN);
        const auto &table = t("per_layer_token_embd.weight");
        for (int index : rows) {
            Vec row = table.row(index);
            emb.insert(emb.end(), row.begin(), row.end());
        }
        return emb;
    }
    // Short verification blocks only need a few dozen disjoint file pages.
    // Issue exact ranges before layer 0. Normal row reads remain authoritative.
    void advise_rows(const std::vector<PleIndices> &batch) {
        const auto &table = t("per_layer_token_embd.weight");
        const size_t page = getpagesize(), pitch = table.stride();
        const size_t base = table.data - mapping;
        std::vector<std::pair<size_t, size_t>> ranges;
        ranges.reserve(batch.size() * 16);
        for (const auto &rows : batch) {
            for (int r : rows) {
                check(r >= 0 && r < table.rows, "invalid PLE row");
                size_t offset = base + size_t(r) * pitch;
                ranges.emplace_back(offset / page, (offset + pitch - 1) / page + 1);
            }
        }
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 0; i < ranges.size();) {
            auto [first, end] = ranges[i++];
            while (i < ranges.size() && ranges[i].first <= end) {
                end = std::max(end, ranges[i].second);
                ++i;
            }
            ++ple_advice_count;
            if (madvise(mapping + first * page, (end - first) * page, MADV_WILLNEED))
                ++ple_advice_errors;
        }
    }
    void ple_apply(const string &p, Vec &key, const Vec &value, Vec &h) {
        Vec query = h;
        Vec kg = vector(p + "ple_norm_key.weight"), qg = vector(p + "ple_norm_query.weight"),
            cg = vector(p + "ple_norm_conv.weight");
        auto &history = ple_history[position % 10];
        history.resize(h.size());
        const uint8_t *filter = t(p + "ple_conv1d.weight").data;
        for (int s = 0; s < 4; ++s) {
            int base = s * HIDDEN;
            norm(&key[base], HIDDEN, &kg[base]);
            norm(&query[base], HIDDEN, &qg[base]);
            float score = std::inner_product(&key[base], key.data() + base + HIDDEN, &query[base], 0.f) /
                          std::sqrt(float(HIDDEN));
            float gate = sigmoid(std::copysign(std::sqrt(std::max(std::abs(score), 1e-6f)), score));
            for (int j = 0; j < HIDDEN; ++j) {
                history[base + j] = value[j] * gate;
                h[base + j] += history[base + j];
            }
            norm(&history[base], HIDDEN, &cg[base]);
        }
        for (int j = 0; j < 4 * HIDDEN; ++j) {
            float v = 0;
            for (int k = 0; k < 4; ++k) {
                int past = position - 3 * (3 - k);
                if (past >= 0)
                    v += ple_history[past % 10][j] * half_at(filter + 2 * (4 * j + k));
            }
            h[j] += silu(v);
        }
    }
    Vec experts(int layer, const string &p, const Vec &x) {
        Vec logits = proj(p + "ffn_gate_inp", x);
        std::array<int, EXPERTS> ids;
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + TOP, ids.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        float coeff[TOP], sum = 0;
        int route[TOP], dest[TOP], count = 0;
        bool pinned[SLOTS] = {};
        Vec y(HIDDEN);
        for (int i = 0; i < TOP; ++i)
            sum += coeff[i] = std::exp(logits[ids[i]] - logits[ids[0]]);
        for (auto &p : coeff)
            p /= sum;
        if (cache) {
            auto dispatch = [&] {
                int rc = cache->apply(handle, layer, files[layer], ids.data(), coeff, x.data(), y.data());
                check(!rc, "packed DSP forward " + std::to_string(rc));
            };
            if (worker) {
                Vec common(HIDDEN);
                worker->overlap(dispatch, [&] { shared(p, x, common); });
                for (int j = 0; j < HIDDEN; ++j)
                    y[j] += common[j];
                return y;
            }
            dispatch();
        } else {
            for (int i = 0; i < TOP; ++i) {
                route[i] = -1;
                for (int j = 0; j < SLOTS; ++j)
                    if (slots[j].layer == layer && slots[j].expert == ids[i]) {
                        route[i] = j;
                        pinned[j] = true;
                        break;
                    }
            }
            for (int i = 0; i < TOP; ++i) {
                if (route[i] >= 0)
                    continue;
                int slot = -1;
                for (int j = 0; j < SLOTS; ++j)
                    if (!pinned[j] && (slot < 0 || slots[j].age < slots[slot].age))
                        slot = j;
                pinned[slot] = true;
                route[i] = slot;
                dest[count] = slot;
                size_t n = 0;
                while (n < EXPERT_BYTES) {
                    ssize_t got = pread(files[layer], upload + count * EXPERT_BYTES + n, EXPERT_BYTES - n,
                                        (off_t)ids[i] * EXPERT_BYTES + n);
                    if (got < 0 && errno == EINTR)
                        continue;
                    check(got > 0, "read expert shard");
                    n += got;
                }
                ++count;
            }
            int rc = qstream_experts(handle, upload, count * EXPERT_BYTES, dest, count, route, TOP, coeff, TOP,
                                     x.data(), HIDDEN, y.data(), HIDDEN);
            check(rc == 0, "DSP expert forward " + std::to_string(rc));
            ++epoch;
            for (int i = 0; i < TOP; ++i)
                slots[route[i]] = {layer, ids[i], epoch};
        }
        shared(p, x, y);
        return y;
    }
    void shared(const string &p, const Vec &x, Vec &y) {
        Vec g = proj(p + "ffn_gate_shexp", x), u = proj(p + "ffn_up_shexp", x);
        for (int i = 0; i < WIDTH; ++i)
            g[i] = silu(g[i]) * u[i];
        Vec shared = proj(p + "ffn_down_shexp", g);
        Vec gate = vector(p + "ffn_gate_inp_shexp.weight");
        float amount = sigmoid(std::inner_product(gate.begin(), gate.end(), x.begin(), 0.f));
        for (int i = 0; i < HIDDEN; ++i)
            y[i] += shared[i] * amount;
    }

  public:
    Engine(const string &root, const string &index, int max_context = short_context)
        : context_limit(max_context) {
        if (getenv("QSTREAM_GPU_GQA")) {
            check(q8_group && q8_kv, "GPU split requires grouped Q8 KV");
            split=std::make_unique<SplitGqa>(context_limit);
        }
        check(!q8_group || q8_kv, "Q8 head grouping requires Q8 KV");
        check(!q8_fast_exp || q8_kv, "Q8 fast exp requires Q8 KV");
        check(!q8_prefetch || !q8_fast_exp, "Q8 prefetch and fast exp are exclusive");
        check(q8_prefetch == 0 || (q8_kv && q8_group &&
              (q8_prefetch == 4 || q8_prefetch == 8 || q8_prefetch == 16)),
              "Q8 prefetch requires grouped Q8 KV and a distance of 4, 8, or 16");
        int fd = open((root + "/models/qwen4-les-hexagon.gguf").c_str(), O_RDONLY);
        struct stat st;
        check(fd >= 0 && !fstat(fd, &st), "open backbone");
        length = st.st_size;
        mapping = (uint8_t *)mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        check(mapping != MAP_FAILED, "map backbone");
        std::ifstream in(index);
        size_t bytes = 0;
        int count = 0;
        in >> bytes >> count;
        check(bytes == length && count == 902, "model index does not match");
        for (int i = 0; i < count; ++i) {
            string name;
            int cols = 0, rows = 0, kind = -1;
            size_t off = 0;
            in >> name >> cols >> rows >> kind >> off;
            check(in.good() && cols > 0 && rows > 0 && off < length, "invalid tensor index");
            Tensor item{cols, rows, kind, mapping + off};
            check(item.stride() <= (length - off) / rows, "invalid tensor size");
            tensors.emplace(name, item);
        }
        if (getenv("QSTREAM_RANDOM_PLE")) {
            const auto &table = t("per_layer_token_embd.weight");
            size_t page = getpagesize();
            size_t offset = table.data - mapping;
            size_t base = (offset + page - 1) / page * page;
            size_t end = (offset + table.stride() * table.rows) / page * page;
            if (base < end && madvise(mapping + base, end - base, MADV_RANDOM))
                perror("PLE access hint");
        }
        for (auto &v : multipliers)
            in >> v;
        for (auto &v : offsets)
            in >> v;
        for (auto &v : sizes) {
            in >> v;
            check(bool(in) && v > 0, "invalid PLE config");
        }
        const char *packed_dir = getenv("QSTREAM_PACKED_DIR");
        if (packed_dir) {
            check(getenv("QSTREAM_VECTOR_WEIGHTS") != nullptr, "panel shards require vector weights");
            check(getenv("QSTREAM_BLOCK") == nullptr || getenv("QSTREAM_MAPPED_BLOCK") != nullptr,
                  "panel shards require a mapped block cache");
            check(getenv("QSTREAM_BLOCK") != nullptr || !getenv("QSTREAM_SLOTS") ||
                      std::stoi(getenv("QSTREAM_SLOTS")) > 0,
                  "panel shards require a cache");
            std::ifstream marker(string(packed_dir) + "/layout.txt");
            string tag;
            int stride, layers, experts;
            check((marker >> tag >> stride >> layers >> experts) && tag == "qstream-q2-panels-v1" &&
                      stride == PANEL_EXPERT && layers == 40 && experts == EXPERTS,
                  "incomplete or incompatible panel pack");
        }
        string dir = packed_dir ? string(packed_dir) : root + "/experts-htp-tiled";
        const bool random_experts = getenv("QSTREAM_RANDOM_EXPERTS") != nullptr;
        for (int i = 0; i < 40; ++i) {
            char path[64];
            snprintf(path, sizeof path, "/layer_%03d.%s", i, packed_dir ? "qsp" : "bin");
            files[i] = open((dir + path).c_str(), O_RDONLY);
            check(files[i] >= 0 && !fstat(files[i], &st) &&
                      st.st_size == (off_t)(packed_dir ? PANEL_EXPERT : EXPERT_BYTES) * EXPERTS,
                  "bad layer shard");
            if (random_experts) {
                int rc = posix_fadvise(files[i], 0, 0, POSIX_FADV_RANDOM);
                if (rc)
                    fprintf(stderr, "expert access hint for layer %d failed: %d\n", i, rc);
            }
        }
        remote_rpc_control_unsigned_module cfg{3, 1};
        check(!remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &cfg, sizeof cfg), "DSP session");
        check(!qstream_open(qstream_URI "&_dom=cdsp", &handle), "DSP open");
        if (const char *power = getenv("QSTREAM_DSP_POWER")) {
            int mode = !strcmp(power, "awake") ? 1 : !strcmp(power, "burst") ? 2 : 0;
            check(mode != 0, "unknown DSP power mode");
            int rc = qstream_power_mode(handle, mode);
            fprintf(stderr, "dsp_power mode=%s rc=%d\n", power, rc);
            check(!rc, "DSP power vote");
        }
        request_latency();
        if (getenv("QSTREAM_FAST_ACTIVATIONS"))
            check(!qstream_fast_activations(handle, 1), "DSP activation table");
        if (const char *v = getenv("QSTREAM_BLOCK"))
            block = std::make_unique<BlockCache>(std::stoi(v));
        if (getenv("QSTREAM_FD_REUSE")) {
            int reused = 0;
            check(block && getenv("QSTREAM_FD_OVERLAP") && !qstream_fd_reuse(handle, 1, &reused), "DSP FD reuse setup");
        }
        const bool queue = getenv("QSTREAM_GROUP_QUEUE") != nullptr;
        if (block && (queue || profile))
            check(!qstream_expert_options(handle, queue, profile), "DSP expert options");
        const int panel_flags = (getenv("QSTREAM_PANEL_TRIPLES") ? PANEL_TRIPLES : 0) |
                                (getenv("QSTREAM_PANEL_PAIRDOT") ? PANEL_PAIRDOT : 0) |
                                (getenv("QSTREAM_GPU_EXPERTS") ? PANEL_GPU_SPLIT : 0) |
                                (getenv("QSTREAM_SERIAL_PAIR") ? PANEL_SERIAL_PAIR : 0);
        if (panel_flags || getenv("QSTREAM_PARALLEL_MERGE"))
            check(!qstream_panel_options(handle, panel_flags,
                                         getenv("QSTREAM_PARALLEL_MERGE") != nullptr), "DSP panel options");
        if (getenv("QSTREAM_PANEL_STREAM"))
            check(!qstream_panel_stream(handle), "DSP continuous panel stream setup");
        else if (getenv("QSTREAM_PANEL_DMA"))
            check(!qstream_panel_dma(handle), "DSP VTCM setup");
        if (getenv("QSTREAM_DSP_QUEUE")) {
            check(bool(block), "DSP queue needs block backend");
            block->open_channel(handle);
        }
        if (getenv("QSTREAM_DSP_DENSE"))
            dsp_dense = std::make_unique<DspDense>(handle);
        if (getenv("QSTREAM_HMX")) {
            hmx = std::make_unique<HmxProjection>(handle);
            hmx_projection = hmx.get();
        }
        if (getenv("QSTREAM_VOCAB_BATCH"))
            vocabulary = std::make_unique<FourRowQ4>();
        if (getenv("QSTREAM_OVERLAP"))
            worker = std::make_unique<ExpertWorker>();
        if (auto *value = getenv("QSTREAM_VERIFY_SPIN_US")) {
            verify_spin_us = std::stoi(value);
            check(worker && verify_spin_us >= 0 && verify_spin_us <= 5000, "invalid verify spin time");
        }
        check(!adaptive_wait || (worker && verify_spin_us > 0), "adaptive wait requires a spin budget");
        prefill_head_ahead = getenv("QSTREAM_PREFILL_HEAD_AHEAD") != nullptr;
        tiled_prediction = getenv("QSTREAM_TILED_PREDICTION") != nullptr;
        if (getenv("QSTREAM_OVERLAP_PLE")) {
            check(!parallel_ple, "choose only one PLE read strategy");
            ple_worker = std::make_unique<ExpertWorker>();
        }
        vector_state = getenv("QSTREAM_NEON_STATE") != nullptr;
        const char *capacity = getenv("QSTREAM_SLOTS");
        if (!block && (!capacity || std::stoi(capacity) > 0))
            cache = std::make_unique<PackedCache>(capacity ? std::stoi(capacity) : 48);
        upload = (uint8_t *)rpcmem_alloc_def(EXPERT_BYTES * TOP);
        check(upload, "DSP shared memory");
    }
    void stats(const char *phase) const {
        if (split) split->report(phase);
        if (!profile && draft) draft->print_path();
        if (profile) {
            if (draft) draft->stats(phase);
            fprintf(stderr, "%s candidate_tiles routes=%zu pairs=%zu\n", phase, route_tile_calls.load(), direct_pair_calls.load());
            if (const char *rows = getenv("QSTREAM_EXPERT_ROWS"))
                fprintf(stderr, "%s expert_rpc_rows=%s serial_pair=%d\n", phase, rows, getenv("QSTREAM_SERIAL_PAIR") != nullptr);
            fprintf(stderr, "%s block_pack inputs=%zu q2=%zu\n", phase, pack_calls.load(), q2_tile_calls.load());
            if (layer_pack) fprintf(stderr, "%s layer_pack saved=%zu\n",phase,pack_teams_saved.load());
            fprintf(stderr, "%s packed_i8mm predictions=%zu matrices=%zu\n", phase,
                    packed_predictions.load(), packed_matrices.load());
            fprintf(stderr, "%s candidate_projections calls=%zu weight=%d weighted=%zu i8mm=%zu\n", phase, projection_count,
                    projection_weight, weighted_projections.load(std::memory_order_relaxed),
                    i8mm_calls.load(std::memory_order_relaxed));
            fprintf(stderr, "%s layer_teams q4=%zu q2=%zu saved=%zu\n", phase,
                    reuse_q4_teams.load(), reuse_q2_teams.load(), reuse_saved_teams.load());
            fprintf(stderr, "%s exposed_s load=%.5f rpc=%.5f\n", phase, exposed_read_s, exposed_rpc_s);
            fprintf(stderr, "%s process_read_bytes=%llu\n", phase, storage_read_bytes("/proc/self/io"));
            fprintf(stderr, "%s ple_advice spans=%zu failed=%zu time_s=%.6f\n", phase,
                    ple_advice_count, ple_advice_errors, ple_advice_s);
            fprintf(stderr, "%s ple_io bytes=%llu major=%ld lookup_s=%.6f gather_s=%.6f\n", phase,
                    ple_read_bytes, ple_major_faults, ple_lookup_s, ple_gather_s);
            rusage usage{};
            if (!getrusage(RUSAGE_SELF, &usage)) {
                fprintf(stderr, "%s switches voluntary=%ld involuntary=%ld\n", phase, usage.ru_nvcsw, usage.ru_nivcsw);
                fprintf(stderr, "%s faults minor=%ld major=%ld\n", phase, usage.ru_minflt, usage.ru_majflt);
                fprintf(stderr, "%s cpu_s user=%.6f sys=%.6f\n", phase,
                        usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1.e-6,
                        usage.ru_stime.tv_sec + usage.ru_stime.tv_usec * 1.e-6);
            }
        }
        if (profile && block) {
            block->report(phase);
            int64 details[11];
            if (!qstream_expert_detail(handle, details, 11)) {
                fprintf(stderr, "%s expert_dsp_us setup=%lld workers=%lld merge=%lld\n", phase,
                        (long long)details[0], (long long)details[1], (long long)details[2]);
                fprintf(stderr, "%s expert_rows", phase);
                for (int i = 1; i <= 8; ++i) fprintf(stderr, " r%d=%lld", i, (long long)details[i+2]);
                fprintf(stderr, "\n");
            }
        }
        if (profile)
            fprintf(stderr, "%s detail_s route=%.5f shared_cpu=%.5f join=%.5f worker_tail=%.5f cpu_tail=%.5f "
                    "qkv_gate=%.5f gdn_after_qkv=%.5f gqa=%.5f commit=%.5f\n",
                    phase, route_s, shared_s, join_s, worker_tail_s, cpu_tail_s, qkv_s, gdn_s, gqa_s, commit_s);
        if (profile && vocabulary)
            fprintf(stderr, "%s head_pack ahead=%d calls=%d rows=%d pack_s=%.6f max_s=%.6f\n",
                    phase, int(prefill_head_ahead), vocabulary->pack_calls(), vocabulary->packed_rows(),
                    vocabulary->pack_seconds(), vocabulary->max_pack_seconds());
        if (profile && worker) {
            const auto &h = handoff;
            fprintf(stderr, "%s verify_handoff spin_us=%d calls=%d polled=%d submit_s=%.6f start_s=%.6f "
                    "resume_s=%.6f max_us=%.1f over100=%d over1000=%d slow_s=%.6f\n",
                    phase, verify_spin_us, h.calls, h.polled, h.submit, h.start, h.resume,
                    h.longest * 1e6, h.slow, h.stalled, h.slow_s);
        }
        if (profile && adaptive_wait)
            fprintf(stderr, "%s adaptive_wait windows=%d spins=%d left=%d\n", phase, spin_windows, spin_calls, spin_left);
        if (profile && fused_hc)
            fprintf(stderr, "%s fused_hc calls=%llu\n", phase, (unsigned long long)fused_mixes);
        if (profile && (parallel_hc || parallel_conv))
            fprintf(stderr, "%s parallel_cpu hc=%llu conv=%llu\n", phase,
                    (unsigned long long)parallel_mixes, (unsigned long long)parallel_convolutions);
        if (profile && (journal_conv || four_gdn))
            fprintf(stderr, "%s gdn_journal saved=%llu restored=%llu four=%llu\n", phase,
                    (unsigned long long)saved_slots, (unsigned long long)restored_slots,
                    (unsigned long long)four_blocks);
        if (profile && block_gdn)
            fprintf(stderr, "%s linear_block_s prepare=%.6f conv=%.6f recur_norm=%.6f output=%.6f\n",
                    phase, gdn_prepare_s, gdn_conv_s, gdn_recur_s, gdn_output_s);
        if (profile && measure_hot) {
            for (size_t j = 0; j < hot_stats.size(); ++j) {
                const auto &v = hot_stats[j];
                fprintf(stderr, "%s hot_rank%d layers=%d predicted=%d hits=%d first=%d demand=%d first_demand=%d predict_s=%.6f\n",
                        phase, hot_sizes[j], hot_layers, v.predicted, v.hits, v.first, hot_total, hot_first, hot_seconds);
            }
        }
        if (profile && (lookahead_eval || lookahead_prefetch)) {
            fprintf(stderr, "%s lookahead_predictor_s=%.5f\n", phase, lookahead_predict_s);
        }
        if (profile && lookahead_eval) {
            for (int l = 1; l < 40; ++l) {
                if (!lookahead_rows[l]) continue;
                const double rows = double(lookahead_rows[l]);
                fprintf(stderr, "%s lookahead_layer=%d rows=%llu recall8=%.4f recall16=%.4f recall32=%.4f\n",
                        phase, l, (unsigned long long)lookahead_rows[l],
                        double(lookahead_hit8[l]) / (rows * TOP),
                        double(lookahead_hit16[l]) / (rows * TOP),
                        double(lookahead_hit32[l]) / (rows * TOP));
            }
        }
        if (profile)
            fprintf(stderr,
                    "%s stages_s embedding=%.4f attn_mix=%.4f attention=%.4f expert_mix=%.4f experts=%.4f "
                    "head=%.4f\n",
                    phase, phase_seconds[Embedding], phase_seconds[AttentionMix], phase_seconds[Attention],
                    phase_seconds[ExpertMix], phase_seconds[Experts], phase_seconds[Head]);

        int power[4];
        int64 timing[8]{};
        const bool tiles = !qstream_stats(handle, power, 4, timing, 8);
        if (tiles) fprintf(stderr, "%s fd_tiles reused=%lld pending=%lld\n", phase,
                           (long long)timing[6], (long long)timing[7]);
        const bool extended = tiles || !qstream_stats(handle, power, 4, timing, 6);
        if (extended || !qstream_stats(handle, power, 4, timing, 3)) {
            if (extended && profile && getenv("QSTREAM_FD_BLOCK"))
                fprintf(stderr, "%s fd_us map=%lld invalidate=%lld release=%lld\n", phase,
                        (long long)timing[3], (long long)timing[4], (long long)timing[5]);
            fprintf(stderr, "%s hvx=%d dcvs=%d core=%d bus=%d calls=%lld weight_us=%lld math_us=%lld\n", phase,
                    power[0], power[1], power[2], power[3], (long long)timing[0], (long long)timing[1],
                    (long long)timing[2]);
        }
    }
    ~Engine() {
        ple_worker.reset();
        hmx_projection = nullptr;
        hmx.reset();
        dsp_dense.reset();
        if (getenv("QSTREAM_FD_REUSE")) {
            int reused = 0;
            int rc = qstream_fd_reuse(handle, 0, &reused);
            fprintf(stderr, "fd_reuse pairs=%d release_rc=%d\n", reused, rc);
        }
        block.reset();
        if (cache) {
            cache->report();
            cache.reset();
        }
        rpcmem_free(upload);
        if (qos_enabled) {
            remote_rpc_control_latency disable{RPC_DISABLE_QOS, 0};
            int rc = remote_handle64_control(handle, DSPRPC_CONTROL_LATENCY, &disable, sizeof disable);
            fprintf(stderr, "rpc_qos disable_rc=%d\n", rc);
        }
        qstream_close(handle);
        for (int fd : files)
            close(fd);
        munmap(mapping, length);
    }
    std::unique_ptr<Draft> draft;
    void load_draft(const string &path, const string &index) {
        draft = std::make_unique<Draft>(path, index, t("token_embd.weight"), t("output.weight"));
        if (getenv("QSTREAM_BATCH_DRAFT_HEAD")) {
            if (!vocabulary)
                vocabulary = std::make_unique<FourRowQ4>();
            draft->set_batch_head(vocabulary.get());
        }
    }
    struct Frame {
        Vec features;
        std::array<State, 40> recurrent;
        std::array<DeltaUpdate, 40> updates;
        Vec overwritten_history;
        std::array<int, 2> previous;
    };
    struct Batch {
        int start;
        std::vector<Frame> frame;
        std::vector<int> outputs;
    };
    // A tile owns 128 channels across every candidate, including all three
    // ring slots. Journal storage is allocated before starting the team.
    void convolve_block(BatchRows &qkv, State &state, int layer, const float *filter, Batch &b, bool verify) {
        ++parallel_convolutions;
        constexpr int width = 8192, tile = 128;
        const int n = int(qkv.size());
        state.conv.resize(3 * width);
        if (verify && journal_conv) {
            size_t need = size_t(n - 1) * width;
            if (conv_undo[layer].size() < need) conv_undo[layer].resize(need);
            saved_slots += n - 1;
        }
        if (verify) {
            for (int i = 0; i + 1 < n; ++i) {
                if (!journal_conv) b.frame[i].recurrent[layer].conv.resize(3 * width);
                if (i > 0) {
                    auto &u = b.frame[i].updates[layer];
                    u.keys.resize(2048);
                    u.residual.resize(4096);
                }
            }
        }
#pragma omp parallel for schedule(static, 1)
        for (int t = 0; t < width / tile; ++t) {
            const int first = t * tile;
            for (int i = 0; i < n; ++i) {
                const int slot = (b.start + i) % 3;
                // The anchor is always committed. Save the slot BEFORE the
                // speculative write. Undo from the end on a partial accept.
                if (verify && journal_conv && i > 0)
                    memcpy(conv_undo[layer].data() + (i - 1) * width + first,
                           state.conv.data() + slot * width + first, tile * sizeof(float));
                float *x = qkv[i].data();
                for (int j = first; j < first + tile; ++j) {
                    float cur = x[j], v = cur * filter[4 * j + 3];
                    for (int k = 0; k < 3; ++k)
                        v += filter[4 * j + k] * state.conv[((slot + k) % 3) * width + j];
                    state.conv[slot * width + j] = cur;
                    x[j] = silu(v);
                }
                if (first < 4096)
                    norm(x + first, tile, nullptr, false);
                if (verify && i + 1 < n) {
                    auto &frame = b.frame[i];
                    for (int k = 0; !journal_conv && k < 3; ++k) {
                        int off = k * width + first;
                        memcpy(frame.recurrent[layer].conv.data() + off, state.conv.data() + off, tile * sizeof(float));
                    }
                    if (i > 0 && first >= 2048 && first < 4096)
                        memcpy(frame.updates[layer].keys.data() + (first - 2048), x + first, tile * sizeof(float));
                }
            }
        }
    }
    // A value row occupies 512 bytes. Apply every candidate in sequence before
    // moving to the next row, keeping recurrent state hot across the block.
    BatchRows linear_block(const string &p, int layer, const BatchRows &x, BatchRows &qkv, const BatchRows &z,
                           Batch &b, bool verify) {
        auto start_gdn = stamp();
        int n = x.size();
        State &state = states[layer];
        const float *filter = (const float *)t(p + "ssm_conv1d.weight").data;
        Vec bias = vector(p + "ssm_dt.bias"), decay = vector(p + "ssm_a"),
            gamma = vector(p + "ssm_norm.weight");
        auto alpha = project_rows(t(p + "ssm_alpha.weight"), x);
        auto beta = project_rows(t(p + "ssm_beta.weight"), x);
        state.delta.resize(32 * 128 * 128);
        if (verify) {
            b.frame.front().recurrent[layer].delta.swap(spare_delta[layer]);
            b.frame.front().recurrent[layer].delta.resize(state.delta.size());
        }
        BatchRows output(n, Vec(4096));
        auto prepared = stamp();
        if (parallel_conv)
            convolve_block(qkv, state, layer, filter, b, verify);
        for (int i = 0; i < n; ++i) {
            DeltaUpdate *journal = verify && i > 0 && i + 1 < n ? &b.frame[i].updates[layer] : nullptr;
            if (!parallel_conv) {
                convolve(qkv[i], state, b.start + i, filter, journal);
                if (verify && i + 1 < n)
                    b.frame[i].recurrent[layer].conv = state.conv;
            }
            for (int h = 0; h < 32; ++h) {
                float a = alpha[i][h] + bias[h];
                alpha[i][h] = std::exp(decay[h] * (std::max(a, 0.f) + std::log1p(std::exp(-std::abs(a)))));
                beta[i][h] = sigmoid(beta[i][h]);
                if (journal)
                    journal->forget[h] = alpha[i][h];
            }
        }
        auto convolved = stamp();
        const bool interleave = four_gdn && vector_state;
        if (interleave) ++four_blocks;
#pragma omp parallel for schedule(static)
        for (int h = 0; h < 32; ++h) {
            const size_t head_offset = size_t(h) * 128 * 128;
            auto apply_update = [&](int i, int local_row) {
                const int j = h * 128 + local_row;
                float *row = state.delta.data() + j * 128;
                const float *q = qkv[i].data() + (h % 16) * 128;
                float *saved =
                    verify && i > 0 && i + 1 < n ? &b.frame[i].updates[layer].residual[j] : nullptr;
                output[i][j] = update_row(row, q, q + 2048, qkv[i][4096 + j], alpha[i][h], beta[i][h], saved);
            };
            if (interleave) {
                // Each row keeps its own 32-step FMA chain. Four independent
                // chains share q/k loads and retain the original reductions.
                for (int j = h * 128; j < (h + 1) * 128; j += 4) {
                    float *base = state.delta.data() + j * 128;
                    for (int i = 0; i < n; ++i) {
                        const float *q = qkv[i].data() + (h % 16) * 128;
                        const float *key = q + 2048;
                        const float forget = alpha[i][h];
                        float32x4_t dot[4]{};
                        for (int k = 0; k < 128; k += 4) {
                            auto key4 = vld1q_f32(key + k);
#pragma clang loop unroll(full)
                            for (int a = 0; a < 4; ++a)
                                dot[a] = vfmaq_f32(dot[a], vld1q_f32(base + a * 128 + k), key4);
                        }
                        float residual[4];
#pragma clang loop unroll(full)
                        for (int a = 0; a < 4; ++a) {
                            residual[a] = beta[i][h] * (qkv[i][4096 + j + a] - forget * vaddvq_f32(dot[a]));
                            dot[a] = vdupq_n_f32(0);
                        }
                        if (verify && i > 0 && i + 1 < n)
                            vst1q_f32(b.frame[i].updates[layer].residual.data() + j, vld1q_f32(residual));
                        for (int k = 0; k < 128; k += 4) {
                            auto key4 = vld1q_f32(key + k), query4 = vld1q_f32(q + k);
#pragma clang loop unroll(full)
                            for (int a = 0; a < 4; ++a) {
                                float *row = base + a * 128 + k;
                                auto value = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(row), forget), key4, residual[a]);
                                vst1q_f32(row, value);
                                dot[a] = vfmaq_f32(dot[a], value, query4);
                            }
                        }
                        for (int a = 0; a < 4; ++a)
                            output[i][j + a] = vaddvq_f32(dot[a]) * 0.08838834765f;
                        if (verify && i == 0)
                            memcpy(b.frame[0].recurrent[layer].delta.data() + j * 128,
                                   base, 4 * 128 * sizeof(float));
                    }
                }
            } else if (bulk_gdn) {
                // Each state row still observes candidates in the original order,
                // so the recurrence and floating-point operation order are exact.
                // Candidate-major traversal makes each q/k/v activation contiguous
                // in the inner loop and turns the i==0 rollback save into one copy.
                for (int i = 0; i < n; ++i) {
                    for (int local_row = 0; local_row < 128; ++local_row)
                        apply_update(i, local_row);
                    if (verify && i == 0)
                        memcpy(b.frame[0].recurrent[layer].delta.data() + head_offset,
                               state.delta.data() + head_offset, 128 * 128 * sizeof(float));
                }
            } else {
                for (int local_row = 0; local_row < 128; ++local_row) {
                    const int j = h * 128 + local_row;
                    for (int i = 0; i < n; ++i) {
                        apply_update(i, local_row);
                        if (verify && i == 0)
                            memcpy(b.frame[0].recurrent[layer].delta.data() + j * 128,
                                   state.delta.data() + j * 128, 128 * sizeof(float));
                    }
                }
            }
            for (int i = 0; i < n; ++i) {
                norm(output[i].data() + h * 128, 128, gamma.data());
                for (int j = h * 128; j < (h + 1) * 128; ++j)
                    output[i][j] *= sigmoid(z[i][j]);
            }
        }
        auto recurrent = stamp();
        auto out = projections(output)(t(p + "ssm_out.weight"));
        if (profile) {
            gdn_prepare_s += elapsed(start_gdn, prepared);
            gdn_conv_s += elapsed(prepared, convolved);
            gdn_recur_s += elapsed(convolved, recurrent);
            gdn_output_s += elapsed(recurrent, stamp());
        }
        return out;
    }
    struct Prepared {
        BatchRows hidden, ple;
        std::array<int, 2> history;
        double work = 0;
    };
    Prepared prepare_chunk(const std::vector<int> &ids, size_t first, size_t end) {
        auto begin = Clock::now();
        Prepared result;
        std::array<int, 2> hist{248044,248044};
        if (first) hist[0] = ids[first-1];
        if (first > 1 && hist[0] != 248044) hist[1] = ids[first-2];
        std::vector<PleIndices> rows;
        for (size_t i = first; i < end; ++i) {
            rows.push_back(ple_indices(ids[i], hist));
            hist = {ids[i], ids[i] == 248044 ? 248044 : hist[0]};
        }
        if (advise_ple) advise_rows(rows);
        for (size_t i = first; i < end; ++i) {
            Vec e = t("token_embd.weight").row(ids[i]);
            Vec h(4 * HIDDEN);
            for (int j = 0; j < 4; ++j) std::copy(e.begin(), e.end(), h.begin()+j*HIDDEN);
            result.hidden.emplace_back(std::move(h));
            result.ple.emplace_back(ple_embedding(rows[i-first]));
        }
        result.history = hist;
        result.work = std::chrono::duration<double>(Clock::now()-begin).count();
        return result;
    }
    Batch forward(const std::vector<int> &ids, bool verify, bool need_logits, Prepared *prep=nullptr,
                  PrefillPacer *pacer=nullptr) {
        auto checkpoint = profile ? Clock::now() : Clock::time_point{};
        const int start = position, n = int(ids.size());
        check(n > 0 && n <= context_limit - start, "unsupported target context");
        Batch b{start, std::vector<Frame>(n), std::vector<int>(n, -1)};
        BatchRows hidden = prep ? std::move(prep->hidden) : BatchRows(n, Vec(4 * HIDDEN));
        std::vector<std::array<int, 32>> predicted_next(n);
        bool have_prediction = false;
        const bool pack_head = prefill_head_ahead && !verify && start == 0 && n > 8 && vocabulary && worker;
        const bool rank_hot = measure_hot && !verify && start == 0 && n > 8;
        std::vector<int> ranked;
        // Only token IDs enter the hash. Snapshot rollback state on the caller,
        // and keep convolution history and all projections on the caller too.
        BatchRows embeddings = prep ? std::move(prep->ple) : BatchRows(n);
        std::vector<PleIndices> ple_rows(n);
        if (prep) previous = prep->history;
        else for (int i = 0; i < n; ++i) {
            ple_rows[i] = ple_indices(ids[i], previous);
            previous[1] = ids[i] == 248044 ? 248044 : previous[0];
            previous[0] = ids[i];
            if (verify && i + 1 < n)
                b.frame[i].previous = previous;
        }
        if (!prep && advise_ple) {
            auto begin = stamp();
            auto bytes = profile ? storage_read_bytes("/proc/thread-self/io") : 0;
            advise_rows(ple_rows);
            if (profile) {
                auto end = storage_read_bytes("/proc/thread-self/io");
                if (end >= bytes)
                    ple_read_bytes += end - bytes;
                ple_advice_s += elapsed(begin, stamp());
            }
        }
        double gather_s = 0;
        unsigned long long gather_bytes = 0;
        long gather_faults = 0;
        auto gather = [&] {
            const char *io = "/proc/thread-self/io";
            auto bytes = profile ? storage_read_bytes(io) : 0;
            rusage before{}, after{};
            bool measured = profile && !getrusage(RUSAGE_THREAD, &before);
            auto begin = stamp();
            if (parallel_ple && n > 1) {
                std::vector<std::exception_ptr> errors(n);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) {
                    try {
                        embeddings[i] = ple_embedding(ple_rows[i]);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                }
                for (const auto &error : errors)
                    if (error)
                        std::rethrow_exception(error);
            } else {
                for (int i = 0; i < n; ++i)
                    embeddings[i] = ple_embedding(ple_rows[i]);
            }
            if (profile) {
                gather_s = elapsed(begin, stamp());
                auto end = storage_read_bytes(io);
                if (end >= bytes)
                    gather_bytes = end - bytes;
                if (measured && !getrusage(RUSAGE_THREAD, &after))
                    gather_faults = after.ru_majflt - before.ru_majflt;
            }
        };
        // Drain before any captured stack object can unwind on a layer-0 error.
        struct PendingRead {
            ExpertWorker *active = nullptr;
            void wait() {
                auto *w = active;
                active = nullptr;
                w->wait();
            }
            ~PendingRead() {
                if (active) {
                    try { wait(); } catch (...) { /* preserve the layer error */ }
                }
            }
        } pending;
        if (!prep && ple_worker) {
            ple_worker->submit(gather);
            pending.active = ple_worker.get();
        }
        if (!prep) for (int i = 0; i < n; ++i) {
            Vec e = t("token_embd.weight").row(ids[i]);
            for (int j = 0; j < 4; ++j)
                std::copy(e.begin(), e.end(), hidden[i].begin() + j * HIDDEN);
        }
        finish_stage(Embedding, checkpoint);
        for (int l = 0; l < 40; ++l) {
            string p = "blk." + std::to_string(l) + ".";
            bool tap = draft && std::find(draft->layers.begin(), draft->layers.end(), l) != draft->layers.end();
            BatchRows inject;
            for (int i = 0; i < n; ++i) {
                Vec &h = hidden[i];
                if (tap) {
                    auto &features = b.frame[i].features;
                    size_t base = features.size();
                    features.resize(base + HIDDEN);
                    for (int j = 0; j < 4 * HIDDEN; ++j)
                        features[base + j % HIDDEN] += 0.25f * h[j];
                }
            }
            if (l == 1) {
                auto lookup_start = stamp();
                if (!prep && ple_worker)
                    pending.wait();
                else if (!prep)
                    gather();
                if (profile) {
                    ple_lookup_s += elapsed(lookup_start, stamp());
                    ple_gather_s += gather_s;
                    ple_read_bytes += gather_bytes;
                    ple_major_faults += gather_faults;
                }
                BatchRows keys, values;
                if (block_ple && n > 1) {
                    keys = project_rows(t(p + "ple_key.weight"), embeddings);
                    values = project_rows(t(p + "ple_value.weight"), embeddings);
                }
                for (int i = 0; i < n; ++i) {
                    position = start + i;
                    if (verify)
                        b.frame[i].overwritten_history = std::move(ple_history[position % 10]);
                    if (keys.empty()) {
                        auto key = proj(p + "ple_key", embeddings[i]);
                        ple_apply(p, key, proj(p + "ple_value", embeddings[i]), hidden[i]);
                    } else
                        ple_apply(p, keys[i], values[i], hidden[i]);
                }
            }
            auto x = mixes(p + "hc_attn", hidden, inject);
            finish_stage(AttentionMix, checkpoint);
            BatchRows qkv, z;
            auto att_begin = stamp();
            if (l % 4 != 3) {
                const auto &wq = t(p + "attn_qkv.weight"), &wg = t(p + "attn_gate.weight");
                if (dsp_dense && n <= 8) {
                    qkv = dsp_dense->apply(wq, x);
                    z = dsp_dense->apply(wg, x);
                } else if (block_q4 && n > 8 && wq.kind == 2 && wg.kind == 2) {
                    LayerInput input(x, uses_pairs(wq) && uses_pairs(wg));
                    qkv = input.project(wq);
                    z = input.project(wg);
                } else if (block_q4 && n > 1 && wq.kind == 2 && wg.kind == 2) {
                    CandidateBlockInput input(x, uses_pairs(wq) && uses_pairs(wg));
                    qkv = input.project(wq);
                    z = input.project(wg);
                } else {
                    qkv = project_rows(wq, x);
                    z = project_rows(wg, x);
                }
            }
            auto after_qkv = stamp();
            if (l % 4 == 3) {
                auto out = attention_block(p, x, states[l], start);
                for (int i = 0; i < n; ++i)
                    combine(hidden[i], out[i], inject[i]);
            } else if (block_gdn && n > 1) {
                auto out = linear_block(p, l, x, qkv, z, b, verify);
                for (int i = 0; i < n; ++i)
                    combine(hidden[i], out[i], inject[i]);
            } else
                for (int i = 0; i < n; ++i) {
                    position = start + i;
                    DeltaUpdate *journal = verify && i > 0 && i + 1 < n ? &b.frame[i].updates[l] : nullptr;
                    Vec a = linear(p, x[i], states[l], std::move(qkv[i]), std::move(z[i]), journal);
                    if (verify && i + 1 < n) {
                        b.frame[i].recurrent[l].conv = states[l].conv;
                        if (i == 0) {
                            b.frame[i].recurrent[l].delta.swap(spare_delta[l]);
                            b.frame[i].recurrent[l].delta = states[l].delta;
                        }
                    }
                    combine(hidden[i], a, inject[i]);
                }
            if (profile) {
                if (l % 4 == 3)
                    gqa_s += elapsed(att_begin, stamp());
                else {
                    qkv_s += elapsed(att_begin, after_qkv);
                    gdn_s += elapsed(after_qkv, stamp());
                }
            }
            finish_stage(Attention, checkpoint);
            auto routed = mixes(p + "hc_ffn", hidden, inject);
            finish_stage(ExpertMix, checkpoint);
            if (block) {
                std::vector<Route> routes;
                auto route_scores = route_projection(t(p + "ffn_gate_inp.weight"), routed);
                for (const Vec &scores : route_scores) {
                    std::array<int, EXPERTS> ids;
                    std::iota(ids.begin(), ids.end(), 0);
                    std::partial_sort(ids.begin(), ids.begin() + TOP, ids.end(),
                                      [&](int a, int b) { return scores[a] > scores[b]; });
                    Route r;
                    float sum = 0;
                    for (int j = 0; j < TOP; ++j) {
                        r.ids[j] = ids[j];
                        sum += r.probability[j] = std::exp(scores[ids[j]] - scores[ids[0]]);
                    }
                    for (auto &v : r.probability)
                        v /= sum;
                    routes.push_back(r);
                }
                if (rank_hot && l) {
                    std::array<bool, EXPERTS> any{}, first{};
                    for (int i = 0; i < n; ++i) for (int e : routes[i].ids) {
                        any[e] = true;
                        if (i < 8) first[e] = true;
                    }
                    ++hot_layers;
                    hot_total += std::count(any.begin(), any.end(), true);
                    hot_first += std::count(first.begin(), first.end(), true);
                    for (size_t j = 0; j < hot_stats.size(); ++j) {
                        auto &v = hot_stats[j];
                        for (int i = 0; i < std::min(int(ranked.size()), hot_sizes[j]); ++i) {
                            ++v.predicted;
                            v.hits += any[ranked[i]];
                            v.first += first[ranked[i]];
                        }
                    }
                }
                if (lookahead_eval && have_prediction) {
                    for (int i = 0; i < n; ++i) {
                        ++lookahead_rows[l];
                        for (int j = 0; j < TOP; ++j) {
                            const int expert = routes[i].ids[j];
                            for (int k = 0; k < 32; ++k) {
                                if (predicted_next[i][k] == expert) {
                                    if (k < 8) ++lookahead_hit8[l];
                                    if (k < 16) ++lookahead_hit16[l];
                                    ++lookahead_hit32[l];
                                    break;
                                }
                            }
                        }
                    }
                }
                // Keep the established single-row mode as the default. The
                // opt-in multirow mode extends it to draft verification batches
                // (one target token plus at most seven draft candidates).
                const bool prefetch_this_batch = lookahead_prefetch &&
                                                  (n == 1 || (lookahead_multirow && verify && n <= 8));
                const bool predict_next = l + 1 < 40 && (lookahead_eval || prefetch_this_batch);
                if (predict_next) {
                    const auto predict_begin = Clock::now();
                    const string next_prefix = "blk." + std::to_string(l + 1) + ".";
                    auto predicted_scores = project_rows(t(next_prefix + "ffn_gate_inp.weight"), routed);
                    for (int i = 0; i < n; ++i) {
                        std::array<int, EXPERTS> ids;
                        std::iota(ids.begin(), ids.end(), 0);
                        std::partial_sort(ids.begin(), ids.begin() + 32, ids.end(),
                                          [&](int a, int b) { return predicted_scores[i][a] > predicted_scores[i][b]; });
                        std::copy_n(ids.begin(), 32, predicted_next[i].begin());
                    }
                    lookahead_predict_s += elapsed(predict_begin, Clock::now());
                    have_prediction = true;
                    if (lookahead_prefetch && n <= 8)
                        block->prefetch(l + 1, files[l + 1], predicted_next);
                } else {
                    have_prediction = false;
                }
                BatchRows outputs, shared_rows;
                const bool adapt = verify && adaptive_wait && worker;
                auto fork = stamp();
                if (profile) route_s += elapsed(checkpoint, fork);
                Clock::time_point worker_start, worker_end, cpu_start, cpu_end;
                std::vector<BlockCache::Interval> timeline;
                BlockCache::WarmPlan next;
                auto dispatch = [&] {
                    worker_start = stamp();
                    outputs = block->forward(handle, l, files[l], routed, routes, !verify && n > 1,
                                             profile ? &timeline : nullptr, rank_hot && l < 39 ? &next : nullptr);
                    worker_end = adapt ? Clock::now() : stamp();
                };
                auto dense = [&] {
                    auto begin = cpu_start = stamp();
                    if (rank_hot && l < 39) {
                        block->prepare_next(l+1, true);
                        const auto start_rank = Clock::now();
                        const auto &gate = t("blk." + std::to_string(l+1) + ".ffn_gate_inp.weight");
                        auto logits = tiled_prediction ? route_projection(gate, routed) : project_rows(gate, routed);
                        std::array<int, EXPERTS> freq{}, order;
                        int row_index = 0;
                        for (const auto &row : logits) {
                            std::iota(order.begin(), order.end(), 0);
                            std::partial_sort(order.begin(), order.begin()+TOP, order.end(),
                                              [&](int a, int b) { return row[a] > row[b]; });
                            // One extra tile of votes for each expert predicted in the first tile.
                            // Apply the bonus once per expert, even if multiple rows select it.
                            for (int j = 0; j < TOP; ++j) {
                                auto &score = freq[order[j]];
                                if (first_bias && row_index < 8 && !score) score = 8;
                                ++score;
                            }
                            ++row_index;
                        }
                        ranked.clear();
                        for (int e = 0; e < EXPERTS; ++e) if (freq[e]) ranked.push_back(e);
                        const auto keep = std::min(size_t(hot_sizes.back()), ranked.size());
                        std::partial_sort(ranked.begin(), ranked.begin()+keep, ranked.end(), [&](int a, int b) {
                            return freq[a] == freq[b] ? a < b : freq[a] > freq[b];
                        });
                        ranked.resize(keep);
                        next.fd = files[l+1];
                        next.ids = &ranked;
                        next.ready.store(true, std::memory_order_release);
                        hot_seconds += elapsed(start_rank, Clock::now());
                        begin = stamp();
                    }
                    auto shared = projections(routed);
                    auto gates = shared(t(p + "ffn_gate_shexp.weight"));
                    auto ups = shared(t(p + "ffn_up_shexp.weight"));
                    for (int i = 0; i < n; ++i)
                        for (int j = 0; j < WIDTH; ++j)
                            gates[i][j] = silu(gates[i][j]) * ups[i][j];
                    shared_rows = projections(gates)(t(p + "ffn_down_shexp.weight"));
                    cpu_end = adapt ? Clock::now() : stamp();
                    if (profile) shared_s += elapsed(begin, cpu_end);
                    if (pack_head) {
                        vocabulary->prepare_prefix(t("output.weight"), l + 1, 40);
                        cpu_end = stamp();
                    }
                };
                bool polled = false;
                if (worker)
                    polled = worker->overlap(dispatch, dense, verify && (!adapt || spin_left) ? verify_spin_us : 0);
                else {
                    dispatch();
                    dense();
                }
                const auto resumed = adapt ? Clock::now() : stamp();
                if (adapt) {
                    // Charge only time after BOTH branches finished. Do not react to slow I/O.
                    if (spin_left) { --spin_left; ++spin_calls; }
                    if (!spin_left && elapsed(std::max(cpu_end, worker_end), resumed) > 0.001) {
                        spin_left = 40;
                        ++spin_windows;
                    }
                }
                if (profile && worker) {
                    if (verify) {
                        auto &h = handoff;
                        const double gap = elapsed(std::max(cpu_end, worker_end), resumed);
                        ++h.calls;
                        h.polled += polled;
                        h.submit += elapsed(fork, cpu_start);
                        h.start += elapsed(fork, worker_start); // overlaps submission and local work
                        h.resume += gap;
                        h.longest = std::max(h.longest, gap);
                        if (gap > 0.0001) { ++h.slow; h.slow_s += gap; }
                        h.stalled += gap > 0.001;
                    }
                    for (const auto &part : timeline) {
                        auto read_start = std::max(cpu_end, part.read_begin);
                        double both = std::max(0., elapsed(std::max(read_start, part.rpc_begin),
                                                           std::min(part.read_end, part.rpc_end)));
                        exposed_read_s += std::max(0., elapsed(read_start, part.read_end) - both);
                        exposed_rpc_s += std::max(0., elapsed(std::max(cpu_end, part.rpc_begin), part.rpc_end));
                    }
                    join_s += elapsed(fork, resumed);
                    worker_tail_s += std::max(0., elapsed(cpu_end, worker_end));
                    cpu_tail_s += std::max(0., elapsed(worker_end, cpu_end));
                }
                if (rank_hot && l < 39 && !next.submitted) block->warm_next(l+1, files[l+1], ranked);
                Vec sg = vector(p + "ffn_gate_inp_shexp.weight");
                for (int i = 0; i < n; ++i) {
                    float w = sigmoid(std::inner_product(sg.begin(), sg.end(), routed[i].begin(), 0.f));
                    for (int j = 0; j < HIDDEN; ++j)
                        outputs[i][j] += w * shared_rows[i][j];
                    combine(hidden[i], outputs[i], inject[i]);
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    Vec f = experts(l, p, routed[i]);
                    combine(hidden[i], f, inject[i]);
                }
            }
            finish_stage(Experts, checkpoint);
            if (pacer) {
                pacer->tick();
                checkpoint = stamp();
            }
        }
        position = start + n;
        if (need_logits && vocabulary) {
            int first = verify ? 0 : n - 1;
            BatchRows features;
            for (int i = first; i < n; ++i)
                features.push_back(mix("output_hc", hidden[i], nullptr));
            auto tokens = vocabulary->predict(t("output.weight"), features);
            std::copy(tokens.begin(), tokens.end(), b.outputs.begin() + first);
        } else if (need_logits)
            for (int i = verify ? 0 : n - 1; i < n; ++i) {
                Vec y = proj("output", mix("output_hc", hidden[i], nullptr));
                b.outputs[i] = int(std::max_element(y.begin(), y.end()) - y.begin());
            }
        finish_stage(Head, checkpoint);
        return b;
    }
    void commit(Batch &b, int used) {
        auto begin = stamp();
        int n = int(b.frame.size());
        check(used >= 1 && used <= n, "invalid target prefix");
        if (used < n) {
            position = b.start + used;
            for (int l = 0; l < 40; ++l) {
                if (l % 4 == 3) {
                    if (q8_kv)
                        states[l].q8.truncate(position);
                    else {
                        states[l].k.resize(position * 512);
                        states[l].v.resize(position * 512);
                    }
                } else {
                    auto &state = states[l];
                    if (journal_conv && parallel_conv && block_gdn) {
                        constexpr int width = 8192;
                        for (int i = n - 1; i >= used; --i)
                            memcpy(state.conv.data() + ((b.start + i) % 3) * width,
                                   conv_undo[l].data() + (i - 1) * width, width * sizeof(float));
                        restored_slots += n - used;
                    } else {
                        state.conv = std::move(b.frame[used - 1].recurrent[l].conv);
                    }
                    state.delta.swap(b.frame[0].recurrent[l].delta);
#pragma omp parallel for schedule(static) if (used > 1)
                    for (int h = 0; h < 32; ++h)
                        for (int i = 1; i < used; ++i) {
                            const auto &u = b.frame[i].updates[l];
                            const float *key = u.keys.data() + (h % 16) * 128;
                            for (int j = 0; j < 128; ++j) {
                                float *row = state.delta.data() + h * 128 * 128 + j * 128;
                                float residual = u.residual[h * 128 + j];
                                if (vector_state) {
                                    // Use the same multiply followed by FMA as update_row().
                                    // Contracting the other product changes the restored state.
                                    for (int k = 0; k < 128; k += 4) {
                                        auto old = vmulq_n_f32(vld1q_f32(row + k), u.forget[h]);
                                        vst1q_f32(row + k, vfmaq_n_f32(old, vld1q_f32(key + k), residual));
                                    }
                                } else {
                                    for (int k = 0; k < 128; ++k)
                                        row[k] = u.forget[h] * row[k] + residual * key[k];
                                }
                            }
                        }
                }
            }
            for (int i = n - 1; i >= used; --i)
                ple_history[(b.start + i) % 10] = std::move(b.frame[i].overwritten_history);
            previous = b.frame[used - 1].previous;
        }
        if (n > 1)
            for (int l = 0; l < 40; ++l)
                if (!b.frame[0].recurrent[l].delta.empty())
                    spare_delta[l].swap(b.frame[0].recurrent[l].delta);
        if (draft)
            for (int i = 0; i < used; ++i)
                draft->commit(b.frame[i].features);
        if (profile) commit_s += elapsed(begin, stamp());
    }
    void reserve_kv() {
        for (int layer = 3; layer < 40; layer += 4) {
            if (q8_kv)
                states[layer].q8.reserve(size_t(context_limit));
            else {
                states[layer].k.reserve(size_t(context_limit) * 512);
                states[layer].v.reserve(size_t(context_limit) * 512);
            }
        }
    }
    void report_progress(size_t done, size_t total, double seconds) const {
        fprintf(stderr,
                "progress tokens=%zu total=%zu seconds=%.3f gqa_s=%.3f experts_s=%.3f "
                "peak_rss_kib=%ld mem_available_kib=%ld\n",
                done, total, seconds, gqa_s, phase_seconds[Experts], peak_rss_kib(), available_kib());
    }
};


static int benchmark_gqa_q8(int context, int repeats) {
    Vec source(size_t(context) * 512), queries(4096), reference(4096), output(4096);
    const bool grouped = getenv("QSTREAM_Q8_GROUP") != nullptr;
    uint32_t seed = 1167;
    auto fill = [&](Vec &v) {
        for (float &value : v) {
            seed = seed * 1664525u + 1013904223u;
            value = float(int(seed >> 16) - 32768) / 32768.f;
        }
    };
    fill(source);
    fill(queries);
    q8_gqa::Cache cache;
    cache.reserve(context);
    for (int t = 0; t < context; ++t)
        cache.append(source.data() + size_t(t) * 512, source.data() + size_t(t) * 512);
    fprintf(stderr, "gqa kernel=q8 context=%d group4=%d threads=%d kv_bytes=%zu peak_rss_kib=%ld mem_available_kib=%ld\n",
            context, int(grouped), omp_get_max_threads(), cache.bytes(), peak_rss_kib(), available_kib());
    std::fill(reference.begin(), reference.end(), 0.f);
#pragma omp parallel for schedule(static)
    for (int head = 0; head < 16; ++head)
        gqa_head(queries.data() + head * 256, source.data(), source.data(), context, head,
                 reference.data() + head * 256);
    auto calculate = [&]() {
        if (grouped) {
#pragma omp parallel for schedule(static)
            for (int group = 0; group < 4; ++group) {
                const int head = group * 4;
                q8_gqa::Head q[4] = {q8_gqa::pack(queries.data() + (head + 0) * 256),
                                     q8_gqa::pack(queries.data() + (head + 1) * 256),
                                     q8_gqa::pack(queries.data() + (head + 2) * 256),
                                     q8_gqa::pack(queries.data() + (head + 3) * 256)};
                q8_gqa::group4(q, cache, context, group / 2, output.data() + head * 256);
            }
        } else {
#pragma omp parallel for schedule(static)
            for (int pair = 0; pair < 8; ++pair) {
                q8_gqa::Head q[2] = {q8_gqa::pack(queries.data() + pair * 512),
                                     q8_gqa::pack(queries.data() + pair * 512 + 256)};
                q8_gqa::pair(q, cache, context, pair / 4, output.data() + pair * 512);
            }
        }
    };
    calculate();
    double max_abs_error = 0, error_sq = 0, reference_sq = 0;
    for (int i = 0; i < 4096; ++i) {
        double diff = double(output[i]) - reference[i];
        max_abs_error = std::max(max_abs_error, std::abs(diff));
        error_sq += diff * diff;
        reference_sq += double(reference[i]) * reference[i];
    }
    fprintf(stderr, "gqa_compare max_abs=%.9g rel_l2=%.9g\n", max_abs_error,
            std::sqrt(error_sq / reference_sq));
    for (int run = 0; run <= repeats; ++run) {
        float checksum = 0;
        auto begin = Clock::now();
        for (int layer = 0; layer < 10; ++layer) calculate();
        auto end = Clock::now();
        checksum = std::accumulate(output.begin(), output.end(), 0.f);
        check(std::isfinite(checksum), "invalid Q8 GQA output");
        fprintf(stderr, "gqa sample=%d seconds=%.6f checksum=%.8f peak_rss_kib=%ld mem_available_kib=%ld\n",
                run, std::chrono::duration<double>(end - begin).count(), checksum,
                peak_rss_kib(), available_kib());
    }
    return 0;
}

static int benchmark_gqa(int context, int repeats) {
    check(context > 0 && context <= experimental_context && repeats > 0, "invalid GQA benchmark");
    std::array<State, 10> layers;
    const bool tiled = getenv("QSTREAM_TILED_GQA") != nullptr;
    const bool exact = getenv("QSTREAM_EXACT_GQA") != nullptr;
    check(!(tiled && exact), "choose one GQA experimental kernel");
    fprintf(stderr, "gqa kernel=%s\n", exact ? "exact" : tiled ? "tiled" : "reference");
    Vec sample(16384), queries(4096), output(4096);
    uint32_t seed = 1167;
    auto fill = [&](Vec &v) {
        for (float &value : v) {
            seed = seed * 1664525u + 1013904223u;
            value = float(int(seed >> 16) - 32768) / 32768.f;
        }
    };
    fill(queries);
    for (auto &layer : layers) {
        for (Vec *kv : {&layer.k, &layer.v}) {
            kv->resize(size_t(context) * 512);
            fill(sample);
            for (size_t off = 0; off < kv->size(); off += sample.size())
                std::copy_n(sample.data(), std::min(sample.size(), kv->size() - off), kv->data() + off);
        }
    }
    fprintf(stderr, "gqa context=%d layers=%zu threads=%d kv_bytes=%zu peak_rss_kib=%ld "
                    "mem_available_kib=%ld\n",
            context, layers.size(), omp_get_max_threads(), layers.size() * size_t(context) * 4096,
            peak_rss_kib(), available_kib());
    Vec reference_output(4096), tiled_output(4096);
    double max_abs_error = 0, error_sq = 0, reference_sq = 0;
    for (const auto &layer : layers) {
        std::fill(reference_output.begin(), reference_output.end(), 0.f);
#pragma omp parallel for schedule(static)
        for (int head = 0; head < 16; ++head)
            gqa_head(queries.data() + head * 256, layer.k.data(), layer.v.data(),
                     context, head, reference_output.data() + head * 256);
#pragma omp parallel for schedule(static)
        for (int pair = 0; pair < 8; ++pair) {
            if (exact)
                exact_gqa::group<2>(queries.data() + pair * 512, 256, layer.k.data(), layer.v.data(),
                                    context, pair * 2, tiled_output.data() + pair * 512);
            else
                tiled_gqa::group<2>(queries.data() + pair * 512, 256, layer.k.data(), layer.v.data(),
                                    context, pair * 2, tiled_output.data() + pair * 512);
        }
        for (int i = 0; i < 4096; ++i) {
            double diff = double(tiled_output[i]) - reference_output[i];
            max_abs_error = std::max(max_abs_error, std::abs(diff));
            error_sq += diff * diff;
            reference_sq += double(reference_output[i]) * reference_output[i];
        }
    }
    check(std::isfinite(max_abs_error) && std::isfinite(error_sq), "invalid GQA comparison");
    fprintf(stderr, "gqa_compare max_abs=%.9g rel_l2=%.9g\n", max_abs_error,
            std::sqrt(error_sq / reference_sq));
    for (int run = 0; run <= repeats; ++run) {
        float checksum = 0;
        auto begin = Clock::now();
        for (const auto &layer : layers) {
            if (tiled || exact) {
#pragma omp parallel for schedule(static)
                for (int pair = 0; pair < 8; ++pair) {
                    if (exact)
                        exact_gqa::group<2>(queries.data() + pair * 512, 256, layer.k.data(), layer.v.data(),
                                            context, pair * 2, output.data() + pair * 512);
                    else
                        tiled_gqa::group<2>(queries.data() + pair * 512, 256, layer.k.data(), layer.v.data(),
                                            context, pair * 2, output.data() + pair * 512);
                }
            } else {
                std::fill(output.begin(), output.end(), 0.f);
#pragma omp parallel for schedule(static)
                for (int head = 0; head < 16; ++head)
                    gqa_head(queries.data() + head * 256, layer.k.data(), layer.v.data(),
                             context, head, output.data() + head * 256);
            }
            checksum += std::accumulate(output.begin(), output.end(), 0.f);
        }
        auto end = Clock::now();
        check(std::isfinite(checksum), "invalid GQA output");
        fprintf(stderr, "gqa sample=%d seconds=%.6f checksum=%.8f peak_rss_kib=%ld mem_available_kib=%ld\n",
                run, std::chrono::duration<double>(end - begin).count(), checksum,
                peak_rss_kib(), available_kib());
    }
    return 0;
}

int main(int argc, char **argv) {
    try {
        int threads = getenv("QSTREAM_THREADS") ? std::stoi(getenv("QSTREAM_THREADS")) : 6;
        check(threads >= 1 && threads <= 16, "invalid CPU thread count");
        omp_set_num_threads(threads);
        if (argc == 4 && string(argv[1]) == "--bench-gqa")
            return getenv("QSTREAM_Q8_KV")
                ? benchmark_gqa_q8(std::stoi(argv[2]), std::stoi(argv[3]))
                : benchmark_gqa(std::stoi(argv[2]), std::stoi(argv[3]));
        check(argc == 5 || argc == 7,
              "usage: qstream root index.txt prompt.ids max_new [draft.gguf draft-index.txt]");
        std::ifstream f(argv[3]);
        std::vector<int> ids;
        int token;
        while (f >> token)
            ids.push_back(token);
        check(f.eof(), "invalid prompt token file");
        for (int id : ids)
            check(id >= 0 && id < 248320, "invalid prompt token");
        int n = std::stoi(argv[4]);
        const bool long_context = getenv("QSTREAM_LONG_CONTEXT") != nullptr;
        const int window = getenv("QSTREAM_WINDOW") ? std::stoi(getenv("QSTREAM_WINDOW")) : 0;
        check(window == 0 || (long_context && window >= short_context && window <= experimental_context),
              "invalid explicit context window");
        const size_t limit = window ? window : (long_context ? experimental_context : short_context);
        check(!ids.empty() && n > 0 && ids.size() <= limit && size_t(n - 1) <= limit - ids.size(),
              "unsupported context");
        const int required_context = int(ids.size() + n - 1);
        check(required_context <= short_context || argc == 5,
              "experimental long context requires target-only generation");
        auto launch = Clock::now();
        std::unique_ptr<DenseQ4Cache> dense_cache;
        if (getenv("QSTREAM_DENSE_Q4")) {
            dense_cache = std::make_unique<DenseQ4Cache>();
            dense_q4 = dense_cache.get();
        }
        std::unique_ptr<CpuPanels> panels;
        if (getenv("QSTREAM_CPU_PANELS")) {
            panels = std::make_unique<CpuPanels>();
            cpu_panels = panels.get();
        }
        GpuProjection gpu;
        if (getenv("QSTREAM_GPU_HEAD")) {
            gpu.init();
            gpu_projection = &gpu;
        }
        gpu_dense = getenv("QSTREAM_GPU_DENSE") != nullptr;
        Engine engine(argv[1], argv[2], window ? window : std::max(short_context, required_context));
        if (window) fprintf(stderr, "window=%d prompt_tokens=%zu new=%d\n", window, ids.size(), n);
        if (window || required_context > short_context)
            engine.reserve_kv();
        if (argc == 7)
            engine.load_draft(argv[5], argv[6]);
        if (auto *list = getenv("QSTREAM_COMPUTE_CPUS"))
            pin_compute_team(list, threads);
        if (auto *weight = getenv("QSTREAM_PROJECTION_WEIGHT")) {
            projection_weight = std::stoi(weight);
            check(threads == 6 && getenv("QSTREAM_COMPUTE_CPUS") && projection_weight >= 100 &&
                  projection_weight <= 175, "projection weight requires six pinned threads and 100..175");
        }
        parallel_pack = getenv("QSTREAM_PARALLEL_PACK") != nullptr;
        layer_pack = getenv("QSTREAM_LAYER_PACK") != nullptr;
        check(!layer_pack || parallel_pack, "layer pack requires parallel pack");
        route_tiles = getenv("QSTREAM_ROUTE_TILES") != nullptr;
        direct_pairs = getenv("QSTREAM_DIRECT_PAIRS") != nullptr;
        q2_tiles = getenv("QSTREAM_Q2_TILES") != nullptr;
        if (getenv("QSTREAM_PACKED_I8MM")) {
            check(has_i8mm(), "requested packed i8mm is unavailable");
            packed_i8mm = true;
        }
        if (getenv("QSTREAM_Q4_I8MM")) {
            check(has_i8mm(), "requested Q4 i8mm is unavailable");
            projection_i8mm = true;
        }
        reuse_q4_rows = getenv("QSTREAM_REUSE_Q4") != nullptr;
        reuse_q2_rows = getenv("QSTREAM_REUSE_Q2") != nullptr;
        int chunk = 8;
        if (const char *v = getenv("QSTREAM_CHUNK"))
            chunk = std::stoi(v);
        check(chunk >= 1 && chunk <= 128, "invalid prefill chunk");
        auto start = Clock::now();
        int next = -1;
        std::unique_ptr<PrefillPacer> pacer;
        if (getenv("QSTREAM_PREFILL_PACER")) pacer = std::make_unique<PrefillPacer>();
        Engine::Prepared prepared;
        std::unique_ptr<ExpertWorker> pipeline;
        double work = 0, wait = 0;
        if (getenv("QSTREAM_NEXT_CHUNK")) {
            pipeline = std::make_unique<ExpertWorker>();
            pipeline->submit([&]{ prepared = engine.prepare_chunk(ids,0,std::min(ids.size(),size_t(chunk))); });
        }
        for (size_t i = 0; i < ids.size(); i += chunk) {
            size_t end = std::min(ids.size(), i + chunk);
            std::vector<int> part(ids.begin() + i, ids.begin() + end);
            Engine::Prepared current;
            if (pipeline) {
                auto t = Clock::now();
                pipeline->wait();
                wait += std::chrono::duration<double>(Clock::now()-t).count();
                current = std::move(prepared);
                work += current.work;
                if (end < ids.size())
                    pipeline->submit([&,end]{ prepared = engine.prepare_chunk(ids,end,std::min(ids.size(),end+chunk)); });
            }
            auto batch = engine.forward(part, false, end == ids.size(), pipeline ? &current : nullptr, pacer.get());
            engine.commit(batch, part.size());
            next = batch.outputs.back();
            if (long_context) {
                if (i == 0 || end == ids.size() || end / 256 != i / 256)
                    engine.report_progress(end, ids.size(),
                                           std::chrono::duration<double>(Clock::now() - start).count());
            } else {
                fprintf(stderr, "prefill %zu/%zu\n", end, ids.size());
            }
        }
        auto first = Clock::now();
        if (pacer) pacer->report();
        if (pipeline) fprintf(stderr,"next_chunk work_s=%.6f wait_s=%.6f\n",work,wait);
        engine.stats("prefill");
        printf("%d\n", next);
        fflush(stdout);
        if (long_context)
            fprintf(stderr, "first_token_s=%.3f startup_s=%.3f peak_rss_kib=%ld\n",
                    std::chrono::duration<double>(first - launch).count(),
                    std::chrono::duration<double>(start - launch).count(), peak_rss_kib());
        int generated = 1, proposed = 0, accepted = 0, rounds = 0;
        int max_draft = 5;
        if (const char *v = getenv("QSTREAM_DRAFT_STEPS"))
            max_draft = std::stoi(v);
        check(max_draft >= 1 && max_draft <= 7, "invalid draft width");
        double draft_s = 0;
        auto *decode_pacer = getenv("QSTREAM_DECODE_PACER") ? pacer.get() : nullptr;
        while (generated < n && next != 248044 && next != 248046) {
            std::vector<int> trial{next};
            int steps = std::min(max_draft, n - generated - 1);
            if (engine.draft && steps > 0) {
                auto begin = Clock::now();
                auto guesses = engine.draft->propose(next, steps);
                draft_s += std::chrono::duration<double>(Clock::now() - begin).count();
                trial.insert(trial.end(), guesses.begin(), guesses.end());
                proposed += steps;
            }
            auto batch = engine.forward(trial, trial.size() > 1, true, nullptr, decode_pacer);
            int used = 0;
            do {
                next = batch.outputs[used++];
                printf("%d\n", next);
                fflush(stdout);
                ++generated;
                if (next == 248044 || next == 248046 || generated == n)
                    break;
            } while (used < (int)trial.size() && next == trial[used]);
            accepted += used - 1;
            ++rounds;
            engine.commit(batch, used);
        }
        fprintf(stderr, "rounds=%d proposed=%d accepted=%d draft_s=%.3f\n", rounds, proposed, accepted,
                draft_s);
        double pp = std::chrono::duration<double>(first - start).count();
        double tg = std::chrono::duration<double>(Clock::now() - first).count();
        engine.stats("complete");
        if (decode_pacer) decode_pacer->report("complete");
        if (long_context)
            fprintf(stderr, "complete peak_rss_kib=%ld mem_available_kib=%ld\n",
                    peak_rss_kib(), available_kib());
        fprintf(stderr, "prompt=%zu generated=%d prefill_s=%.3f decode_s=%.3f pp_tps=%.3f decode_tps=%.3f\n",
                ids.size(), generated, pp, tg, ids.size() / pp, (generated - 1) / tg);
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
