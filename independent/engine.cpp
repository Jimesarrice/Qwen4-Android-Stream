#include "math.hpp"
#include "sampling.hpp"
#include "cache.hpp"
#include "draft.hpp"
#include "draft-policy.hpp"
#include "block.hpp"
#include "batch.hpp"
#include "worker.hpp"
#include "dsp-dense.hpp"
#include "candidate-block.hpp"
#include "hc-q2-i8mm.hpp"
#include "hmx-q4.hpp"
#include "hmx-dense.hpp"
#include "gqa.hpp"
#include "gqa-tiled.hpp"
#include "gqa-exact.hpp"
#include "gqa-q8.hpp"
#include "gqa-q8-i8mm.hpp"
#include "gpu-gqa.hpp"
#include "prefill-pacer.hpp"
#include "memory-policy.hpp"
#include "qstream.h"
#include "platform.hpp"
#include "omp-phase.hpp"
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
    qsa::Cache qsa;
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
    const int decode_topk = getenv("QSTREAM_MOE_DECODE_TOPK") ? std::stoi(getenv("QSTREAM_MOE_DECODE_TOPK")) : TOP;
    const bool tiled_attention = getenv("QSTREAM_TILED_GQA") != nullptr;
    const bool exact_attention = getenv("QSTREAM_EXACT_GQA") != nullptr;
    const bool q8_kv = getenv("QSTREAM_Q8_KV") != nullptr;
    const bool q8_group = getenv("QSTREAM_Q8_GROUP") != nullptr;
    const bool q8_i8mm = getenv("QSTREAM_Q8_I8MM") != nullptr;
    const bool q8_vtile = getenv("QSTREAM_Q8_VTILE") != nullptr;
    const bool use_qsa = getenv("QSTREAM_QSA") != nullptr;
    const bool route_hist = getenv("QSTREAM_ROUTE_HIST") != nullptr;
    // Unsliced expert row counts, before cache scheduling and DSP group limits.
    using RouteBins = std::array<std::array<std::array<unsigned,513>,4>,40>;
    std::unique_ptr<RouteBins> route_bins = route_hist ? std::make_unique<RouteBins>() : nullptr;
    int vtile_calls = 0;
    const bool q8_two_queries = getenv("QSTREAM_Q8_TWO_QUERIES") != nullptr;
    const bool q8_fast_exp = getenv("QSTREAM_Q8_FAST_EXP") != nullptr;
    const int q8_prefetch = getenv("QSTREAM_Q8_PREFETCH") ? std::stoi(getenv("QSTREAM_Q8_PREFETCH")) : 0;
    const bool profile = getenv("QSTREAM_TIMING") != nullptr;
    const bool lookahead_eval = getenv("QSTREAM_LOOKAHEAD_EVAL") != nullptr;
    const bool lookahead_prefetch = getenv("QSTREAM_LOOKAHEAD_PREFETCH") != nullptr;
    const bool lookahead_auto = getenv("QSTREAM_LOOKAHEAD_AUTO") != nullptr;
    bool lookahead_multirow = getenv("QSTREAM_LOOKAHEAD_MULTIROW") != nullptr;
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
    double gqa_proj_s = 0, gqa_qsa_s = 0, gqa_prepare_s = 0, gqa_scan_s = 0, gqa_out_s = 0;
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
    MemoryPolicy memory_policy;
    int decode_panel_flags = 0;
    const bool auto_memory = getenv("QSTREAM_AUTO_MEMORY") != nullptr;
    const bool skip_resident_predictor = !getenv("QSTREAM_KEEP_RESIDENT_PREDICTOR");
    // Opt-in real-prefix LM-head parity check. Disabled on production requests.
    const int check_decode_head = getenv("QSTREAM_CHECK_DECODE_HEAD")
        ? std::stoi(getenv("QSTREAM_CHECK_DECODE_HEAD")) : 0;
    int checked_decode_heads = 0, mismatched_decode_heads = 0;
    RepetitionHistory repetition{getenv("QSTREAM_REPEAT_PENALTY") ? std::stof(getenv("QSTREAM_REPEAT_PENALTY")) : 1.f,
                                 getenv("QSTREAM_REPEAT_LAST_N") ? std::stoi(getenv("QSTREAM_REPEAT_LAST_N")) : 64};
    TargetSampling target_sampling{
        getenv("QSTREAM_TEMPERATURE") ? std::stof(getenv("QSTREAM_TEMPERATURE")) : 0.f,
        getenv("QSTREAM_TOP_K") ? std::stoi(getenv("QSTREAM_TOP_K")) : 20,
        getenv("QSTREAM_TOP_P") ? std::stod(getenv("QSTREAM_TOP_P")) : .95,
        getenv("QSTREAM_SAMPLE_SEED") ? std::stoull(getenv("QSTREAM_SAMPLE_SEED")) : 42};
    const int trace_logits_rows = getenv("QSTREAM_TRACE_LOGITS_ROWS") ? std::stoi(getenv("QSTREAM_TRACE_LOGITS_ROWS")) : 0;
    int traced_logits = 0;
    bool sampling_decode = false;
    int trace_begin = -1;
    const int trace_rows = getenv("QSTREAM_TRACE_ROWS") ? std::stoi(getenv("QSTREAM_TRACE_ROWS")) : 0;
    void trace_rows_at(int pos, int layer, const char *stage, const BatchRows &rows) const {
        if (!trace_rows || trace_begin < 0 || pos < trace_begin || pos >= trace_begin + trace_rows) return;
        for (int r = 0; r < int(rows.size()) && pos+r < trace_begin+trace_rows; ++r) {
            uint64_t hash = 14695981039346656037ull;
            for (float x : rows[r]) {
                uint32_t bits;
                memcpy(&bits, &x, sizeof(bits));
                hash = (hash ^ bits) * 1099511628211ull;
            }
            fprintf(stderr, "row_trace %d %d %s %016llx\n", pos+r-trace_begin, layer, stage, (unsigned long long)hash);
        }
    }
    std::unique_ptr<ExpertWorker> worker, ple_worker;
    bool vector_state = false;
    const bool block_gdn = getenv("QSTREAM_BLOCK_GDN") != nullptr;
    // Experimental candidate-major traversal for recurrent updates. This keeps
    // each candidate's q/k/v rows contiguous in the CPU cache and allows the
    // first accepted-state snapshot to be copied as one contiguous head slab.
    const bool bulk_gdn = getenv("QSTREAM_BULK_GDN") != nullptr;
    const bool fused_hc = getenv("QSTREAM_FUSED_HC") != nullptr;
    const bool q4_hc = getenv("QSTREAM_Q4_HC") != nullptr;
    uint64_t q4_mixes = 0;
    const bool hc_prefill = getenv("QSTREAM_HC_PREFILL") != nullptr;
    uint64_t hc_batches = 0;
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
    std::unique_ptr<HmxQ4> hmx_q4;
    std::unique_ptr<HmxDense> hmx_dense;
    const int hmx_dense_min = getenv("QSTREAM_HMX_DENSE_MIN") ? std::stoi(getenv("QSTREAM_HMX_DENSE_MIN")) : 32;
    const int hmx_router_min = getenv("QSTREAM_HMX_ROUTER_MIN") ? std::stoi(getenv("QSTREAM_HMX_ROUTER_MIN")) : 32;
    std::unique_ptr<DspDense> dsp_dense;
    Tensor const &t(const string &key) const { return tensors.at(key); }
    Vec proj(const string &key, const Vec &x) const { return t(key + ".weight").project(x); }
    Vec vector(const string &key) const { return t(key).row(); }
    // Zero-copy pointer to contiguous F32 tensor data (avoids Vec allocation + copy on hot decode paths!)
    const float *f32_ptr(const string &key) const {
        const auto &w = t(key);
        check(w.kind == 0, "expected F32 tensor " + key);
        return reinterpret_cast<const float *>(w.data);
    }
    static void combine(Vec &h, const Vec &y, const Vec &inj) {
        const float *yp = y.data();
        for (int s = 0; s < 4; ++s) {
            float *hp = h.data() + s * HIDDEN;
            const float scale = inj[s];
            for (int j = 0; j < HIDDEN; j += 4)
                vst1q_f32(hp + j, vfmaq_n_f32(vld1q_f32(hp + j), vld1q_f32(yp + j), scale));
        }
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
    // Out-of-place weighted RMS, with the same reduction and product order as norm().
    static void hc_norm_to(float *dst, const float *src, const float *weight) {
        float sum = 0;
        for (int j = 0; j < HIDDEN; ++j)
            sum += src[j] * src[j];
        const float factor = 1.f / std::sqrt(sum / HIDDEN + 1e-6f);
        for (int j = 0; j < HIDDEN; ++j)
            dst[j] = src[j] * (factor * weight[j]);
    }
    BatchRows hc_scratch;
    BatchRows mixes(const string &p, const BatchRows &hidden, BatchRows &injection, bool reference = false) {
        const float *gamma = f32_ptr(p + "_norm.weight");
        const int rows = int(hidden.size());
        const bool use_team = parallel_hc && rows > 1;
        auto &z = hc_scratch;
        if (use_team) {
            // Reuse the rows across 80 mixes and write the normalized result once.
            z.resize(rows);
            for (auto &r : z) r.resize(4*HIDDEN);
            ++parallel_mixes;
#pragma omp parallel for schedule(static)
            for (int k = 0; k < 4 * rows; ++k) {
                int offset = (k % 4) * HIDDEN;
                hc_norm_to(z[k / 4].data() + offset, hidden[k / 4].data() + offset,
                           gamma + offset);
            }
        } else {
            z = hidden;
            for (auto &r : z)
                for (int i = 0; i < 4; ++i)
                    norm(r.data() + i * HIDDEN, HIDDEN, gamma + i * HIDDEN);
        }
        const auto &down = t(p + "_down.weight"), &up = t(p + "_up.weight"), &inject = t(p + "_inject.weight");
        bool packed = block_hc && z.size() >= 2 &&
                      down.kind == 10 && up.kind == 10 && inject.kind == 10;
        if (hc_prefill && packed && use_team && q2_tiles && parallel_pack && rows >= 128 && rows % 8 == 0) {
            ++hc_batches;
            return CandidateBlockInput::hc_prefill(down, inject, up, z, injection);
        }
        if (fused_hc && packed && use_team && q2_tiles && rows <= 8 && down.rows == 256 &&
            down.cols == 8192 && inject.rows == 4 && up.rows == 8192) {
            if (!reference && decode_q2 && decode_q2_active && projection_i8mm &&
                decode_q2->has(down) && decode_q2->has(inject) && decode_q2->has(up)) {
                ++fused_mixes;
                FourRowQ2::PackedAct pa_z(z);
                auto low = FourRowQ2::hc_down(decode_q2->get(down), decode_q2->get(inject), pa_z, injection);
                FourRowQ2::PackedAct pa_low(low);
                return decode_q2->get(up).hc_gate(pa_low, z);
            }
            ++fused_mixes;
            auto low = CandidateBlockInput(z).hc_down(down, inject, injection);
            CandidateBlockInput input(low);
            return rows <= 4 ? input.hc_gate<1>(up, z) : input.hc_gate<2>(up, z);
        }
        BatchRows low, inj;
        const bool pair_hc = !reference && q4_hc && block_hc && projection_i8mm &&
            rows >= 2 && rows <= 8 && down.kind == 2 && up.kind == 2 && inject.kind == 2 &&
            down.cols == 8192 && down.rows == 256 && up.cols == 256 && up.rows == 8192 &&
            inject.cols == 8192 && inject.rows == 4;
        if (pair_hc) {
            ++q4_mixes;
            low = CandidateBlockInput(z, true).hc_q4_down(down, inject, inj);
        } else if (packed && rows > 8) {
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
        if (!pair_hc) {
            for (auto &r : low)
                for (float &v : r)
                    v = silu(v * .25f);
            for (auto &r : inj)
                for (float &v : r)
                    v = 2 * sigmoid(v * .25f);
        }
        auto gate = pair_hc ? CandidateBlockInput(low, true).project(up) :
                    !packed ? project_rows(up, low) : rows > 8 ? LayerInput(low).project(up)
                                                               : CandidateBlockInput(low).project(up);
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
    void prepare_q8_rope(const string &p, int nx, BatchRows &queries, BatchRows &keys, BatchRows &values,
                         State &state, int start) {
        const auto kg = vector(p + "attn_k_norm.weight"), qg = vector(p + "attn_q_norm.weight");
        state.q8.resize(size_t(start) + nx);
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
            state.q8.write_at(size_t(pos_i), keys[i].data(), values[i].data());
        }
        position = start + nx - 1;
    }
    void ensure_gqa_external_kv(int layer, int start, int nx, State &state) {
        if (!state.q8.is_external() || start + nx > int(state.q8.capacity())) {
            const size_t max_cap = (size_t(context_limit) + 31) & ~size_t(31);
            const size_t raw_cap = std::max<size_t>(size_t(start + nx + 1024), state.q8.capacity() * 2);
            const size_t new_cap = std::min<size_t>(max_cap, (raw_cap + 31) & ~size_t(31));
            hmx_dense->attach_gqa_kv(layer, state.q8, new_cap);
        }
    }
    void prepare_q8_rope_raw(const string &p, int nx, const float *raw_qkv, float *q_out,
                             State &state, int start) {
        const auto kg = vector(p + "attn_k_norm.weight"), qg = vector(p + "attn_q_norm.weight");
        const float *rope_cs = get_rope_cs(start, nx);
        state.q8.resize(size_t(start) + nx);
        static constexpr size_t stride = 9856;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < nx; ++i) {
            const int pos_i = start + i;
            const float *c = rope_cs + size_t(i) * 64;
            const float *s = c + 32;
            auto prepare = [&](float *v, const float *weight) {
                norm(v, 256, weight);
                for (int j = 0; j < 32; ++j) {
                    float left = v[j], right = v[j + 32];
                    v[j] = left * c[j] - right * s[j];
                    v[j + 32] = right * c[j] + left * s[j];
                }
            };
            const float *src = raw_qkv + size_t(i) * stride;
            float *qdst = q_out + size_t(i) * 8192;
            memcpy(qdst, src, 8192 * sizeof(float));
            alignas(64) float kbuf[512];
            memcpy(kbuf, src + 8192, 512 * sizeof(float));
            for (int h = 0; h < 2; ++h) prepare(kbuf + h * 256, kg.data());
            for (int h = 0; h < 16; ++h) prepare(qdst + h * 512, qg.data());
            state.q8.write_at(size_t(pos_i), kbuf, src + 8704);
        }
        position = start + nx - 1;
    }
    std::vector<float> rope_cs_cache;
    int rope_cs_start = -1, rope_cs_len = 0;
    const float *get_rope_cs(int start, int nx) {
        if (rope_cs_start == start && rope_cs_len == nx) return rope_cs_cache.data();
        rope_cs_cache.resize(size_t(nx) * 64);
#pragma omp parallel for schedule(static) if (nx >= 64)
        for (int i = 0; i < nx; ++i) {
            const int pos_i = start + i;
            float *cs = rope_cs_cache.data() + size_t(i) * 64;
            for (int j = 0; j < 32; ++j) {
                float a = pos_i * std::pow(1e7f, -j / 32.f);
                cs[j] = std::cos(a);
                cs[32 + j] = std::sin(a);
            }
        }
        rope_cs_start = start;
        rope_cs_len = nx;
        return rope_cs_cache.data();
    }
    void attention_block_state(const string &p, int layer, int nx, State &state, int start) {
        const auto project_start = stamp();
        if (use_qsa && (start % qsa::ratio) == 0 && getenv("QSTREAM_DSP_QSA")) {
            // Optional Full-DSP GQA prefill (QKV + Norm/RoPE/KV + HVX QSA + FA + Out in 1 RPC)
            check(state.q8.size() == size_t(start), "Q8 GQA cache length mismatch");
            ensure_gqa_external_kv(layer, start, nx, state);
            hmx_dense->ensure_qsa_slab(layer, size_t(context_limit) / qsa::ratio + 32);
            const float *rope_cs = get_rope_cs(start, nx);
            hmx_dense->gqa_full_prefill_state(layer, start, nx, rope_cs);
            state.q8.advance_external(size_t(start) + nx);
            position = start + nx - 1;
            if (profile) gqa_scan_s += elapsed(project_start, stamp());
            return;
        }
        std::vector<qsa::Selection> qsa_sels;
        const bool need_qsa_q = use_qsa && start + nx > qsa::dense_limit;
        const float *raw_qkv = hmx_dense->project_gqa_qkv_state_raw(layer, nx);
        const auto qsa_start = stamp();
        const float *rope_cs = get_rope_cs(start, nx);
        if (use_qsa) {
            state.qsa.append_batch_strided(raw_qkv + 9728, 9856, nx, start,
                                           (const float *)t(p + "indexer.k_norm.weight").data);
            if (need_qsa_q)
                qsa::select_blocks_strided(state.qsa, raw_qkv + 9216, 9856, nx, start,
                                           (const float *)t(p + "indexer.q_norm.weight").data, qsa_sels);
        }
        (void)rope_cs;
        const auto prepared_start = stamp();
        check(state.q8.size() == size_t(start), "Q8 GQA cache length mismatch");
        ensure_gqa_external_kv(layer, start, nx, state);
        prepare_q8_rope_raw(p, nx, raw_qkv, hmx_dense->gqa_queries_in_buf(), state, start);
        hmx_dense->fence_gqa_kv_write();
        const auto scan_start = stamp();
        hmx_dense->gqa_prefill_state_inbuf(layer, start, nx, qsa_sels, start, nx);
        if (profile) {
            gqa_proj_s += elapsed(project_start, qsa_start);
            gqa_qsa_s += elapsed(qsa_start, prepared_start);
            gqa_prepare_s += elapsed(prepared_start, scan_start);
            gqa_scan_s += elapsed(scan_start, stamp());
        }
    }
    BatchRows attention_block(const string &p, int layer, const BatchRows &x, State &state, int start) {
        const auto project_start = stamp();
        BatchRows queries, keys, values, idx_q, idx_k;
        std::vector<qsa::Selection> qsa_sels;
        const bool need_qsa_q = use_qsa && start + int(x.size()) > qsa::dense_limit;
        Clock::time_point qsa_start{};
        if (hmx_dense && (int(x.size()) >= hmx_dense_min || hmx_dense->use_narrow(int(x.size())))) {
            hmx_dense->project_gqa_qkv(layer, x, queries, keys, values, idx_q, idx_k, need_qsa_q, use_qsa);
            qsa_start = stamp();
            if (use_qsa) {
                state.qsa.append_batch(idx_k, start, (const float *)t(p + "indexer.k_norm.weight").data);
                if (need_qsa_q)
                    qsa::select_blocks(state.qsa, idx_q, start,
                                       (const float *)t(p + "indexer.q_norm.weight").data, qsa_sels);
            }
        } else {
            const auto &wq = t(p + "attn_q.weight"), &wk = t(p + "attn_k.weight"), &wv = t(p + "attn_v.weight");
            if (use_dense_q4(wq) && use_dense_q4(wk) && use_dense_q4(wv) && x.size() >= 2 && x.size() <= 8) {
                FourRowQ4::PackedAct pa(x, packed_i8mm);
                queries = dense_q4->run_packed(wq, pa);
                keys = dense_q4->run_packed(wk, pa);
                values = dense_q4->run_packed(wv, pa);
                qsa_start = stamp();
                if (use_qsa) {
                    const auto &wik = t(p + "indexer.k_proj.weight");
                    const auto &wiq = t(p + "indexer.q_proj.weight");
                    if (use_dense_q4(wik) && (!need_qsa_q || use_dense_q4(wiq))) {
                        idx_k = dense_q4->run_packed(wik, pa);
                        state.qsa.append_batch(idx_k, start, (const float *)t(p + "indexer.k_norm.weight").data);
                        if (need_qsa_q) {
                            idx_q = dense_q4->run_packed(wiq, pa);
                            qsa::select_blocks(state.qsa, idx_q, start,
                                               (const float *)t(p + "indexer.q_norm.weight").data, qsa_sels);
                        }
                    } else {
                        auto qkv = projections(x);
                        idx_k = qkv(wik);
                        state.qsa.append_batch(idx_k, start, (const float *)t(p + "indexer.k_norm.weight").data);
                        if (need_qsa_q) {
                            idx_q = use_dense_q4(wiq) ? dense_q4->run_packed(wiq, pa) : qkv(wiq);
                            qsa::select_blocks(state.qsa, idx_q, start,
                                               (const float *)t(p + "indexer.q_norm.weight").data, qsa_sels);
                        }
                    }
                }
            } else {
                auto qkv = projections(x);
                queries = qkv(wq);
                keys = qkv(wk);
                values = qkv(wv);
                qsa_start = stamp();
                if (use_qsa) {
                    idx_k = qkv(t(p + "indexer.k_proj.weight"));
                    state.qsa.append_batch(idx_k, start, (const float *)t(p + "indexer.k_norm.weight").data);
                    if (need_qsa_q) {
                        idx_q = qkv(t(p + "indexer.q_proj.weight"));
                        qsa::select_blocks(state.qsa, idx_q, start,
                                           (const float *)t(p + "indexer.q_norm.weight").data, qsa_sels);
                    }
                }
            }
        }
        const auto prepared_start = stamp();
        trace_rows_at(start, layer, "queries", queries);
        trace_rows_at(start, layer, "keys", keys);
        trace_rows_at(start, layer, "values", values);
        trace_rows_at(start, layer, "idx_q", idx_q);
        trace_rows_at(start, layer, "idx_k", idx_k);
        if (trace_rows && trace_begin >= 0 && start < trace_begin + trace_rows) {
            for (int i = 0; i < int(qsa_sels.size()); ++i) {
                const auto &s = qsa_sels[i];
                uint64_t kh = 0;
                const auto *bytes = (const unsigned char*)state.qsa.blk_k.data();
                for (size_t k = 0; k < size_t((start+i+1)/4)*sizeof(qsa::Head128); ++k)
                    kh = kh * 65537 + bytes[k];
                fprintf(stderr, "row_trace %d %d keycache %016llx\n", start+i-trace_begin, layer,
                        (unsigned long long)kh);
                uint64_t hash = 0;
                for (int k = 0; k < s.n_blocks; ++k) hash = hash * 65537 + s.blocks[k];
                fprintf(stderr, "row_trace %d %d selection %016llx\n", start+i-trace_begin, layer,
                        (unsigned long long)hash);
            }
        }
        BatchRows context;
        if (tiled_attention || q8_kv) {
            check(!exact_attention || !q8_kv, "Q8 KV and exact GQA are mutually exclusive");
            if (q8_kv)
                check(state.q8.size() == size_t(start), "Q8 GQA cache length mismatch");
            else
                check(state.k.size() == size_t(start) * 512 && state.v.size() == state.k.size(),
                  "GQA cache length mismatch");
            context.resize(x.size(), Vec(4096));
            const int nx = int(x.size());
            const bool gqa_use_dsp = hmx_dense && q8_kv && nx >= hmx_dense_min && !getenv("QSTREAM_NO_GQA_PREFILL");
            if (gqa_use_dsp) {
                ensure_gqa_external_kv(layer, start, nx, state);
            } else if (hmx_dense && q8_kv && state.q8.is_external()) {
                hmx_dense->detach_gqa_kv(layer, state.q8);
            }
        // Fast NEON + OpenMP decode RMSNorm + RoPE for small verify batches (2 <= nx < 16):
        // Parallelizes across nx rows and vectorizes RMSNorm + RoPE while keeping exact FP32 order!
        if (q8_kv && nx >= 16) {
            prepare_q8_rope(p, nx, queries, keys, values, state, start);
        } else if (q8_kv && nx >= 2) {
            const float *kg = f32_ptr(p + "attn_k_norm.weight");
            const float *qg = f32_ptr(p + "attn_q_norm.weight");
            const float *rope_cs = get_rope_cs(start, nx);
            state.q8.resize(size_t(start) + nx);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < nx; ++i) {
                const float *c = rope_cs + size_t(i) * 64;
                const float *s = c + 32;
                auto prepare = [&](float *v, const float *weight) {
                    norm(v, 256, weight);
                    for (int j = 0; j < 32; ++j) {
                        float left = v[j], right = v[j + 32];
                        v[j] = left * c[j] - right * s[j];
                        v[j + 32] = right * c[j] + left * s[j];
                    }
                };
                for (int h = 0; h < 2; ++h) prepare(keys[i].data() + h * 256, kg);
                for (int h = 0; h < 16; ++h) prepare(queries[i].data() + h * 512, qg);
                state.q8.write_at(size_t(start + i), keys[i].data(), values[i].data());
            }
            position = start + nx - 1;
        } else {
                const float *kg = f32_ptr(p + "attn_k_norm.weight");
                const float *qg = f32_ptr(p + "attn_q_norm.weight");
                const float *rope_cs = get_rope_cs(start, nx);
                for (int i = 0; i < nx; ++i) {
                    position = start + i;
                    const float *c = rope_cs + size_t(i) * 64;
                    const float *s = c + 32;
                    auto prepare = [&](float *v, const float *weight) {
                        norm(v, 256, weight);
                        for (int j = 0; j < 32; ++j) {
                            float left = v[j], right = v[j + 32];
                            v[j] = left * c[j] - right * s[j];
                            v[j + 32] = right * c[j] + left * s[j];
                        }
                    };
                    for (int h = 0; h < 2; ++h) prepare(keys[i].data() + h * 256, kg);
                    for (int h = 0; h < 16; ++h) prepare(queries[i].data() + h * 512, qg);
                    if (q8_kv)
                        state.q8.append(keys[i].data(), values[i].data());
                    else {
                        state.k.insert(state.k.end(), keys[i].begin(), keys[i].end());
                        state.v.insert(state.v.end(), values[i].begin(), values[i].end());
                    }
                }
            }
            if (gqa_use_dsp) hmx_dense->fence_gqa_kv_write();
            const auto scan_start = stamp();
            if (gqa_use_dsp) {
                auto result = hmx_dense->gqa_prefill(layer, start, queries, qsa_sels, start, nx);
                if (profile) {
                    gqa_proj_s += elapsed(project_start, qsa_start);
                    gqa_qsa_s += elapsed(qsa_start, prepared_start);
                    gqa_prepare_s += elapsed(prepared_start, scan_start);
                    gqa_scan_s += elapsed(scan_start, stamp());
                }
                return result;
            }
            auto gate = [&](int row, int head) {
                for (int j = 0; j < 256; ++j)
                    context[row][head * 256 + j] *= sigmoid(queries[row][head * 512 + 256 + j]);
            };
            if (q8_kv) {
                if (use_qsa && !qsa_sels.empty()) {
                    q8_gqa::scan_qsa_i8mm(queries, 512, state.q8, start, qsa_sels.data(), context, gate);
                } else if (split && x.size()>1) {
                    split->run(queries,state.q8,start,context,gate);
                } else if (q8_group) {
                    if (q8_vtile && x.size()>=4 && start+int(x.size())<=q8_gqa::vtile_limit) {
                        ++vtile_calls;
                        q8_gqa::scan_vtile(queries,512,state.q8,start,context,gate);
                    } else if (q8_i8mm && x.size()>1)
                        q8_gqa::scan_i8mm(queries,512,state.q8,start,context,gate);
                    else if (q8_two_queries && x.size()>1)
                        q8_gqa::scan_two_queries(queries,512,state.q8,start,context,gate);
                    else if (q8_prefetch == 4)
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
            const auto out_start = stamp();
            trace_rows_at(start, layer, "context", context);
            auto result = (hmx_dense && (int(x.size()) >= hmx_dense_min || hmx_dense->use_narrow(int(x.size()))))
                ? hmx_dense->project_gqa_out(layer, context)
                : projections(context)(t(p + "attn_output.weight"));
            if (profile) {
                gqa_proj_s += elapsed(project_start, qsa_start);
                gqa_qsa_s += elapsed(qsa_start, prepared_start);
                gqa_prepare_s += elapsed(prepared_start, scan_start);
                gqa_scan_s += elapsed(scan_start, out_start);
                gqa_out_s += elapsed(out_start, stamp());
            }
            return result;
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
    void ple_apply_batch(const string &p, BatchRows &keys, const BatchRows &values, BatchRows &hidden, int start) {
        const int n = int(hidden.size());
        const float *kg = (const float *)t(p + "ple_norm_key.weight").data;
        const float *qg = (const float *)t(p + "ple_norm_query.weight").data;
        const float *cg = (const float *)t(p + "ple_norm_conv.weight").data;
        const uint8_t *filter = t(p + "ple_conv1d.weight").data;
        static std::vector<float> hist_flat;
        if ((int)hist_flat.size() < n * 4 * HIDDEN) hist_flat.resize(size_t(n) * 4 * HIDDEN);
        float *hist_ptr = hist_flat.data();
        static const uint8_t *cached_flt_ptr = nullptr;
        static std::array<float, 4 * 4 * HIDDEN> flt_t{};
        if (cached_flt_ptr != filter) {
            for (int j = 0; j < 4 * HIDDEN; ++j) {
                const uint8_t *fp = filter + 2 * (4 * j);
                for (int k = 0; k < 4; ++k)
                    flt_t[size_t(k) * (4 * HIDDEN) + j] = half_at(fp + 2 * k);
            }
            cached_flt_ptr = filter;
        }
        const float *f0 = flt_t.data() + 0 * (4 * HIDDEN);
        const float *f1 = flt_t.data() + 1 * (4 * HIDDEN);
        const float *f2 = flt_t.data() + 2 * (4 * HIDDEN);
        const float *f3 = flt_t.data() + 3 * (4 * HIDDEN);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            float query[HIDDEN];
            float *hp_row = hist_ptr + size_t(i) * (4 * HIDDEN);
            float *h_row = hidden[i].data();
            float *k_row = keys[i].data();
            const float *vp = values[i].data();
            for (int s = 0; s < 4; ++s) {
                const int base = s * HIDDEN;
                float *kp = k_row + base;
                float *dst = h_row + base;
                memcpy(query, dst, HIDDEN * sizeof(float));
                norm(kp, HIDDEN, &kg[base]);
                norm(query, HIDDEN, &qg[base]);
                float32x4_t acc = vdupq_n_f32(0);
                for (int j = 0; j < HIDDEN; j += 4)
                    acc = vfmaq_f32(acc, vld1q_f32(kp + j), vld1q_f32(query + j));
                const float score = vaddvq_f32(acc) / std::sqrt(float(HIDDEN));
                const float gate = sigmoid(std::copysign(std::sqrt(std::max(std::abs(score), 1e-6f)), score));
                const float32x4_t vg = vdupq_n_f32(gate);
                float *hp = hp_row + base;
                for (int j = 0; j < HIDDEN; j += 4) {
                    const float32x4_t val = vmulq_f32(vld1q_f32(vp + j), vg);
                    vst1q_f32(hp + j, val);
                    vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), val));
                }
                norm(hp, HIDDEN, &cg[base]);
            }
        }
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            const int pos = start + i;
            const float *s0 = (pos - 9 < 0) ? nullptr : ((pos - 9 < start) ? ple_history[(pos - 9) % 10].data() : hist_ptr + size_t(pos - 9 - start) * (4 * HIDDEN));
            const float *s1 = (pos - 6 < 0) ? nullptr : ((pos - 6 < start) ? ple_history[(pos - 6) % 10].data() : hist_ptr + size_t(pos - 6 - start) * (4 * HIDDEN));
            const float *s2 = (pos - 3 < 0) ? nullptr : ((pos - 3 < start) ? ple_history[(pos - 3) % 10].data() : hist_ptr + size_t(pos - 3 - start) * (4 * HIDDEN));
            const float *s3 = hist_ptr + size_t(i) * (4 * HIDDEN);
            float *dst = hidden[i].data();
            for (int j = 0; j < 4 * HIDDEN; j += 4) {
                float32x4_t v = vdupq_n_f32(0.f);
                if (s0) v = vfmaq_f32(v, vld1q_f32(s0 + j), vld1q_f32(f0 + j));
                if (s1) v = vfmaq_f32(v, vld1q_f32(s1 + j), vld1q_f32(f1 + j));
                if (s2) v = vfmaq_f32(v, vld1q_f32(s2 + j), vld1q_f32(f2 + j));
                v = vfmaq_f32(v, vld1q_f32(s3 + j), vld1q_f32(f3 + j));
                                float buf[4];
                vst1q_f32(buf, v);
                buf[0] = silu(buf[0]);
                buf[1] = silu(buf[1]);
                buf[2] = silu(buf[2]);
                buf[3] = silu(buf[3]);
                vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vld1q_f32(buf)));
            }
        }
        for (int i = std::max(0, n - 10); i < n; ++i) {
            auto &slot = ple_history[(start + i) % 10];
            slot.resize(4 * HIDDEN);
            memcpy(slot.data(), hist_ptr + size_t(i) * (4 * HIDDEN), size_t(4 * HIDDEN) * sizeof(float));
        }
        position = start + n - 1;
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
    void seed_repetition(const std::vector<int> &ids) {
        check(!(repetition.enabled() || target_sampling.enabled()) || (vocabulary && !getenv("QSTREAM_DFLASH_DSP_HEAD")),
              "repetition penalty requires CPU batch vocabulary");
        repetition.seed(ids);
    }
    void observe_output(int id) { repetition.observe(id); sampling_decode = true; }
    void report_head_check() const {
        if (!check_decode_head) return;
        fprintf(stderr, "decode_head_summary checked=%d mismatches=%d\n", checked_decode_heads, mismatched_decode_heads);
        check(checked_decode_heads > 0, "head parity check did not execute");
    }
    int draft_tap_from = 0;
    Engine(const string &root, const string &index, int max_context = short_context, bool has_draft = false, const char *draft_index_path = nullptr)
        : context_limit(max_context) {
        check(decode_topk >= 1 && decode_topk <= TOP, "MoE decode top-k outside 1..8");
        if (decode_topk != TOP)
            fprintf(stderr, "moe_decode_topk=%d/%d experimental_quality_tradeoff=enabled\n", decode_topk, TOP);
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
        if (auto_memory) {
            check(q8_kv && getenv("QSTREAM_BLOCK") && getenv("QSTREAM_FD_BLOCK") && getenv("QSTREAM_DELAYED_FD") &&
                  getenv("QSTREAM_PREFILL_STREAM") && getenv("QSTREAM_PACKED_DIR") &&
                  !getenv("QSTREAM_GPU_EXPERTS"),
                  "auto memory requires delayed-FD streamed Q8 KV without GPU");
            const long kv_bytes_per_token = 10L * 4 * sizeof(q8_gqa::Head);
            const long available = available_kib();
            const int maximum = std::stoi(getenv("QSTREAM_BLOCK"));
            check(maximum >= MemoryPolicy::floor_slots && maximum <= MemoryPolicy::ceiling &&
                  maximum % 16 == 0, "invalid auto-memory ceiling");
            const int dense_rows_cfg = getenv("QSTREAM_DENSE_CHUNK") ? std::stoi(getenv("QSTREAM_DENSE_CHUNK")) : 512;
            long q4_budget = getenv("QSTREAM_HMX_DENSE") ? HmxDense::reserve_kib_for(dense_rows_cfg, tensors) :
                             getenv("QSTREAM_HMX_Q4") ? HmxQ4::reserve_kib : 0;
            long extra_kib = 0;
            if (const char *size = getenv("QSTREAM_DENSE_CHUNK")) {
                const int rows = std::stoi(size);
                check(rows==256 || rows==512 || rows==1024, "bad dense chunk");
                // Budget extra live activations, conversion buffers and shared IO.
                extra_kib = (getenv("QSTREAM_HMX_DENSE") ? 192L : 384L) * (rows - 128);
                fprintf(stderr,"dense_chunk rows=%d expert_window=%d extra_kib=%ld\n",
                        rows, getenv("QSTREAM_MOE_PREFILL") ? rows : 128, extra_kib);
            }
            long qsa_kib = use_qsa ? (10L * (context_limit / qsa::ratio + 1) * sizeof(qsa::Head128) + 1023) / 1024 : 0;
            long draft_kib = has_draft
                ? (getenv("QSTREAM_DFLASH_HTP") ? 48L * 1024 :
                   getenv("QSTREAM_PACK_DRAFT") ? 520L * 1024 : 310L * 1024)
                : 0;
            if (has_draft && draft_index_path) {
                std::ifstream di(draft_index_path);
                size_t draft_bytes = 0;
                int count = 0;
                check(bool(di >> draft_bytes >> count) && (count == 81 || count == 83), "draft budget index");
                for (int i = 0; i < count; ++i) {
                    string name; int cols, rows, kind; size_t off;
                    check(bool(di >> name >> cols >> rows >> kind >> off), "draft budget record");
                    if (name == "output.weight") {
                        check(kind == 2 && cols == 2048 && rows > 0 && rows % 4 == 0, "draft budget output");
                        // FourRowQ4 stores 80 bytes per four rows and 32 columns.
                        // Base draft allowance covers model mapping and transformer caches.
                        draft_kib += (long(rows / 4) * (cols / 32) * 80 + 1023) / 1024;
                    }
                }
            }
            const long kv_res0 = (long(context_limit) * kv_bytes_per_token + 1023) / 1024;
            const bool protect = has_draft && getenv("QSTREAM_HMX_DENSE") &&
                                 tensors.at("blk.0.hc_attn_down.weight").kind == 2;
            const int os_mib = MemoryPolicy::headroom_mib(q4_budget || getenv("QSTREAM_MOE_PREFILL"), protect, kv_res0);
            const bool want_entropy = getenv("QSTREAM_ENTROPY_SLOTS") != nullptr;
            const int effective_max = want_entropy ? std::max(maximum, int(MemoryPolicy::ceiling)) : maximum;
            const bool resident_256 = effective_max == memory_policy.ceiling &&
                available - q4_budget - extra_kib - qsa_kib - draft_kib - kv_res0 - long(os_mib) * memory_policy.MiB >=
                256L * memory_policy.slot + 1536L * memory_policy.MiB;
            long moe_stage_kib = (getenv("QSTREAM_MOE_PREFILL") && !resident_256) ? 2L * 128 * (PANEL_EXPERT / 1024) : 0;
            if (qsa_kib || draft_kib || moe_stage_kib)
                fprintf(stderr, "extra_reserve qsa_kib=%ld draft_kib=%ld stage_kib=%ld os_mib=%d\n", qsa_kib, draft_kib, moe_stage_kib, os_mib);
            const int selected = memory_policy.start(available-q4_budget-extra_kib-qsa_kib-draft_kib-moe_stage_kib, context_limit, kv_bytes_per_token, effective_max, os_mib, protect);
            if (q4_budget) fprintf(stderr,"hmx_q4 reserve_kib=%ld\n",q4_budget);
            fprintf(stderr, "auto_memory event=start slots=%d min_slots=%d max_slots=%d non_uniform=%d available_kib=%ld kv_reserve_kib=%ld "
                    "expert_reserve_kib=%ld\n", selected, memory_policy.min_layer_cap, memory_policy.max_layer_cap,
                    int(memory_policy.non_uniform), available,
                    memory_policy.remaining(0), memory_policy.expert_reserve_kib());
        }
        if (getenv("QSTREAM_GPU_GQA")) {
            check(q8_group && q8_kv, "GPU split requires grouped Q8 KV");
            split=std::make_unique<SplitGqa>(context_limit);
        }
        check(!use_qsa || q8_kv, "QSA requires Q8 KV");
        check(!use_qsa || has_i8mm(), "QSA requires I8MM");
        check(!q8_group || q8_kv, "Q8 head grouping requires Q8 KV");
        check(!q8_vtile || q8_i8mm, "Q8 tiled V requires I8MM");
        check(!q8_i8mm || (has_i8mm() && q8_group && !q8_fast_exp && !q8_prefetch &&
              !q8_two_queries && !split), "Q8 I8MM requires I8MM and standard grouped Q8 KV");
        check(!q8_two_queries || (q8_group && !q8_fast_exp && !q8_prefetch && !split),
              "two-query attention requires standard grouped Q8 KV");
        check(!q8_fast_exp || q8_kv, "Q8 fast exp requires Q8 KV");
        check(!q8_prefetch || !q8_fast_exp, "Q8 prefetch and fast exp are exclusive");
        check(q8_prefetch == 0 || (q8_kv && q8_group &&
              (q8_prefetch == 4 || q8_prefetch == 8 || q8_prefetch == 16)),
              "Q8 prefetch requires grouped Q8 KV and a distance of 4, 8, or 16");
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
        qstream_platform_verify(handle);
        if (const char *workers = getenv("QSTREAM_PREFILL_WORKERS")) {
            const int count = std::stoi(workers);
            const int spin = getenv("QSTREAM_PREFILL_SPIN") ? std::stoi(getenv("QSTREAM_PREFILL_SPIN")) : 4096;
            const int rc = qstream_prefill_queue_config(handle, count, spin);
            fprintf(stderr, "prefill_queue workers=%d spin=%d rc=%d\n", count, spin, rc);
            check(!rc, "persistent DSP prefill queue setup");
            const char *scope_env = getenv("QSTREAM_PREFILL_QUEUE_MASK");
            const int scope = scope_env ? std::stoi(scope_env) :
                              1; // conservative default; broader scopes must be explicitly requested
            const int scope_rc = qstream_prefill_queue_scope(handle, scope);
            fprintf(stderr, "prefill_queue scope_mask=%d rc=%d\n", scope, scope_rc);
            check(!scope_rc, "persistent DSP prefill queue scope");
        }
        if (const char *power = getenv("QSTREAM_DSP_POWER")) {
            int mode = !strcmp(power, "awake") ? 1 : !strcmp(power, "burst") ? 2 : 0;
            check(mode != 0, "unknown DSP power mode");
            int rc = qstream_power_mode(handle, mode);
            fprintf(stderr, "dsp_power mode=%s rc=%d\n", power, rc);
            check(!rc, "DSP power vote");
        }
        request_latency();
        if (getenv("QSTREAM_MOE_DMA_STAGE")) {
            check(!qstream_moe_stage_policy(handle, 1), "DSP DMA-only staging policy");
            fprintf(stderr, "moe_dma_stage enabled=1\n");
        }
        if (getenv("QSTREAM_FAST_ACTIVATIONS"))
            check(!qstream_fast_activations(handle, 1), "DSP activation table");
        if (const char *v = getenv("QSTREAM_BLOCK")) {
            if (auto_memory)
                block = std::make_unique<BlockCache>(memory_policy.layer_caps);
            else
                block = std::make_unique<BlockCache>(std::stoi(v));
            block->init_moe_prefill(handle);
        }
        if (lookahead_auto) {
            check(lookahead_prefetch && block, "automatic lookahead requires prefetch and a block cache");
            lookahead_multirow = block->min_slot_capacity() < EXPERTS;
            fprintf(stderr, "lookahead_policy selected_slots=%d min=%d max=%d k=%d multirow=%d\n",
                    block->slot_capacity(), block->min_slot_capacity(), block->max_slot_capacity(),
                    block->selected_lookahead_k(), int(lookahead_multirow));
        }
        if (getenv("QSTREAM_FD_REUSE")) {
            int reused = 0;
            check(block && getenv("QSTREAM_FD_OVERLAP") && !qstream_fd_reuse(handle, 1, &reused), "DSP FD reuse setup");
        }
        const bool queue = getenv("QSTREAM_GROUP_QUEUE") != nullptr;
        if (block && (queue || profile))
            check(!qstream_expert_options(handle, queue, profile), "DSP expert options");
        int minimum=0;
        if (auto v=getenv("QSTREAM_HMX_Q2_MIN")) {
            minimum=std::stoi(v);
            check(block && !draft && minimum>=32 && minimum<=128, "HMX Q2 requires 128-row target prefill");
            int64 counters[EXPERT_DETAILS];
            check(!qstream_expert_detail(handle,counters,EXPERT_DETAILS),"HMX Q2 needs updated DSP library");
        }
        const int panel_flags = (minimum<<PANEL_HMX_SHIFT) | (getenv("QSTREAM_PANEL_TRIPLES") ? PANEL_TRIPLES : 0) |
                                (getenv("QSTREAM_PAIR_SCALAR") ? PANEL_PAIR_SCALAR : 0) |
                                (getenv("QSTREAM_VECTOR_SILU") ? PANEL_VECTOR_SILU : 0) |
                                (getenv("QSTREAM_QUANT_TEAM") ? PANEL_QUANT_TEAM : 0) |
                                (getenv("QSTREAM_GROUP16") ? PANEL_GROUP16 : 0) |
                                (getenv("QSTREAM_PANEL_PAIRDOT") ? PANEL_PAIRDOT : 0) |
                                (getenv("QSTREAM_GPU_EXPERTS") ? PANEL_GPU_SPLIT : 0) |
                                (getenv("QSTREAM_SERIAL_PAIR") ? PANEL_SERIAL_PAIR : 0);
        decode_panel_flags = panel_flags;
        if (panel_flags & (PANEL_GROUP16 | PANEL_QUANT_TEAM)) {
            int64 counters[4 + PANEL_MAX_GROUP];
            check(!qstream_expert_detail(handle, counters, 4 + PANEL_MAX_GROUP), "expert options require updated DSP library");
        }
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
        if (getenv("QSTREAM_HMX_Q4")) {
            check(!hmx && !dsp_dense && block_q4, "HMX Q4 needs standard block Q4");
            bool overlap=getenv("QSTREAM_HMX_Q4_OVERLAP")!=nullptr;
            check(!overlap || (block_gdn && !gpu_projection), "HMX overlap needs CPU GDN side projections");
            hmx_q4=std::make_unique<HmxQ4>(handle,overlap);
        }
        if (getenv("QSTREAM_HMX_DENSE")) {
            check(!hmx && !hmx_q4 && !dsp_dense && block_q4, "HMX dense needs clean Q4 mode");
            const int dense_rows = getenv("QSTREAM_DENSE_CHUNK") ? std::stoi(getenv("QSTREAM_DENSE_CHUNK")) : 512;
            const bool overlap = getenv("QSTREAM_HMX_DENSE_OVERLAP") != nullptr;
            check(!overlap || (block_gdn && !gpu_projection), "HMX dense overlap needs CPU GDN side projections");
            hmx_dense = std::make_unique<HmxDense>(handle, tensors, dense_rows, overlap);
        }
        if (getenv("QSTREAM_VOCAB_BATCH") && !(getenv("QSTREAM_DFLASH_HTP") && getenv("QSTREAM_DFLASH_DSP_HEAD")))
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
        if (getenv("QSTREAM_OVERLAP_PLE") || (hmx_dense && !parallel_ple)) {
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
    #include "hmx-q4-check.inc"
    #include "hmx-dense-check.inc"
    #include "moe-prefill-check.inc"
    #include "gdn-prefill-check.inc"
    #include "gqa-prefill-check.inc"
    void stats(const char *phase) const {
        if (getenv("QSTREAM_PREFILL_WORKERS")) {
            int64 counters[3] = {};
            check(!qstream_prefill_queue_stats(handle, counters, 3), "DSP queue stats");
            fprintf(stderr, "%s prefill_queue batches=%lld workers=%lld sleeping=%lld\n", phase,
                    (long long)counters[0], (long long)counters[1], (long long)counters[2]);
        }
        if (hmx_q4) fprintf(stderr,"%s hmx_q4 calls=%zu rpc_s=%.6f pack_s=%.6f\n",phase,
                        hmx_q4->calls,hmx_q4->total_rpc_ms/1000.,hmx_q4->total_pack_ms/1000.);
        if (hmx_dense) hmx_dense->report(phase);
        if (hmx_q4 && hmx_q4->can_overlap())
            fprintf(stderr,"%s hmx_parallel calls=%zu local_s=%.6f overlap_s=%.6f\n",phase,
                    hmx_q4->overlaps,hmx_q4->local_ms/1000.,hmx_q4->overlap_ms/1000.);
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
        if (route_bins && !strcmp(phase,"prefill")) {
            for (int l=0; l<40; ++l) for (int b=0; b<4; ++b) {
                string line;
                for (int r=0; r<=(64<<b); ++r) {
                    auto count=(*route_bins)[l][b][r];
                    if (count) line+=" "+std::to_string(r)+":"+std::to_string(count);
                }
                if (!line.empty()) fprintf(stderr,"route_hist layer=%d span=%d%s\n",l,64<<b,line.c_str());
            }
        }
        if (profile && block) {
            block->report(phase);
            int64 details[EXPERT_DETAILS];
            const int bins = getenv("QSTREAM_GROUP16") ? PANEL_MAX_GROUP : 8;
            const bool team = getenv("QSTREAM_QUANT_TEAM") != nullptr;
            bool hybrid=getenv("QSTREAM_HMX_Q2_MIN")!=nullptr;
            if (!qstream_expert_detail(handle, details, hybrid ? EXPERT_DETAILS : team ? 4 + PANEL_MAX_GROUP : 3 + bins)) {
                if (hybrid) {
                    auto q=details+4+PANEL_MAX_GROUP;
                    fprintf(stderr,"%s hmx_q2 groups=%lld edges=%lld padded=%lld pack_us=%lld gate_us=%lld act_us=%lld down_us=%lld scatter_us=%lld total_us=%lld\n",
                            phase,q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7],q[8]);
                }
                if (team) fprintf(stderr,"%s quant_team rows=%lld\n",phase,(long long)details[3 + PANEL_MAX_GROUP]);
                fprintf(stderr, "%s expert_dsp_us setup=%lld workers=%lld merge=%lld\n", phase,
                        (long long)details[0], (long long)details[1], (long long)details[2]);
                fprintf(stderr, "%s expert_rows", phase);
                for (int i = 1; i <= bins; ++i) fprintf(stderr, " r%d=%lld", i, (long long)details[i+2]);
                fprintf(stderr, "\n");
            }
        }
        if (profile)
            fprintf(stderr, "%s detail_s route=%.5f shared_cpu=%.5f join=%.5f worker_tail=%.5f cpu_tail=%.5f "
                    "qkv_gate=%.5f gdn_after_qkv=%.5f gqa=%.5f commit=%.5f\n",
                    phase, route_s, shared_s, join_s, worker_tail_s, cpu_tail_s, qkv_s, gdn_s, gqa_s, commit_s);
        if (profile && (q8_kv || tiled_attention)) {
            if (q8_vtile) fprintf(stderr, "%s q8_vtile calls=%d\n",phase,vtile_calls);
            fprintf(stderr, "%s gqa_detail_s qkv=%.6f qsa=%.6f prepare=%.6f scan_gate=%.6f output=%.6f two_queries=%d i8mm=%d\n",
                    phase, gqa_proj_s, gqa_qsa_s, gqa_prepare_s, gqa_scan_s, gqa_out_s, int(q8_two_queries), int(q8_i8mm));
        }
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
        if (profile && hc_prefill)
            fprintf(stderr, "%s hc_prefill calls=%llu\n", phase, (unsigned long long)hc_batches);
        if (profile && q4_hc)
            fprintf(stderr, "%s hc_q4_i8mm calls=%llu\n", phase, (unsigned long long)q4_mixes);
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
        if (auto_memory)
            fprintf(stderr, "%s auto_memory slots=%d samples=%d shrinks=%d\n", phase,
                    memory_policy.cap, memory_policy.samples, memory_policy.shrinks);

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
        if (draft) draft->release_dsp();
        hmx_projection = nullptr;
        hmx.reset();
        hmx_q4.reset();
        hmx_dense.reset();
        dsp_dense.reset();
        if (getenv("QSTREAM_FD_REUSE")) {
            int reused = 0;
            int rc = qstream_fd_reuse(handle, 0, &reused);
            fprintf(stderr, "fd_reuse pairs=%d release_rc=%d\n", reused, rc);
        }
        if (block) block->release_moe_prefill(handle);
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
    void check_dflash_htp() {
        check(bool(draft), "check_dflash_htp requires --draft");
        draft->check_dsp(handle);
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
                // Fast exact-order 4-tap conv1d (unchanged scalar silu and exact multiply-then-add order!)
                float *x = qkv[i].data();
                float *sc0 = state.conv.data() + ((slot + 0) % 3) * width;
                const float *sc1 = state.conv.data() + ((slot + 1) % 3) * width;
                const float *sc2 = state.conv.data() + ((slot + 2) % 3) * width;
                for (int j = first; j < first + tile; ++j) {
                    const float *fj = filter + 4 * j;
                    const float cur = x[j];
                    float v = cur * fj[3];
                    v += fj[0] * sc0[j];
                    v += fj[1] * sc1[j];
                    v += fj[2] * sc2[j];
                    sc0[j] = cur;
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
                           Batch &b, bool verify, BatchRows alpha, BatchRows beta) {
        auto start_gdn = stamp();
        int n = x.size();
        State &state = states[layer];
        const float *filter = (const float *)t(p + "ssm_conv1d.weight").data;
        const float *bias = f32_ptr(p + "ssm_dt.bias");
        const float *decay = f32_ptr(p + "ssm_a");
        const float *gamma = f32_ptr(p + "ssm_norm.weight");
        if (alpha.empty()) alpha = project_rows(t(p + "ssm_alpha.weight"), x);
        if (beta.empty()) beta = project_rows(t(p + "ssm_beta.weight"), x);
        state.delta.resize(32 * 128 * 128);
        if (verify) {
            auto &dst_delta = b.frame.front().recurrent[layer].delta;
            dst_delta.swap(spare_delta[layer]);
            if (dst_delta.size() != state.delta.size())
                dst_delta.resize(state.delta.size());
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
                // Each row keeps its own 32-step FMA chain (exact reduction order!).
                // Add prefetch for the next 4-row state block (2 KiB ahead) to hide L2/DDR latency!
                for (int j = h * 128; j < (h + 1) * 128; j += 4) {
                    float *base = state.delta.data() + j * 128;
                    if (j + 4 < (h + 1) * 128) {
                        __builtin_prefetch(base + 4 * 128, 1, 1);
                        __builtin_prefetch(base + 5 * 128, 1, 1);
                        __builtin_prefetch(base + 6 * 128, 1, 1);
                        __builtin_prefetch(base + 7 * 128, 1, 1);
                    }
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
                norm(output[i].data() + h * 128, 128, gamma);
                for (int j = h * 128; j < (h + 1) * 128; ++j)
                    output[i][j] *= sigmoid(z[i][j]);
            }
        }
        auto recurrent = stamp();
        auto out = (hmx_dense && (n >= hmx_dense_min || hmx_dense->use_narrow(n)))
            ? hmx_dense->project_gdn_out(layer, output)
            : projections(output)(t(p + "ssm_out.weight"));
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
                  PrefillPacer *pacer=nullptr, bool more_prefill=false) {
        auto checkpoint = profile ? Clock::now() : Clock::time_point{};
        const int start = position, n = int(ids.size());
        check(n > 0 && n <= context_limit - start, "unsupported target context");
        Batch b{start, std::vector<Frame>(n), std::vector<int>(n, -1)};
        BatchRows hidden = prep ? std::move(prep->hidden) : BatchRows(n, Vec(4 * HIDDEN));
        std::vector<std::array<int, 32>> predicted_next(n);
        bool have_prediction = false;
        const bool use_moe_pf = block && block->uses_moe_prefill() && !verify && n > 128;
        const bool pack_head = prefill_head_ahead && !verify && start == 0 && n > 8 && vocabulary && worker;
        const bool rank_hot = measure_hot && !verify && start == 0 && n > 8 && !use_moe_pf;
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
        BatchRows ple_keys_pre, ple_values_pre;
        bool async_ple_pre = false;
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
            // Overlap l==1 PLE Q4 key/value projections with layer 0 DSP execution
            // only when CPU PLE path is active (not needed when DSP PLE offload is enabled!).
            if (async_ple_pre && block_ple && n > 1 && !verify) {
                auto ple_proj = projections(embeddings);
                ple_keys_pre = ple_proj(t("blk.1.ple_key.weight"));
                ple_values_pre = ple_proj(t("blk.1.ple_value.weight"));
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
        const bool use_dsp_state_early = hmx_dense && !verify && n >= hmx_dense_min && use_moe_pf &&
                                         !getenv("QSTREAM_NO_GDN_PREFILL") && !getenv("QSTREAM_NO_GQA_PREFILL") &&
                                         !getenv("QSTREAM_NO_SHEXP_FUSION") && !getenv("QSTREAM_NO_DSP_STATE");
        bool bulk_cold_started = false;
        if (use_dsp_state_early && start == 0 && n >= 512) {
            std::array<int, 40> fds_all{};
            for (int li = 0; li < 40; ++li) fds_all[li] = files[li];
            bulk_cold_started = block->prime_all_resident_layers(fds_all);
        }
        if (!prep) {
            const Tensor &emb = t("token_embd.weight");
#pragma omp parallel for schedule(static) if (n >= 64)
            for (int i = 0; i < n; ++i) {
                Vec e = emb.row(ids[i]);
                for (int j = 0; j < 4; ++j)
                    std::copy(e.begin(), e.end(), hidden[i].begin() + j * HIDDEN);
            }
        }
        finish_stage(Embedding, checkpoint);
        const bool use_dsp_state = hmx_dense && !verify && n >= hmx_dense_min && use_moe_pf &&
                                   !getenv("QSTREAM_NO_GDN_PREFILL") && !getenv("QSTREAM_NO_GQA_PREFILL") &&
                                   !getenv("QSTREAM_NO_SHEXP_FUSION") && !getenv("QSTREAM_NO_DSP_STATE");
        if (use_dsp_state) {
            if (start == 0 && n >= 512 && !bulk_cold_started) block->prime_moe_layer(0, files[0]);
            auto record_tap = [&](int l, int r0) {
                if (!draft || std::find(draft->layers.begin(), draft->layers.end(), l) == draft->layers.end())
                    return;
                for (int i = r0; i < n; ++i) {
                    if (start + i < draft_tap_from) continue;
                    const Vec &h = hidden[i];
                    auto &features = b.frame[i].features;
                    size_t base = features.size();
                    features.resize(base + HIDDEN);
                    for (int j = 0; j < 4 * HIDDEN; ++j)
                        features[base + j % HIDDEN] += 0.25f * h[j];
                }
            };
            if (start + n > draft_tap_from) record_tap(0, 0);
            hmx_dense->upload_hidden(hidden);
            const bool use_dsp_ple = hmx_dense->can_dsp_ple() && getenv("QSTREAM_DSP_PLE");
            if (!prep && ple_worker) {
                // Overlap 6-thread ple_proj with layer-0 DSP only when all layers are fully resident
                // (avoids thread contention with 16GB O_DIRECT MoE readers while keeping 24GB fast).
                async_ple_pre = !use_dsp_ple && block && block->min_slot_capacity() == EXPERTS && block->fully_resident(0);
                ple_worker->submit(gather);
                pending.active = ple_worker.get();
            }
            bool pending_combine = false;
            for (int l = 0; l < 40; ++l) {
                const string p = "blk." + std::to_string(l) + ".";
                const bool tap = draft && std::find(draft->layers.begin(), draft->layers.end(), l) != draft->layers.end();
                if (l == 1) {
                    if (use_dsp_ple) {
                        if (tap && start + n > draft_tap_from) {
                            const int r0 = std::max(0, draft_tap_from - start);
                            hmx_dense->sync_hidden_to_host(n, pending_combine, r0, n - r0, hidden);
                            record_tap(l, r0);
                        }
                        auto lookup_start = stamp();
                        if (!prep && ple_worker) pending.wait();
                        else if (!prep) gather();
                        if (profile) {
                            ple_lookup_s += elapsed(lookup_start, stamp());
                            ple_gather_s += gather_s;
                            ple_read_bytes += gather_bytes;
                            ple_major_faults += gather_faults;
                        }
                        hmx_dense->ple_apply_state(n, start, pending_combine, embeddings, ple_history);
                        position = start + n - 1;
                    } else {
                        hmx_dense->sync_hidden_to_host(n, pending_combine, 0, n, hidden);
                        if (tap && start + n > draft_tap_from) record_tap(l, 0);
                        auto lookup_start = stamp();
                        if (!prep && ple_worker) pending.wait();
                        else if (!prep) gather();
                        if (profile) {
                            ple_lookup_s += elapsed(lookup_start, stamp());
                            ple_gather_s += gather_s;
                            ple_read_bytes += gather_bytes;
                            ple_major_faults += gather_faults;
                        }
                        BatchRows keys, values;
                        if (!ple_keys_pre.empty() && !ple_values_pre.empty()) {
                            keys = std::move(ple_keys_pre);
                            values = std::move(ple_values_pre);
                        } else if (block_ple && n > 1) {
                            auto ple_proj = projections(embeddings);
                            keys = ple_proj(t(p + "ple_key.weight"));
                            values = ple_proj(t(p + "ple_value.weight"));
                        }
                        if (n > 1 && !keys.empty()) {
                            ple_apply_batch(p, keys, values, hidden, start);
                        } else {
                            for (int i = 0; i < n; ++i) {
                                position = start + i;
                                if (keys.empty()) {
                                    auto key = proj(p + "ple_key", embeddings[i]);
                                    ple_apply(p, key, proj(p + "ple_value", embeddings[i]), hidden[i]);
                                } else
                                    ple_apply(p, keys[i], values[i], hidden[i]);
                            }
                        }
                        hmx_dense->upload_hidden(hidden);
                    }
                } else if (l > 1 && tap && start + n > draft_tap_from) {
                    const int r0 = std::max(0, draft_tap_from - start);
                    hmx_dense->sync_hidden_to_host(n, pending_combine, r0, n - r0, hidden);
                    record_tap(l, r0);
                }
                hmx_dense->hc_mix_state(l, false, n, pending_combine, false);
                finish_stage(AttentionMix, checkpoint);

                const auto att_begin = stamp();
                if (l % 4 != 3) {
                    if (!getenv("QSTREAM_NO_RESIDENT_GDN_STATE")) {
                        hmx_dense->gdn_prefill_state_resident(l, start, n);
                    } else {
                        hmx_dense->gdn_prefill_state(l, start, n, states[l].conv, states[l].delta);
                    }
                    if (profile) gdn_s += elapsed(att_begin, stamp());
                } else {
                    attention_block_state(p, l, n, states[l], start);
                    if (profile) gqa_s += elapsed(att_begin, stamp());
                }
                pending_combine = true;
                finish_stage(Attention, checkpoint);

                hmx_dense->hc_mix_state(l, true, n, pending_combine, true);
                finish_stage(ExpertMix, checkpoint);

                const auto fork = stamp();
                if (profile) route_s += elapsed(checkpoint, fork);
                Clock::time_point worker_start, worker_end, cpu_end;
                auto dispatch = [&] {
                    worker_start = stamp();
                    block->forward_moe_prefill_state(
                        handle, l, files[l], l + 1 < 40 ? files[l + 1] : files[0],
                        more_prefill, n, hmx_dense->route_ids_buf(), hmx_dense->route_probs_buf(), -1,
                        hmx_dense->shexp_arena(), hmx_dense->shexp_offset(l),
                        hmx_dense->sgate_arena(), hmx_dense->sgate_offset(l),
                        hmx_dense->state_arena(), hmx_dense->state_off_x(), hmx_dense->state_off_sub());
                    worker_end = stamp();
                };
                auto pack_dense = [&] {
                    if (pack_head) vocabulary->prepare_prefix(t("output.weight"), l + 1, 40);
                    cpu_end = stamp();
                };
                if (!pack_head) {
                    dispatch();
                    cpu_end = worker_start;
                } else {
                    worker->overlap(dispatch, pack_dense, 0);
                }
                if (profile) {
                    const auto resumed = stamp();
                    join_s += elapsed(fork, resumed);
                    worker_tail_s += std::max(0., elapsed(cpu_end, worker_end));
                    cpu_tail_s += std::max(0., elapsed(worker_end, cpu_end));
                }
                pending_combine = true;
                finish_stage(Experts, checkpoint);
                if (pacer) {
                    pacer->tick();
                    checkpoint = stamp();
                }
            }
            if (need_logits)
                hmx_dense->sync_hidden_to_host(n, pending_combine, n - 1, 1, hidden);
        } else {
            // A short final chunk can leave fused MoE before prefill ends.
            // Import the prefix BEFORE the host reads/updates its recurrent state.
            // The sync clears dirty flags so finish cannot overwrite this tail.
            if (hmx_dense && !hmx_dense->uses_gdn_decode() &&
                (hmx_dense->has_resident_gdn() || hmx_dense->has_pending_qsa())) {
                if (profile) fprintf(stderr, "prefill_handoff prefix=%d tail=%d gdn=%d qsa=%d\n",
                                     start, n, int(hmx_dense->has_resident_gdn()), int(hmx_dense->has_pending_qsa()));
                import_prefill_state(start, false);
            }
            if (!prep && ple_worker && getenv("QSTREAM_OVERLAP_PLE")) {
                ple_worker->submit(gather);
                pending.active = ple_worker.get();
            }
            for (int l = 0; l < 40; ++l) {
            string p = "blk." + std::to_string(l) + ".";
            trace_rows_at(start, l, "input", hidden);
            bool tap = draft && std::find(draft->layers.begin(), draft->layers.end(), l) != draft->layers.end();
            BatchRows inject;
            for (int i = 0; i < n; ++i) {
                Vec &h = hidden[i];
                if (tap && (verify || start + i >= draft_tap_from)) {
                    auto &features = b.frame[i].features;
                    size_t base = features.size();
                    features.resize(base + HIDDEN);
                    for (int j = 0; j < 4 * HIDDEN; ++j)
                        features[base + j % HIDDEN] += 0.25f * h[j];
                }
            }
            if (l == 1) {
                auto lookup_start = stamp();
                if (!prep && pending.active)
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
                    auto ple_proj = projections(embeddings);
                    keys = ple_proj(t(p + "ple_key.weight"));
                    values = ple_proj(t(p + "ple_value.weight"));
                }
                if (!verify && n > 1 && !keys.empty()) {
                    ple_apply_batch(p, keys, values, hidden, start);
                } else {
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
            }
            auto x = (hmx_dense && n >= hmx_dense_min)
                ? hmx_dense->hc_mix(l, false, hidden, inject)
                : mixes(p + "hc_attn", hidden, inject);
            trace_rows_at(start, l, "mix", x);
            trace_rows_at(start, l, "inj", inject);
            finish_stage(AttentionMix, checkpoint);
            BatchRows qkv, z, alpha, beta;
            auto att_begin = stamp();
            const bool use_fused_gdn = (l % 4 != 3) && hmx_dense && !verify && n >= hmx_dense_min && !getenv("QSTREAM_NO_GDN_PREFILL");
            const bool use_dsp_gdn_decode = (l % 4 != 3) && hmx_dense && hmx_dense->uses_gdn_decode() && n <= DEC_MAX_ROWS;
            if (l % 4 != 3 && !use_fused_gdn && !use_dsp_gdn_decode) {
                const auto &wq = t(p + "attn_qkv.weight"), &wg = t(p + "attn_gate.weight");
                if (hmx_dense && (n >= hmx_dense_min || hmx_dense->use_narrow(n)) && wq.kind == 2 && wg.kind == 2) {
                    if (hmx_dense->can_overlap()) {
                        hmx_dense->project_gdn_qkv_gate(l, x, qkv, z, [&] {
                            alpha = project_rows(t(p + "ssm_alpha.weight"), x);
                            beta = project_rows(t(p + "ssm_beta.weight"), x);
                        });
                    } else {
                        hmx_dense->project_gdn_qkv_gate(l, x, qkv, z);
                    }
                } else if (hmx_q4 && n>=32 && n%32==0 && wq.kind==2 && wg.kind==2) {
                    if (hmx_q4->can_overlap()) {
                        // Both side projections depend only on the normalized input.
                        hmx_q4->project(wq,wg,x,qkv,z,[&]{
                            alpha=project_rows(t(p+"ssm_alpha.weight"),x);
                            beta=project_rows(t(p+"ssm_beta.weight"),x);
                        });
                    } else hmx_q4->project(wq,wg,x,qkv,z);
                } else if (dsp_dense && n <= 8) {
                    qkv = dsp_dense->apply(wq, x);
                    z = dsp_dense->apply(wg, x);
                } else if (block_q4 && n > 8 && wq.kind == 2 && wg.kind == 2) {
                    LayerInput input(x, uses_pairs(wq) && uses_pairs(wg));
                    qkv = input.project(wq);
                    z = input.project(wg);
                } else if (block_q4 && n > 1 && wq.kind == 2 && wg.kind == 2) {
                    const auto &wa = t(p + "ssm_alpha.weight"), &wb = t(p + "ssm_beta.weight");
                    const bool q4_ab = (wa.kind == 2 && wb.kind == 2);
                    if (use_dense_q4(wq) && use_dense_q4(wg) && n <= 8) {
                        FourRowQ4::PackedAct pa(x, packed_i8mm);
                        qkv = dense_q4->run_packed(wq, pa);
                        z = dense_q4->run_packed(wg, pa);
                        if (q4_ab && use_dense_q4(wa) && use_dense_q4(wb)) {
                            alpha = dense_q4->run_packed(wa, pa);
                            beta = dense_q4->run_packed(wb, pa);
                        } else if (q4_ab && uses_pairs(wq) && uses_pairs(wg)) {
                            CandidateBlockInput input(x, true);
                            alpha = input.project_q4_pairs(wa);
                            beta = input.project_q4_pairs(wb);
                        }
                    } else {
                        CandidateBlockInput input(x, uses_pairs(wq) && uses_pairs(wg));
                        qkv = input.project(wq);
                        z = input.project(wg);
                        if (q4_ab && uses_pairs(wq) && uses_pairs(wg)) {
                            alpha = input.project_q4_pairs(wa);
                            beta = input.project_q4_pairs(wb);
                        }
                    }
                } else {
                    qkv = project_rows(wq, x);
                    z = project_rows(wg, x);
                }
            }
            auto after_qkv = stamp();
            trace_rows_at(start, l, "qkv", qkv);
            if (use_fused_gdn) {
                auto out = hmx_dense->gdn_prefill(l, start, x, states[l].conv, states[l].delta);
#pragma omp parallel for schedule(static) if (n >= 32)
                for (int i = 0; i < n; ++i)
                    combine(hidden[i], out[i], inject[i]);
            } else if (use_dsp_gdn_decode) {
                auto out = hmx_dense->gdn_decode_layer(l, start, x, verify);
                for (int i = 0; i < n; ++i)
                    combine(hidden[i], out[i], inject[i]);
            } else if (l % 4 == 3) {
                auto out = attention_block(p, l, x, states[l], start);
#pragma omp parallel for schedule(static) if (n >= 32)
                for (int i = 0; i < n; ++i)
                    combine(hidden[i], out[i], inject[i]);
            } else if (block_gdn && n > 1) {
                auto out = linear_block(p, l, x, qkv, z, b, verify, std::move(alpha), std::move(beta));
#pragma omp parallel for schedule(static) if (n >= 32)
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
            trace_rows_at(start, l, "attn", hidden);
            auto routed = (hmx_dense && n >= hmx_dense_min)
                ? hmx_dense->hc_mix(l, true, hidden, inject)
                : mixes(p + "hc_ffn", hidden, inject);
            trace_rows_at(start, l, "route", routed);
            finish_stage(ExpertMix, checkpoint);
            // Overlap next-layer GDN/GQA QKV projection? No, keep per-layer dataflow clean.
            // Optimize GDN conv+silu+L2norm (parallel_conv): NEON-vectorize the 4-tap conv1d and
            // L2 norm while keeping exact per-channel FP32 arithmetic!
            if (block) {
                std::vector<Route> routes;
                auto route_scores = (hmx_dense && n >= hmx_router_min)
                    ? hmx_dense->project_router(l, routed)
                    : route_projection(t(p + "ffn_gate_inp.weight"), routed);
                for (const Vec &scores : route_scores) {
                    std::array<int, EXPERTS> ids;
                    std::iota(ids.begin(), ids.end(), 0);
                    std::partial_sort(ids.begin(), ids.begin() + TOP, ids.end(),
                                      [&](int a, int b) { return scores[a] > scores[b]; });
                    Route r;
                    r.count = verify ? decode_topk : TOP;
                    float sum = 0;
                    for (int j = 0; j < TOP; ++j) {
                        r.ids[j] = ids[j];
                        if (j < r.count)
                            sum += r.probability[j] = std::exp(scores[ids[j]] - scores[ids[0]]);
                        else
                            r.probability[j] = 0.0f;
                    }
                    for (int j = 0; j < r.count; ++j) r.probability[j] /= sum;
                    routes.push_back(r);
                }
                if (route_bins && !verify && n>1) {
                    for (int b=0; b<4; ++b) {
                        int span=64<<b;
                        for (int i=0; i<n; i+=span) {
                            std::array<int,EXPERTS> counts{};
                            for (int j=i; j<std::min(i+span,n); ++j)
                                for (int k=0; k<routes[j].count; ++k) ++counts[routes[j].ids[k]];
                            for (int count:counts) ++(*route_bins)[l][b][count];
                        }
                    }
                }
                if (rank_hot && l) {
                    std::array<bool, EXPERTS> any{}, first{};
                    for (int i = 0; i < n; ++i) for (int k = 0; k < routes[i].count; ++k) {
                        const int e = routes[i].ids[k];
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
                        for (int j = 0; j < routes[i].count; ++j) {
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
                // Overlap next-layer lookahead router prediction with current-layer DSP MoE RPC!
                // On 16 GB devices, running `predict_next` inside `dense` (parallel with DSP MoE)
                // hides ~0.16 s of CPU lookahead predictor time behind the 1.8 s DSP RPC tail!
                const bool prefetch_this_batch = lookahead_prefetch &&
                                                  (n == 1 || (lookahead_multirow && verify && n <= 8));
                const bool predict_next = l + 1 < 40 && (lookahead_eval ||
                    (prefetch_this_batch && !(skip_resident_predictor && block->fully_resident(l+1))));
                const bool defer_predict = predict_next && worker && verify && !use_moe_pf && !rank_hot;
                auto run_predict = [&] {
                    const auto predict_begin = Clock::now();
                    const string next_prefix = "blk." + std::to_string(l + 1) + ".";
                    auto predicted_scores = route_projection(t(next_prefix + "ffn_gate_inp.weight"), routed);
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
                };
                if (predict_next && !defer_predict) {
                    run_predict();
                } else if (!predict_next) {
                    have_prediction = false;
                }
                BatchRows outputs, shared_rows;
                const bool adapt = verify && adaptive_wait && worker;
                auto fork = stamp();
                if (profile) route_s += elapsed(checkpoint, fork);
                Clock::time_point worker_start, worker_end, cpu_start, cpu_end;
                std::vector<BlockCache::Interval> timeline;
                BlockCache::WarmPlan next;
                const bool fused_shexp = use_moe_pf && hmx_dense && !getenv("QSTREAM_NO_SHEXP_FUSION");
                auto dispatch = [&] {
                    worker_start = stamp();
                    auto *warm = rank_hot && l < 39 ? &next : nullptr;
                    if (use_moe_pf) {
                        outputs = block->forward_moe_prefill(
                            handle, l, files[l], l + 1 < 40 ? files[l + 1] : files[0],
                            more_prefill, routed, routes, -1,
                            fused_shexp ? hmx_dense->shexp_arena() : -1,
                            fused_shexp ? hmx_dense->shexp_offset(l) : 0,
                            fused_shexp ? hmx_dense->sgate_arena() : -1,
                            fused_shexp ? hmx_dense->sgate_offset(l) : 0);
                    } else if (n<=128) {
                        outputs = block->forward(handle, l, files[l], routed, routes, !verify && n > 1,
                                                 profile ? &timeline : nullptr, warm);
                    } else {
                        // Read-only input is shared with the CPU branch. Only the last
                        // window may launch next-layer I/O on the shared reader.
                        outputs.reserve(n);
                        for (int i=0; i<n; i+=128) {
                            int end=std::min(n,i+128);
                            BatchRows input(routed.begin()+i,routed.begin()+end);
                            std::vector<Route> window(routes.begin()+i,routes.begin()+end);
                            auto part=block->forward(handle,l,files[l],input,window,true,
                                                     profile ? &timeline : nullptr,end==n ? warm : nullptr);
                            for(auto &row:part) outputs.emplace_back(std::move(row));
                        }
                    }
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
                    if (!fused_shexp) {
                        const auto &wg = t(p + "ffn_gate_shexp.weight");
                        const auto &wu = t(p + "ffn_up_shexp.weight");
                        const auto &wd = t(p + "ffn_down_shexp.weight");
                        if (decode_q2 && decode_q2_active && projection_i8mm && n >= 1 && n <= 8 &&
                            decode_q2->has(wg) && decode_q2->has(wu) && decode_q2->has(wd)) {
                            FourRowQ2::PackedAct pa_r(routed);
                            auto gates = FourRowQ2::shexp_gate_up(decode_q2->get(wg), decode_q2->get(wu), pa_r);
                            FourRowQ2::PackedAct pa_g(gates);
                            shared_rows = decode_q2->get(wd).project_packed(pa_g);
                        } else {
                            auto shared = projections(routed);
                            auto gates = shared(wg);
                            auto ups = shared(wu);
                            for (int i = 0; i < n; ++i)
                                for (int j = 0; j < WIDTH; ++j)
                                    gates[i][j] = silu(gates[i][j]) * ups[i][j];
                            shared_rows = projections(gates)(wd);
                        }
                        if (defer_predict) run_predict();
                        cpu_end = adapt ? Clock::now() : stamp();
                        if (profile) shared_s += elapsed(begin, cpu_end);
                    } else {
                        if (defer_predict) run_predict();
                        cpu_end = stamp();
                    }
                    if (pack_head) {
                        vocabulary->prepare_prefix(t("output.weight"), l + 1, 40);
                        cpu_end = stamp();
                    }
                };
                bool polled = false;
                if (fused_shexp && !pack_head && !rank_hot) {
                    dispatch();
                    cpu_start = cpu_end = worker_start;
                } else if (worker)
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
                trace_rows_at(start, l, "experts", outputs);
                trace_rows_at(start, l, "shared", shared_rows);
                if (fused_shexp) {
#pragma omp parallel for schedule(static) if (n >= 32)
                    for (int i = 0; i < n; ++i)
                        combine(hidden[i], outputs[i], inject[i]);
                } else {
                    const float *sg = f32_ptr(p + "ffn_gate_inp_shexp.weight");
                    for (int i = 0; i < n; ++i) {
                        float w = sigmoid(std::inner_product(sg, sg + HIDDEN, routed[i].begin(), 0.f));
                        float *op = outputs[i].data();
                        const float *sp = shared_rows[i].data();
                        for (int j = 0; j < HIDDEN; j += 4)
                            vst1q_f32(op + j, vfmaq_n_f32(vld1q_f32(op + j), vld1q_f32(sp + j), w));
                        combine(hidden[i], outputs[i], inject[i]);
                    }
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
        }
        position = start + n;
        if (need_logits && draft && draft->uses_dsp_head() && verify) {
            BatchRows features;
            features.reserve(n);
            for (int i = 0; i < n; ++i)
                features.push_back(mix("output_hc", hidden[i], nullptr));
            auto tokens = draft->dsp_predict_argmax(features);
            if (checked_decode_heads < check_decode_head) {
                check(bool(vocabulary), "head parity check requires CPU vocabulary");
                auto cpu_tokens = vocabulary->predict(t("output.weight"), features);
                for (int i = 0; i < n && checked_decode_heads < check_decode_head; ++i) {
                    ++checked_decode_heads;
                    mismatched_decode_heads += tokens[i] != cpu_tokens[i];
                    fprintf(stderr, "decode_head_check pos=%d row=%d dsp=%d cpu=%d checked=%d mismatches=%d\n",
                            start, i, tokens[i], cpu_tokens[i], checked_decode_heads, mismatched_decode_heads);
                }
            }
            std::copy(tokens.begin(), tokens.end(), b.outputs.begin());
        } else if (need_logits && vocabulary) {
            int first = verify ? 0 : n - 1;
            BatchRows features;
            const int cnt = n - first;
            if (verify && cnt >= 2 && cnt <= 8 && decode_q2 && decode_q2_active && projection_i8mm &&
                decode_q2->has(t("output_hc_down.weight")) && decode_q2->has(t("output_hc_up.weight"))) {
                const float *gamma = f32_ptr("output_hc_norm.weight");
                auto &z = hc_scratch;
                z.resize(cnt);
                for (auto &r : z) r.resize(4 * HIDDEN);
#pragma omp parallel for schedule(static)
                for (int k = 0; k < 4 * cnt; ++k) {
                    int offset = (k % 4) * HIDDEN;
                    hc_norm_to(z[k / 4].data() + offset, hidden[first + k / 4].data() + offset,
                               gamma + offset);
                }
                FourRowQ2::PackedAct pa_z(z);
                auto low = decode_q2->get(t("output_hc_down.weight")).hc_down_only(pa_z);
                FourRowQ2::PackedAct pa_low(low);
                features = decode_q2->get(t("output_hc_up.weight")).hc_gate(pa_low, z);
            } else {
                for (int i = first; i < n; ++i)
                    features.push_back(mix("output_hc", hidden[i], nullptr));
            }
            std::vector<int> tokens;
            if (target_sampling.enabled() || traced_logits < trace_logits_rows) {
                auto logits = vocabulary->project(t("output.weight"), features);
                auto mask = repetition.enabled()
                    ? repetition.masks(t("output.weight").rows, sampling_decode ? ids : std::vector<int>{}, cnt)
                    : std::vector<uint8_t>{};
                for (int r = 0; r < cnt; ++r) {
                    if (repetition.enabled())
                        for (size_t j = 0; j < logits[r].size(); ++j)
                            if (mask[j] & (1u << r))
                                logits[r][j] = RepetitionHistory::adjust(logits[r][j], repetition.penalty);
                    if (traced_logits < trace_logits_rows) {
                        std::vector<int> rank(logits[r].size());
                        std::iota(rank.begin(), rank.end(), 0);
                        std::partial_sort(rank.begin(), rank.begin()+32, rank.end(), [&](int a, int b) {
                            return logits[r][a] != logits[r][b] ? logits[r][a] > logits[r][b] : a < b;
                        });
                        fprintf(stderr, "target_logits position=%d top=", start + first + r + 1);
                        for(int j=0;j<32;++j) fprintf(stderr,"%d:%a,",rank[j],double(logits[r][rank[j]]));
                        fprintf(stderr,"\n");
                        if (!traced_logits) {
                            if (const char *path = getenv("QSTREAM_LOGITS_OUT")) {
                                FILE *f=fopen(path,"wb");check(f != nullptr,"cannot write logits");
                                size_t written=fwrite(logits[r].data(),sizeof(float),logits[r].size(),f);
                                int status=fclose(f);check(written==logits[r].size() && !status,"incomplete logits");
                            }
                        }
                        ++traced_logits;
                    }
                    tokens.push_back(target_sampling.enabled()
                        ? target_sampling.draw(logits[r].data(), int(logits[r].size()), uint64_t(start + first + r + 1))
                        : int(std::max_element(logits[r].begin(),logits[r].end())-logits[r].begin()));
                }
            } else tokens = repetition.enabled()
                ? vocabulary->predict_penalized(t("output.weight"), features,
                    repetition.masks(t("output.weight").rows, sampling_decode ? ids : std::vector<int>{}, cnt), repetition.penalty)
                : vocabulary->predict(t("output.weight"), features);
            std::copy(tokens.begin(), tokens.end(), b.outputs.begin() + first);
        } else if (need_logits)
            for (int i = verify ? 0 : n - 1; i < n; ++i) {
                Vec y = proj("output", mix("output_hc", hidden[i], nullptr));
                b.outputs[i] = int(std::max_element(y.begin(), y.end()) - y.begin());
            }
        finish_stage(Head, checkpoint);
        return b;
    }
    // Phase 8C-7: Zero-bubble CPU/DSP overlap between Target Commit/Rollback + Next-Round Draft Propose!
    // When DFlash2 runs on DSP (uses_dsp()), `dflash_commit` + `dflash_propose` run 100% on Hexagon DSP
    // while GDN delta state rollback (`commit` loop over 30 layers) runs 100% on ARM64 CPU!
    // Overlapping them on `worker` hides ~60-90 ms of CPU rollback + draft commit latency completely bit-exacly!
    std::vector<int> commit_and_propose(Batch &b, int used, int anchor, int steps, double &draft_s_out) {
        auto begin = stamp();
        int n = int(b.frame.size());
        check(used >= 1 && used <= n, "invalid target prefix");
        const bool dsp_gdn = hmx_dense && hmx_dense->uses_gdn_decode();
        const bool can_overlap = worker && draft && draft->uses_dsp() && !dsp_gdn && (used < n);
        if (!can_overlap) {
            commit(b, used);
            if (draft && steps > 0) {
                auto t0 = Clock::now();
                auto g = draft->propose(anchor, steps);
                draft_s_out += std::chrono::duration<double>(Clock::now() - t0).count();
                return g;
            }
            return {};
        }
        // Extract draft features BEFORE launching parallel CPU rollback so the DSP thread
        // touches ONLY `feats` + `draft` (DSP) while CPU touches ONLY `states` + `b.frame` (ARM)!
        int skipped = 0;
        while (skipped < used && b.frame[skipped].features.empty()) ++skipped;
        BatchRows feats;
        if (skipped < used) {
            feats.reserve(used - skipped);
            for (int i = skipped; i < used; ++i) feats.push_back(std::move(b.frame[i].features));
        }
        std::vector<int> guesses;
        auto dsp_work = [&] {
            if (skipped > 0) draft->skip(skipped);
            if (!feats.empty()) {
                if (feats.size() == 1) draft->commit(feats[0]);
                else draft->commit_batch(feats);
            }
            if (steps > 0) {
                auto t0 = Clock::now();
                // Run DSP 5-layer DFlash2 body ONLY on DSP thread (no OpenMP!), then CPU head after join!
                draft->propose_body_only_dsp(anchor, steps);
                draft_s_out += std::chrono::duration<double>(Clock::now() - t0).count();
            }
        };
        auto cpu_rollback = [&] {
            position = b.start + used;
            for (int l = 0; l < 40; ++l) {
                if (l % 4 == 3) {
                    if (q8_kv) {
                        states[l].q8.truncate(position);
                        if (use_qsa) states[l].qsa.truncate(position);
                    } else {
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
            if (n > 1)
                for (int l = 0; l < 40; ++l)
                    if (!b.frame[0].recurrent[l].delta.empty())
                        spare_delta[l].swap(b.frame[0].recurrent[l].delta);
        };
        worker->overlap(dsp_work, cpu_rollback, 0);
        if (profile) commit_s += elapsed(begin, stamp());
        if (steps > 0) {
            auto t0 = Clock::now();
            guesses = draft->finish_propose_head(anchor, steps);
            draft_s_out += std::chrono::duration<double>(Clock::now() - t0).count();
        }
        return guesses;
    }

    void commit(Batch &b, int used) {
        auto begin = stamp();
        int n = int(b.frame.size());
        check(used >= 1 && used <= n, "invalid target prefix");
        if (used < n) {
            position = b.start + used;
            const bool dsp_gdn = hmx_dense && hmx_dense->uses_gdn_decode();
            if (dsp_gdn)
                hmx_dense->gdn_decode_commit(used, n, b.start);
            for (int l = 0; l < 40; ++l) {
                if (l % 4 == 3) {
                    if (q8_kv) {
                        states[l].q8.truncate(position);
                        if (use_qsa) states[l].qsa.truncate(position);
                    } else {
                        states[l].k.resize(position * 512);
                        states[l].v.resize(position * 512);
                    }
                } else if (!dsp_gdn) {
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
        if (draft) {
            int skipped = 0;
            while (skipped < used && b.frame[skipped].features.empty()) ++skipped;
            if (skipped > 0) draft->skip(skipped);
            if (skipped < used) {
                BatchRows feats;
                feats.reserve(used - skipped);
                for (int i = skipped; i < used; ++i) feats.push_back(std::move(b.frame[i].features));
                if (feats.size() == 1) draft->commit(feats[0]);
                else draft->commit_batch(feats);
            }
        }
        if (profile) commit_s += elapsed(begin, stamp());
    }
    void reserve_kv(int initial_hint = 0) {
        const size_t raw_cap = std::min<size_t>(context_limit, std::max<size_t>(16384, size_t(initial_hint) + 1024));
        const size_t slab_cap = (raw_cap + 31) & ~size_t(31);
        const bool use_slab = hmx_dense && q8_kv && !getenv("QSTREAM_NO_GQA_PREFILL");
        for (int layer = 3; layer < 40; layer += 4) {
            if (q8_kv) {
                if (use_slab) hmx_dense->attach_gqa_kv(layer, states[layer].q8, slab_cap);
                else states[layer].q8.reserve(size_t(context_limit));
                if (use_qsa) states[layer].qsa.reserve(size_t(context_limit));
            }
            else {
                states[layer].k.reserve(size_t(context_limit) * 512);
                states[layer].v.reserve(size_t(context_limit) * 512);
            }
        }
    }
    long chunk_available = -1;
    void report_progress(size_t done, size_t total, double seconds) {
        chunk_available = available_kib();
        fprintf(stderr,
                "progress tokens=%zu total=%zu seconds=%.3f gqa_s=%.3f experts_s=%.3f "
                "peak_rss_kib=%ld mem_available_kib=%ld\n",
                done, total, seconds, gqa_s, phase_seconds[Experts], peak_rss_kib(), chunk_available);
    }
    void import_prefill_state(int prefix, bool keep_gdn_decode) {
        if (!keep_gdn_decode) {
            hmx_dense->sync_gdn_states_to_host([&](int l, const float *c, const float *d) {
                states[l].conv.assign(c, c + 3 * 8192);
                states[l].delta.assign(d, d + 32 * 128 * 128);
            });
        }
        hmx_dense->sync_qsa_slabs_to_host(prefix, [&](int l, qsa::Cache &c) {
            states[l].qsa = std::move(c);
        });
    }
    void finish_moe_prefill() {
        trace_begin = position;
        if (hmx_dense) {
            // Never reactivate an empty or stale DSP arena after a host tail.
            const bool release = !getenv("QSTREAM_HVX_NARROW") && !getenv("QSTREAM_KEEP_HMX_PREFILL");
            const bool keep_gdn_decode = release && getenv("QSTREAM_GDN_DECODE_HTP") &&
                                         hmx_dense->has_resident_gdn();
            import_prefill_state(position, keep_gdn_decode);
            // Free prefill-only HmxDense arenas before decode (or keep GDN decode arenas when enabled)
            if (release)
                hmx_dense->release_prefill_arenas(keep_gdn_decode);
        }
        if (block && block->uses_moe_prefill())
            check(block->release_moe_prefill(handle), "cannot release prefill staging banks");
        // Phase 8B: Activate Whole-Graph DSP DFlash2 AFTER prefill arenas (1.16 GiB + 264 MiB)
        // are released, so 16 GB peak prefill RAM is completely untouched and DSP VA has ample room!
        if (draft && getenv("QSTREAM_DFLASH_HTP") && !draft->uses_dsp()) {
            // Restrict persistent prefill worker queue to MoE only (QSTREAM_QUEUE_MOE = 1)
            // so decode MoE setup/merge keeps its fast spinning queue while DFlash2 uses worker_pool!
            if (getenv("QSTREAM_PREFILL_WORKERS"))
                qstream_prefill_queue_scope(handle, 1);
            const bool use_dsp_head = getenv("QSTREAM_DFLASH_DSP_HEAD") != nullptr;
            if (use_dsp_head) {
                // Free CPU FourRowQ4 (~310 MiB) before allocating DSP shared LM head (~303 MiB) -> net RAM <= 0!
                if (!check_decode_head) vocabulary.reset();
                draft->set_batch_head(nullptr);
            }
            draft->enable_dsp(handle, use_dsp_head);
        }
        // Phase 8A (opt-in): Expand non-uniform decode expert residency using RAM freed by
        // release_prefill_arenas() + release_moe_prefill(), BEFORE decode_warm_dense() so
        // ION allocations never evict the warmed decode dense weights from page cache.
        if (auto_memory && block && getenv("QSTREAM_ENTROPY_SLOTS") &&
            block->min_slot_capacity() < EXPERTS && getenv("QSTREAM_DECODE_GROW")) {
            const long avail_now = available_kib();
            long target_headroom_mib = 2816;
            if (const char *g_env = getenv("QSTREAM_DECODE_GROW_HEADROOM_MIB")) {
                long v = std::atol(g_env);
                if (v >= 1920 && v <= 4096) target_headroom_mib = v;
            }
            const long extra_kib = avail_now - target_headroom_mib * MemoryPolicy::MiB;
            if (extra_kib > 8L * MemoryPolicy::slot) {
                const int extra_avg = int(extra_kib / MemoryPolicy::slot / 8 * 8);
                int max_decode_avg = 176;
                if (const char *m_env = getenv("QSTREAM_DECODE_GROW_MAX_AVG")) {
                    int m = std::atoi(m_env);
                    if (m >= MemoryPolicy::floor_slots && m <= MemoryPolicy::ceiling) max_decode_avg = m;
                }
                const int target_avg = std::min(max_decode_avg, memory_policy.cap + extra_avg);
                if (target_avg > memory_policy.cap) {
                    MemoryPolicy grown = memory_policy;
                    grown.build_non_uniform(target_avg, MemoryPolicy::floor_slots, MemoryPolicy::ceiling);
                    std::array<int, 40> next_caps = memory_policy.layer_caps;
                    for (int l = 0; l < 40; ++l)
                        next_caps[l] = std::max(next_caps[l], grown.layer_caps[l]);
                    if (block->grow_idle(handle, next_caps, &files)) {
                        memory_policy.layer_caps = next_caps;
                        int tot = 0, mn = EXPERTS, mx = 0;
                        for (int c : next_caps) { tot += c; mn = std::min(mn, c); mx = std::max(mx, c); }
                        memory_policy.total_slots = tot;
                        memory_policy.min_layer_cap = mn;
                        memory_policy.max_layer_cap = mx;
                        memory_policy.cap = tot / 40;
                        memory_policy.non_uniform = (mn != mx);
                    }
                }
            }
        }
        // Phase 8C-3: Decode-only FourRowQ4 prepack for dense Q4 projections!
        // Runs AFTER release_prefill_arenas() + release_moe_prefill() free ~1.43 GiB, so 16 GB
        // prefill peak RAM is completely untouched! Uses a dynamic RAM floor (keep >= 2.2 GiB
        // MemAvailable after packing) so 24 GB packs all ~720 MiB (GDN qkv/gate/out + GQA q/k/v/out)
        // and 16 GB packs safely within its ~3.4 GiB post-prefill budget without ever risking OOM.
        if (dense_q4 && dense_q4_decode_only && !dense_q4_active) {
            const long avail_now = available_kib();
            // Required headroom floor: leave >= 2,200 MiB available after packing
            // (so decode avail_min stays well above the 1,843 MiB 16 GB safety floor!).
            const long floor_kib = 2200L * 1024L;
            const long budget_bytes = std::max(0L, avail_now - floor_kib) * 1024L;
            if (budget_bytes >= 128L * 1024L * 1024L) {
                const auto t_pack = Clock::now();
                size_t used_bytes = 0;
                int packed_cnt = 0;
                // Also avoid MADV_DONTNEED on tiny tensors (< 128 KiB, e.g. ssm_alpha/beta = 36 KiB)
                // which can share 4 KiB GGUF pages with adjacent F32 vectors (ssm_dt.bias / ssm_a / ssm_norm)!
                auto drop_raw = [&](const Tensor &tw) {
                    if (!mapping || length == 0) return;
                    const size_t bytes = tw.stride() * size_t(tw.rows);
                    if (bytes < 128 * 1024) return;
                    const size_t page = size_t(getpagesize());
                    const size_t off = size_t(tw.data - mapping);
                    const size_t b0 = (off + page - 1) & ~(page - 1);
                    const size_t b1 = std::min(length, off + bytes) & ~(page - 1);
                    if (b1 > b0) madvise(mapping + b0, b1 - b0, MADV_DONTNEED);
                };
                auto try_pack = [&](const string &name) {
                    auto it = tensors.find(name);
                    if (it == tensors.end()) return;
                    const Tensor &tw = it->second;
                    if (tw.kind != 2 || tw.cols < 1024 || tw.rows < 32 || tw.rows > 16384 || (tw.rows % 4)) return;
                    const size_t est = size_t(tw.rows / 4) * (tw.cols / 32) * 80;
                    if (used_bytes + est > size_t(budget_bytes)) return;
                    dense_q4->prepack(tw);
                    drop_raw(tw);
                    used_bytes += est;
                    ++packed_cnt;
                };
                // Priority order: highest decode time/MiB first!
                // 1. GDN attn_qkv + attn_gate (30 * 15 MiB = 450 MiB, saves ~230 ms)
                // 2. GDN ssm_out (30 * 5 MiB = 150 MiB, saves ~85 ms)
                // 3. GQA attn_q/k/v/output/idx_q (10 * 11 MiB = 110 MiB, saves ~95 ms)
                for (int l = 0; l < 40; ++l) {
                    const string lp = "blk." + std::to_string(l) + ".";
                    if (l % 4 == 3) {
                        try_pack(lp + "attn_q.weight");
                        try_pack(lp + "attn_k.weight");
                        try_pack(lp + "attn_v.weight");
                        try_pack(lp + "attn_output.weight");
                        try_pack(lp + "indexer.q_proj.weight");
                        try_pack(lp + "indexer.k_proj.weight");
                    } else {
                        try_pack(lp + "ssm_out.weight");
                        try_pack(lp + "attn_qkv.weight");
                        try_pack(lp + "attn_gate.weight");
                        try_pack(lp + "ssm_alpha.weight");
                        try_pack(lp + "ssm_beta.weight");
                    }
                }
                if (packed_cnt > 0) dense_q4_active = true;
                fprintf(stderr, "decode_dense_q4 packed=%d mib=%.1f budget_mib=%.1f avail_after_mib=%.1f time_s=%.4f\n",
                        packed_cnt, dense_q4->total_bytes() / 1048576.0, budget_bytes / 1048576.0,
                        available_kib() / 1024.0,
                        std::chrono::duration<double>(Clock::now() - t_pack).count());
            } else {
                fprintf(stderr, "decode_dense_q4 skipped avail_mib=%.1f\n", avail_now / 1024.0);
            }
        }
        // Phase 8C-4: Decode-only compact 352B SuperCell FourRowQ2 SMMLA prepack for 80 Q2_K HC!
        // Total size for all 80 HC layers = 116.2 MiB (drops 110.9 MiB raw mmap -> ~+5 MiB net RAM!).
        if (decode_q2 && !decode_q2_active && projection_i8mm) {
            const long avail_now = available_kib();
            const long floor_kib = 2400L * 1024L;
            const long budget_bytes = std::max(0L, avail_now - floor_kib) * 1024L;
            if (budget_bytes >= 32L * 1024L * 1024L) {
                const auto t_q2 = Clock::now();
                size_t used_bytes = 0;
                int packed_hcs = 0, packed_shexp = 0;
                auto drop_raw_q2 = [&](const Tensor &tw) {
                    if (!mapping || length == 0) return;
                    const size_t page = size_t(getpagesize());
                    const size_t off = size_t(tw.data - mapping);
                    const size_t b0 = (off + page - 1) & ~(page - 1);
                    const size_t b1 = std::min(length, off + tw.stride() * size_t(tw.rows)) & ~(page - 1);
                    if (b1 > b0) madvise(mapping + b0, b1 - b0, MADV_DONTNEED);
                };
                for (int l = 0; l < 40; ++l) {
                    const string lp = "blk." + std::to_string(l) + ".";
                    for (const char *hc : {"hc_attn", "hc_ffn"}) {
                        const string hp = lp + hc;
                        auto it_d = tensors.find(hp + "_down.weight");
                        auto it_i = tensors.find(hp + "_inject.weight");
                        auto it_u = tensors.find(hp + "_up.weight");
                        if (it_d == tensors.end() || it_i == tensors.end() || it_u == tensors.end()) continue;
                        const Tensor &wd = it_d->second, &wi = it_i->second, &wu = it_u->second;
                        if (wd.kind != 10 || wi.kind != 10 || wu.kind != 10) continue;
                        const size_t est = ((size_t(wd.rows / 4) * (wd.cols / 256) +
                                             size_t(wi.rows / 4) * (wi.cols / 256) +
                                             size_t(wu.rows / 4) * (wu.cols / 256)) * 352ULL);
                        if (used_bytes + est > size_t(budget_bytes)) goto done_q2_pack;
                        decode_q2->prepack(wd); drop_raw_q2(wd);
                        decode_q2->prepack(wi); drop_raw_q2(wi);
                        decode_q2->prepack(wu); drop_raw_q2(wu);
                        used_bytes += est;
                        ++packed_hcs;
                    }
                }
                // Also prepack 40 Q2_K Shared Expert triplets (gate+up+down = ~43.5 MiB total,
                // ~+2 MiB net RAM after dropping raw mmap pages!) to accelerate shared_cpu during MoE overlap.
                for (int l = 0; l < 40; ++l) {
                    const string lp = "blk." + std::to_string(l) + ".";
                    auto it_g = tensors.find(lp + "ffn_gate_shexp.weight");
                    auto it_u = tensors.find(lp + "ffn_up_shexp.weight");
                    auto it_d = tensors.find(lp + "ffn_down_shexp.weight");
                    if (it_g == tensors.end() || it_u == tensors.end() || it_d == tensors.end()) continue;
                    const Tensor &wg = it_g->second, &wu = it_u->second, &wd = it_d->second;
                    if (wg.kind != 10 || wu.kind != 10 || wd.kind != 10) continue;
                    const size_t est = ((size_t(wg.rows / 4) * (wg.cols / 256) +
                                         size_t(wu.rows / 4) * (wu.cols / 256) +
                                         size_t(wd.rows / 4) * (wd.cols / 256)) * 352ULL);
                    if (used_bytes + est > size_t(budget_bytes)) break;
                    decode_q2->prepack(wg); drop_raw_q2(wg);
                    decode_q2->prepack(wu); drop_raw_q2(wu);
                    decode_q2->prepack(wd); drop_raw_q2(wd);
                    used_bytes += est;
                    ++packed_shexp;
                }
                // Also prepack output_hc_down + output_hc_up (~1.4 MiB) to batch final head HC!
                {
                    auto it_d = tensors.find("output_hc_down.weight");
                    auto it_u = tensors.find("output_hc_up.weight");
                    if (it_d != tensors.end() && it_u != tensors.end()) {
                        const Tensor &wd = it_d->second, &wu = it_u->second;
                        if (wd.kind == 10 && wu.kind == 10) {
                            const size_t est = ((size_t(wd.rows / 4) * (wd.cols / 256) +
                                                 size_t(wu.rows / 4) * (wu.cols / 256)) * 352ULL);
                            if (used_bytes + est <= size_t(budget_bytes)) {
                                decode_q2->prepack(wd); drop_raw_q2(wd);
                                decode_q2->prepack(wu); drop_raw_q2(wu);
                                used_bytes += est;
                            }
                        }
                    }
                }
            done_q2_pack:
                if (packed_hcs > 0 || packed_shexp > 0) decode_q2_active = true;
                fprintf(stderr, "decode_hc_q2 packed_hcs=%d/80 packed_shexp=%d/40 mib=%.1f budget_mib=%.1f avail_after_mib=%.1f time_s=%.4f\n",
                        packed_hcs, packed_shexp, decode_q2->total_bytes() / 1048576.0, budget_bytes / 1048576.0,
                        available_kib() / 1024.0,
                        std::chrono::duration<double>(Clock::now() - t_q2).count());
            } else {
                fprintf(stderr, "decode_hc_q2 skipped avail_mib=%.1f\n", avail_now / 1024.0);
            }
        }
        // Drop cold 11 GiB PLE table pages and warm decode dense/router weights (~940 MiB)
        // AFTER all prefill arenas are freed and any decode slab growth is complete.
        if (mapping && length > 0 && !getenv("QSTREAM_NO_DECODE_WARM")) {
            const auto t_warm = Clock::now();
            const size_t page = size_t(getpagesize());
            size_t ple_drop_bytes = 0, dense_warm_bytes = 0;
            if (tensors.count("per_layer_token_embd.weight")) {
                const auto &table = t("per_layer_token_embd.weight");
                const size_t off = size_t(table.data - mapping);
                const size_t b0 = (off + page - 1) & ~(page - 1);
                const size_t b1 = (off + table.stride() * size_t(table.rows)) & ~(page - 1);
                if (b1 > b0) {
                    madvise(mapping + b0, b1 - b0, MADV_DONTNEED);
                    ple_drop_bytes = b1 - b0;
                }
            }
            const bool warm_dense = !getenv("QSTREAM_DECODE_SKIP_WILLNEED") &&
                (!block || block->min_slot_capacity() == EXPERTS || available_kib() >= 2200 * 1024L);
            if (warm_dense) {
                const bool skip_gdn_warm = hmx_dense && hmx_dense->uses_gdn_decode();
                for (const auto &[name, tw] : tensors) {
                    if (name == "per_layer_token_embd.weight" || name == "token_embd.weight" || name == "output.weight")
                        continue;
                    if (skip_gdn_warm &&
                        (name.find("attn_qkv.") != string::npos || name.find("attn_gate.") != string::npos ||
                         name.find("ssm_") != string::npos))
                        continue;
                    if (dense_q4 && dense_q4_active && dense_q4->has(tw))
                        continue;
                    if (decode_q2 && decode_q2_active && decode_q2->has(tw))
                        continue;
                    const size_t off = size_t(tw.data - mapping);
                    const size_t b0 = off & ~(page - 1);
                    const size_t b1 = std::min(length, (off + tw.stride() * size_t(tw.rows) + page - 1) & ~(page - 1));
                    if (b1 > b0) {
                        madvise(mapping + b0, b1 - b0, MADV_WILLNEED);
                        dense_warm_bytes += (b1 - b0);
                    }
                }
            }
            fprintf(stderr, "decode_warm_dense ple_drop_mib=%.1f dense_warm_mib=%.1f time_s=%.4f\n",
                    ple_drop_bytes / 1048576.0, dense_warm_bytes / 1048576.0,
                    std::chrono::duration<double>(Clock::now() - t_warm).count());
        }
        // Single-row execution always uses apply_gate. Match that arithmetic
        // in the speculative verifier without changing HVX prefill or draft.
        if (getenv("QSTREAM_VERIFY_SCALAR_SILU")) {
            check(block && !(decode_panel_flags & PANEL_HMX_MASK) &&
                  !qstream_panel_options(handle, decode_panel_flags & ~PANEL_VECTOR_SILU,
                                         getenv("QSTREAM_PARALLEL_MERGE") != nullptr),
                  "cannot set verification SiLU");
            fprintf(stderr, "verify_silu scalar=1\n");
        }
    }
    void adapt_memory() {
        if (!auto_memory || !position) return;
        const int pos = position;
        const int before = memory_policy.cap;
        long available = available_kib();
        // The completed batch still owns scratch at report_progress(). Keep
        // that low-water sample even when the next iteration has freed it.
        if (memory_policy.protect_verifier && chunk_available >= 0 &&
            (available < 0 || chunk_available < available)) available = chunk_available;
        chunk_available = -1;
#ifdef QSTREAM_TEST_MEMORY_PRESSURE
        if (pos >= 128 && pos <= 512 && pos%128 == 0) {
            fprintf(stderr, "test_memory_pressure position=%d\n",pos);
            available = std::min(available, memory_policy.remaining(pos) + 1480*MemoryPolicy::MiB);
        }
#endif
        const int after = memory_policy.observe(available, pos);
        if (after == before) return;
        check(block && after < before, "automatic cache policy cannot grow a live cache");
        block->shrink_idle(handle, memory_policy.layer_caps);
        fprintf(stderr, "auto_memory event=shrink position=%d slots=%d->%d available_kib=%ld "
                "kv_reserve_kib=%ld\n", pos, before, after, available,
                memory_policy.remaining(pos));
    }
};



static int benchmark_qsa(int context, int repeats) {
    check(context >= 2048 && repeats >= 1, "invalid QSA benchmark context");
    const int n_kv = std::max(context, qsa::dense_limit + 16);
    uint32_t seed = 4219;
    auto fill = [&](Vec &v) {
        for (float &x : v) {
            seed = seed * 1664525u + 1013904223u;
            x = float(int(seed >> 16) - 32768) / 16384.f;
        }
    };
    Vec k_norm(qsa::idx_dim, 1.f), q_norm(qsa::idx_dim, 1.f);
    BatchRows k_raw(n_kv, Vec(qsa::idx_dim));
    for (int t = 0; t < n_kv; ++t) fill(k_raw[t]);

    // 1. Rollback invariance on qsa::Cache.
    {
        qsa::Cache ref_cache, roll_cache;
        const int cut = n_kv - 6;
        BatchRows init(cut, Vec(qsa::idx_dim));
        for (int t = 0; t < cut; ++t) init[t] = k_raw[t];
        ref_cache.append_batch(init, 0, k_norm.data());
        roll_cache.append_batch(init, 0, k_norm.data());
        BatchRows extra(6, Vec(qsa::idx_dim)), junk(7, Vec(qsa::idx_dim));
        for (int t = 0; t < 6; ++t) extra[t] = k_raw[cut + t];
        for (int t = 0; t < 7; ++t) fill(junk[t]);
        ref_cache.append_batch(extra, cut, k_norm.data());
        roll_cache.append_batch(junk, cut, k_norm.data());
        roll_cache.truncate(cut);
        roll_cache.append_batch(extra, cut, k_norm.data());
        check(ref_cache.size() == roll_cache.size() && ref_cache.blk_k.size() == roll_cache.blk_k.size(),
              "QSA rollback size mismatch");
        check(memcmp(ref_cache.blk_k.data(), roll_cache.blk_k.data(),
                     ref_cache.blk_k.size() * sizeof(qsa::Head128)) == 0,
              "QSA rollback block mismatch");
        for (int t = (n_kv / qsa::ratio) * qsa::ratio; t < n_kv; ++t)
            check(memcmp(ref_cache.raw_ring[t & 15].data(), roll_cache.raw_ring[t & 15].data(),
                         qsa::idx_dim * sizeof(float)) == 0, "QSA rollback tail mismatch");
        fprintf(stderr, "qsa_rollback PASS context=%d\n", context);
    }

    qsa::Cache qcache;
    qcache.reserve(n_kv + 16);
    qcache.append_batch(k_raw, 0, k_norm.data());

    BatchRows q_rows(16, Vec(qsa::idx_heads * qsa::idx_dim));
    for (auto &row : q_rows) fill(row);
    std::vector<qsa::Selection> sels;
    qsa::select_blocks(qcache, q_rows, n_kv - 16, q_norm.data(), sels);

    // 2. Q8 I8MM block scorer recall vs FP32 reference.
    if (context > qsa::dense_limit) {
        int total_sel = 0, hits = 0;
        const int n_full_last = n_kv / qsa::ratio;
        std::vector<std::array<float, qsa::idx_dim>> fp_blocks(n_full_last);
        for (int b = 0; b < n_full_last; ++b) {
            std::array<float, qsa::idx_dim> pooled{};
            for (int r = 0; r < qsa::ratio; ++r)
                for (int d = 0; d < qsa::idx_dim; ++d) pooled[d] += k_raw[b * qsa::ratio + r][d] * 0.25f;
            norm(pooled.data(), qsa::idx_dim, k_norm.data());
            qsa::rope64(pooled.data(), b * qsa::ratio);
            fp_blocks[b] = pooled;
        }
        for (int r = 0; r < 16; ++r) {
            const int pos = n_kv - 16 + r;
            const int n_full = (pos + 1) / qsa::ratio;
            float qh[qsa::idx_heads][qsa::idx_dim];
            for (int h = 0; h < qsa::idx_heads; ++h) {
                std::copy_n(q_rows[r].data() + h * qsa::idx_dim, qsa::idx_dim, qh[h]);
                norm(qh[h], qsa::idx_dim, q_norm.data());
                qsa::rope64(qh[h], pos);
            }
            std::vector<float> fp_scores(n_full);
            std::vector<int> idx(n_full);
            for (int b = 0; b < n_full; ++b) {
                float sum = 0.f;
                for (int h = 0; h < qsa::idx_heads; ++h) {
                    float dot = std::inner_product(qh[h], qh[h] + qsa::idx_dim, fp_blocks[b].data(), 0.f);
                    if (dot > 0.f) sum += dot;
                }
                fp_scores[b] = sum;
                idx[b] = b;
            }
            std::nth_element(idx.begin(), idx.begin() + qsa::top_k_blocks, idx.end(),
                             [&](int a, int b) { return fp_scores[a] > fp_scores[b]; });
            std::vector<uint8_t> in_fp(n_full, 0);
            for (int j = 0; j < qsa::top_k_blocks; ++j) in_fp[idx[j]] = 1;
            total_sel += sels[r].n_blocks;
            for (int j = 0; j < sels[r].n_blocks; ++j) hits += in_fp[sels[r].blocks[j]];
        }
        const double recall = double(hits) / double(total_sel);
        fprintf(stderr, "qsa_recall recall=%.6f hits=%d total=%d\n", recall, hits, total_sel);
        check(recall >= 0.99, "QSA Q8 block selector recall below 0.99");
    }

    // 3 & 4. Check Q8 GQA kernels: head8_i8mm_qsa vs pair_qsa and all-blocks (2051) vs dense.
    q8_gqa::Cache kv;
    kv.reserve(n_kv);
    Vec k_vec(512), v_vec(512);
    for (int t = 0; t < n_kv; ++t) {
        fill(k_vec);
        fill(v_vec);
        kv.append(k_vec.data(), v_vec.data());
    }
    BatchRows att_q(1, Vec(4096));
    fill(att_q[0]);
    BatchRows out_pair(1, Vec(4096)), out_i8mm(1, Vec(4096));
    auto noop = [](int, int) {};
    std::vector<qsa::Selection> one_sel{sels.back()};
    q8_gqa::scan_qsa_decode(att_q, 256, kv, n_kv - 1, one_sel.data(), out_pair, noop);
    for (int kh = 0; kh < 2; ++kh) {
        q8_gqa::Head qh[8];
        for (int h = 0; h < 8; ++h) qh[h] = q8_gqa::pack(att_q[0].data() + (kh * 8 + h) * 256);
        std::vector<q8_gqa::Scores> sc;
        q8_gqa::Scores den{};
        q8_gqa::head8_i8mm_qsa(qh, kv, one_sel[0].blocks.data(), one_sel[0].n_blocks,
                               one_sel[0].tail_start, one_sel[0].tail_len, kh,
                               out_i8mm[0].data() + kh * 8 * 256, sc, den);
    }
    double max_abs = 0, err2 = 0, ref2 = 0;
    for (int i = 0; i < 4096; ++i) {
        double d = double(out_i8mm[0][i]) - out_pair[0][i];
        max_abs = std::max(max_abs, std::abs(d));
        err2 += d * d;
        ref2 += double(out_pair[0][i]) * out_pair[0][i];
    }
    double rel_l2 = std::sqrt(err2 / ref2);
    fprintf(stderr, "qsa_kernel_vs_pair max_abs=%.9g rel_l2=%.9g\n", max_abs, rel_l2);
    check(max_abs < 1e-5 && rel_l2 < 1e-6, "head8_i8mm_qsa vs pair_qsa mismatch");

    qsa::Selection full_sel;
    full_sel.dense = false;
    full_sel.n_blocks = 512;
    for (int b = 0; b < 512; ++b) full_sel.blocks[b] = b;
    full_sel.tail_start = 2048;
    full_sel.tail_len = 3;
    Vec out_dense(4096), out_qsa_full(4096);
    for (int kh = 0; kh < 2; ++kh) {
        q8_gqa::Head qh[8];
        for (int h = 0; h < 8; ++h) qh[h] = q8_gqa::pack(att_q[0].data() + (kh * 8 + h) * 256);
        std::vector<q8_gqa::Scores> sc1, sc2;
        q8_gqa::Scores d1{}, d2{};
        q8_gqa::head8_i8mm(qh, kv, 2051, kh, out_dense.data() + kh * 8 * 256, sc1, d1);
        q8_gqa::head8_i8mm_qsa(qh, kv, full_sel.blocks.data(), full_sel.n_blocks,
                               full_sel.tail_start, full_sel.tail_len, kh,
                               out_qsa_full.data() + kh * 8 * 256, sc2, d2);
    }
    max_abs = err2 = ref2 = 0;
    for (int i = 0; i < 4096; ++i) {
        double d = double(out_qsa_full[i]) - out_dense[i];
        max_abs = std::max(max_abs, std::abs(d));
        err2 += d * d;
        ref2 += double(out_dense[i]) * out_dense[i];
    }
    rel_l2 = std::sqrt(err2 / ref2);
    fprintf(stderr, "qsa_dense2051_exact max_abs=%.9g rel_l2=%.9g\n", max_abs, rel_l2);
    check(max_abs < 1e-5 && rel_l2 < 1e-6, "QSA 2051-token equivalence failed");

    // 5. Timing: 10 layers of single-row QSA decode + scan.
    BatchRows q_one{q_rows[0]};
    std::vector<qsa::Selection> sel_one;
    for (int run = 0; run <= repeats; ++run) {
        auto t0 = Clock::now();
        double chk = 0;
        for (int layer = 0; layer < 10; ++layer) {
            qsa::select_blocks(qcache, q_one, n_kv - 1, q_norm.data(), sel_one);
            q8_gqa::scan_qsa_decode(att_q, 256, kv, n_kv - 1, sel_one.data(), out_pair, noop);
            chk += out_pair[0][0];
        }
        double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        fprintf(stderr, "qsa_decode_10layers sample=%d seconds=%.6f ms=%.3f checksum=%.6f\n",
                run, sec, sec * 1e3, chk);
    }
    return 0;
}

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
        if (argc == 2 && string(argv[1]) == "--check-platform") {
            qstream_platform_setup();
            remote_rpc_control_unsigned_module cfg{3, 1};
            check(!remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &cfg, sizeof cfg), "DSP session");
            remote_handle64 h = 0;
            check(!qstream_open(qstream_URI "&_dom=cdsp", &h), "DSP open");
            try { qstream_platform_verify(h, true); }
            catch (...) { qstream_close(h); throw; }
            check(!qstream_close(h), "DSP close");
            return 0;
        }
        int threads = getenv("QSTREAM_THREADS") ? std::stoi(getenv("QSTREAM_THREADS")) : 6;
        check(threads >= 1 && threads <= 16, "invalid CPU thread count");
        omp_set_num_threads(threads);
        if (argc == 4 && string(argv[1]) == "--bench-qsa")
            return benchmark_qsa(std::stoi(argv[2]), std::stoi(argv[3]));
        if (argc == 4 && string(argv[1]) == "--bench-gqa")
            return getenv("QSTREAM_Q8_KV")
                ? benchmark_gqa_q8(std::stoi(argv[2]), std::stoi(argv[3]))
                : benchmark_gqa(std::stoi(argv[2]), std::stoi(argv[3]));
        check(argc == 5 || argc == 7,
              "usage: qstream root index.txt prompt.ids max_new [draft.gguf draft-index.txt]");
        qstream_platform_setup();
        OmpPhases omp_phases(qstream_selected_arch);
        omp_phases.prefill();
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
        auto launch = Clock::now();
        std::unique_ptr<DenseQ4Cache> dense_cache;
        if (getenv("QSTREAM_DENSE_Q4") || getenv("QSTREAM_DECODE_DENSE_Q4")) {
            dense_cache = std::make_unique<DenseQ4Cache>();
            dense_q4 = dense_cache.get();
            dense_q4_decode_only = getenv("QSTREAM_DECODE_DENSE_Q4") != nullptr;
            dense_q4_active = !dense_q4_decode_only;
        }
        std::unique_ptr<DecodeQ2Cache> q2_cache;
        if (getenv("QSTREAM_DECODE_HC_Q2")) {
            q2_cache = std::make_unique<DecodeQ2Cache>();
            decode_q2 = q2_cache.get();
            decode_q2_active = false;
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
        Engine engine(argv[1], argv[2], window ? window : std::max(short_context, required_context), argc == 7, argc == 7 ? argv[6] : nullptr);
        if (window) fprintf(stderr, "window=%d prompt_tokens=%zu new=%d\n", window, ids.size(), n);
        if (window || required_context > short_context)
            engine.reserve_kv(required_context);
        if (argc == 7)
            engine.load_draft(argv[5], argv[6]);
        engine.seed_repetition(ids);
        if (auto *list = getenv("QSTREAM_COMPUTE_CPUS"))
            pin_compute_team(list, threads);
        if (auto *weight = getenv("QSTREAM_PROJECTION_WEIGHT")) {
            projection_weight = std::stoi(weight);
            check(threads == 6 && getenv("QSTREAM_COMPUTE_CPUS") && projection_weight >= 100 &&
                  projection_weight <= 175, "projection weight requires six pinned threads and 100..175");
        }
        parallel_pack = getenv("QSTREAM_PARALLEL_PACK") != nullptr;
        {
            const char *lp = getenv("QSTREAM_LAYER_PACK");
            layer_pack = lp ? (std::strcmp(lp, "0") != 0) : parallel_pack;
        }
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
        {
            const char *rq = getenv("QSTREAM_REUSE_Q4");
            reuse_q4_rows = rq ? (std::strcmp(rq, "0") != 0) : projection_i8mm;
        }
        reuse_q2_rows = getenv("QSTREAM_REUSE_Q2") != nullptr;
        if (getenv("QSTREAM_CHECK_HMX_Q4")) {
            engine.check_q4(ids);
            return 0;
        }
        if (getenv("QSTREAM_CHECK_HMX_DENSE")) {
            engine.check_hmx_dense(ids);
            return 0;
        }
        if (getenv("QSTREAM_CHECK_MOE_PREFILL")) {
            engine.check_moe_prefill(ids);
            return 0;
        }
        if (getenv("QSTREAM_CHECK_GDN_PREFILL")) {
            engine.check_gdn_prefill(ids);
            return 0;
        }
        if (getenv("QSTREAM_CHECK_GQA_PREFILL")) {
            engine.check_gqa_prefill(ids);
            return 0;
        }
        if (getenv("QSTREAM_CHECK_DFLASH_HTP")) {
            engine.check_dflash_htp();
            return 0;
        }
        int chunk = 8;
        if (const char *v = getenv("QSTREAM_CHUNK"))
            chunk = std::stoi(v);
        check(chunk >= 1 && chunk <= 128, "invalid prefill chunk");
        if (const char *v=getenv("QSTREAM_DENSE_CHUNK")) {
            check(chunk==128 && getenv("QSTREAM_AUTO_MEMORY") && getenv("QSTREAM_BLOCK_GDN") &&
                  getenv("QSTREAM_Q8_I8MM"), "dense prefill requires streamed I8MM mode");
            chunk=std::stoi(v);
            check(chunk==256 || chunk==512 || chunk==1024, "invalid dense chunk");
        }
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
        engine.draft_tap_from = engine.draft ? std::max<int>(0, int(ids.size()) - Draft::SWA) : int(ids.size());
        for (size_t i = 0; i < ids.size(); i += chunk) {
            size_t end = std::min(ids.size(), i + chunk);
            engine.adapt_memory();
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
            auto batch = engine.forward(part, false, end == ids.size(), pipeline ? &current : nullptr, pacer.get(), end < ids.size());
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
        engine.finish_moe_prefill();
        omp_phases.decode();
        // Diagnostic replay uses model-generated token IDs and never changes normal decoding.
        if (const char *teacher_path = getenv("QSTREAM_TEACHER_IDS")) {
            std::ifstream source(teacher_path);
            check(bool(source), "cannot open teacher IDs");
            std::vector<int> teacher;
            int token;
            while (source >> token) {
                check(token >= 0 && token < 248320, "invalid teacher token");
                teacher.push_back(token);
            }
            check(source.eof() && !teacher.empty() && teacher.size() <= 256, "invalid teacher sequence");
            const int width = getenv("QSTREAM_TEACHER_BATCH") ? std::stoi(getenv("QSTREAM_TEACHER_BATCH")) : 1;
            const int keep = getenv("QSTREAM_TEACHER_USED") ? std::stoi(getenv("QSTREAM_TEACHER_USED")) : width;
            check(width >= 1 && width <= 8 && keep >= 1 && keep <= width && !engine.draft,
                  "teacher replay requires target-only batches of 1..8");
            fprintf(stderr, "teacher_prefill first=%d expected=%d width=%d keep=%d count=%zu\n",
                    next, teacher[0], width, keep, teacher.size());
            for (size_t i = 0; i < teacher.size();) {
                const size_t end = std::min(teacher.size(), i + width);
                std::vector<int> part(teacher.begin() + i, teacher.begin() + end);
                auto replay = engine.forward(part, part.size() > 1, true);
                const int used = std::min<int>(keep, int(part.size()));
                for (int j = 0; j < used; ++j) {
                    fprintf(stderr, "teacher_prediction index=%zu input=%d predicted=%d\n", i+j, part[j], replay.outputs[j]);
                    printf("%d\n", replay.outputs[j]);
                }
                fflush(stdout);
                engine.commit(replay, used);
                i += used;
            }
            fprintf(stderr, "teacher_replay PASS count=%zu\n", teacher.size());
            return 0;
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
        engine.observe_output(next);
        int generated = 1, proposed = 0, accepted = 0, rounds = 0;
        int max_draft = 5;
        if (const char *v = getenv("QSTREAM_DRAFT_STEPS"))
            max_draft = std::stoi(v);
        check(max_draft >= 1 && max_draft <= 7, "invalid draft width");
        const bool adaptive = getenv("QSTREAM_ADAPT_DRAFT") != nullptr;
        const bool low_draft_floor = qstream_low_draft_floor(qstream_selected_arch, ids.size(),
                                                           getenv("QSTREAM_DRAFT_LOW_FLOOR"));
        DraftDepth depth(max_draft, adaptive, ids.size() <= 1024, low_draft_floor);
        if (low_draft_floor)
            fprintf(stderr, "draft_policy low_floor=1 adaptive=%d initial=%d max=%d\n",
                    adaptive, depth.next(max_draft), max_draft);
        double draft_s = 0;
        const bool trace_decode_rounds = getenv("QSTREAM_TRACE_DECODE_ROUNDS") != nullptr;
        struct DecodeRoundTiming {
            int index;
            int start_generated;
            int generated;
            int rows;
            int accepted;
            double setup_s;
            double draft_s;
            double verify_s;
            double accept_s;
            double commit_s;
            double total_s;
        };
        std::vector<DecodeRoundTiming> decode_round_timings;
        if (trace_decode_rounds) decode_round_timings.reserve(n);
        auto *decode_pacer = getenv("QSTREAM_DECODE_PACER") ? pacer.get() : nullptr;
        std::vector<int> pending_guesses;
        while (generated < n && next != 248044 && next != 248046) {
            const auto round_begin = trace_decode_rounds ? Clock::now() : Clock::time_point{};
            const int round_start_generated = generated;
            engine.adapt_memory();
            std::vector<int> trial{next};
            int steps = depth.next(n - generated - 1);
            const auto draft_begin = trace_decode_rounds ? Clock::now() : Clock::time_point{};
            if (engine.draft && steps > 0) {
                if (!pending_guesses.empty()) {
                    trial.insert(trial.end(), pending_guesses.begin(), pending_guesses.end());
                    proposed += int(pending_guesses.size());
                    pending_guesses.clear();
                } else {
                    auto begin = Clock::now();
                    auto guesses = engine.draft->propose(next, steps);
                    draft_s += std::chrono::duration<double>(Clock::now() - begin).count();
                    trial.insert(trial.end(), guesses.begin(), guesses.end());
                    proposed += steps;
                }
            }
            const auto verify_begin = trace_decode_rounds ? Clock::now() : Clock::time_point{};
            auto batch = engine.forward(trial, trial.size() > 1, true, nullptr, decode_pacer);
            const auto accept_begin = trace_decode_rounds ? Clock::now() : Clock::time_point{};
            int used = 0;
            do {
                next = batch.outputs[used++];
                engine.observe_output(next);
                printf("%d\n", next);
                fflush(stdout);
                ++generated;
                if (next == 248044 || next == 248046 || generated == n)
                    break;
            } while (used < (int)trial.size() && next == trial[used]);
            accepted += used - 1;
            if (engine.draft) depth.observe(steps, used - 1);
            ++rounds;
            const auto commit_begin = trace_decode_rounds ? Clock::now() : Clock::time_point{};
            const bool more_rounds = (generated < n && next != 248044 && next != 248046);
            const int next_steps = (more_rounds && engine.draft) ? depth.next(n - generated - 1) : 0;
            if (more_rounds && next_steps > 0 && engine.draft && engine.draft->uses_dsp()) {
                pending_guesses = engine.commit_and_propose(batch, used, next, next_steps, draft_s);
            } else {
                engine.commit(batch, used);
            }
            if (trace_decode_rounds) {
                const auto round_end = Clock::now();
                const double setup_s = std::chrono::duration<double>(draft_begin - round_begin).count();
                const double draft_round_s = std::chrono::duration<double>(verify_begin - draft_begin).count();
                const double verify_s = std::chrono::duration<double>(accept_begin - verify_begin).count();
                const double accept_s = std::chrono::duration<double>(commit_begin - accept_begin).count();
                const double commit_s = std::chrono::duration<double>(round_end - commit_begin).count();
                const double total_s = std::chrono::duration<double>(round_end - round_begin).count();
                decode_round_timings.push_back({rounds, round_start_generated, generated,
                                                static_cast<int>(trial.size()), used - 1,
                                                setup_s, draft_round_s, verify_s, accept_s,
                                                commit_s, total_s});
            }
        }
        if (trace_decode_rounds) {
            for (const auto &r : decode_round_timings) {
                fprintf(stderr,
                        "decode_round index=%d generated=%d..%d rows=%d accepted=%d "
                        "setup_s=%.6f draft_s=%.6f verify_s=%.6f accept_s=%.6f commit_s=%.6f total_s=%.6f\n",
                        r.index, r.start_generated, r.generated, r.rows, r.accepted,
                        r.setup_s, r.draft_s, r.verify_s, r.accept_s, r.commit_s, r.total_s);
            }
        }
        fprintf(stderr, "rounds=%d proposed=%d accepted=%d draft_s=%.3f\n", rounds, proposed, accepted,
                draft_s);
        double pp = std::chrono::duration<double>(first - start).count();
        double tg = std::chrono::duration<double>(Clock::now() - first).count();
        if (adaptive) {
            fprintf(stderr, "draft_depth changes=%d", depth.changes);
            for (int k = 0; k <= max_draft; ++k) fprintf(stderr, " k%d=%d", k, depth.histogram[k]);
            fprintf(stderr, "\n");
        }
        engine.report_head_check();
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
