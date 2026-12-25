#pragma once
#include "qstream.h"
#include "expert-layout.hpp"
#include "rpcmem.h"
#include "demand-readers.hpp"
#include "direct-experts.hpp"
#include "block-channel.hpp"
#include <array>
#include <atomic>
#include <exception>
#include <memory>
#include <omp.h>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>

struct Route {
    std::array<int, TOP> ids;
    std::array<float, TOP> probability;
    // Keep the fixed-width RPC layout while allowing an experimental
    // top-k cut during decode. The inactive tail has zero probability.
    int count = TOP;
};
inline unsigned long long storage_read_bytes(const std::string &path) {
    std::ifstream io(path);
    std::string key;
    unsigned long long value;
    while (io >> key >> value)
        if (key == "read_bytes:")
            return value;
    return 0;
}
// Synchronous fd-block calls own both buffers until the DSP returns.
// RPC calls use static pointer mappings. Queue packets resolve buffers by FD.
class RpcActivation {
    const size_t bytes;
    int fd = -1;
    float *ptr = nullptr;
  public:
    explicit RpcActivation(const char *role, int rows) : bytes(size_t(rows)*HIDDEN*sizeof(float)) {
        ptr = static_cast<float *>(rpcmem_alloc_def(bytes));
        if (!ptr) throw std::runtime_error(std::string("RPC allocation failed: ") + role);
        fd = rpcmem_to_fd(ptr);
        const auto mode = getenv("QSTREAM_DSP_QUEUE") ? FASTRPC_MAP_FD : FASTRPC_MAP_STATIC;
        int rc = fd < 0 ? -1 : fastrpc_mmap(3, fd, ptr, 0, bytes, mode);
        fprintf(stderr, "rpc_activation role=%s bytes=%zu rc=%d\n", role, bytes, rc);
        if (rc) {
            rpcmem_free(ptr);
            throw std::runtime_error(std::string("RPC map failed: ") + role);
        }
    }
    RpcActivation(const RpcActivation &) = delete;
    RpcActivation &operator=(const RpcActivation &) = delete;
    float *data() const { return ptr; }
    int descriptor() const { return fd; }
    ~RpcActivation() {
        int rc = fastrpc_munmap(3, fd, ptr, bytes);
        if (!rc) rpcmem_free(ptr);
        else fprintf(stderr, "rpc_activation unmap failed rc=%d\n", rc);
    }
};
#include "gpu-experts.hpp"
class BlockCache {
    std::unique_ptr<GpuExperts> gpu;
    std::unique_ptr<RpcActivation> rpc_input, rpc_output;
    std::unique_ptr<BlockChannel> channel;
    struct Entry {
        int id = -1, age = 0;
        bool predicted = false;
        bool dirty = false;
    };
    std::array<std::vector<Entry>, 40> banks;
    std::array<int, 40> caps{};
    int cap, min_cap = 0, max_cap = 0, tick = 0;
    const bool mapped = getenv("QSTREAM_MAPPED_BLOCK") != nullptr;
    const bool explicit_sync = getenv("QSTREAM_FD_BLOCK") != nullptr;
    const bool delayed_fd = getenv("QSTREAM_DELAYED_FD") != nullptr;
    std::array<uint8_t *, 40> slabs{};
    uint8_t *staging = nullptr;
    const bool panels = getenv("QSTREAM_VECTOR_WEIGHTS") != nullptr;
    const bool packed_file = getenv("QSTREAM_PACKED_DIR") != nullptr;
    std::vector<uint8_t> scratch;
    int readers = 1;
    pid_t dispatcher_tid = 0, reader_tid = 0, prefetch_tid = 0, hit_reader_tid = 0;
    std::unique_ptr<ExpertWorker> second_reader;
    std::unique_ptr<DemandReaders> read_pool;
    std::unique_ptr<DirectExperts> direct;
    std::unique_ptr<ExpertWorker> prefetch_worker;
    std::unique_ptr<ExpertWorker> hit_reader;
    std::vector<uint8_t> prefetch_scratch;
    std::vector<uint8_t> overlap_staging;
    bool lookahead_enabled = getenv("QSTREAM_LOOKAHEAD_PREFETCH") != nullptr;
    const bool lookahead_auto = getenv("QSTREAM_LOOKAHEAD_AUTO") != nullptr;
    const bool tile_reuse = getenv("QSTREAM_PREFILL_FD_REUSE") != nullptr;
    const bool ready_first = getenv("QSTREAM_READY_FIRST") != nullptr;
    const bool adaptive_rolling = getenv("QSTREAM_ADAPTIVE_ROLLING") != nullptr;
    const bool resident_wide = getenv("QSTREAM_RESIDENT_WIDE") != nullptr;
    const int hmx_min = getenv("QSTREAM_HMX_Q2_MIN") ? std::stoi(getenv("QSTREAM_HMX_Q2_MIN")) : 0;
    size_t hot_windows = 0, hot_missing = 0, hot_groups = 0, hot_edges = 0;
    size_t resident_windows = 0, split_windows = 0;
    std::array<size_t, 33> rolling_layers{};
    const bool ready_all = getenv("QSTREAM_READY_ALL") != nullptr;
    size_t reordered_layers = 0, first_before = 0, first_after = 0;
    double reorder_s = 0;
    const bool moe_prefill = getenv("QSTREAM_MOE_PREFILL") != nullptr;
    const int moe_hmx_min = getenv("QSTREAM_MOE_HMX_MIN") ? std::stoi(getenv("QSTREAM_MOE_HMX_MIN")) : 1;
    const int dense_rows_cfg = getenv("QSTREAM_DENSE_CHUNK") ? std::stoi(getenv("QSTREAM_DENSE_CHUNK")) : 512;
    int stage_cap = 0;
    bool stage_live = false;
    std::array<uint8_t *, 2> stage_slabs{};
    std::array<int, 2> stage_layer{-1, -1};
    std::array<int, 2> stage_count{0, 0};
    std::array<bool, 2> stage_needs_inv{false, false};
    std::array<std::array<int, EXPERTS>, 2> stage_slot{};
    std::array<bool, 40> res_populated{};
    std::array<std::array<uint32_t, EXPERTS>, 40> pf_freq{};
    // Prediction controls only speculative reads, never the numerical route.
    const bool sparse_stage = getenv("QSTREAM_SPARSE_STAGE") != nullptr;
    const bool trace_stage = getenv("QSTREAM_ROUTE_HIST") != nullptr;
    size_t stage_deferred = 0, stage_refills = 0, stage_refill_calls = 0;
    double stage_refill_s = 0;
    std::unique_ptr<ExpertWorker> stage_worker;
    const bool cold_ahead = getenv("QSTREAM_MOE_COLD_AHEAD") != nullptr;
    const bool cold_rebalance = getenv("QSTREAM_MOE_COLD_REBALANCE") != nullptr;
    const bool cold_copy = getenv("QSTREAM_MOE_COLD_COPY") != nullptr;
    double cold_copy_s = 0;
    struct Promotion { int slot, expert; };
    std::array<std::vector<Promotion>, 40> promotions;
    size_t promoted = 0;
    int cold_pending = -1;
    bool bulk_active = false;
    std::array<bool, 40> bulk_ready{};
    std::array<double, 40> bulk_layer_sec{};
    std::mutex bulk_mu;
    std::condition_variable bulk_cv;
    std::exception_ptr bulk_err;
    size_t cold_layers = 0, cold_used = 0;
    double cold_sec = 0, cold_wait = 0, cold_pending_sec = 0;
    bool stage_inflight = false;
    int stage_pending_bank = -1, stage_pending_layer = -1, stage_pending_cnt = 0;
    double stage_pending_sec = 0;
    size_t moe_pf_calls = 0, moe_pf_hmx_groups = 0, moe_pf_hmx_edges = 0;
    size_t moe_pf_hvx_groups = 0, moe_pf_hvx_edges = 0;
    size_t moe_pf_res_hits = 0, moe_pf_res_reads = 0, moe_pf_stage_reads = 0;
    double moe_pf_wait_s = 0, moe_pf_rpc_s = 0;
    unsigned long long moe_pf_hmx_us = 0, moe_pf_hvx_us = 0;
    const int expert_rows = [] {
        const char *v = getenv("QSTREAM_EXPERT_ROWS");
        int n = v ? std::atoi(v) : 8;
        if (n < 8 || n > EXPERT_MAX_ROWS || (n & (n-1)))
            throw std::invalid_argument("QSTREAM_EXPERT_ROWS must be 8, 16, 32, 64 or 128");
        return n;
    }();
    const bool ahead = getenv("QSTREAM_PREFILL_AHEAD") != nullptr;
    const bool stream = getenv("QSTREAM_PREFILL_STREAM") != nullptr;
    const int hot = getenv("QSTREAM_PREFILL_HOT") ? std::stoi(getenv("QSTREAM_PREFILL_HOT")) : -1;
    const bool early_map = getenv("QSTREAM_PREFILL_MAP_AHEAD") != nullptr;
    const bool early_read = getenv("QSTREAM_PREFILL_RPC_AHEAD") != nullptr;
    double hot_map_s = 0;
    int hot_layer = -1;
    std::vector<int> hot_ids;
    size_t stream_layers = 0, stream_fallback = 0, hot_reads = 0, hot_used = 0;
    double stream_first = 0, stream_wait = 0, hot_load = 0, hot_wait = 0;
    size_t pipeline_tiles = 0, pipeline_fills = 0, pipeline_first = 0;
    double pipeline_hidden = 0, pipeline_tail = 0;
    const char *fd_overlap = getenv("QSTREAM_FD_OVERLAP");
    bool hit_overlap_enabled = getenv("QSTREAM_HIT_OVERLAP") != nullptr;
    bool prefetch_inflight = false;
    int prefetch_layer = -1, prefetch_k = 8;
    size_t prefetch_tasks = 0, prefetch_bytes = 0, prefetch_hits = 0, prefetch_wasted = 0;
    double prefetch_fill_sec = 0, prefetch_wait_sec = 0;
    std::array<pid_t, 8> pool_tids{};
    size_t stride() const { return panels ? PANEL_EXPERT : EXPERT_BYTES; }
    int layer_cap(int layer) const { return caps[layer]; }
    size_t slab_bytes(int layer) const { return size_t(caps[layer]) * stride(); }
    uint8_t *layer_slab(int layer) {
        if (!slabs[layer]) {
            const size_t bytes = slab_bytes(layer);
            auto ptr = static_cast<uint8_t *>(
                rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, explicit_sync ? RPCMEM_FLAG_UNCACHED : RPCMEM_FLAG_CACHED,
                             bytes));
            if (!ptr)
                throw std::bad_alloc();
            int rc = fastrpc_mmap(3, rpcmem_to_fd(ptr), ptr, 0, bytes,
                                  delayed_fd ? FASTRPC_MAP_FD_DELAYED :
                                  explicit_sync ? FASTRPC_MAP_FD : FASTRPC_MAP_STATIC);
            if (rc) {
                rpcmem_free(ptr);
                throw std::runtime_error("block mapping failed layer=" + std::to_string(layer) +
                                         " bytes=" + std::to_string(bytes) + " rc=" + std::to_string(rc));
            }
            slabs[layer] = ptr;
        }
        return slabs[layer];
    }
    size_t uploads = 0, calls = 0, edges = 0;
    double read_sec = 0, rpc_sec = 0;
    double load_only_sec = 0;
    const bool advise_missing = getenv("QSTREAM_ADVISE_MISSING") != nullptr;
    size_t advice_spans = 0, advice_errors = 0, advised_experts = 0;
    double advice_seconds = 0;
    // IDs are sorted by the slot reservation pass. Do not read holes or
    // use the in-memory stride for a packed-on-load shard.
    void advise_runs(int fd, const std::vector<int> &ids) {
        if (ids.size() < 2) return;
        const off_t bytes = packed_file ? PANEL_EXPERT : EXPERT_BYTES;
        auto begin = Clock::now();
        for (size_t i = 0, end; i < ids.size(); i = end) {
            end = i + 1;
            while (end < ids.size() && ids[end] == ids[end-1] + 1) ++end;
            int rc = posix_fadvise(fd, bytes * ids[i], bytes * off_t(end-i), POSIX_FADV_WILLNEED);
            ++advice_spans;
            if (rc) ++advice_errors;  // Demand reads below remain authoritative.
        }
        advised_experts += ids.size();
        advice_seconds += std::chrono::duration<double>(Clock::now() - begin).count();
    }
    size_t requested_bytes = 0, unique_requests = 0;
    size_t overlap_batches = 0, overlap_hit_edges = 0, overlap_miss_edges = 0;
    double overlap_hidden_sec = 0, overlap_tail_sec = 0, overlap_copy_sec = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point hot_begin{}, hot_end{};
    size_t early_submits = 0, early_overlaps = 0;
    double early_rpc_s = 0;
    std::vector<std::pair<Clock::time_point, Clock::time_point>> pending_rpcs;

  public:
    // One per layer. The ranker publishes once. Only dispatch writes submitted,
    // and the main thread checks it after the dispatch join.
    struct WarmPlan {
        std::atomic<bool> ready{false};
        const std::vector<int> *ids = nullptr;
        int fd = -1;
        bool submitted = false;
    };
    struct Interval {
        Clock::time_point read_begin, read_end, rpc_begin, rpc_end;
    };
    static std::array<int, 40> uniform_caps(int slots) {
        std::array<int, 40> a;
        a.fill(slots);
        return a;
    }
    explicit BlockCache(int slots) : BlockCache(uniform_caps(slots)) {}
    explicit BlockCache(const std::array<int, 40> &layer_slots) : caps(layer_slots) {
        // Only delayed mappings release the DSP address range between layers.
        // Regular FD mappings may exhaust address space below the table limit.
        if (delayed_fd && !explicit_sync)
            throw std::runtime_error("delayed mapping requires fd block");
        const int limit = !explicit_sync ? STATIC_BLOCK_SLOTS :
                          delayed_fd ? FD_BLOCK_SLOTS : PERSISTENT_FD_SLOTS;
        int total_s = 0;
        min_cap = EXPERTS;
        max_cap = 0;
        for (int l = 0; l < 40; ++l) {
            if (caps[l] < TOP || caps[l] > limit)
                throw std::runtime_error("resident slots must be 8.." + std::to_string(limit));
            min_cap = std::min(min_cap, caps[l]);
            max_cap = std::max(max_cap, caps[l]);
            total_s += caps[l];
            banks[l].resize(caps[l]);
        }
        cap = total_s / 40;
        if (explicit_sync && !mapped)
            throw std::runtime_error("fd block requires mapped mode");
        if (getenv("QSTREAM_RPC_SHARED_IO")) {
            if (!explicit_sync) throw std::invalid_argument("RPC shared I/O requires fd-block");
            const int io_rows = moe_prefill ? std::max(expert_rows, dense_rows_cfg) : expert_rows;
            rpc_input = std::make_unique<RpcActivation>("input", io_rows);
            rpc_output = std::make_unique<RpcActivation>("output", io_rows);
        }
        if (panels && !mapped)
            throw std::runtime_error("expert panels require mapped blocks");
        if (hit_overlap_enabled) {
            if (!mapped || explicit_sync)
                throw std::runtime_error("hit/read overlap requires cached mapped-block mode");
            hit_reader = std::make_unique<ExpertWorker>();

        }
        if (lookahead_enabled) {
            if (!mapped)
                throw std::runtime_error("lookahead prefetch requires mapped blocks");
            if (lookahead_auto)
                prefetch_k = min_cap >= EXPERTS ? 12 : 8;
            else if (const char *value = getenv("QSTREAM_LOOKAHEAD_K"))
                prefetch_k = std::stoi(value);
            if (prefetch_k < 1 || prefetch_k > 32 || prefetch_k + TOP > min_cap)
                throw std::runtime_error("lookahead K must fit in the mapped expert cache");
            if (lookahead_auto)
                fprintf(stderr, "lookahead_policy mode=auto slots=%d min=%d max=%d k=%d multirow=%d\n",
                        cap, min_cap, max_cap, prefetch_k, int(min_cap < EXPERTS));
            prefetch_worker = std::make_unique<ExpertWorker>();
            if (panels && !packed_file)
                prefetch_scratch.resize(EXPERT_BYTES);
        }
        if (const char *value = getenv("QSTREAM_READERS"))
            readers = std::stoi(value);
        if (getenv("QSTREAM_READER_POOL"))
            read_pool = std::make_unique<DemandReaders>(readers);
        else if (readers < 1 || readers > 4)
            throw std::runtime_error("reader count must be 1..4 without reader pool");
        else if (readers == 2)
            second_reader = std::make_unique<ExpertWorker>();
        if (getenv("QSTREAM_DIRECT_EXPERTS")) {
            if (!mapped || !panels || !packed_file || hit_overlap_enabled ||
                advise_missing || getenv("QSTREAM_RANDOM_EXPERTS"))
                throw std::invalid_argument("direct reads require mapped packed demand-only mode");
            direct = std::make_unique<DirectExperts>();
            direct->open_shards(getenv("QSTREAM_PACKED_DIR"), readers + (lookahead_enabled ? 1 : 0));
        }
        if (fd_overlap) {
            if (!direct || !read_pool || !rpc_input || getenv("QSTREAM_DSP_QUEUE") ||
                (strcmp(fd_overlap, "decode") && strcmp(fd_overlap, "all")))
                throw std::invalid_argument("invalid fd overlap configuration");
            hit_reader = std::make_unique<ExpertWorker>();
        }
        if ((early_read && (!stream || !early_map)) || ((stream || hot >= 0) && !ahead) || (early_map && hot <= 0) ||
            (hot != -1 && hot != 0 && hot != 8 && hot != 16 && hot != 32 && hot != 48 && hot != 64 && hot != 80))
            throw std::invalid_argument("invalid prefill stream/hot configuration");
        if (tile_reuse && (!ahead || !getenv("QSTREAM_FD_REUSE")))
            throw std::invalid_argument("prefill FD reuse requires ahead and FD reuse");
        if (expert_rows > 8 && (!stream || !panels || !explicit_sync || !rpc_input || getenv("QSTREAM_GPU_EXPERTS")))
            throw std::invalid_argument("wide rows require streamed FD panels without GPU split");
        if ((ready_all && !ready_first) || (ready_first && (!stream || getenv("QSTREAM_GPU_EXPERTS"))))
            throw std::invalid_argument("ready-first requires streamed experts without GPU split");
        if (adaptive_rolling && (expert_rows < 16 || getenv("QSTREAM_SERIAL_PAIR")))
            throw std::invalid_argument("adaptive rolling requires wide non-serial panels");
        if (resident_wide && (expert_rows != 128 || !ready_first || !ahead))
            throw std::invalid_argument("resident-wide requires streamed 128-row panels with ready-first and ahead");
        if (hmx_min && (expert_rows!=128 || !ahead || hmx_min<32 || hmx_min>128))
            throw std::invalid_argument("HMX Q2 requires 128-row expert windows");
        if (ahead && (!fd_overlap || strcmp(fd_overlap, "all") || min_cap < 16 * TOP))
            throw std::invalid_argument("prefill ahead requires fd overlap all and two full tiles of slots");
        if (getenv("QSTREAM_GPU_EXPERTS")) {
            if (!stream || !panels || !packed_file || !explicit_sync || getenv("QSTREAM_FAST_ACTIVATIONS"))
                throw std::invalid_argument("GPU experts require standard streamed FD panels");
            gpu = std::make_unique<GpuExperts>();
        }
        if (panels && !packed_file)
            scratch.resize(size_t(readers) * EXPERT_BYTES);
        for (auto &ss : stage_slot) ss.fill(-1);
        if (moe_prefill) {
            if (!explicit_sync || !panels || !packed_file || !direct || !read_pool || !rpc_input ||
                getenv("QSTREAM_GPU_EXPERTS"))
                throw std::invalid_argument("moe-prefill requires direct streamed FD panels with reader-pool and shared IO");
            if (min_cap < EXPERTS) stage_cap = EXPERTS - min_cap;
        }
        if (mapped)
            return;
        staging = (uint8_t *)rpcmem_alloc_def(std::min(64, min_cap) * EXPERT_BYTES);
        if (!staging)
            throw std::runtime_error("could not allocate block staging");
    }
    void open_channel(remote_handle64 h) {
        if (!rpc_input || !explicit_sync) throw std::invalid_argument("DSP queue requires shared fd-block");
        channel = std::make_unique<BlockChannel>(h);
    }
    int slot_capacity() const { return cap; }
    int min_slot_capacity() const { return min_cap; }
    int max_slot_capacity() const { return max_cap; }
    int selected_lookahead_k() const { return prefetch_k; }
    // Called between complete forward passes, with no DSP mapping or reader
    // active. Preserve recurrent state and KV; only expert residency changes.
    void shrink_idle(remote_handle64 h, int next) {
        shrink_idle(h, uniform_caps(next));
    }
    void shrink_idle(remote_handle64 h, const std::array<int, 40> &next_caps) {
        drain_moe_prefill();
        int next_min = EXPERTS, next_max = 0, next_total = 0;
        for (int c : next_caps) {
            next_min = std::min(next_min, c);
            next_max = std::max(next_max, c);
            next_total += c;
        }
        const int next_avg = next_total / 40;
        if (!delayed_fd || !stream || !packed_file || channel || gpu ||
            (lookahead_enabled && prefetch_k + TOP > next_min) ||
            hot_layer >= 0 || prefetch_inflight || !pending_rpcs.empty() ||
            next_min < 16*TOP || next_avg >= cap)
            throw std::logic_error("unsafe streamed cache resize");
        const bool restage = stage_live;
        int reused = 0;
        if (getenv("QSTREAM_FD_REUSE") && qstream_fd_reuse(h, 1, &reused))
            throw std::runtime_error("cannot drain DSP mapping on cache resize");
        if (restage && !release_moe_prefill(h))
            throw std::runtime_error("cannot resize staging banks");
        for (size_t l = 0; l < slabs.size(); ++l) {
            auto &ptr = slabs[l];
            if (!ptr) continue;
            if (fastrpc_munmap(3, rpcmem_to_fd(ptr), ptr, slab_bytes(int(l))))
                throw std::runtime_error("cannot release cached expert mapping");
            rpcmem_free(ptr);
            ptr = nullptr;
        }
        caps = next_caps;
        cap = next_avg;
        min_cap = next_min;
        max_cap = next_max;
        for (size_t l = 0; l < banks.size(); ++l) banks[l].assign(caps[l], Entry{});
        res_populated.fill(false);
        for (auto &plan : promotions) plan.clear();
        stage_layer = {-1, -1};
        stage_count = {0, 0};
        stage_needs_inv = {false, false};
        for (auto &ss : stage_slot) ss.fill(-1);
        if (restage) {
            stage_cap = min_cap < EXPERTS ? (EXPERTS - min_cap) : 0;
            init_moe_prefill(h);
        }
    }
    // Grow resident slabs on a quiescent boundary (e.g. after prefill finishes and
    // HmxDense + stage banks free ~1.4 GiB). Preserves all currently resident experts
    // in-place (copied into the larger slab), and fills newly added slots directly on demand!
    bool grow_idle(remote_handle64 h, const std::array<int, 40> &next_caps,
                   const std::array<int, 40> *files = nullptr) {
        drain_moe_prefill();
        if (!delayed_fd || !packed_file || channel || gpu ||
            hot_layer >= 0 || prefetch_inflight || !pending_rpcs.empty())
            return false;
        int reused = 0;
        if (getenv("QSTREAM_FD_REUSE") && qstream_fd_reuse(h, 1, &reused))
            return false;
        const auto t0 = Clock::now();
        int added_slots = 0, grown_layers = 0;
        for (int l = 0; l < 40; ++l) {
            const int old_c = caps[l];
            const int new_c = std::clamp(next_caps[l], old_c, int(EXPERTS));
            if (new_c <= old_c) continue;
            const size_t new_bytes = size_t(new_c) * stride();
            auto *new_ptr = static_cast<uint8_t *>(
                rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, explicit_sync ? RPCMEM_FLAG_UNCACHED : RPCMEM_FLAG_CACHED,
                             new_bytes));
            if (!new_ptr) break;
            if (fastrpc_mmap(3, rpcmem_to_fd(new_ptr), new_ptr, 0, new_bytes,
                             delayed_fd ? FASTRPC_MAP_FD_DELAYED :
                             explicit_sync ? FASTRPC_MAP_FD : FASTRPC_MAP_STATIC)) {
                rpcmem_free(new_ptr);
                break;
            }
            if (slabs[l]) {
                const size_t old_bytes = size_t(old_c) * stride();
                // Copy old slab in parallel across threads (128..144 MiB per layer, ~20-40ms total across 40 layers)
#pragma omp parallel for schedule(static) if (old_c >= 64)
                for (int s = 0; s < old_c; ++s)
                    memcpy(new_ptr + size_t(s) * stride(), slabs[l] + size_t(s) * stride(), stride());
                if (fastrpc_munmap(3, rpcmem_to_fd(slabs[l]), slabs[l], old_bytes)) {
                    fastrpc_munmap(3, rpcmem_to_fd(new_ptr), new_ptr, new_bytes);
                    rpcmem_free(new_ptr);
                    throw std::runtime_error("grow_idle unmap failed");
                }
                rpcmem_free(slabs[l]);
            }
            slabs[l] = new_ptr;
            caps[l] = new_c;
            banks[l].resize(new_c, Entry{});
            // Mark copied slots dirty for the new FD so DSP invalidates on first use.
            for (int s = 0; s < old_c; ++s)
                if (banks[l][s].id >= 0) banks[l][s].dirty = explicit_sync;
            // Optionally pre-fill newly added slots with the hottest non-resident experts
            // observed during prefill (only if QSTREAM_DECODE_GROW_PREFILL is enabled).
            if (files && read_pool && getenv("QSTREAM_DECODE_GROW_PREFILL")) {
                std::array<bool, EXPERTS> in_res{};
                for (int s = 0; s < old_c; ++s)
                    if (banks[l][s].id >= 0) in_res[banks[l][s].id] = true;
                std::vector<int> cand;
                cand.reserve(EXPERTS - old_c);
                for (int e = 0; e < EXPERTS; ++e)
                    if (!in_res[e] && pf_freq[l][e] > 0) cand.push_back(e);
                std::sort(cand.begin(), cand.end(), [&](int a, int b) {
                    return pf_freq[l][a] != pf_freq[l][b] ? pf_freq[l][a] > pf_freq[l][b] : a < b;
                });
                const int fill_n = std::min(new_c - old_c, int(cand.size()));
                if (fill_n > 0) {
                    const int fd_l = (*files)[l];
                    read_pool->read(fill_n, [&](int i, int worker) {
                        const int e = cand[i];
                        uint8_t *dst = new_ptr + size_t(old_c + i) * stride();
                        if (!direct || !direct->read(l, e, worker, dst))
                            read_expert(fd_l, e, dst, nullptr, packed_file);
                    });
                    for (int i = 0; i < fill_n; ++i)
                        banks[l][old_c + i] = {cand[i], tick, false, explicit_sync};
                    uploads += fill_n;
                    requested_bytes += size_t(fill_n) * stride();
                }
            }
            added_slots += (new_c - old_c);
            ++grown_layers;
        }
        int total_s = 0;
        min_cap = EXPERTS;
        max_cap = 0;
        for (int c : caps) {
            min_cap = std::min(min_cap, c);
            max_cap = std::max(max_cap, c);
            total_s += c;
        }
        cap = total_s / 40;
        if (added_slots > 0) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            fprintf(stderr, "decode_grow_slots layers=%d added=%d avg=%d min=%d max=%d time_s=%.4f\n",
                    grown_layers, added_slots, cap, min_cap, max_cap,
                    std::chrono::duration<double>(Clock::now() - t0).count());
        }
        return added_slots > 0;
    }
    ~BlockCache() {
        drain_moe_prefill();
        if (hot_layer >= 0) {
            try { hit_reader->wait(); } catch (...) {}
        }
        channel.reset();
        if (prefetch_inflight) {
            try { wait_prefetch(prefetch_layer); } catch (...) {}
        }
        fprintf(stderr, "block_calls=%zu edges=%zu uploads=%zu read_s=%.3f expert_rpc_s=%.3f\n", calls, edges,
                uploads, read_sec, rpc_sec);
        if (staging)
            rpcmem_free(staging);
        for (size_t b = 0; b < stage_slabs.size(); ++b)
            if (auto ptr = stage_slabs[b])
                if (!fastrpc_munmap(3, rpcmem_to_fd(ptr), ptr, size_t(stage_cap) * PANEL_EXPERT))
                    rpcmem_free(ptr);
        for (size_t l = 0; l < slabs.size(); ++l)
            if (auto ptr = slabs[l])
                if (!fastrpc_munmap(3, rpcmem_to_fd(ptr), ptr, slab_bytes(int(l))))
                    rpcmem_free(ptr);
    }
    bool uses_moe_prefill() const { return moe_prefill; }
    bool fully_resident(int layer) const {
        // prefetch() is also the join point for the previous layer.
        // Never skip it while an asynchronous read is in flight.
        if (caps.at(layer) != EXPERTS || prefetch_inflight) return false;
        const auto &bank = banks.at(layer);
        return std::all_of(bank.begin(), bank.end(), [](const Entry &e) { return e.id >= 0; });
    }
    void init_moe_prefill(remote_handle64 h) {
        if (!moe_prefill) return;
        stage_live = true; // includes fully resident starts with no staging
        if (stage_cap > 0) {
            const size_t bytes = size_t(stage_cap) * PANEL_EXPERT;
            for (int b = 0; b < 2; ++b) {
                auto ptr = static_cast<uint8_t *>(rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, bytes));
                if (!ptr) throw std::bad_alloc();
                const int fd = rpcmem_to_fd(ptr);
                int rc = fastrpc_mmap(3, fd, ptr, 0, bytes, FASTRPC_MAP_FD);
                if (rc) {
                    rpcmem_free(ptr);
                    throw std::runtime_error("moe stage mmap failed bank=" + std::to_string(b) + " rc=" + std::to_string(rc));
                }
                rc = qstream_moe_stage_map(h, b, fd, int(bytes));
                if (rc) {
                    fastrpc_munmap(3, fd, ptr, bytes);
                    rpcmem_free(ptr);
                    throw std::runtime_error("moe stage DSP map failed bank=" + std::to_string(b) + " rc=" + std::to_string(rc));
                }
                stage_slabs[b] = ptr;
            }
        }
        if ((stage_cap > 0 || cold_ahead) && !stage_worker) stage_worker = std::make_unique<ExpertWorker>();
        fprintf(stderr, "moe_prefill init cap=%d min=%d max=%d stage_cap=%d stage_mib=%.1f hmx_min=%d\n",
                cap, min_cap, max_cap, stage_cap, 2.0 * double(stage_cap) * PANEL_EXPERT / 1048576.0, moe_hmx_min);
    }
    void wait_stage() {
        if (!stage_inflight) return;
        const auto t0 = Clock::now();
        try {
            stage_worker->wait();
        } catch (...) {
            stage_layer[stage_pending_bank] = -1;
            stage_count[stage_pending_bank] = 0;
            stage_needs_inv[stage_pending_bank] = false;
            stage_slot[stage_pending_bank].fill(-1);
            stage_inflight = false;
            stage_pending_bank = stage_pending_layer = -1;
            moe_pf_wait_s += std::chrono::duration<double>(Clock::now() - t0).count();
            throw;
        }
        moe_pf_wait_s += std::chrono::duration<double>(Clock::now() - t0).count();
        read_sec += stage_pending_sec;
        load_only_sec += stage_pending_sec;
        auto &plan = promotions[stage_pending_layer];
        if (!plan.empty()) {
            // The worker has finished both the temporary and resident writes.
            // Publish only now. DSP invalidation happens on the next use.
            for (const auto &p : plan)
                banks[stage_pending_layer][p.slot] = {p.expert, tick, false, true};
            promoted += plan.size();
            moe_pf_res_reads += plan.size();
            uploads += plan.size();
            requested_bytes += plan.size() * PANEL_EXPERT;
            plan.clear();
        }
        moe_pf_stage_reads += stage_pending_cnt;
        uploads += stage_pending_cnt;
        requested_bytes += size_t(stage_pending_cnt) * PANEL_EXPERT;
        stage_layer[stage_pending_bank] = stage_pending_layer;
        stage_count[stage_pending_bank] = stage_pending_cnt;
        stage_needs_inv[stage_pending_bank] = true;
        stage_inflight = false;
        stage_pending_bank = stage_pending_layer = -1;
        stage_pending_cnt = 0;
        stage_pending_sec = 0;
    }
    // Cold prefill has no routing history. Fill a complete layer into its
    // existing resident slab and the opposite staging bank. The DSP never
    // maps the resident slab until the producer has joined. No extra slab.
    void prime_moe_layer(int layer, int fd) {
        const int lcap = caps.at(layer);
        const int lstg = EXPERTS - lcap;
        if (!cold_ahead || !stage_worker || res_populated.at(layer) || slabs.at(layer) ||
            lstg > stage_cap || fd < 0) return;
        if (stage_inflight || cold_pending >= 0)
            throw std::logic_error("overlapping cold and staged expert reads");
        uint8_t *res = layer_slab(layer);
        uint8_t *tmp = stage_slabs[layer & 1];
        if (lstg && !tmp) throw std::logic_error("absent cold staging bank");
        stage_worker->submit([this, layer, fd, res, tmp, lcap] {
            const auto begin = Clock::now();
            read_pool->read(EXPERTS, [&](int e, int worker) {
                uint8_t *dst = e < lcap ? res + size_t(e) * PANEL_EXPERT
                                        : tmp + size_t(e - lcap) * PANEL_EXPERT;
                if (!direct->read(layer, e, worker, dst))
                    read_expert(fd, e, dst, nullptr, packed_file);
            });
            std::atomic_thread_fence(std::memory_order_release);
            cold_pending_sec = std::chrono::duration<double>(Clock::now() - begin).count();
        });
        cold_pending = layer;
    }
    bool prime_all_resident_layers(const std::array<int, 40> &fds) {
        if (!cold_ahead || !stage_worker || stage_inflight || cold_pending >= 0 || bulk_active)
            return false;
        if (getenv("QSTREAM_NO_BULK_COLD")) return false;
        for (int l = 0; l < 40; ++l) {
            if (caps.at(l) != EXPERTS || res_populated.at(l) || slabs.at(l) || fds[l] < 0)
                return false;
        }
        std::array<uint8_t *, 40> res_ptrs{};
        for (int l = 0; l < 40; ++l)
            res_ptrs[l] = layer_slab(l);
        {
            std::lock_guard<std::mutex> lk(bulk_mu);
            bulk_ready.fill(false);
            bulk_layer_sec.fill(0.0);
            bulk_err = nullptr;
        }
        bulk_active = true;
        stage_worker->submit([this, fds, res_ptrs] {
            try {
                for (int l = 0; l < 40; ++l) {
                    const auto t0 = Clock::now();
                    uint8_t *res = res_ptrs[l];
                    const int fd = fds[l];
                    read_pool->read(EXPERTS, [&](int e, int worker) {
                        uint8_t *dst = res + size_t(e) * PANEL_EXPERT;
                        if (!direct->read(l, e, worker, dst))
                            read_expert(fd, e, dst, nullptr, packed_file);
                    });
                    std::atomic_thread_fence(std::memory_order_release);
                    const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
                    {
                        std::lock_guard<std::mutex> lk(bulk_mu);
                        bulk_layer_sec[l] = dt;
                        bulk_ready[l] = true;
                    }
                    bulk_cv.notify_all();
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(bulk_mu);
                    bulk_err = std::current_exception();
                    bulk_ready.fill(true);
                }
                bulk_cv.notify_all();
            }
        });
        return true;
    }
    bool wait_bulk_layer(int layer) {
        if (!bulk_active || res_populated.at(layer)) return false;
        const auto begin = Clock::now();
        {
            std::unique_lock<std::mutex> lk(bulk_mu);
            bulk_cv.wait(lk, [&] { return bulk_ready[layer] || bulk_err; });
            if (bulk_err) {
                auto err = bulk_err;
                bulk_err = nullptr;
                lk.unlock();
                stage_worker->wait();
                bulk_active = false;
                std::rethrow_exception(err);
            }
        }
        cold_wait += std::chrono::duration<double>(Clock::now() - begin).count();
        const double dt = bulk_layer_sec[layer];
        cold_sec += dt;
        read_sec += dt;
        load_only_sec += dt;
        ++tick;
        for (int e = 0; e < EXPERTS; ++e) banks[layer][e] = {e, tick, false, true};
        ++cold_layers;
        moe_pf_res_reads += EXPERTS;
        uploads += EXPERTS;
        requested_bytes += size_t(EXPERTS) * PANEL_EXPERT;
        res_populated[layer] = true;
        if (layer == 39) {
            stage_worker->wait();
            bulk_active = false;
        }
        return true;
    }
    void wait_cold() {
        if (cold_pending < 0) return;
        const int layer = cold_pending, b = layer & 1;
        const int lcap = caps.at(layer);
        const int lstg = EXPERTS - lcap;
        cold_pending = -1;
        const auto begin = Clock::now();
        stage_worker->wait();
        cold_wait += std::chrono::duration<double>(Clock::now() - begin).count();
        cold_sec += cold_pending_sec;
        read_sec += cold_pending_sec;
        load_only_sec += cold_pending_sec;
        ++tick;
        for (int e = 0; e < lcap; ++e) banks[layer][e] = {e, tick, false, true};
        if (lstg) {
            stage_slot[b].fill(-1);
            for (int e = lcap; e < EXPERTS; ++e) stage_slot[b][e] = e - lcap;
            stage_layer[b] = layer;
            stage_count[b] = lstg;
            stage_needs_inv[b] = true;
        }
        ++cold_layers;
        moe_pf_res_reads += lcap;
        moe_pf_stage_reads += lstg;
        uploads += EXPERTS;
        requested_bytes += size_t(EXPERTS) * PANEL_EXPERT;
        res_populated[layer] = true;
    }
    void drain_moe_prefill() {
        if (bulk_active) {
            stage_worker->wait();
            bulk_active = false;
        }
        wait_cold();
        if (stage_inflight) wait_stage();
    }
    bool release_moe_prefill(remote_handle64 h) {
        drain_moe_prefill();
        stage_live = false;
        if (!moe_prefill || stage_cap <= 0) return true;
        const size_t bytes = size_t(stage_cap) * PANEL_EXPERT;
        for (int b = 1; b >= 0; --b) {
            if (!stage_slabs[b]) continue;
            if (qstream_moe_stage_unmap(h, b) ||
                fastrpc_munmap(3, rpcmem_to_fd(stage_slabs[b]), stage_slabs[b], bytes))
                return false;
            rpcmem_free(stage_slabs[b]);
            stage_slabs[b] = nullptr;
        }
        stage_cap = 0;
        return true;
    }
    uint8_t *prepare_moe_prefill_slots(int layer, int fd, int next_fd, bool prefetch_next,
                                       const int *route_ids, int n,
                                       std::vector<int> &res_dirty, std::vector<int> &stage_dirty,
                                       std::array<int, EXPERTS> &slot_map, size_t &active_count) {
        const bool bulk_ready_now = wait_bulk_layer(layer);
        const bool cold_ready = bulk_ready_now || (cold_pending == layer);
        if (cold_pending >= 0 && cold_pending != layer) throw std::logic_error("cold prefill layer order");
        wait_cold();
        const double wait_before = moe_pf_wait_s;
        wait_stage();
        uint8_t *slab = layer_slab(layer);
        auto &bank = banks[layer];
        const int lcap = caps[layer];
        const int bank_idx = layer & 1;

        std::array<int, EXPERTS> freq{};
        for (int i = 0; i < n * TOP; ++i) {
            if (unsigned(route_ids[i]) >= EXPERTS) throw std::runtime_error("bad MoE expert id");
            ++freq[route_ids[i]];
            ++pf_freq[layer][route_ids[i]];
        }
        std::vector<int> active;
        active.reserve(EXPERTS);
        for (int e = 0; e < EXPERTS; ++e)
            if (freq[e]) active.push_back(e);
        active_count = active.size();
        if (cold_ready) cold_used += active_count;
        // Stage-free hot-promotion: during chunk 0 cold_ahead, layer l's non-resident experts
        // are in stage_slabs[b]. With cold_copy enabled, promote_from_stage copies promoted
        // experts from stage into resident slab in parallel across threads.
        if (cold_ready && cold_rebalance && lcap < EXPERTS) {
            std::array<int, EXPERTS> ranked;
            for (int e = 0; e < EXPERTS; ++e) ranked[e] = e;
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                return freq[a] != freq[b] ? freq[a] > freq[b] : a < b;
            });
            auto &plan = promotions[layer];
            plan.clear();
            int victim = EXPERTS;
            for (int i = 0; i < lcap; ++i) {
                if (ranked[i] < lcap) continue;
                do { --victim; } while (victim >= lcap && ranked[victim] >= lcap);
                if (victim < lcap) throw std::logic_error("cold residency plan");
                plan.push_back({ranked[victim], ranked[i]});
            }
        }
        // Note: on the final prefill chunk (!prefetch_next), we will promote hot experts
        // after the RPC using promote_from_stage(). That requires stage_layer[bank_idx] == layer.
        const bool final_rebalance = !cold_ready && !prefetch_next && cold_copy && lcap < EXPERTS &&
                                     getenv("QSTREAM_FINAL_REBALANCE") != nullptr;

        res_dirty.clear();
        stage_dirty.clear();
        std::array<int, EXPERTS> res_pos;
        res_pos.fill(-1);
        for (int s = 0; s < lcap; ++s)
            if (bank[s].id >= 0) res_pos[bank[s].id] = s;

        // The fused DSP-state path bypasses the Host route histogram. Record
        // the actual active and resident sets before any synchronous refill.
        if (trace_stage) {
            char masks[2][EXPERTS / 4 + 1]{};
            for (int i = 0; i < EXPERTS; i += 4) {
                int a = 0, r = 0;
                for (int j = 0; j < 4; ++j) {
                    a |= (freq[i + j] > 0) << j;
                    r |= (res_pos[i + j] >= 0) << j;
                }
                masks[0][i/4] = "0123456789abcdef"[a];
                masks[1][i/4] = "0123456789abcdef"[r];
            }
            fprintf(stderr, "stage_hist layer=%d rows=%d active=%s resident=%s wait_us=%.0f\n",
                    layer, n, masks[0], masks[1], (moe_pf_wait_s - wait_before) * 1e6);
        }

        if (!res_populated[layer]) {
            std::sort(active.begin(), active.end(), [&](int a, int b) {
                return freq[a] != freq[b] ? freq[a] > freq[b] : a < b;
            });
            const int n_res = std::min(lcap, int(active.size()));
            const int n_stg = int(active.size()) - n_res;
            if (n_stg > stage_cap)
                throw std::runtime_error("moe_prefill active overflow for stage_cap");

            struct LoadItem { int expert; uint8_t *dst; };
            std::vector<LoadItem> jobs;
            jobs.reserve(active.size());
            ++tick;
            for (int s = 0; s < n_res; ++s) {
                const int e = active[s];
                bank[s] = {e, tick, false, false};
                res_pos[e] = s;
                res_dirty.push_back(s);
                jobs.push_back({e, slab + size_t(s) * PANEL_EXPERT});
            }
            if (n_stg > 0) {
                stage_slot[bank_idx].fill(-1);
                for (int s = 0; s < n_stg; ++s) {
                    const int e = active[n_res + s];
                    stage_slot[bank_idx][e] = s;
                    stage_dirty.push_back(s);
                    jobs.push_back({e, stage_slabs[bank_idx] + size_t(s) * PANEL_EXPERT});
                }
                stage_layer[bank_idx] = layer;
                stage_count[bank_idx] = n_stg;
                stage_needs_inv[bank_idx] = false;
            }
            const auto t0 = Clock::now();
            read_pool->read(int(jobs.size()), [&](int i, int worker) {
                if (!direct->read(layer, jobs[i].expert, worker, jobs[i].dst))
                    read_expert(fd, jobs[i].expert, jobs[i].dst, nullptr, packed_file);
            });
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            read_sec += sec;
            load_only_sec += sec;
            moe_pf_res_reads += n_res;
            moe_pf_stage_reads += n_stg;
            uploads += jobs.size();
            requested_bytes += jobs.size() * PANEL_EXPERT;
            res_populated[layer] = true;
        } else {
            std::vector<int> free_res;
            for (int s = 0; s < lcap; ++s)
                if (bank[s].id < 0) free_res.push_back(s);
            std::vector<int> missing_nonres;
            for (int e : active) {
                if (res_pos[e] >= 0) {
                    if (!cold_ready) ++moe_pf_res_hits;
                    if (bank[res_pos[e]].dirty) {
                        bank[res_pos[e]].dirty = false;
                        res_dirty.push_back(res_pos[e]);
                    }
                    continue;
                }
                if (!free_res.empty()) {
                    missing_nonres.push_back(e);
                }
            }
            if (!free_res.empty() && !missing_nonres.empty()) {
                const int fill_n = std::min(int(free_res.size()), int(missing_nonres.size()));
                const auto t0 = Clock::now();
                read_pool->read(fill_n, [&](int i, int worker) {
                    const int e = missing_nonres[i];
                    const int s = free_res[i];
                    auto dst = slab + size_t(s) * PANEL_EXPERT;
                    if (!direct->read(layer, e, worker, dst))
                        read_expert(fd, e, dst, nullptr, packed_file);
                });
                const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                read_sec += sec;
                load_only_sec += sec;
                moe_pf_res_reads += fill_n;
                uploads += fill_n;
                requested_bytes += size_t(fill_n) * PANEL_EXPERT;
                ++tick;
                for (int i = 0; i < fill_n; ++i) {
                    const int e = missing_nonres[i];
                    const int s = free_res[i];
                    bank[s] = {e, tick, false, false};
                    res_pos[e] = s;
                    res_dirty.push_back(s);
                }
            }
            std::vector<int> need_stage;
            for (int e : active)
                if (res_pos[e] < 0) need_stage.push_back(e);
            if (!need_stage.empty()) {
                if (stage_cap <= 0)
                    throw std::runtime_error("moe_prefill unexpected stage need with stage_cap=0");
                bool all_staged = (stage_layer[bank_idx] == layer);
                // wait_stage joined all writers. Keep their slot indices and
                // append only missing IDs, publishing after all reads succeed.
                if (sparse_stage && all_staged && stage_needs_inv[bank_idx]) {
                    std::vector<int> missing;
                    for (int e : need_stage)
                        if (stage_slot[bank_idx][e] < 0) missing.push_back(e);
                    // Repeated same-layer calls can change resident membership.
                    // If the union no longer fits, use the dense rebuild below.
                    if (!missing.empty() && stage_count[bank_idx] + int(missing.size()) <= stage_cap) {
                        const int base = stage_count[bank_idx], count = int(missing.size());
                        const auto t0 = Clock::now();
                        read_pool->read(count, [&](int i, int worker) {
                            auto dst = stage_slabs[bank_idx] + size_t(base + i) * PANEL_EXPERT;
                            if (!direct->read(layer, missing[i], worker, dst))
                                read_expert(fd, missing[i], dst, nullptr, packed_file);
                        });
                        const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
                        read_sec += dt;
                        load_only_sec += dt;
                        stage_refill_s += dt;
                        ++stage_refill_calls;
                        stage_refills += count;
                        moe_pf_stage_reads += count;
                        uploads += count;
                        requested_bytes += size_t(count) * PANEL_EXPERT;
                        for (int i = 0; i < count; ++i) stage_slot[bank_idx][missing[i]] = base + i;
                        stage_count[bank_idx] += count;
                        stage_needs_inv[bank_idx] = true;
                    }
                }
                if (all_staged) {
                    for (int e : need_stage)
                        if (stage_slot[bank_idx][e] < 0) { all_staged = false; break; }
                }
                if (all_staged) {
                    if (stage_needs_inv[bank_idx]) {
                        stage_dirty.reserve(stage_count[bank_idx]);
                        for (int s = 0; s < stage_count[bank_idx]; ++s)
                            stage_dirty.push_back(s);
                        stage_needs_inv[bank_idx] = false;
                    }
                } else {
                    if (int(need_stage.size()) > stage_cap)
                        throw std::runtime_error("moe_prefill sync stage overflow");
                    stage_slot[bank_idx].fill(-1);
                    const int n_stg = int(need_stage.size());
                    const auto t0 = Clock::now();
                    read_pool->read(n_stg, [&](int i, int worker) {
                        const int e = need_stage[i];
                        auto dst = stage_slabs[bank_idx] + size_t(i) * PANEL_EXPERT;
                        if (!direct->read(layer, e, worker, dst))
                            read_expert(fd, e, dst, nullptr, packed_file);
                    });
                    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
                    read_sec += sec;
                    load_only_sec += sec;
                    moe_pf_stage_reads += n_stg;
                    uploads += n_stg;
                    requested_bytes += size_t(n_stg) * PANEL_EXPERT;
                    for (int i = 0; i < n_stg; ++i) {
                        stage_slot[bank_idx][need_stage[i]] = i;
                        stage_dirty.push_back(i);
                    }
                    stage_layer[bank_idx] = layer;
                    stage_count[bank_idx] = n_stg;
                    stage_needs_inv[bank_idx] = false;
                }
            }
        }

        slot_map.fill(-1000000);
        for (int e : active) {
            if (res_pos[e] >= 0) slot_map[e] = res_pos[e];
            else if (stage_cap > 0 && stage_slot[bank_idx][e] >= 0) slot_map[e] = -1 - stage_slot[bank_idx][e];
            else throw std::runtime_error("moe_prefill unmapped expert");
        }
        // Final prefill chunk rebalance (placed AFTER stage_layer[bank_idx] is guaranteed populated):
        // promote the top-lcap experts by cumulative prefill frequency + 4x final-chunk recency boost
        // from stage into resident slots via zero-UFS parallel memcpy after the RPC!
        if (final_rebalance && stage_layer[bank_idx] == layer && stage_count[bank_idx] > 0) {
            std::array<int, EXPERTS> ranked;
            for (int e = 0; e < EXPERTS; ++e) ranked[e] = e;
            std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                const uint64_t sa = uint64_t(pf_freq[layer][a]) + 4ULL * uint64_t(freq[a]);
                const uint64_t sb = uint64_t(pf_freq[layer][b]) + 4ULL * uint64_t(freq[b]);
                return sa != sb ? sa > sb : a < b;
            });
            std::array<bool, EXPERTS> want{};
            for (int i = 0; i < lcap; ++i) want[ranked[i]] = true;
            std::vector<int> victim_slots;
            for (int s = 0; s < lcap; ++s)
                if (bank[s].id >= 0 && !want[bank[s].id]) victim_slots.push_back(s);
            auto &plan = promotions[layer];
            plan.clear();
            size_t vi = 0;
            for (int i = 0; i < lcap && vi < victim_slots.size(); ++i) {
                const int e = ranked[i];
                if (res_pos[e] >= 0) continue;
                if (stage_slot[bank_idx][e] >= 0)
                    plan.push_back({victim_slots[vi++], e});
            }
        }

        const int next_layer = (layer + 1 < 40) ? (layer + 1) : (prefetch_next ? 0 : -1);
        const int next_bank = next_layer & 1;
        if (cold_ready && !bulk_ready_now && !bulk_active && layer < 39) prime_moe_layer(next_layer, next_fd);
        if (stage_cap > 0 && next_layer >= 0 && res_populated[next_layer] && next_bank != bank_idx) {
            std::array<bool, EXPERTS> is_res{};
            for (const auto &en : banks[next_layer])
                if (en.id >= 0) is_res[en.id] = true;
            const auto &plan = promotions[next_layer];
            for (const auto &p : plan) {
                is_res[banks[next_layer][p.slot].id] = false;
                is_res[p.expert] = true;
            }
            std::vector<int> next_ids;
            next_ids.reserve(stage_cap);
            for (int e = 0; e < EXPERTS; ++e)
                if (!is_res[e]) next_ids.push_back(e);
            if (int(next_ids.size()) <= stage_cap && !next_ids.empty()) {
                // Never prune the promotion list. Keep the existing dense
                // dispatch when the layer has no history or queued promotions.
                if (sparse_stage && plan.empty()) {
                    auto end = std::remove_if(next_ids.begin(), next_ids.end(),
                        [&](int e) { return pf_freq[next_layer][e] == 0; });
                    if (end != next_ids.begin()) {
                        stage_deferred += size_t(next_ids.end() - end);
                        next_ids.erase(end, next_ids.end());
                    }
                }
                stage_slot[next_bank].fill(-1);
                for (int i = 0; i < int(next_ids.size()); ++i)
                    stage_slot[next_bank][next_ids[i]] = i;
                stage_layer[next_bank] = -1;
                stage_pending_bank = next_bank;
                stage_pending_layer = next_layer;
                stage_pending_cnt = int(next_ids.size());
                stage_pending_sec = 0;
                uint8_t *dst_slab = stage_slabs[next_bank];
                stage_worker->submit([this, next_layer, next_fd, dst_slab, ids = std::move(next_ids)] {
                    const auto t0 = Clock::now();
                    const auto &promote = promotions[next_layer];
                    read_pool->read(int(ids.size() + promote.size()), [&](int i, int worker) {
                        const bool tmp = size_t(i) < ids.size();
                        const int e = tmp ? ids[i] : promote[i - ids.size()].expert;
                        auto ptr = tmp ? dst_slab + size_t(i) * PANEL_EXPERT
                                       : slabs[next_layer] + size_t(promote[i - ids.size()].slot) * PANEL_EXPERT;
                        if (!direct->read(next_layer, e, worker, ptr))
                            read_expert(next_fd, e, ptr, nullptr, packed_file);
                    });
                    std::atomic_thread_fence(std::memory_order_release);
                    stage_pending_sec = std::chrono::duration<double>(Clock::now() - t0).count();
                });
                stage_inflight = true;
            }
        }
        return slab;
    }

    // Called after the synchronous HMX/HVX RPC. The reader may be filling
    // the opposite bank, but neither it nor the DSP owns this bank now.
    void promote_from_stage(int layer) {
        auto &plan = promotions[layer];
        if (!cold_copy || plan.empty()) return;
        const int b = layer & 1;
        if (stage_layer[b] != layer || (stage_inflight && stage_pending_bank == b) ||
            (cold_pending >= 0 && (cold_pending & 1) == b))
            throw std::logic_error("cold promotion bank ownership");
        const auto begin = Clock::now();
        const int n_plan = int(plan.size());
#pragma omp parallel for schedule(static) if (n_plan >= 8)
        for (int i = 0; i < n_plan; ++i) {
            const auto &p = plan[i];
            const int src = stage_slot[b][p.expert];
            if (src < 0 || src >= stage_cap) continue;
            memcpy(slabs[layer] + size_t(p.slot) * PANEL_EXPERT,
                   stage_slabs[b] + size_t(src) * PANEL_EXPERT, PANEL_EXPERT);
        }
        for (const auto &p : plan) {
            const int src = stage_slot[b][p.expert];
            if (src < 0 || src >= stage_cap) throw std::logic_error("missing staged expert");
            banks[layer][p.slot] = {p.expert, tick, false, true};
        }
        std::atomic_thread_fence(std::memory_order_release);
        stage_layer[b] = -1;
        stage_slot[b].fill(-1);
        stage_count[b] = 0;
        stage_needs_inv[b] = false;
        promoted += plan.size();
        plan.clear();
        cold_copy_s += std::chrono::duration<double>(Clock::now() - begin).count();
    }
    void record_moe_prefill_stats(const int64 *stats, double rpc_dt, int n, size_t active_count) {
        ++moe_pf_calls;
        moe_pf_hmx_groups += size_t(stats[0]);
        moe_pf_hmx_edges += size_t(stats[1]);
        moe_pf_hvx_groups += size_t(stats[2]);
        moe_pf_hvx_edges += size_t(stats[3]);
        moe_pf_hmx_us += (unsigned long long)stats[4];
        moe_pf_hvx_us += (unsigned long long)stats[5];
        moe_pf_rpc_s += rpc_dt;
        rpc_sec += rpc_dt;
        ++calls;
        edges += size_t(n) * TOP;
        unique_requests += active_count;
    }

    std::vector<Vec> forward_moe_prefill(remote_handle64 h, int layer, int fd, int next_fd, bool prefetch_next,
                                         const std::vector<Vec> &x, const std::vector<Route> &routes,
                                         int hmx_threshold = -1,
                                         int shexp_arena = -1, int shexp_off = 0,
                                         int sgate_arena = -1, int sgate_off = 0) {
        const int n = int(x.size());
        const int thresh = hmx_threshold > 0 ? hmx_threshold : moe_hmx_min;
        std::vector<int> route_ids(size_t(n) * TOP);
        std::vector<float> probs(size_t(n) * TOP);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < TOP; ++j) {
                route_ids[size_t(i) * TOP + j] = routes[i].ids[j];
                probs[size_t(i) * TOP + j] = routes[i].probability[j];
            }
        }
        std::vector<int> res_dirty, stage_dirty;
        std::array<int, EXPERTS> slot_map;
        size_t active_count = 0;
        uint8_t *slab = prepare_moe_prefill_slots(layer, fd, next_fd, prefetch_next,
                                                  route_ids.data(), n,
                                                  res_dirty, stage_dirty, slot_map, active_count);
#pragma omp parallel for schedule(static) if (n >= 64)
        for (int i = 0; i < n; ++i)
            memcpy(rpc_input->data() + size_t(i) * HIDDEN, x[i].data(), HIDDEN * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);

        int64 stats[6]{};
        const auto t_rpc = Clock::now();
        int rc = qstream_moe_prefill(h, rpcmem_to_fd(slab), int(slab_bytes(layer)),
                                     stage_cap > 0 ? (layer & 1) : -1,
                                     res_dirty.data(), int(res_dirty.size()),
                                     stage_dirty.data(), int(stage_dirty.size()),
                                     slot_map.data(), int(slot_map.size()),
                                     route_ids.data(), int(route_ids.size()),
                                     probs.data(), int(probs.size()),
                                     n, thresh,
                                     shexp_arena, shexp_off, sgate_arena, sgate_off,
                                     rpc_input->data(), n * HIDDEN,
                                     rpc_output->data(), n * HIDDEN,
                                     stats, 6);
        const double rpc_dt = std::chrono::duration<double>(Clock::now() - t_rpc).count();
        if (rc) {
            drain_moe_prefill();
            throw std::runtime_error("DSP moe_prefill failed rc=" + std::to_string(rc));
        }

        std::vector<Vec> out(n, Vec(HIDDEN));
#pragma omp parallel for schedule(static) if (n >= 64)
        for (int i = 0; i < n; ++i)
            memcpy(out[i].data(), rpc_output->data() + size_t(i) * HIDDEN, HIDDEN * sizeof(float));

        promote_from_stage(layer);
        record_moe_prefill_stats(stats, rpc_dt, n, active_count);
        return out;
    }

    void forward_moe_prefill_state(remote_handle64 h, int layer, int fd, int next_fd, bool prefetch_next,
                                   int n, const int *route_ids, const float *route_probs,
                                   int hmx_threshold,
                                   int shexp_arena, int shexp_off,
                                   int sgate_arena, int sgate_off,
                                   int state_arena, int state_off_in, int state_off_out) {
        const int thresh = hmx_threshold > 0 ? hmx_threshold : moe_hmx_min;
        std::vector<int> res_dirty, stage_dirty;
        std::array<int, EXPERTS> slot_map;
        size_t active_count = 0;
        uint8_t *slab = prepare_moe_prefill_slots(layer, fd, next_fd, prefetch_next,
                                                  route_ids, n,
                                                  res_dirty, stage_dirty, slot_map, active_count);
        int64 stats[6]{};
        const auto t_rpc = Clock::now();
        int rc = qstream_moe_prefill_state(h, rpcmem_to_fd(slab), int(slab_bytes(layer)),
                                           stage_cap > 0 ? (layer & 1) : -1,
                                           res_dirty.data(), int(res_dirty.size()),
                                           stage_dirty.data(), int(stage_dirty.size()),
                                           slot_map.data(), int(slot_map.size()),
                                           route_ids, n * TOP,
                                           route_probs, n * TOP,
                                           n, thresh,
                                           shexp_arena, shexp_off, sgate_arena, sgate_off,
                                           state_arena, state_off_in, state_off_out,
                                           stats, 6);
        const double rpc_dt = std::chrono::duration<double>(Clock::now() - t_rpc).count();
        if (rc) {
            drain_moe_prefill();
            throw std::runtime_error("DSP moe_prefill_state failed rc=" + std::to_string(rc));
        }
        promote_from_stage(layer);
        record_moe_prefill_stats(stats, rpc_dt, n, active_count);
    }
    void report(const char *phase) const {
        if (sparse_stage) fprintf(stderr, "%s sparse_stage deferred=%zu refills=%zu calls=%zu refill_s=%.6f\n",
                                  phase, stage_deferred, stage_refills, stage_refill_calls, stage_refill_s);
        if (cold_rebalance) fprintf(stderr, "%s moe_promoted slots=%zu copy_s=%.6f\n", phase, promoted, cold_copy_s);
        if (cold_ahead)
            fprintf(stderr, "%s moe_cold layers=%zu reads=%zu active=%zu read_s=%.6f wait_s=%.6f\n",
                    phase, cold_layers, cold_layers * EXPERTS, cold_used, cold_sec, cold_wait);
        if (gpu) gpu->report(phase);
        fprintf(stderr, "%s block_io calls=%zu misses=%zu fill_s=%.4f rpc_s=%.4f\n",
                phase, calls, uploads, read_sec, rpc_sec);
        fprintf(stderr, "%s demand unique=%zu bytes=%zu load_s=%.5f\n",
                phase, unique_requests, requested_bytes, load_only_sec);
        if (ahead)
            fprintf(stderr, "%s prefill_pipeline tiles=%zu fills=%zu first=%zu hidden_s=%.6f tail_s=%.6f\n",
                    phase, pipeline_tiles, pipeline_fills, pipeline_first, pipeline_hidden, pipeline_tail);
        if (stream)
            fprintf(stderr, "%s prefill_stream layers=%zu fallback=%zu first_s=%.6f wait_s=%.6f\n",
                    phase, stream_layers, stream_fallback, stream_first, stream_wait);
        if (resident_wide)
            fprintf(stderr, "%s resident_wide resident=%zu split=%zu forced=%zu\n", phase, resident_windows, split_windows, hot_missing);
        if (hmx_min)
            fprintf(stderr, "%s hot_plan windows=%zu missing=%zu groups=%zu edges=%zu\n",
                    phase,hot_windows,hot_missing,hot_groups,hot_edges);
        if (adaptive_rolling)
            fprintf(stderr, "%s rolling_layers w8=%zu w12=%zu w16=%zu w24=%zu w32=%zu\n", phase,
                    rolling_layers[8], rolling_layers[12], rolling_layers[16], rolling_layers[24], rolling_layers[32]);
        if (ready_first)
            fprintf(stderr, "%s ready_first layers=%zu before=%zu after=%zu plan_s=%.6f\n",
                    phase, reordered_layers, first_before, first_after, reorder_s);
        if (hot > 0)
            fprintf(stderr, "%s prefill_hot k=%d reads=%zu used=%zu load_s=%.6f wait_s=%.6f map_s=%.6f early=%d\n",
                    phase, hot, hot_reads, hot_used, hot_load, hot_wait, hot_map_s, int(early_map));
        if (early_read)
            fprintf(stderr, "%s hot_overlap submitted=%zu overlapped=%zu rpc_s=%.6f\n",
                    phase, early_submits, early_overlaps, early_rpc_s);
        if (channel) channel->report(phase);
        if (direct) direct->report(phase);
        if (advise_missing)
            fprintf(stderr, "%s missing_advice spans=%zu errors=%zu experts=%zu time_s=%.6f\n",
                    phase, advice_spans, advice_errors, advised_experts, advice_seconds);
        auto bytes = [](pid_t tid) {
            return tid ? storage_read_bytes("/proc/self/task/" + std::to_string(tid) + "/io") : 0ULL;
        };
        // Pool worker zero is the caller (dispatcher or overlap reader).
        auto helper_bytes = bytes(reader_tid) + bytes(hit_reader_tid);
        for (int i = 0; i < int(pool_tids.size()); ++i) helper_bytes += bytes(pool_tids[i]);
        fprintf(stderr, "%s dispatch_read_bytes=%llu helper_read_bytes=%llu prefetch_read_bytes=%llu\n",
                phase, dispatcher_tid != getpid() ? bytes(dispatcher_tid) : 0ULL, helper_bytes,
                bytes(prefetch_tid));
        fprintf(stderr, "%s hit_read_overlap batches=%zu hit_edges=%zu miss_edges=%zu hidden_s=%.5f tail_s=%.5f copy_s=%.5f\n",
                phase, overlap_batches, overlap_hit_edges, overlap_miss_edges, overlap_hidden_sec,
                overlap_tail_sec, overlap_copy_sec);
        fprintf(stderr, "%s lookahead_prefetch tasks=%zu bytes=%zu hits=%zu wasted=%zu fill_s=%.5f wait_s=%.5f\n",
                phase, prefetch_tasks, prefetch_bytes, prefetch_hits, prefetch_wasted,
                prefetch_fill_sec, prefetch_wait_sec);
        if (moe_prefill)
            fprintf(stderr, "%s moe_prefill calls=%zu hmx_groups=%zu hmx_edges=%zu hvx_groups=%zu hvx_edges=%zu "
                    "res_hits=%zu res_reads=%zu stage_reads=%zu wait_s=%.5f rpc_s=%.5f hmx_us=%llu hvx_us=%llu\n",
                    phase, moe_pf_calls, moe_pf_hmx_groups, moe_pf_hmx_edges, moe_pf_hvx_groups, moe_pf_hvx_edges,
                    moe_pf_res_hits, moe_pf_res_reads, moe_pf_stage_reads, moe_pf_wait_s, moe_pf_rpc_s,
                    moe_pf_hmx_us, moe_pf_hvx_us);
    }
    // Only the main thread maps the next layer, never the layer being consumed.
    // Early consumers acquire the published plan before accessing the mapping.
    void prepare_next(int layer, bool during_dispatch = false) {
        if (during_dispatch && !early_map) return;
        if (slabs.at(layer)) return;
        const auto start = Clock::now();
        layer_slab(layer);
        hot_map_s += std::chrono::duration<double>(Clock::now()-start).count();
    }
    // Only after the current producer has joined. hot_ids and the next slab
    // stay owned by this task until forward() or the destructor drains it.
    bool warm_next(int layer, int fd, const std::vector<int> &ranked) {
        if (hot <= 0 || ranked.empty()) return false;
        if (hot_layer >= 0) throw std::logic_error("previous warmup not drained");
        for (const auto &entry : banks.at(layer)) if (entry.id >= 0) return false;
        prepare_next(layer);
        uint8_t *slab = slabs.at(layer);
        hot_ids.assign(ranked.begin(), ranked.begin() + std::min(size_t(hot), ranked.size()));
        hit_reader->submit([this,layer,fd,slab] {
            const auto start = Clock::now();
            read_pool->read(int(hot_ids.size()), [&](int i, int worker) {
                auto ptr = slab + size_t(i) * stride();
                if (!direct->read(layer, hot_ids[i], worker, ptr))
                    read_expert(fd, hot_ids[i], ptr, nullptr, packed_file);
            });
            hot_begin = start;
            hot_end = Clock::now();
            hot_load += std::chrono::duration<double>(hot_end-start).count();
        });
        hot_layer = layer;
        return true;
    }
    void wait_prefetch(int layer) {
        if (!prefetch_inflight)
            return;
        // A future layer may already be filling while the current layer is
        // dispatched. Its cache bank is disjoint, so let that work continue.
        // A target behind the current layer indicates a missed consume point.
        if (prefetch_layer > layer)
            return;
        if (prefetch_layer < layer)
            throw std::runtime_error("lookahead prefetch layer was not consumed");
        auto begin = Clock::now();
        try {
            prefetch_worker->wait();
        } catch (...) {
            // A failed background read leaves every reserved slot invalid: IDs
            // are committed only after the complete prefetch batch succeeds.
            // Clear the in-flight state before propagating so destruction never
            // waits on the same failed task a second time.
            for (auto &entry : banks[layer]) {
                if (entry.predicted) {
                    entry.id = -1;
                    entry.predicted = false;
                }
            }
            prefetch_wait_sec += std::chrono::duration<double>(Clock::now() - begin).count();
            prefetch_inflight = false;
            prefetch_layer = -1;
            throw;
        }
        prefetch_wait_sec += std::chrono::duration<double>(Clock::now() - begin).count();
        prefetch_inflight = false;
        prefetch_layer = -1;
    }
    void prefetch(int layer, int fd, const std::vector<std::array<int, 32>> &rows) {
        if (!lookahead_enabled)
            return;
        if (layer < 0 || layer >= int(banks.size()) || fd < 0 || rows.empty())
            throw std::runtime_error("invalid lookahead prefetch request");
        // Retire the previous layer's lookahead only after the current layer's
        // attention and routing have run, preserving as much overlap as possible.
        if (prefetch_inflight) {
            if (prefetch_layer >= layer)
                throw std::runtime_error("lookahead prefetch requests are not sequential");
            wait_prefetch(prefetch_layer);
        }
        // Match MobiInfer's speculative-decode policy: interleave candidate ranks
        // across rows before de-duplication, so the limited read budget is not
        // consumed entirely by the first verified token. A single row retains its
        // original candidate order exactly.
        std::vector<int> candidates;
        candidates.reserve(std::min<size_t>(size_t(prefetch_k), rows.size() * 32));
        std::array<bool, EXPERTS> seen{};
        for (int rank = 0; rank < 32 && int(candidates.size()) < prefetch_k; ++rank) {
            for (const auto &row : rows) {
                const int expert = row[rank];
                if (expert < 0 || expert >= EXPERTS)
                    throw std::runtime_error("lookahead router produced invalid expert");
                if (!seen[expert]) {
                    seen[expert] = true;
                    candidates.push_back(expert);
                    if (int(candidates.size()) == prefetch_k)
                        break;
                }
            }
        }
        auto &bank = banks[layer];
        const int lcap = caps[layer];
        std::vector<std::pair<int, int>> tasks;
        tasks.reserve(candidates.size());
        for (int expert : candidates) {
            int resident = -1;
            for (int i = 0; i < lcap; ++i)
                if (bank[i].id == expert) { resident = i; break; }
            if (resident >= 0) {
                bank[resident].age = ++tick;
                continue;
            }
            int empty_slot = -1;
            for (int i = 0; i < lcap; ++i)
                if (bank[i].id < 0) { empty_slot = i; break; }
            auto victim = empty_slot >= 0
                ? bank.begin() + empty_slot
                : std::min_element(bank.begin(), bank.end(),
                                   [](const auto &a, const auto &b) { return a.age < b.age; });
            const int slot = int(victim - bank.begin());
            victim->id = -1;
            victim->predicted = false;
            victim->age = ++tick;
            tasks.emplace_back(expert, slot);
        }
        if (tasks.empty())
            return;
        uint8_t *slab = layer_slab(layer);
        prefetch_layer = layer;
        prefetch_tasks += tasks.size();
        prefetch_bytes += tasks.size() * stride();
        prefetch_inflight = true;
        const int direct_worker = direct ? readers : -1;
        try {
            prefetch_worker->submit([this, layer, fd, slab, direct_worker, tasks = std::move(tasks)] {
                prefetch_tid = gettid();
                const auto begin = Clock::now();
                for (const auto &[expert, slot] : tasks) {
                    auto dst = slab + size_t(slot) * stride();
                    auto tmp = prefetch_scratch.empty() ? nullptr : prefetch_scratch.data();
                    if (!direct || !direct->read(layer, expert, direct_worker, dst))
                        read_expert(fd, expert, dst, tmp, packed_file);
                }
                std::atomic_thread_fence(std::memory_order_release);
                for (const auto &[expert, slot] : tasks) {
                    banks[layer][slot].id = expert;
                    banks[layer][slot].predicted = true;
                    banks[layer][slot].dirty = explicit_sync;
                }
                prefetch_fill_sec += std::chrono::duration<double>(Clock::now() - begin).count();
            });
        } catch (...) {
            prefetch_inflight = false;
            prefetch_layer = -1;
            throw;
        }
    }
    std::vector<Vec> forward(remote_handle64 h, int layer, int fd, const std::vector<Vec> &x,
                             const std::vector<Route> &routes, bool prefill, std::vector<Interval> *timeline = nullptr,
                             WarmPlan *plan = nullptr) {
        wait_prefetch(layer);
        std::vector<Vec> out(x.size(), Vec(HIDDEN));
        if (timeline && !dispatcher_tid)
            dispatcher_tid = gettid();
        auto &bank = banks[layer];
        uint8_t *slab = mapped ? layer_slab(layer) : nullptr;
        if (ahead && prefill && x.size() > 8) {
            if (hot_layer >= 0) {
                if (hot_layer != layer) throw std::logic_error("wrong warmup layer");
                const auto begin = Clock::now();
                hot_layer = -1;
                hit_reader->wait();
                const auto end = Clock::now();
                hot_wait += std::chrono::duration<double>(end-begin).count();
                if (!pending_rpcs.empty()) {
                    double overlap = 0;
                    for (auto [a,b] : pending_rpcs)
                        overlap += std::max(0., std::chrono::duration<double>(std::min(b,hot_end)-std::max(a,hot_begin)).count());
                    early_rpc_s += overlap;
                    early_overlaps += overlap > 0;
                    pending_rpcs.clear();
                }
                if (timeline) timeline->push_back({begin,end,end,end});
                std::array<bool, EXPERTS> needed{};
                for (const auto &r : routes) for (int j = 0; j < r.count; ++j) needed[r.ids[j]] = true;
                for (size_t i = 0; i < hot_ids.size(); ++i)
                    if (needed[hot_ids[i]]) bank[i] = {hot_ids[i], tick, true};
                hot_reads += hot_ids.size();
                uploads += hot_ids.size();
                requested_bytes += hot_ids.size() * PANEL_EXPERT;
            }
            pipeline(h, layer, fd, slab, x, routes, out, timeline, early_read ? plan : nullptr);
            if (hot > 0) for (auto &entry : bank) if (entry.predicted) entry = Entry{};
            return out;
        }
        if (lookahead_enabled) {
            std::array<bool, EXPERTS> requested{};
            for (const auto &r : routes)
                for (int j = 0; j < r.count; ++j)
                    requested[r.ids[j]] = true;
            for (auto &entry : bank)
                if (entry.predicted) {
                    if (entry.id >= 0 && requested[entry.id]) ++prefetch_hits;
                    else ++prefetch_wasted;
                    entry.predicted = false;
                }
        }
        for (size_t start = 0; start < x.size();) {
            const int lcap = caps[layer];
            const size_t lbytes = slab_bytes(layer);
            std::array<bool, EXPERTS> needed{};
            size_t end = start;
            int distinct = 0;
            while (end < x.size() && end - start < 8) {
                int added = 0;
                for (int j = 0; j < routes[end].count; ++j)
                    added += !needed[routes[end].ids[j]];
                if (distinct + added > lcap)
                    break;
                for (int j = 0; j < routes[end].count; ++j)
                    needed[routes[end].ids[j]] = true;
                distinct += added;
                ++end;
            }
            ++tick;
            const auto load_start = Clock::now();
            std::array<int, EXPERTS> slot;
            slot.fill(-1);
            std::array<bool, EXPERTS> resident{};
            std::vector<int> dest, route, missing;
            const size_t elements = (end - start) * HIDDEN;
            Vec inputs, prob, y(rpc_output ? 0 : elements);
            float *result = rpc_output ? rpc_output->data() : y.data();
            dest.reserve(distinct);
            missing.reserve(distinct);
            inputs.reserve(y.size());
            route.reserve((end - start) * TOP);
            prob.reserve((end - start) * TOP);

            reserve_slots(layer, needed, slot, resident, missing, dest, {});
            std::vector<int> prefetched_dirty;
            if (explicit_sync) {
                std::atomic_thread_fence(std::memory_order_acquire);
                for (int e = 0; e < EXPERTS; ++e) {
                    if (needed[e] && resident[e] && bank[slot[e]].dirty) {
                        prefetched_dirty.push_back(slot[e]);
                        bank[slot[e]].dirty = false;
                    }
                }
            }
            const int count = int(missing.size());
            if (advise_missing) advise_runs(fd, missing);
            const bool split_fd = fd_overlap && (!prefill || !strcmp(fd_overlap, "all"));
            bool overlap = ((hit_overlap_enabled && prefill) || split_fd) &&
                           end - start > 1 && count && count < distinct;
            int hit_route[64], hit_pos[64], miss_route[64], miss_pos[64], hits = 0, misses = 0;
            for (size_t row = start; row < end; ++row) {
                if (rpc_input)
                    std::copy_n(x[row].data(), HIDDEN, rpc_input->data() + (row - start) * HIDDEN);
                else
                    inputs.insert(inputs.end(), x[row].begin(), x[row].end());
                for (int j = 0; j < TOP; ++j) {
                    if (j >= routes[row].count) {
                        route.push_back(-1);
                        prob.push_back(0.0f);
                        continue;
                    }
                    int expert = routes[row].ids[j];
                    int expert_slot = (mapped ? 0 : layer * lcap) + slot[expert];
                    if (overlap) {
                        if (resident[expert]) {
                            hit_route[hits] = expert_slot;
                            hit_pos[hits++] = int(route.size());
                        } else {
                            miss_route[misses] = expert_slot;
                            miss_pos[misses++] = int(route.size());
                        }
                    }
                    route.push_back(expert_slot);
                    prob.push_back(routes[row].probability[j]);
                }
            }
            // A two-phase RPC needs both partitions. Sparse decode may leave
            // an entire side empty; fall back to the single full-row call then.
            if (overlap && (!hits || !misses)) overlap = false;

            auto fill = [&](int i, int worker) {
                int expert = missing[i];
                auto ptr = overlap && !split_fd ? overlap_staging.data() + size_t(i) * stride() :
                    mapped ? slab + size_t(slot[expert]) * stride() : staging + size_t(i) * EXPERT_BYTES;
                auto tmp = scratch.empty() ? nullptr : scratch.data() + size_t(worker) * EXPERT_BYTES;
                if (!direct || !direct->read(layer, expert, worker, ptr))
                    read_expert(fd, expert, ptr, tmp, packed_file);
            };
            auto load = [&] {
                if (read_pool) {
                    read_pool->read(count, [&](int i, int worker) {
                        if (timeline && worker && !pool_tids[worker]) pool_tids[worker] = gettid();
                        fill(i, worker);
                    });
                } else if (second_reader && count > 1) {
                    // Two persistent demand readers. The helper sleeps between
                    // layers so that it does not compete with CPU projections.
                    std::atomic<int> next{0};
                    auto drain = [&](int worker) {
                        for (int i = next.fetch_add(1); i < count; i = next.fetch_add(1))
                            fill(i, worker);
                    };
                    second_reader->overlap([&] {
                        if (timeline && !reader_tid)
                            reader_tid = gettid();
                        drain(1);
                    }, [&] { drain(0); });
                } else if (readers > 1 && count > 1) {
                    std::array<std::exception_ptr, 8 * TOP> errors{};
#pragma omp parallel for num_threads(std::min(readers, count)) schedule(static)
                    for (int i = 0; i < count; ++i) {
                        try {
                            fill(i, omp_get_thread_num());
                        } catch (...) {
                            errors[i] = std::current_exception();
                        }
                    }
                    for (int i = 0; i < count; ++i)
                        if (errors[i])
                            std::rethrow_exception(errors[i]);
                } else {
                    for (int i = 0; i < count; ++i)
                        fill(i, 0);
                }
            };
            const auto before_reads = Clock::now();
            auto loaded = before_reads;
            auto rpc_begin = before_reads, rpc_end = before_reads;
            if (overlap) {
                if (!split_fd) overlap_staging.resize(size_t(count) * stride());
                auto read_begin = before_reads, read_end = before_reads;
                auto hit_rpc_begin = before_reads, hit_rpc_end = before_reads;
                auto miss_rpc_begin = before_reads, miss_rpc_end = before_reads;
                int hit_rc = 0, miss_rc = 0;
                hit_reader->overlap([&] {
                    if (timeline && !hit_reader_tid) hit_reader_tid = gettid();
                    read_begin = Clock::now();
                    load();
                    read_end = Clock::now();
                }, [&] {
                    hit_rpc_begin = Clock::now();
                    hit_rc = split_fd ? qstream_fd_partial(h, rpcmem_to_fd(slab), lbytes, stride(),
                                                    prefetched_dirty.data(), int(prefetched_dirty.size()),
                                                    hit_route, hits, hit_pos, hits, nullptr, 0,
                                                    int(end - start), 1, rpc_input->data(), elements, nullptr, 0)
                                        : qstream_mapped_partial(h, slab, lbytes, stride(),
                                                    hit_route, hits, hit_pos, hits, nullptr, 0,
                                                    int(end - start), 1, inputs.data(), int(inputs.size()),
                                                    nullptr, 0);
                    hit_rpc_end = Clock::now();
                });
                if (hit_rc)
                    throw std::runtime_error("DSP hit partial failed " + std::to_string(hit_rc));

                if (!split_fd) {
                    // The read thread uses ordinary memory. Publish the completed data
                    // only after the hit RPC is done, avoiding concurrent host/DSP access
                    // to the same shared cache allocation.
                    const auto copy_begin = Clock::now();
                    for (int i = 0; i < count; ++i)
                        memcpy(slab + size_t(slot[missing[i]]) * stride(),
                               overlap_staging.data() + size_t(i) * stride(), stride());
                    overlap_copy_sec += std::chrono::duration<double>(Clock::now() - copy_begin).count();
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);

                miss_rpc_begin = Clock::now();
                miss_rc = split_fd ? qstream_fd_partial(h, rpcmem_to_fd(slab), lbytes, stride(),
                                                 dest.data(), count, miss_route, misses, miss_pos, misses,
                                                 prob.data(), int(prob.size()), int(end - start), 2,
                                                 nullptr, 0, result, elements)
                                    : qstream_mapped_partial(h, slab, lbytes, stride(),
                                                 miss_route, misses, miss_pos, misses, prob.data(), int(prob.size()),
                                                 int(end - start), 2, nullptr, 0, y.data(), int(y.size()));
                miss_rpc_end = Clock::now();
                if (miss_rc)
                    throw std::runtime_error("DSP miss partial failed " + std::to_string(miss_rc));
                if (getenv("QSTREAM_HIT_OVERLAP_VALIDATE") && overlap_batches == 0) {
                    Vec reference(elements);
                    int check_rc = split_fd
                        ? qstream_fd_block(h, rpcmem_to_fd(slab), lbytes, stride(), nullptr, 0,
                                           route.data(), int(route.size()), prob.data(), int(prob.size()),
                                           rpc_input->data(), elements, reference.data(), elements)
                        : qstream_mapped_block(h, slab, lbytes, stride(), route.data(),
                                                        int(route.size()), prob.data(), int(prob.size()),
                                                        inputs.data(), int(inputs.size()), reference.data(),
                                                        int(reference.size()));
                    if (check_rc)
                        throw std::runtime_error("DSP overlap validation failed " + std::to_string(check_rc));
                    double diff2 = 0., ref2 = 0., max_abs = 0.;
                    for (size_t j = 0; j < elements; ++j) {
                        const double d = double(result[j]) - reference[j];
                        diff2 += d * d;
                        ref2 += double(reference[j]) * reference[j];
                        max_abs = std::max(max_abs, std::abs(d));
                    }
                    fprintf(stderr, "hit_overlap_validate rows=%zu rel_l2=%.9g max_abs=%.9g y0=%.9g ref0=%.9g\n",
                            end - start, std::sqrt(diff2 / std::max(ref2, 1.e-30)), max_abs,
                            result[0], reference[0]);
                    if (memcmp(result, reference.data(), elements * sizeof(float)))
                        throw std::runtime_error("ordered expert merge diverged");
                }

                loaded = read_end;
                const double read_s = std::chrono::duration<double>(read_end - read_begin).count();
                const double hit_rpc_s = std::chrono::duration<double>(hit_rpc_end - hit_rpc_begin).count();
                overlap_hidden_sec += std::max(0., std::chrono::duration<double>(
                    std::min(read_end, hit_rpc_end) - std::max(read_begin, hit_rpc_begin)).count());
                overlap_tail_sec += std::max(0., std::chrono::duration<double>(read_end - hit_rpc_end).count());
                overlap_batches++;
                overlap_hit_edges += hits;
                overlap_miss_edges += misses;
                load_only_sec += read_s;
                rpc_sec += hit_rpc_s + std::chrono::duration<double>(miss_rpc_end - miss_rpc_begin).count();
                if (timeline) {
                    timeline->push_back({read_begin, read_end, hit_rpc_begin, hit_rpc_end});
                    timeline->push_back({read_end, read_end, miss_rpc_begin, miss_rpc_end});
                }
            } else {
                load();
                loaded = Clock::now();
                load_only_sec += std::chrono::duration<double>(loaded - before_reads).count();
                if (explicit_sync)
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                rpc_begin = timeline ? Clock::now() : Clock::time_point{};
                std::vector<int> dirty_slots;
                const std::vector<int> *dirty_ptr = &dest;
                if (explicit_sync && !prefetched_dirty.empty()) {
                    dirty_slots = dest;
                    dirty_slots.insert(dirty_slots.end(), prefetched_dirty.begin(), prefetched_dirty.end());
                    dirty_ptr = &dirty_slots;
                }
                int rc = channel ? channel->submit(rpcmem_to_fd(slab), lbytes, stride(), dest, route,
                                                    prob.data(), rpc_input->descriptor(), rpc_output->descriptor())
                         : explicit_sync
                             ? qstream_fd_block(h, rpcmem_to_fd(slab), lbytes, stride(), dirty_ptr->data(),
                                                dirty_ptr->size(), route.data(), route.size(), prob.data(), prob.size(),
                                                rpc_input ? rpc_input->data() : inputs.data(), elements,
                                                result, elements)
                         : mapped ? qstream_mapped_block(h, slab, lbytes, stride(), route.data(),
                                                         route.size(), prob.data(), prob.size(), inputs.data(),
                                                         inputs.size(), y.data(), y.size())
                                  : qstream_block(h, staging, dest.size() * EXPERT_BYTES, dest.data(), dest.size(),
                                                  route.data(), route.size(), prob.data(), prob.size(),
                                                  inputs.data(), inputs.size(), y.data(), y.size());
                rpc_end = timeline ? Clock::now() : Clock::time_point{};
                if (rc)
                    throw std::runtime_error("DSP block failed " + std::to_string(rc));
                rpc_sec += std::chrono::duration<double>(Clock::now() - loaded).count();
                if (timeline)
                    timeline->push_back({before_reads, loaded, rpc_begin, rpc_end});
            }

            for (int expert : missing) {
                bank[slot[expert]].id = expert;
                bank[slot[expert]].predicted = false;
            }
            read_sec += std::chrono::duration<double>(loaded - load_start).count();
            requested_bytes += size_t(count) * (packed_file ? PANEL_EXPERT : EXPERT_BYTES);
            unique_requests += distinct;
            ++calls;
            edges += route.size();
            uploads += dest.size();
            for (size_t r = start; r < end; ++r)
                std::copy_n(result + (r - start) * HIDDEN, HIDDEN, out[r].begin());
            start = end;
        }
        return out;
    }
  private:
    using Pins = std::array<bool, FD_BLOCK_SLOTS>;
    void reserve_slots(int layer, const std::array<bool, EXPERTS> &needed, std::array<int, EXPERTS> &slot,
                       std::array<bool, EXPERTS> &resident, std::vector<int> &missing,
                       std::vector<int> &dest, Pins pinned) {
        auto &bank = banks[layer];
        const int lcap = caps[layer];
        for (int i = 0; i < lcap; ++i) {
            const int expert = bank[i].id;
            if (expert >= 0 && expert < EXPERTS && needed[expert]) {
                slot[expert] = i;
                resident[expert] = true;
                pinned[i] = true;
                bank[i].age = tick;
            }
        }
        // Pin every resident expert used by this block before choosing victims.
        // A slot is reserved at most once, so asynchronous fills cannot clobber
        // a hit while the DSP is consuming it.
        for (int expert = 0; expert < EXPERTS; ++expert) {
            if (!needed[expert] || resident[expert])
                continue;
            int target = -1;
            for (int i = 0; i < lcap; ++i)
                if (!pinned[i] && bank[i].id < 0) {
                    target = i;
                    break;
                }
            if (target < 0) {
                for (int i = 0; i < lcap; ++i)
                    if (!pinned[i] &&
                        (target < 0 || bank[i].age < bank[target].age))
                        target = i;
            }
            if (target < 0)
                throw std::runtime_error("no unpinned expert cache slot");
            pinned[target] = true;
            bank[target].age = tick;
            bank[target].id = -1;
            bank[target].predicted = false;
            bank[target].dirty = false;
            slot[expert] = target;
            missing.push_back(expert);
            dest.push_back((mapped ? 0 : layer * lcap) + target);
        }

    }
    // Hold the width fixed for a layer so the DSP can retain its mapping with
    // the same index/total convention. Only two adjacent tiles are ever live.
    static size_t rolling_width(const std::vector<Route> &routes, int capacity, int max_rows) {
        for (int width : {32, 24, 16, 12}) {
            if (width > max_rows) continue;
            bool fits = true;
            for (size_t i = 0; fits && i + width < routes.size(); i += width) {
                std::array<bool, EXPERTS> seen{};
                int count = 0;
                const size_t end = std::min(routes.size(), i + 2 * width);
                for (size_t j = i; j < end; ++j)
                    for (int e : routes[j].ids)
                        if (!seen[e]) { seen[e] = true; ++count; }
                fits = count <= capacity;
            }
            if (fits) return width;
        }
        return 8;
    }
    // Only slots outside the current tile can be written during its RPC.
    void pipeline(remote_handle64 h, int layer, int fd, uint8_t *slab, const std::vector<Vec> &x,
                  const std::vector<Route> &routes, std::vector<Vec> &out, std::vector<Interval> *timeline, WarmPlan *plan) {
        struct Tile {
            size_t start, end;
            std::vector<int> missing, dirty, route;
            Vec prob;
        };
        // The minimum capacity covers two arbitrary eight-row tiles.
        size_t rpc_rows = 8;
        std::vector<size_t> order;
        auto source = [&](size_t i) { return order.empty() ? i : order[i]; };
        auto plan_tile = [&](size_t start, const Tile *active) {
            Tile t{start, std::min(x.size(), start + rpc_rows)};
            if (start == x.size()) return t;
            Pins pinned{};
            if (active) for (int i : active->route) pinned[i] = true;
            std::array<bool, EXPERTS> needed{}, resident{};
            std::array<int, EXPERTS> slot;
            for (size_t r = start; r < t.end; ++r)
                for (int j = 0; j < routes[r].count; ++j) needed[routes[r].ids[j]] = true;
            ++tick;
            reserve_slots(layer, needed, slot, resident, t.missing, t.dirty, pinned);
            unique_requests += std::count(needed.begin(), needed.end(), true);
            for (size_t r = start; r < t.end; ++r) {
                for (int j = 0; j < TOP; ++j)
                    t.route.push_back(j < routes[r].count ? slot[routes[r].ids[j]] : -1);
                t.prob.insert(t.prob.end(), routes[r].probability.begin(), routes[r].probability.end());
            }
            return t;
        };
        auto load = [&](const Tile &t, Interval &time) {
            time.read_begin = Clock::now();
            read_pool->read(int(t.missing.size()), [&](int i, int worker) {
                if (timeline && worker && !pool_tids[worker]) pool_tids[worker] = gettid();
                auto ptr = slab + size_t(t.dirty[i]) * stride();
                if (!direct->read(layer, t.missing[i], worker, ptr))
                    read_expert(fd, t.missing[i], ptr, nullptr, packed_file);
            });
            time.read_end = Clock::now();
        };
        auto publish = [&](const Tile &t, const Interval &time) {
            for (size_t i = 0; i < t.missing.size(); ++i) banks[layer][t.dirty[i]].id = t.missing[i];
            const double seconds = std::chrono::duration<double>(time.read_end - time.read_begin).count();
            read_sec += seconds;
            load_only_sec += seconds;
            requested_bytes += t.missing.size() * PANEL_EXPERT;
            uploads += t.missing.size();
            if (timeline) timeline->push_back(time);
        };
        auto execute_tile = [&](Tile &cur, Interval &time) {
            if (hot > 0) for (int slot : cur.route) {
                if (slot < 0) continue;
                auto &entry = banks[layer][slot];
                if (!entry.predicted) continue;
                entry.predicted = false;
                cur.dirty.push_back(slot);
                ++hot_used;
            }
            if (cur.dirty.size() > EXPERT_MAX_EDGES) throw std::logic_error("dirty overflow");
            const int elements = int(cur.end - cur.start) * HIDDEN;
            for (size_t r = cur.start; r < cur.end; ++r)
                std::copy_n(x[source(r)].data(), HIDDEN, rpc_input->data() + (r - cur.start) * HIDDEN);
            // Dirty indices travel with the consuming tile, including slots
            // filled during the preceding RPC. Never invalidate them early.
            std::atomic_thread_fence(std::memory_order_seq_cst);
            time.rpc_begin = Clock::now();
            auto dispatch = [&](const std::vector<int> &ids) {
                return tile_reuse && x.size() > rpc_rows ? qstream_fd_tile(h, int(cur.start/rpc_rows),
                int((x.size()+rpc_rows-1)/rpc_rows),
                rpcmem_to_fd(slab), slab_bytes(layer), stride(), cur.dirty.data(), cur.dirty.size(),
                ids.data(), ids.size(), cur.prob.data(), cur.prob.size(),
                rpc_input->data(), elements, rpc_output->data(), elements)
                : qstream_fd_block(h, rpcmem_to_fd(slab), slab_bytes(layer), stride(), cur.dirty.data(),
                cur.dirty.size(), ids.data(), ids.size(), cur.prob.data(), cur.prob.size(),
                rpc_input->data(), elements, rpc_output->data(), elements);
            };
            int rc = dispatch(cur.route);
            time.rpc_end = Clock::now();
            if (rc) throw std::runtime_error("DSP prefill tile failed " + std::to_string(rc));
            for (size_t r = cur.start; r < cur.end; ++r)
                std::copy_n(rpc_output->data() + (r - cur.start) * HIDDEN, HIDDEN, out[source(r)].begin());
            if (gpu && gpu->checking() && std::find(cur.route.begin(), cur.route.end(), -1) != cur.route.end()) {
                auto original = cur.route;
                std::replace(original.begin(), original.end(), -1, gpu->selected_slot());
                if (dispatch(original)) throw std::runtime_error("DSP expert validation failed");
                gpu->reference(cur.start, cur.end, rpc_output->data());
            }
        };
        if (stream) {
            std::array<bool, EXPERTS> needed{}, resident{};
            for (const auto &r : routes) for (int j = 0; j < r.count; ++j) needed[r.ids[j]] = true;
            const int active = std::count(needed.begin(), needed.end(), true);
            if (active <= caps[layer]) {
                ++stream_layers;
                rpc_rows = expert_rows;
                std::array<int, EXPERTS> slot{};
                std::vector<int> missing, dest;
                reserve_slots(layer, needed, slot, resident, missing, dest, {});
                // Pick the RPC width before constructing any tile or FD reuse index.
                // Keep the 64-row ready prefix when there is I/O to hide.
                // Choose the math path before cache-dependent scheduling.
                // The DSP independently rechecks frequencies and the union.
                bool keep_wide = false;
                if (hmx_min && active<=128 && routes.size()==128) {
                    std::array<int,EXPERTS> freq{};
                    for (const auto &r : routes) for (int j = 0; j < r.count; ++j) ++freq[r.ids[j]];
                    for (int n : freq) if (n>=hmx_min) {
                        ++hot_groups;
                        hot_edges+=n;
                        keep_wide=true;
                    }
                    if (keep_wide) {
                        ++hot_windows;
                        hot_missing+=!missing.empty();
                    }
                }
                if (resident_wide) {
                    if (missing.empty()) ++resident_windows;
                    else if (!keep_wide) {
                        ++split_windows;
                        rpc_rows = 64;
                    }
                }
                if (ready_first && routes.size() > rpc_rows && !missing.empty()) {
                    const auto begin = Clock::now();
                    // Only MoE rows are independent. Keep the router's rank order,
                    // cache ages and the surrounding recurrent state in token order.
                    std::array<bool, EXPERTS> seen = resident;
                    for (size_t r = 0; r < rpc_rows; ++r)
                        for (int j = 0; j < routes[r].count; ++j) {
                            int e = routes[r].ids[j];
                            if (!seen[e]) { ++first_before; seen[e] = true; }
                        }
                    seen = resident;
                    std::vector<bool> taken(routes.size());
                    order.reserve(routes.size());
                    // Treat earlier requests as available since the producer
                    // publishes each RPC in order. Never skip a readiness fence.
                    const size_t limit = ready_all ? routes.size() : rpc_rows;
                    for (size_t i = 0; i < limit; ++i) {
                        size_t best = 0;
                        int cost = TOP + 1;
                        for (size_t r = 0; r < routes.size(); ++r) {
                            if (taken[r]) continue;
                            int misses = 0;
                            for (int j = 0; j < routes[r].count; ++j) misses += !seen[routes[r].ids[j]];
                            if (misses < cost) { best = r; cost = misses; }
                            if (!cost) break;
                        }
                        if (i < rpc_rows) first_after += cost;
                        taken[best] = true;
                        order.push_back(best);
                        for (int j = 0; j < routes[best].count; ++j) seen[routes[best].ids[j]] = true;
                    }
                    for (size_t r = 0; r < routes.size(); ++r)
                        if (!taken[r]) order.push_back(r);
                    ++reordered_layers;
                    reorder_s += std::chrono::duration<double>(Clock::now()-begin).count();
                }
                int offload = gpu ? gpu->start(layer, x, routes, resident, slot, slab, stride()) : -1;
                std::vector<Tile> tiles;
                std::vector<int> owner, pending;
                for (size_t start = 0; start < x.size(); start += rpc_rows) {
                    Tile t{start, std::min(start+rpc_rows, x.size())};
                    std::array<bool, EXPERTS> used{};
                    ++tick;
                    for (size_t r = start; r < t.end; ++r) {
                        const auto &route = routes[source(r)];
                        for (int j = 0; j < route.count; ++j) {
                            int e = route.ids[j];
                            used[e] = true;
                            t.route.push_back(e == offload ? -1 : slot[e]);
                        }
                        for (int j = 0; j < routes[r].count; ++j) {
                            int e = routes[r].ids[j];
                            banks[layer][slot[e]].age = tick;
                        }
                        t.prob.insert(t.prob.end(), route.probability.begin(), route.probability.end());
                    }
                    for (int e = 0; e < EXPERTS; ++e) if (used[e]) {
                        ++unique_requests;
                        if (resident[e]) {
                            if (banks[layer][slot[e]].dirty) {
                                banks[layer][slot[e]].dirty = false;
                                t.dirty.push_back(slot[e]);
                            }
                            continue;
                        }
                        resident[e] = true;
                        t.missing.push_back(e);
                        t.dirty.push_back(slot[e]);
                        owner.push_back(int(tiles.size()));
                    }
                    pending.push_back(int(t.missing.size()));
                    tiles.push_back(std::move(t));
                }
                // Publish readiness independently of out-of-order read completion.
                // Only this tile's first-use slots can become dirty in its RPC.
                std::vector<int> jobs;
                for (const auto &t : tiles) jobs.insert(jobs.end(), t.missing.begin(), t.missing.end());
                std::vector<Interval> parts(tiles.size());
                std::mutex mu;
                std::condition_variable cv;
                std::exception_ptr failure;
                Clock::time_point begin{}, end{};
                std::atomic<bool> drained{false};
                auto produce = [&] {
                    try {
                        if (timeline && !hit_reader_tid) hit_reader_tid = gettid();
                        begin = Clock::now();
                        read_pool->read(int(jobs.size()), [&](int i, int worker) {
                            if (timeline && worker && !pool_tids[worker]) pool_tids[worker] = gettid();
                            const int e = jobs[i];
                            auto ptr = slab + size_t(slot[e])*stride();
                            if (!direct->read(layer, e, worker, ptr)) read_expert(fd, e, ptr, nullptr, packed_file);
                            std::lock_guard<std::mutex> guard(mu);
                            if (!--pending[owner[i]]) cv.notify_one();
                        });
                        end = Clock::now();
                        drained.store(true, std::memory_order_release);
                    } catch (...) {
                        std::lock_guard<std::mutex> guard(mu);
                        failure = std::current_exception();
                        cv.notify_one();
                        throw;
                    }
                };
                bool joined = false;
                auto join = [&] {
                    if (joined) return;
                    joined = true;
                    if (!jobs.empty()) hit_reader->wait();
                };
                auto consume = [&] {
                    for (size_t i = 0; i < tiles.size(); ++i) {
                        auto start = Clock::now();
                        std::unique_lock<std::mutex> guard(mu);
                        cv.wait(guard, [&] { return failure || pending[i] == 0; });
                        if (failure) std::rethrow_exception(failure);
                        guard.unlock();
                        (i ? stream_wait : stream_first) += std::chrono::duration<double>(Clock::now()-start).count();
                        // Do not delay a ready DSP tile waiting for the CPU prediction.
                        // After wait(), no helper can still own the direct scratch.
                        if (plan && !joined && drained.load(std::memory_order_acquire) &&
                            plan->ready.load(std::memory_order_acquire)) {
                            join();
                            plan->submitted = warm_next(layer+1, plan->fd, *plan->ids);
                            if (plan->submitted) ++early_submits;
                        }
                        execute_tile(tiles[i], parts[i]);
                        if (plan && plan->submitted)
                            pending_rpcs.emplace_back(parts[i].rpc_begin, parts[i].rpc_end);
                    }
                };
                if (jobs.empty()) {
                    begin = end = Clock::now();
                    drained.store(true, std::memory_order_release);
                } else hit_reader->submit(produce);
                try {
                    consume();
                } catch (...) {
                    join();
                    throw;
                }
                join(); // never wait for the next layer's task here
                if (offload >= 0) gpu->merge(out);
                for (int e : jobs) banks[layer][slot[e]].id = e;
                pipeline_first += tiles.front().missing.size();
                pipeline_fills += jobs.size() - tiles.front().missing.size();
                uploads += jobs.size();
                requested_bytes += jobs.size() * PANEL_EXPERT;
                auto seconds = [](auto a, auto b) { return std::max(0., std::chrono::duration<double>(b-a).count()); };
                read_sec += seconds(begin,end);
                load_only_sec += seconds(begin,end);
                // Partition the single read interval at RPC ends, never counting a gap twice.
                auto cursor = begin;
                for (size_t i = 0; i < parts.size(); ++i) {
                    auto &time = parts[i];
                    time.read_begin = cursor;
                    time.read_end = cursor = i+1 == parts.size() ? end : std::clamp(time.rpc_end, cursor, end);
                    pipeline_hidden += seconds(std::max(begin,time.rpc_begin),std::min(end,time.rpc_end));
                    if (i) pipeline_tail += seconds(time.read_begin,std::min(time.rpc_begin,time.read_end));
                    rpc_sec += seconds(time.rpc_begin,time.rpc_end);
                    edges += tiles[i].route.size();
                    ++calls;
                    ++pipeline_tiles;
                    if (timeline) timeline->push_back(time);
                }
                return;
            }
            ++stream_fallback;
            if (adaptive_rolling) {
                rpc_rows = rolling_width(routes, caps[layer], expert_rows);
                ++rolling_layers[rpc_rows];
            }
        }
        Tile cur = plan_tile(0, nullptr);
        Interval first{};
        load(cur, first);
        first.rpc_begin = first.rpc_end = first.read_end;
        publish(cur, first);
        pipeline_first += cur.missing.size();
        while (cur.start < x.size()) {
            Tile next = plan_tile(cur.end, &cur);
            Interval time{};
            auto execute = [&] { execute_tile(cur, time); };
            if (!next.missing.empty()) {
                hit_reader->overlap([&] {
                    if (timeline && !hit_reader_tid) hit_reader_tid = gettid();
                    load(next, time);
                }, execute);
                pipeline_fills += next.missing.size();
                pipeline_hidden += std::max(0., std::chrono::duration<double>(
                    std::min(time.read_end, time.rpc_end) - std::max(time.read_begin, time.rpc_begin)).count());
                pipeline_tail += std::max(0., std::chrono::duration<double>(time.read_end - time.rpc_end).count());
            } else {
                execute();
                time.read_begin = time.read_end = time.rpc_end;
            }
            publish(next, time);
            rpc_sec += std::chrono::duration<double>(time.rpc_end - time.rpc_begin).count();
            edges += cur.route.size();
            ++calls;
            ++pipeline_tiles;
            cur = std::move(next);
        }
    }
};
