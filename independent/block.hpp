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
    };
    std::array<std::vector<Entry>, 40> banks;
    int cap, tick = 0;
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
    const bool tile_reuse = getenv("QSTREAM_PREFILL_FD_REUSE") != nullptr;
    const bool ready_first = getenv("QSTREAM_READY_FIRST") != nullptr;
    const bool ready_all = getenv("QSTREAM_READY_ALL") != nullptr;
    size_t reordered_layers = 0, first_before = 0, first_after = 0;
    double reorder_s = 0;
    const int expert_rows = [] {
        const char *v = getenv("QSTREAM_EXPERT_ROWS");
        int n = v ? std::atoi(v) : 8;
        if (n != 8 && n != 16)
            throw std::invalid_argument("QSTREAM_EXPERT_ROWS must be 8 or 16");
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
    size_t slab_bytes() const { return size_t(cap) * stride(); }
    uint8_t *layer_slab(int layer) {
        if (!slabs[layer]) {
            auto ptr = static_cast<uint8_t *>(
                rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, explicit_sync ? RPCMEM_FLAG_UNCACHED : RPCMEM_FLAG_CACHED,
                             slab_bytes()));
            if (!ptr)
                throw std::bad_alloc();
            int rc = fastrpc_mmap(3, rpcmem_to_fd(ptr), ptr, 0, slab_bytes(),
                                  delayed_fd ? FASTRPC_MAP_FD_DELAYED :
                                  explicit_sync ? FASTRPC_MAP_FD : FASTRPC_MAP_STATIC);
            if (rc) {
                rpcmem_free(ptr);
                throw std::runtime_error("block mapping failed layer=" + std::to_string(layer) +
                                         " bytes=" + std::to_string(slab_bytes()) + " rc=" + std::to_string(rc));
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
    explicit BlockCache(int slots) : cap(slots) {
        // Only delayed mappings release the DSP address range between layers.
        // Regular FD mappings may exhaust address space below the table limit.
        if (delayed_fd && !explicit_sync)
            throw std::runtime_error("delayed mapping requires fd block");
        const int limit = explicit_sync ? FD_BLOCK_SLOTS : STATIC_BLOCK_SLOTS;
        if (slots < TOP || slots > limit)
            throw std::runtime_error("resident slots must be 8.." + std::to_string(limit));
        for (auto &b : banks)
            b.resize(slots);
        if (explicit_sync && !mapped)
            throw std::runtime_error("fd block requires mapped mode");
        if (getenv("QSTREAM_RPC_SHARED_IO")) {
            if (!explicit_sync) throw std::invalid_argument("RPC shared I/O requires fd-block");
            rpc_input = std::make_unique<RpcActivation>("input", expert_rows);
            rpc_output = std::make_unique<RpcActivation>("output", expert_rows);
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
            if (const char *value = getenv("QSTREAM_LOOKAHEAD_K"))
                prefetch_k = std::stoi(value);
            if (prefetch_k < 1 || prefetch_k > 32 || prefetch_k + TOP > cap)
                throw std::runtime_error("lookahead K must fit in the mapped expert cache");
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
            if (!mapped || !panels || !packed_file || lookahead_enabled || hit_overlap_enabled ||
                advise_missing || getenv("QSTREAM_RANDOM_EXPERTS"))
                throw std::invalid_argument("direct reads require mapped packed demand-only mode");
            direct = std::make_unique<DirectExperts>();
            direct->open_shards(getenv("QSTREAM_PACKED_DIR"), readers);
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
        if (expert_rows > 8 && (!stream || !explicit_sync || !rpc_input || getenv("QSTREAM_GPU_EXPERTS")))
            throw std::invalid_argument("16 rows requires streamed FD panels without GPU split");
        if ((ready_all && !ready_first) || (ready_first && (!stream || getenv("QSTREAM_GPU_EXPERTS"))))
            throw std::invalid_argument("ready-first requires streamed experts without GPU split");
        if (ahead && (!fd_overlap || strcmp(fd_overlap, "all") || cap < 16 * TOP))
            throw std::invalid_argument("prefill ahead requires fd overlap all and two full tiles of slots");
        if (getenv("QSTREAM_GPU_EXPERTS")) {
            if (!stream || !panels || !packed_file || !explicit_sync || getenv("QSTREAM_FAST_ACTIVATIONS"))
                throw std::invalid_argument("GPU experts require standard streamed FD panels");
            gpu = std::make_unique<GpuExperts>();
        }
        if (panels && !packed_file)
            scratch.resize(size_t(readers) * EXPERT_BYTES);
        if (mapped)
            return;
        staging = (uint8_t *)rpcmem_alloc_def(std::min(64, cap) * EXPERT_BYTES);
        if (!staging)
            throw std::runtime_error("could not allocate block staging");
    }
    void open_channel(remote_handle64 h) {
        if (!rpc_input || !explicit_sync) throw std::invalid_argument("DSP queue requires shared fd-block");
        channel = std::make_unique<BlockChannel>(h);
    }
    ~BlockCache() {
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
        for (size_t l = 0; l < slabs.size(); ++l)
            if (auto ptr = slabs[l])
                if (!fastrpc_munmap(3, rpcmem_to_fd(ptr), ptr, slab_bytes()))
                    rpcmem_free(ptr);
    }
    void report(const char *phase) const {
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
        std::vector<std::pair<int, int>> tasks;
        tasks.reserve(candidates.size());
        for (int expert : candidates) {
            int resident = -1;
            for (int i = 0; i < cap; ++i)
                if (bank[i].id == expert) { resident = i; break; }
            if (resident >= 0) {
                bank[resident].age = ++tick;
                continue;
            }
            auto victim = std::min_element(bank.begin(), bank.end(),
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
        try {
            prefetch_worker->submit([this, layer, fd, slab, tasks = std::move(tasks)] {
                prefetch_tid = gettid();
                const auto begin = Clock::now();
                for (const auto &[expert, slot] : tasks) {
                    auto tmp = prefetch_scratch.empty() ? nullptr : prefetch_scratch.data();
                    read_expert(fd, expert, slab + size_t(slot) * stride(), tmp, packed_file);
                }
                for (const auto &[expert, slot] : tasks) {
                    banks[layer][slot].id = expert;
                    banks[layer][slot].predicted = true;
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
                for (const auto &r : routes) for (int e : r.ids) needed[e] = true;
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
                for (int expert : r.ids)
                    requested[expert] = true;
            for (auto &entry : bank)
                if (entry.predicted) {
                    if (entry.id >= 0 && requested[entry.id]) ++prefetch_hits;
                    else ++prefetch_wasted;
                    entry.predicted = false;
                }
        }
        for (size_t start = 0; start < x.size();) {
            std::array<bool, EXPERTS> needed{};
            size_t end = start;
            int distinct = 0;
            while (end < x.size() && end - start < 8) {
                int added = 0;
                for (int e : routes[end].ids)
                    added += !needed[e];
                if (distinct + added > cap)
                    break;
                for (int e : routes[end].ids)
                    needed[e] = true;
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
            const int count = int(missing.size());
            if (advise_missing) advise_runs(fd, missing);
            const bool split_fd = fd_overlap && (!prefill || !strcmp(fd_overlap, "all"));
            const bool overlap = ((hit_overlap_enabled && prefill) || split_fd) &&
                                 end - start > 1 && count && count < distinct;
            int hit_route[64], hit_pos[64], miss_route[64], miss_pos[64], hits = 0, misses = 0;
            for (size_t row = start; row < end; ++row) {
                if (rpc_input)
                    std::copy_n(x[row].data(), HIDDEN, rpc_input->data() + (row - start) * HIDDEN);
                else
                    inputs.insert(inputs.end(), x[row].begin(), x[row].end());
                for (int j = 0; j < TOP; ++j) {
                    int expert = routes[row].ids[j];
                    int expert_slot = (mapped ? 0 : layer * cap) + slot[expert];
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
                    hit_rc = split_fd ? qstream_fd_partial(h, rpcmem_to_fd(slab), slab_bytes(), stride(),
                                                    nullptr, 0, hit_route, hits, hit_pos, hits, nullptr, 0,
                                                    int(end - start), 1, rpc_input->data(), elements, nullptr, 0)
                                        : qstream_mapped_partial(h, slab, slab_bytes(), stride(),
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
                miss_rc = split_fd ? qstream_fd_partial(h, rpcmem_to_fd(slab), slab_bytes(), stride(),
                                                 dest.data(), count, miss_route, misses, miss_pos, misses,
                                                 prob.data(), int(prob.size()), int(end - start), 2,
                                                 nullptr, 0, result, elements)
                                    : qstream_mapped_partial(h, slab, slab_bytes(), stride(),
                                                 miss_route, misses, miss_pos, misses, prob.data(), int(prob.size()),
                                                 int(end - start), 2, nullptr, 0, y.data(), int(y.size()));
                miss_rpc_end = Clock::now();
                if (miss_rc)
                    throw std::runtime_error("DSP miss partial failed " + std::to_string(miss_rc));
                if (getenv("QSTREAM_HIT_OVERLAP_VALIDATE") && overlap_batches == 0) {
                    Vec reference(elements);
                    int check_rc = split_fd
                        ? qstream_fd_block(h, rpcmem_to_fd(slab), slab_bytes(), stride(), nullptr, 0,
                                           route.data(), int(route.size()), prob.data(), int(prob.size()),
                                           rpc_input->data(), elements, reference.data(), elements)
                        : qstream_mapped_block(h, slab, slab_bytes(), stride(), route.data(),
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
                int rc = channel ? channel->submit(rpcmem_to_fd(slab), slab_bytes(), stride(), dest, route,
                                                    prob.data(), rpc_input->descriptor(), rpc_output->descriptor())
                         : explicit_sync
                             ? qstream_fd_block(h, rpcmem_to_fd(slab), slab_bytes(), stride(), dest.data(),
                                                dest.size(), route.data(), route.size(), prob.data(), prob.size(),
                                                rpc_input ? rpc_input->data() : inputs.data(), elements,
                                                result, elements)
                         : mapped ? qstream_mapped_block(h, slab, slab_bytes(), stride(), route.data(),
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
        for (int i = 0; i < cap; ++i) {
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
            for (int i = 0; i < cap; ++i)
                if (!pinned[i] && bank[i].id < 0) {
                    target = i;
                    break;
                }
            if (target < 0) {
                for (int i = 0; i < cap; ++i)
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
            slot[expert] = target;
            missing.push_back(expert);
            dest.push_back((mapped ? 0 : layer * cap) + target);
        }

    }
    // The next tile's routes are already known. Only its new slots are writable
    // while the DSP consumes the current tile. Both sets fit even without hits.
    void pipeline(remote_handle64 h, int layer, int fd, uint8_t *slab, const std::vector<Vec> &x,
                  const std::vector<Route> &routes, std::vector<Vec> &out, std::vector<Interval> *timeline, WarmPlan *plan) {
        struct Tile {
            size_t start, end;
            std::vector<int> missing, dirty, route;
            Vec prob;
        };
        // Only widen after the entire layer union fits. The rolling fallback
        // can pin two arbitrary 8-row tiles, but not two 16-row tiles.
        size_t rpc_rows = 8;
        std::vector<size_t> order;
        auto source = [&](size_t i) { return order.empty() ? i : order[i]; };
        auto plan_tile = [&](size_t start, const Tile *active) {
            Tile t{start, std::min(x.size(), start + 8)};
            if (start == x.size()) return t;
            Pins pinned{};
            if (active) for (int i : active->route) pinned[i] = true;
            std::array<bool, EXPERTS> needed{}, resident{};
            std::array<int, EXPERTS> slot;
            for (size_t r = start; r < t.end; ++r)
                for (int e : routes[r].ids) needed[e] = true;
            ++tick;
            reserve_slots(layer, needed, slot, resident, t.missing, t.dirty, pinned);
            unique_requests += std::count(needed.begin(), needed.end(), true);
            for (size_t r = start; r < t.end; ++r) {
                for (int e : routes[r].ids) t.route.push_back(slot[e]);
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
                rpcmem_to_fd(slab), slab_bytes(), stride(), cur.dirty.data(), cur.dirty.size(),
                ids.data(), ids.size(), cur.prob.data(), cur.prob.size(),
                rpc_input->data(), elements, rpc_output->data(), elements)
                : qstream_fd_block(h, rpcmem_to_fd(slab), slab_bytes(), stride(), cur.dirty.data(),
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
            for (const auto &r : routes) for (int e : r.ids) needed[e] = true;
            if (std::count(needed.begin(), needed.end(), true) <= cap) {
                ++stream_layers;
                rpc_rows = expert_rows;
                std::array<int, EXPERTS> slot{};
                std::vector<int> missing, dest;
                reserve_slots(layer, needed, slot, resident, missing, dest, {});
                if (ready_first && routes.size() > rpc_rows && !missing.empty()) {
                    const auto begin = Clock::now();
                    // Only MoE rows are independent. Keep the router's rank order,
                    // cache ages and the surrounding recurrent state in token order.
                    std::array<bool, EXPERTS> seen = resident;
                    for (size_t r = 0; r < rpc_rows; ++r)
                        for (int e : routes[r].ids)
                            if (!seen[e]) { ++first_before; seen[e] = true; }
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
                            for (int e : routes[r].ids) misses += !seen[e];
                            if (misses < cost) { best = r; cost = misses; }
                            if (!cost) break;
                        }
                        if (i < rpc_rows) first_after += cost;
                        taken[best] = true;
                        order.push_back(best);
                        for (int e : routes[best].ids) seen[e] = true;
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
                        for (int e : route.ids) {
                            used[e] = true;
                            t.route.push_back(e == offload ? -1 : slot[e]);
                        }
                        for (int e : routes[r].ids) banks[layer][slot[e]].age = tick;
                        t.prob.insert(t.prob.end(), route.probability.begin(), route.probability.end());
                    }
                    for (int e = 0; e < EXPERTS; ++e) if (used[e]) {
                        ++unique_requests;
                        if (resident[e]) continue;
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
                    hit_reader->wait();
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
                hit_reader->submit(produce);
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
