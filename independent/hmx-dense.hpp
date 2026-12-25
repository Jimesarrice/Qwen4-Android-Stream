#pragma once
#include "prefill-profile.h"
#include "decode-layout.h"
#include "batch.hpp"
#include "expert-layout.hpp"
#include "gqa-q8.hpp"
#include "worker.hpp"
#include "qstream.h"
#include "rpcmem.h"
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class HmxDense {
    using Time = std::chrono::steady_clock;

    enum { ARENA_GDN_QKV = 0, ARENA_Q4_MISC = 1, ARENA_HC_Q2 = 2, ARENA_FP16_NORM = 3, ARENA_GDN_SCRATCH = 4, ARENA_STATE = 5, ARENA_GDN_STATE = 6 };
    enum { QTYPE_Q4_0 = 0, QTYPE_Q2_K = 1, QTYPE_F16 = 2, QTYPE_GQA_MIXED = 3 };

    struct Arena {
        uint8_t *ptr = nullptr;
        size_t bytes = 0;
        int fd = -1;
        int slot = -1;
        bool dsp_mapped = false;

        void alloc(size_t sz) {
            const size_t aligned = (sz + 4095) & ~size_t(4095);
            ptr = static_cast<uint8_t *>(
                rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, aligned));
            if (!ptr) throw std::bad_alloc();
            bytes = aligned;
            fd = rpcmem_to_fd(ptr);
            if (fd < 0) {
                rpcmem_free(ptr);
                ptr = nullptr;
                throw std::runtime_error("HmxDense arena invalid fd");
            }
        }
        void publish(remote_handle64 h, int s, bool rw = false) {
            slot = s;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            int rc = fastrpc_mmap(3, fd, ptr, 0, bytes, FASTRPC_MAP_FD);
            if (rc) throw std::runtime_error("fastrpc_mmap HmxDense arena " + std::to_string(s) + " rc=" + std::to_string(rc));
            rc = rw ? qstream_hmx_arena_map_rw(h, slot, fd, int(bytes))
                    : qstream_hmx_arena_map(h, slot, fd, int(bytes));
            if (rc) {
                fastrpc_munmap(3, fd, ptr, bytes);
                throw std::runtime_error("qstream_hmx_arena_map " + std::to_string(s) + " rc=" + std::to_string(rc));
            }
            dsp_mapped = true;
        }
        void release(remote_handle64 h) {
            if (dsp_mapped) {
                qstream_hmx_arena_unmap(h, slot);
                fastrpc_munmap(3, fd, ptr, bytes);
                dsp_mapped = false;
            }
            if (ptr) {
                rpcmem_free(ptr);
                ptr = nullptr;
            }
        }
    };

    struct StaticFloatIO {
        float *ptr = nullptr;
        size_t bytes = 0;
        int fd = -1;
        bool mapped = false;

        explicit StaticFloatIO(size_t elems) : bytes((elems * sizeof(float) + 4095) & ~size_t(4095)) {
            ptr = static_cast<float *>(rpcmem_alloc_def(bytes));
            if (!ptr) throw std::bad_alloc();
            fd = rpcmem_to_fd(ptr);
            if (fd < 0 || fastrpc_mmap(3, fd, ptr, 0, bytes, FASTRPC_MAP_STATIC)) {
                rpcmem_free(ptr);
                ptr = nullptr;
                throw std::runtime_error("HmxDense StaticFloatIO map failed");
            }
            mapped = true;
        }
        ~StaticFloatIO() {
            if (mapped) fastrpc_munmap(3, fd, ptr, bytes);
            if (ptr) rpcmem_free(ptr);
        }
        StaticFloatIO(const StaticFloatIO &) = delete;
        StaticFloatIO &operator=(const StaticFloatIO &) = delete;
    };

    struct StaticByteIO {
        uint8_t *ptr = nullptr;
        size_t bytes = 0;
        int fd = -1;
        bool mapped = false;

        explicit StaticByteIO(size_t sz) : bytes((sz + 4095) & ~size_t(4095)) {
            ptr = static_cast<uint8_t *>(rpcmem_alloc_def(bytes));
            if (!ptr) throw std::bad_alloc();
            fd = rpcmem_to_fd(ptr);
            if (fd < 0 || fastrpc_mmap(3, fd, ptr, 0, bytes, FASTRPC_MAP_STATIC)) {
                rpcmem_free(ptr);
                ptr = nullptr;
                throw std::runtime_error("HmxDense StaticByteIO map failed");
            }
            mapped = true;
        }
        ~StaticByteIO() {
            if (mapped) fastrpc_munmap(3, fd, ptr, bytes);
            if (ptr) rpcmem_free(ptr);
        }
        StaticByteIO(const StaticByteIO &) = delete;
        StaticByteIO &operator=(const StaticByteIO &) = delete;
    };

    static void pack_q4(const Tensor &w, uint8_t *dst, int row_pad_to = 0) {
        const int rows_out = row_pad_to ? row_pad_to : w.rows;
        if (w.kind != 2 || w.cols % 32 || rows_out % 32)
            throw std::runtime_error("HmxDense Q4 shape mismatch");
        const int n_tiles = rows_out / 32;
        const int kb = w.cols / 32;
#pragma omp parallel for schedule(static) if (n_tiles >= 4)
        for (int tile = 0; tile < n_tiles; ++tile) {
            for (int b = 0; b < kb; ++b) {
                auto *d = reinterpret_cast<uint16_t *>(dst + (size_t(tile) * kb + b) * 640);
                memset(d, 0, 640);
                for (int c = 0; c < 32; ++c) {
                    const int r = 32 * tile + c;
                    if (r >= w.rows) continue;
                    const uint8_t *p = w.data + size_t(r) * w.stride() + size_t(b) * 18;
                    memcpy(d + 2 * c, p, 2);
                    d[2 * c + 1] = d[2 * c];
                    for (int j = 0; j < 8; ++j) {
                        for (int lane = 0; lane < 2; ++lane) {
                            const int k = (j % 4) * 4 + lane, s = (j / 4) * 4;
                            const int u = (p[2 + k] >> s) & 15, v = (p[4 + k] >> s) & 15;
                            auto &word = d[64 * (1 + j / 2) + 2 * c + lane];
                            const uint16_t pair = uint16_t(u | (v << 4));
                            if (j % 2) word |= uint16_t(pair << 8);
                            else word = pair;
                        }
                    }
                }
            }
        }
    }

    static void pack_q2(const Tensor &w, uint8_t *dst, int row_pad_to = 0) {
        const int rows_out = row_pad_to ? row_pad_to : w.rows;
        if (w.kind != 10 || w.cols % 256 || rows_out % 32)
            throw std::runtime_error("HmxDense Q2 shape mismatch");
        const int n_tiles = rows_out / 32;
        const int kb = w.cols / 256;
#pragma omp parallel for schedule(static) if (n_tiles >= 4)
        for (int tile = 0; tile < n_tiles; ++tile) {
            for (int b = 0; b < kb; ++b) {
                uint8_t *p = dst + (size_t(tile) * kb + b) * PANEL_BYTES;
                memset(p, 0, PANEL_BYTES);
                auto *ds = reinterpret_cast<float *>(p + 2560);
                auto *dmins = reinterpret_cast<float *>(p + 2688);
                for (int c = 0; c < 32; ++c) {
                    const int r = 32 * tile + c;
                    if (r >= w.rows) continue;
                    const uint8_t *src = w.data + size_t(r) * w.stride() + size_t(b) * 84;
                    ds[c] = half_at(src + 80);
                    dmins[c] = -half_at(src + 82);
                    for (int sg = 0; sg < 16; ++sg) {
                        p[2048 + sg * 32 + c] = src[sg];
                        const uint8_t *qs = src + 16 + 32 * (sg / 8) + 16 * (sg % 2);
                        const int sh = 2 * ((sg / 2) % 4);
                        for (int u = 0; u < 4; ++u) {
                            const int q0 = (qs[u] >> sh) & 3;
                            const int q1 = (qs[4 + u] >> sh) & 3;
                            const int q2 = (qs[8 + u] >> sh) & 3;
                            const int q3 = (qs[12 + u] >> sh) & 3;
                            p[sg * 128 + c * 4 + u] = uint8_t(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
                        }
                    }
                }
            }
        }
    }

    static void pack_f32_to_f16_tiles(const Tensor &w, uint8_t *dst) {
        if ((w.kind != 0 && w.kind != 1) || w.cols % 32 || w.rows % 32)
            throw std::runtime_error("HmxDense F32->F16 shape mismatch");
        const int n_tiles = w.rows / 32;
        const int kp_count = w.cols / 2;
        auto *out = reinterpret_cast<__fp16 *>(dst);
#pragma omp parallel for schedule(static) if (n_tiles >= 4)
        for (int t = 0; t < n_tiles; ++t) {
            for (int kp = 0; kp < kp_count; ++kp) {
                __fp16 *tp = out + (size_t(t) * kp_count + kp) * 64;
                for (int c = 0; c < 32; ++c) {
                    const size_t i = size_t(32 * t + c) * w.cols + 2 * kp;
                    if (w.kind == 1) {
                        memcpy(tp + 2 * c, w.data + i * 2, 4);
                    } else {
                        const float *src = reinterpret_cast<const float *>(w.data) + i;
                        tp[2 * c] = (__fp16)src[0];
                        tp[2 * c + 1] = (__fp16)src[1];
                    }
                }
            }
        }
    }

    static void copy_in(const BatchRows &x, float *dst, int cols) {
        const int rows = int(x.size());
#pragma omp parallel for schedule(static) if (rows >= 32)
        for (int r = 0; r < rows; ++r)
            memcpy(dst + size_t(r) * cols, x[r].data(), size_t(cols) * sizeof(float));
    }

    static BatchRows copy_out(const float *src, int rows, int cols) {
        BatchRows out(rows, Vec(cols));
#pragma omp parallel for schedule(static) if (rows >= 32)
        for (int r = 0; r < rows; ++r)
            memcpy(out[r].data(), src + size_t(r) * cols, size_t(cols) * sizeof(float));
        return out;
    }

    static void pack_f32_transposed(const Tensor &w, int k_rows, int n_cols, uint8_t *dst) {
        if (w.kind != 0 || w.cols != k_rows || w.rows != n_cols)
            throw std::runtime_error("HmxDense F32 transpose shape mismatch");
        const float *src = reinterpret_cast<const float *>(w.data);
        float *out = reinterpret_cast<float *>(dst);
        for (int r = 0; r < n_cols; ++r)
            for (int k = 0; k < k_rows; ++k)
                out[size_t(k) * n_cols + r] = src[size_t(r) * k_rows + k];
    }

    static void pack_f16_to_f32_transposed(const Tensor &w, int k_rows, int n_cols, uint8_t *dst) {
        if (w.kind != 1 || w.cols != k_rows || w.rows != n_cols)
            throw std::runtime_error("HmxDense F16->F32 transpose shape mismatch");
        float *out = reinterpret_cast<float *>(dst);
        for (int r = 0; r < n_cols; ++r)
            for (int k = 0; k < k_rows; ++k)
                out[size_t(k) * n_cols + r] = half_at(w.data + 2 * (size_t(r) * k_rows + k));
    }

    struct GqaKvSlab {
        uint8_t *ptr = nullptr;
        size_t bytes = 0;
        size_t cap = 0;
        int fd = -1;
        int slot = -1;
        bool dsp_mapped = false;

        void alloc_and_map(remote_handle64 h, int s, size_t new_cap) {
            new_cap = (new_cap + 31) & ~size_t(31);
            const size_t raw_bytes = new_cap * 4 * sizeof(q8_gqa::Head) + 128;
            const size_t aligned = (raw_bytes + 4095) & ~size_t(4095);
            auto *new_ptr = static_cast<uint8_t *>(
                rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, aligned));
            if (!new_ptr) throw std::bad_alloc();
            const int new_fd = rpcmem_to_fd(new_ptr);
            if (new_fd < 0) {
                rpcmem_free(new_ptr);
                throw std::runtime_error("HmxDense GQA KV slab invalid fd");
            }
            if (fastrpc_mmap(3, new_fd, new_ptr, 0, aligned, FASTRPC_MAP_FD)) {
                rpcmem_free(new_ptr);
                throw std::runtime_error("fastrpc_mmap GQA KV slab failed");
            }
            if (qstream_gqa_kv_map(h, s, new_fd, int(aligned))) {
                fastrpc_munmap(3, new_fd, new_ptr, aligned);
                rpcmem_free(new_ptr);
                throw std::runtime_error("qstream_gqa_kv_map failed");
            }
            ptr = new_ptr;
            bytes = aligned;
            cap = new_cap;
            fd = new_fd;
            slot = s;
            dsp_mapped = true;
        }
        void release(remote_handle64 h) {
            if (dsp_mapped) {
                qstream_gqa_kv_unmap(h, slot);
                fastrpc_munmap(3, fd, ptr, bytes);
                dsp_mapped = false;
            }
            if (ptr) {
                rpcmem_free(ptr);
                ptr = nullptr;
            }
            bytes = cap = 0;
            fd = -1;
        }
    };

    struct GqaQsaSlab {
        uint8_t *ptr = nullptr;
        size_t bytes = 0;
        size_t cap_blks = 0;
        int fd = -1;
        int slot = -1;
        bool dsp_mapped = false;

        void alloc_and_map(remote_handle64 h, int s, size_t new_cap_blks) {
            new_cap_blks = (new_cap_blks + 31) & ~size_t(31);
            const size_t raw_bytes = new_cap_blks * 132 + 16 * 128 * sizeof(float) + 128;
            const size_t aligned = (raw_bytes + 4095) & ~size_t(4095);
            auto *new_ptr = static_cast<uint8_t *>(
                rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, aligned));
            if (!new_ptr) throw std::bad_alloc();
            memset(new_ptr, 0, aligned);
            const int new_fd = rpcmem_to_fd(new_ptr);
            if (new_fd < 0) {
                rpcmem_free(new_ptr);
                throw std::runtime_error("HmxDense QSA slab invalid fd");
            }
            if (fastrpc_mmap(3, new_fd, new_ptr, 0, aligned, FASTRPC_MAP_FD)) {
                rpcmem_free(new_ptr);
                throw std::runtime_error("fastrpc_mmap QSA slab failed");
            }
            if (qstream_gqa_qsa_map(h, s, new_fd, int(aligned))) {
                fastrpc_munmap(3, new_fd, new_ptr, aligned);
                rpcmem_free(new_ptr);
                throw std::runtime_error("qstream_gqa_qsa_map failed");
            }
            ptr = new_ptr;
            bytes = aligned;
            cap_blks = new_cap_blks;
            fd = new_fd;
            slot = s;
            dsp_mapped = true;
        }
        void release(remote_handle64 h) {
            if (dsp_mapped) {
                qstream_gqa_qsa_unmap(h, slot);
                fastrpc_munmap(3, fd, ptr, bytes);
                dsp_mapped = false;
            }
            if (ptr) {
                rpcmem_free(ptr);
                ptr = nullptr;
            }
            bytes = cap_blks = 0;
            fd = -1;
        }
    };

    remote_handle64 handle;
    std::array<Arena, 7> arenas;
    std::array<GqaKvSlab, 10> gqa_slabs;
    std::array<GqaQsaSlab, 10> qsa_slabs;
    std::array<int, 40> off_gdn_conv_st{}, off_gdn_delta_st{};
    std::array<int, 40> off_gqa_q_norm{}, off_gqa_k_norm{}, off_gqa_idx_q_norm{}, off_gqa_idx_k_norm{};
    bool gdn_state_resident = false;
    bool gdn_decode_active = false;
    bool qsa_dsp_dirty = false;
    std::array<int, 30> gdn_conv_off_list{}, gdn_delta_off_list{};
    std::array<unsigned long long, 5> gdn_dec_us{};
    size_t gdn_dec_calls = 0, gdn_dec_commits = 0;
    double gdn_dec_sec = 0, gdn_dec_commit_sec = 0;
    StaticFloatIO io_in, io_out, io_inj, io_gdn_conv, io_gdn_delta, io_prob;
    StaticByteIO io_route;
    StaticByteIO io_narrow;
    StaticFloatIO io_narrow_scale;
    std::unique_ptr<StaticByteIO> io_gqa_pos, io_gqa_mask;
    std::vector<uint64_t> qsa_blk_mask;
    std::vector<int> qsa_blk_list;
    std::unique_ptr<ExpertWorker> dispatch;
    int max_batch;
    int st_off_hidden = 0, st_off_x = 0, st_off_sub = 0, st_off_inj = 0;
    bool state_hidden_dirty_in = false;

    std::array<int, 40> off_gdn_qkv{}, off_gdn_out{}, off_gqa_qkv{}, off_gqa_out{}, off_router{};
    bool gqa_index_f16 = false;
    std::array<int, 40> off_shexp{}, off_shexp_gate{};
    std::array<int, 40> off_gdn_conv{}, off_gdn_a{}, off_gdn_bias{}, off_gdn_norm{};
    std::array<int, 80> off_hc_down{}, off_hc_up{}, off_hc_norm{};
    int off_ple_kv = -1, off_ple_nk = -1, off_ple_nq = -1, off_ple_nc = -1, off_ple_conv = -1;
    bool has_ple = false;

  public:
    struct Stat {
        size_t calls = 0;
        double sec = 0;
    };
    Stat st_gdn_qkv, st_gdn_out, st_gqa_qkv, st_gqa_out, st_hc, st_router, st_gdn_pf, st_gqa_pf;
    std::array<unsigned long long, GDN_STAT_COUNT> gdn_pf_us{};
    std::array<unsigned long long, GQA_STAT_COUNT> gqa_pf_us{};
    double pack_sec = 0, overlap_sec = 0, local_sec = 0;
    size_t overlaps = 0;

    static long reserve_kib_for(int max_rows = 512) {
        const long arena_kib = (463200L + 340800L + 161920L + 47968L);
        const long scratch_kib = (long(max_rows) * 16448L * 4L + 4095L) / 1024L;
        const long state_kib = (long(max_rows) * 12292L * 4L + 4095L) / 1024L + 128L;
        const long io_kib = (long(max_rows) * (8192 + 12288 + 4) * 4 + (24576L + 524288L) * 4 + 1023) / 1024 + 4096L;
        return arena_kib + scratch_kib + state_kib + io_kib + 16384;
    }
    static size_t packed_bytes(const Tensor &w, int pad_rows = 0) {
        const int rows = pad_rows ? pad_rows : w.rows;
        if (rows < w.rows || rows % 32 || w.cols <= 0 ||
            (w.kind != 2 && w.kind != 10) || w.cols % (w.kind == 2 ? 32 : 256))
            throw std::runtime_error("unsupported HC/shared weight shape");
        return size_t(rows / 32) * (w.cols / (w.kind == 2 ? 32 : 256)) * (w.kind == 2 ? 640 : PANEL_BYTES);
    }
    static void pack_quant(const Tensor &w, uint8_t *dst, int pad_rows = 0) {
        if (w.kind == 2) pack_q4(w, dst, pad_rows);
        else if (w.kind == 10) pack_q2(w, dst, pad_rows);
        else throw std::runtime_error("unsupported HC/shared quantization");
    }
    static size_t hc_shared_bytes(const std::map<std::string, Tensor> &tensors) {
        size_t total = 0;
        for (int l = 0; l < 40; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char *hc : {"hc_attn", "hc_ffn"}) {
                const std::string hp = p + hc;
                total += packed_bytes(tensors.at(hp + "_down.weight"));
                total += packed_bytes(tensors.at(hp + "_inject.weight"), 32);
                total += packed_bytes(tensors.at(hp + "_up.weight"));
            }
            for (const char *name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
                total += packed_bytes(tensors.at(p + name));
        }
        return total;
    }
    static long reserve_kib_for(int rows, const std::map<std::string, Tensor> &tensors) {
        // Keep the legacy activation/IO allowance and replace its quantized arena term.
        const size_t legacy_bytes = 80 * size_t(9 * 32 + 256) * PANEL_BYTES + 40 * size_t(PANEL_EXPERT);
        long index_extra = 0;
        for (int l = 3; l < 40; l += 4) {
            for (const char *suffix : {"indexer.q_proj.weight", "indexer.k_proj.weight"}) {
                const auto &w = tensors.at("blk." + std::to_string(l) + "." + suffix);
                if (w.kind == 1) index_extra += long(w.rows) * w.cols * 2 - long(w.rows / 32) * (w.cols / 32) * 640;
                else if (w.kind != 2) throw std::runtime_error("unsupported QSA projection format");
            }
        }
        return reserve_kib_for(rows) + (long(hc_shared_bytes(tensors)) - long(legacy_bytes) + index_extra) / 1024;
    }
    static constexpr long reserve_kib = 1135L * 1024;

    HmxDense(remote_handle64 h, const std::map<std::string, Tensor> &tensors, int max_rows = 512, bool overlap = false)
        : handle(h),
          io_in(size_t(max_rows) * 8192),
          io_out(size_t(max_rows) * 12288),
          io_inj(size_t(max_rows) * 4),
          io_gdn_conv(3 * 8192),
          io_gdn_delta(32 * 128 * 128),
          io_prob(size_t(max_rows) * TOP),
          io_route(size_t(max_rows) * TOP * sizeof(int)),
          io_narrow(8 * 8192 + 8 * 256 * sizeof(int)),
          io_narrow_scale(8 * 256),
          io_gqa_pos(std::make_unique<StaticByteIO>(512 * 1024)),
          io_gqa_mask(std::make_unique<StaticByteIO>(3584 * 1024)),
          max_batch(max_rows) {
        if (overlap) dispatch = std::make_unique<ExpertWorker>();
        const auto t0 = Time::now();

        const size_t gdn_qkv_stride = size_t(12352 / 32) * (2048 / 32) * 640; // 15.078 MiB (qkv+gate+alpha+beta)
        const size_t gdn_out_stride = size_t(2048 / 32) * (4096 / 32) * 640;  // 5 MiB
        gqa_index_f16 = tensors.at("blk.3.indexer.q_proj.weight").kind == 1;
        const size_t gqa_qkv_stride = gqa_index_f16
            ? size_t(9216 / 32) * (2048 / 32) * 640 + size_t(640) * 2048 * 2
            : size_t(9856 / 32) * (2048 / 32) * 640;
        const size_t gqa_out_stride = size_t(2048 / 32) * (4096 / 32) * 640;  // 5 MiB
        const int hc_kind = tensors.at("blk.0.hc_attn_down.weight").kind;
        const int shexp_kind = tensors.at("blk.0.ffn_gate_shexp.weight").kind;
        if ((hc_kind != 2 && hc_kind != 10) || (shexp_kind != 2 && shexp_kind != 10))
            throw std::runtime_error("unsupported HC/shared format");
        const size_t hc_down_stride = hc_kind == 2 ? size_t(9) * 256 * 640 : size_t(9) * 32 * PANEL_BYTES;
        const size_t hc_up_stride = hc_kind == 2 ? size_t(256) * 8 * 640 : size_t(256) * PANEL_BYTES;
        const size_t shared_matrix_stride = shexp_kind == 2 ? size_t(16) * 64 * 640 : PANEL_MATRIX;
        const size_t shared_expert_stride = 3 * shared_matrix_stride;
        const size_t router_stride = size_t(256) * 2048 * 2;                   // 1 MiB
        const size_t norm_stride = size_t(8192) * sizeof(float);               // 32 KiB
        const size_t sgate_stride = size_t(2048) * sizeof(float);              // 8 KiB
        const size_t gdn_conv_stride = size_t(4) * 8192 * sizeof(float);       // 128 KiB
        const size_t gdn_vec_stride = 128;                                     // 32 floats padded to 128B
        const size_t gdn_norm_stride = size_t(128) * sizeof(float);            // 512 B
        const size_t gqa_norm_stride = size_t(256) * sizeof(float);            // 1024 B
        const size_t gqa_idx_norm_stride = size_t(128) * sizeof(float);        // 512 B
        const size_t gdn_scratch_bytes = size_t(max_rows) * 16448 * sizeof(float);
        has_ple = tensors.count("blk.1.ple_key.weight") && tensors.count("blk.1.ple_value.weight") &&
                  tensors.at("blk.1.ple_key.weight").kind == 2 && tensors.at("blk.1.ple_value.weight").kind == 2;
        const size_t ple_kv_stride = has_ple ? size_t(10240 / 32) * (2048 / 32) * 640 : 0; // 12.5 MiB
        const size_t ple_param_bytes = has_ple ? (3 * norm_stride + gdn_conv_stride) : 0;  // 224 KiB

        arenas[ARENA_GDN_QKV].alloc(30 * gdn_qkv_stride);
        arenas[ARENA_Q4_MISC].alloc(30 * gdn_out_stride + 10 * (gqa_qkv_stride + gqa_out_stride) + ple_kv_stride);
        arenas[ARENA_HC_Q2].alloc(hc_shared_bytes(tensors));
        arenas[ARENA_FP16_NORM].alloc(40 * (router_stride + sgate_stride) + 80 * norm_stride +
                                      30 * (gdn_conv_stride + 2 * gdn_vec_stride + gdn_norm_stride) +
                                      10 * (2 * gqa_norm_stride + 2 * gqa_idx_norm_stride) +
                                      ple_param_bytes);
        arenas[ARENA_GDN_SCRATCH].alloc(gdn_scratch_bytes);
        auto align4k = [](size_t v) { return (v + 4095) & ~size_t(4095); };
        st_off_hidden = 0;
        st_off_x = int(align4k(size_t(max_rows) * 8192 * sizeof(float)));
        st_off_sub = st_off_x + int(align4k(size_t(max_rows) * 2048 * sizeof(float)));
        st_off_inj = st_off_sub + int(align4k(size_t(max_rows) * 2048 * sizeof(float)));
        const size_t state_bytes = size_t(st_off_inj) + align4k(size_t(max_rows) * 4 * sizeof(float));
        arenas[ARENA_STATE].alloc(state_bytes);
        // Resident DSP GDN state arena (30 layers x (96 KiB conv + 2048 KiB delta) = 62.8 MiB)
        size_t o_gs = 0;
        const size_t gdn_conv_st_bytes = size_t(3) * 8192 * sizeof(float);
        const size_t gdn_delta_st_bytes = size_t(32) * 128 * 128 * sizeof(float);
        int gidx = 0;
        for (int l = 0; l < 40; ++l) {
            if (l % 4 != 3) {
                off_gdn_conv_st[l] = int(o_gs); gdn_conv_off_list[gidx] = int(o_gs); o_gs += gdn_conv_st_bytes;
                off_gdn_delta_st[l] = int(o_gs); gdn_delta_off_list[gidx] = int(o_gs); o_gs += gdn_delta_st_bytes;
                ++gidx;
            }
        }
        arenas[ARENA_GDN_STATE].alloc(o_gs);
        memset(arenas[ARENA_GDN_STATE].ptr, 0, o_gs);

        // Build deterministic offsets first, then pack independent layer payloads in parallel.
        // The old loop performed all ~1 GiB of quantization/transposition on one host thread;
        // on 16 GB phones this made first-token latency vary with page-cache pressure.
        struct LayerPackPlan {
            size_t gdn_qkv = 0, gdn_out = 0, gqa_qkv = 0, gqa_out = 0;
            size_t gdn_conv = 0, gdn_a = 0, gdn_bias = 0, gdn_norm = 0;
            size_t gqa_q_norm = 0, gqa_k_norm = 0, gqa_idx_q_norm = 0, gqa_idx_k_norm = 0;
            size_t hc_down[2] = {}, hc_up[2] = {}, hc_norm[2] = {};
            size_t shexp = 0, shexp_gate = 0, router = 0;
        };
        std::array<LayerPackPlan, 40> plan{};
        size_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        for (int l = 0; l < 40; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (l % 4 != 3) {
                plan[l].gdn_qkv = o0; off_gdn_qkv[l] = int(o0); o0 += gdn_qkv_stride;
                plan[l].gdn_out = o1; off_gdn_out[l] = int(o1); o1 += gdn_out_stride;
                plan[l].gdn_conv = o3; off_gdn_conv[l] = int(o3); o3 += gdn_conv_stride;
                plan[l].gdn_a = o3; off_gdn_a[l] = int(o3); o3 += gdn_vec_stride;
                plan[l].gdn_bias = o3; off_gdn_bias[l] = int(o3); o3 += gdn_vec_stride;
                plan[l].gdn_norm = o3; off_gdn_norm[l] = int(o3); o3 += gdn_norm_stride;
            } else {
                plan[l].gqa_qkv = o1; off_gqa_qkv[l] = int(o1); o1 += gqa_qkv_stride;
                plan[l].gqa_out = o1; off_gqa_out[l] = int(o1); o1 += gqa_out_stride;
                plan[l].gqa_q_norm = o3; off_gqa_q_norm[l] = int(o3); o3 += gqa_norm_stride;
                plan[l].gqa_k_norm = o3; off_gqa_k_norm[l] = int(o3); o3 += gqa_norm_stride;
                plan[l].gqa_idx_q_norm = o3; off_gqa_idx_q_norm[l] = int(o3); o3 += gqa_idx_norm_stride;
                plan[l].gqa_idx_k_norm = o3; off_gqa_idx_k_norm[l] = int(o3); o3 += gqa_idx_norm_stride;
                for (const char *suffix : {"indexer.q_proj.weight", "indexer.k_proj.weight"}) {
                    const auto &tw = tensors.at(p + suffix);
                    if (tw.kind != (gqa_index_f16 ? 1 : 2))
                        throw std::runtime_error("mixed QSA projection formats across layers");
                }
            }
            for (int is_ffn = 0; is_ffn < 2; ++is_ffn) {
                const int idx = 2 * l + is_ffn;
                const std::string hp = p + (is_ffn ? "hc_ffn" : "hc_attn");
                plan[l].hc_down[is_ffn] = o2; off_hc_down[idx] = int(o2); o2 += hc_down_stride;
                plan[l].hc_up[is_ffn] = o2; off_hc_up[idx] = int(o2); o2 += hc_up_stride;
                plan[l].hc_norm[is_ffn] = o3; off_hc_norm[idx] = int(o3); o3 += norm_stride;
                for (const char *suffix : {"_down.weight", "_inject.weight", "_up.weight"})
                    if (tensors.at(hp + suffix).kind != hc_kind)
                        throw std::runtime_error("mixed HC quantization across layers");
            }
            plan[l].shexp = o2; off_shexp[l] = int(o2); o2 += shared_expert_stride;
            for (const char *name : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
                if (tensors.at(p + name).kind != shexp_kind)
                    throw std::runtime_error("mixed shared-expert quantization across layers");
            plan[l].shexp_gate = o3; off_shexp_gate[l] = int(o3); o3 += sgate_stride;
            plan[l].router = o3; off_router[l] = int(o3); o3 += router_stride;
        }

#pragma omp parallel for schedule(static) if (getenv("QSTREAM_PARALLEL_PACK"))
        for (int l = 0; l < 40; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const auto &pl = plan[l];
            if (l % 4 != 3) {
                pack_q4(tensors.at(p + "attn_qkv.weight"), arenas[ARENA_GDN_QKV].ptr + pl.gdn_qkv);
                pack_q4(tensors.at(p + "attn_gate.weight"), arenas[ARENA_GDN_QKV].ptr + pl.gdn_qkv + size_t(8192 / 32) * (2048 / 32) * 640);
                pack_q4(tensors.at(p + "ssm_alpha.weight"), arenas[ARENA_GDN_QKV].ptr + pl.gdn_qkv + size_t(12288 / 32) * (2048 / 32) * 640);
                pack_q4(tensors.at(p + "ssm_beta.weight"), arenas[ARENA_GDN_QKV].ptr + pl.gdn_qkv + size_t(12320 / 32) * (2048 / 32) * 640);
                pack_q4(tensors.at(p + "ssm_out.weight"), arenas[ARENA_Q4_MISC].ptr + pl.gdn_out);
                pack_f32_transposed(tensors.at(p + "ssm_conv1d.weight"), 4, 8192, arenas[ARENA_FP16_NORM].ptr + pl.gdn_conv);
                memset(arenas[ARENA_FP16_NORM].ptr + pl.gdn_a, 0, gdn_vec_stride);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gdn_a, tensors.at(p + "ssm_a").data, 32 * sizeof(float));
                memset(arenas[ARENA_FP16_NORM].ptr + pl.gdn_bias, 0, gdn_vec_stride);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gdn_bias, tensors.at(p + "ssm_dt.bias").data, 32 * sizeof(float));
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gdn_norm, tensors.at(p + "ssm_norm.weight").data, gdn_norm_stride);
            } else {
                size_t cur = pl.gqa_qkv;
                auto append_q4 = [&](const std::string &name) {
                    const auto &tw = tensors.at(name);
                    pack_q4(tw, arenas[ARENA_Q4_MISC].ptr + cur);
                    cur += size_t(tw.rows / 32) * (tw.cols / 32) * 640;
                };
                append_q4(p + "attn_q.weight"); append_q4(p + "attn_k.weight"); append_q4(p + "attn_v.weight");
                for (const char *suffix : {"indexer.q_proj.weight", "indexer.k_proj.weight"}) {
                    const auto &tw = tensors.at(p + suffix);
                    if (gqa_index_f16) {
                        pack_f32_to_f16_tiles(tw, arenas[ARENA_Q4_MISC].ptr + cur);
                        cur += size_t(tw.rows) * tw.cols * 2;
                    } else append_q4(p + suffix);
                }
                pack_q4(tensors.at(p + "attn_output.weight"), arenas[ARENA_Q4_MISC].ptr + pl.gqa_out);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gqa_q_norm, tensors.at(p + "attn_q_norm.weight").data, gqa_norm_stride);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gqa_k_norm, tensors.at(p + "attn_k_norm.weight").data, gqa_norm_stride);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gqa_idx_q_norm, tensors.at(p + "indexer.q_norm.weight").data, gqa_idx_norm_stride);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.gqa_idx_k_norm, tensors.at(p + "indexer.k_norm.weight").data, gqa_idx_norm_stride);
            }
            for (int is_ffn = 0; is_ffn < 2; ++is_ffn) {
                const std::string hp = p + (is_ffn ? "hc_ffn" : "hc_attn");
                pack_quant(tensors.at(hp + "_down.weight"), arenas[ARENA_HC_Q2].ptr + pl.hc_down[is_ffn]);
                pack_quant(tensors.at(hp + "_inject.weight"), arenas[ARENA_HC_Q2].ptr + pl.hc_down[is_ffn] + hc_down_stride / 9 * 8, 32);
                pack_quant(tensors.at(hp + "_up.weight"), arenas[ARENA_HC_Q2].ptr + pl.hc_up[is_ffn]);
                memcpy(arenas[ARENA_FP16_NORM].ptr + pl.hc_norm[is_ffn], tensors.at(hp + "_norm.weight").data, norm_stride);
            }
            pack_quant(tensors.at(p + "ffn_gate_shexp.weight"), arenas[ARENA_HC_Q2].ptr + pl.shexp);
            pack_quant(tensors.at(p + "ffn_up_shexp.weight"), arenas[ARENA_HC_Q2].ptr + pl.shexp + shared_matrix_stride);
            pack_quant(tensors.at(p + "ffn_down_shexp.weight"), arenas[ARENA_HC_Q2].ptr + pl.shexp + 2 * shared_matrix_stride);
            memcpy(arenas[ARENA_FP16_NORM].ptr + pl.shexp_gate, tensors.at(p + "ffn_gate_inp_shexp.weight").data, sgate_stride);
            pack_f32_to_f16_tiles(tensors.at(p + "ffn_gate_inp.weight"), arenas[ARENA_FP16_NORM].ptr + pl.router);
        }
        if (has_ple) {
            off_ple_kv = int(o1);
            pack_q4(tensors.at("blk.1.ple_key.weight"), arenas[ARENA_Q4_MISC].ptr + o1);
            pack_q4(tensors.at("blk.1.ple_value.weight"),
                    arenas[ARENA_Q4_MISC].ptr + o1 + size_t(8192 / 32) * (2048 / 32) * 640);
            o1 += ple_kv_stride;

            off_ple_nk = int(o3);
            memcpy(arenas[ARENA_FP16_NORM].ptr + o3, tensors.at("blk.1.ple_norm_key.weight").data, norm_stride);
            o3 += norm_stride;
            off_ple_nq = int(o3);
            memcpy(arenas[ARENA_FP16_NORM].ptr + o3, tensors.at("blk.1.ple_norm_query.weight").data, norm_stride);
            o3 += norm_stride;
            off_ple_nc = int(o3);
            memcpy(arenas[ARENA_FP16_NORM].ptr + o3, tensors.at("blk.1.ple_norm_conv.weight").data, norm_stride);
            o3 += norm_stride;
            off_ple_conv = int(o3);
            pack_f16_to_f32_transposed(tensors.at("blk.1.ple_conv1d.weight"), 4, 8192,
                                       arenas[ARENA_FP16_NORM].ptr + o3);
            o3 += gdn_conv_stride;
        }

        if (o2 > arenas[ARENA_HC_Q2].bytes) throw std::runtime_error("HC/shared arena overflow");
        const int fmt_rc = qstream_hmx_weight_formats(handle, hc_kind == 2 ? 0 : 1, shexp_kind == 2 ? 0 : 1);
        if (fmt_rc) throw std::runtime_error("DSP weight format configuration " + std::to_string(fmt_rc));
        fprintf(stderr, "hmx_weight_formats hc=%s shared=%s packed_kib=%zu\n",
                hc_kind == 2 ? "Q4_0" : "Q2_K", shexp_kind == 2 ? "Q4_0" : "Q2_K", o2 / 1024);
        for (int s = 0; s < 7; ++s) arenas[s].publish(handle, s, s == ARENA_GDN_SCRATCH || s == ARENA_STATE || s == ARENA_GDN_STATE);
        pack_sec = std::chrono::duration<double>(Time::now() - t0).count();
        fprintf(stderr, "hmx_dense arenas_mib=%.1f/%.1f/%.1f/%.1f/%.1f/%.1f/%.1f io_rows=%d pack_s=%.4f\n",
                arenas[0].bytes / 1048576.0, arenas[1].bytes / 1048576.0,
                arenas[2].bytes / 1048576.0, arenas[3].bytes / 1048576.0,
                arenas[4].bytes / 1048576.0, arenas[5].bytes / 1048576.0,
                arenas[6].bytes / 1048576.0, max_batch, pack_sec);
    }

    void release_prefill_arenas(bool keep_gdn_decode = false) {
        // Release prefill-only weight/scratch/state arenas after prefill finishes.
        // Keep gqa_slabs (backing Q8 KV cache) intact!
        // When keep_gdn_decode=true (Phase 8C-3): keep ARENA_GDN_QKV (452M), ARENA_Q4_MISC (333M),
        // ARENA_FP16_NORM (47M), and ARENA_GDN_STATE (63M); release ARENA_HC_Q2 (158M),
        // ARENA_STATE (48M), ARENA_GDN_SCRATCH (64M), and QSA slabs (21M), then re-allocate
        // ARENA_GDN_SCRATCH as the 74 MiB decode RW + rollback snapshot arena!
        size_t freed = 0;
        if (keep_gdn_decode) {
            for (int s : {ARENA_HC_Q2, ARENA_STATE, ARENA_GDN_SCRATCH}) {
                freed += arenas[s].bytes;
                arenas[s].release(handle);
            }
            for (int s = 9; s >= 0; --s) {
                freed += qsa_slabs[s].bytes;
                qsa_slabs[s].release(handle);
            }
            arenas[ARENA_GDN_SCRATCH].alloc(DEC_RW_ARENA_BYTES);
            memset(arenas[ARENA_GDN_SCRATCH].ptr, 0, DEC_RW_ARENA_BYTES);
            arenas[ARENA_GDN_SCRATCH].publish(handle, ARENA_GDN_SCRATCH, true);
            gdn_decode_active = true;
            fprintf(stderr, "hmx_dense release_prefill_arenas gdn_decode=1 freed_mib=%.1f dec_rw_mib=%.1f\n",
                    freed / 1048576.0, arenas[ARENA_GDN_SCRATCH].bytes / 1048576.0);
            return;
        }
        for (int s = 6; s >= 0; --s) {
            freed += arenas[s].bytes;
            arenas[s].release(handle);
        }
        for (int s = 9; s >= 0; --s) {
            freed += qsa_slabs[s].bytes;
            qsa_slabs[s].release(handle);
        }
        fprintf(stderr, "hmx_dense release_prefill_arenas freed_mib=%.1f\n", freed / 1048576.0);
    }

    bool uses_gdn_decode() const { return gdn_decode_active; }
    bool has_resident_gdn() const { return gdn_state_resident; }
    bool has_pending_qsa() const { return qsa_dsp_dirty; }

    BatchRows gdn_decode_layer(int layer, int start_pos, const BatchRows &x, bool verify) {
        const int rows = int(x.size());
        const int gdn_idx = layer - (layer / 4);
        if (!gdn_decode_active || layer % 4 == 3 || gdn_idx < 0 || gdn_idx >= DEC_GDN_LAYERS ||
            rows < 1 || rows > DEC_MAX_ROWS)
            throw std::runtime_error("HmxDense gdn_decode_layer invalid call");
        const auto t0 = Time::now();
        copy_in(x, io_in.ptr, DEC_HIDDEN);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, 5> stats{};
        int rc = qstream_gdn_decode_layer(
            handle, gdn_idx,
            ARENA_GDN_QKV, off_gdn_qkv[layer],
            ARENA_Q4_MISC, off_gdn_out[layer],
            ARENA_FP16_NORM, off_gdn_conv[layer], off_gdn_a[layer], off_gdn_bias[layer], off_gdn_norm[layer],
            ARENA_GDN_STATE, off_gdn_conv_st[layer], off_gdn_delta_st[layer],
            ARENA_GDN_SCRATCH,
            rows, start_pos, verify ? 1 : 0,
            io_in.ptr, rows * DEC_HIDDEN,
            io_out.ptr, rows * DEC_HIDDEN,
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gdn_decode_layer RPC rc=" + std::to_string(rc));
        auto res = copy_out(io_out.ptr, rows, DEC_HIDDEN);
        ++gdn_dec_calls;
        gdn_dec_sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < 5; ++i) gdn_dec_us[i] += (unsigned long long)stats[i];
        return res;
    }

    void gdn_decode_commit(int used, int rows, int start_pos) {
        if (!gdn_decode_active || used >= rows) return;
        const auto t0 = Time::now();
        int rc = qstream_gdn_decode_commit(
            handle, ARENA_GDN_STATE, ARENA_GDN_SCRATCH,
            used, rows, start_pos,
            gdn_conv_off_list.data(), int(gdn_conv_off_list.size()),
            gdn_delta_off_list.data(), int(gdn_delta_off_list.size()));
        if (rc) throw std::runtime_error("HmxDense gdn_decode_commit RPC rc=" + std::to_string(rc));
        ++gdn_dec_commits;
        gdn_dec_commit_sec += std::chrono::duration<double>(Time::now() - t0).count();
    }

    ~HmxDense() {
        for (int s = 9; s >= 0; --s) qsa_slabs[s].release(handle);
        for (int s = 9; s >= 0; --s) gqa_slabs[s].release(handle);
        for (int s = 6; s >= 0; --s) arenas[s].release(handle);
    }
    HmxDense(const HmxDense &) = delete;
    HmxDense &operator=(const HmxDense &) = delete;

    void attach_gqa_kv(int layer, q8_gqa::Cache &cache, size_t need_cap) {
        const int gidx = layer / 4;
        if (layer % 4 != 3 || gidx < 0 || gidx >= 10) throw std::runtime_error("bad GQA layer");
        need_cap = (need_cap + 31) & ~size_t(31);
        GqaKvSlab &cur = gqa_slabs[gidx];
        if (cur.ptr && cur.cap >= need_cap) {
            if (!cache.is_external()) {
                cache.attach_external_split(cur.ptr, cur.cap);
                std::atomic_thread_fence(std::memory_order_seq_cst);
            }
            return;
        }
        if (cache.is_external()) cache.detach_to_owned();
        cur.release(handle);
        const size_t raw_bytes = need_cap * 4 * sizeof(q8_gqa::Head) + 128;
        const size_t aligned = (raw_bytes + 4095) & ~size_t(4095);
        auto *new_ptr = static_cast<uint8_t *>(
            rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, aligned));
        if (!new_ptr) throw std::bad_alloc();
        cache.attach_external_split(new_ptr, need_cap);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        const int new_fd = rpcmem_to_fd(new_ptr);
        if (new_fd < 0) {
            cache.detach_to_owned();
            rpcmem_free(new_ptr);
            throw std::runtime_error("HmxDense GQA KV slab invalid fd");
        }
        if (fastrpc_mmap(3, new_fd, new_ptr, 0, aligned, FASTRPC_MAP_FD)) {
            cache.detach_to_owned();
            rpcmem_free(new_ptr);
            throw std::runtime_error("fastrpc_mmap GQA KV slab failed");
        }
        if (qstream_gqa_kv_map(handle, gidx, new_fd, int(aligned))) {
            fastrpc_munmap(3, new_fd, new_ptr, aligned);
            cache.detach_to_owned();
            rpcmem_free(new_ptr);
            throw std::runtime_error("qstream_gqa_kv_map failed");
        }
        cur.ptr = new_ptr;
        cur.bytes = aligned;
        cur.cap = need_cap;
        cur.fd = new_fd;
        cur.slot = gidx;
        cur.dsp_mapped = true;
    }
    void detach_gqa_kv(int layer, q8_gqa::Cache &cache) {
        const int gidx = layer / 4;
        if (layer % 4 != 3 || gidx < 0 || gidx >= 10) return;
        if (cache.is_external()) cache.detach_to_owned();
        gqa_slabs[gidx].release(handle);
    }
    void fence_gqa_kv_write() const { std::atomic_thread_fence(std::memory_order_seq_cst); }

    bool can_overlap() const { return bool(dispatch); }
    int shexp_arena() const { return ARENA_HC_Q2; }
    int shexp_offset(int layer) const { return off_shexp[layer]; }
    int sgate_arena() const { return ARENA_FP16_NORM; }
    int sgate_offset(int layer) const { return off_shexp_gate[layer]; }
    int state_arena() const { return ARENA_STATE; }
    int state_off_hidden() const { return st_off_hidden; }
    int state_off_x() const { return st_off_x; }
    int state_off_sub() const { return st_off_sub; }
    int state_off_inj() const { return st_off_inj; }
    const int *route_ids_buf() const { return reinterpret_cast<const int *>(io_route.ptr); }
    const float *route_probs_buf() const { return io_prob.ptr; }

    void upload_hidden(const BatchRows &hidden) {
        const int rows = int(hidden.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense upload_hidden bad rows");
        copy_in(hidden, reinterpret_cast<float *>(arenas[ARENA_STATE].ptr + st_off_hidden), 8192);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        state_hidden_dirty_in = true;
    }

    void sync_hidden_to_host(int rows, bool &pending_combine, int row0, int nrows, BatchRows &hidden) {
        if (rows < 1 || rows > max_batch || row0 < 0 || nrows < 0 || row0 + nrows > rows)
            throw std::runtime_error("HmxDense sync_hidden bad bounds");
        int rc = qstream_state_sync(handle, ARENA_STATE, st_off_hidden, st_off_sub, st_off_inj,
                                    rows, pending_combine ? 1 : 0, row0, nrows, 1);
        if (rc) throw std::runtime_error("HmxDense state_sync RPC rc=" + std::to_string(rc));
        pending_combine = false;
        if (nrows > 0) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (int(hidden.size()) != rows) hidden.assign(rows, Vec(8192));
            const float *src = reinterpret_cast<const float *>(arenas[ARENA_STATE].ptr + st_off_hidden);
#pragma omp parallel for schedule(static) if (nrows >= 32)
            for (int r = 0; r < nrows; ++r) {
                if (hidden[row0 + r].size() != 8192) hidden[row0 + r].resize(8192);
                memcpy(hidden[row0 + r].data(), src + size_t(row0 + r) * 8192, 8192 * sizeof(float));
            }
        }
    }

    bool can_dsp_ple() const { return has_ple; }

    void ple_apply_state(int rows, int start_pos, bool &pending_combine,
                         const BatchRows &ple_emb, std::array<Vec, 10> &ple_history) {
        if (!has_ple || rows < 1 || rows > max_batch)
            throw std::runtime_error("HmxDense ple_apply_state invalid call");
        copy_in(ple_emb, io_in.ptr, 2048);
        // Pack 10-row ple_history ring buffer (81920 floats = 320 KiB) into io_out.ptr
        for (int s = 0; s < 10; ++s) {
            float *dst = io_out.ptr + size_t(s) * 8192;
            if (ple_history[s].size() == 8192) memcpy(dst, ple_history[s].data(), 8192 * sizeof(float));
            else memset(dst, 0, 8192 * sizeof(float));
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        int rc = qstream_ple_apply_state(
            handle, ARENA_Q4_MISC, off_ple_kv,
            ARENA_FP16_NORM, off_ple_nk, off_ple_nq, off_ple_nc, off_ple_conv,
            ARENA_GDN_SCRATCH,
            ARENA_STATE, st_off_hidden, st_off_sub, st_off_inj,
            rows, start_pos, pending_combine ? 1 : 0,
            io_in.ptr, rows * 2048,
            io_out.ptr, 10 * 8192);
        if (rc) throw std::runtime_error("HmxDense ple_apply_state RPC rc=" + std::to_string(rc));
        pending_combine = false;
        // Write back updated tail slots into ple_history for subsequent chunks & decode
        const int tail_start = std::max(0, rows - 10);
        for (int i = tail_start; i < rows; ++i) {
            const int slot = (start_pos + i) % 10;
            if (ple_history[slot].size() != 8192) ple_history[slot].resize(8192);
            memcpy(ple_history[slot].data(), io_out.ptr + size_t(slot) * 8192, 8192 * sizeof(float));
        }
    }

    void hc_mix_state(int layer, bool is_ffn, int rows, bool &pending_combine, bool do_router,
                      int *route_out = nullptr, float *prob_out = nullptr) {
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense hc_mix_state bad rows");
        const int idx = 2 * layer + (is_ffn ? 1 : 0);
        const auto t0 = Time::now();
        const int flags = (pending_combine ? 1 : 0) | (state_hidden_dirty_in ? 2 : 0) | (do_router ? 4 : 0);
        const int rlen = do_router ? rows * TOP : 1;
        int rc = qstream_hmx_hc_mix_state(
            handle, ARENA_HC_Q2, off_hc_down[idx], off_hc_up[idx],
            ARENA_FP16_NORM, off_hc_norm[idx],
            ARENA_STATE, st_off_hidden, st_off_x, st_off_sub, st_off_inj,
            ARENA_GDN_SCRATCH, ARENA_FP16_NORM, off_router[layer],
            rows, flags,
            reinterpret_cast<int *>(io_route.ptr), rlen, io_prob.ptr, rlen);
        if (rc) throw std::runtime_error("HmxDense hc_mix_state RPC rc=" + std::to_string(rc));
        pending_combine = false;
        state_hidden_dirty_in = false;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (do_router) {
            if (route_out) memcpy(route_out, io_route.ptr, size_t(rows) * TOP * sizeof(int));
            if (prob_out) memcpy(prob_out, io_prob.ptr, size_t(rows) * TOP * sizeof(float));
            ++st_router.calls;
        }
        ++st_hc.calls;
        st_hc.sec += std::chrono::duration<double>(Time::now() - t0).count();
    }

    bool use_narrow(int rows) const {
        return getenv("QSTREAM_HVX_NARROW") && rows >= 1 && rows <= 8;
    }

    void narrow_q4(int arena, int offset, int k, int n, const BatchRows &x) {
        const int rows = int(x.size()), blocks = k / 32;
        if (rows < 1 || rows > 8 || k < 32 || k > 8192 || k % 32)
            throw std::runtime_error("HVX narrow shape");
        // Each HMX-packed data vector supplies eight input positions per channel.
        // Preserve CPU Activation quantization, including ties-to-even rounding.
        static constexpr int order[32] = {
            0,4,1,5, 2,6,3,7, 8,12,9,13, 10,14,11,15,
            16,20,17,21, 18,22,19,23, 24,28,25,29, 26,30,27,31
        };
        for (int r = 0; r < rows; ++r) {
            if (int(x[r].size()) != k) throw std::runtime_error("HVX narrow input width");
            Activation a(x[r]);
            for (int b = 0; b < blocks; ++b) {
                const int pos = r * blocks + b;
                auto *dst = reinterpret_cast<int8_t *>(io_narrow.ptr + 32 * pos);
                for (int i = 0; i < 32; ++i) dst[i] = a.bytes[32 * b + order[i]];
                const int correction = 8 * (a.sums[2 * b] + a.sums[2 * b + 1]);
                memcpy(io_narrow.ptr + rows * k + 4 * pos, &correction, 4);
                io_narrow_scale.ptr[pos] = a.scales[b];
            }
        }
        const int rc = qstream_hvx_arena_q4(handle, arena, offset, k, n, rows,
            io_narrow.ptr, rows * k + rows * blocks * 4, io_narrow_scale.ptr, rows * blocks,
            io_out.ptr, rows * n);
        if (rc) throw std::runtime_error("HVX narrow RPC rc=" + std::to_string(rc));
    }

    void project_gdn_qkv_gate(int layer, const BatchRows &x, BatchRows &qkv, BatchRows &z,
                              std::function<void()> prepare = {}) {
        const int rows = int(x.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gdn_qkv bad rows");
        const auto t0 = Time::now();
        copy_in(x, io_in.ptr, 2048);
        auto rpc = [&] {
            if (use_narrow(rows)) {
                narrow_q4(ARENA_GDN_QKV, off_gdn_qkv[layer], 2048, 12288, x);
                return;
            }
            int rc = qstream_hmx_dense_gemm(handle, ARENA_GDN_QKV, off_gdn_qkv[layer], QTYPE_Q4_0,
                                            2048, 12288, rows, io_in.ptr, rows * 2048, io_out.ptr, rows * 12288);
            if (rc) throw std::runtime_error("HmxDense gdn_qkv RPC rc=" + std::to_string(rc));
        };
        auto alloc = [&] {
            qkv.assign(rows, Vec(8192));
            z.assign(rows, Vec(4096));
        };
        if (prepare && dispatch) {
            Time::time_point cb, ce, rb, re;
            dispatch->overlap([&] { rb = Time::now(); rpc(); re = Time::now(); },
                              [&] { cb = Time::now(); alloc(); prepare(); ce = Time::now(); });
            ++overlaps;
            local_sec += std::chrono::duration<double>(ce - cb).count();
            overlap_sec += std::max(0., std::chrono::duration<double>(std::min(re, ce) - std::max(rb, cb)).count());
        } else {
            rpc();
            alloc();
            if (prepare) prepare();
        }
#pragma omp parallel for schedule(static) if (rows >= 32)
        for (int r = 0; r < rows; ++r) {
            const float *src = io_out.ptr + size_t(r) * 12288;
            memcpy(qkv[r].data(), src, 8192 * sizeof(float));
            memcpy(z[r].data(), src + 8192, 4096 * sizeof(float));
        }
        ++st_gdn_qkv.calls;
        st_gdn_qkv.sec += std::chrono::duration<double>(Time::now() - t0).count();
    }

    BatchRows project_gdn_out(int layer, const BatchRows &x) {
        const int rows = int(x.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gdn_out bad rows");
        const auto t0 = Time::now();
        copy_in(x, io_in.ptr, 4096);
        int rc = 0;
        if (use_narrow(rows)) narrow_q4(ARENA_Q4_MISC, off_gdn_out[layer], 4096, 2048, x);
        else rc = qstream_hmx_dense_gemm(handle, ARENA_Q4_MISC, off_gdn_out[layer], QTYPE_Q4_0,
                                        4096, 2048, rows, io_in.ptr, rows * 4096, io_out.ptr, rows * 2048);
        if (rc) throw std::runtime_error("HmxDense gdn_out RPC rc=" + std::to_string(rc));
        auto res = copy_out(io_out.ptr, rows, 2048);
        ++st_gdn_out.calls;
        st_gdn_out.sec += std::chrono::duration<double>(Time::now() - t0).count();
        return res;
    }

    void split_gqa_qkv_out(int rows, BatchRows &q, BatchRows &k, BatchRows &v,
                           BatchRows &idx_q, BatchRows &idx_k, bool copy_idx_q, bool copy_idx_k) {
        q.assign(rows, Vec(8192));
        k.assign(rows, Vec(512));
        v.assign(rows, Vec(512));
        if (copy_idx_q) idx_q.assign(rows, Vec(512));
        if (copy_idx_k) idx_k.assign(rows, Vec(128));
#pragma omp parallel for schedule(static) if (rows >= 32)
        for (int r = 0; r < rows; ++r) {
            const float *src = io_out.ptr + size_t(r) * 9856;
            memcpy(q[r].data(), src, 8192 * sizeof(float));
            memcpy(k[r].data(), src + 8192, 512 * sizeof(float));
            memcpy(v[r].data(), src + 8704, 512 * sizeof(float));
            if (copy_idx_q) memcpy(idx_q[r].data(), src + 9216, 512 * sizeof(float));
            if (copy_idx_k) memcpy(idx_k[r].data(), src + 9728, 128 * sizeof(float));
        }
    }

    void project_gqa_qkv(int layer, const BatchRows &x, BatchRows &q, BatchRows &k, BatchRows &v,
                         BatchRows &idx_q, BatchRows &idx_k, bool copy_idx_q, bool copy_idx_k) {
        const int rows = int(x.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gqa_qkv bad rows");
        const auto t0 = Time::now();
        copy_in(x, io_in.ptr, 2048);
        int rc = 0;
        if (use_narrow(rows) && !gqa_index_f16) narrow_q4(ARENA_Q4_MISC, off_gqa_qkv[layer], 2048, 9856, x);
        else rc = qstream_hmx_dense_gemm(handle, ARENA_Q4_MISC, off_gqa_qkv[layer], gqa_index_f16 ? QTYPE_GQA_MIXED : QTYPE_Q4_0,
                                        2048, 9856, rows, io_in.ptr, rows * 2048, io_out.ptr, rows * 9856);
        if (rc) throw std::runtime_error("HmxDense gqa_qkv RPC rc=" + std::to_string(rc));
        split_gqa_qkv_out(rows, q, k, v, idx_q, idx_k, copy_idx_q, copy_idx_k);
        ++st_gqa_qkv.calls;
        st_gqa_qkv.sec += std::chrono::duration<double>(Time::now() - t0).count();
    }

    void project_gqa_qkv_state(int layer, int rows, BatchRows &q, BatchRows &k, BatchRows &v,
                               BatchRows &idx_q, BatchRows &idx_k, bool copy_idx_q, bool copy_idx_k) {
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gqa_qkv_state bad rows");
        const auto t0 = Time::now();
        int rc = qstream_hmx_dense_gemm_from_state(handle, ARENA_Q4_MISC, off_gqa_qkv[layer], gqa_index_f16 ? QTYPE_GQA_MIXED : QTYPE_Q4_0,
                                                   2048, 9856, rows, ARENA_STATE, st_off_x,
                                                   io_out.ptr, rows * 9856);
        if (rc) throw std::runtime_error("HmxDense gqa_qkv_state RPC rc=" + std::to_string(rc));
        split_gqa_qkv_out(rows, q, k, v, idx_q, idx_k, copy_idx_q, copy_idx_k);
        ++st_gqa_qkv.calls;
        st_gqa_qkv.sec += std::chrono::duration<double>(Time::now() - t0).count();
    }

    // Zero-copy raw QKV projection into io_out.ptr (stride 9856 floats/row):
    // [0..8191]=Q+gate, [8192..8703]=K, [8704..9215]=V, [9216..9727]=idx_q, [9728..9855]=idx_k.
    const float *project_gqa_qkv_state_raw(int layer, int rows) {
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gqa_qkv_state_raw bad rows");
        const auto t0 = Time::now();
        int rc = qstream_hmx_dense_gemm_from_state(handle, ARENA_Q4_MISC, off_gqa_qkv[layer],
                                                   gqa_index_f16 ? QTYPE_GQA_MIXED : QTYPE_Q4_0,
                                                   2048, 9856, rows, ARENA_STATE, st_off_x,
                                                   io_out.ptr, rows * 9856);
        if (rc) throw std::runtime_error("HmxDense gqa_qkv_state_raw RPC rc=" + std::to_string(rc));
        ++st_gqa_qkv.calls;
        st_gqa_qkv.sec += std::chrono::duration<double>(Time::now() - t0).count();
        return io_out.ptr;
    }

    float *gqa_queries_in_buf() { return io_in.ptr; }

    BatchRows project_gqa_out(int layer, const BatchRows &x) {
        const int rows = int(x.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gqa_out bad rows");
        const auto t0 = Time::now();
        copy_in(x, io_in.ptr, 4096);
        int rc = 0;
        if (use_narrow(rows)) narrow_q4(ARENA_Q4_MISC, off_gqa_out[layer], 4096, 2048, x);
        else rc = qstream_hmx_dense_gemm(handle, ARENA_Q4_MISC, off_gqa_out[layer], QTYPE_Q4_0,
                                        4096, 2048, rows, io_in.ptr, rows * 4096, io_out.ptr, rows * 2048);
        if (rc) throw std::runtime_error("HmxDense gqa_out RPC rc=" + std::to_string(rc));
        auto res = copy_out(io_out.ptr, rows, 2048);
        ++st_gqa_out.calls;
        st_gqa_out.sec += std::chrono::duration<double>(Time::now() - t0).count();
        return res;
    }

    BatchRows hc_mix(int layer, bool is_ffn, const BatchRows &hidden, BatchRows &inject) {
        const int rows = int(hidden.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense hc_mix bad rows");
        const int idx = 2 * layer + (is_ffn ? 1 : 0);
        const auto t0 = Time::now();
        copy_in(hidden, io_in.ptr, 8192);
        int rc = qstream_hmx_hc_mix(handle, ARENA_HC_Q2, off_hc_down[idx], off_hc_up[idx],
                                    ARENA_FP16_NORM, off_hc_norm[idx], rows,
                                    io_in.ptr, rows * 8192, io_out.ptr, rows * 2048, io_inj.ptr, rows * 4);
        if (rc) throw std::runtime_error("HmxDense hc_mix RPC rc=" + std::to_string(rc));
        inject = copy_out(io_inj.ptr, rows, 4);
        auto res = copy_out(io_out.ptr, rows, 2048);
        ++st_hc.calls;
        st_hc.sec += std::chrono::duration<double>(Time::now() - t0).count();
        return res;
    }

    BatchRows project_router(int layer, const BatchRows &x) {
        const int rows = int(x.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense router bad rows");
        const auto t0 = Time::now();
        copy_in(x, io_in.ptr, 2048);
        int rc = qstream_hmx_dense_gemm(handle, ARENA_FP16_NORM, off_router[layer], QTYPE_F16,
                                        2048, 256, rows, io_in.ptr, rows * 2048, io_out.ptr, rows * 256);
        if (rc) throw std::runtime_error("HmxDense router RPC rc=" + std::to_string(rc));
        auto res = copy_out(io_out.ptr, rows, 256);
        ++st_router.calls;
        st_router.sec += std::chrono::duration<double>(Time::now() - t0).count();
        return res;
    }

    void report(const char *phase) const {
        fprintf(stderr,
                "%s hmx_dense pack_s=%.4f gdn_qkv=%zu/%.4f gdn_out=%zu/%.4f gdn_pf=%zu/%.4f "
                "(qkv=%.3f conv=%.3f hvx=%.3f hmx=%.3f out=%.3f) gqa_qkv=%zu/%.4f "
                "gqa_out=%zu/%.4f gqa_pf=%zu/%.4f (inv=%.3f hvx=%.3f hmx=%.3f out=%.3f strips=%llu) "
                "hc=%zu/%.4f router=%zu/%.4f overlaps=%zu overlap_s=%.4f local_s=%.4f\n",
                phase, pack_sec, st_gdn_qkv.calls, st_gdn_qkv.sec, st_gdn_out.calls, st_gdn_out.sec,
                st_gdn_pf.calls, st_gdn_pf.sec,
                gdn_pf_us[0] / 1e6, gdn_pf_us[1] / 1e6, gdn_pf_us[2] / 1e6, gdn_pf_us[3] / 1e6, gdn_pf_us[4] / 1e6,
                st_gqa_qkv.calls, st_gqa_qkv.sec, st_gqa_out.calls, st_gqa_out.sec,
                st_gqa_pf.calls, st_gqa_pf.sec,
                gqa_pf_us[0] / 1e6, gqa_pf_us[1] / 1e6, gqa_pf_us[2] / 1e6, gqa_pf_us[3] / 1e6, gqa_pf_us[5],
                st_hc.calls, st_hc.sec, st_router.calls, st_router.sec,
                overlaps, overlap_sec, local_sec);
        if (gdn_dec_calls > 0) {
            fprintf(stderr,
                    "%s gdn_decode calls=%zu/%.4f commits=%zu/%.4f us=(qkv=%llu conv=%llu recur=%llu out=%llu total=%llu)\n",
                    phase, gdn_dec_calls, gdn_dec_sec, gdn_dec_commits, gdn_dec_commit_sec,
                    gdn_dec_us[0], gdn_dec_us[1], gdn_dec_us[2], gdn_dec_us[3], gdn_dec_us[4]);
        }
#if QSTREAM_PROFILE_STAGES
        fprintf(stderr, "%s gdn_wall_us", phase);
        const char *gn[] = {"init", "p1a", "p1b+hmx", "p2+hmx", "p3a+hmx", "p3b+hmx", "p4+hmx", "p5+hmx", "p6", "store"};
        for (int i = 6; i < GDN_STAT_COUNT; ++i)
            fprintf(stderr, " %s=%llu", gn[i - 6], gdn_pf_us[i]);
        fprintf(stderr, "\n%s gqa_wall_us", phase);
        const char *qn[] = {"qkv", "prep", "score", "tables", "flush", "fa_out", "misc"};
        for (int i = 6; i < GQA_STAT_COUNT; ++i)
            fprintf(stderr, " %s=%llu", qn[i - 6], gqa_pf_us[i]);
        fprintf(stderr, "\n");
#endif
    }

    void prepare_gqa_qsa_tables(int rows, int start_pos, const std::vector<qsa::Selection> &qsa_sels,
                                std::vector<int> &blk_off, std::vector<int> &blk_len,
                                size_t &pos_bytes, size_t &mask_bytes) {
        // Retain the per-query QSA mask. Smaller query groups reduce the union
        // of unrelated selected blocks without dropping any selected token.
        const int query_rows = getenv("QSTREAM_GQA_QUERY_ROWS")
            ? std::stoi(getenv("QSTREAM_GQA_QUERY_ROWS")) : 64;
        if (query_rows != 16 && query_rows != 32 && query_rows != 64)
            throw std::runtime_error("GQA query rows must be 16, 32 or 64");
        const int n_q_blks = (rows + query_rows - 1) / query_rows;
        blk_off.assign(n_q_blks, -1);
        blk_len.assign(n_q_blks, 0);
        if (qsa_blk_mask.size() < 32768) qsa_blk_mask.assign(32768, 0);

        // Remember tail block masks too: original loop left qsa_blk_mask[b] populated for ALL blocks
        // (including tail blocks >= min_tail_blk) before clearing at the end of qb.
        std::vector<std::vector<int>> qb_blists(n_q_blks);
        std::vector<std::vector<uint64_t>> qb_bmasks(n_q_blks);
        std::vector<int> qb_sparse(n_q_blks, 0), qb_min_tail(n_q_blks, 0);
        size_t tok_pos_total = 0;

        for (int qb = 0; qb < n_q_blks; ++qb) {
            const int q0 = qb * query_rows;
            const int nq = std::min(query_rows, rows - q0);
            bool all_dense = qsa_sels.empty();
            if (!all_dense) {
                all_dense = true;
                for (int r = 0; r < nq; ++r)
                    if (!qsa_sels[q0 + r].dense) { all_dense = false; break; }
            }
            if (all_dense) {
                blk_off[qb] = -1;
                blk_len[qb] = start_pos + q0 + nq;
                continue;
            }
            blk_off[qb] = int(tok_pos_total);
            qsa_blk_list.clear();
            int min_tail_blk = (start_pos + q0) / qsa::ratio;
            int min_tail_start = start_pos + q0;
            for (int r = 0; r < nq; ++r) {
                const uint64_t bit = 1ULL << r;
                const auto &sel = qsa_sels[q0 + r];
                if (sel.dense) {
                    const int pos_r = start_pos + q0 + r;
                    const int nb = (pos_r + 1) / qsa::ratio;
                    for (int b = 0; b < nb; ++b) {
                        if (!qsa_blk_mask[b]) qsa_blk_list.push_back(b);
                        qsa_blk_mask[b] |= bit;
                    }
                    min_tail_blk = std::min(min_tail_blk, nb);
                    min_tail_start = std::min(min_tail_start, nb * qsa::ratio);
                } else {
                    for (int i = 0; i < sel.n_blocks; ++i) {
                        const int b = sel.blocks[i];
                        if (!qsa_blk_mask[b]) qsa_blk_list.push_back(b);
                        qsa_blk_mask[b] |= bit;
                    }
                    min_tail_blk = std::min(min_tail_blk, sel.tail_start / qsa::ratio);
                    min_tail_start = std::min(min_tail_start, sel.tail_start);
                }
            }
            std::sort(qsa_blk_list.begin(), qsa_blk_list.end());
            int cur_blk = 0;
            while (cur_blk < int(qsa_blk_list.size()) && qsa_blk_list[cur_blk] < min_tail_blk) ++cur_blk;
            const int sparse_cnt = cur_blk;
            const int max_pos = start_pos + q0 + nq;
            const int blen = sparse_cnt * qsa::ratio + (max_pos - min_tail_start);
            const int blen_pad = std::max(256, (blen + 255) & ~255);
            blk_len[qb] = blen;
            tok_pos_total += size_t(blen_pad);

            qb_blists[qb] = qsa_blk_list;
            qb_bmasks[qb].resize(qsa_blk_list.size());
            for (size_t i = 0; i < qsa_blk_list.size(); ++i) {
                const int b = qsa_blk_list[i];
                qb_bmasks[qb][i] = qsa_blk_mask[b];
                qsa_blk_mask[b] = 0;
            }
            qb_sparse[qb] = sparse_cnt;
            qb_min_tail[qb] = min_tail_start;
        }

        const size_t total_pos = tok_pos_total;
        pos_bytes = total_pos * sizeof(uint16_t);
        mask_bytes = std::max<size_t>(256, total_pos * 8);
        if (!io_gqa_pos || io_gqa_pos->bytes < std::max<size_t>(pos_bytes, 2))
            io_gqa_pos = std::make_unique<StaticByteIO>(std::max<size_t>(pos_bytes, 512 * 1024));
        if (!io_gqa_mask || io_gqa_mask->bytes < mask_bytes)
            io_gqa_mask = std::make_unique<StaticByteIO>(std::max<size_t>(mask_bytes, 3584 * 1024));
        if (total_pos == 0) {
            reinterpret_cast<uint16_t *>(io_gqa_pos->ptr)[0] = 0;
            memset(io_gqa_mask->ptr, 0, 256);
            pos_bytes = sizeof(uint16_t);
            mask_bytes = 256;
            return;
        }
        uint16_t *dst_pos = reinterpret_cast<uint16_t *>(io_gqa_pos->ptr);
        uint8_t *dst_mask = io_gqa_mask->ptr;
#pragma omp parallel for schedule(dynamic, 1) if (n_q_blks >= 4)
        for (int qb = 0; qb < n_q_blks; ++qb) {
            if (blk_off[qb] < 0) continue;
            const int pos_off = blk_off[qb];
            const int blen = blk_len[qb];
            const int blen_pad = std::max(256, (blen + 255) & ~255);
            const auto &blist = qb_blists[qb];
            const auto &bmasks = qb_bmasks[qb];
            const int sparse_cnt = qb_sparse[qb];
            const int min_tail_start = qb_min_tail[qb];
            const int q0 = qb * query_rows;
            const int nq = std::min(query_rows, rows - q0);
            const int max_pos = start_pos + q0 + nq;
            std::array<int, 64> q_end{}, q_tail_start{};
            for (int r = 0; r < nq; ++r) {
                q_end[r] = start_pos + q0 + r + 1;
                q_tail_start[r] = qsa_sels[q0 + r].dense ? q_end[r] : qsa_sels[q0 + r].tail_start;
            }
            uint16_t *p_out = dst_pos + pos_off;
            uint8_t *m_base = dst_mask + size_t(pos_off) * 8;
            int idx = 0;
            for (int bi = 0; bi < sparse_cnt; ++bi) {
                const int b = blist[bi];
                const uint64_t mask_b = bmasks[bi];
                const uint16_t base_t = uint16_t(b * qsa::ratio);
                p_out[idx + 0] = base_t + 0;
                p_out[idx + 1] = base_t + 1;
                p_out[idx + 2] = base_t + 2;
                p_out[idx + 3] = base_t + 3;
                for (int g = 0; g < 8; ++g) {
                    const uint8_t mb = uint8_t(mask_b >> (8 * g));
                    uint8_t *mp = m_base + size_t(g) * blen_pad + idx;
                    mp[0] = mb; mp[1] = mb; mp[2] = mb; mp[3] = mb;
                }
                idx += 4;
            }
            for (int t = min_tail_start; t < max_pos; ++t) {
                const int b = t / qsa::ratio;
                uint64_t mask_t = 0;
                auto it = std::lower_bound(blist.begin() + sparse_cnt, blist.end(), b);
                if (it != blist.end() && *it == b) mask_t = bmasks[size_t(it - blist.begin())];
                for (int r = 0; r < nq; ++r) {
                    const uint64_t bit = 1ULL << r;
                    if (t >= q_end[r]) mask_t &= ~bit;
                    else if (qsa_sels[q0 + r].dense || t >= q_tail_start[r]) mask_t |= bit;
                }
                p_out[idx] = uint16_t(t);
                for (int g = 0; g < 8; ++g)
                    m_base[size_t(g) * blen_pad + idx] = uint8_t(mask_t >> (8 * g));
                ++idx;
            }
            if (idx < blen_pad) {
                memset(p_out + idx, 0, size_t(blen_pad - idx) * sizeof(uint16_t));
                for (int g = 0; g < 8; ++g)
                    memset(m_base + size_t(g) * blen_pad + idx, 0, size_t(blen_pad - idx));
            }
        }
    }

    BatchRows gqa_prefill(int layer, int start_pos, const BatchRows &queries,
                          const std::vector<qsa::Selection> &qsa_sels, int dirty_start, int dirty_count) {
        const int rows = int(queries.size());
        const int gidx = layer / 4;
        if (rows < 1 || rows > max_batch || !gqa_slabs[gidx].ptr)
            throw std::runtime_error("HmxDense gqa_prefill invalid call");
        const auto t0 = Time::now();
        std::vector<int> blk_off, blk_len;
        size_t pos_bytes = 0, mask_bytes = 0;
        prepare_gqa_qsa_tables(rows, start_pos, qsa_sels, blk_off, blk_len, pos_bytes, mask_bytes);
        copy_in(queries, io_in.ptr, 8192);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, GQA_STAT_COUNT> stats{};
        int rc = qstream_gqa_prefill(
            handle, gidx, int(gqa_slabs[gidx].cap), dirty_start, dirty_count,
            ARENA_Q4_MISC, off_gqa_out[layer], ARENA_GDN_SCRATCH,
            rows, start_pos,
            io_in.ptr, rows * 8192,
            blk_off.data(), int(blk_off.size()),
            blk_len.data(), int(blk_len.size()),
            io_gqa_pos->ptr, int(pos_bytes),
            io_gqa_mask->ptr, int(mask_bytes),
            io_out.ptr, rows * 2048,
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gqa_prefill RPC rc=" + std::to_string(rc));
        auto res = copy_out(io_out.ptr, rows, 2048);
        ++st_gqa_pf.calls;
        st_gqa_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GQA_STAT_COUNT; ++i) gqa_pf_us[i] += (unsigned long long)stats[i];
        return res;
    }

    void gqa_prefill_state_inbuf(int layer, int start_pos, int rows,
                                 const std::vector<qsa::Selection> &qsa_sels, int dirty_start, int dirty_count) {
        const int gidx = layer / 4;
        if (rows < 1 || rows > max_batch || !gqa_slabs[gidx].ptr)
            throw std::runtime_error("HmxDense gqa_prefill_state_inbuf invalid call");
        const auto t0 = Time::now();
        std::vector<int> blk_off, blk_len;
        size_t pos_bytes = 0, mask_bytes = 0;
        prepare_gqa_qsa_tables(rows, start_pos, qsa_sels, blk_off, blk_len, pos_bytes, mask_bytes);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, GQA_STAT_COUNT> stats{};
        int rc = qstream_gqa_prefill_state(
            handle, gidx, int(gqa_slabs[gidx].cap), dirty_start, dirty_count,
            ARENA_Q4_MISC, off_gqa_out[layer], ARENA_GDN_SCRATCH,
            ARENA_STATE, st_off_sub,
            rows, start_pos,
            io_in.ptr, rows * 8192,
            blk_off.data(), int(blk_off.size()),
            blk_len.data(), int(blk_len.size()),
            io_gqa_pos->ptr, int(pos_bytes),
            io_gqa_mask->ptr, int(mask_bytes),
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gqa_prefill_state RPC rc=" + std::to_string(rc));
        ++st_gqa_pf.calls;
        st_gqa_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GQA_STAT_COUNT; ++i) gqa_pf_us[i] += (unsigned long long)stats[i];
    }

    void gqa_prefill_state(int layer, int start_pos, const BatchRows &queries,
                           const std::vector<qsa::Selection> &qsa_sels, int dirty_start, int dirty_count) {
        const int rows = int(queries.size());
        const int gidx = layer / 4;
        if (rows < 1 || rows > max_batch || !gqa_slabs[gidx].ptr)
            throw std::runtime_error("HmxDense gqa_prefill_state invalid call");
        const auto t0 = Time::now();
        std::vector<int> blk_off, blk_len;
        size_t pos_bytes = 0, mask_bytes = 0;
        prepare_gqa_qsa_tables(rows, start_pos, qsa_sels, blk_off, blk_len, pos_bytes, mask_bytes);
        copy_in(queries, io_in.ptr, 8192);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, GQA_STAT_COUNT> stats{};
        int rc = qstream_gqa_prefill_state(
            handle, gidx, int(gqa_slabs[gidx].cap), dirty_start, dirty_count,
            ARENA_Q4_MISC, off_gqa_out[layer], ARENA_GDN_SCRATCH,
            ARENA_STATE, st_off_sub,
            rows, start_pos,
            io_in.ptr, rows * 8192,
            blk_off.data(), int(blk_off.size()),
            blk_len.data(), int(blk_len.size()),
            io_gqa_pos->ptr, int(pos_bytes),
            io_gqa_mask->ptr, int(mask_bytes),
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gqa_prefill_state RPC rc=" + std::to_string(rc));
        ++st_gqa_pf.calls;
        st_gqa_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GQA_STAT_COUNT; ++i) gqa_pf_us[i] += (unsigned long long)stats[i];
    }

    BatchRows gdn_prefill(int layer, int start_pos, const BatchRows &x, Vec &conv_state, Vec &delta_state) {
        const int rows = int(x.size());
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gdn_prefill bad rows");
        const auto t0 = Time::now();
        conv_state.resize(3 * 8192);
        delta_state.resize(32 * 128 * 128);
        copy_in(x, io_in.ptr, 2048);
        memcpy(io_gdn_conv.ptr, conv_state.data(), conv_state.size() * sizeof(float));
        memcpy(io_gdn_delta.ptr, delta_state.data(), delta_state.size() * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, GDN_STAT_COUNT> stats{};
        int rc = qstream_gdn_prefill(
            handle,
            ARENA_GDN_QKV, off_gdn_qkv[layer],
            ARENA_Q4_MISC, off_gdn_out[layer],
            ARENA_FP16_NORM, off_gdn_conv[layer], off_gdn_a[layer], off_gdn_bias[layer], off_gdn_norm[layer],
            ARENA_GDN_SCRATCH,
            rows, start_pos,
            io_in.ptr, rows * 2048,
            io_gdn_conv.ptr, int(conv_state.size()),
            io_gdn_delta.ptr, int(delta_state.size()),
            io_out.ptr, rows * 2048,
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gdn_prefill RPC rc=" + std::to_string(rc));
        memcpy(conv_state.data(), io_gdn_conv.ptr, conv_state.size() * sizeof(float));
        memcpy(delta_state.data(), io_gdn_delta.ptr, delta_state.size() * sizeof(float));
        auto res = copy_out(io_out.ptr, rows, 2048);
        ++st_gdn_pf.calls;
        st_gdn_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GDN_STAT_COUNT; ++i) gdn_pf_us[i] += (unsigned long long)stats[i];
        return res;
    }

    void ensure_qsa_slab(int layer, size_t need_cap_blks) {
        const int gidx = layer / 4;
        if (layer % 4 != 3 || gidx < 0 || gidx >= 10) throw std::runtime_error("bad QSA layer");
        need_cap_blks = (need_cap_blks + 31) & ~size_t(31);
        GqaQsaSlab &cur = qsa_slabs[gidx];
        if (cur.ptr && cur.cap_blks >= need_cap_blks) return;
        std::vector<uint8_t> old_k_data;
        std::vector<float> old_k_scale;
        std::vector<float> old_ring;
        const size_t old_cap = cur.cap_blks;
        if (cur.ptr && old_cap > 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            old_k_data.assign(cur.ptr, cur.ptr + old_cap * 128);
            const float *ks = reinterpret_cast<const float *>(cur.ptr + old_cap * 128);
            old_k_scale.assign(ks, ks + old_cap);
            const float *ring = ks + old_cap;
            old_ring.assign(ring, ring + 16 * 128);
        }
        cur.release(handle);
        const size_t raw_bytes = need_cap_blks * 132 + 16 * 128 * sizeof(float) + 128;
        const size_t aligned = (raw_bytes + 4095) & ~size_t(4095);
        auto *new_ptr = static_cast<uint8_t *>(
            rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, aligned));
        if (!new_ptr) throw std::bad_alloc();
        memset(new_ptr, 0, aligned);
        if (!old_k_data.empty()) {
            memcpy(new_ptr, old_k_data.data(), old_k_data.size());
            float *ks = reinterpret_cast<float *>(new_ptr + need_cap_blks * 128);
            memcpy(ks, old_k_scale.data(), old_k_scale.size() * sizeof(float));
            float *ring = ks + need_cap_blks;
            memcpy(ring, old_ring.data(), old_ring.size() * sizeof(float));
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        const int new_fd = rpcmem_to_fd(new_ptr);
        if (new_fd < 0) {
            rpcmem_free(new_ptr);
            throw std::runtime_error("HmxDense QSA slab invalid fd");
        }
        if (fastrpc_mmap(3, new_fd, new_ptr, 0, aligned, FASTRPC_MAP_FD)) {
            rpcmem_free(new_ptr);
            throw std::runtime_error("fastrpc_mmap QSA slab failed");
        }
        if (qstream_gqa_qsa_map(handle, gidx, new_fd, int(aligned))) {
            fastrpc_munmap(3, new_fd, new_ptr, aligned);
            rpcmem_free(new_ptr);
            throw std::runtime_error("qstream_gqa_qsa_map failed");
        }
        cur.ptr = new_ptr;
        cur.bytes = aligned;
        cur.cap_blks = need_cap_blks;
        cur.fd = new_fd;
        cur.slot = gidx;
        cur.dsp_mapped = true;
    }

    void gqa_full_prefill_state(int layer, int start_pos, int rows, const float *rope_cs) {
        const int gidx = layer / 4;
        if (rows < 1 || rows > max_batch || !gqa_slabs[gidx].ptr || !qsa_slabs[gidx].ptr)
            throw std::runtime_error("HmxDense gqa_full_prefill_state invalid call");
        const auto t0 = Time::now();
        memcpy(io_in.ptr, rope_cs, size_t(rows) * 64 * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, GQA_STAT_COUNT> stats{};
        int rc = qstream_gqa_full_prefill_state(
            handle,
            ARENA_Q4_MISC, off_gqa_qkv[layer], gqa_index_f16 ? QTYPE_GQA_MIXED : QTYPE_Q4_0,
            ARENA_Q4_MISC, off_gqa_out[layer],
            ARENA_FP16_NORM, off_gqa_q_norm[layer], off_gqa_k_norm[layer],
            off_gqa_idx_q_norm[layer], off_gqa_idx_k_norm[layer],
            ARENA_GDN_SCRATCH,
            ARENA_STATE, st_off_x, st_off_sub,
            gidx, int(gqa_slabs[gidx].cap), int(qsa_slabs[gidx].cap_blks),
            rows, start_pos,
            io_in.ptr, rows * 64,
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gqa_full_prefill_state RPC rc=" + std::to_string(rc));
        qsa_dsp_dirty = true;
        ++st_gqa_pf.calls;
        st_gqa_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GQA_STAT_COUNT; ++i) gqa_pf_us[i] += (unsigned long long)stats[i];
    }

    void sync_qsa_slabs_to_host(int total_tokens, std::function<void(int, qsa::Cache &)> sync_fn) {
        if (!qsa_dsp_dirty) return;
        std::atomic_thread_fence(std::memory_order_acquire);
        const int n_blks = total_tokens / qsa::ratio;
        for (int gidx = 0; gidx < 10; ++gidx) {
            const int layer = gidx * 4 + 3;
            auto &sl = qsa_slabs[gidx];
            if (!sl.ptr) continue;
            qsa::Cache tmp;
            tmp.blk_k.resize(n_blks);
            const int8_t *kd = reinterpret_cast<const int8_t *>(sl.ptr);
            const float *ks = reinterpret_cast<const float *>(sl.ptr + sl.cap_blks * 128);
            const float *ring = ks + sl.cap_blks;
            for (int b = 0; b < n_blks; ++b) {
                memcpy(tmp.blk_k[b].data, kd + size_t(b) * 128, 128);
                tmp.blk_k[b].scale = ks[b];
            }
            for (int i = 0; i < 16; ++i)
                memcpy(tmp.raw_ring[i].data(), ring + size_t(i) * 128, 128 * sizeof(float));
            tmp.n_tokens = size_t(total_tokens);
            sync_fn(layer, tmp);
        }
        qsa_dsp_dirty = false;
    }

    void gdn_prefill_state_resident(int layer, int start_pos, int rows) {
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gdn_prefill_state_resident bad rows");
        const auto t0 = Time::now();
        std::array<int64, GDN_STAT_COUNT> stats{};
        int rc = qstream_gdn_prefill_state_res(
            handle,
            ARENA_GDN_QKV, off_gdn_qkv[layer],
            ARENA_Q4_MISC, off_gdn_out[layer],
            ARENA_FP16_NORM, off_gdn_conv[layer], off_gdn_a[layer], off_gdn_bias[layer], off_gdn_norm[layer],
            ARENA_GDN_SCRATCH,
            ARENA_STATE, st_off_x, st_off_sub,
            ARENA_GDN_STATE, off_gdn_conv_st[layer], off_gdn_delta_st[layer],
            rows, start_pos,
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gdn_prefill_state_res RPC rc=" + std::to_string(rc));
        gdn_state_resident = true;
        ++st_gdn_pf.calls;
        st_gdn_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GDN_STAT_COUNT; ++i) gdn_pf_us[i] += (unsigned long long)stats[i];
    }

    void sync_gdn_states_to_host(std::function<void(int, const float *, const float *)> copy_layer) {
        if (!gdn_state_resident) return;
        int rc = qstream_gdn_state_sync(handle, ARENA_GDN_STATE, int(arenas[ARENA_GDN_STATE].bytes), 1);
        if (rc) throw std::runtime_error("HmxDense gdn_state_sync RPC rc=" + std::to_string(rc));
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int l = 0; l < 40; ++l) {
            if (l % 4 != 3) {
                const float *c = reinterpret_cast<const float *>(arenas[ARENA_GDN_STATE].ptr + off_gdn_conv_st[l]);
                const float *d = reinterpret_cast<const float *>(arenas[ARENA_GDN_STATE].ptr + off_gdn_delta_st[l]);
                copy_layer(l, c, d);
            }
        }
        gdn_state_resident = false;
    }

    void gdn_prefill_state(int layer, int start_pos, int rows, Vec &conv_state, Vec &delta_state) {
        if (rows < 1 || rows > max_batch) throw std::runtime_error("HmxDense gdn_prefill_state bad rows");
        const auto t0 = Time::now();
        conv_state.resize(3 * 8192);
        delta_state.resize(32 * 128 * 128);
        memcpy(io_gdn_conv.ptr, conv_state.data(), conv_state.size() * sizeof(float));
        // Parallel copy of 2 MiB delta_state (450 calls * 2 directions = 1.8 GB total)
#pragma omp parallel for schedule(static)
        for (int h = 0; h < 32; ++h)
            memcpy(io_gdn_delta.ptr + size_t(h) * 16384, delta_state.data() + size_t(h) * 16384, 16384 * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::array<int64, GDN_STAT_COUNT> stats{};
        int rc = qstream_gdn_prefill_state(
            handle,
            ARENA_GDN_QKV, off_gdn_qkv[layer],
            ARENA_Q4_MISC, off_gdn_out[layer],
            ARENA_FP16_NORM, off_gdn_conv[layer], off_gdn_a[layer], off_gdn_bias[layer], off_gdn_norm[layer],
            ARENA_GDN_SCRATCH,
            ARENA_STATE, st_off_x, st_off_sub,
            rows, start_pos,
            io_gdn_conv.ptr, int(conv_state.size()),
            io_gdn_delta.ptr, int(delta_state.size()),
            stats.data(), int(stats.size()));
        if (rc) throw std::runtime_error("HmxDense gdn_prefill_state RPC rc=" + std::to_string(rc));
        memcpy(conv_state.data(), io_gdn_conv.ptr, conv_state.size() * sizeof(float));
#pragma omp parallel for schedule(static)
        for (int h = 0; h < 32; ++h)
            memcpy(delta_state.data() + size_t(h) * 16384, io_gdn_delta.ptr + size_t(h) * 16384, 16384 * sizeof(float));
        ++st_gdn_pf.calls;
        st_gdn_pf.sec += std::chrono::duration<double>(Time::now() - t0).count();
        for (int i = 0; i < GDN_STAT_COUNT; ++i) gdn_pf_us[i] += (unsigned long long)stats[i];
    }
};
