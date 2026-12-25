#pragma once
#include "batch.hpp"
#include "dflash-layout.h"
#include "qstream.h"
#include "rpcmem.h"
#include <array>
#include <arm_neon.h>
#include <atomic>
#include <memory>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Five-layer DFlash2 decoder with sliding-window attention (SWA = 2048).
// Only accepted target features enter the prefix.
class Draft {
  public:
    static constexpr int SWA = 2048;

  private:
    using Rows = std::vector<Vec>;
    using Name = std::string;
    struct KV {
        Vec k, v;
    };
    struct RingKV {
        Vec k, v;
        int head = 0, count = 0;
        long start_pos = 0;
        void ensure() {
            if (k.empty()) {
                k.resize(size_t(SWA) * 256);
                v.resize(size_t(SWA) * 256);
            }
        }
        void append(const float *kr, const float *vr, long pos) {
            ensure();
            int slot;
            if (count < SWA) {
                slot = (head + count) % SWA;
                if (count == 0) start_pos = pos;
                ++count;
            } else {
                slot = head;
                head = (head + 1) % SWA;
                ++start_pos;
            }
            std::copy_n(kr, 256, k.data() + size_t(slot) * 256);
            std::copy_n(vr, 256, v.data() + size_t(slot) * 256);
        }
        const float *k_at(int i) const { return k.data() + size_t((head + i) % SWA) * 256; }
        const float *v_at(int i) const { return v.data() + size_t((head + i) % SWA) * 256; }
    };
    std::array<RingKV, 5> prefix;
    std::map<Name, Tensor> weights;
    size_t bytes = 0;
    const uint8_t *mapping = nullptr;
    int length = 0;
    const Tensor &embed, &head;
    FourRowQ4 *batch_head = nullptr;
    // Compact drafts own a different output matrix from the target model.
    // Its packed cache must never alias the target vocabulary cache.
    FourRowQ4 compact_batch_head;
    std::vector<int32_t> shortlist;
    const bool batch_attn = getenv("QSTREAM_BATCH_DRAFT_ATTN") != nullptr;
    const bool pack_draft = getenv("QSTREAM_PACK_DRAFT") != nullptr;
    const bool profile = getenv("QSTREAM_TIMING") != nullptr;
    const bool record_path = profile || getenv("QSTREAM_TRACE_DRAFT") != nullptr;
    DenseQ4Cache packed;
    // Phase 8B: Optional Whole-Graph DSP DFlash2 backend (opt-in via QSTREAM_DFLASH_HTP=1).
    struct DspState {
        remote_handle64 handle = 0;
        uint8_t *ro_ptr = nullptr, *rw_ptr = nullptr, *head_ptr = nullptr;
        size_t ro_bytes = 0, rw_bytes = 0, head_bytes = 0;
        int ro_fd = -1, rw_fd = -1, head_fd = -1;
        bool ro_mapped = false, rw_mapped = false, head_mapped = false;
        int head_vocab = 0;
        // Static FastRPC IO buffers for zero-copy commit / propose / head
        float *io_feat = nullptr, *io_rope = nullptr, *io_hin = nullptr, *io_hout = nullptr;
        size_t feat_bytes = 0, rope_bytes = 0, hin_bytes = 0, hout_bytes = 0;
        int feat_fd = -1, rope_fd = -1, hin_fd = -1, hout_fd = -1;
        int ring_head = 0, ring_count = 0;
        long ring_start_pos = 0;
        std::array<unsigned long long, 6> dsp_us{};
        size_t propose_calls = 0, commit_calls = 0, head_calls = 0;
        double pack_s = 0, head_pack_s = 0;

        static void pack_q4_paired(const Tensor &w, uint8_t *dst) {
            if (w.kind != 2 || w.rows % 32 || w.cols % 64)
                throw std::runtime_error("DFlash2 DSP Q4 shape mismatch");
            const int n_tiles = w.rows / 32;
            const int k_pairs = w.cols / 64;
#pragma omp parallel for schedule(static) if (n_tiles >= 4)
            for (int tile = 0; tile < n_tiles; ++tile) {
                for (int p = 0; p < k_pairs; ++p) {
                    uint8_t *out = dst + (size_t(tile) * k_pairs + p) * DF_Q4_TILE_BYTES;
                    auto *scales = reinterpret_cast<uint16_t *>(out);
                    for (int c = 0; c < 32; ++c) {
                        const int r = tile * 32 + c;
                        const uint8_t *b0 = w.data + size_t(r) * w.stride() + size_t(2 * p) * 18;
                        const uint8_t *b1 = b0 + 18;
                        memcpy(scales + 2 * c,     b0, 2);
                        memcpy(scales + 2 * c + 1, b1, 2);
                        for (int l = 0; l < 4; ++l) {
                            memcpy(out + 128 * (1 + l) + 4 * c, b0 + 2 + 4 * l, 4);
                            memcpy(out + 128 * (5 + l) + 4 * c, b1 + 2 + 4 * l, 4);
                        }
                    }
                }
            }
        }
        static void pack_q4_interleaved(const Tensor &wg, const Tensor &wu, uint8_t *dst) {
            if (wg.kind != 2 || wu.kind != 2 || wg.rows != wu.rows || wg.cols != wu.cols ||
                wg.rows % 32 || wg.cols % 64)
                throw std::runtime_error("DFlash2 DSP Q4 interleaved shape mismatch");
            const int n_tiles = wg.rows / 32;
            const int k_pairs = wg.cols / 64;
            const size_t tile_bytes = size_t(k_pairs) * DF_Q4_TILE_BYTES;
#pragma omp parallel for schedule(static) if (n_tiles >= 4)
            for (int tile = 0; tile < n_tiles; ++tile) {
                const Tensor *ws[2] = {&wg, &wu};
                for (int which = 0; which < 2; ++which) {
                    const Tensor &w = *ws[which];
                    uint8_t *tbase = dst + size_t(2 * tile + which) * tile_bytes;
                    for (int p = 0; p < k_pairs; ++p) {
                        uint8_t *out = tbase + size_t(p) * DF_Q4_TILE_BYTES;
                        auto *scales = reinterpret_cast<uint16_t *>(out);
                        for (int c = 0; c < 32; ++c) {
                            const int r = tile * 32 + c;
                            const uint8_t *b0 = w.data + size_t(r) * w.stride() + size_t(2 * p) * 18;
                            const uint8_t *b1 = b0 + 18;
                            memcpy(scales + 2 * c,     b0, 2);
                            memcpy(scales + 2 * c + 1, b1, 2);
                            for (int l = 0; l < 4; ++l) {
                                memcpy(out + 128 * (1 + l) + 4 * c, b0 + 2 + 4 * l, 4);
                                memcpy(out + 128 * (5 + l) + 4 * c, b1 + 2 + 4 * l, 4);
                            }
                        }
                    }
                }
            }
        }
        static float *alloc_static_f(size_t elems, size_t &out_bytes, int &out_fd) {
            out_bytes = (elems * sizeof(float) + 4095) & ~size_t(4095);
            auto *p = static_cast<float *>(rpcmem_alloc_def(out_bytes));
            if (!p) throw std::bad_alloc();
            out_fd = rpcmem_to_fd(p);
            if (out_fd < 0 || fastrpc_mmap(3, out_fd, p, 0, out_bytes, FASTRPC_MAP_STATIC)) {
                rpcmem_free(p);
                throw std::runtime_error("DFlash2 DSP static IO map failed");
            }
            return p;
        }
        static void free_static_f(float *&p, size_t bytes, int fd) {
            if (p) {
                fastrpc_munmap(3, fd, p, bytes);
                rpcmem_free(p);
                p = nullptr;
            }
        }
        void init(remote_handle64 h, const std::map<Name, Tensor> &w) {
            handle = h;
            const auto t0 = Clock::now();
            ro_bytes = DF_RO_ARENA_BYTES;
            rw_bytes = DF_RW_ARENA_BYTES;
            ro_ptr = static_cast<uint8_t *>(rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, ro_bytes));
            rw_ptr = static_cast<uint8_t *>(rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, rw_bytes));
            if (!ro_ptr || !rw_ptr) throw std::bad_alloc();
            ro_fd = rpcmem_to_fd(ro_ptr);
            rw_fd = rpcmem_to_fd(rw_ptr);
            if (ro_fd < 0 || rw_fd < 0) throw std::runtime_error("DFlash2 DSP arena invalid fd");
            memset(rw_ptr, 0, rw_bytes);

            pack_q4_paired(w.at("fc.weight"), ro_ptr + DF_OFF_FC);
            for (int l = 0; l < DF_LAYERS; ++l) {
                const Name p = "blk." + std::to_string(l) + ".";
                pack_q4_paired(w.at(p + "attn_conv_proj.weight"), ro_ptr + DF_OFF_ATTN_CONV(l));
                pack_q4_paired(w.at(p + "attn_q.weight"), ro_ptr + DF_OFF_ATTN_QKV(l));
                pack_q4_paired(w.at(p + "attn_k.weight"), ro_ptr + DF_OFF_ATTN_KV(l));
                pack_q4_paired(w.at(p + "attn_v.weight"), ro_ptr + DF_OFF_ATTN_KV(l) + DF_Q4_BYTES(DF_HIDDEN, DF_KV_DIM));
                pack_q4_paired(w.at(p + "attn_output.weight"), ro_ptr + DF_OFF_ATTN_OUT(l));
                pack_q4_paired(w.at(p + "ffn_conv_proj.weight"), ro_ptr + DF_OFF_FFN_CONV(l));
                pack_q4_interleaved(w.at(p + "ffn_gate.weight"), w.at(p + "ffn_up.weight"), ro_ptr + DF_OFF_FFN_GATE_UP(l));
                pack_q4_paired(w.at(p + "ffn_down.weight"), ro_ptr + DF_OFF_FFN_DOWN(l));
                memcpy(ro_ptr + DF_OFF_ATTN_NORM(l),  w.at(p + "attn_norm.weight").data,   8192);
                memcpy(ro_ptr + DF_OFF_ATTN_QNORM(l), w.at(p + "attn_q_norm.weight").data, 512);
                memcpy(ro_ptr + DF_OFF_ATTN_KNORM(l), w.at(p + "attn_k_norm.weight").data, 512);
                memcpy(ro_ptr + DF_OFF_FFN_NORM(l),   w.at(p + "ffn_norm.weight").data,    8192);
                memcpy(ro_ptr + DF_OFF_ATTN_CBASE(l), w.at(p + "attn_conv_base").data,     32768);
                memcpy(ro_ptr + DF_OFF_FFN_CBASE(l),  w.at(p + "ffn_conv_base").data,      32768);
            }
            memcpy(ro_ptr + DF_OFF_ENC_NORM, w.at("enc.output_norm.weight").data, 8192);
            memcpy(ro_ptr + DF_OFF_OUT_NORM, w.at("output_norm.weight").data,     8192);

            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (fastrpc_mmap(3, ro_fd, ro_ptr, 0, ro_bytes, FASTRPC_MAP_FD) ||
                qstream_dflash_map(h, 0, ro_fd, int(ro_bytes), 0))
                throw std::runtime_error("DFlash2 DSP map RO arena failed");
            ro_mapped = true;
            if (fastrpc_mmap(3, rw_fd, rw_ptr, 0, rw_bytes, FASTRPC_MAP_FD) ||
                qstream_dflash_map(h, 1, rw_fd, int(rw_bytes), 1))
                throw std::runtime_error("DFlash2 DSP map RW arena failed");
            rw_mapped = true;

            io_feat = alloc_static_f(size_t(DF_COMMIT_MAX) * DF_FC_IN, feat_bytes, feat_fd);
            io_rope = alloc_static_f(size_t(DF_COMMIT_MAX) * 128, rope_bytes, rope_fd);
            io_hin  = alloc_static_f(size_t(DF_MAX_ROWS) * DF_HIDDEN, hin_bytes, hin_fd);
            io_hout = alloc_static_f(size_t(DF_MAX_ROWS) * DF_HIDDEN, hout_bytes, hout_fd);
            pack_s = std::chrono::duration<double>(Clock::now() - t0).count();
            fprintf(stderr, "dflash_htp init ro_mib=%.1f rw_mib=%.1f pack_s=%.4f\n",
                    ro_bytes / 1048576.0, rw_bytes / 1048576.0, pack_s);
        }
        void init_head(const Tensor &out_w) {
            if (head_mapped || out_w.kind != 2 || out_w.cols != DF_HIDDEN || (out_w.rows % 32) != 0)
                return;
            const auto t0 = Clock::now();
            head_vocab = out_w.rows;
            const size_t raw = DF_Q4_BYTES(DF_HIDDEN, head_vocab);
            head_bytes = (raw + 4095) & ~size_t(4095);
            head_ptr = static_cast<uint8_t *>(rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, head_bytes));
            if (!head_ptr) throw std::bad_alloc();
            head_fd = rpcmem_to_fd(head_ptr);
            if (head_fd < 0) throw std::runtime_error("DFlash2 DSP head invalid fd");
            pack_q4_paired(out_w, head_ptr);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (fastrpc_mmap(3, head_fd, head_ptr, 0, head_bytes, FASTRPC_MAP_FD) ||
                qstream_dflash_map(handle, 2, head_fd, int(head_bytes), 0))
                throw std::runtime_error("DFlash2 DSP map head arena failed");
            head_mapped = true;
            head_pack_s = std::chrono::duration<double>(Clock::now() - t0).count();
            fprintf(stderr, "dflash_htp head_init vocab=%d mib=%.1f pack_s=%.4f\n",
                    head_vocab, head_bytes / 1048576.0, head_pack_s);
        }
        void release() {
            free_static_f(io_hout, hout_bytes, hout_fd);
            free_static_f(io_hin, hin_bytes, hin_fd);
            free_static_f(io_rope, rope_bytes, rope_fd);
            free_static_f(io_feat, feat_bytes, feat_fd);
            if (head_mapped) {
                qstream_dflash_unmap(handle, 2);
                fastrpc_munmap(3, head_fd, head_ptr, head_bytes);
                head_mapped = false;
            }
            if (rw_mapped) {
                qstream_dflash_unmap(handle, 1);
                fastrpc_munmap(3, rw_fd, rw_ptr, rw_bytes);
                rw_mapped = false;
            }
            if (ro_mapped) {
                qstream_dflash_unmap(handle, 0);
                fastrpc_munmap(3, ro_fd, ro_ptr, ro_bytes);
                ro_mapped = false;
            }
            if (head_ptr) { rpcmem_free(head_ptr); head_ptr = nullptr; }
            if (rw_ptr) { rpcmem_free(rw_ptr); rw_ptr = nullptr; }
            if (ro_ptr) { rpcmem_free(ro_ptr); ro_ptr = nullptr; }
        }
        ~DspState() { release(); }
    };
    std::unique_ptr<DspState> dsp;
    static void fill_rope_cs(float *dst, int start_pos, int rows) {
        static float inv_freq[64];
        static bool init_done = false;
        if (!init_done) {
            for (int i = 0; i < 64; ++i) inv_freq[i] = std::pow(1e7f, -i / 64.f);
            init_done = true;
        }
        for (int r = 0; r < rows; ++r) {
            float *c = dst + size_t(r) * 128;
            float *s = c + 64;
            const float pos = float(start_pos + r);
            for (int i = 0; i < 64; ++i) {
                const float theta = pos * inv_freq[i];
                c[i] = std::cos(theta);
                s[i] = std::sin(theta);
            }
        }
    }
    struct Timings {
        double qkv = 0, attention = 0, output = 0, ffn = 0, head = 0, selector = 0, commit = 0;
    } times;
    using Clock = std::chrono::steady_clock;
    auto stamp() const { return profile ? Clock::now() : Clock::time_point{}; }
    void mark(Clock::time_point &start, double &total) const {
        if (!profile) return;
        auto end = Clock::now();
        total += std::chrono::duration<double>(end - start).count();
        start = end;
    }
    // Keep the complete speculative path (including round boundaries) for A/B tests.
    std::vector<int> trace;
    const Tensor &t(const Name &name) const { return weights.at(name); }
    Vec project(const Name &name, const Vec &x) const { return t(name + ".weight").project(x); }
    Rows matrix(const Name &name, const Rows &x) {
        const Tensor &w = t(name + ".weight");
        if (pack_draft && w.kind == 2 && !(w.rows % 4) && !(w.cols % 32)) {
            if (x.size() <= 8) return packed.run(w, x);
            Rows out;
            out.reserve(x.size());
            for (size_t i = 0; i < x.size(); i += 8) {
                Rows tile(x.begin() + i, x.begin() + std::min(i + 8, x.size()));
                auto part = packed.run(w, tile);
                for (auto &r : part) out.emplace_back(std::move(r));
            }
            return out;
        }
        return project_rows(w, x);
    }
    void normalize(Vec &v, const Name &name, int width) const {
        const float *g = (const float *)t(name + ".weight").data;
        for (size_t i = 0; i < v.size(); i += width)
            norm(v.data() + i, width, g);
    }
    static void rotate(Vec &v, int pos) {
        for (int i = 0; i < 64; ++i) {
            float theta = pos * std::pow(1e7f, -i / 64.f), s = std::sin(theta), c = std::cos(theta);
            for (size_t j = i; j < v.size(); j += 128) {
                float a = v[j], b = v[j + 64];
                v[j] = a * c - b * s;
                v[j + 64] = a * s + b * c;
            }
        }
    }
    static void append(Vec &dst, const Vec &src) { dst.insert(dst.end(), src.begin(), src.end()); }
    Rows convolve(const Rows &x, const Rows &dynamic, const Name &name, int side) const {
        auto base = (const float *)t(name + "_conv_base").data + side * 4096;
        Rows out = x;
        for (size_t r = 0; r < x.size(); ++r)
            for (int j = 0; j < 2048; ++j) {
                float v = x[r][j] * (base[j] + dynamic[r][side * 256 + j / 16]);
                if (r)
                    v += x[r - 1][j] * (base[2048 + j] + dynamic[r][side * 256 + 128 + j / 16]);
                out[r][j] = v;
            }
        return out;
    }
    static inline float dot128(const float *a, const float *b) {
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
        for (int j = 0; j < 128; j += 8) {
            s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
            s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
        }
        return vaddvq_f32(vaddq_f32(s0, s1));
    }
    // Grouped GQA attention for DFlash2: all 8 query heads sharing one KV head
    // (kh in {0, 1}) and all rows (count+1 <= 6) share every K/V load!
    // Cuts KV memory bandwidth by 8x (single pass over 2048-token prefix per kh per row-pair)
    // while keeping exact FP32 dot product, softmax, and V accumulation order.
    static void attend_group8(const Rows &queries, int r0, int r_cnt, int kh, int base_pos,
                              const RingKV &base, const KV &suffix, Rows &attended) {
        const size_t offset = size_t(kh) * 128;
        const int n_suffix = int(suffix.k.size()) / 256;
        // All rows r in [r0, r0+r_cnt) share the same prefix/suffix KV stream; compute per-row first_vis.
        int first_vis[8];
        int min_first = base.count;
        for (int ri = 0; ri < r_cnt; ++ri) {
            const int q_pos = base_pos + r0 + ri;
            first_vis[ri] = base.count ? std::max(0, int((long(q_pos) - (SWA - 1)) - base.start_pos)) : 0;
            if (first_vis[ri] < min_first) min_first = first_vis[ri];
        }
        const int span_prefix = std::max(0, base.count - min_first);
        const int total_span = span_prefix + n_suffix;
        // Store scores[ri][h][idx] in thread_local buffer
        thread_local std::vector<float> score_buf;
        const size_t per_head = size_t(total_span);
        const size_t need = size_t(r_cnt) * 8 * per_head;
        if (score_buf.size() < need) score_buf.resize(need);

        const float *qptrs[6][8];
        for (int ri = 0; ri < r_cnt; ++ri)
            for (int h = 0; h < 8; ++h)
                qptrs[ri][h] = queries[r0 + ri].data() + (kh * 8 + h) * 128;

        // 1. QK^T: process 2 rows x 8 heads per task or 1 row x 8 heads; keep 8 heads in registers per K load!
        // Group 4 heads at a time (8 accumulators: s0[4], s1[4] -> zero register spills on ARM64's 32 NEON regs!)
        for (int p = min_first; p < base.count; ++p) {
            const float *kp = base.k_at(p) + offset;
            if (p + 2 < base.count) __builtin_prefetch(base.k_at(p + 2) + offset, 0, 0);
            const int j_idx = p - min_first;
            for (int ri = 0; ri < r_cnt; ++ri) {
                if (p < first_vis[ri]) continue;
                float *sb_r = score_buf.data() + size_t(ri) * 8 * per_head;
                float32x4_t s0[8]{}, s1[8]{};
                for (int j = 0; j < 128; j += 8) {
                    const float32x4_t k0 = vld1q_f32(kp + j);
                    const float32x4_t k1 = vld1q_f32(kp + j + 4);
#pragma clang loop unroll(full)
                    for (int h = 0; h < 8; ++h) {
                        const float *qh = qptrs[ri][h];
                        s0[h] = vfmaq_f32(s0[h], vld1q_f32(qh + j), k0);
                        s1[h] = vfmaq_f32(s1[h], vld1q_f32(qh + j + 4), k1);
                    }
                }
                for (int h = 0; h < 8; ++h)
                    sb_r[size_t(h) * per_head + j_idx] = vaddvq_f32(vaddq_f32(s0[h], s1[h])) * 0.08838834765f;
            }
        }
        for (int si = 0; si < n_suffix; ++si) {
            const float *kp = suffix.k.data() + size_t(si) * 256 + offset;
            const int j_idx = span_prefix + si;
            for (int ri = 0; ri < r_cnt; ++ri) {
                float *sb_r = score_buf.data() + size_t(ri) * 8 * per_head;
                float32x4_t s0[8]{}, s1[8]{};
                for (int j = 0; j < 128; j += 8) {
                    const float32x4_t k0 = vld1q_f32(kp + j);
                    const float32x4_t k1 = vld1q_f32(kp + j + 4);
#pragma clang loop unroll(full)
                    for (int h = 0; h < 8; ++h) {
                        const float *qh = qptrs[ri][h];
                        s0[h] = vfmaq_f32(s0[h], vld1q_f32(qh + j), k0);
                        s1[h] = vfmaq_f32(s1[h], vld1q_f32(qh + j + 4), k1);
                    }
                }
                for (int h = 0; h < 8; ++h)
                    sb_r[size_t(h) * per_head + j_idx] = vaddvq_f32(vaddq_f32(s0[h], s1[h])) * 0.08838834765f;
            }
        }

        // 2. Softmax per (ri, h) -> overwrite score_buf with normalized prob = exp(s - mx) / den
        for (int ri = 0; ri < r_cnt; ++ri) {
            const int j_start = first_vis[ri] - min_first;
            for (int h = 0; h < 8; ++h) {
                float *sc = score_buf.data() + (size_t(ri) * 8 + h) * per_head;
                float mx = sc[j_start];
                for (int j = j_start + 1; j < total_span; ++j) mx = std::max(mx, sc[j]);
                float den = 0.f;
                for (int j = j_start; j < total_span; ++j) {
                    sc[j] = std::exp(sc[j] - mx);
                    den += sc[j];
                }
                const float inv = 1.f / den;
                for (int j = 0; j < j_start; ++j) sc[j] = 0.f;
                for (int j = j_start; j < total_span; ++j) sc[j] *= inv;
            }
        }

        // 3. Weighted V sum: stream V once per 16-dim chunk across 8 heads (for each row ri),
        // keeping exact accumulation order over p=first_vis..count-1 and suffix!
        for (int ri = 0; ri < r_cnt; ++ri) {
            const int j_start = first_vis[ri] - min_first;
            const float *sb_r = score_buf.data() + size_t(ri) * 8 * per_head;
            float *y_base = attended[r0 + ri].data() + kh * 8 * 128;
            // Process d in blocks of 16 floats (4 float32x4_t): 8 heads -> 2 groups of 4 heads!
            for (int hg = 0; hg < 2; ++hg) {
                const float *p0 = sb_r + size_t(hg * 4 + 0) * per_head;
                const float *p1 = sb_r + size_t(hg * 4 + 1) * per_head;
                const float *p2 = sb_r + size_t(hg * 4 + 2) * per_head;
                const float *p3 = sb_r + size_t(hg * 4 + 3) * per_head;
                float32x4_t acc[4][32]{};
                for (int blk = first_vis[ri]; blk < base.count; blk += 64) {
                    const int end = std::min(blk + 64, base.count);
                    for (int d = 0; d < 32; d += 4) {
                        float32x4_t a00 = acc[0][d+0], a01 = acc[0][d+1], a02 = acc[0][d+2], a03 = acc[0][d+3];
                        float32x4_t a10 = acc[1][d+0], a11 = acc[1][d+1], a12 = acc[1][d+2], a13 = acc[1][d+3];
                        float32x4_t a20 = acc[2][d+0], a21 = acc[2][d+1], a22 = acc[2][d+2], a23 = acc[2][d+3];
                        float32x4_t a30 = acc[3][d+0], a31 = acc[3][d+1], a32 = acc[3][d+2], a33 = acc[3][d+3];
                        for (int p = blk; p < end; ++p) {
                            const int jj = p - min_first;
                            const float w0 = p0[jj], w1 = p1[jj], w2 = p2[jj], w3 = p3[jj];
                            const float *vp = base.v_at(p) + offset + d * 4;
                            const float32x4_t v0 = vld1q_f32(vp + 0);
                            const float32x4_t v1 = vld1q_f32(vp + 4);
                            const float32x4_t v2 = vld1q_f32(vp + 8);
                            const float32x4_t v3 = vld1q_f32(vp + 12);
                            a00 = vfmaq_n_f32(a00, v0, w0); a01 = vfmaq_n_f32(a01, v1, w0);
                            a02 = vfmaq_n_f32(a02, v2, w0); a03 = vfmaq_n_f32(a03, v3, w0);
                            a10 = vfmaq_n_f32(a10, v0, w1); a11 = vfmaq_n_f32(a11, v1, w1);
                            a12 = vfmaq_n_f32(a12, v2, w1); a13 = vfmaq_n_f32(a13, v3, w1);
                            a20 = vfmaq_n_f32(a20, v0, w2); a21 = vfmaq_n_f32(a21, v1, w2);
                            a22 = vfmaq_n_f32(a22, v2, w2); a23 = vfmaq_n_f32(a23, v3, w2);
                            a30 = vfmaq_n_f32(a30, v0, w3); a31 = vfmaq_n_f32(a31, v1, w3);
                            a32 = vfmaq_n_f32(a32, v2, w3); a33 = vfmaq_n_f32(a33, v3, w3);
                        }
                        acc[0][d+0] = a00; acc[0][d+1] = a01; acc[0][d+2] = a02; acc[0][d+3] = a03;
                        acc[1][d+0] = a10; acc[1][d+1] = a11; acc[1][d+2] = a12; acc[1][d+3] = a13;
                        acc[2][d+0] = a20; acc[2][d+1] = a21; acc[2][d+2] = a22; acc[2][d+3] = a23;
                        acc[3][d+0] = a30; acc[3][d+1] = a31; acc[3][d+2] = a32; acc[3][d+3] = a33;
                    }
                }
                for (int si = 0; si < n_suffix; ++si) {
                    const int jj = span_prefix + si;
                    const float w0 = p0[jj], w1 = p1[jj], w2 = p2[jj], w3 = p3[jj];
                    const float *vp = suffix.v.data() + size_t(si) * 256 + offset;
                    for (int c = 0; c < 32; ++c) {
                        const float32x4_t vv = vld1q_f32(vp + c * 4);
                        acc[0][c] = vfmaq_n_f32(acc[0][c], vv, w0);
                        acc[1][c] = vfmaq_n_f32(acc[1][c], vv, w1);
                        acc[2][c] = vfmaq_n_f32(acc[2][c], vv, w2);
                        acc[3][c] = vfmaq_n_f32(acc[3][c], vv, w3);
                    }
                }
                for (int h = 0; h < 4; ++h) {
                    float *dst = y_base + (hg * 4 + h) * 128;
                    for (int c = 0; c < 32; ++c) vst1q_f32(dst + c * 4, acc[h][c]);
                }
            }
        }
    }

    // All DFlash candidates see the local block and prefix keys within SWA (p1 - p0 < 2048).
    static void attend_head(const Vec &query, int h, int q_pos, const RingKV &base, const KV &suffix, Vec &y) {
        const float *q = query.data() + h * 128;
        const size_t offset = (h / 8) * 128;
        const int first_vis = base.count ? std::max(0, int((long(q_pos) - (SWA - 1)) - base.start_pos)) : 0;
        const int vis_prefix = std::max(0, base.count - first_vis);
        const int n_suffix = int(suffix.k.size()) / 256;
        const int total = vis_prefix + n_suffix;
        thread_local Vec score;
        if (int(score.size()) < total) score.resize(total);
        int idx = 0;
        for (int p = first_vis; p < base.count; ++p)
            score[idx++] = dot128(q, base.k_at(p) + offset) * 0.08838834765f;
        for (size_t k = 0; k < suffix.k.size(); k += 256)
            score[idx++] = dot128(q, suffix.k.data() + k + offset) * 0.08838834765f;
        float mx = score[0];
        for (int j = 1; j < total; ++j) mx = std::max(mx, score[j]);
        float den = 0.f;
        for (int j = 0; j < total; ++j) {
            score[j] = std::exp(score[j] - mx);
            den += score[j];
        }
        const float inv = 1.f / den;
        float *dst = y.data() + h * 128;
        for (int half = 0; half < 128; half += 64) {
            float32x4_t acc[16]{};
            int j = 0;
            for (int p = first_vis; p < base.count; ++p, ++j) {
                const float prob = score[j] * inv;
                const float *vp = base.v_at(p) + offset + half;
                for (int c = 0; c < 16; ++c)
                    acc[c] = vfmaq_n_f32(acc[c], vld1q_f32(vp + c * 4), prob);
            }
            for (size_t k = 0; k < suffix.v.size(); k += 256, ++j) {
                const float prob = score[j] * inv;
                const float *vp = suffix.v.data() + k + offset + half;
                for (int c = 0; c < 16; ++c)
                    acc[c] = vfmaq_n_f32(acc[c], vld1q_f32(vp + c * 4), prob);
            }
            for (int c = 0; c < 16; ++c) vst1q_f32(dst + half + c * 4, acc[c]);
        }
    }

  public:
    std::array<int, 5> layers;
    void set_batch_head(FourRowQ4 *w) { batch_head = w; }
    void enable_dsp(remote_handle64 h, bool enable_head = false) {
        if (dsp) return;
        // Drop CPU-packed prefill commit matrices (fc/attn_k/attn_v, ~18 MiB) before allocating DSP arenas!
        packed.clear();
        dsp = std::make_unique<DspState>();
        dsp->init(h, weights);
        if (enable_head && shortlist.empty())
            dsp->init_head(head);
        // If CPU prefix already has KV entries (e.g. deferred activation after prefill),
        // copy them into the DSP RW RingKV arena so DSP takes over seamlessly with 0 extra compute!
        bool has_cpu_kv = false;
        for (int l = 0; l < 5; ++l)
            if (prefix[l].count > 0) has_cpu_kv = true;
        if (has_cpu_kv) {
            dsp->ring_head = prefix[0].head;
            dsp->ring_count = prefix[0].count;
            dsp->ring_start_pos = prefix[0].start_pos;
            for (int l = 0; l < 5; ++l) {
                __fp16 *k0 = reinterpret_cast<__fp16 *>(dsp->rw_ptr + DF_OFF_K_RING(l, 0));
                __fp16 *k1 = reinterpret_cast<__fp16 *>(dsp->rw_ptr + DF_OFF_K_RING(l, 1));
                __fp16 *v0 = reinterpret_cast<__fp16 *>(dsp->rw_ptr + DF_OFF_V_RING(l, 0));
                __fp16 *v1 = reinterpret_cast<__fp16 *>(dsp->rw_ptr + DF_OFF_V_RING(l, 1));
                for (int s = 0; s < SWA; ++s) {
                    const float *ks = prefix[l].k.data() + size_t(s) * 256;
                    const float *vs = prefix[l].v.data() + size_t(s) * 256;
                    for (int j = 0; j < 128; ++j) {
                        k0[size_t(s) * 128 + j] = __fp16(ks[j]);
                        k1[size_t(s) * 128 + j] = __fp16(ks[128 + j]);
                        v0[size_t(s) * 128 + j] = __fp16(vs[j]);
                        v1[size_t(s) * 128 + j] = __fp16(vs[128 + j]);
                    }
                }
            }
            // Flush host copies into DSP by re-invalidating RW arena on DSP
            std::atomic_thread_fence(std::memory_order_seq_cst);
            qstream_dflash_unmap(h, 1);
            if (qstream_dflash_map(h, 1, dsp->rw_fd, int(dsp->rw_bytes), 1))
                throw std::runtime_error("DFlash2 DSP remap RW arena failed");
        }
    }
    void release_dsp() { dsp.reset(); }
    bool uses_dsp() const { return bool(dsp); }
    bool uses_dsp_head() const { return dsp && dsp->head_mapped && shortlist.empty(); }
    // Shared Target Verify Argmax on DSP LM Head (reuses mapped output.weight Q4_0 arena!)
    std::vector<int> dsp_predict_argmax(const Rows &features) {
        const int rows = int(features.size());
        if (!uses_dsp_head() || rows < 1 || rows > DF_MAX_ROWS)
            throw std::runtime_error("dsp_predict_argmax invalid state");
        for (int r = 0; r < rows; ++r)
            memcpy(dsp->io_hin + size_t(r) * DF_HIDDEN, features[r].data(), DF_HIDDEN * sizeof(float));
        int ids[DF_MAX_ROWS]{};
        float vals[DF_MAX_ROWS]{};
        std::atomic_thread_fence(std::memory_order_seq_cst);
        int rc = qstream_dflash_head(dsp->handle, rows, 1, dsp->head_vocab,
                                     dsp->io_hin, rows * DF_HIDDEN,
                                     ids, rows, vals, rows);
        if (rc) throw std::runtime_error("dflash_head argmax RPC rc=" + std::to_string(rc));
        ++dsp->head_calls;
        return std::vector<int>(ids, ids + rows);
    }
    // Self-check helper: compare CPU vs DSP whole-graph DFlash2 on a synthetic prefix + 5-step propose,
    // and benchmark full SWA=2048 latency!
    void check_dsp(remote_handle64 h) {
        const bool had_dsp = bool(dsp);
        if (had_dsp) throw std::runtime_error("check_dsp requires fresh Draft without DSP attached");
        uint32_t seed = 1337;
        auto next_f = [&]() {
            seed = seed * 1664525u + 1013904223u;
            return float(int(seed >> 16) - 32768) / 32768.f;
        };
        const int n_pref = 64;
        Rows feats(n_pref, Vec(DF_FC_IN));
        for (int i = 0; i < n_pref; ++i)
            for (int j = 0; j < DF_FC_IN; ++j)
                feats[i][j] = next_f() * 0.5f;

        // 1. CPU commit + propose
        commit_batch(feats);
        auto t0 = Clock::now();
        auto c0 = Clock::now();
        Rows cpu_out = forward_body_cpu(15, 5, c0);
        double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::vector<int> cpu_path = propose(15, 5);

        // 2. Fresh DSP ring: commit the exact same features via DSP, then propose via DSP
        for (auto &rk : prefix) { rk.head = rk.count = 0; rk.start_pos = 0; }
        length = 0;
        enable_dsp(h, true);
        t0 = Clock::now();
        commit_batch(feats);
        double dsp_commit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        t0 = Clock::now();
        c0 = Clock::now();
        Rows dsp_out = forward_body_dsp(15, 5, c0);
        double dsp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        std::vector<int> dsp_path = propose(15, 5);
        // Verify DSP LM Head argmax & Top-16 latency + accuracy vs CPU!
        if (uses_dsp_head()) {
            Rows htest(6, Vec(DF_HIDDEN));
            for (int r = 0; r < 5; ++r) htest[r] = cpu_out[r];
            htest[5] = cpu_out[0];
            auto cpu_arg = std::vector<int>(6);
            for (int r = 0; r < 6; ++r) {
                Vec lg = head.project(htest[r]);
                cpu_arg[r] = int(std::max_element(lg.begin(), lg.end()) - lg.begin());
            }
            auto th0 = Clock::now();
            std::vector<int> dsp_arg;
            for (int it = 0; it < 5; ++it) dsp_arg = dsp_predict_argmax(htest);
            double head_6_ms = std::chrono::duration<double, std::milli>(Clock::now() - th0).count() / 5.0;
            int arg_match = 0;
            for (int r = 0; r < 6; ++r) arg_match += (cpu_arg[r] == dsp_arg[r]);
            fprintf(stderr, "check dflash_head rows=6 avg_ms=%.3f argmax_match=%d/6\n", head_6_ms, arg_match);
            if (arg_match < 6)
                throw std::runtime_error("check_dflash_head argmax mismatch " + std::to_string(arg_match) + "/6");
        }

        double d2 = 0, r2 = 0, max_abs = 0;
        for (size_t r = 0; r < cpu_out.size(); ++r) {
            for (size_t j = 0; j < cpu_out[r].size(); ++j) {
                double e = double(cpu_out[r][j]) - double(dsp_out[r][j]);
                d2 += e * e;
                r2 += double(cpu_out[r][j]) * double(cpu_out[r][j]);
                max_abs = std::max(max_abs, std::abs(e));
            }
        }
        const double rel = std::sqrt(d2 / std::max(r2, 1e-30));
        int tok_match = 0;
        for (size_t i = 0; i < cpu_path.size(); ++i)
            tok_match += (cpu_path[i] == dsp_path[i]);
        fprintf(stderr, "check dflash_htp n_pref=%d cpu_ms=%.3f dsp_ms=%.3f dsp_commit_ms=%.3f rel_l2=%.6f max_abs=%.6f tok_match=%d/%zu\n",
                n_pref, cpu_ms, dsp_ms, dsp_commit_ms, rel, max_abs, tok_match, cpu_path.size());

        // 3. Full 2048-token SWA latency benchmark (10 iterations)
        Rows more(64, Vec(DF_FC_IN));
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < DF_FC_IN; ++j)
                more[i][j] = feats[i][j];
        for (int b = 0; b < 31; ++b) commit_batch(more);
        dsp->dsp_us.fill(0);
        t0 = Clock::now();
        for (int it = 0; it < 10; ++it) {
            c0 = Clock::now();
            (void)forward_body_dsp(15, 5, c0);
        }
        double dsp_swa_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / 10.0;
        fprintf(stderr, "check dflash_htp_swa2048 avg_ms=%.3f us_per_call=(qkv=%llu attn=%llu out=%llu ffn=%llu nc=%llu total=%llu)\n",
                dsp_swa_ms, dsp->dsp_us[0]/10, dsp->dsp_us[1]/10, dsp->dsp_us[2]/10,
                dsp->dsp_us[3]/10, dsp->dsp_us[4]/10, dsp->dsp_us[5]/10);
        if (!std::isfinite(rel) || rel >= 0.35 || tok_match < 4)
            throw std::runtime_error("check_dflash_htp mismatch rel=" + std::to_string(rel) +
                                     " tok_match=" + std::to_string(tok_match));
        fprintf(stderr, "check_dflash_htp PASS\n");
    }
    Draft(const Name &path, const Name &index, const Tensor &embedding, const Tensor &output)
        : embed(embedding), head(output) {
        int fd = open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st))
            throw std::runtime_error("open draft");
        bytes = st.st_size;
        mapping = (const uint8_t *)mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED)
            throw std::runtime_error("map draft");
        std::ifstream in(index);
        size_t size = 0;
        int count = 0;
        in >> size >> count;
        if (size != bytes || (count != 81 && count != 83))
            throw std::runtime_error("unexpected draft index");
        for (int j = 0; j < count; ++j) {
            Name name;
            int cols, rows, kind;
            size_t off;
            if (!(in >> name >> cols >> rows >> kind >> off) || off >= bytes || cols <= 0 || rows <= 0)
                throw std::runtime_error("invalid draft tensor");
            Tensor w{cols, rows, kind, mapping + off};
            if (w.stride() > (bytes - off) / rows)
                throw std::runtime_error("draft tensor out of bounds");
            if (!weights.emplace(name, w).second)
                throw std::runtime_error("duplicate draft tensor");
        }
        for (int &v : layers)
            if (!(in >> v) || v < 0 || v >= 40)
                throw std::runtime_error("draft taps");
        if (count == 83) {
            const Tensor &ids = t("dflash_shortlist.ids"), &out = t("output.weight");
            if (ids.kind != 26 || ids.rows != 1 || ids.cols < 16 || out.kind != 2 ||
                out.cols != embed.cols || out.rows != ids.cols || out.rows % 4)
                throw std::runtime_error("invalid compact draft output");
            shortlist.resize(ids.cols);
            memcpy(shortlist.data(), ids.data, shortlist.size() * sizeof(int32_t));
            std::vector<bool> seen(head.rows, false);
            for (int id : shortlist) {
                if (id < 0 || id >= head.rows || seen[id])
                    throw std::runtime_error("invalid compact draft token mapping");
                seen[id] = true;
            }
        }
        for (const char *name : {"selector_predecessor.weight", "selector_successor.weight"}) {
            const Tensor &w = t(name);
            if (w.cols != 256 || w.rows != head.rows)
                throw std::runtime_error("invalid draft selector vocabulary");
        }
        fprintf(stderr, "draft_vocab target=%d draft=%d compact=%d\n", head.rows,
                shortlist.empty() ? head.rows : int(shortlist.size()), !shortlist.empty());
    }
    ~Draft() {
        dsp.reset();
        munmap((void *)mapping, bytes);
    }
    void stats(const char *phase) const {
        fprintf(stderr, "%s draft_detail_s qkv=%.6f attention=%.6f output=%.6f ffn=%.6f head=%.6f selector=%.6f commit=%.6f\n",
                phase, times.qkv, times.attention, times.output, times.ffn, times.head, times.selector, times.commit);
        if (dsp) {
            fprintf(stderr, "%s dflash_htp propose=%zu commit=%zu us=(qkv=%llu attn=%llu out=%llu ffn=%llu nc=%llu total=%llu) pack_s=%.4f\n",
                    phase, dsp->propose_calls, dsp->commit_calls,
                    dsp->dsp_us[0], dsp->dsp_us[1], dsp->dsp_us[2], dsp->dsp_us[3], dsp->dsp_us[4], dsp->dsp_us[5],
                    dsp->pack_s);
        }
        print_path();
    }
    void print_path() const {
        if (!trace.empty()) {
            fprintf(stderr, "draft_path");
            for (int id : trace) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }
    void skip(int n) { length += n; }
    void commit_batch(const Rows &features) {
        if (features.empty()) return;
        auto begin = stamp();
        const int n = int(features.size());
        if (dsp) {
            for (int off = 0; off < n; off += DF_COMMIT_MAX) {
                const int cnt = std::min<int>(DF_COMMIT_MAX, n - off);
                for (int r = 0; r < cnt; ++r)
                    memcpy(dsp->io_feat + size_t(r) * DF_FC_IN, features[off + r].data(), DF_FC_IN * sizeof(float));
                fill_rope_cs(dsp->io_rope, length + off, cnt);
                int meta[3] = {cnt, dsp->ring_head, dsp->ring_count};
                std::atomic_thread_fence(std::memory_order_seq_cst);
                int rc = qstream_dflash_commit(dsp->handle, meta, 3,
                                               dsp->io_feat, cnt * DF_FC_IN,
                                               dsp->io_rope, cnt * 128);
                if (rc) throw std::runtime_error("dflash_commit RPC rc=" + std::to_string(rc));
                for (int r = 0; r < cnt; ++r) {
                    if (dsp->ring_count < SWA) {
                        if (dsp->ring_count == 0) dsp->ring_start_pos = length + off + r;
                        ++dsp->ring_count;
                    } else {
                        dsp->ring_head = (dsp->ring_head + 1) % SWA;
                        ++dsp->ring_start_pos;
                    }
                }
                ++dsp->commit_calls;
            }
            length += n;
            mark(begin, times.commit);
            return;
        }
        Rows x = matrix("fc", features);
#pragma omp parallel for schedule(static) if (n >= 16)
        for (int i = 0; i < n; ++i)
            normalize(x[i], "enc.output_norm", 2048);
        for (int l = 0; l < 5; ++l) {
            Name p = "blk." + std::to_string(l) + ".";
            Rows ks = matrix(p + "attn_k", x);
            Rows vs = matrix(p + "attn_v", x);
#pragma omp parallel for schedule(static) if (n >= 16)
            for (int i = 0; i < n; ++i) {
                normalize(ks[i], p + "attn_k_norm", 128);
                rotate(ks[i], length + i);
            }
            for (int i = 0; i < n; ++i)
                prefix[l].append(ks[i].data(), vs[i].data(), length + i);
        }
        length += n;
        mark(begin, times.commit);
    }
    void commit(const Vec &features) {
        if (dsp) {
            Rows one(1, features);
            commit_batch(one);
            return;
        }
        auto begin = stamp();
        Vec x = project("fc", features);
        normalize(x, "enc.output_norm", 2048);
        for (int l = 0; l < 5; ++l) {
            Name p = "blk." + std::to_string(l) + ".";
            auto k = project(p + "attn_k", x);
            normalize(k, p + "attn_k_norm", 128);
            rotate(k, length);
            Vec v = project(p + "attn_v", x);
            prefix[l].append(k.data(), v.data(), length);
        }
        ++length;
        mark(begin, times.commit);
    }
    // Helper: run 5-layer transformer body (either DSP whole-graph or CPU) and return normalized h[1..count].
    Rows forward_body_cpu(int anchor, int count, Clock::time_point &begin) {
        Rows h(count + 1, embed.row(248077));
        h[0] = embed.row(anchor);
        for (int l = 0; l < 5; ++l) {
            Name p = "blk." + std::to_string(l) + ".";
            Rows z = h;
            for (auto &r : z)
                normalize(r, p + "attn_norm", 2048);
            auto taps = matrix(p + "attn_conv_proj", z);
            z = convolve(z, taps, p + "attn", 0);
            KV cache;
            Rows keys, values;
            cache.k.reserve(z.size() * 256);
            cache.v.reserve(z.size() * 256);
            if (batch_attn) {
                keys = matrix(p + "attn_k", z);
                values = matrix(p + "attn_v", z);
            }
            Rows q = matrix(p + "attn_q", z);
            for (int r = 0; r <= count; ++r) {
                normalize(q[r], p + "attn_q_norm", 128);
                rotate(q[r], length + r);
                auto k = batch_attn ? std::move(keys[r]) : project(p + "attn_k", z[r]);
                normalize(k, p + "attn_k_norm", 128);
                rotate(k, length + r);
                append(cache.k, k);
                if (batch_attn) append(cache.v, values[r]);
                else append(cache.v, project(p + "attn_v", z[r]));
            }
            mark(begin, times.qkv);
            if (batch_attn) {
                Rows attended(q.size(), Vec(2048));
                const int nq = int(q.size());
                const int r_pairs = (nq + 1) / 2;
#pragma omp parallel for schedule(static)
                for (int task = 0; task < r_pairs * 2; ++task) {
                    const int rp = task / 2;
                    const int kh = task % 2;
                    const int r0 = rp * 2;
                    const int r_cnt = std::min(2, nq - r0);
                    attend_group8(q, r0, r_cnt, kh, length, prefix[l], cache, attended);
                }
                mark(begin, times.attention);
                z = matrix(p + "attn_output", attended);
            } else {
                for (int r = 0; r <= count; ++r) {
                    Vec y(2048);
#pragma omp parallel for schedule(static)
                    for (int head_idx = 0; head_idx < 16; ++head_idx)
                        attend_head(q[r], head_idx, length + r, prefix[l], cache, y);
                    mark(begin, times.attention);
                    z[r] = project(p + "attn_output", y);
                    mark(begin, times.output);
                }
            }
            z = convolve(z, taps, p + "attn", 1);
            for (int r = 0; r <= count; ++r) {
                for (int j = 0; j < 2048; ++j)
                    h[r][j] += z[r][j];
                z[r] = h[r];
                normalize(z[r], p + "ffn_norm", 2048);
            }
            mark(begin, times.output);
            taps = matrix(p + "ffn_conv_proj", z);
            z = convolve(z, taps, p + "ffn", 0);
            auto gates = matrix(p + "ffn_gate", z), ups = matrix(p + "ffn_up", z);
            for (int i = 0; i <= count; ++i)
                for (size_t j = 0; j < gates[i].size(); ++j)
                    gates[i][j] = silu(gates[i][j]) * ups[i][j];
            z = matrix(p + "ffn_down", gates);
            z = convolve(z, taps, p + "ffn", 1);
            for (int r = 0; r <= count; ++r)
                for (int j = 0; j < 2048; ++j)
                    h[r][j] += z[r][j];
            mark(begin, times.ffn);
        }
        Rows candidates(count, Vec(2048));
        for (int r = 1; r <= count; ++r) {
            normalize(h[r], "output_norm", 2048);
            candidates[r - 1] = std::move(h[r]);
        }
        return candidates;
    }
    Rows forward_body_dsp(int anchor, int count, Clock::time_point &begin) {
        const int rows = count + 1;
        Vec mask_emb = embed.row(248077);
        Vec anch_emb = embed.row(anchor);
        memcpy(dsp->io_hin, anch_emb.data(), DF_HIDDEN * sizeof(float));
        for (int r = 1; r < rows; ++r)
            memcpy(dsp->io_hin + size_t(r) * DF_HIDDEN, mask_emb.data(), DF_HIDDEN * sizeof(float));
        fill_rope_cs(dsp->io_rope, length, rows);
        const uint64_t sp = uint64_t(dsp->ring_start_pos);
        int meta[6] = {rows, length, dsp->ring_head, dsp->ring_count,
                       int(uint32_t(sp & 0xffffffffULL)), int(uint32_t(sp >> 32))};
        int64 stats[6]{};
        std::atomic_thread_fence(std::memory_order_seq_cst);
        int rc = qstream_dflash_propose(dsp->handle, meta, 6,
                                        dsp->io_hin, rows * DF_HIDDEN,
                                        dsp->io_rope, rows * 128,
                                        dsp->io_hout, count * DF_HIDDEN,
                                        stats, 6);
        if (rc) throw std::runtime_error("dflash_propose RPC rc=" + std::to_string(rc));
        ++dsp->propose_calls;
        for (int i = 0; i < 6; ++i) dsp->dsp_us[i] += (unsigned long long)stats[i];
        mark(begin, times.ffn); // whole-graph body time recorded under ffn (detailed breakdown in dflash_htp line)
        Rows candidates(count, Vec(DF_HIDDEN));
        for (int r = 0; r < count; ++r)
            memcpy(candidates[r].data(), dsp->io_hout + size_t(r) * DF_HIDDEN, DF_HIDDEN * sizeof(float));
        return candidates;
    }
    Rows pending_candidates;
    void propose_body_only_dsp(int anchor, int count) {
        auto begin = stamp();
        pending_candidates = forward_body_dsp(anchor, count, begin);
    }
    std::vector<int> finish_propose_head(int anchor, int count) {
        auto begin = stamp();
        Rows candidates = std::move(pending_candidates);
        return run_propose_head(anchor, count, candidates, begin);
    }
    std::vector<int> propose(int anchor, int count) {
        auto begin = stamp();
        Rows candidates = dsp ? forward_body_dsp(anchor, count, begin)
                              : forward_body_cpu(anchor, count, begin);
        return run_propose_head(anchor, count, candidates, begin);
    }
    std::vector<int> run_propose_head(int anchor, int count, const Rows &candidates, Clock::time_point &begin) {
        std::vector<int> path;
        int prev = anchor;
        const Tensor &output = shortlist.empty() ? head : t("output.weight");
        FourRowQ4 *output_cache = !batch_head ? nullptr : shortlist.empty() ? batch_head : &compact_batch_head;
        if (uses_dsp_head() && count <= DF_MAX_ROWS) {
            // Zero-copy: forward_body_dsp ALREADY wrote normalized candidates[0..count-1] into dsp->io_hout!
            int ids[DF_MAX_ROWS * 16]{};
            float vals[DF_MAX_ROWS * 16]{};
            int rc = qstream_dflash_head(dsp->handle, count, 16, dsp->head_vocab,
                                         dsp->io_hout, count * DF_HIDDEN,
                                         ids, count * 16, vals, count * 16);
            if (rc) throw std::runtime_error("dflash_head top16 RPC rc=" + std::to_string(rc));
            ++dsp->head_calls;
            mark(begin, times.head);
            for (int r = 0; r < count; ++r) {
                Vec gate = project("selector_hidden", candidates[r]), pred = t("selector_predecessor.weight").row(prev);
                for (int j = 0; j < 256; ++j)
                    gate[j] *= pred[j];
                float best = -INFINITY;
                int choice = ids[r * 16];
                for (int j = 0; j < 16; ++j) {
                    const int id = ids[r * 16 + j];
                    Vec successor = t("selector_successor.weight").row(id);
                    float score = std::inner_product(gate.begin(), gate.end(), successor.begin(), vals[r * 16 + j]);
                    if (score > best) {
                        best = score;
                        choice = id;
                    }
                }
                path.push_back(choice);
                prev = choice;
                mark(begin, times.selector);
            }
        } else if (output_cache) {
            auto top16_batch = output_cache->project_top16(output, candidates);
            mark(begin, times.head);
            for (int r = 0; r < count; ++r) {
                const auto &top = top16_batch[r];
                Vec gate = project("selector_hidden", candidates[r]), pred = t("selector_predecessor.weight").row(prev);
                for (int j = 0; j < 256; ++j)
                    gate[j] *= pred[j];
                float best = -INFINITY;
                int choice = shortlist.empty() ? top[0].id : shortlist[top[0].id];
                for (int j = 0; j < 16; ++j) {
                    const int row = top[j].id;
                    const int id = shortlist.empty() ? row : shortlist[row];
                    Vec successor = t("selector_successor.weight").row(id);
                    float score = std::inner_product(gate.begin(), gate.end(), successor.begin(), top[j].val);
                    if (score > best) {
                        best = score;
                        choice = id;
                    }
                }
                path.push_back(choice);
                prev = choice;
                mark(begin, times.selector);
            }
        } else {
            for (int r = 0; r < count; ++r) {
                Vec logits = output.project(candidates[r]);
                mark(begin, times.head);
                struct Cand { float val; int id; };
                Cand top[16];
                for (int j = 0; j < 16; ++j) top[j] = {logits[j], j};
                auto better = [](const Cand &a, const Cand &b) {
                    return a.val != b.val ? a.val > b.val : a.id < b.id;
                };
                int min_i = 0;
                for (int j = 1; j < 16; ++j)
                    if (better(top[min_i], top[j])) min_i = j;
                const int vocab_n = int(logits.size());
                const float *lp = logits.data();
                for (int id = 16; id < vocab_n; ++id) {
                    const float v = lp[id];
                    if (v >= top[min_i].val && (v > top[min_i].val || id < top[min_i].id)) {
                        top[min_i] = {v, id};
                        min_i = 0;
                        for (int j = 1; j < 16; ++j)
                            if (better(top[min_i], top[j])) min_i = j;
                    }
                }
                std::sort(top, top + 16, better);
                Vec gate = project("selector_hidden", candidates[r]), pred = t("selector_predecessor.weight").row(prev);
                for (int j = 0; j < 256; ++j)
                    gate[j] *= pred[j];
                float best = -INFINITY;
                int choice = shortlist.empty() ? top[0].id : shortlist[top[0].id];
                for (int j = 0; j < 16; ++j) {
                    const int row = top[j].id;
                    const int id = shortlist.empty() ? row : shortlist[row];
                    Vec successor = t("selector_successor.weight").row(id);
                    float score = std::inner_product(gate.begin(), gate.end(), successor.begin(), logits[row]);
                    if (score > best) {
                        best = score;
                        choice = id;
                    }
                }
                path.push_back(choice);
                prev = choice;
                mark(begin, times.selector);
            }
        }
        if (record_path) {
            trace.push_back(-count);
            trace.insert(trace.end(), path.begin(), path.end());
        }
        return path;
    }
};
