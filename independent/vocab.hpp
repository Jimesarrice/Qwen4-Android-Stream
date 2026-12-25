#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include "repetition.hpp"

inline bool packed_i8mm = false;
inline std::atomic<size_t> packed_predictions{0}, packed_matrices{0};

// Pack four vocabulary rows per SDOT. Adjacent nibbles in the GGUF encode
// columns j and j+16. Keep both in each byte until its verification block runs.
class FourRowQ4 {
    // 16B-aligned 80-byte Tile (zero unaligned loads, zero runtime FP16->FP32 conversion).
    struct alignas(16) Tile {
        uint8x16_t packed[4];
        float32x4_t scale;
    };
    static_assert(sizeof(Tile) == 80, "FourRowQ4::Tile must be 80 bytes");
    std::vector<Tile> tiles;
    bool paired = false;
    Tensor source{};
    int ready = 0, segments = 0;
    double packing = 0, longest = 0;
    // Single caller. Reserve once, touching only the new rows on each pass.
    void prepare(const Tensor &w, int end) {
        if (w.kind != 2 || w.rows <= 0 || w.cols <= 0 || w.rows % 4 || w.cols % 32)
            throw std::runtime_error("unsupported vocabulary projection");
        if (ready && (source.data != w.data || source.cols != w.cols || source.rows != w.rows))
            throw std::runtime_error("packed Q4 source changed");
        if (end <= ready) return;
        const auto start = std::chrono::steady_clock::now();
        const int blocks = w.cols / 32;
        if (!ready) {
            source = w;
            paired = packed_i8mm;
            if (end < w.rows) tiles.reserve(size_t(w.rows / 4) * blocks);
        }
        tiles.resize(size_t(end / 4) * blocks);
#pragma omp parallel for schedule(static)
        for (int first = ready; first < end; first += 4) {
            for (int b = 0; b < blocks; ++b) {
                auto &t = tiles[size_t(first / 4) * blocks + b];
                if (paired) {
                    float d[4];
                    for (int pair = 0; pair < 2; ++pair) {
                        auto a = w.data + (first + 2 * pair) * w.stride() + b * 18;
                        auto c = a + w.stride();
                        d[2 * pair] = half_at(a);
                        d[2 * pair + 1] = half_at(c);
                        auto u = vreinterpretq_u64_u8(vld1q_u8(a + 2));
                        auto v = vreinterpretq_u64_u8(vld1q_u8(c + 2));
                        // Store both nibbles as two's-complement signed Q4.
                        auto sign = vdupq_n_u8(0x88);
                        t.packed[2 * pair] = veorq_u8(vreinterpretq_u8_u64(vzip1q_u64(u, v)), sign);
                        t.packed[2 * pair + 1] = veorq_u8(vreinterpretq_u8_u64(vzip2q_u64(u, v)), sign);
                    }
                    t.scale = vld1q_f32(d);
                    continue;
                }
                uint32_t words[4][4];
                float scale[4];
                for (int lane = 0; lane < 4; ++lane) {
                    auto src = w.data + (first + lane) * w.stride() + b * 18;
                    scale[lane] = half_at(src);
                    for (int j = 0; j < 4; ++j)
                        memcpy(&words[j][lane], src + 2 + 4 * j, 4);
                }
                t.scale = vld1q_f32(scale);
                for (int j = 0; j < 4; ++j)
                    t.packed[j] = vreinterpretq_u8_u32(vld1q_u32(words[j]));
            }
        }
        ready = end;
        ++segments;
        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        packing += seconds;
        longest = std::max(longest, seconds);
    }
    template <int lane>
    static inline int32x4_t accumulate(int32x4_t acc, int8x16_t lo, int8x16_t hi, int8x16_t x, int8x16_t y) {
        return vdotq_laneq_s32(vdotq_laneq_s32(acc, lo, x, lane), hi, y, lane);
    }

    struct PairInput {
        int8x16_t x[4];
        float d0, d1;
    };
    // Prepack each pair of positions once per matrix. The padded odd lane is
    // zero and never participates in argmax or in the stored logits.
    static std::vector<PairInput> interleave(const std::vector<Activation> &input, int blocks) {
        const int pairs = (int(input.size()) + 1) / 2;
        std::vector<PairInput> result(size_t(pairs) * blocks);
        for (int p = 0; p < pairs; ++p) {
            auto &a = input[p * 2];
            const auto *c = 2 * p + 1 < int(input.size()) ? &input[p * 2 + 1] : nullptr;
            for (int b = 0; b < blocks; ++b) {
                auto &dst = result[b * pairs + p];
                for (int k = 0; k < 4; ++k) {
                    int j = 32 * b + 8 * k;
                    dst.x[k] = vcombine_s8(vld1_s8(a.bytes.data() + j), c ? vld1_s8(c->bytes.data() + j) : vdup_n_s8(0));
                }
                dst.d0 = a.scales[b];
                dst.d1 = c ? c->scales[b] : 0.f;
            }
        }
        return result;
    }
    template<int Pairs>
    __attribute__((target("i8mm"), noinline))
    static void pair_dot(const Tile *t, const PairInput *act, int blocks, float32x4_t *out) {
        float32x4_t sums[2 * Pairs] = {};
        for (int b = 0; b < blocks; ++b, act += Pairs) {
            if (b + 2 < blocks) __builtin_prefetch(t + b + 2, 0, 0);
            int8x16_t w[2][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                auto q = vreinterpretq_s8_u8(t[b].packed[j]);
                w[j/2][j%2] = vshrq_n_s8(vshlq_n_s8(q, 4), 4);
                w[j/2][j%2+2] = vshrq_n_s8(q, 4);
            }
#pragma unroll
            for (int p = 0; p < Pairs; ++p) {
                int32x4_t a = {}, c = {};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    a = vmmlaq_s32(a, act[p].x[k], w[0][k]);
                    c = vmmlaq_s32(c, act[p].x[k], w[1][k]);
                }
                auto lo = vcombine_s32(vget_low_s32(a), vget_low_s32(c));
                auto hi = vcombine_s32(vget_high_s32(a), vget_high_s32(c));
                sums[2*p] = vfmaq_f32(sums[2*p], vmulq_n_f32(t[b].scale, act[p].d0), vcvtq_f32_s32(lo));
                sums[2*p+1] = vfmaq_f32(sums[2*p+1], vmulq_n_f32(t[b].scale, act[p].d1), vcvtq_f32_s32(hi));
            }
        }
        for (int i = 0; i < 2 * Pairs; ++i) out[i] = sums[i];
    }

  public:
    void prepare_prefix(const Tensor &w, int done, int parts) {
        if (parts <= 0 || done < 0 || done > parts) throw std::runtime_error("invalid Q4 prefix");
        prepare(w, int(int64_t(w.rows / 4) * done / parts) * 4);
    }
    int packed_rows() const { return ready; }
    int pack_calls() const { return segments; }
    double pack_seconds() const { return packing; }
    double max_pack_seconds() const { return longest; }
    // A dense projection stores its values. The vocabulary projection reduces
    // each partition directly to its best token and avoids a logits buffer.
    template <bool reduce, bool penalize = false>
    std::vector<int> evaluate(const Tensor &w, const std::vector<Vec> &features, std::vector<Vec> *values,
                              const uint8_t *repeat_mask = nullptr, float penalty = 1.f) {
        if (features.empty() || features.size() > 8)
            throw std::runtime_error("unsupported verification width");
        prepare(w, w.rows);
        std::vector<Activation> input;
        for (const auto &x : features)
            input.emplace_back(x);
        const int n = input.size(), blocks = w.cols / 32;
        std::vector<PairInput> act;
        if (paired) {
            act = interleave(input, blocks);
            (reduce ? packed_predictions : packed_matrices).fetch_add(1, std::memory_order_relaxed);
        }
        if constexpr (!reduce)
            values->assign(n, Vec(w.rows));
        // Each partition owns a private row maximum for every verified position.
        // Use 48 dynamic partitions for big vocab matrices so 2 Oryon Prime + 4 Performance cores
        // balance smoothly on SM8850 (prime cores finish ~1.4x faster than perf cores!).
        constexpr int partitions = 48;
        struct Best {
            float value = -INFINITY;
            int id = 0;
        };
        std::array<std::array<Best, 8>, partitions> best{};
        const bool big_vocab = (w.rows >= 32768);
#pragma omp parallel for schedule(dynamic, 1) if (big_vocab)
        for (int part = 0; part < (big_vocab ? partitions : 1); ++part) {
            if (!big_vocab) continue;
            int limit = (w.rows / 4) * (part + 1) / partitions;
            float best_val[8];
            int   best_id[8];
            for (int r = 0; r < n; ++r) { best_val[r] = -INFINITY; best_id[r] = 0; }
            for (int q = (w.rows / 4) * part / partitions; q < limit; ++q) {
                float32x4_t sums[8] = {};
                const auto *t = tiles.data() + size_t(q) * blocks;
                if (paired) {
                    switch ((n + 1) / 2) {
                    case 1: pair_dot<1>(t, act.data(), blocks, sums); break;
                    case 2: pair_dot<2>(t, act.data(), blocks, sums); break;
                    case 3: pair_dot<3>(t, act.data(), blocks, sums); break;
                    case 4: pair_dot<4>(t, act.data(), blocks, sums); break;
                    }
                } else for (int b = 0; b < blocks; ++b) {
                    int8x16_t lo[4], hi[4];
                    for (int j = 0; j < 4; ++j) {
                        lo[j] = vreinterpretq_s8_u8(vandq_u8(t[b].packed[j], vdupq_n_u8(15)));
                        hi[j] = vreinterpretq_s8_u8(vshrq_n_u8(t[b].packed[j], 4));
                    }
                    for (int r = 0; r < n; ++r) {
                        const auto &a = input[r];
                        auto x = vld1q_s8(a.bytes.data() + b * 32);
                        auto y = vld1q_s8(a.bytes.data() + b * 32 + 16);
                        auto dot = vdupq_n_s32(-8 * (a.sums[2 * b] + a.sums[2 * b + 1]));
                        dot = accumulate<0>(dot, lo[0], hi[0], x, y);
                        dot = accumulate<1>(dot, lo[1], hi[1], x, y);
                        dot = accumulate<2>(dot, lo[2], hi[2], x, y);
                        dot = accumulate<3>(dot, lo[3], hi[3], x, y);
                        sums[r] = vfmaq_f32(sums[r], vmulq_n_f32(t[b].scale, a.scales[b]), vcvtq_f32_s32(dot));
                    }
                }
                for (int r = 0; r < n; ++r) {
                    if constexpr (penalize) {
                        if ((repeat_mask[4*q] | repeat_mask[4*q+1] | repeat_mask[4*q+2] | repeat_mask[4*q+3]) & (1u << r)) {
                            float adjusted[4];
                            vst1q_f32(adjusted, sums[r]);
                            for (int j = 0; j < 4; ++j)
                                if (repeat_mask[4*q+j] & (1u << r))
                                    adjusted[j] = RepetitionHistory::adjust(adjusted[j], penalty);
                            sums[r] = vld1q_f32(adjusted);
                        }
                    }
                    if constexpr (!reduce) {
                        vst1q_f32((*values)[r].data() + 4 * q, sums[r]);
                        continue;
                    }
                    if (vmaxvq_f32(sums[r]) <= best_val[r]) continue;
                    float logits[4];
                    vst1q_f32(logits, sums[r]);
                    for (int j = 0; j < 4; ++j)
                        if (logits[j] > best_val[r]) {
                            best_val[r] = logits[j];
                            best_id[r] = 4 * q + j;
                        }
                }
            }
            if constexpr (reduce) {
                for (int r = 0; r < n; ++r)
                    best[part][r] = {best_val[r], best_id[r]};
            }
        }
        if (!big_vocab) {
            constexpr int small_parts = 24;
#pragma omp parallel for schedule(dynamic, 1)
            for (int part = 0; part < small_parts; ++part) {
                int limit = (w.rows / 4) * (part + 1) / small_parts;
                for (int q = (w.rows / 4) * part / small_parts; q < limit; ++q) {
                    float32x4_t sums[8] = {};
                    const auto *t = tiles.data() + size_t(q) * blocks;
                    if (paired) {
                        switch ((n + 1) / 2) {
                        case 1: pair_dot<1>(t, act.data(), blocks, sums); break;
                        case 2: pair_dot<2>(t, act.data(), blocks, sums); break;
                        case 3: pair_dot<3>(t, act.data(), blocks, sums); break;
                        case 4: pair_dot<4>(t, act.data(), blocks, sums); break;
                        }
                    } else for (int b = 0; b < blocks; ++b) {
                        int8x16_t lo[4], hi[4];
                        for (int j = 0; j < 4; ++j) {
                            lo[j] = vreinterpretq_s8_u8(vandq_u8(t[b].packed[j], vdupq_n_u8(15)));
                            hi[j] = vreinterpretq_s8_u8(vshrq_n_u8(t[b].packed[j], 4));
                        }
                        for (int r = 0; r < n; ++r) {
                            const auto &a = input[r];
                            auto x = vld1q_s8(a.bytes.data() + b * 32);
                            auto y = vld1q_s8(a.bytes.data() + b * 32 + 16);
                            auto dot = vdupq_n_s32(-8 * (a.sums[2 * b] + a.sums[2 * b + 1]));
                            dot = accumulate<0>(dot, lo[0], hi[0], x, y);
                            dot = accumulate<1>(dot, lo[1], hi[1], x, y);
                            dot = accumulate<2>(dot, lo[2], hi[2], x, y);
                            dot = accumulate<3>(dot, lo[3], hi[3], x, y);
                            sums[r] = vfmaq_f32(sums[r], vmulq_n_f32(t[b].scale, a.scales[b]), vcvtq_f32_s32(dot));
                        }
                    }
                    for (int r = 0; r < n; ++r) {
                        if constexpr (penalize) {
                            float adjusted[4];
                            vst1q_f32(adjusted, sums[r]);
                            for (int j = 0; j < 4; ++j)
                                if (repeat_mask[4*q+j] & (1u << r))
                                    adjusted[j] = RepetitionHistory::adjust(adjusted[j], penalty);
                            sums[r] = vld1q_f32(adjusted);
                        }
                        if constexpr (!reduce) {
                            vst1q_f32((*values)[r].data() + 4 * q, sums[r]);
                            continue;
                        }
                        float logits[4];
                        vst1q_f32(logits, sums[r]);
                        for (int j = 0; j < 4; ++j)
                            if (logits[j] > best[part][r].value)
                                best[part][r] = {logits[j], 4 * q + j};
                    }
                }
            }
        }
        if constexpr (!reduce)
            return {};
        std::vector<int> tokens(n);
        for (int r = 0; r < n; ++r) {
            Best top;
            for (const auto &partition : best)
                if (partition[r].value > top.value)
                    top = partition[r];
            tokens[r] = top.id;
        }
        return tokens;
    }
    struct TopCand {
        float val;
        int id;
    };
    static inline bool top_better(const TopCand &a, const TopCand &b) {
        return a.val != b.val ? a.val > b.val : a.id < b.id;
    }
    // Single-pass fused vocabulary projection + Top-16 reduction per row.
    // Eliminates allocating and scanning 5 * 248,320 * 4 = 5 MiB logits buffers per draft round!
    std::vector<std::array<TopCand, 16>> project_top16(const Tensor &w, const std::vector<Vec> &features) {
        if (features.empty() || features.size() > 8)
            throw std::runtime_error("unsupported verification width");
        prepare(w, w.rows);
        std::vector<Activation> input;
        for (const auto &x : features)
            input.emplace_back(x);
        const int n = int(input.size()), blocks = w.cols / 32;
        std::vector<PairInput> act;
        if (paired) {
            act = interleave(input, blocks);
            packed_matrices.fetch_add(1, std::memory_order_relaxed);
        }
        constexpr int partitions = 48;
        std::array<std::array<std::array<TopCand, 16>, 8>, partitions> part_top{};
        for (int pt = 0; pt < partitions; ++pt)
            for (int r = 0; r < n; ++r)
                for (int j = 0; j < 16; ++j)
                    part_top[pt][r][j] = {-INFINITY, 0x7fffffff};
#pragma omp parallel for schedule(dynamic, 1)
        for (int part = 0; part < partitions; ++part) {
            int limit = (w.rows / 4) * (part + 1) / partitions;
            float thresh[8];
            int min_idx[8];
            for (int r = 0; r < n; ++r) { thresh[r] = -INFINITY; min_idx[r] = 0; }
            for (int q = (w.rows / 4) * part / partitions; q < limit; ++q) {
                float32x4_t sums[8] = {};
                const auto *t = tiles.data() + size_t(q) * blocks;
                if (paired) {
                    switch ((n + 1) / 2) {
                    case 1: pair_dot<1>(t, act.data(), blocks, sums); break;
                    case 2: pair_dot<2>(t, act.data(), blocks, sums); break;
                    case 3: pair_dot<3>(t, act.data(), blocks, sums); break;
                    case 4: pair_dot<4>(t, act.data(), blocks, sums); break;
                    }
                } else for (int b = 0; b < blocks; ++b) {
                    int8x16_t lo[4], hi[4];
                    for (int j = 0; j < 4; ++j) {
                        lo[j] = vreinterpretq_s8_u8(vandq_u8(t[b].packed[j], vdupq_n_u8(15)));
                        hi[j] = vreinterpretq_s8_u8(vshrq_n_u8(t[b].packed[j], 4));
                    }
                    for (int r = 0; r < n; ++r) {
                        const auto &a = input[r];
                        auto x = vld1q_s8(a.bytes.data() + b * 32);
                        auto y = vld1q_s8(a.bytes.data() + b * 32 + 16);
                        auto dot = vdupq_n_s32(-8 * (a.sums[2 * b] + a.sums[2 * b + 1]));
                        dot = accumulate<0>(dot, lo[0], hi[0], x, y);
                        dot = accumulate<1>(dot, lo[1], hi[1], x, y);
                        dot = accumulate<2>(dot, lo[2], hi[2], x, y);
                        dot = accumulate<3>(dot, lo[3], hi[3], x, y);
                        sums[r] = vfmaq_f32(sums[r], vmulq_n_f32(t[b].scale, a.scales[b]), vcvtq_f32_s32(dot));
                    }
                }
                for (int r = 0; r < n; ++r) {
                    if (vmaxvq_f32(sums[r]) < thresh[r]) continue;
                    float logits[4];
                    vst1q_f32(logits, sums[r]);
                    auto &top = part_top[part][r];
                    for (int j = 0; j < 4; ++j) {
                        const float v = logits[j];
                        const int id = 4 * q + j;
                        if (v >= thresh[r] && (v > thresh[r] || id < top[min_idx[r]].id)) {
                            top[min_idx[r]] = {v, id};
                            int mi = 0;
                            for (int k = 1; k < 16; ++k)
                                if (top_better(top[mi], top[k])) mi = k;
                            min_idx[r] = mi;
                            thresh[r] = top[mi].val;
                        }
                    }
                }
            }
        }
        std::vector<std::array<TopCand, 16>> out(n);
        for (int r = 0; r < n; ++r) {
            TopCand pool[partitions * 16];
            for (int pt = 0; pt < partitions; ++pt)
                std::copy_n(part_top[pt][r].begin(), 16, pool + pt * 16);
            std::partial_sort(pool, pool + 16, pool + partitions * 16, top_better);
            std::copy_n(pool, 16, out[r].begin());
        }
        return out;
    }

    // Pre-interleaved activation handle so multiple FourRowQ4 projections sharing the
    // same input rows (e.g. GDN attn_qkv + attn_gate, GQA Q + K + V) quantize/interleave ONCE!
    struct PackedAct {
        std::vector<Activation> input;
        std::vector<PairInput> act;
        int n = 0, blocks = 0;
        bool paired = false;
        PackedAct(const std::vector<Vec> &features, bool use_paired)
            : n(int(features.size())), blocks(n ? int(features[0].size()) / 32 : 0), paired(use_paired) {
            if (n < 1 || n > 8) throw std::runtime_error("unsupported verification width");
            input.reserve(n);
            for (const auto &x : features) input.emplace_back(x);
            if (paired) act = interleave(input, blocks);
        }
    };

    void prepare_all(const Tensor &w) { prepare(w, w.rows); }
    size_t packed_bytes() const { return tiles.size() * sizeof(Tile); }

    // Also avoid launching OpenMP for tiny rows (e.g. ssm_alpha/beta rows=32 -> n_tiles=8)
    // and avoid zero-initializing output Vecs twice.
    std::vector<Vec> project_packed(const Tensor &w, const PackedAct &pa) {
        prepare(w, w.rows);
        const int n = pa.n, blocks = w.cols / 32;
        if (blocks != pa.blocks || (paired && !pa.paired))
            return project(w, {});
        if (paired) packed_matrices.fetch_add(1, std::memory_order_relaxed);
        std::vector<Vec> values(n, Vec(w.rows));
        const int n_tiles = w.rows / 4;
        const int small_parts = std::min(24, n_tiles);
#pragma omp parallel for schedule(dynamic, 1) if (n_tiles >= 32)
        for (int part = 0; part < small_parts; ++part) {
            const int q0 = n_tiles * part / small_parts;
            const int q1 = n_tiles * (part + 1) / small_parts;
            for (int q = q0; q < q1; ++q) {
                float32x4_t sums[8] = {};
                const auto *t = tiles.data() + size_t(q) * blocks;
                if (paired) {
                    switch ((n + 1) / 2) {
                    case 1: pair_dot<1>(t, pa.act.data(), blocks, sums); break;
                    case 2: pair_dot<2>(t, pa.act.data(), blocks, sums); break;
                    case 3: pair_dot<3>(t, pa.act.data(), blocks, sums); break;
                    case 4: pair_dot<4>(t, pa.act.data(), blocks, sums); break;
                    }
                } else for (int b = 0; b < blocks; ++b) {
                    int8x16_t lo[4], hi[4];
                    for (int j = 0; j < 4; ++j) {
                        lo[j] = vreinterpretq_s8_u8(vandq_u8(t[b].packed[j], vdupq_n_u8(15)));
                        hi[j] = vreinterpretq_s8_u8(vshrq_n_u8(t[b].packed[j], 4));
                    }
                    for (int r = 0; r < n; ++r) {
                        const auto &a = pa.input[r];
                        auto x = vld1q_s8(a.bytes.data() + b * 32);
                        auto y = vld1q_s8(a.bytes.data() + b * 32 + 16);
                        auto dot = vdupq_n_s32(-8 * (a.sums[2 * b] + a.sums[2 * b + 1]));
                        dot = accumulate<0>(dot, lo[0], hi[0], x, y);
                        dot = accumulate<1>(dot, lo[1], hi[1], x, y);
                        dot = accumulate<2>(dot, lo[2], hi[2], x, y);
                        dot = accumulate<3>(dot, lo[3], hi[3], x, y);
                        sums[r] = vfmaq_f32(sums[r], vmulq_n_f32(t[b].scale, a.scales[b]), vcvtq_f32_s32(dot));
                    }
                }
                for (int r = 0; r < n; ++r)
                    vst1q_f32(values[r].data() + 4 * q, sums[r]);
            }
        }
        return values;
    }

    std::vector<int> predict(const Tensor &w, const std::vector<Vec> &x) {
        return evaluate<true>(w, x, nullptr);
    }
    std::vector<int> predict_penalized(const Tensor &w, const std::vector<Vec> &x,
                                       const std::vector<uint8_t> &mask, float penalty) {
        if (mask.size() != size_t(w.rows)) throw std::runtime_error("invalid repetition mask");
        return evaluate<true, true>(w, x, nullptr, mask.data(), penalty);
    }
    std::vector<Vec> project(const Tensor &w, const std::vector<Vec> &x) {
        std::vector<Vec> result;
        evaluate<false>(w, x, &result);
        return result;
    }
};

class DenseQ4Cache {
    std::map<const void *, FourRowQ4> matrices;

  public:
    std::vector<Vec> run(const Tensor &w, const std::vector<Vec> &x) { return matrices[w.data].project(w, x); }
    std::vector<Vec> run_packed(const Tensor &w, const FourRowQ4::PackedAct &pa) {
        return matrices[w.data].project_packed(w, pa);
    }
    void prepack(const Tensor &w) { matrices[w.data].prepare_all(w); }
    bool has(const Tensor &w) const { return matrices.count(w.data) != 0; }
    size_t total_bytes() const {
        size_t s = 0;
        for (const auto &kv : matrices) s += kv.second.packed_bytes();
        return s;
    }
    void clear() { matrices.clear(); }
};
inline DenseQ4Cache *dense_q4 = nullptr;
inline bool dense_q4_decode_only = false;
inline bool dense_q4_active = false;
inline bool use_dense_q4(const Tensor &w) {
    if (!dense_q4 || !dense_q4_active || w.kind != 2 || w.cols < 1024 || w.rows < 32 || w.rows > 16384 || (w.rows % 4))
        return false;
    return !dense_q4_decode_only || dense_q4->has(w);
}
inline std::vector<Vec> project_dense_q4(const Tensor &w, const std::vector<Vec> &x) {
    return dense_q4->run(w, x);
}
