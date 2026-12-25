#pragma once
#include "gqa-q8.hpp"

namespace q8_gqa {
// A token has eight query heads per KV head. Compute 8 x 8 QK tiles
// with exact int32 sums. Retain the original KV layout and exp/FMA order.
using Scores = std::array<float,8>;
template<bool scores_only=false>
__attribute__((target("i8mm"), noinline))
inline void head8_i8mm(const Head (&q)[8], const Cache &kv, int tokens, int kh, float *out,
                       std::vector<Scores> &scores, Scores &denom) {
    if (scores.size() < size_t(tokens)) scores.resize(tokens);
    alignas(64) int8x16_t query[dim/8][4];
    float scale[8], peak[8];
    denom.fill(0);
    for (int h=0; h<8; ++h) {
        scale[h] = q[h].scale * 0.0625f;
        peak[h] = -std::numeric_limits<float>::infinity();
    }
    for (int d=0; d<dim; d+=8)
        for (int h=0; h<8; h+=2)
            query[d/8][h/2] = vcombine_s8(vld1_s8(q[h].data+d),vld1_s8(q[h+1].data+d));
    int t=0;
    for (; t+8<=tokens; t+=8) {
        int32x4_t acc[4][4]{};
        for (int d=0; d<dim; d+=8) {
            #pragma clang loop unroll(full)
            for (int i=0; i<4; ++i) {
                const auto k = vcombine_s8(vld1_s8(kv.key_data(kh,t+2*i)+d),
                                           vld1_s8(kv.key_data(kh,t+2*i+1)+d));
                #pragma clang loop unroll(full)
                for (int j=0; j<4; ++j)
                    acc[i][j] = vmmlaq_s32(acc[i][j], k, query[d/8][j]);
            }
        }
        for (int i=0; i<4; ++i) {
            for (int j=0; j<4; ++j) {
                const auto a = vcvtq_f32_s32(acc[i][j]);
                const auto s = vld1_f32(scale+2*j);
                vst1_f32(scores[t+2*i].data()+2*j,
                         vmul_f32(vget_low_f32(a),vmul_n_f32(s,kv.key_scale(kh,t+2*i))));
                vst1_f32(scores[t+2*i+1].data()+2*j,
                         vmul_f32(vget_high_f32(a),vmul_n_f32(s,kv.key_scale(kh,t+2*i+1))));
            }
        }
        for (int i=0; i<8; ++i)
            for (int h=0; h<8; ++h) peak[h]=std::max(peak[h],scores[t+i][h]);
    }
    for (; t<tokens; ++t) {
        for (int h=0; h<8; ++h) {
            int32x4_t dot{};
            for (int d=0; d<dim; d+=16)
                dot = vdotq_s32(dot,vld1q_s8(kv.key_data(kh,t)+d),vld1q_s8(q[h].data+d));
            scores[t][h] = vaddvq_s32(dot)*(scale[h]*kv.key_scale(kh,t));
            peak[h]=std::max(peak[h],scores[t][h]);
        }
    }
    for (int i=0; i<tokens; ++i) {
        for (int h=0; h<8; ++h) {
            const float p = std::exp(scores[i][h]-peak[h]);
            denom[h] += p;
            scores[i][h] = p*kv.value_scale(kh,i);
        }
    }
    if constexpr (scores_only) return;
    // Accumulate eight heads across eight channels with two vector
    // loads of scores per token. Each V element is widened only once.
    float32x4_t y[8][dim/4]{};
    for (int tile=0; tile<tokens; tile+=64) {
        const int end = std::min(tile+64,tokens);
        for (int d=0; d<dim; d+=8) {
            float32x4_t a[8][2];
            for (int h=0; h<8; ++h) std::copy_n(y[h]+d/4,2,a[h]);
            for (int i=tile; i<end; ++i) {
                const auto v = vmovl_s8(vld1_s8(kv.value_data(kh,i)+d));
                const auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
                const auto hi = vcvtq_f32_s32(vmovl_high_s16(v));
                #pragma clang loop unroll(full)
                for (int h=0; h<8; ++h) {
                    a[h][0] = vfmaq_n_f32(a[h][0],lo,scores[i][h]);
                    a[h][1] = vfmaq_n_f32(a[h][1],hi,scores[i][h]);
                }
            }
            for (int h=0; h<8; ++h) std::copy_n(a[h],2,y[h]+d/4);
        }
    }
    for (int h=0; h<8; ++h) {
        const float inv=1.f/denom[h];
        for (int d=0; d<dim/4; ++d)
            vst1q_f32(out+h*dim+d*4,vmulq_n_f32(y[h][d],inv));
    }
}

template <typename Rows, typename Finish>
inline void scan_i8mm(const Rows &queries, int stride, const Cache &kv, int start,
                      Rows &output, Finish finish) {
    if (queries.size()<2) return scan_group4(queries,stride,kv,start,output,finish);
    const int tasks = int(queries.size())*kv_heads;
#pragma omp parallel for schedule(dynamic,2)
    for (int task=0; task<tasks; ++task) {
        const int row=task/kv_heads, kh=task%kv_heads, head=kh*8;
        Head q[8];
        for (int h=0; h<8; ++h) q[h]=pack(queries[row].data()+(head+h)*stride);
        thread_local std::vector<Scores> scores;
        Scores denom;
        head8_i8mm(q,kv,start+row+1,kh,output[row].data()+head*dim,scores,denom);
        for (int h=0; h<8; ++h) finish(row,head+h);
    }
}

constexpr int vtile_limit = 32768;
// Four adjacent queries use the same V projection. Expand one 64 x 8
// strip once, keeping each query's own causal end and FP32 FMA order.
template <typename Rows, typename Finish>
inline void scan_vtile(const Rows &queries, int stride, const Cache &kv, int start,
                       Rows &output, Finish finish) {
    constexpr int batch=4, tile=64;
    const int n=int(queries.size());
    if (n<batch || start+n>vtile_limit)
        return scan_i8mm(queries,stride,kv,start,output,finish);
#pragma omp parallel for schedule(dynamic,1)
    for (int task=0; task<((n+batch-1)/batch)*kv_heads; ++task) {
        const int row=task/kv_heads*batch, kh=task%kv_heads, head=kh*8;
        const int count=std::min(batch,n-row), last=start+row+count;
        thread_local std::array<std::vector<Scores>,batch> prob;
        Scores denom[batch];
        float *dst[batch];
        for (int r=0; r<count; ++r) {
            Head q[8];
            for (int h=0; h<8; ++h) q[h]=pack(queries[row+r].data()+(head+h)*stride);
            head8_i8mm<true>(q,kv,start+row+r+1,kh,nullptr,prob[r],denom[r]);
            dst[r]=output[row+r].data()+head*dim;
            std::fill_n(dst[r],8*dim,0.f);
        }
        for (int t=0; t<last; t+=tile) {
            const int size=std::min(tile,last-t);
            for (int d=0; d<dim; d+=8) {
                alignas(64) float32x4_t strip[tile][2];
                for (int i=0; i<size; ++i) {
                    auto v=vmovl_s8(vld1_s8(kv.value_data(kh,t+i)+d));
                    strip[i][0]=vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
                    strip[i][1]=vcvtq_f32_s32(vmovl_high_s16(v));
                }
                for (int r=0; r<count; ++r) {
                    const int end=std::min(size,start+row+r+1-t);
                    if (end<=0) continue;
                    float32x4_t a[8][2];
                    for (int h=0; h<8; ++h) {
                        a[h][0]=vld1q_f32(dst[r]+h*dim+d);
                        a[h][1]=vld1q_f32(dst[r]+h*dim+d+4);
                    }
                    for (int i=0; i<end; ++i) {
                        const auto &s=prob[r][t+i];
                        #pragma clang loop unroll(full)
                        for (int h=0; h<8; ++h) {
                            a[h][0]=vfmaq_n_f32(a[h][0],strip[i][0],s[h]);
                            a[h][1]=vfmaq_n_f32(a[h][1],strip[i][1],s[h]);
                        }
                    }
                    for (int h=0; h<8; ++h) {
                        vst1q_f32(dst[r]+h*dim+d,a[h][0]);
                        vst1q_f32(dst[r]+h*dim+d+4,a[h][1]);
                    }
                }
            }
        }
        for (int r=0; r<count; ++r) for (int h=0; h<8; ++h) {
            float *v=dst[r]+h*dim;
            const float inv=1.f/denom[r][h];
            for (int d=0; d<dim; d+=4)
                vst1q_f32(v+d,vmulq_n_f32(vld1q_f32(v+d),inv));
            finish(row+r,head+h);
        }
    }
}

__attribute__((target("i8mm"), noinline))
inline void head8_i8mm_qsa(const Head (&q)[8], const Cache &kv, const int32_t *blocks, int n_blocks,
                           int tail_start, int tail_len, int kh, float *out,
                           std::vector<Scores> &scores, Scores &denom) {
    const int total = n_blocks * qsa::ratio + tail_len;
    if (int(scores.size()) < total) scores.resize(total);
    thread_local std::vector<int32_t> toks;
    if (int(toks.size()) < total) toks.resize(total);
    int idx = 0;
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int base = blocks[bi] * qsa::ratio;
        toks[idx++] = base;
        toks[idx++] = base + 1;
        toks[idx++] = base + 2;
        toks[idx++] = base + 3;
    }
    for (int u = 0; u < tail_len; ++u) toks[idx++] = tail_start + u;

    alignas(64) int8x16_t query[dim / 8][4];
    float scale[8], peak[8];
    denom.fill(0);
    for (int h = 0; h < 8; ++h) {
        scale[h] = q[h].scale * 0.0625f;
        peak[h] = -std::numeric_limits<float>::infinity();
    }
    for (int d = 0; d < dim; d += 8)
        for (int h = 0; h < 8; h += 2)
            query[d / 8][h / 2] = vcombine_s8(vld1_s8(q[h].data + d), vld1_s8(q[h + 1].data + d));

    int i = 0;
    for (; i + 8 <= total; i += 8) {
        const int8_t *kp[8];
        for (int u = 0; u < 8; ++u) kp[u] = kv.key_data(kh, toks[i + u]);
        if (i + 16 <= total) {
            __builtin_prefetch(kv.key_data(kh, toks[i + 8]), 0, 0);
            __builtin_prefetch(kv.key_data(kh, toks[i + 12]), 0, 0);
        }
        int32x4_t acc[4][4]{};
        for (int d = 0; d < dim; d += 8) {
#pragma clang loop unroll(full)
            for (int p = 0; p < 4; ++p) {
                const auto k = vcombine_s8(vld1_s8(kp[2 * p] + d),
                                           vld1_s8(kp[2 * p + 1] + d));
#pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    acc[p][j] = vmmlaq_s32(acc[p][j], k, query[d / 8][j]);
            }
        }
        for (int p = 0; p < 4; ++p) {
            const float ks0 = kv.key_scale(kh,toks[i + 2 * p]);
            const float ks1 = kv.key_scale(kh,toks[i + 2 * p + 1]);
            for (int j = 0; j < 4; ++j) {
                const auto a = vcvtq_f32_s32(acc[p][j]);
                const auto s = vld1_f32(scale + 2 * j);
                vst1_f32(scores[i + 2 * p].data() + 2 * j, vmul_f32(vget_low_f32(a), vmul_n_f32(s, ks0)));
                vst1_f32(scores[i + 2 * p + 1].data() + 2 * j, vmul_f32(vget_high_f32(a), vmul_n_f32(s, ks1)));
            }
        }
        for (int p = 0; p < 8; ++p)
            for (int h = 0; h < 8; ++h) peak[h] = std::max(peak[h], scores[i + p][h]);
    }
    for (; i < total; ++i) {
        for (int h = 0; h < 8; ++h) {
            int32x4_t dot{};
            for (int d = 0; d < dim; d += 16)
                dot = vdotq_s32(dot, vld1q_s8(kv.key_data(kh,toks[i]) + d), vld1q_s8(q[h].data + d));
            scores[i][h] = vaddvq_s32(dot) * (scale[h] * kv.key_scale(kh,toks[i]));
            peak[h] = std::max(peak[h], scores[i][h]);
        }
    }
    for (int t = 0; t < total; ++t) {
        const float vs = kv.value_scale(kh, toks[t]);
        for (int h = 0; h < 8; ++h) {
            const float d = scores[t][h] - peak[h];
            if (d < -88.0f) { scores[t][h] = 0.0f; continue; }
            const float p = std::exp(d);
            denom[h] += p;
            scores[t][h] = p * vs;
        }
    }
    // Shared 2-pass V accumulation when scanning 4..6 verify rows on the SAME KV head:
    // Actually each task currently handles 1 (row, kh). Instead, optimize head8_i8mm_qsa's
    // V loop to process 16 channels per inner pass (4 NEON regs/head? No, 8 heads x 2 = 16 regs,
    // plus unroll t by 2 and prefetch vptrs[t+4]!).
    float32x4_t y[8][dim / 4]{};
    const int8_t *vptrs[64];
    int active_t[64];
    for (int tile = 0; tile < total; tile += 64) {
        const int end = std::min(tile + 64, total);
        const int cnt = end - tile;
        int n_act = 0;
        for (int t = 0; t < cnt; ++t) {
            const auto &sc = scores[tile + t];
            const float32x4_t s03 = vld1q_f32(sc.data());
            const float32x4_t s47 = vld1q_f32(sc.data() + 4);
            if (vmaxvq_f32(vmaxq_f32(s03, s47)) == 0.0f) continue;
            const int8_t *vp = kv.value_data(kh, toks[tile + t]);
            vptrs[n_act] = vp;
            active_t[n_act] = tile + t;
            __builtin_prefetch(vp, 0, 0);
            __builtin_prefetch(vp + 128, 0, 0);
            ++n_act;
        }
        if (n_act == 0) continue;
        for (int d = 0; d < dim; d += 8) {
            float32x4_t a00 = y[0][d / 4], a01 = y[0][d / 4 + 1];
            float32x4_t a10 = y[1][d / 4], a11 = y[1][d / 4 + 1];
            float32x4_t a20 = y[2][d / 4], a21 = y[2][d / 4 + 1];
            float32x4_t a30 = y[3][d / 4], a31 = y[3][d / 4 + 1];
            float32x4_t a40 = y[4][d / 4], a41 = y[4][d / 4 + 1];
            float32x4_t a50 = y[5][d / 4], a51 = y[5][d / 4 + 1];
            float32x4_t a60 = y[6][d / 4], a61 = y[6][d / 4 + 1];
            float32x4_t a70 = y[7][d / 4], a71 = y[7][d / 4 + 1];
            for (int k = 0; k < n_act; ++k) {
                const auto &sc = scores[active_t[k]];
                const float32x4_t s03 = vld1q_f32(sc.data());
                const float32x4_t s47 = vld1q_f32(sc.data() + 4);
                const auto v = vmovl_s8(vld1_s8(vptrs[k] + d));
                const auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
                const auto hi = vcvtq_f32_s32(vmovl_high_s16(v));
                a00 = vfmaq_laneq_f32(a00, lo, s03, 0); a01 = vfmaq_laneq_f32(a01, hi, s03, 0);
                a10 = vfmaq_laneq_f32(a10, lo, s03, 1); a11 = vfmaq_laneq_f32(a11, hi, s03, 1);
                a20 = vfmaq_laneq_f32(a20, lo, s03, 2); a21 = vfmaq_laneq_f32(a21, hi, s03, 2);
                a30 = vfmaq_laneq_f32(a30, lo, s03, 3); a31 = vfmaq_laneq_f32(a31, hi, s03, 3);
                a40 = vfmaq_laneq_f32(a40, lo, s47, 0); a41 = vfmaq_laneq_f32(a41, hi, s47, 0);
                a50 = vfmaq_laneq_f32(a50, lo, s47, 1); a51 = vfmaq_laneq_f32(a51, hi, s47, 1);
                a60 = vfmaq_laneq_f32(a60, lo, s47, 2); a61 = vfmaq_laneq_f32(a61, hi, s47, 2);
                a70 = vfmaq_laneq_f32(a70, lo, s47, 3); a71 = vfmaq_laneq_f32(a71, hi, s47, 3);
            }
            y[0][d / 4] = a00; y[0][d / 4 + 1] = a01;
            y[1][d / 4] = a10; y[1][d / 4 + 1] = a11;
            y[2][d / 4] = a20; y[2][d / 4 + 1] = a21;
            y[3][d / 4] = a30; y[3][d / 4 + 1] = a31;
            y[4][d / 4] = a40; y[4][d / 4 + 1] = a41;
            y[5][d / 4] = a50; y[5][d / 4 + 1] = a51;
            y[6][d / 4] = a60; y[6][d / 4 + 1] = a61;
            y[7][d / 4] = a70; y[7][d / 4 + 1] = a71;
        }
    }
    for (int h = 0; h < 8; ++h) {
        const float inv = 1.f / denom[h];
        for (int d = 0; d < dim / 4; ++d)
            vst1q_f32(out + h * dim + d * 4, vmulq_n_f32(y[h][d], inv));
    }
}

template <typename Rows, typename Finish>
inline void scan_qsa_i8mm(const Rows &queries, int stride, const Cache &kv, int start,
                          const qsa::Selection *sels, Rows &output, Finish finish) {
    if (queries.size() == 1) {
        scan_qsa_decode(queries, stride, kv, start, sels, output, finish);
        return;
    }
    if (queries.size() <= 8 && !sels[0].dense && getenv("QSTREAM_QSA_PAIR_VERIFY")) {
        constexpr int groups = q_heads / 2;
#pragma omp parallel for schedule(static)
        for (int g = 0; g < int(queries.size()) * groups; ++g) {
            const int row = g / groups, head = 2 * (g % groups);
            const auto &sel = sels[row];
            const float *p = queries[row].data() + head * stride;
            const Head q[2] = {pack(p), pack(p + stride)};
            pair_qsa(q, kv, sel.blocks.data(), sel.n_blocks, sel.tail_start, sel.tail_len,
                     head / 8, output[row].data() + head * dim);
            finish(row, head);
            finish(row, head + 1);
        }
        return;
    }
    const int tasks = int(queries.size()) * kv_heads;
#pragma omp parallel for schedule(dynamic, 1)
    for (int task = 0; task < tasks; ++task) {
        // Interleave kh inside row, or row inside kh: putting row as inner loop (kh = task / nrows)
        // keeps adjacent verify rows' shared QSA KV blocks hot in L2 cache on the same core!
        const int nrows = int(queries.size());
        const int kh = task / nrows, row = task % nrows, head = kh * 8;
        Head q[8];
        for (int h = 0; h < 8; ++h) q[h] = pack(queries[row].data() + (head + h) * stride);
        thread_local std::vector<Scores> scores;
        Scores denom;
        if (sels[row].dense)
            head8_i8mm(q, kv, start + row + 1, kh, output[row].data() + head * dim, scores, denom);
        else
            head8_i8mm_qsa(q, kv, sels[row].blocks.data(), sels[row].n_blocks,
                           sels[row].tail_start, sels[row].tail_len, kh,
                           output[row].data() + head * dim, scores, denom);
        for (int h = 0; h < 8; ++h) finish(row, head + h);
    }
}
} // namespace q8_gqa
