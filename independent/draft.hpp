#pragma once
#include "batch.hpp"
#include <array>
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

// Five-layer DFlash2 decoder. Only accepted target features enter the prefix.
class Draft {
    using Rows = std::vector<Vec>;
    using Name = std::string;
    struct KV {
        Vec k, v;
    };
    std::array<KV, 5> prefix;
    std::map<Name, Tensor> weights;
    size_t bytes = 0;
    const uint8_t *mapping = nullptr;
    int length = 0;
    const Tensor &embed, &head;
    FourRowQ4 *batch_head = nullptr;
    const bool batch_attn = getenv("QSTREAM_BATCH_DRAFT_ATTN") != nullptr;
    const bool pack_draft = getenv("QSTREAM_PACK_DRAFT") != nullptr;
    const bool profile = getenv("QSTREAM_TIMING") != nullptr;
    const bool record_path = profile || getenv("QSTREAM_TRACE_DRAFT") != nullptr;
    DenseQ4Cache packed;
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
        if (pack_draft && w.kind == 2 && !(w.rows % 4) && !(w.cols % 32))
            return packed.run(w, x);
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
    // All DFlash candidates see the entire local block. Read the committed
    // prefix in place, then the temporary suffix, in the original score order.
    static void attend_head(const Vec &query, int h, const KV &base, const KV &suffix, Vec &y) {
        auto q = query.data() + h * 128;
        const size_t offset = (h / 8) * 128;
        Vec score((base.k.size() + suffix.k.size()) / 256);
        size_t i = 0;
        for (auto seg : {&base, &suffix})
            for (size_t k = 0; k < seg->k.size(); k += 256)
                score[i++] = std::inner_product(q, q + 128, seg->k.data() + k + offset, 0.f) * 0.08838834765f;
        float max = *std::max_element(score.begin(), score.end()), den = 0;
        for (auto &s : score) {
            s = std::exp(s - max);
            den += s;
        }
        i = 0;
        for (auto seg : {&base, &suffix})
            for (size_t k = 0; k < seg->v.size(); k += 256) {
                float prob = score[i++] / den;
                for (int j = 0; j < 128; ++j)
                    y[h * 128 + j] += prob * seg->v[k + offset + j];
            }
    }

  public:
    std::array<int, 5> layers;
    void set_batch_head(FourRowQ4 *w) { batch_head = w; }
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
        if (size != bytes || count != 81)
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
            weights.emplace(name, w);
        }
        for (int &v : layers)
            if (!(in >> v) || v < 0 || v >= 40)
                throw std::runtime_error("draft taps");
    }
    ~Draft() { munmap((void *)mapping, bytes); }
    void stats(const char *phase) const {
        fprintf(stderr, "%s draft_detail_s qkv=%.6f attention=%.6f output=%.6f ffn=%.6f head=%.6f selector=%.6f commit=%.6f\n",
                phase, times.qkv, times.attention, times.output, times.ffn, times.head, times.selector, times.commit);
        print_path();
    }
    void print_path() const {
        if (!trace.empty()) {
            fprintf(stderr, "draft_path");
            for (int id : trace) fprintf(stderr, " %d", id);
            fprintf(stderr, "\n");
        }
    }
    void commit(const Vec &features) {
        auto begin = stamp();
        Vec x = project("fc", features);
        normalize(x, "enc.output_norm", 2048);
        for (int l = 0; l < 5; ++l) {
            Name p = "blk." + std::to_string(l) + ".";
            auto k = project(p + "attn_k", x);
            normalize(k, p + "attn_k_norm", 128);
            rotate(k, length);
            append(prefix[l].k, k);
            append(prefix[l].v, project(p + "attn_v", x));
        }
        ++length;
        mark(begin, times.commit);
    }
    std::vector<int> propose(int anchor, int count) {
        auto begin = stamp();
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
            if (batch_attn) {
                cache.k.reserve(z.size() * 256);
                cache.v.reserve(z.size() * 256);
                keys = matrix(p + "attn_k", z);
                values = matrix(p + "attn_v", z);
            } else cache = prefix[l];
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
#pragma omp parallel for schedule(static)
                for (int task = 0; task < int(q.size()) * 16; ++task) {
                    int r = task / 16;
                    attend_head(q[r], task % 16, prefix[l], cache, attended[r]);
                }
                mark(begin, times.attention);
                z = matrix(p + "attn_output", attended);
            } else {
                const KV empty;
                for (int r = 0; r <= count; ++r) {
                    Vec y(2048);
#pragma omp parallel for schedule(static)
                    for (int h = 0; h < 16; ++h) attend_head(q[r], h, empty, cache, y);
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
        std::vector<int> path;
        int prev = anchor;
        Rows logits_batch;
        for (int r = 1; r <= count; ++r) normalize(h[r], "output_norm", 2048);
        if (batch_head) {
            Rows candidates(h.begin() + 1, h.begin() + count + 1);
            logits_batch = batch_head->project(head, candidates);
        }
        for (int r = 1; r <= count; ++r) {
            Vec logits = batch_head ? std::move(logits_batch[r - 1]) : head.project(h[r]);
            mark(begin, times.head);
            std::vector<int> ids(logits.size());
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin() + 16, ids.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            Vec gate = project("selector_hidden", h[r]), pred = t("selector_predecessor.weight").row(prev);
            for (int j = 0; j < 256; ++j)
                gate[j] *= pred[j];
            float best = -INFINITY;
            int choice = ids[0];
            for (int j = 0; j < 16; ++j) {
                int id = ids[j];
                Vec successor = t("selector_successor.weight").row(id);
                float score = std::inner_product(gate.begin(), gate.end(), successor.begin(), logits[id]);
                if (score > best) {
                    best = score;
                    choice = id;
                }
            }
            path.push_back(choice);
            prev = choice;
            mark(begin, times.selector);
        }
        if (record_path) {
            trace.push_back(-count);
            trace.insert(trace.end(), path.begin(), path.end());
        }
        return path;
    }
};
