#include "gqa.hpp"
#include "gqa-tiled.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <stdexcept>

using Row = std::vector<float>;
using Rows = std::vector<Row>;
using Clock = std::chrono::steady_clock;
static std::mt19937 rng(887);
static void randomize(Row &v) {
    for (auto &x : v) x = float(int(rng() >> 8) - 8388608) / 8388608.f;
}
static volatile float sink;
static void test(int n, int rows, int stride, bool extreme, int repeats) {
    int start = n - rows;
    Row k(size_t(n) * 512), v(k.size());
    randomize(k); randomize(v);
    Rows q(rows, Row(16 * stride)), ref(rows, Row(4096)), got = ref;
    for (auto &row : q) randomize(row);
    if (extreme) {
        // Cross-tile peak jumps by more than an FP32 exponent range.
        for (auto &row : q) std::fill(row.begin(), row.end(), 4.f);
        for (int i = 0; i < n; ++i)
            std::fill_n(k.data() + i * 512, 512, float(i / 32 - 2) * 10.f);
    }
    auto run = [&](bool tiled) {
        auto before = Clock::now();
        if (tiled) {
            auto finish = [](int, int) {};
            if (rows == 1) tiled_gqa::scan<2>(q, stride, k.data(), v.data(), start, got, finish);
            else tiled_gqa::scan<4>(q, stride, k.data(), v.data(), start, got, finish);
        } else {
            for (int r = 0; r < rows; ++r) {
                std::fill(ref[r].begin(), ref[r].end(), 0.f);
#pragma omp parallel for schedule(static)
                for (int h = 0; h < 16; ++h)
                    gqa_head(q[r].data() + h * stride, k.data(), v.data(), start + r + 1, h,
                             ref[r].data() + h * 256);
            }
        }
        auto after = Clock::now();
        for (auto &row : tiled ? got : ref) sink = std::accumulate(row.begin(), row.end(), 0.f);
        return std::chrono::duration<double, std::milli>(after - before).count();
    };
    run(false); run(true);
    Row samples[2];
    for (int i = 0; i < repeats; ++i) {
        for (int j = 0; j < 2; ++j) {
            int path = (i + j) % 2;
            samples[path].push_back(run(path));
        }
    }
    double max_abs = 0, err = 0, base = 0;
    for (int r = 0; r < rows; ++r) for (int j = 0; j < 4096; ++j) {
        double d = double(got[r][j]) - ref[r][j];
        if (!std::isfinite(d)) throw std::runtime_error("non-finite output");
        max_abs = std::max(max_abs, std::abs(d)); err += d*d; base += double(ref[r][j])*ref[r][j];
    }
    double rel = std::sqrt(err / base);
    if (max_abs > 1e-5 || rel > 1e-4) throw std::runtime_error("output mismatch");
    if (rows > 1) {
        Row first = got[0];
        std::fill(k.begin() + (start + 1) * 512, k.end(), 12.f);
        std::fill(v.begin() + (start + 1) * 512, v.end(), 77.f);
        run(true);
        if (first != got[0]) throw std::runtime_error("causal leak");
    }
    if (repeats) {
        for (auto &a : samples) std::sort(a.begin(), a.end());
        float a = samples[0][repeats/2], b = samples[1][repeats/2];
        printf("n=%d rows=%d stride=%d max_abs=%.3g rel_l2=%.3g ref_ms=%.4f tiled_ms=%.4f speedup=%.2f\n",
               n, rows, stride, max_abs, rel, a, b, a/b);
        fflush(stdout);
    }
}
int main() {
    for (int n : {1, 2, 7, 8, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511}) {
        test(n, 1, 256, false, 0);
        test(n, std::min(n, 8), 512, false, 0);
    }
    test(103, 8, 512, true, 0);
    for (int n : {128, 2048, 65536, 131072}) {
        test(n, 1, 512, false, 5);
        test(n, 8, 512, false, 5);
    }
    puts("PASS");
}
