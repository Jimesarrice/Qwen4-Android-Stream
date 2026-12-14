#include "expert-layout.hpp"
#include "qstream.h"
#include "remote.h"
#include "rpcmem.h"
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <fcntl.h>
#include <vector>

static double error(const float *a, const float *b, int n) {
    double sum = 0, diff = 0;
    for (int i = 0; i < n; ++i) {
        diff += double(a[i] - b[i]) * (a[i] - b[i]);
        sum += double(b[i]) * b[i];
    }
    return sqrt(diff / std::max(sum, 1.e-30));
}
int main(int argc, char **argv) {
    if (argc != 4)
        return 2;
    try {
        int fd = open(argv[1], O_RDONLY);
        FILE *in = fopen(argv[2], "rb"), *routes = fopen(argv[3], "r");
        constexpr int max_rows = 8;
        std::vector<float> x(max_rows * HIDDEN), scalar(x.size()), grouped(x.size()), aligned(x.size());
        if (fd < 0 || !in || !routes || fread(x.data(), sizeof(float), HIDDEN, in) != HIDDEN)
            return 2;
        fclose(in);
        for (int r = 1; r < max_rows; ++r)
            for (int i = 0; i < HIDDEN; ++i)
                x[r * HIDDEN + i] = -0.75f * x[(i + 17 * r) % HIDDEN];
        std::vector<float> coeff(max_rows * TOP);
        std::vector<int> route(max_rows * TOP);
        unsigned char *original = (unsigned char *)rpcmem_alloc_def(TOP * EXPERT_BYTES);
        unsigned char *panels = (unsigned char *)rpcmem_alloc_def(TOP * PANEL_EXPERT);
        if (!original || !panels)
            return 3;
        for (int j = 0; j < TOP; ++j) {
            int id;
            if (fscanf(routes, "%d %f", &id, &coeff[j]) != 2 || (unsigned)id >= EXPERTS)
                return 2;
            read_expert(fd, id, original + j * EXPERT_BYTES, nullptr, false);
            repack_expert_panels(original + j * EXPERT_BYTES, panels + j * PANEL_EXPERT);
            for (int r = 0; r < max_rows; ++r) {
                route[r * TOP + j] = j;
                coeff[r * TOP + j] = coeff[j];
            }
        }
        fclose(routes);
        close(fd);
        remote_rpc_control_unsigned_module cfg{3, 1};
        if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &cfg, sizeof(cfg)))
            return 3;
        remote_handle64 h;
        if (qstream_open(qstream_URI "&_dom=cdsp", &h))
            return 3;
        for (int r = 0; r < max_rows; ++r) {
            if (qstream_packed(h, original, EXPERT_BYTES, original + EXPERT_BYTES, EXPERT_BYTES,
                               original + 2 * EXPERT_BYTES, EXPERT_BYTES, original + 3 * EXPERT_BYTES,
                               EXPERT_BYTES, original + 4 * EXPERT_BYTES, EXPERT_BYTES,
                               original + 5 * EXPERT_BYTES, EXPERT_BYTES, original + 6 * EXPERT_BYTES,
                               EXPERT_BYTES, original + 7 * EXPERT_BYTES, EXPERT_BYTES, coeff.data() + TOP * r,
                               TOP, x.data() + HIDDEN * r, HIDDEN, scalar.data() + HIDDEN * r, HIDDEN))
                return 3;
        }
        auto group = [&](unsigned char *weights, int stride, std::vector<float> &out, int rows) {
            return qstream_mapped_block(h, weights, TOP * stride, stride, route.data(), rows * TOP,
                                        coeff.data(), rows * TOP, x.data(), rows * HIDDEN, out.data(), rows * HIDDEN);
        };
        const int flags = (getenv("QSTREAM_PANEL_PAIRDOT") ? PANEL_PAIRDOT : 0) |
                          (getenv("QSTREAM_PANEL_TRIPLES") ? PANEL_TRIPLES : 0);
        if (qstream_panel_options(h, flags, 0)) return 3;
        bool passed = true;
        for (int rows = 1; rows <= max_rows; ++rows) {
            if (group(original, EXPERT_BYTES, grouped, rows) || group(panels, PANEL_EXPERT, aligned, rows))
                return 3;
            int power[4];
            int64 before[3], after[3];
            std::vector<int64> samples;
            for (int repeat = 0; repeat < 7; ++repeat) {
                if (qstream_stats(h, power, 4, before, 3) || group(panels, PANEL_EXPERT, aligned, rows) ||
                    qstream_stats(h, power, 4, after, 3))
                    return 3;
                samples.push_back(after[2] - before[2]);
            }
            std::sort(samples.begin(), samples.end());
            double a = error(grouped.data(), scalar.data(), rows * HIDDEN);
            double b = error(aligned.data(), scalar.data(), rows * HIDDEN);
            printf("rows=%d grouped_relative_l2=%.9g aligned_relative_l2=%.9g dsp_median_us=%lld\n",
                   rows, a, b, (long long)samples[samples.size()/2]);
            passed = passed && a < 1.e-5 && b < 1.e-5;
        }
        qstream_close(h);
        rpcmem_free(panels);
        rpcmem_free(original);
        return !passed;
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
