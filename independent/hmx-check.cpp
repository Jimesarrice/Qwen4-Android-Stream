#include "math.hpp"
#include "hmx.hpp"
#include <fstream>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    const int k = 2048, n = 64, rows = 6;
    std::vector<uint8_t> data(k / 32 * 18 * n);
    std::ifstream f(argv[1], std::ios::binary), inp(argv[2], std::ios::binary);
    if (!f.read((char *)data.data(), data.size()))
        return 2;
    std::vector<Vec> x(rows, Vec(k));
    if (!inp.read((char *)x[0].data(), k * 4))
        return 2;
    for (int r = 1; r < rows; ++r)
        for (int j = 0; j < k; ++j)
            x[r][j] = x[0][(j + 9 * r) % k];
    remote_rpc_control_unsigned_module cfg{3, 1};
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &cfg, sizeof cfg))
        return 2;
    remote_handle64 h;
    if (qstream_open(qstream_URI "&_dom=cdsp", &h))
        return 2;
    Tensor t{k, n, 2, data.data()};
    int status = 0;
    try {
        HmxProjection dsp(h);
        auto y = dsp.run(t, x);
        for (int r = 0; r < rows; ++r) {
            double err = 0, energy = 0;
            for (int j = 0; j < n; ++j) {
                auto w = t.row(j);
                double ref = 0;
                for (int c = 0; c < k; ++c)
                    ref += double(w[c]) * x[r][c];
                if (r < 2 && (j < 4 || j == 32))
                    printf("r%d c%d ref=%.6f hmx=%.6f\n", r, j, ref, y[r][j]);
                err += std::pow(ref - y[r][j], 2);
                energy += ref * ref;
            }
            double rel = energy ? std::sqrt(err / energy) : std::sqrt(err);
            printf("row=%d rel_l2=%.6f\n", r, rel);
            if (!(rel < 0.005))
                status = 1;
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        status = 1;
    }
    qstream_close(h);
    return status;
}
