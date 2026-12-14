// Replay deterministic float activations against real Q2 panels.
// The reference is two consecutive eight-row RPCs with the same route ranks.
#include "expert-layout.hpp"
#include "qstream.h"
#include "remote.h"
#include "rpcmem.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <vector>

static void require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        constexpr int slots = EXPERT_MAX_EDGES, bytes = slots * PANEL_EXPERT;
        int fd = open(argv[1], O_RDONLY);
        require(fd >= 0, "cannot open layer");
        auto weights = static_cast<unsigned char *>(rpcmem_alloc_def(bytes));
        require(weights != nullptr, "panel allocation");
        for (int id = 0; id < slots; ++id)
            read_expert(fd, id, weights + id * PANEL_EXPERT, nullptr, true);
        close(fd);
        remote_rpc_control_unsigned_module cfg{3, 1};
        require(!remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &cfg, sizeof cfg), "session");
        remote_handle64 h;
        require(!qstream_open(qstream_URI "&_dom=cdsp", &h), "open");
        require(!qstream_expert_options(h, 1, 1) && !qstream_panel_dma(h), "DMA queue");
        constexpr int flags = PANEL_PAIRDOT | PANEL_TRIPLES;
        std::vector<int> route(slots);
        std::vector<float> prob(slots), input(EXPERT_MAX_ROWS * HIDDEN);
        std::vector<float> ref(input.size()), out(input.size());
        for (int i = 0; i < int(input.size()); ++i)
            input[i] = (int((unsigned(i) * 2654435761u) >> 16) - 32768) / 16384.f;
        for (int i = 0; i < slots; ++i)
            prob[i] = (1 + (i % TOP)) / 36.f;
        auto call = [&](int start, int rows, float *dst) {
            return qstream_mapped_block(h, weights, bytes, PANEL_EXPERT, route.data() + start*TOP,
                rows*TOP, prob.data() + start*TOP, rows*TOP, input.data() + start*HIDDEN,
                rows*HIDDEN, dst + start*HIDDEN, rows*HIDDEN);
        };
        int passed = 0;
        for (int mode = 0; mode < 3; ++mode) {
            // Fully shared (split groups at eight), partially shared, 128 unique slots.
            for (int i = 0; i < slots; ++i)
                route[i] = mode == 0 ? (i + i/TOP) % TOP : mode == 1 ? (i * 7) % 31 : i;
            require(!qstream_panel_options(h, flags, 1), "reference options");
            require(!call(0, 8, ref.data()) && !call(8, 8, ref.data()), "reference RPC");
            for (int serial = 0; serial < 2; ++serial) {
                require(!qstream_panel_options(h, flags | (serial ? PANEL_SERIAL_PAIR : 0), 1), "options");
                double worst = 0;
                for (int rows = 9; rows <= EXPERT_MAX_ROWS; ++rows) {
                    std::fill(out.begin(), out.end(), NAN);
                    require(!call(0, rows, out.data()), "wide RPC");
                    double norm = 0, diff = 0;
                    for (int i = 0; i < rows * HIDDEN; ++i) {
                        double delta = double(out[i]) - ref[i];
                        norm += double(ref[i]) * ref[i];
                        diff += delta * delta;
                    }
                    require(std::isfinite(diff) && std::isfinite(norm) && norm > 0, "nonfinite or empty");
                    worst = std::max(worst, std::sqrt(diff / norm));
                    ++passed;
                }
                printf("pattern=%d serial=%d rows=9..16 max_relative_l2=%.10g\n", mode, serial, worst);
                require(worst < 1.e-5, "wide output differs");
            }
        }
        require(!qstream_panel_options(h, flags, 1), "negative test options");
        route[127] = route[126];
        require(call(0, 16, out.data()) != 0, "duplicate expert accepted");
        route[127] = slots;
        require(call(0, 16, out.data()) != 0, "out-of-range slot accepted");
        // The compact backend uses global slot IDs, outside the FD slot domain.
        std::vector<unsigned char> zeros(TOP * EXPERT_BYTES, 0);
        int global[TOP];
        for (int i = 0; i < TOP; ++i) global[i] = 4096 - TOP + i;
        require(!qstream_block(h, zeros.data(), int(zeros.size()), global, TOP, global, TOP,
                               prob.data(), TOP, input.data(), HIDDEN, out.data(), HIDDEN),
                "packed high slots rejected");
        for (int i = 0; i < HIDDEN; ++i) require(out[i] == 0.f, "packed output");
        printf("packed_slots=4088..4095 passed\n");
        require(!qstream_close(h), "close");
        rpcmem_free(weights);
        printf("passed=%d rejected=2\n", passed);
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
