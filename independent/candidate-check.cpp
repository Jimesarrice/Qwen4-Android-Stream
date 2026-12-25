#include "candidate-block.hpp"
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>

// Compare every output element with the generic batch kernel at each supported
// width, including a zero activation and partially occupied SIMD tiles.
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream index(argv[2]);
    size_t length, count;
    if (!(index >> length >> count))
        return 2;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0)
        return 2;
    auto data = static_cast<const uint8_t *>(mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0));
    close(fd);
    if (data == MAP_FAILED)
        return 2;
    omp_set_num_threads(6);
    projection_i8mm = getenv("QSTREAM_Q4_I8MM") != nullptr;
    if (projection_i8mm && !has_i8mm()) return 2;
    parallel_pack = getenv("QSTREAM_PARALLEL_PACK") != nullptr;
    q2_tiles = getenv("QSTREAM_Q2_TILES") != nullptr;
    projection_weight = 125;
    route_tiles = true;
    direct_pairs = getenv("QSTREAM_DIRECT_PAIRS") != nullptr;
    // Test both selector embedding lookup and selector_hidden dot products.
    // Exact binary fractions make the scalar reference unambiguous.
    uint8_t raw[4 * 34]{};
    Vec ramp(64);
    for (int b = 0; b < 4; ++b) {
        const __fp16 d = (b + 1) / 8.f;
        memcpy(raw + 34 * b, &d, 2);
        for (int j = 0; j < 32; ++j) {
            raw[34 * b + 2 + j] = uint8_t(128 + j * 17 + b * 11);
            ramp[(b % 2) * 32 + j] = (j == 0 ? -127.f : j - 12.f) * (1 + b % 2);
        }
    }
    Tensor selector{64, 2, 8, raw};
    auto dots = selector.project(ramp);
    for (int r = 0; r < 2; ++r) {
        auto decoded = selector.row(r);
        float expected = 0;
        for (int j = 0; j < 64; ++j) {
            const int b = 2 * r + j / 32;
            float w = ((j % 32 * 17 + b * 11) % 256 - 128) * ((b + 1) / 8.f);
            if (decoded[j] != w) return 1;
            expected += w * ramp[j];
        }
        if (dots[r] != expected) return 1;
    }
    printf("selector_q8 rows=2 cols=64 different=0\n");
    Tensor down{}, inject{}, up{};
    std::vector<Tensor> wide;
    int checked = 0;
    for (size_t i = 0; i < count; ++i) {
        std::string name;
        int cols, rows, kind;
        size_t off;
        if (!(index >> name >> cols >> rows >> kind >> off))
            return 2;
        if (name == "blk.0.ffn_gate_inp.weight") {
            Tensor gate{cols, rows, kind, data + off};
            wide.push_back(gate);
            BatchRows x;
            for (int n = 1; n <= 8; ++n) {
                x.emplace_back(cols);
                for (int j = 0; j < cols && n > 1; ++j)
                    x.back()[j] = float((j * 67 + n * 91 + j / n) % 271 - 135) / (n + .75f);
                if (project_rows(gate, x) != route_projection(gate, x)) return 1;
            }
            if (route_tile_calls.load() != 3) return 1;
            printf("router widths=1..8 rows=%d different=0 tiles=3\n", rows);
        }
        if (name == "output.weight" && projection_i8mm) {
            Tensor head{cols, 516, kind, data + off};
            FourRowQ4 control, paired, partial;
            BatchRows features;
            for (int n = 1; n <= 8; ++n) {
                features.emplace_back(cols);
                for (int j = 0; j < cols && n > 1; ++j)
                    features.back()[j] = float((j * 29 + n * 7 + j / n) % 277 - 138) / (n + .5f);
                packed_i8mm = false;
                auto expected = control.project(head, features);
                auto tokens = control.predict(head, features);
                if (n == 1) {
                    partial.prepare_prefix(head, 13, 40);
                    if (partial.packed_rows() != 164 || partial.project(head, features) != expected ||
                        partial.pack_calls() != 2 || partial.packed_rows() != head.rows) return 1;
                } else if (partial.project(head, features) != expected) return 1;
                packed_i8mm = true;
                if (n == 1) {
                    for (int i = 1; i <= 40; ++i) paired.prepare_prefix(head, i, 40);
                    if (paired.pack_calls() != 40 || paired.packed_rows() != head.rows) return 1;
                }
                if (expected != paired.project(head, features) || tokens != paired.predict(head, features)) return 1;
            }
            if (packed_predictions.load() != 8 || packed_matrices.load() != 8) return 1;
            printf("head_pack segments=40 partial=13/40 fallback=ok\n");
            printf("packed_i8mm widths=1..8 rows=516 different=0 predictions=8 matrices=8\n");
        }
        if (name != "blk.0.hc_attn_down.weight" && name != "blk.0.hc_attn_up.weight" &&
            name != "blk.0.hc_attn_inject.weight" && name != "blk.0.attn_qkv.weight")
            continue;
        if (name == "blk.0.hc_attn_down.weight") down = {cols, rows, kind, data + off};
        if (name == "blk.0.hc_attn_inject.weight") inject = {cols, rows, kind, data + off};
        if (name == "blk.0.hc_attn_up.weight") up = {cols, rows, kind, data + off};
        Tensor w{cols, std::min(rows, kind == 2 && projection_i8mm ? 258 : 97), kind, data + off};
        BatchRows x;
        wide.push_back(w);
        int differences = 0;
        float worst = 0;
        for (int n = 1; n <= 8; ++n) {
            x.emplace_back(cols);
            for (int j = 0; j < cols && n > 1; ++j)
                x.back()[j] = float((j * 53 + n * 71 + j / n * 89) % 257 - 128) / (n + 0.25f);
            auto reference = project_rows(w, x), actual = CandidateBlockInput(x, uses_pairs(w)).project(w);
            for (int r = 0; r < n; ++r)
                for (int k = 0; k < w.rows; ++k) {
                    float delta = std::abs(actual[r][k] - reference[r][k]);
                    if (!std::isfinite(delta))
                        return 1;
                    differences += actual[r][k] != reference[r][k];
                    worst = std::max(worst, delta);
                }
        }
        printf("%s widths=1..8 rows=%d different=%d max_abs=%g\n", name.c_str(), w.rows, differences, worst);
        if (differences)
            return 1;
        ++checked;
    }
    printf("block_pack inputs=%zu q2=%zu\n", pack_calls.load(), q2_tile_calls.load());
    if (pack_calls.load() != (parallel_pack ? 32u : 0u) || q2_tile_calls.load() != (q2_tiles ? 24u : 0u)) return 1;
    printf("direct_pairs=%zu\n", direct_pair_calls.load());
    if (route_tile_calls.load() != 3 || direct_pair_calls.load() != (parallel_pack && direct_pairs && projection_i8mm ? 8u : 0u)) return 1;
    printf("i8mm_calls=%zu\n", i8mm_calls.load());
    if (checked != 4 || wide.size() != 5 || (projection_i8mm && packed_predictions.load() != 8) ||
        i8mm_calls.load() != (projection_i8mm ? 8u : 0u)) return 2;
    if (q2_tiles) {
        BatchRows z;
        for (int n = 1; n <= 8; ++n) {
            z.emplace_back(8192);
            for (int j = 0; j < 8192 && n > 1; ++j)
                z.back()[j] = float((j * 53 + n * 71 + j / n * 89) % 257 - 128) / (n + .25f);
            CandidateBlockInput input(z);
            auto low = input.project(down), ref = input.project(inject);
            for (auto &r : low) for (auto &v : r) v = silu(v * .25f);
            for (auto &r : ref) for (auto &v : r) v = 2 * sigmoid(v * .25f);
            BatchRows inj;
            auto fused = input.hc_down(down, inject, inj);
            if (fused != low || inj != ref) return 1;
            auto gate = CandidateBlockInput(low).project(up);
            BatchRows expected(n, Vec(2048));
            for (int i = 0; i < n; ++i) for (int j = 0; j < 8192; ++j)
                expected[i][j%2048] += .25f * z[i][j] * sigmoid(gate[i][j]);
            CandidateBlockInput packed(fused);
            auto actual = n <= 4 ? packed.hc_gate<1>(up, z) : packed.hc_gate<2>(up, z);
            if (expected != actual) return 1;
        }
        printf("fused_hc widths=1..8 down=256 inject=4 gate=8192 different=0\n");
        if (parallel_pack) {
            for (int n : {128, 136, 512, 1024}) {
                while (int(z.size()) < n) {
                    int i = int(z.size());
                    z.emplace_back(8192);
                    for (int j = 0; j < 8192; ++j)
                        z.back()[j] = float((j * 73 + i * 89 + j / i) % 271 - 135) / (i + .75f);
                }
                LayerInput input(z);
                auto low = input.project(down), ref = input.project(inject);
                for (auto &r : low) for (auto &v : r) v = silu(v * .25f);
                for (auto &r : ref) for (auto &v : r) v = 2 * sigmoid(v * .25f);
                auto gate = LayerInput(low).project(up);
                BatchRows inj;
                auto actual = CandidateBlockInput::hc_prefill(down, inject, up, z, inj);
                if (inj != ref) return 1;
                for (int i = 0; i < n; ++i) {
                    Vec expected(2048);
                    for (int j = 0; j < 8192; ++j)
                        expected[j%2048] += .25f * z[i][j] * sigmoid(gate[i][j]);
                    if (actual[i] != expected) return 1;
                }
                printf("hc_prefill rows=%d out=2048 inject=4 different=0\n", n);
            }
        }
    }
    reuse_q4_rows = true;
    reuse_q2_rows = true;
    for (const auto &w : wide) {
        BatchRows rows;
        for (int width : {9, 16, 17, 77, 84, 128}) {
            while (int(rows.size()) < width) {
                int i = int(rows.size());
                rows.emplace_back(w.cols);
                for (int j = 0; i && j < w.cols; ++j)
                    rows.back()[j] = float((j * 29 + i * 41 + j / i) % 277 - 138) / (i + .5f);
            }
            auto actual = w.kind == 0 ? route_projection(w, rows) : LayerInput(rows, uses_pairs(w)).project(w);
            if (actual != project_rows(w, rows)) {
                fprintf(stderr, "wide mismatch type=%d width=%d cols=%d\n", w.kind, width, w.cols);
                return 1;
            }
        }
    }
    printf("wide widths=9,16,17,77,84,128 tensors=%zu different=0\n", wide.size());
    printf("layer_teams q4=%zu q2=%zu saved=%zu\n", reuse_q4_teams.load(), reuse_q2_teams.load(), reuse_saved_teams.load());
    if ((projection_i8mm && !reuse_q4_teams.load()) || (q2_tiles && !reuse_q2_teams.load())) return 1;
    munmap(const_cast<uint8_t *>(data), length);
    return 0;
}
