#pragma once
// Dense Q2_K matrices reused by HC and the shared expert. Each 16-column
// cell has four output channels in the lane order of an Arm SDOT.
struct alignas(16) DenseCell {
    int8x16_t coefficients[4];
    float32x4_t scale, bias;
};
class CpuPanels {
    std::map<const void *, std::vector<DenseCell>> weights;
    size_t allocated = 0;
    const std::vector<DenseCell> &prepare(const Tensor &t) {
        auto [entry, inserted] = weights.try_emplace(t.data);
        if (!inserted)
            return entry->second;
        auto &packed = entry->second;
        int groups = t.cols / 16;
        packed.resize(size_t(t.rows / 4) * groups);
        allocated += packed.size() * sizeof(DenseCell);
#pragma omp parallel for schedule(static)
        for (int row = 0; row < t.rows; row += 4) {
            for (int g = 0; g < groups; ++g) {
                auto &cell = packed[size_t(row / 4) * groups + g];
                int8_t layout[4][16];
                float scales[4], bias[4];
                for (int lane = 0; lane < 4; ++lane) {
                    auto p = t.data + (row + lane) * t.stride() + g / 16 * 84;
                    int sub = g % 16;
                    scales[lane] = half_at(p + 80) * (p[sub] & 15);
                    bias[lane] = -half_at(p + 82) * (p[sub] >> 4);
                    const uint8_t *q = p + 16 + 32 * (sub / 8) + 16 * (sub % 2);
                    for (int i = 0; i < 16; ++i)
                        layout[i / 4][4 * lane + i % 4] = (q[i] >> (2 * (sub / 2 % 4))) & 3;
                }
                for (int i = 0; i < 4; ++i)
                    cell.coefficients[i] = vld1q_s8(layout[i]);
                cell.scale = vld1q_f32(scales);
                cell.bias = vld1q_f32(bias);
            }
        }
        return packed;
    }

  public:
    ~CpuPanels() { fprintf(stderr, "dense_panel_bytes=%zu\n", allocated); }
    void project(const Tensor &t, const std::vector<Activation> &a, std::vector<Vec> &y) {
        const auto &packed = prepare(t);
        int n = int(a.size()), groups = t.cols / 16;
#pragma omp parallel for schedule(static)
        for (int row = 0; row < t.rows; row += 4) {
            float32x4_t acc[8] = {};
            const auto *cell = &packed[size_t(row / 4) * groups];
            for (int g = 0; g < groups; ++g, ++cell) {
                for (int r = 0; r < n; ++r) {
                    int8x16_t x = vld1q_s8(&a[r].bytes[g * 16]);
                    auto dot = vdotq_laneq_s32(vdupq_n_s32(0), cell->coefficients[0], x, 0);
                    dot = vdotq_laneq_s32(dot, cell->coefficients[1], x, 1);
                    dot = vdotq_laneq_s32(dot, cell->coefficients[2], x, 2);
                    dot = vdotq_laneq_s32(dot, cell->coefficients[3], x, 3);
                    auto v =
                        vfmaq_f32(vmulq_n_f32(cell->bias, a[r].sums[g]), cell->scale, vcvtq_f32_s32(dot));
                    acc[r] = vfmaq_n_f32(acc[r], v, a[r].scales[g / 2]);
                }
            }
            for (int r = 0; r < n; ++r)
                vst1q_f32(&y[r][row], acc[r]);
        }
    }
};
inline CpuPanels *cpu_panels = nullptr;
inline bool has_cpu_panel(const Tensor &t) {
    return cpu_panels && t.kind == 10 && t.rows >= 64 && t.rows % 4 == 0;
}
inline Vec panel_row(const Tensor &t, Activation a) {
    std::vector<Activation> input;
    input.emplace_back(std::move(a));
    std::vector<Vec> y(1, Vec(t.rows));
    cpu_panels->project(t, input, y);
    return std::move(y[0]);
}
