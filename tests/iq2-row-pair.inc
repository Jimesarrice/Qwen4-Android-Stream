/* Input width and row format are checked at the MUL_MAT_ID call site. */
static inline int8x8_t q4_pair_codes(uint8_t grid, unsigned signs) {
    return vmul_s8(vld1_s8((const int8_t *)(iq2xxs_grid + grid)),
                   vld1_s8(keven_signs_q2xs + 8 * (signs & 127)));
}

static inline int32x4_t q4_pair_group(int32x4_t sum, const uint8_t *p,
                                      int8x16_t low, int8x16_t high) {
    uint32_t m;
    memcpy(&m, p + 4, sizeof(m));
    int8x16_t a = vcombine_s8(q4_pair_codes(p[0], m), q4_pair_codes(p[1], m >> 7));
    int8x16_t b = vcombine_s8(q4_pair_codes(p[2], m >> 14), q4_pair_codes(p[3], m >> 21));
    int32x4_t dot = vdotq_s32(vdupq_n_s32(0), a, low);
    return vmlaq_n_s32(sum, vdotq_s32(dot, b, high), 1 + 2 * (m >> 28));
}

void q4_iq2_row_pair(int n, float *out, const void *weights, size_t stride, const void *activation) {
    const block_iq2_xxs *first = weights;
    const block_iq2_xxs *second = (const void *)((const char *)weights + stride);
    const block_q8_K *y = activation;
    float a = 0, b = 0;
    for (int i = 0; i < n / QK_K; ++i) {
        int32x4_t da = vdupq_n_s32(0), db = vdupq_n_s32(0);
        for (int g = 0; g < QK_K / 32; ++g) {
            const int8_t *v = y[i].qs + 32 * g;
            int8x16_t low = vld1q_s8(v), high = vld1q_s8(v + 16);
            da = q4_pair_group(da, (const uint8_t *)first[i].qs + 8*g, low, high);
            db = q4_pair_group(db, (const uint8_t *)second[i].qs + 8*g, low, high);
        }
        a += (GGML_CPU_FP16_TO_FP32(first[i].d) * y[i].d) * (0.5f * vaddvq_s32(da));
        b += (GGML_CPU_FP16_TO_FP32(second[i].d) * y[i].d) * (0.5f * vaddvq_s32(db));
    }
    out[0] = 0.25f * a;
    out[1] = 0.25f * b;
}
