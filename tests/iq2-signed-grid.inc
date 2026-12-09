/* Included in the private ARM backend, after the two upstream IQ tables. */
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static int q4_iqdot_integer_enabled;
static int q4_iqdot_enabled;
static int8_t q4_signed_grid[128][256][8] __attribute__((aligned(64)));

__attribute__((constructor)) static void q4_iqdot_init(void) {
    const char *option = getenv("Q4_IQ2_SIGNED_GRID");
    if (option && !strcmp(option, "integer")) {
        q4_iqdot_integer_enabled = 1;
        fprintf(stderr, "q4-iqdot: integer block reduction enabled\n");
        return;
    }
    if (!option || strcmp(option, "1")) return;
    for (int signs = 0; signs < 128; ++signs) {
        for (int grid = 0; grid < 256; ++grid) {
            for (int lane = 0; lane < 8; ++lane) {
                const int value = (iq2xxs_grid[grid] >> (8 * lane)) & 255;
                q4_signed_grid[signs][grid][lane] = value * keven_signs_q2xs[8 * signs + lane];
            }
        }
    }
    q4_iqdot_enabled = 1;
    fprintf(stderr, "q4-iqdot: signed IQ2_XXS grid ready (256 KiB)\n");
}

static inline float q4_iqdot_group(const uint8_t *packed, const int8_t *activation) {
    uint32_t meta;
    memcpy(&meta, packed + 4, sizeof(meta));
    const int8x16_t a = vcombine_s8(vld1_s8(q4_signed_grid[meta & 127][packed[0]]),
                                    vld1_s8(q4_signed_grid[(meta >> 7) & 127][packed[1]]));
    const int8x16_t b = vcombine_s8(vld1_s8(q4_signed_grid[(meta >> 14) & 127][packed[2]]),
                                    vld1_s8(q4_signed_grid[(meta >> 21) & 127][packed[3]]));
    int32x4_t dot = vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(activation));
    dot = vdotq_s32(dot, b, vld1q_s8(activation + 16));
    return vaddvq_s32(dot) * (0.5f + (meta >> 28));
}

static float q4_iqdot_row(int n, const block_iq2_xxs *x, const block_q8_K *y) {
    float sum = 0;
    for (int block = 0; block < n / QK_K; ++block) {
        const uint8_t *packed = (const uint8_t *)x[block].qs;
        const int8_t *act = y[block].qs;
        float even = 0, odd = 0;
        for (int group = 0; group < 8; group += 2) {
            even += q4_iqdot_group(packed + 8 * group, act + 32 * group);
            odd += q4_iqdot_group(packed + 8 * (group + 1), act + 32 * (group + 1));
        }
        const float scale = GGML_CPU_FP16_TO_FP32(x[block].d) * y[block].d;
        sum += scale * (even + odd);
    }
    return 0.25f * sum;
}
#endif
