// Each CPU worker owns complete top-k slots. The ordinary kernel partitions
// each expert across all workers, sharing row counters and chunk work queues.
if (ids->ne[1] == 1 && n_ids == 8 && n_as == 256 && nth <= n_ids &&
    ne12 == 1 && ne13 == 1 && (ne11 == 1 || ne11 == n_ids) &&
    ((ne00 == 2048 && ne01 == 512) || (ne00 == 512 && ne01 == 2048)) &&
    src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) &&
    (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S) &&
    g_expert_ready_hook && getenv("Q4_DECODE_SLOTS") && strcmp(getenv("Q4_DECODE_SLOTS"), "1") == 0) {
    const size_t pitch = ggml_row_size(vec_dot_type, ne00);
    GGML_ASSERT(params->wsize >= pitch * ne11);
    uint8_t *activation = params->wdata;
    if (ne11 == 1) {
        if (ith == 0) from_float(src1->data, activation, ne00);
        ggml_barrier(params->threadpool);
    }
    // Staging issues reads in expert-ID order. Retain the original slot for
    // scattering the dot products and for down's per-slot activation row.
    int order[8];
    int32_t expert[8];
    for (int k = 0; k < n_ids; ++k) {
        memcpy(&expert[k], (const char *)ids->data + k * ids->nb[0], sizeof(expert[k]));
        GGML_ASSERT(expert[k] >= -1 && expert[k] < n_as);
        int j = k;
        while (j && expert[order[j-1]] > expert[k]) {
            order[j] = order[j-1];
            --j;
        }
        order[j] = k;
    }
    for (int i = ith; i < n_ids; i += nth) {
        const int slot = order[i];
        const int e = expert[slot];
        float *out = (float *)((char *)dst->data + slot * nb1);
        if (e < 0) {
            memset(out, 0, ne01 * sizeof(float));
            continue;
        }
        uint8_t *x = activation;
        if (ne11 != 1) {
            x += slot * pitch;
            from_float((const float *)((const char *)src1->data + slot * nb11), x, ne00);
        }
        g_expert_ready_hook(src0, e, g_expert_ready_hook_data);
        const char *matrix = (const char *)src0->data + e * nb02;
        for (int64_t row = 0; row < ne01; ++row) {
            type_traits_cpu[type].vec_dot(ne00, &out[row], 0, matrix + row * nb01, 0, x, 0, 1);
        }
    }
    static atomic_bool observed = false;
    if (ith == 0 && !atomic_exchange(&observed, true))
        fprintf(stderr, "q4-slots: decoded %d routed slots with %d workers\n", n_ids, nth);
    return;
}
