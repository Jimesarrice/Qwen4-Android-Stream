// Called only for one-token top-8 IQ2_XXS expert projections.
// Keep each team's Q8_K activation private so a worker that finishes
// quantizing can start computing before the other teams arrive.
static void q4_iq2_decode_teams(const struct ggml_compute_params *params,
                                struct ggml_tensor *dst, int team_size) {
    const struct ggml_tensor *w = dst->src[0], *x = dst->src[1], *ids = dst->src[2];
    const int width = w->ne[0], rows = w->ne[1];
    const bool shared = x->ne[1] == 1;
    const ggml_from_float_t quantize = type_traits_cpu[GGML_TYPE_Q8_K].from_float;
    const ggml_vec_dot_t dot = type_traits_cpu[GGML_TYPE_IQ2_XXS].vec_dot;
    _Alignas(64) block_q8_K activation[2048 / QK_K];
    int order[8], expert[8];
    for (int slot = 0; slot < 8; ++slot) {
        memcpy(&expert[slot], (const char *) ids->data + slot * ids->nb[0], sizeof(int32_t));
        GGML_ASSERT(expert[slot] >= -1 && expert[slot] < w->ne[2]);
        int pos = slot;
        while (pos && expert[order[pos - 1]] > expert[slot]) {
            order[pos] = order[pos - 1];
            --pos;
        }
        order[pos] = slot;
    }
    const bool tiles = team_size < 0;
    const int tile_rows = 128, tiles_per_expert = rows / tile_rows;
    const size_t pitch = ggml_row_size(GGML_TYPE_Q8_K, width);
    if (tiles) {
        GGML_ASSERT(params->wsize >= pitch * x->ne[1]);
        for (int slot = params->ith; slot < x->ne[1]; slot += params->nth) {
            quantize((const float *)((const char *)x->data + slot*x->nb[1]),
                     (char *)params->wdata + slot*pitch, width);
        }
        if (params->ith == 0) ggml_threadpool_chunk_set(params->threadpool, params->nth);
        ggml_barrier(params->threadpool);
    } else if (shared) {
        quantize(x->data, activation, width);
    }
    const int group_size = tiles ? 1 : team_size;
    int task = params->ith / group_size;
    const int lane = params->ith % group_size;
    const int task_count = tiles ? 8 * tiles_per_expert : 8;
    while (task < task_count) {
        const int index = tiles ? task / tiles_per_expert : task;
        const int first = tiles ? (task % tiles_per_expert) * tile_rows : rows * lane / group_size;
        const int last = tiles ? first + tile_rows : rows * (lane + 1) / group_size;
        const int slot = order[index], id = expert[slot];
        float *out = (float *) ((char *) dst->data + slot * dst->nb[1]);
        if (id == -1) {
            memset(out + first, 0, (last - first) * sizeof(float));
        } else {
            const void *act = activation;
            if (tiles) act = (const char *)params->wdata + (shared ? 0 : slot*pitch);
            else if (!shared) quantize((const float *) ((const char *) x->data + slot * x->nb[1]), activation, width);
            g_expert_ready_hook(w, id, g_expert_ready_hook_data);
            const char *weight = (const char *) w->data + id * w->nb[2];
            for (int row = first; row < last; ++row) {
                dot(width, out + row, 0, weight + row * w->nb[1], 0, act, 0, 1);
            }
        }
        task = tiles ? ggml_threadpool_chunk_add(params->threadpool, 1) : task + params->nth / group_size;
    }
    if (params->ith == 0) {
        static atomic_bool seen[2];
        atomic_bool *flag = &seen[width == 512];
        if (!atomic_load_explicit(flag, memory_order_relaxed) &&
            !atomic_exchange_explicit(flag, true, memory_order_relaxed)) {
            fprintf(stderr, "q4-teams: width=%d team=%d\n", width, team_size);
        }
    }
}
