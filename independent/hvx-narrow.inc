// Independent small-M integer projection over the existing HMX Q4 arena.
// Reuses immutable weight mappings. No HMX expansion, padding, or HMX lock.
#if __HEXAGON_ARCH__ >= 81
typedef int NarrowWords __attribute__((vector_size(128)));
typedef float NarrowFloats __attribute__((vector_size(128)));
typedef struct {
    const unsigned char *weights, *activation;
    const float *scale;
    float *output;
    int k, n, rows, worker;
    QstreamToken *done;
} NarrowQ4Job;

static void narrow_q4_worker(void *opaque) {
    NarrowQ4Job *j = opaque;
    const int blocks = j->k / 32, tiles = j->n / 32;
    const int first = tiles * j->worker / DENSE_WORKERS;
    const int last = tiles * (j->worker + 1) / DENSE_WORKERS;
    const HVX_Vector mask = Q6_V_vsplat_R(0x0f0f0f0f);
    for (int tile = first; tile < last; ++tile) {
        const HVX_Vector *w = (const HVX_Vector *)(j->weights + (size_t)tile * blocks * 640);
        if (tile + 1 < last)
            hc_l2fetch(w + blocks * 5, 640, blocks, 640);
        NarrowFloats acc[8] = {0};
        for (int b = 0; b < blocks; ++b, w += 5) {
            const HVX_VectorPair scales = Q6_Wsf_vcvt_Vhf(w[0]);
            const NarrowFloats d = (NarrowFloats)Q6_V_lo_W(scales);
            HVX_Vector low[4], high[4];
            for (int line = 0; line < 4; ++line) {
                low[line] = Q6_V_vand_VV(w[line + 1], mask);
                high[line] = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(w[line + 1], 4), mask);
            }
            for (int r = 0; r < j->rows; ++r) {
                const int pos = r * blocks + b;
                const int *x = (const int *)(j->activation + pos * 32);
                HVX_Vector dot = Q6_V_vzero();
                for (int line = 0; line < 4; ++line) {
                    dot = Q6_Vw_vrmpyacc_VwVubRb(dot, low[line], x[2 * line]);
                    dot = Q6_Vw_vrmpyacc_VwVubRb(dot, high[line], x[2 * line + 1]);
                }
                int correction;
                memcpy(&correction, j->activation + (size_t)j->rows * j->k + 4 * pos, 4);
                const NarrowFloats integer_dot = __builtin_convertvector((NarrowWords)dot - correction, NarrowFloats);
                const NarrowFloats factor = d * j->scale[pos];
                acc[r] = (NarrowFloats)Q6_Vsf_vadd_VsfVsf((HVX_Vector)acc[r],
                    Q6_Vsf_vmpy_VsfVsf((HVX_Vector)integer_dot, (HVX_Vector)factor));
            }
        }
        for (int r = 0; r < j->rows; ++r)
            memcpy(j->output + (size_t)r * j->n + tile * 32, acc + r, 128);
    }
    qstream_token_done(j->done);
}

int qstream_hvx_arena_q4(remote_handle64 h, int arena, int offset, int k, int n, int rows,
                         const unsigned char *activation, int nx, const float *scale, int ns,
                         float *output, int ny) {
    if (arena < 0 || arena >= HMX_MAX_ARENAS || offset < 0 || (offset & 127) ||
        k < 32 || k > 8192 || k % 32 || n < 32 || n > 16384 || n % 32 ||
        rows < 1 || rows > 8 || nx != rows * k + rows * (k / 32) * 4 ||
        ns != rows * (k / 32) || ny != rows * n || !activation || !scale || !output)
        return 22;
    HmxMemory *mem = qstream_hmx_memory(h);
    const size_t bytes = (size_t)(k / 32) * (n / 32) * 640;
    if (!mem || !mem->arenas[arena].base ||
        (size_t)offset + bytes > (size_t)mem->arenas[arena].bytes)
        return 22;
    NarrowQ4Job jobs[DENSE_WORKERS];
    QstreamPool pool = qstream_pool(h);
    QstreamToken done;
    qstream_token_init(pool, &done, DENSE_WORKERS);
    for (int w = 0; w < DENSE_WORKERS; ++w) {
        jobs[w] = (NarrowQ4Job){mem->arenas[arena].base + offset, activation, scale,
                               output, k, n, rows, w, &done};
        if (qstream_submit(pool, (worker_pool_job_t){narrow_q4_worker, jobs + w}))
            narrow_q4_worker(jobs + w);
    }
    qstream_token_wait(&done);
    return 0;
}
#else
int qstream_hvx_arena_q4(remote_handle64 h, int arena, int offset, int k, int n, int rows,
                         const unsigned char *activation, int nx, const float *scale, int ns,
                         float *output, int ny) {
    (void)h; (void)arena; (void)offset; (void)k; (void)n; (void)rows;
    (void)activation; (void)nx; (void)scale; (void)ns; (void)output; (void)ny;
    return 95;
}
#endif
