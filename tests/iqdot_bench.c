/* Run with the selected backend in the current directory. Each input to the
   timer is already in q8_K, as it is for ggml's inner row-dot loop. */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
typedef void (*quant_fn)(const float *, void *, int64_t);
typedef void (*pair_fn)(int, float *, const void *, size_t, const void *);

static void *load_bytes(const char *path, size_t size) {
    FILE *f = fopen(path, "rb");
    void *data = malloc(size);
    if (!f || !data || fread(data, 1, size, f) != size || fgetc(f) != EOF) exit(2);
    fclose(f);
    return data;
}

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    int n = atoi(argv[1]);
    if (n != 2048 && n != 512) return 2;
    int rows = 1048576 / n;
    size_t wstride = 66 * (n / 256), astride = 292 * (n / 256);
    const uint8_t *weights = load_bytes(argv[2], rows * wstride);
    const float *inputs = load_bytes(argv[3], 32 * n * sizeof(float));
    uint8_t *q8 = malloc(32 * astride);
    float *out = malloc(rows * 32 * sizeof(float));
    void *lib = dlopen("./libggml-cpu-android_armv9.2_2.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    dot_fn dot = (dot_fn)dlsym(lib, "ggml_vec_dot_iq2_xxs_q8_K");
    quant_fn quant = (quant_fn)dlsym(lib, "quantize_row_q8_K");
    pair_fn pair = (pair_fn)dlsym(lib, "q4_iq2_row_pair");
    int paired = !strcmp(argv[5], "pair");
    if (paired && !pair) return 2;
    if (!dot || !quant || !q8 || !out) return 2;
    for (int i = 0; i < 32; ++i) quant(inputs + i * n, q8 + i * astride, n);
    for (int pass = 0; pass < 6; ++pass) {
        double start = seconds();
        for (int i = 0; i < 32; ++i) {
            if (paired) {
                for (int r = 0; r < rows; r += 2)
                    pair(n, out + i * rows + r, weights + r * wstride, wstride, q8 + i * astride);
                continue;
            }
            for (int r = 0; r < rows; ++r) {
                dot(n, out + i * rows + r, 0, weights + r * wstride, 0, q8 + i * astride, 0, 1);
            }
        }
        printf("%s,%d,%d,%.3f\n", argv[5], n, pass, (seconds()-start)*1e6/32);
    }
    for (int i = 0; i < rows * 32; ++i) if (!isfinite(out[i])) return 2;
    FILE *f = fopen(argv[4], "wb");
    if (!f || fwrite(out, sizeof(float), rows * 32, f) != (size_t)(rows * 32)) return 2;
    return fclose(f) != 0;
}
