#include "qstream.h"
#include "shape.h"
#include "remote.h"
#include "rpcmem.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000. * t.tv_sec + 1e-6 * t.tv_nsec;
}
static int read_exact(int fd, void *data, size_t n, off_t off) {
    while (n) {
        ssize_t got = pread(fd, data, n, off);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return -1;
        data = (char *)data + got;
        off += got;
        n -= got;
    }
    return 0;
}
static int run(remote_handle64 handle, int fd, const float *x, const char *work, unsigned char *upload) {
    int resident[SLOTS], age[SLOTS] = {0};
    for (int j = 0; j < SLOTS; ++j)
        resident[j] = -1;
    FILE *tasks = fopen(work, "r");
    if (!tasks)
        return 2;
    int rc = 0, step = 0;
    while (1) {
        int ids[TOP], route[TOP], dest[TOP], reserved[SLOTS] = {0}, count = 0;
        float coeff[TOP], y[HIDDEN];
        int first = fscanf(tasks, "%d", &ids[0]);
        if (first == EOF && !ferror(tasks))
            break;
        if (first != 1) {
            rc = 2;
            break;
        }
        for (int i = 0; i < TOP; ++i) {
            if ((i && fscanf(tasks, "%d", &ids[i]) != 1) || (unsigned)ids[i] >= EXPERTS ||
                fscanf(tasks, "%f", &coeff[i]) != 1 || !isfinite(coeff[i])) {
                rc = 2;
                goto done;
            }
            route[i] = -1;
            for (int k = 0; k < i; ++k)
                if (ids[i] == ids[k]) {
                    rc = 2;
                    goto done;
                }
            for (int j = 0; j < SLOTS; ++j)
                if (resident[j] == ids[i]) {
                    route[i] = j;
                    reserved[j] = 1;
                    break;
                }
        }
        double start = now_ms();
        for (int i = 0; i < TOP; ++i) {
            if (route[i] >= 0)
                continue;
            int slot = -1;
            for (int j = 0; j < SLOTS; ++j)
                if (!reserved[j] && (slot < 0 || age[j] < age[slot]))
                    slot = j;
            if (read_exact(fd, upload + (size_t)count * EXPERT_BYTES, EXPERT_BYTES,
                           (off_t)ids[i] * EXPERT_BYTES)) {
                rc = 2;
                goto done;
            }
            dest[count++] = slot;
            reserved[slot] = 1;
            route[i] = slot;
        }
        double loaded = now_ms();
        rc = qstream_experts(handle, upload, count * EXPERT_BYTES, dest, count, route, TOP, coeff, TOP, x,
                             HIDDEN, y, HIDDEN);
        double finished = now_ms();
        if (rc) {
            fprintf(stderr, "expert RPC failed 0x%x\n", rc);
            goto done;
        }
        for (int i = 0; i < TOP; ++i) {
            resident[route[i]] = ids[i];
            age[route[i]] = step + 1;
        }
        char path[64];
        snprintf(path, sizeof path, "layer-%04d.f32", step);
        FILE *out = fopen(path, "wb");
        if (!out) {
            rc = 2;
            goto done;
        }
        size_t written = fwrite(y, sizeof(float), HIDDEN, out);
        if (fclose(out) || written != HIDDEN) {
            rc = 2;
            goto done;
        }
        printf("{\"step\":%d,\"uploads\":%d,\"pread_ms\":%.4f,\"rpc_ms\":%.4f,\"layer_ms\":%.4f}\n", step++,
               count, loaded - start, finished - loaded, finished - start);
        fflush(stdout);
    }
done:
    fclose(tasks);
    return rc;
}
int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: qstream-probe layer.bin input.f32 routes.txt\n");
        return 2;
    }
    int fd = open(argv[1], O_RDONLY), input = open(argv[2], O_RDONLY);
    struct stat st;
    float x[HIDDEN];
    if (fd < 0 || input < 0 || fstat(fd, &st) || st.st_size != (off_t)EXPERTS * EXPERT_BYTES ||
        fstat(input, &st) || st.st_size != sizeof x || read_exact(input, x, sizeof x, 0))
        return 2;
    close(input);
    struct remote_rpc_control_unsigned_module config = {.domain = 3, .enable = 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &config, sizeof config);
    if (rc) {
        fprintf(stderr, "session control 0x%x\n", rc);
        return 1;
    }
    remote_handle64 h;
    rc = qstream_open(qstream_URI "&_dom=cdsp", &h);
    if (rc) {
        fprintf(stderr, "open DSP 0x%x\n", rc);
        return 1;
    }
    unsigned char *shared = rpcmem_alloc_def(TOP * EXPERT_BYTES);
    rc = shared ? run(h, fd, x, argv[3], shared) : 12;
    if (shared)
        rpcmem_free(shared);
    qstream_close(h);
    close(fd);
    return rc ? 1 : 0;
}
