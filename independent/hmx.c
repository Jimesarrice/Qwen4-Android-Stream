#include "hmx-memory.h"
#include <hexagon_types.h>
#include <hmx_hexagon_protos.h>
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void qstream_release_hmx(HmxMemory *memory) {
    if (memory->id)
        HAP_compute_res_release(memory->id);
    memset(memory, 0, sizeof *memory);
}
static int reserve(HmxMemory *memory, void *client, int k) {
    if (memory->id && memory->columns >= k)
        return 0;
    qstream_release_hmx(memory);

    HAP_power_request_t request = {0};
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set(client, &request);
    request.type = HAP_power_set_HMX;
    request.hmx.power_up = 1;
    int power_rc = HAP_power_set(client, &request);
    if (power_rc)
        return power_rc;
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) || HAP_compute_res_attr_set_serialize(&attr, 0) ||
        HAP_compute_res_attr_set_hmx_param(&attr, 1) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, 32 * k * 2 + k * 64 * 2 + 16384, 1))
        return 95;
    unsigned id = HAP_compute_res_acquire(&attr, 100000);
    if (!id)
        return 16;

    memory->base = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    if (!memory->base) {
        HAP_compute_res_release(id);
        return 12;
    }
    memory->id = id;
    memory->columns = k;
    return 0;
}
/* Weights arrive in 32-column HMX tiles, paired K rows. A single allocation
   holds the activations, one 64-column weight panel and the HMX results. */
int qstream_hmx(remote_handle64 h, const unsigned char *weights, int nw, const unsigned char *input, int nx,
                int k, int n, int rows, unsigned char *output, int ny) {
    if (k <= 0 || k > 8192 || k % 64 || n <= 0 || n > 16384 || n % 64 || rows <= 0 || rows > 32 ||
        nw != 2 * k * n || nx != 2 * 32 * k || ny != 2 * rows * n)
        return 22;
    HmxMemory *memory = qstream_hmx_memory(h);
    int init = reserve(memory, (void *)(uintptr_t)h, k);
    if (init)
        return init;
    unsigned id = memory->id;
    compute_res_hmx_mutex_t mutex = {0};
    int rc = HAP_compute_res_hmx_lock(id);
    int modern = rc != 0;
    if (modern)
        rc = HAP_compute_res_hmx_lock3(id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex, 100000);
    if (rc) {
        return rc;
    }
    unsigned char *a = memory->base;
    unsigned char *w = a + 32 * k * 2, *out = w + k * 64 * 2;
    __fp16 *scale = (__fp16 *)(out + 4096);
    for (int j = 0; j < 128; ++j)
        scale[j] = (j < 64 && j % 2 == 0) ? 1.f : 0.f;
    memcpy(a, input, nx);
    for (int col = 0; col < n && !rc; col += 64) {
        memcpy(w, weights + (size_t)col * k * 2, (size_t)k * 64 * 2);
        if (modern)
            mutex.lock(mutex.mutex);
        for (int bank = 0; bank < 2; ++bank) {
            Q6_mxclracc_hf();
            Q6_bias_mxmem2_A(scale);
            const unsigned char *panel = w + bank * k * 64;
            // The deep load takes a 16-bit byte extent. Larger reductions
            // accumulate several consecutive ranges before rounding to FP16.
            for (unsigned offset = 0; offset < (unsigned)k * 64; offset += 65536) {
                unsigned left = k * 64 - offset, range = (left > 65536 ? 65536 : left) - 1;
                asm volatile(
                    "{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }" ::"r"(a + offset),
                    "r"(panel + offset), "r"(range)
                    : "memory");
            }
            asm volatile("mxmem(%0,%1):after.hf = acc" ::"r"(out), "r"(0) : "memory");
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < 32; ++j)
                    ((__fp16 *)output)[r * n + col + bank * 32 + j] =
                        ((__fp16 *)out)[r / 2 * 64 + j * 2 + r % 2];
        }
        if (modern)
            mutex.unlock(mutex.mutex);
    }
    if (modern)
        HAP_compute_res_hmx_unlock3(id, HAP_COMPUTE_RES_HMX_NON_SHARED, &mutex);
    else
        HAP_compute_res_hmx_unlock(id);
    return rc;
}
