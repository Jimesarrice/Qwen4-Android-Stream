#include "hmx-memory.h"
#include "prefill-profile.h"
#include "HAP_mem.h"
#include "qurt_memory.h"
#include <hexagon_types.h>
#include <hmx_hexagon_protos.h>
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "dsp-queue.inc"

static void release_vtcm(HmxMemory *memory) {
    qstream_hmxq_destroy(memory);
    if (memory->id)
        HAP_compute_res_release(memory->id);
    memory->id = 0;
    memory->base = NULL;
    memory->capacity = 0;
}
void qstream_release_hmx(HmxMemory *memory) {
    qstream_queue_destroy(memory->schedule);
    memory->schedule = NULL;
    release_vtcm(memory);
    for (int i = 0; i < HMX_MAX_ARENAS; ++i) {
        if (memory->arenas[i].base) {
            HAP_munmap(memory->arenas[i].base, memory->arenas[i].bytes);
            memory->arenas[i].base = NULL;
            memory->arenas[i].bytes = 0;
            memory->arenas[i].fd = 0;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (memory->stage[i].base) {
            HAP_munmap(memory->stage[i].base, memory->stage[i].bytes);
            memory->stage[i].base = NULL;
            memory->stage[i].bytes = 0;
            memory->stage[i].fd = 0;
        }
    }
    for (int i = 0; i < 10; ++i) {
        if (memory->gqa_kv[i].base) {
            HAP_munmap(memory->gqa_kv[i].base, memory->gqa_kv[i].bytes);
            memory->gqa_kv[i].base = NULL;
            memory->gqa_kv[i].bytes = 0;
            memory->gqa_kv[i].fd = 0;
        }
        if (memory->gqa_qsa[i].base) {
            HAP_munmap(memory->gqa_qsa[i].base, memory->gqa_qsa[i].bytes);
            memory->gqa_qsa[i].base = NULL;
            memory->gqa_qsa[i].bytes = 0;
            memory->gqa_qsa[i].fd = 0;
        }
    }
    for (int i = 0; i < 3; ++i) {
        if (memory->dflash[i].base) {
            HAP_munmap(memory->dflash[i].base, memory->dflash[i].bytes);
            memory->dflash[i].base = NULL;
            memory->dflash[i].bytes = 0;
            memory->dflash[i].fd = 0;
        }
    }
    if (memory->moe_scratch) {
#if __HEXAGON_ARCH__ >= 81
        extern void moe_prefill_free_scratch(void *p);
        moe_prefill_free_scratch(memory->moe_scratch);
#else
        free(memory->moe_scratch);
#endif
        memory->moe_scratch = NULL;
    }
    free(memory->gqa_qsa_scratch);
    memory->gqa_qsa_scratch = NULL;
    memset(memory, 0, sizeof *memory);
}
static int reserve(HmxMemory *memory, void *client, int bytes) {
    if (memory->id && memory->capacity >= bytes)
        return 0;
    release_vtcm(memory);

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
        HAP_compute_res_attr_set_vtcm_param(&attr, bytes, 1))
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
    memory->capacity = bytes;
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
    int init = reserve(memory, (void *)(uintptr_t)h, 32 * k * 2 + k * 64 * 2 + 16384);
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

#include "hmx-q4.inc"
#if __HEXAGON_ARCH__ >= 81
#ifndef Q2_STANDALONE
#define Q2_VECTOR_ACT
#define Q2_TILE_IO
#endif
#include "hmx-q2.inc"
#endif
#include "hmx-dense.inc"
#include "hvx-narrow.inc"
#include "moe-prefill.inc"
#include "gdn-prefill.inc"
#if defined(QSTREAM_GQA_ASYNC) && QSTREAM_GQA_ASYNC
#include "gqa-prefill-async.inc"
#else
#include "gqa-prefill.inc"
#endif
#include "dflash-htp.inc"
#include "decode-htp.inc"
