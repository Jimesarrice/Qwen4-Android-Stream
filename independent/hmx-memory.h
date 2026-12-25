#pragma once
#include "qstream.h"
enum { HMX_MAX_ARENAS = 8 };
typedef struct {
    unsigned char *base;
    int bytes;
    int fd;
} HmxArena;
typedef struct {
    unsigned id;
    unsigned char *base;
    int capacity;
    HmxArena arenas[HMX_MAX_ARENAS];
    HmxArena stage[2];
    HmxArena gqa_kv[10];
    HmxArena gqa_qsa[10];
    HmxArena dflash[3]; // 0: RO weights+params, 1: RW RingKV+scratch, 2: shared LM head Q4_0 tiles
    void *moe_scratch;
    void *gqa_qsa_scratch;
    void *schedule;
    void *hmx_async;
    int schedule_scope;
    int hc_q4, shexp_q4; // Zero preserves legacy Q2 arenas.
    int dma_stage, stage_pending_inv[2];
    int moe_act_cache_disabled;
    int gdn_delta_bank[30];
} HmxMemory;
HmxMemory *qstream_hmx_memory(remote_handle64 handle);
void qstream_release_hmx(HmxMemory *memory);
int qstream_run_workers(remote_handle64 h, void (*fn)(void *), void *arg_array, size_t arg_stride, int count);
int qstream_hvx_cold_batch(remote_handle64 h, const unsigned char *const *weights,
                           const int *offsets, const int *counts, int n_cold,
                           const unsigned short *toks, const float *probs,
                           const float *input, float *output);
#if __HEXAGON_ARCH__ >= 81
int hmx_routed_ffn(remote_handle64 h, const unsigned char *w, const float *x,
                   const int *positions, int count, float **out, unsigned long long *stats);
#endif
