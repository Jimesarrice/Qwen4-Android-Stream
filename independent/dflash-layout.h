#pragma once
#include <stddef.h>
#include <stdint.h>

// Shared memory layout for Phase 8B Whole-Graph DSP DFlash2 (5-layer SWA=2048 draft model).
// Included by both Host C++ (draft.hpp) and Hexagon DSP C (dflash-htp.inc).

enum {
    DF_LAYERS       = 5,
    DF_HIDDEN       = 2048,
    DF_FFN          = 6144,
    DF_Q_HEADS      = 16,
    DF_KV_HEADS     = 2,
    DF_HEAD_DIM     = 128,
    DF_KV_DIM       = DF_KV_HEADS * DF_HEAD_DIM, // 256
    DF_QKV_DIM      = DF_HIDDEN + 2 * DF_KV_DIM, // 2560
    DF_CONV_DIM     = 512,
    DF_FC_IN        = DF_LAYERS * DF_HIDDEN,     // 10240
    DF_SWA          = 2048,
    DF_MAX_ROWS     = 8,
    DF_COMMIT_MAX   = 64,
    DF_ATTN_SPLITS  = 4,
    DF_STAT_COUNT   = 8
};

// HVX-native Q4_0 tile: 32 output rows x 64 input columns (2 Q4_0 blocks per row).
// Layout (1152 bytes = 9 HVX vectors, 128B aligned, 0% byte overhead vs raw GGUF Q4_0):
//   vec[0]:     64 x fp16 scales (even halfwords = block 2p, odd halfwords = block 2p+1)
//   vec[1..4]:  block 2p nibbles (line j has 4 bytes/row for cols 4j..4j+3 low, 16+4j..16+4j+3 high)
//   vec[5..8]:  block 2p+1 nibbles (same)
#define DF_Q4_TILE_BYTES 1152ULL
#define DF_Q4_BYTES(k, n) (((size_t)(n) / 32ULL) * ((size_t)(k) / 64ULL) * DF_Q4_TILE_BYTES)

// Fixed byte sizes inside dflash[0] (RO weights + F32 params):
#define DF_W_FC_BYTES          DF_Q4_BYTES(DF_FC_IN, DF_HIDDEN)         // 11,796,480
#define DF_W_CONV_BYTES        DF_Q4_BYTES(DF_HIDDEN, DF_CONV_DIM)      //    589,824
#define DF_W_QKV_BYTES         DF_Q4_BYTES(DF_HIDDEN, DF_QKV_DIM)       //  2,949,120 (Q=2048, K=256, V=256)
#define DF_W_Q_BYTES           DF_Q4_BYTES(DF_HIDDEN, DF_HIDDEN)        //  2,359,296
#define DF_W_KV_BYTES          DF_Q4_BYTES(DF_HIDDEN, 2 * DF_KV_DIM)    //    589,824 (tail of QKV!)
#define DF_W_OUT_BYTES         DF_Q4_BYTES(DF_HIDDEN, DF_HIDDEN)        //  2,359,296
#define DF_W_GATE_UP_BYTES     DF_Q4_BYTES(DF_HIDDEN, 2 * DF_FFN)       // 14,155,776 (interleaved 32-row tile pairs)
#define DF_W_DOWN_BYTES        DF_Q4_BYTES(DF_FFN, DF_HIDDEN)           //  7,077,888

#define DF_LAYER_Q4_BYTES      (DF_W_CONV_BYTES + DF_W_QKV_BYTES + DF_W_OUT_BYTES + \
                                DF_W_CONV_BYTES + DF_W_GATE_UP_BYTES + DF_W_DOWN_BYTES)

#define DF_OFF_FC              0ULL
#define DF_OFF_LAYER_Q4(l)     (DF_W_FC_BYTES + (size_t)(l) * DF_LAYER_Q4_BYTES)
#define DF_OFF_ATTN_CONV(l)    (DF_OFF_LAYER_Q4(l))
#define DF_OFF_ATTN_QKV(l)     (DF_OFF_ATTN_CONV(l) + DF_W_CONV_BYTES)
#define DF_OFF_ATTN_KV(l)      (DF_OFF_ATTN_QKV(l) + DF_W_Q_BYTES)
#define DF_OFF_ATTN_OUT(l)     (DF_OFF_ATTN_QKV(l) + DF_W_QKV_BYTES)
#define DF_OFF_FFN_CONV(l)     (DF_OFF_ATTN_OUT(l) + DF_W_OUT_BYTES)
#define DF_OFF_FFN_GATE_UP(l)  (DF_OFF_FFN_CONV(l) + DF_W_CONV_BYTES)
#define DF_OFF_FFN_DOWN(l)     (DF_OFF_FFN_GATE_UP(l) + DF_W_GATE_UP_BYTES)

#define DF_OFF_PARAMS_BASE     (DF_W_FC_BYTES + (size_t)DF_LAYERS * DF_LAYER_Q4_BYTES)
#define DF_OFF_ENC_NORM        (DF_OFF_PARAMS_BASE)
#define DF_OFF_OUT_NORM        (DF_OFF_ENC_NORM + DF_HIDDEN * 4ULL)

// Per-layer F32 params (82,944 bytes, multiple of 128):
#define DF_LAYER_PARAM_BYTES   (8192ULL + 512ULL + 512ULL + 8192ULL + 32768ULL + 32768ULL)
#define DF_OFF_LAYER_PARAM(l)  (DF_OFF_OUT_NORM + DF_HIDDEN * 4ULL + (size_t)(l) * DF_LAYER_PARAM_BYTES)
#define DF_OFF_ATTN_NORM(l)    (DF_OFF_LAYER_PARAM(l))
#define DF_OFF_ATTN_QNORM(l)   (DF_OFF_ATTN_NORM(l) + 8192ULL)
#define DF_OFF_ATTN_KNORM(l)   (DF_OFF_ATTN_QNORM(l) + 512ULL)
#define DF_OFF_FFN_NORM(l)     (DF_OFF_ATTN_KNORM(l) + 512ULL)
#define DF_OFF_ATTN_CBASE(l)   (DF_OFF_FFN_NORM(l) + 8192ULL)
#define DF_OFF_FFN_CBASE(l)    (DF_OFF_ATTN_CBASE(l) + 32768ULL)

#define DF_RO_ARENA_BYTES      (((DF_OFF_LAYER_PARAM(DF_LAYERS) + 4095ULL) & ~4095ULL))

// Fixed byte sizes inside dflash[1] (RW RingKV + Scratch):
// RingKV layout: [DF_LAYERS][DF_KV_HEADS][DF_SWA][DF_HEAD_DIM] fp16 (half bandwidth, 10 MiB total!)
#define DF_KV_PLANE_BYTES      ((size_t)DF_SWA * DF_HEAD_DIM * 2ULL) // 512 KiB
#define DF_KV_TOTAL_BYTES      ((size_t)DF_LAYERS * 2ULL * DF_KV_HEADS * DF_KV_PLANE_BYTES) // 10 MiB
#define DF_OFF_K_RING(l, kh)   (((size_t)(l) * 2ULL + (size_t)(kh)) * DF_KV_PLANE_BYTES)
#define DF_OFF_V_RING(l, kh)   ((DF_KV_TOTAL_BYTES / 2ULL) + ((size_t)(l) * 2ULL + (size_t)(kh)) * DF_KV_PLANE_BYTES)

#define DF_OFF_SCRATCH         DF_KV_TOTAL_BYTES
#define DF_SCRATCH_H_BYTES     ((size_t)DF_COMMIT_MAX * DF_HIDDEN * 4ULL)       // 512 KiB
#define DF_SCRATCH_Z_BYTES     ((size_t)DF_COMMIT_MAX * DF_HIDDEN * 4ULL)       // 512 KiB
#define DF_SCRATCH_TAPS_BYTES  ((size_t)DF_MAX_ROWS * DF_CONV_DIM * 4ULL)       //  16 KiB
#define DF_SCRATCH_QKV_BYTES   ((size_t)DF_COMMIT_MAX * DF_QKV_DIM * 4ULL)      // 640 KiB
#define DF_SCRATCH_MID_BYTES   ((size_t)DF_MAX_ROWS * DF_FFN * 4ULL)            // 192 KiB
#define DF_SCRATCH_Q8_BYTES    ((size_t)DF_COMMIT_MAX * DF_FC_IN)               // 640 KiB
#define DF_SCRATCH_CORR_BYTES  ((size_t)DF_COMMIT_MAX * (DF_FC_IN / 32) * 4ULL) //  80 KiB
#define DF_SCRATCH_SC_BYTES    ((size_t)DF_COMMIT_MAX * (DF_FC_IN / 32) * 4ULL) //  80 KiB
// Split-KV Attention scratch: 8 workers * (scores[8][8][528] + m[8][8] + l[8][8] + o[8][8][128])
#define DF_ATTN_MAX_SPAN       528ULL
#define DF_ATTN_W_SCORES_BYTES ((size_t)DF_MAX_ROWS * 8ULL * DF_ATTN_MAX_SPAN * 4ULL) // 135,168 B
#define DF_ATTN_W_ML_BYTES     ((size_t)DF_MAX_ROWS * 8ULL * 4ULL)                    //     256 B
#define DF_ATTN_W_O_BYTES      ((size_t)DF_MAX_ROWS * 8ULL * DF_HEAD_DIM * 4ULL)      //  32,768 B
#define DF_ATTN_W_STRIDE       (DF_ATTN_W_SCORES_BYTES + 2ULL * DF_ATTN_W_ML_BYTES + DF_ATTN_W_O_BYTES)
#define DF_SCRATCH_ATTN_BYTES  (8ULL * DF_ATTN_W_STRIDE)                              // ~1.35 MiB

#define DF_OFF_SCR_H           (DF_OFF_SCRATCH)
#define DF_OFF_SCR_Z           (DF_OFF_SCR_H + DF_SCRATCH_H_BYTES)
#define DF_OFF_SCR_TAPS        (DF_OFF_SCR_Z + DF_SCRATCH_Z_BYTES)
#define DF_OFF_SCR_QKV         (DF_OFF_SCR_TAPS + DF_SCRATCH_TAPS_BYTES)
#define DF_OFF_SCR_MID         (DF_OFF_SCR_QKV + DF_SCRATCH_QKV_BYTES)
#define DF_OFF_SCR_Q8          (DF_OFF_SCR_MID + DF_SCRATCH_MID_BYTES)
#define DF_OFF_SCR_CORR        (DF_OFF_SCR_Q8 + DF_SCRATCH_Q8_BYTES)
#define DF_OFF_SCR_SC          (DF_OFF_SCR_CORR + DF_SCRATCH_CORR_BYTES)
#define DF_OFF_SCR_ATTN        (DF_OFF_SCR_SC + DF_SCRATCH_SC_BYTES)

#define DF_RW_ARENA_BYTES      (((DF_OFF_SCR_ATTN + DF_SCRATCH_ATTN_BYTES + 4095ULL) & ~4095ULL))
