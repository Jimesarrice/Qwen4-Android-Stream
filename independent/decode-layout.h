#pragma once
#include <stddef.h>
#include <stdint.h>

// Shared memory layout for Phase 8C-3 Whole-Layer DSP Target Decode (GDN + HC + Router).
// Included by both Host C++ (hmx-dense.hpp) and Hexagon DSP C (decode-htp.inc).

enum {
    DEC_MAX_ROWS        = 8,
    DEC_GDN_LAYERS      = 30,
    DEC_GDN_HEADS       = 32,
    DEC_GDN_HDIM        = 128,
    DEC_GDN_QKV_DIM     = 8192,
    DEC_GDN_Z_DIM       = 4096,
    DEC_GDN_ALL_DIM     = 12352, // 8192 qkv + 4096 z + 32 alpha + 32 beta
    DEC_HIDDEN          = 2048,
    DEC_STREAMS         = 4,
    DEC_STREAM_DIM      = 8192,  // 4 * 2048
    DEC_HC_LOW          = 256,
    DEC_ROUTER_EXPERTS  = 256,
    DEC_MAX_SPEC        = 7,     // max speculative rows after anchor (DEC_MAX_ROWS - 1)
    DEC_STAT_COUNT      = 8
};

// Resident GDN state layout inside ARENA_GDN_STATE (unchanged from HmxDense prefill):
#define DEC_CONV_ST_BYTES       ((size_t)3 * DEC_GDN_QKV_DIM * 4ULL)                         //   98,304 B
#define DEC_DELTA_ST_BYTES      ((size_t)DEC_GDN_HEADS * DEC_GDN_HDIM * DEC_GDN_HDIM * 4ULL) // 2,097,152 B
#define DEC_GDN_ST_LAYER_STRIDE (DEC_CONV_ST_BYTES + DEC_DELTA_ST_BYTES)                     // 2,195,456 B

// Decode RW scratch + rollback arena (allocated in ARENA_GDN_SCRATCH slot 4 after prefill):
//   1. Per-layer post-row-0 delta snapshot: 30 * 2 MiB = 60.0 MiB
//   2. Per-layer conv undo slots:           30 * 7 * 8192 * 4B = 6.5625 MiB
//   3. Per-layer delta rollback journal:    30 * 7 * (2048 + 4096 + 32) * 4B = 5.0625 MiB
//   4. Working scratch for 8 rows (128B aligned): ~2.0 MiB
#define DEC_OFF_DELTA_SNAP(g)   ((size_t)(g) * DEC_DELTA_ST_BYTES)
#define DEC_DELTA_SNAP_TOTAL    ((size_t)DEC_GDN_LAYERS * DEC_DELTA_ST_BYTES)

#define DEC_CONV_UNDO_LAYER     ((size_t)DEC_MAX_SPEC * DEC_GDN_QKV_DIM * 4ULL)
#define DEC_OFF_CONV_UNDO(g)    (DEC_DELTA_SNAP_TOTAL + (size_t)(g) * DEC_CONV_UNDO_LAYER)
#define DEC_CONV_UNDO_TOTAL     ((size_t)DEC_GDN_LAYERS * DEC_CONV_UNDO_LAYER)

#define DEC_J_KEYS_FLOATS       2048ULL
#define DEC_J_RESID_FLOATS      4096ULL
#define DEC_J_FORGET_FLOATS     32ULL
#define DEC_J_FRAME_BYTES       ((DEC_J_KEYS_FLOATS + DEC_J_RESID_FLOATS + DEC_J_FORGET_FLOATS) * 4ULL) // 24,704 B (multiple of 128)
#define DEC_J_LAYER_BYTES       ((size_t)DEC_MAX_SPEC * DEC_J_FRAME_BYTES)
#define DEC_OFF_JOURNAL_BASE    (DEC_DELTA_SNAP_TOTAL + DEC_CONV_UNDO_TOTAL)
#define DEC_OFF_JOURNAL(g, i)   (DEC_OFF_JOURNAL_BASE + (size_t)(g) * DEC_J_LAYER_BYTES + (size_t)(i) * DEC_J_FRAME_BYTES)
#define DEC_JOURNAL_TOTAL       ((size_t)DEC_GDN_LAYERS * DEC_J_LAYER_BYTES)

#define DEC_ALIGN128(x)         (((size_t)(x) + 127ULL) & ~127ULL)

#define DEC_OFF_SCR_BASE        DEC_ALIGN128(DEC_OFF_JOURNAL_BASE + DEC_JOURNAL_TOTAL)
#define DEC_SCR_HC_Z_BYTES      ((size_t)DEC_MAX_ROWS * DEC_STREAM_DIM * 4ULL)   // 262,144 B
#define DEC_SCR_HC_LOW_BYTES    ((size_t)DEC_MAX_ROWS * DEC_HC_LOW * 4ULL)       //   8,192 B
#define DEC_SCR_HC_INJ_BYTES    ((size_t)DEC_MAX_ROWS * 32ULL * 4ULL)            //   1,024 B (padded 32 cols)
#define DEC_SCR_X_BYTES         ((size_t)DEC_MAX_ROWS * DEC_HIDDEN * 4ULL)       //  65,536 B
#define DEC_SCR_QKV_BYTES       ((size_t)DEC_MAX_ROWS * DEC_GDN_ALL_DIM * 4ULL)  // 395,264 B
#define DEC_SCR_MID_BYTES       ((size_t)DEC_MAX_ROWS * DEC_GDN_Z_DIM * 4ULL)    // 131,072 B
#define DEC_SCR_OUT_BYTES       ((size_t)DEC_MAX_ROWS * DEC_HIDDEN * 4ULL)       //  65,536 B
// Q8_0 activation buffers (supports up to k=8192 for 8 rows):
#define DEC_SCR_Q8_BYTES        ((size_t)DEC_MAX_ROWS * DEC_STREAM_DIM)          //  65,536 B
#define DEC_SCR_CORR_BYTES      ((size_t)DEC_MAX_ROWS * (DEC_STREAM_DIM / 32) * 4ULL) // 8,192 B
#define DEC_SCR_SUM16_BYTES     ((size_t)DEC_MAX_ROWS * (DEC_STREAM_DIM / 16) * 4ULL) // 16,384 B
#define DEC_SCR_SC_BYTES        ((size_t)DEC_MAX_ROWS * (DEC_STREAM_DIM / 32) * 4ULL) // 8,192 B
#define DEC_SCR_ALPHA_BYTES     ((size_t)DEC_MAX_ROWS * DEC_GDN_HEADS * 4ULL)    //   1,024 B
#define DEC_SCR_BETA_BYTES      ((size_t)DEC_MAX_ROWS * DEC_GDN_HEADS * 4ULL)    //   1,024 B

#define DEC_OFF_SCR_HC_Z        (DEC_OFF_SCR_BASE)
#define DEC_OFF_SCR_HC_LOW      (DEC_OFF_SCR_HC_Z + DEC_SCR_HC_Z_BYTES)
#define DEC_OFF_SCR_HC_INJ      (DEC_OFF_SCR_HC_LOW + DEC_SCR_HC_LOW_BYTES)
#define DEC_OFF_SCR_X           (DEC_OFF_SCR_HC_INJ + DEC_SCR_HC_INJ_BYTES)
#define DEC_OFF_SCR_QKV         (DEC_OFF_SCR_X + DEC_SCR_X_BYTES)
#define DEC_OFF_SCR_MID         (DEC_OFF_SCR_QKV + DEC_SCR_QKV_BYTES)
#define DEC_OFF_SCR_OUT         (DEC_OFF_SCR_MID + DEC_SCR_MID_BYTES)
#define DEC_OFF_SCR_Q8          (DEC_OFF_SCR_OUT + DEC_SCR_OUT_BYTES)
#define DEC_OFF_SCR_CORR        (DEC_OFF_SCR_Q8 + DEC_SCR_Q8_BYTES)
#define DEC_OFF_SCR_SUM16       (DEC_OFF_SCR_CORR + DEC_SCR_CORR_BYTES)
#define DEC_OFF_SCR_SC          (DEC_OFF_SCR_SUM16 + DEC_SCR_SUM16_BYTES)
#define DEC_OFF_SCR_ALPHA       (DEC_OFF_SCR_SC + DEC_SCR_SC_BYTES)
#define DEC_OFF_SCR_BETA        (DEC_OFF_SCR_ALPHA + DEC_SCR_ALPHA_BYTES)

#define DEC_RW_ARENA_BYTES      (((DEC_OFF_SCR_BETA + DEC_SCR_BETA_BYTES + 4095ULL) & ~4095ULL))
