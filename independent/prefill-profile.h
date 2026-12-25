#pragma once

// Diagnostic-only counters. Stage intervals may include overlapped DSP work;
// they partition host-visible wall time and do not attempt to sum concurrent lanes.
#ifndef QSTREAM_PROFILE_STAGES
#define QSTREAM_PROFILE_STAGES 0
#endif

#if QSTREAM_PROFILE_STAGES
#define GDN_STAT_COUNT 16
#define GQA_STAT_COUNT 13
#define PF_START(t) uint64_t pf_prev = (t)
#define PF_LAP(i) do { \
    const uint64_t pf_now = HAP_perf_get_time_us(); \
    stats[6 + (i)] += (int64)(pf_now - pf_prev); \
    pf_prev = pf_now; \
} while (0)
#define PF_BEGIN(v) const uint64_t v = HAP_perf_get_time_us()
#define PF_END(i, v) do { stats[6 + (i)] += (int64)(HAP_perf_get_time_us() - (v)); } while (0)
#define PF_ZERO(n) do { for (int pf_i = 6; pf_i < (n); ++pf_i) stats[pf_i] = 0; } while (0)
#else
#define GDN_STAT_COUNT 6
#define GQA_STAT_COUNT 6
#define PF_START(t) ((void)0)
#define PF_LAP(i) ((void)0)
#define PF_BEGIN(v) ((void)0)
#define PF_END(i, v) ((void)0)
#define PF_ZERO(n) ((void)0)
#endif
