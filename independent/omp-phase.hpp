#pragma once
#include "omp-phase-policy.hpp"
#include <cstdio>
#include <cstdlib>

extern "C" void kmp_set_blocktime(int);
extern "C" int kmp_get_blocktime();

class OmpPhases {
    OmpPhasePolicy policy;
    void apply(const char *phase, int milliseconds) const {
        if (!policy.enabled) return;
        kmp_set_blocktime(milliseconds);
        const int actual = kmp_get_blocktime();
        if (actual != milliseconds)
            throw std::runtime_error("OpenMP runtime rejected phase block time");
        fprintf(stderr, "omp_phase phase=%s blocktime_ms=%d\n", phase, actual);
    }
public:
    explicit OmpPhases(int arch) : policy(OmpPhasePolicy::select(arch,
        getenv("QSTREAM_OMP_PHASES"), getenv("QSTREAM_OMP_PREFILL_MS"), getenv("QSTREAM_OMP_DECODE_MS"))) {}
    void prefill() const { apply("prefill", policy.prefill_ms); }
    void decode() const { apply("decode", policy.decode_ms); }
};
