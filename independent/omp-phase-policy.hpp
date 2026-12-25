#pragma once
#include <cstring>
#include <stdexcept>

// This controls waiting only. It does not change thread count, arithmetic or
// speculative verification. Legacy architectures retain their existing policy.
struct OmpPhasePolicy {
    bool enabled = false;
    int prefill_ms = 0;
    int decode_ms = 30;

    static int milliseconds(const char *text, int fallback) {
        if (!text) return fallback;
        if (!*text) throw std::runtime_error("empty OpenMP block time");
        int value = 0;
        for (const char *p = text; *p; ++p) {
            if (*p < '0' || *p > '9' || value > 2000)
                throw std::runtime_error("OpenMP block time must be an integer in 0..2000 ms");
            value = value * 10 + (*p - '0');
            if (value > 2000)
                throw std::runtime_error("OpenMP block time must be an integer in 0..2000 ms");
        }
        return value;
    }

    static OmpPhasePolicy select(int arch, const char *mode, const char *prefill, const char *decode) {
        OmpPhasePolicy result;
        if (arch != 81 || !mode || !std::strcmp(mode, "0")) return result;
        if (std::strcmp(mode, "1"))
            throw std::runtime_error("QSTREAM_OMP_PHASES must be 0 or 1");
        result.enabled = true;
        result.prefill_ms = milliseconds(prefill, 0);
        result.decode_ms = milliseconds(decode, 30);
        return result;
    }
};
