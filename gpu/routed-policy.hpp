#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace q4_routing {
inline bool decode_ranked() {
    static const bool enabled = [] {
        const char *v = std::getenv("Q4_ROUTED_DECODE_RANKED");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}
inline int expert_for(int layer) {
    if (decode_ranked()) return layer == 3 ? 158 : layer == 18 ? 24 : -1;
    return layer == 0 ? 227 : layer == 8 ? 220 : -1;
}
// Only a top-k graph with a working resident slot stamps its argsort with this name.
constexpr char marked_sort[] = "q4.routed.prefill.argsort";
inline bool weight_trial() {
    static const bool enabled = [] {
        const char *v = std::getenv("Q4_ROUTED_WEIGHT_TRIAL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled || decode_ranked();
}
inline bool supports_width(int n) {
    return n == 128 || (weight_trial() && n > 0 && n < 128);
}
inline int min_hits() {
    static const int limit = [] {
        const char *env = std::getenv("Q4_ROUTED_MIN_HITS");
        if (!env) return 1;
        char *end = nullptr;
        long n = std::strtol(env, &end, 10);
        if (!*env || *end || n < 1 || n > 128)
            throw std::runtime_error("Q4_ROUTED_MIN_HITS expects 1..128");
        return static_cast<int>(n);
    }();
    return limit;
}
}
