#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4_routing {
inline bool decode_ranked() {
    static const bool enabled = [] {
        const char *v = std::getenv("Q4_ROUTED_DECODE_RANKED");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}
inline bool pool_enabled() {
    static const bool enabled = [] {
        const char *v = std::getenv("Q4_ROUTED_POOL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}
inline int expert_for(int layer) {
    if (decode_ranked()) return layer == 3 ? 158 : layer == 18 ? 24 : -1;
    return layer == 0 ? 227 : layer == 8 ? 220 : -1;
}
inline bool pool_layer(int layer) {
    return layer == 3 || layer == 18;
}
inline const std::vector<int> &pool_experts(int layer) {
    static const auto experts = [] {
        std::array<std::vector<int>, 40> result;
        const char *dir = std::getenv("Q4_ROUTED_DIR");
        if (!dir) return result;
        for (int il : {3, 18}) {
            std::ifstream file(std::string(dir) + "/layer" + std::to_string(il) + ".experts");
            if (!file) throw std::runtime_error("cannot open routed expert pool list");
            int expert;
            while (file >> expert) {
                if (expert < 0 || expert >= 256)
                    throw std::runtime_error("invalid expert in routed expert pool list");
                if (std::find(result[il].begin(), result[il].end(), expert) == result[il].end())
                    result[il].push_back(expert);
            }
            if (result[il].empty()) throw std::runtime_error("empty routed expert pool list");
        }
        return result;
    }();
    return experts.at(layer);
}
// Only a top-k graph with a working resident slot stamps its argsort with this name.
constexpr char marked_sort[] = "q4.routed.prefill.argsort";
inline bool weight_trial() {
    static const bool enabled = [] {
        const char *v = std::getenv("Q4_ROUTED_WEIGHT_TRIAL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled || decode_ranked() || pool_enabled();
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
