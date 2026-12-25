#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>

// Opt-in only. Older architectures and short prompts retain their policy.
inline bool qstream_low_draft_floor(int arch, std::size_t prompt_tokens, const char *mode) {
    if (arch != 81 || !mode || !std::strcmp(mode, "0")) return false;
    if (std::strcmp(mode, "1"))
        throw std::runtime_error("QSTREAM_DRAFT_LOW_FLOOR must be 0 or 1");
    return prompt_tokens > 1024;
}

// Update only from verified prefixes. A four-round window keeps a single
// surprising token from switching the verifier between width buckets.
class DraftDepth {
    const int ceiling;
    const bool adaptive;
    const int floor;
    int width, take = 0, offered = 0, rounds = 0;
public:
    std::array<int, 8> histogram{};
    int changes = 0;
    DraftDepth(int limit, bool adapt, bool short_prompt, bool low_floor = false)
        : ceiling(limit), adaptive(adapt),
          floor(low_floor && !short_prompt ? 1 : 3),
          width(adapt ? std::min(short_prompt ? 5 : 3, limit) : limit) {}
    int next(int budget) const { return std::min(width, budget); }
    void observe(int steps, int accepted) {
        ++histogram[steps];
        if (!adaptive || steps != width || ceiling <= floor) return;
        offered += steps;
        take += accepted;
        if (++rounds < 4) return;
        int old = width;
        if (take * 5 >= offered * 4)
            width = std::min(ceiling, width + 2);
        else if (take * 5 < offered * 3)
            width = std::max(floor, width - 2);
        changes += old != width;
        take = offered = rounds = 0;
    }
};
