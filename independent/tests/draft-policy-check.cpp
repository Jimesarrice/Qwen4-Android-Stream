#include "draft-policy.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>

struct PreviousDepth {
    int ceiling, width, take = 0, offered = 0, rounds = 0;
    bool adaptive;
    PreviousDepth(int limit, bool adapt, bool short_prompt)
        : ceiling(limit), width(adapt ? std::min(short_prompt ? 5 : 3, limit) : limit), adaptive(adapt) {}
    void observe(int steps, int accepted) {
        if (!adaptive || steps != width || ceiling <= 3) return;
        offered += steps; take += accepted;
        if (++rounds < 4) return;
        if (take * 5 >= offered * 4) width = std::min(ceiling, width + 2);
        else if (take * 5 < offered * 3) width = std::max(3, width - 2);
        take = offered = rounds = 0;
    }
};

int main() {
    for (int arch : {73, 75, 79}) {
        assert(!qstream_low_draft_floor(arch, 12861, "1"));
        assert(!qstream_low_draft_floor(arch, 12861, "invalid"));
    }
    assert(!qstream_low_draft_floor(81, 12861, nullptr));
    assert(!qstream_low_draft_floor(81, 12861, "0"));
    assert(!qstream_low_draft_floor(81, 1024, "1"));
    assert(qstream_low_draft_floor(81, 1025, "1"));
    bool rejected = false;
    try { qstream_low_draft_floor(81, 12861, "yes"); }
    catch (const std::runtime_error &) { rejected = true; }
    assert(rejected);
    // Deterministic traces cover every initial width and policy mode.
    for (int limit = 1; limit <= 7; ++limit)
        for (bool adapt : {false, true})
            for (bool short_prompt : {false, true})
                for (unsigned seed = 0; seed < 64; ++seed) {
                    DraftDepth actual(limit, adapt, short_prompt);
                    DraftDepth short_opt_in(limit, adapt, short_prompt, short_prompt);
                    PreviousDepth previous(limit, adapt, short_prompt);
                    unsigned rng = seed;
                    for (int round = 0; round < 128; ++round) {
                        rng = rng * 1664525u + 1013904223u;
                        int budget = int(rng % 9);
                        int steps = std::min(previous.width, budget);
                        int accepted = int((rng >> 8) % unsigned(steps + 1));
                        assert(actual.next(budget) == steps);
                        assert(short_opt_in.next(budget) == steps);
                        actual.observe(steps, accepted);
                        short_opt_in.observe(steps, accepted);
                        previous.observe(steps, accepted);
                    }
                }
    DraftDepth low(5, true, false, true);
    assert(low.next(99) == 3);
    for (int i = 0; i < 4; ++i) low.observe(3, 0);
    assert(low.next(99) == 1);
    for (int i = 0; i < 4; ++i) low.observe(1, 1);
    assert(low.next(99) == 3);
    for (int i = 0; i < 4; ++i) low.observe(3, 3);
    assert(low.next(99) == 5);
    assert(low.next(0) == 0 && low.next(1) == 1);
    DraftDepth truncated(5, true, false, true);
    for (int i = 0; i < 8; ++i) truncated.observe(1, 0);
    assert(truncated.next(99) == 3);
    puts("DRAFT_POLICY_PASS");
}
