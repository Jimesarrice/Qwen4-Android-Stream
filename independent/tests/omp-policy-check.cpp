#include "omp-phase-policy.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>

template <class F> void rejects(F fn) {
    bool rejected = false;
    try { fn(); } catch (const std::runtime_error &) { rejected = true; }
    assert(rejected);
}
int main() {
    for (int arch : {73, 75, 79}) {
        const auto p = OmpPhasePolicy::select(arch, "1", "0", "1");
        assert(!p.enabled);
    }
    assert(!OmpPhasePolicy::select(81, nullptr, nullptr, nullptr).enabled);
    assert(!OmpPhasePolicy::select(81, "0", "bad", "bad").enabled);
    const auto defaults = OmpPhasePolicy::select(81, "1", nullptr, nullptr);
    assert(defaults.enabled && defaults.prefill_ms == 0 && defaults.decode_ms == 30);
    const auto configured = OmpPhasePolicy::select(81, "1", "1", "2000");
    assert(configured.prefill_ms == 1 && configured.decode_ms == 2000);
    rejects([]{OmpPhasePolicy::select(81, "x", "0", "30");});
    for (const char *bad : {"", "-1", "2001", "1ms", "21474836470000000000", " 1"})
        rejects([=]{OmpPhasePolicy::milliseconds(bad, 30);});
    puts("OMP_POLICY_PASS");
}
