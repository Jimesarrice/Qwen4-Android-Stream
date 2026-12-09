#pragma once

#include <cstdint>

// Both slices must belong to the same projection allocation. No gap, padding,
// conversion, or copy is allowed between their on-disk or destination ranges.
template<class Job>
bool q4_adjacent_demand(const Job &first, const Job &next) {
    constexpr uint64_t max_slice = 1u << 20; // a paired transfer is at most 2 MiB
    if (first.flag < 0 || next.flag < 0 || first.file != next.file ||
        first.layer != next.layer || first.proj != next.proj ||
        first.nbytes == 0 || first.nbytes > max_slice || next.nbytes != first.nbytes)
        return false;
    const auto dst = reinterpret_cast<uintptr_t>(first.dst);
    const auto next_dst = reinterpret_cast<uintptr_t>(next.dst);
    return next.expert > first.expert && next.expert - first.expert == 1 &&
           next.off >= first.off && next.off - first.off == first.nbytes &&
           next_dst >= dst && next_dst - dst == first.nbytes;
}
