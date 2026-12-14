#pragma once
#include <sched.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// SM8850 experiment. Apply to this reader thread only, within the inherited cpuset.
static void q4_place_reader(int lane) {
    const char *mode = std::getenv("Q4_IO_PLACEMENT");
    if (!mode || std::strcmp(mode, "0-3") != 0) return;
    cpu_set_t before, requested, actual;
    CPU_ZERO(&requested);
    for (int i = 0; i < 4; ++i) CPU_SET(i, &requested);
    bool ok = sched_getaffinity(0, sizeof(before), &before) == 0;
    for (int i = 0; ok && i < 4; ++i) ok = CPU_ISSET(i, &before);
    ok = ok && sched_setaffinity(0, sizeof(requested), &requested) == 0
            && sched_getaffinity(0, sizeof(actual), &actual) == 0 && CPU_EQUAL(&actual, &requested);
    std::fprintf(stderr, "q4-reader: lane=%d mask=%s\n", lane, ok ? "0-3" : "unavailable");
}
