#ifndef QSTREAM_PLATFORM_POLICY_H
#define QSTREAM_PLATFORM_POLICY_H

/* These capabilities describe implemented kernels, not the entire hardware ISA. */
enum { QSTREAM_PLATFORM_ABI = 1, QSTREAM_PLATFORM_WORDS = 8 };
enum { QSTREAM_CAP_HVX_EXPERTS = 1, QSTREAM_CAP_FUSED_V81 = 2 };
static inline int qstream_supported_arch(int arch) {
    return arch == 73 || arch == 75 || arch == 79 || arch == 81;
}
static inline int qstream_decode_arch(unsigned value) {
    value &= 255;
    return (int)((value >> 4) * 10 + (value & 15));
}
static inline int qstream_arch_from_soc(const char *soc) {
    if (!soc) return 0;
    for (const char *p = soc; *p; ++p) {
        if (p != soc && ((p[-1] >= 'A' && p[-1] <= 'Z') ||
                        (p[-1] >= '0' && p[-1] <= '9'))) continue;
        const char *codes[] = {"SM8550", "SM8650", "SM8750", "SM8850"};
        const int arches[] = {73, 75, 79, 81};
        for (int i = 0; i < 4; ++i) {
            int j = 0;
            while (codes[i][j] && p[j] && codes[i][j] == p[j]) ++j;
            if (j == 6 && !(p[j] >= '0' && p[j] <= '9') &&
                !(p[j] >= 'A' && p[j] <= 'Z')) return arches[i];
        }
    }
    return 0;
}
#endif
