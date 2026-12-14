#pragma once
#include "shape.h"
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <stdexcept>
#include <unistd.h>

// Each 32-output panel groups the 16 packed bit planes, then 16 scale/min
// byte vectors, followed by two FP32 vectors. The source remains Q2_K.
inline void repack_expert_panels(const uint8_t *src, uint8_t *dst) {
    for (int b = 0; b < EXPERT_BYTES / (8 * TILE); ++b, dst += PANEL_BYTES) {
        for (int t = 0; t < 8; ++t, src += TILE) {
            memcpy(dst + 256 * t, src, 256);
            memcpy(dst + 2048 + t * 64, src + 256, 64);
            auto bits = vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t *>(src + 320)));
            auto out = reinterpret_cast<float *>(dst + 2560) + 8 * t;
            vst1q_f32(out, vcvt_f32_f16(vget_low_f16(bits)));
            vst1q_f32(out + 4, vcvt_f32_f16(vget_high_f16(bits)));
        }
    }
}

inline void read_expert(int fd, int id, uint8_t *destination, uint8_t *scratch, bool packed_file) {
    size_t bytes = packed_file ? PANEL_EXPERT : EXPERT_BYTES;
    auto buffer = scratch ? scratch : destination;
    for (size_t done = 0; done < bytes;) {
        ssize_t count = pread(fd, buffer + done, bytes - done, off_t(id) * bytes + done);
        if (count < 0 && errno == EINTR)
            continue;
        if (count <= 0)
            throw std::runtime_error("short expert shard read");
        done += count;
    }
    if (scratch)
        repack_expert_panels(scratch, destination);
}
