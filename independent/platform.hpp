#pragma once
#include "platform-policy.h"
#include "remote.h"
#include "qstream.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif

static int qstream_selected_arch = 0;

static int qstream_platform_setup() {
    using Query = decltype(&remote_handle_control);
    auto query = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT, "remote_handle_control"));
    remote_dsp_capability cap{};
    cap.domain = 3;
    cap.attribute_ID = ARCH_VER;
    const int rc = query ? query(DSPRPC_GET_DSP_INFO, &cap, sizeof cap) : -1;
    int arch = rc == 0 ? qstream_decode_arch(cap.capability) : 0;
    const char *source = "driver";
#ifdef __ANDROID__
    char soc[PROP_VALUE_MAX] = {};
    if (!arch) {
        __system_property_get("ro.soc.model", soc);
        arch = qstream_arch_from_soc(soc);
        source = "soc-property";
    }
#endif
    if (!qstream_supported_arch(arch))
        throw std::runtime_error("unsupported or unknown Hexagon architecture, driver rc=" +
                                 std::to_string(rc) + " arch=" + std::to_string(arch));
    const int detected = arch;
    if (const char *value = getenv("QSTREAM_COMPAT_ARCH")) {
        size_t used = 0;
        arch = std::stoi(value, &used);
        if (used != std::strlen(value) || !qstream_supported_arch(arch) || arch > detected)
            throw std::runtime_error("QSTREAM_COMPAT_ARCH must select a supported ISA no newer than the device");
    }
    qstream_selected_arch = arch;
    fprintf(stderr, "platform detected=v%d selected=v%d source=%s query_rc=%d profile=%s\n",
            detected, arch, source, rc, arch >= 81 ? "fused-v81" : "cpu-hvx-compat");
    if (arch < 81) {
        // Keep CPU I8MM caches, CPU draft verification and streamed HVX experts.
        // The corresponding fused RPCs are unsupported stubs in legacy skels.
        const char *disabled[] = {
            "HMX", "HMX_Q4", "HMX_Q4_OVERLAP", "HMX_Q2_MIN", "HMX_DENSE", "HMX_DENSE_OVERLAP",
            "MOE_PREFILL", "MOE_DMA_STAGE", "HC_PREFILL", "DFLASH_HTP", "DFLASH_DSP_HEAD",
            "GDN_DECODE_HTP", "OVERLAP_GDN_COMMIT", "DSP_PLE", "DSP_QSA",
            "PREFILL_WORKERS", "PREFILL_QUEUE_MASK", "PREFILL_SPIN", "DENSE_CHUNK",
            "VECTOR_SILU", "COMPUTE_CPUS", "PROJECTION_WEIGHT",
            "OMP_PHASES", "OMP_PREFILL_MS", "OMP_DECODE_MS", "DRAFT_LOW_FLOOR"
        };
        for (const char *suffix : disabled) {
            const auto key = std::string("QSTREAM_") + suffix;
            if (getenv(key.c_str())) {
                fprintf(stderr, "platform disabled=%s reason=legacy-skel\n", key.c_str());
                unsetenv(key.c_str());
            }
        }
        const char *checks[] = {"QSTREAM_CHECK_HMX_DENSE", "QSTREAM_CHECK_MOE_PREFILL",
            "QSTREAM_CHECK_GDN_PREFILL", "QSTREAM_CHECK_GQA_PREFILL", "QSTREAM_CHECK_DFLASH_HTP"};
        for (const char *key : checks)
            if (getenv(key)) throw std::runtime_error(std::string(key) + " requires fused-v81 kernels");
    }
    return arch;
}

static void qstream_platform_verify(remote_handle64 handle, bool json = false) {
    int info[QSTREAM_PLATFORM_WORDS] = {};
    const int rc = qstream_platform_info(handle, info, QSTREAM_PLATFORM_WORDS);
    if (rc || info[0] != QSTREAM_PLATFORM_ABI || info[1] != qstream_selected_arch ||
        !(info[5] & QSTREAM_CAP_HVX_EXPERTS) ||
        (info[1] >= 81 && !(info[5] & QSTREAM_CAP_FUSED_V81)))
        throw std::runtime_error("DSP platform mismatch, rc=" + std::to_string(rc) +
            " selected=" + std::to_string(qstream_selected_arch) + " loaded=" +
            std::to_string(info[1]) + ". Check ADSP_LIBRARY_PATH and matching skel.");
    fprintf(stderr, "platform loaded=v%d threads=%d hvx=%d vtcm_bytes=%d capabilities=%d\n",
            info[1], info[2], info[3], info[4], info[5]);
    if (json) printf("{\"abi\":%d,\"arch\":%d,\"threads\":%d,\"hvx\":%d,\"vtcm_bytes\":%d,\"capabilities\":%d}\n",
                     info[0], info[1], info[2], info[3], info[4], info[5]);
}
