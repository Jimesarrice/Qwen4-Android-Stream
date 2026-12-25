package dev.aiharness.device

/** Profiles describe kernels implemented in the shipped DSP library. */
internal object QstreamPlatform {
    private val modelCode = Regex("(?<![A-Z0-9])SM(?:8550|8650|8750|8850)(?![A-Z0-9])")
    fun arch(soc: String): Int? = when (modelCode.find(soc.uppercase(java.util.Locale.ROOT))?.value) {
        "SM8550" -> 73
        "SM8650" -> 75
        "SM8750" -> 79
        "SM8850" -> 81
        else -> null
    }

    fun compatibleEnvironment(environment: Map<String, String>, arch: Int): Map<String, String> {
        require(arch in setOf(73, 75, 79, 81))
        if (arch == 81) return environment
        return environment.filterKeys { it !in legacyDisabled }
    }

    private val legacyDisabled = setOf(
        "HMX", "HMX_Q4", "HMX_Q4_OVERLAP", "HMX_Q2_MIN", "HMX_DENSE", "HMX_DENSE_OVERLAP",
        "MOE_PREFILL", "MOE_DMA_STAGE", "HC_PREFILL", "DFLASH_HTP", "DFLASH_DSP_HEAD",
        "GDN_DECODE_HTP", "OVERLAP_GDN_COMMIT", "DSP_PLE", "DSP_QSA",
        "PREFILL_WORKERS", "PREFILL_QUEUE_MASK", "PREFILL_SPIN", "DENSE_CHUNK",
        "VECTOR_SILU",
        // CPU numbering and capacity weighting were measured only on SM8850.
        "COMPUTE_CPUS", "PROJECTION_WEIGHT",
        "OMP_PHASES", "OMP_PREFILL_MS", "OMP_DECODE_MS",
        "DRAFT_LOW_FLOOR",
    ).map { "QSTREAM_$it" }.toSet()
}
