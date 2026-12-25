package dev.aiharness.device

import org.junit.Assert.*
import org.junit.Test

class QstreamPlatformTest {
    @Test fun selectsSupportedSocWithOemSuffix() {
        assertEquals(73, QstreamPlatform.arch("SM8550"))
        assertEquals(75, QstreamPlatform.arch("sm8650-ab"))
        assertEquals(79, QstreamPlatform.arch("Qualcomm SM8750-AC"))
        assertEquals(81, QstreamPlatform.arch("SM8850"))
        listOf("SM87500", "SM8750X", "XSM8750", "SM8450", "", "Tensor").forEach {
            assertNull(it, QstreamPlatform.arch(it))
        }
    }

    @Test fun legacyKeepsCpuVerificationAndHvxExperts() {
        val options = mapOf(
            "QSTREAM_HMX_DENSE" to "1", "QSTREAM_MOE_PREFILL" to "1",
            "QSTREAM_DFLASH_HTP" to "1", "QSTREAM_PREFILL_WORKERS" to "8",
            "QSTREAM_DENSE_CHUNK" to "1024", "QSTREAM_COMPUTE_CPUS" to "6,7,0,1,2,3",
            "QSTREAM_PROJECTION_WEIGHT" to "125", "QSTREAM_GDN_DECODE_HTP" to "1",
            "QSTREAM_VECTOR_SILU" to "1",
            "QSTREAM_OMP_PHASES" to "1", "QSTREAM_OMP_PREFILL_MS" to "0",
            "QSTREAM_OMP_DECODE_MS" to "30",
            "QSTREAM_Q8_I8MM" to "1", "QSTREAM_PANEL_DMA" to "1", "QSTREAM_VOCAB_BATCH" to "1",
            "QSTREAM_WINDOW" to "32768", "ADSP_LIBRARY_PATH" to "/runtime/v79",
        )
        for (arch in listOf(73, 75, 79)) {
            assertEquals(setOf("QSTREAM_Q8_I8MM", "QSTREAM_PANEL_DMA", "QSTREAM_VOCAB_BATCH",
                "QSTREAM_WINDOW", "ADSP_LIBRARY_PATH"), QstreamPlatform.compatibleEnvironment(options, arch).keys)
        }
        assertEquals(options, QstreamPlatform.compatibleEnvironment(options, 81))
    }

    @Test fun sm8850RetainsPhaseWaitOverrides() {
        val options = mapOf("QSTREAM_OMP_PHASES" to "1", "QSTREAM_OMP_PREFILL_MS" to "0",
            "QSTREAM_OMP_DECODE_MS" to "1", "QSTREAM_THREADS" to "6")
        assertEquals(options, QstreamPlatform.compatibleEnvironment(options, 81))
        for (arch in listOf(73, 75, 79))
            assertEquals(mapOf("QSTREAM_THREADS" to "6"), QstreamPlatform.compatibleEnvironment(options, arch))
    }

    @Test fun lowDraftFloorIsV81Only() {
        val options = mapOf("QSTREAM_DRAFT_LOW_FLOOR" to "1", "QSTREAM_ADAPT_DRAFT" to "1")
        assertEquals(options, QstreamPlatform.compatibleEnvironment(options, 81))
        for (arch in listOf(73, 75, 79))
            assertEquals(mapOf("QSTREAM_ADAPT_DRAFT" to "1"), QstreamPlatform.compatibleEnvironment(options, arch))
    }
}
