# Apply small, checked source substitutions to private build-directory copies.
# The Qwen4 GGUF uses Qwen3.5 splitting with whole-word lookup before BPE merges.
if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR OR COMMAND qwen4_customize)
    return()
endif()

function(q4_replace before after)
    string(FIND "${text}" "${before}" offset)
    if(offset EQUAL -1)
        message(FATAL_ERROR "Incompatible Harness source: could not find ${before} in ${input}")
    endif()
    string(REPLACE "${before}" "${after}" text "${text}")
    set(text "${text}" PARENT_SCOPE)
endfunction()

function(q4_overlay source_item output)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
    get_target_property(sources llama SOURCES)
    list(FIND sources "${source_item}" index)
    if(index EQUAL -1)
        message(FATAL_ERROR "Missing llama source: ${source_item}")
    endif()
    list(REMOVE_AT sources ${index})
    list(APPEND sources "${output}")
    set_property(TARGET llama PROPERTY SOURCES "${sources}")
    set_source_files_properties("${output}" TARGET_DIRECTORY llama PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
endfunction()

function(qwen4_customize)
    set(src "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/src")
    set(input "${src}/llama-vocab.cpp")
    file(READ "${input}" text)
    q4_replace("tokenizer_pre == \"qwen35\") {\n                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;"
               "tokenizer_pre == \"qwen35\" || tokenizer_pre == \"qwen4\") {\n                ignore_merges = tokenizer_pre == \"qwen4\";\n                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;")
    q4_overlay("llama-vocab.cpp" "${CMAKE_BINARY_DIR}/llama-vocab.cpp")

    set(gpu "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/gpu")
    option(Q4_IQDOT_EXPERIMENT "Build the IQ2_XXS signed-grid benchmark on the SM8850 CPU backend" OFF)
    if(Q4_IQDOT_EXPERIMENT)
        add_executable(q4-dense-check EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/dense-qkv.cpp")
        target_link_libraries(q4-dense-check PRIVATE ggml ggml-base)
        set(input "${src}/llama-model-loader.cpp")
        file(READ "${input}" text)
        q4_replace("        if (!buft) {\n            buft = select_weight_buft" [=[        const char * q4_qkv_layout = getenv("Q4_REPACK_QKV");
        if (!buft && tn.tensor == LLM_TENSOR_ATTN_QKV_GATE && t_meta->type == GGML_TYPE_Q4_K &&
            t_meta->ne[0] == 2048 && t_meta->ne[1] == 12288 && op == GGML_OP_MUL_MAT &&
            q4_qkv_layout && (strcmp(q4_qkv_layout, "1") == 0 ||
                (strcmp(q4_qkv_layout, "half") == 0 && tn.bid >= 0 && tn.bid % 8 < 4))) {
            auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            auto extra = cpu ? (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(cpu), "ggml_backend_dev_get_extra_bufts") : nullptr;
            for (auto p = extra ? extra(cpu) : nullptr; p && *p; ++p) {
                if (strcmp(ggml_backend_buft_name(*p), "CPU_REPACK") == 0 &&
                    weight_buft_supported(hparams, t_meta, op, *p, cpu)) {
                    buft = *p;
                    LLAMA_LOG_INFO("q4-repack: qkv layer=%d\n", tn.bid);
                    break;
                }
            }
        }
        if (!buft) {
            buft = select_weight_buft]=])
        q4_overlay("llama-model-loader.cpp" "${CMAKE_BINARY_DIR}/q4-dense-loader.cpp")
        set(cpu ggml-cpu-android_armv9.2_2)
        set(ggml_src "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/src")
        set(arm_dir "${ggml_src}/ggml-cpu/arch/arm")
        set(input "${arm_dir}/quants.c")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
        file(READ "${input}" text)
        q4_replace("void ggml_vec_dot_iq2_xxs_q8_K(int n," "#include \"iq2-signed-grid.inc\"\nvoid ggml_vec_dot_iq2_xxs_q8_K(int n,")
        q4_replace("    const block_iq2_xxs * GGML_RESTRICT x = vx;" [=[#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (q4_iqdot_enabled && nrc == 1 && (n == 512 || n == 2048)) {
        *s = q4_iqdot_row(n, vx, vy);
        return;
    }
#endif
    const block_iq2_xxs * GGML_RESTRICT x = vx;]=])
        # Derive the inner loop from the same pinned upstream kernel. Keep its
        # compact lookup tables and factor 0.5 into the final block scale.
        string(FIND "${text}" "void ggml_vec_dot_iq2_xxs_q8_K(int n," start)
        string(FIND "${text}" "void ggml_vec_dot_iq2_xs_q8_K(int n," end)
        math(EXPR length "${end} - ${start}")
        string(SUBSTRING "${text}" ${start} ${length} original_dot)
        set(arm_text "${text}")
        set(text "${original_dot}")
        q4_replace("void ggml_vec_dot_iq2_xxs_q8_K(" "static void q4_iqdot_integer(")
        string(FIND "${text}" "#if defined(__aarch64__)" branch)
        string(FIND "${text}" "    const block_iq2_xxs *" after_branch)
        string(SUBSTRING "${text}" 0 ${branch} prefix)
        string(SUBSTRING "${text}" ${after_branch} -1 suffix)
        set(text "${prefix}${suffix}")
        q4_replace("float sumf1 = 0, sumf2 = 0;" "int32x4_t even = vdupq_n_s32(0), odd = vdupq_n_s32(0);")
        q4_replace("sumf1 += vaddvq_s32(p1) * (0.5f + (aux32[1] >> 28));"
                   "even = vmlaq_n_s32(even, p1, 1 + 2 * (aux32[1] >> 28));")
        q4_replace("sumf2 += vaddvq_s32(p2) * (0.5f + (aux32[3] >> 28));"
                   "odd = vmlaq_n_s32(odd, p2, 1 + 2 * (aux32[3] >> 28));")
        q4_replace("sumf += d*(sumf1 + sumf2);" "sumf += d * (0.5f * vaddvq_s32(vaddq_s32(even, odd)));")
        set(integer_dot "${text}")
        set(text "${arm_text}")
        q4_replace("${original_dot}" "${integer_dot}\n${original_dot}")
        q4_replace("    if (q4_iqdot_enabled && nrc == 1" [=[    if (q4_iqdot_integer_enabled && nrc == 1 && (n == 512 || n == 2048)) {
        if (n == 2048 && q4_gate_kernel) {
            static _Thread_local bool logged;
            if (!logged) {
                logged = true;
                static atomic_flag reported = ATOMIC_FLAG_INIT;
                if (!atomic_flag_test_and_set_explicit(&reported, memory_order_relaxed))
                    fprintf(stderr, "q4-iqdot: gate width=2048 kernel=%s\n", q4_gate_kernel == 1 ? "unroll" : "signed");
            }
            *s = q4_gate_kernel == 1 ? q4_gate_row(vx, vy, false) : q4_gate_row(vx, vy, true);
        } else {
            q4_iqdot_integer(n, s, bs, vx, bx, vy, by, nrc);
        }
        return;
    }
    if (q4_iqdot_enabled && nrc == 1]=])
        set(output "${CMAKE_BINARY_DIR}/q4-iqdot-arm.c")
        file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
        get_target_property(cpu_sources ${cpu} SOURCES)
        set(original "ggml-cpu/arch/arm/quants.c")
        if(NOT original IN_LIST cpu_sources)
            message(FATAL_ERROR "Cannot locate ARM quant kernels for ${cpu}")
        endif()
        list(REMOVE_ITEM cpu_sources "${original}")
        list(APPEND cpu_sources "${output}")
        set_property(TARGET ${cpu} PROPERTY SOURCES "${cpu_sources}")
        target_include_directories(${cpu} PRIVATE "${arm_dir}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests")
        set(input "${ggml_src}/ggml-cpu/ggml-cpu.c")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
        file(READ "${input}" text)
        q4_replace("static void ggml_compute_forward_mul_mat_id_one_chunk("
            "#include \"iq2-row-pair.h\"\n#include \"iq2-decode-teams.inc\"\nstatic void ggml_compute_forward_mul_mat_id_one_chunk(")
        q4_replace("    void * wdata_cur = params->wdata;" [=[    if (q4_decode_team_size && type == GGML_TYPE_IQ2_XXS && nth == 4 &&
        ids->ne[1] == 1 && n_ids == 8 && n_as == 256 && ne12 == 1 && ne13 == 1 &&
        (ne11 == 1 || ne11 == 8) && ((ne00 == 2048 && ne01 == 512) || (ne00 == 512 && ne01 == 2048)) &&
        src1->type == GGML_TYPE_F32 && g_expert_ready_hook) {
        q4_iq2_decode_teams(params, dst, q4_decode_team_size);
        return;
    }
    void * wdata_cur = params->wdata;]=])
        option(Q4_TEAM_PROFILE "Measure worker wall time in the generic IQ2 decode kernel" OFF)
        if(Q4_TEAM_PROFILE)
            q4_replace("    void * wdata_cur = params->wdata;" [=[    const bool trace = type == GGML_TYPE_IQ2_XXS && nth == 4 && n_ids == 8 &&
        n_as == 256 && ids->ne[1] == 1 && ne12 == 1 && ne13 == 1 && g_expert_ready_hook;
    const int64_t started = trace ? ggml_time_us() : 0;
    int64_t ready_us = 0, dot_us = 0;
    void * wdata_cur = params->wdata;]=])
            q4_replace("    ggml_barrier(params->threadpool);\n\n    for (int cur_a = 0;"
                "    const int64_t before_barrier = trace ? ggml_time_us() : 0;\n    ggml_barrier(params->threadpool);\n    const int64_t after_barrier = trace ? ggml_time_us() : 0;\n\n    for (int cur_a = 0;")
            q4_replace("            g_expert_ready_hook(src0, cur_a, g_expert_ready_hook_data);"
                "            const int64_t t = trace ? ggml_time_us() : 0;\n            g_expert_ready_hook(src0, cur_a, g_expert_ready_hook_data);\n            if (trace) ready_us += ggml_time_us() - t;")
            q4_replace("            ggml_compute_forward_mul_mat_id_one_chunk("
                "            const int64_t t = trace ? ggml_time_us() : 0;\n            ggml_compute_forward_mul_mat_id_one_chunk(")
            q4_replace("                src0_cur, matrix_rows, row_size, src1_cont, wdata\n            );"
                "                src0_cur, matrix_rows, row_size, src1_cont, wdata\n            );\n            if (trace) dot_us += ggml_time_us() - t;")
            q4_replace("}\n\n/////////////////////////////////\n\nstatic void ggml_compute_forward(" [=[    if (trace) {
        static atomic_uint reports[4];
        // Keep a bounded prefix per worker index, even when graph threads are recreated.
        if (atomic_fetch_add_explicit(&reports[ith], 1, memory_order_relaxed) < 144)
            fprintf(stderr, "q4-team-timing %d %d %lld %lld %lld %lld %lld\n", ith, (int)ne00,
                    (long long)(before_barrier-started), (long long)(after_barrier-before_barrier),
                    (long long)ready_us, (long long)dot_us, (long long)(ggml_time_us()-started));
    }
}

/////////////////////////////////

static void ggml_compute_forward(]=])
        endif()
        q4_replace([=[for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0,]=] [=[int64_t ir0 = iir0;
                if (type == GGML_TYPE_IQ2_XXS && ne00 == q4_iqdot_pair_width && src1->ne[2] == 1) {
                    static _Thread_local bool logged;
                    if (!logged) {
                        logged = true;
                        static atomic_flag reported = ATOMIC_FLAG_INIT;
                        if (!atomic_flag_test_and_set_explicit(&reported, memory_order_relaxed))
                            fprintf(stderr, "q4-iqdot: paired decode width=%d\n", (int)ne00);
                    }
                    for (; ir0 + 1 < MIN(iir0 + blck_0, ir0_end); ir0 += 2)
                        q4_iq2_row_pair(ne00, &tmp[ir0 - iir0], src0_cur + ir0*nb01, nb01, src1_col);
                }
                for (; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0,]=])
        q4_replace("void ggml_cpu_set_expert_ready_hook(ggml_cpu_expert_ready_hook_t hook, void * user_data) {" [=[#include "iq2-ready-order.h"
extern int q4_ready_order;
static q4_ready_query q4_query;
void q4_set_ready_query(q4_ready_query query) { q4_query = query; }
void ggml_cpu_set_expert_ready_hook(ggml_cpu_expert_ready_hook_t hook, void * user_data) {
    q4_query = NULL;]=])
        q4_replace("    // reset current_chunk" [=[    // The per-expert cache line holds one atomic counter. Share the short
    // order in its unused tail, disjoint from the concurrent counter reset.
    _Static_assert(sizeof(atomic_int) + 9 <= CACHE_LINE_SIZE, "expert order capacity");
    unsigned char *sequence = (unsigned char *)atomic_current_chunk[0] + sizeof(atomic_int);
    const bool ordered = q4_ready_order && (q4_ready_order == 1 || q4_query) && g_expert_ready_hook &&
        type == GGML_TYPE_IQ2_XXS && ne00 == 2048 && ne01 == 512 && n_as == 256 &&
        n_ids == 8 && ids->ne[1] == 1 && ne12 == 1 && ne13 == 1 && nth == 4;
    if (ordered && ith == 0) {
        #include "iq2-ready-order.inc"
    }
    // reset current_chunk]=])
        q4_replace("for (int cur_a = 0; cur_a < n_as; ++cur_a) {" [=[for (int index = 0, total = ordered ? sequence[0] : n_as; index < total; ++index) {
        const int cur_a = ordered ? sequence[1 + index] : index;]=])
        q4_replace("static thread_ret_t ggml_graph_compute_thread(void * data) {" "#include \"decode-node-clock.inc\"\nstatic thread_ret_t ggml_graph_compute_thread(void * data) {")
        q4_replace("        // Try fused ops, fall back to normal compute" "        int64_t q4_start = q4_clock_enabled && state->ith == 0 ? q4_clock_begin(node) : 0;\n        // Try fused ops, fall back to normal compute")
        q4_replace("            ggml_barrier(state->threadpool);\n        }\n    }" "            ggml_barrier(state->threadpool);\n        }\n        if (q4_start) q4_clock_end(node, q4_start);\n    }")
        set(output "${CMAKE_BINARY_DIR}/q4-iqdot-cpu.c")
        file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
        get_target_property(cpu_sources ${cpu} SOURCES)
        list(REMOVE_ITEM cpu_sources "ggml-cpu/ggml-cpu.c")
        list(APPEND cpu_sources "${output}")
        set_property(TARGET ${cpu} PROPERTY SOURCES "${cpu_sources}")
        target_include_directories(${cpu} PRIVATE "${ggml_src}/ggml-cpu")
        # Reuse workers only on the immediate graph path. Saved plans and
        # caller-owned pools keep their original ownership and lifetime.
        set(input "${ggml_src}/ggml-cpu/ggml-cpu.cpp")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
        file(READ "${input}" text)
        q4_replace("#include \"ggml-cpu.h\"" "#include \"ggml-cpu.h\"\n#include \"iq2-ready-order.h\"")
        q4_replace("    if (strcmp(name, \"ggml_cpu_set_expert_ready_hook\") == 0)" "    if (strcmp(name, \"q4_set_ready_query\") == 0) return (void *)q4_set_ready_query;\n    if (strcmp(name, \"ggml_cpu_set_expert_ready_hook\") == 0)")
        q4_replace("ggml_threadpool_t   threadpool;" [=[ggml_threadpool_t   threadpool;
    ggml_threadpool_t q4_workers = nullptr;
    bool q4_workers_reused = false;
    const char *q4_workers_option = getenv("Q4_KEEP_WORKERS");
    bool q4_sleep_workers = q4_workers_option && !strcmp(q4_workers_option, "sleep");
    bool q4_reuse_workers = q4_sleep_workers || (q4_workers_option && !strcmp(q4_workers_option, "1"));]=])
        q4_replace("    delete cpu_ctx;" [=[    if (cpu_ctx->q4_workers) ggml_threadpool_free(cpu_ctx->q4_workers);
    delete cpu_ctx;]=])
        q4_replace("    if (cpu_ctx->work_size < cplan.work_size) {" [=[    if (cpu_ctx->q4_reuse_workers && !cplan.threadpool && cplan.n_threads == 4) {
        if (!cpu_ctx->q4_workers) {
            auto params = ggml_threadpool_params_default(4);
            if (cpu_ctx->q4_sleep_workers) params.poll = 0;
            cpu_ctx->q4_workers = ggml_threadpool_new(&params);
        } else if (!cpu_ctx->q4_workers_reused) {
            cpu_ctx->q4_workers_reused = true;
            fprintf(stderr, "q4-workers: reused four CPU workers%s\n", cpu_ctx->q4_sleep_workers ? " poll=0" : "");
        }
        cplan.threadpool = cpu_ctx->q4_workers;
    }
    if (cpu_ctx->work_size < cplan.work_size) {]=])
        set(output "${CMAKE_BINARY_DIR}/q4-workers.cpp")
        file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
        get_target_property(cpu_sources ${cpu} SOURCES)
        if(NOT "ggml-cpu/ggml-cpu.cpp" IN_LIST cpu_sources)
            message(FATAL_ERROR "Cannot locate CPU graph backend for ${cpu}")
        endif()
        list(REMOVE_ITEM cpu_sources "ggml-cpu/ggml-cpu.cpp")
        list(APPEND cpu_sources "${output}")
        set_property(TARGET ${cpu} PROPERTY SOURCES "${cpu_sources}")
    endif()
    option(Q4_DECODE_SLOT_EXPERIMENT "Build a single-token IQ expert worker experiment" OFF)
    if(Q4_DECODE_SLOT_EXPERIMENT OR Q4_IQDOT_EXPERIMENT)
        add_executable(q4-slot-check EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/decode_slots.cpp")
        target_link_libraries(q4-slot-check PRIVATE ggml ggml-base)
    endif()
    if(Q4_DECODE_SLOT_EXPERIMENT)
        set(ggml_src "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/src")
        set(input "${ggml_src}/ggml-cpu/ggml-cpu.c")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
        file(READ "${input}" text)
        q4_replace("const int n_as  = ne02;       // n_expert" "const int n_as = ne02;\n#include \"decode-expert.inc\"")
        set(output "${CMAKE_BINARY_DIR}/q4-decode-cpu.c")
        file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
        get_property(cpu_targets DIRECTORY "${ggml_src}" PROPERTY BUILDSYSTEM_TARGETS)
        foreach(cpu IN LISTS cpu_targets)
            if(cpu MATCHES "^ggml-cpu-android_" AND NOT cpu MATCHES "-feats$")
                get_target_property(cpu_sources ${cpu} SOURCES)
                set(original "ggml-cpu/ggml-cpu.c")
                set(slot_source "${output}")
                if(Q4_IQDOT_EXPERIMENT AND cpu STREQUAL "ggml-cpu-android_armv9.2_2")
                    set(original "${CMAKE_BINARY_DIR}/q4-iqdot-cpu.c")
                    file(READ "${original}" text)
                    q4_replace("const int n_as  = ne02;       // n_expert" "const int n_as = ne02;\n#include \"decode-expert.inc\"")
                    set(slot_source "${CMAKE_BINARY_DIR}/q4-iqdot-slots.c")
                    file(CONFIGURE OUTPUT "${slot_source}" CONTENT "${text}" @ONLY)
                endif()
                if(NOT original IN_LIST cpu_sources)
                    message(FATAL_ERROR "Cannot locate CPU kernel source for ${cpu}")
                endif()
                list(REMOVE_ITEM cpu_sources "${original}")
                list(APPEND cpu_sources "${slot_source}")
                set_property(TARGET ${cpu} PROPERTY SOURCES "${cpu_sources}")
                target_include_directories(${cpu} PRIVATE "${gpu}" "${ggml_src}/ggml-cpu")
            endif()
        endforeach()
    endif()
    # Compose the SM8850 pool with the selected CPU kernel variant.
    set(cpu ggml-cpu-android_armv9.2_2)
    option(Q4_SM8850_OPENMP "Use the NDK OpenMP runtime for the ARMv9.2 CPU variant" OFF)
    if(Q4_SM8850_OPENMP)
        target_compile_definitions(${cpu} PRIVATE GGML_USE_OPENMP)
        target_compile_options(${cpu} PRIVATE -fopenmp)
        target_link_options(${cpu} PRIVATE -fopenmp -static-openmp)
    endif()
    set(ggml_src "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/src")
    set(c_source "ggml-cpu/ggml-cpu.c")
    set(cpp_source "ggml-cpu/ggml-cpu.cpp")
    if(Q4_IQDOT_EXPERIMENT)
        set(c_source "${CMAKE_BINARY_DIR}/q4-iqdot-cpu.c")
        set(cpp_source "${CMAKE_BINARY_DIR}/q4-workers.cpp")
    endif()
    if(Q4_DECODE_SLOT_EXPERIMENT)
        if(Q4_IQDOT_EXPERIMENT)
            set(c_source "${CMAKE_BINARY_DIR}/q4-iqdot-slots.c")
        else()
            set(c_source "${CMAKE_BINARY_DIR}/q4-decode-cpu.c")
        endif()
    endif()
    get_target_property(cpu_sources ${cpu} SOURCES)
    foreach(lang IN ITEMS c cpp)
        set(input "${${lang}_source}")
        if(NOT input IN_LIST cpu_sources)
            message(FATAL_ERROR "Missing CPU graph source: ${input}")
        endif()
        list(REMOVE_ITEM cpu_sources "${input}")
        if(NOT IS_ABSOLUTE "${input}")
            set(input "${ggml_src}/${input}")
            set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
        endif()
        file(READ "${input}" text)
        if(Q4_SM8850_OPENMP)
            if(lang STREQUAL "c")
                q4_replace("            if (!getenv(\"KMP_BLOCKTIME\")) {" [=[            fprintf(stderr, "q4-openmp: blocktime_ms=%d\n", kmp_get_blocktime());
            if (!getenv("KMP_BLOCKTIME")) {]=])
            endif()
        elseif(lang STREQUAL "c")
            q4_replace("uint32_t     poll;" "int q4_wait_ms;\n    uint32_t     poll;")
            q4_replace("struct ggml_cplan * cplan) {\n\n    struct ggml_threadpool * threadpool =" "struct ggml_cplan * cplan, int wait_ms) {\n\n    struct ggml_threadpool * threadpool =")
            q4_replace("threadpool->poll             = tpp->poll;" "threadpool->poll = tpp->poll;\n        threadpool->q4_wait_ms = wait_ms;")
            q4_replace("return ggml_threadpool_new_impl(tpp, NULL, NULL);" "return ggml_threadpool_new_impl(tpp, NULL, NULL, -1);")
            q4_replace("ggml_threadpool_new_impl(&ttp, cgraph, cplan);" "ggml_threadpool_new_impl(&ttp, cgraph, cplan, -1);")
            q4_replace("const uint64_t n_rounds = 1024UL" "#include \"worker-poll.inc\"\n    const uint64_t n_rounds = 1024UL")
            string(APPEND text "\n#include \"worker-pool.h\"\nstruct ggml_threadpool *q4_worker_pool_new(int threads, int wait_ms) {\n    struct ggml_threadpool_params params = ggml_threadpool_params_default(threads);\n    return ggml_threadpool_new_impl(&params, NULL, NULL, wait_ms);\n}\n")
        else()
            q4_replace("struct ggml_backend_cpu_context {" "#include \"worker-pool.hpp\"\nstruct ggml_backend_cpu_context {\n    Q4WorkerPool q4_pool;")
            q4_replace("if (cpu_ctx->work_size < cplan.work_size)" "cpu_ctx->q4_pool.attach(cplan);\n    if (cpu_ctx->work_size < cplan.work_size)")
        endif()
        set(output "${CMAKE_BINARY_DIR}/q4-timed-pool.${lang}")
        file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
        list(APPEND cpu_sources "${output}")
    endforeach()
    set(input "${ggml_src}/ggml-cpu/ops.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    if(NOT "ggml-cpu/ops.cpp" IN_LIST cpu_sources)
        message(FATAL_ERROR "Missing CPU operator source")
    endif()
    file(READ "${input}" text)
    q4_replace("#include <algorithm>" "#include <algorithm>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <mutex>")
    q4_replace("        // For K=1, write directly" "#include \"gdn-rows.inc\"\n        // For K=1, write directly")
    set(output "${CMAKE_BINARY_DIR}/q4-cpu-ops.cpp")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
    list(REMOVE_ITEM cpu_sources "ggml-cpu/ops.cpp")
    list(APPEND cpu_sources "${output}")
    set_property(TARGET ${cpu} PROPERTY SOURCES "${cpu_sources}")
    target_include_directories(${cpu} PRIVATE "${gpu}" "${ggml_src}/ggml-cpu")
    set(shader "${CMAKE_BINARY_DIR}/ple.spv.inc")
    add_custom_command(OUTPUT "${shader}"
        COMMAND "${Q4_GLSLC}" --target-env=vulkan1.0 -O -mfmt=num -o "${shader}" "${gpu}/ple.comp"
        DEPENDS "${gpu}/ple.comp" VERBATIM)
    set(shader_outputs "${shader}")
    if(Q4_IQDOT_EXPERIMENT)
        set(single_shader "${CMAKE_BINARY_DIR}/ple-single.spv.inc")
        add_custom_command(OUTPUT "${single_shader}"
            COMMAND "${Q4_GLSLC}" --target-env=vulkan1.0 -DQ4_SINGLE_TOKEN=1 -O -mfmt=num -o "${single_shader}" "${gpu}/ple.comp"
            DEPENDS "${gpu}/ple.comp" VERBATIM)
        list(APPEND shader_outputs "${single_shader}")
        set_source_files_properties("${gpu}/ple-vulkan.cpp" TARGET_DIRECTORY llama PROPERTIES COMPILE_DEFINITIONS Q4_SINGLE_PLE)
        set_source_files_properties("${gpu}/ple-vulkan.cpp" PROPERTIES COMPILE_DEFINITIONS Q4_SINGLE_PLE)
    endif()
    add_custom_target(q4-ple-shader DEPENDS ${shader_outputs})
    add_dependencies(llama q4-ple-shader)
    target_sources(llama PRIVATE "${gpu}/ple-vulkan.cpp")
    set_source_files_properties("${gpu}/ple-vulkan.cpp" TARGET_DIRECTORY llama PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    target_include_directories(llama PRIVATE "${gpu}" "${CMAKE_BINARY_DIR}" "${src}")
    target_link_libraries(llama PRIVATE vulkan)
    add_executable(q4-ple-probe EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/ple_gpu_probe.cpp" "${gpu}/ple-vulkan.cpp")
    add_executable(q4-gate-up-check EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/decode_gate_up.cpp")
    target_link_libraries(q4-gate-up-check PRIVATE ggml ggml-base)
    add_dependencies(q4-ple-probe q4-ple-shader)
    target_include_directories(q4-ple-probe PRIVATE "${gpu}" "${CMAKE_BINARY_DIR}")
    target_link_libraries(q4-ple-probe PRIVATE ggml-base vulkan)
    set(input "${src}/llama-model.cpp")
    file(READ "${input}" text)
    q4_replace("#include \"models/models.h\"" "#include \"qwen4-model.hpp\"")
    q4_replace("new llama_model_qwen4exp(params)" "new qwen4_android_model(params)")
    q4_replace("if (arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0) {"
               [=[// At most top_k visible cells: QSA keeps every complete pool and the
                        // incomplete tail. The ordinary causal mask selects the same cells.
                        const bool full_window_qsa = arch == LLM_ARCH_QWEN4EXP &&
                            getenv("Q4_GPU_PLE") && !getenv("Q4_FULL_QSA") &&
                            cparams.n_seq_max == 1 && cparams.causal_attn &&
                            params.ctx_type != LLAMA_CONTEXT_TYPE_MTP && hparams.swa_type == LLAMA_SWA_TYPE_NONE &&
                            cparams.n_ctx_seq > 0 && cparams.n_ctx_seq <= hparams.indexer_top_k &&
                            hparams.indexer_kpool > 1 && hparams.indexer_kpool_select_tail;
                        if (full_window_qsa) {
                            LLAMA_LOG_INFO("q4-qsa: causal mask covers all %u cells (indexer top_k=%u)\n",
                                           cparams.n_ctx_seq, hparams.indexer_top_k);
                        }
                        if (arch == LLM_ARCH_QWEN4EXP && hparams.indexer_head_size > 0 && !full_window_qsa) {]=])
    q4_overlay("llama-model.cpp" "${CMAKE_BINARY_DIR}/q4-model.cpp")

    # PLE reuses the row-ID buffer and the bigram XOR for each trigram.
    set(input "${src}/models/qwen4exp.cpp")
    file(READ "${input}" text)
    q4_replace("std::vector<llama_token> prev;" "std::vector<llama_token> prev;\n    std::vector<int32_t> idx;")
    q4_replace("std::vector<int32_t> idx(n_heads * n_tokens);" "idx.resize(n_heads * n_tokens);")
    q4_replace("std::vector<int64_t> ctx(n_gram);" "std::array<int64_t, LLAMA_MAX_PLE_NGRAM> ctx;")
    q4_replace("for (int64_t n = 2; n <= n_gram; ++n) {\n            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];\n            for (int64_t j = 1; j < n; ++j) {\n                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];\n            }"
               "uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];\n        for (int64_t n = 2; n <= n_gram; ++n) {\n            mixed ^= (uint64_t) ctx[n - 1] * hparams.ple_layer_multipliers[n - 1];")
    q4_replace("#include \"models.h\"" "#include \"qwen4-model.hpp\"")
    q4_replace("ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);\n    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);" "#include \"ple-graph.inc\"")
    target_include_directories(llama PRIVATE "${src}/models")
    q4_overlay("${input}" "${CMAKE_BINARY_DIR}/qwen4exp.cpp")

    set(input "${src}/models/dflash.cpp")
    file(READ "${input}" text)
    q4_replace("    // Everything below indexes [.., tokens_per_block, n_blocks]" [=[    int cpu_begin = -1;
    const char *placement = std::getenv("Q4_DFLASH_DEVICE");
    if (placement && std::strcmp(placement, "htp-cpu-selector") == 0 && g.backend_cpu && g.sched) {
        for (auto *head : {candidates, unary, gate}) ggml_build_forward_expand(g.gf, head);
        cpu_begin = ggml_graph_n_nodes(g.gf);
    }
    // Everything below indexes [.., tokens_per_block, n_blocks]]=])
    q4_replace("    ggml_build_forward_expand(g.gf, packed);\n}\n\nstatic void build_lilicorr_scores" [=[    ggml_build_forward_expand(g.gf, packed);
    if (cpu_begin >= 0) {
        for (int i = cpu_begin; i < ggml_graph_n_nodes(g.gf); ++i) {
            auto *node = ggml_graph_node(g.gf, i);
            if (!node->view_src && ggml_backend_supports_op(g.backend_cpu, node))
                ggml_backend_sched_set_tensor_backend(g.sched, node, g.backend_cpu);
        }
    }
}

static void build_lilicorr_scores]=])
    q4_overlay("${input}" "${CMAKE_BINARY_DIR}/q4-dflash.cpp")

    option(Q4_ROUTED_EXPERIMENT "Build the two-expert prefill placement experiment" OFF)
    if(Q4_ROUTED_EXPERIMENT)
        target_compile_definitions(llama PRIVATE Q4_ROUTED_EXPERIMENT)
        set(input "${src}/llama-graph.cpp")
        file(READ "${input}" text)
        q4_replace("#include \"llama-model.h\"" "#include \"qwen4-model.hpp\"\n#include \"routed-expert.hpp\"")
        q4_replace("ggml_tensor * experts = build_experts(cur, selected_experts, cache.slots, true);"
                   "#include \"routed-graph.inc\"")
        q4_overlay("llama-graph.cpp" "${CMAKE_BINARY_DIR}/q4-graph.cpp")
    endif()

    set(input "${CMAKE_SOURCE_DIR}/core/src/engine/session.cpp")
    file(READ "${input}" text)
    option(Q4_GATE_UP_EXPERIMENT "Stream Qwen4 IQ2_S layers with on-disk paired gate/up projections" OFF)
    if(Q4_GATE_UP_EXPERIMENT)
        q4_replace("ggml_tensor * t = L.proj[p].tensor;\n            if (!t) return o.fail" [=[ggml_tensor * t = L.proj[p].tensor;
            // In the checked mixed layout the paired tensor occupies slot 1.
            if (o.layout.suffix[1] == "q4_paired_or_gate" && il < 8 && p == 2 && !t) continue;
            if (!t) return o.fail]=])
    endif()
    set(extension "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/htp-output.inc")
    q4_replace("    llama_model_kv_override kv_overrides[2];" "#include \"${extension}\"\n    llama_model_kv_override kv_overrides[2];")
    q4_replace("        llama_model * d = llama_model_load_from_file(cfg.spec.dflash_model.c_str(), hp);" [=[        const char *draft_device = std::getenv("Q4_DFLASH_DEVICE");
        llama_model_tensor_buft_override selector[2] = {};
        if (draft_device && (std::strcmp(draft_device, "htp") == 0 ||
                             std::strcmp(draft_device, "htp-cpu-selector") == 0)) {
            if (!q4_devices[0]) return o.fail("DFlash HTP requested without an HTP target");
            hp.devices = q4_devices;
            hp.n_gpu_layers = llama_model_default_params().n_gpu_layers;
            if (std::strcmp(draft_device, "htp-cpu-selector") == 0) {
                selector[0] = {"^selector_(prev|next)\\.weight$", ggml_backend_cpu_buffer_type()};
                hp.tensor_buft_overrides = selector;
                log_printf(LogLevel::Info, "Qwen4 DFlash selector requested on CPU");
            }
            log_printf(LogLevel::Info, "Qwen4 DFlash draft placement requested on %s",
                       ggml_backend_dev_name(q4_devices[0]));
        }
        llama_model * d = llama_model_load_from_file(cfg.spec.dflash_model.c_str(), hp);]=])
    set(output "${CMAKE_BINARY_DIR}/q4-session.cpp")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    get_target_property(core_sources bmoe_core SOURCES)
    list(FIND core_sources "src/engine/session.cpp" index)
    if(index EQUAL -1)
        message(FATAL_ERROR "Cannot locate the session implementation")
    endif()
    list(REMOVE_AT core_sources ${index})
    list(APPEND core_sources "${output}")
    set_property(TARGET bmoe_core PROPERTY SOURCES "${core_sources}")
    target_include_directories(bmoe_core PRIVATE "${CMAKE_SOURCE_DIR}/core/src/engine")

    set(input "${CMAKE_SOURCE_DIR}/core/src/moe/router_hook.cpp")
    file(READ "${input}" text)
    if(Q4_GATE_UP_EXPERIMENT)
        q4_replace("if (capturing_) {\n        if (ask) capture_sources(t);" [=[if (ask && !capturing_ && t->op == GGML_OP_MUL_MAT_ID && t->ne[2] == 1 &&
            t->src[0] && t->src[0]->type == GGML_TYPE_IQ2_S) {
            int layer = -1;
            const auto suffix = tn::weight_suffix(t->src[0]->name, layer);
            if (layer >= 0 && layer < 8 && (suffix == "ffn_gate_up_exps" || suffix == "ffn_gate_exps")) {
                static std::atomic<unsigned> seen{0};
                if (!(seen.fetch_or(1u << layer, std::memory_order_relaxed) & (1u << layer)))
                    std::fprintf(stderr, "q4-gate-up: layer=%d rows=%lld tensor=%s\n",
                                 layer, (long long)t->ne[0], t->src[0]->name);
            }
        }
        if (capturing_) {
        if (ask) capture_sources(t);]=])
    endif()
    if(Q4_ROUTED_EXPERIMENT)
        target_include_directories(bmoe_core PRIVATE "${gpu}")
        q4_replace("#include <cmath>" "#include <cmath>\n#include \"routed-policy.hpp\"")
        q4_replace("        source_->load_layer(il, gathered_.data(), (int) gathered_.size());"
                   [=[        const int resident = q4_routing::expert_for(il);
        if (resident >= 0 && q4_routing::supports_width(nt) && nu == 8 && !drop_armed() && t->src[0] &&
            std::strcmp(t->src[0]->name, q4_routing::marked_sort) == 0) {
            const int hits = std::count(gathered_.begin(), gathered_.end(), resident);
            const char *mode = std::getenv("Q4_ROUTED_SKIP_IQ");
            const bool skip = mode && std::strcmp(mode, "1") == 0 && hits >= q4_routing::min_hits();
            std::fprintf(stderr, "q4-demand: layer=%d expert=%d hits=%d skip=%d\n", il, resident, hits, int(skip));
            if (skip) {
                auto demand = gathered_;
                std::replace(demand.begin(), demand.end(), resident, -1);
                source_->load_layer(il, demand.data(), (int)demand.size());
            } else {
                source_->load_layer(il, gathered_.data(), (int)gathered_.size());
            }
        } else if (q4_routing::pool_enabled() && q4_routing::pool_layer(il) && nt == 1 && nu == 8 &&
                   !drop_armed() && t->src[0] &&
                   std::strcmp(t->src[0]->name, q4_routing::marked_sort) == 0) {
            auto demand = gathered_;
            const auto &pool = q4_routing::pool_experts(il);
            bool skipped = false;
            const char *mode = std::getenv("Q4_ROUTED_SKIP_IQ");
            if (mode && std::strcmp(mode, "1") == 0) {
                for (int expert : pool) {
                    const int hits = std::count(demand.begin(), demand.end(), expert);
                    if (hits >= q4_routing::min_hits()) {
                        std::replace(demand.begin(), demand.end(), expert, -1);
                        skipped = true;
                    }
                }
            }
            source_->load_layer(il, demand.data(), (int)demand.size());
            std::fprintf(stderr, "q4-demand-pool: layer=%d skip=%d\n", il, int(skipped));
        } else {
            source_->load_layer(il, gathered_.data(), (int)gathered_.size());
        }]=])
    endif()
    if(Q4_EXPERT_PROBES)
        add_executable(q4-expert-probe EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/expert_probe.cpp")
        target_link_libraries(q4-expert-probe PRIVATE ggml ggml-base)
        q4_replace("#include <cmath>" "#include <cmath>\n#include \"${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/capture-route.hpp\"")
        q4_replace("    if (row_source_ && ask) serve_rows(t);" [=[
    const bool q4_probe_barrier = q4_capture_route(t, ask);
    if (row_source_ && ask) serve_rows(t);]=])
        q4_replace("return ctrace_iso || want_topk" "return q4_probe_barrier || ctrace_iso || want_topk")
    endif()
    q4_replace("#include <cmath>" "#include <cmath>\n#include <cstdlib>")
    q4_replace("bool RouterHook::on_eval(ggml_tensor * t, bool ask) {" [=[bool RouterHook::on_eval(ggml_tensor * t, bool ask) {
    // Sample the actual graph allocation of the first linear-attention projection.
    if (ask && t->op == GGML_OP_MUL_MAT && std::strcmp(t->name, "linear_attn_qkvz-0") == 0 &&
        std::getenv("Q4_HTP_QKV") && t->buffer && t->src[0]->buffer) {
        static std::atomic_flag seen_single = ATOMIC_FLAG_INIT, seen_batch = ATOMIC_FLAG_INIT;
        auto &seen = t->ne[1] == 1 ? seen_single : seen_batch;
        if (!seen.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "q4-dense: qkv layer=0 width=%lld weight=%s output=%s\n",
                (long long)t->ne[1], ggml_backend_buffer_name(t->src[0]->buffer), ggml_backend_buffer_name(t->buffer));
    }]=])
    q4_replace("    // Submit il+2:" [=[    // Sample once per decode graph. Stop both speculative reads and the
    // prediction GEMV when demand has used fewer than one in four loads.
    if (il == 0 && std::getenv("Q4_PREFETCH_EXPERTS") &&
        std::strcmp(std::getenv("Q4_PREFETCH_EXPERTS"), "adaptive") == 0) {
        const auto s = source_->stats();
        if (s.spec_experts >= 128 && s.spec_useful * 4 < s.spec_experts) {
            wd_tripped_ = true;
            log_printf(LogLevel::Info, "predict-prefetch disarmed: %lld useful of %lld loaded",
                       s.spec_useful, s.spec_experts);
            return;
        }
    }
    // Submit il+2:]=])
    set(output "${CMAKE_BINARY_DIR}/stream-router-hook.cpp")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    get_target_property(core_sources bmoe_core SOURCES)
    if(NOT "src/moe/router_hook.cpp" IN_LIST core_sources)
        message(FATAL_ERROR "Cannot locate stream router")
    endif()
    list(REMOVE_ITEM core_sources "src/moe/router_hook.cpp")
    list(APPEND core_sources "${output}")
    set_property(TARGET bmoe_core PROPERTY SOURCES "${core_sources}")
    target_include_directories(bmoe_core PRIVATE "${CMAKE_SOURCE_DIR}/core/src/moe")
    if(Q4_GATE_UP_EXPERIMENT)
        set(input "${CMAKE_SOURCE_DIR}/core/src/moe/expert_layout.cpp")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
        file(READ "${input}" text)
        q4_replace("    for (int p = 0; p < n_slots; ++p) {" [=[    if (suffix[1] == "q4_paired_or_gate") {
        int slot = -1;
        if (sfx == "ffn_down_exps") slot = 0;
        if (il < 8 && sfx == "ffn_gate_up_exps") slot = 1;
        if (il >= 8 && sfx == "ffn_gate_exps") slot = 1;
        if (il >= 8 && sfx == "ffn_up_exps") slot = 2;
        if (slot >= 0) il_out = il;
        return slot;
    }
    for (int p = 0; p < n_slots; ++p) {]=])
        q4_replace("    const auto first = per_layer.begin();" [=[    if (n_expert == 256 && per_layer.size() == 41) {
        const std::set<std::string> paired{"ffn_down_exps", "ffn_gate_up_exps"};
        const std::set<std::string> split{"ffn_down_exps", "ffn_gate_exps", "ffn_up_exps"};
        bool match = true;
        for (int i = 0; i < 41; ++i) {
            auto it = per_layer.find(i);
            if (it == per_layer.end() || it->second != (i < 8 ? paired : split)) { match = false; break; }
        }
        if (match) {
            out.ok = true;
            out.n_slots = 3;
            out.suffix[0] = "ffn_down_exps";
            out.suffix[1] = "q4_paired_or_gate";
            out.suffix[2] = "ffn_up_exps";
            for (auto &kv : per_layer) out.layers.push_back(kv.first);
            return out;
        }
    }
    const auto first = per_layer.begin();]=])
        set(output "${CMAKE_BINARY_DIR}/q4-expert-layout.cpp")
        file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
        get_target_property(core_sources bmoe_core SOURCES)
        list(REMOVE_ITEM core_sources "src/moe/expert_layout.cpp")
        list(APPEND core_sources "${output}")
        set_property(TARGET bmoe_core PROPERTY SOURCES "${core_sources}")
    endif()

    set(input "${CMAKE_SOURCE_DIR}/core/src/moe/expert_stream_source.cpp")
    file(READ "${input}" text)
    option(Q4_WAVE_ORDER_EXPERIMENT "Test gate-first expert reads during top-8 decode" OFF)
    if(Q4_WAVE_ORDER_EXPERIMENT)
        q4_replace("bool published = false; // a two-wave batch publishes inside the staging branch" [=[bool published = false;
    static const bool gate_first = [] {
        const char *opt = std::getenv("Q4_GATE_FIRST");
        return opt && std::strcmp(opt, "1") == 0;
    }();
    // Slot IDs also index readiness flags and file extents. Permute visits only.
    int order[] = {0, 1, 2};
    static_assert(ExpertLayout::max_slots == 3, "review projection visit order");
    if (gate_first && !load_all_ && n_expert_ == 256 && n_ids == 8 && top_k_ == 8 &&
        L.proj[0].tensor && L.proj[1].tensor && L.proj[2].tensor &&
        std::strstr(L.proj[0].tensor->name, ".ffn_down_exps.weight") &&
        std::strstr(L.proj[1].tensor->name, ".ffn_gate_exps.weight") &&
        std::strstr(L.proj[2].tensor->name, ".ffn_up_exps.weight")) {
        order[0] = 1; order[1] = 2; order[2] = 0;
        static std::atomic_flag reported = ATOMIC_FLAG_INIT;
        if (!reported.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "q4-wave: decode gate up down\n");
    }]=])
        q4_replace("// at its canonical offset e*slice. Emit projection-major.\n        for (int p = 0; p < ExpertLayout::max_slots; ++p) {"
                   "// at its canonical offset e*slice. Emit projection-major.\n        for (int p : order) {")
        q4_replace("const int p0 = [&] {\n            for (int p = 0; p < ExpertLayout::max_slots; ++p)"
                   "const int p0 = [&] {\n            for (int p : order)")
        q4_replace("for (int p = 0; p < ExpertLayout::max_slots; ++p)\n                emit_proj(p);" "for (int p : order) emit_proj(p);")
        q4_replace("for (int p = 0; p < ExpertLayout::max_slots; ++p)\n                    if (p != p0) emit_proj(p);" "for (int p : order) if (p != p0) emit_proj(p);")
    endif()
    if(Q4_IQDOT_EXPERIMENT)
        q4_replace("#include <chrono>" "#include <chrono>\n#include \"tests/io-placement.hpp\"")
        q4_replace("void ExpertStreamSource::io_worker(int lane) {" "void ExpertStreamSource::io_worker(int lane) {\n    q4_place_reader(lane);")
        q4_replace("#include <cmath>" "#include <cmath>\n#include \"tests/iq2-ready-order.h\"")
        q4_replace("    set_hook_(&ExpertStreamSource::c_expert_ready, this);" "    set_hook_(&ExpertStreamSource::c_expert_ready, this);\n#include \"ready-query.inc\"")
    endif()
    if(Q4_ROUTED_EXPERIMENT)
        q4_replace("#include <cmath>" "#include <cmath>\n#include \"routed-policy.hpp\"")
        q4_replace("    if (window < 0) return false;" [=[    if (window < 0) return false;
    static const bool observe_routed = std::getenv("Q4_ROUTED_TRACE_IO") != nullptr;
    if (observe_routed && j.expert >= 0 && j.expert == q4_routing::expert_for(j.layer)) {
        std::fprintf(stderr, "q4-read: layer=%d expert=%d spec=%d requested=%llu window=%lld\n",
                     int(j.layer), int(j.expert), int(j.spec), (unsigned long long)j.nbytes, window);
    }]=])
    endif()
    q4_replace("#include <cmath>" "#include <cmath>\n#include <cstdlib>\n#include \"adjacent-read.hpp\"")
    q4_replace("void ExpertStreamSource::io_drain(int lane, uint64_t my_gen) {"
               [=[void ExpertStreamSource::io_drain(int lane, uint64_t my_gen) {
    static const bool pair_reads = [] {
        const char * value = std::getenv("Q4_ADJACENT_READ");
        return value && std::strcmp(value, "1") == 0;
    }();]=])
    q4_replace("IoJob j;\n        {\n            std::lock_guard<std::mutex> lk(io_mtx_);\n            if (batch_gen_ != my_gen"
               "IoJob j;\n        int second_flag = -1;\n        {\n            std::lock_guard<std::mutex> lk(io_mtx_);\n            if (batch_gen_ != my_gen")
    q4_replace("j = jobs_[next_idx_++];" [=[j = jobs_[next_idx_++];
            // Leave a job for each other lane. Preserve per-expert tracing when enabled.
            if (pair_reads && !io_trace_on_ && batch_njobs_ - next_idx_ >= (size_t) io_threads_ &&
                q4_adjacent_demand(j, jobs_[next_idx_])) {
                second_flag = jobs_[next_idx_++].flag;
                j.nbytes *= 2;
            }]=])
    q4_replace("if (j.flag >= 0) {" [=[if (second_flag >= 0) {
            static std::atomic_flag traced = ATOMIC_FLAG_INIT;
            if (!traced.test_and_set(std::memory_order_relaxed))
                log_printf(LogLevel::Info, "q4-adjacent-read: paired demand transfer, %llu bytes",
                           (unsigned long long) j.nbytes);
            ready_[(size_t) second_flag].gen.store(batch_flag_gen_, std::memory_order_seq_cst);
        }
        if (j.flag >= 0) {]=])
    q4_replace("if (++done_cnt_ == batch_njobs_) io_cv_done_.notify_all();"
               "done_cnt_ += second_flag >= 0 ? 2 : 1;\n        if (done_cnt_ == batch_njobs_) io_cv_done_.notify_all();")
    set(output "${CMAKE_BINARY_DIR}/q4-expert-stream.cpp")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    get_target_property(core_sources bmoe_core SOURCES)
    if(NOT "src/moe/expert_stream_source.cpp" IN_LIST core_sources)
        message(FATAL_ERROR "Cannot locate the expert stream source")
    endif()
    list(REMOVE_ITEM core_sources "src/moe/expert_stream_source.cpp")
    list(APPEND core_sources "${output}")
    set_property(TARGET bmoe_core PROPERTY SOURCES "${core_sources}")
    target_include_directories(bmoe_core PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")

    set(input "${CMAKE_SOURCE_DIR}/server/json_util.cpp")
    file(READ "${input}" text)
    q4_replace([=[{"prefill_s", s.prefill_seconds},]=] [=[{"prefill_s", s.prefill_seconds},
                {"prefill_stall_s", s.prefill_stall_seconds},
                {"prefill_io_s", s.prefill_io_seconds},
                {"prefill_mgmt_s", s.prefill_mgmt_seconds},
                {"spec_read_mib", s.moe_spec_read_mib},
                {"spec_experts", s.moe_spec_experts},
                {"spec_useful", s.moe_spec_useful},]=])
    set(output "${CMAKE_BINARY_DIR}/stream-json-util.cpp")
    file(CONFIGURE OUTPUT "${output}" CONTENT "${text}" @ONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${input}")
    get_target_property(server_sources bmoe_server_core SOURCES)
    if(NOT "json_util.cpp" IN_LIST server_sources)
        message(FATAL_ERROR "Cannot locate server metrics")
    endif()
    list(REMOVE_ITEM server_sources "json_util.cpp")
    list(APPEND server_sources "${output}")
    set_property(TARGET bmoe_server_core PROPERTY SOURCES "${server_sources}")
    target_include_directories(bmoe_server_core PRIVATE "${CMAKE_SOURCE_DIR}/server")

    add_executable(qwen4-stream "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/engine.cpp")
    target_compile_features(qwen4-stream PRIVATE cxx_std_17)
    target_link_libraries(qwen4-stream PRIVATE ggml-base)
    add_library(qwen4-service SHARED "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/engine.cpp")
    target_compile_definitions(qwen4-service PRIVATE Q4_ANDROID_SERVICE)
    if(Q4_PROFILE_APK_NPU)
        target_compile_definitions(qwen4-service PRIVATE Q4_PROFILE_APK_NPU)
    endif()
    target_link_libraries(qwen4-service PRIVATE bmoe_server ggml ggml-base)
    set_target_properties(qwen4-service PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/app")
endfunction()
cmake_language(DEFER CALL qwen4_customize)

