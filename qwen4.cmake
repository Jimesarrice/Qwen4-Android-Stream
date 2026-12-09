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
        q4_iqdot_integer(n, s, bs, vx, bx, vy, by, nrc);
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
    endif()
    option(Q4_DECODE_SLOT_EXPERIMENT "Build a single-token IQ expert worker experiment" OFF)
    if(Q4_DECODE_SLOT_EXPERIMENT)
        add_executable(q4-slot-check EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tests/decode_slots.cpp")
        target_link_libraries(q4-slot-check PRIVATE ggml ggml-base)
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
                if(NOT "ggml-cpu/ggml-cpu.c" IN_LIST cpu_sources)
                    message(FATAL_ERROR "Cannot locate CPU kernel source for ${cpu}")
                endif()
                list(REMOVE_ITEM cpu_sources "ggml-cpu/ggml-cpu.c")
                list(APPEND cpu_sources "${output}")
                set_property(TARGET ${cpu} PROPERTY SOURCES "${cpu_sources}")
                target_include_directories(${cpu} PRIVATE "${gpu}" "${ggml_src}/ggml-cpu")
            endif()
        endforeach()
    endif()
    set(shader "${CMAKE_BINARY_DIR}/ple.spv.inc")
    add_custom_command(OUTPUT "${shader}"
        COMMAND "${Q4_GLSLC}" --target-env=vulkan1.0 -O -mfmt=num -o "${shader}" "${gpu}/ple.comp"
        DEPENDS "${gpu}/ple.comp" VERBATIM)
    add_custom_target(q4-ple-shader DEPENDS "${shader}")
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

