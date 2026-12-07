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

    set(input "${CMAKE_SOURCE_DIR}/core/src/engine/session.cpp")
    file(READ "${input}" text)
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

