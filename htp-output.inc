// Inserted into Session::Impl::load_model before llama_model_load_from_file.
// The optional dense projection experiment leaves all routed experts with the reader.
ggml_backend_dev_t q4_devices[2] = {nullptr, nullptr};
llama_model_tensor_buft_override q4_weights[3] = {};
if (const char *module = std::getenv("Q4_HTP_MODULE")) {
    if (!ggml_backend_dev_by_name("HTP0") && !ggml_backend_load(module))
        return o.fail("Could not load the Hexagon backend from " + std::string(module));
    q4_devices[0] = ggml_backend_dev_by_name("HTP0");
    if (!q4_devices[0]) return o.fail("The Hexagon backend did not register HTP0");
    q4_weights[0] = {"^output\\.weight$", ggml_backend_dev_buffer_type(q4_devices[0])};
    if (const char *mode = std::getenv("Q4_HTP_QKV")) {
        if (std::strcmp(mode, "1") != 0) return o.fail("Q4_HTP_QKV expects 1");
        q4_weights[1] = {"^blk\\.([0-9]|[1-3][0-9])\\.attn_qkv_gate\\.weight$",
                         ggml_backend_dev_buffer_type(q4_devices[0])};
    }
    mparams.devices = q4_devices;
    mparams.n_gpu_layers = 0;
    if (const char *trunk = std::getenv("Q4_HTP_TRUNK")) {
        if (std::strcmp(trunk, "1") != 0) return o.fail("Q4_HTP_TRUNK expects 1");
        // Keep the demand-paged expert tensors, CPU router inputs and both
        // token tables accessible to the original streamer. Keep PLE on Adreno.
        q4_weights[1] = {R"(.*(_exps|ffn_gate_inp|token_embd|ple_key|ple_value)\.weight$)",
                         ggml_backend_cpu_buffer_type()};
        mparams.n_gpu_layers = llama_model_default_params().n_gpu_layers;
        log_printf(LogLevel::Info, "Qwen4 dense trunk requested on HTP0 with host-streamed experts");
    }
    mparams.tensor_buft_overrides = q4_weights;
    log_printf(LogLevel::Info, "Qwen4 vocabulary projection requested on %s", ggml_backend_dev_name(q4_devices[0]));
}
