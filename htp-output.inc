// Inserted into Session::Impl::load_model before llama_model_load_from_file.
// Only the final vocabulary projection receives a device allocation. The CPU owns
// attention, recurrent state, PLE and every expert that the flash reader rebinds.
ggml_backend_dev_t q4_devices[2] = {nullptr, nullptr};
llama_model_tensor_buft_override q4_weights[2] = {};
if (const char *module = std::getenv("Q4_HTP_MODULE")) {
    if (!ggml_backend_dev_by_name("HTP0") && !ggml_backend_load(module))
        return o.fail("Could not load the Hexagon backend from " + std::string(module));
    q4_devices[0] = ggml_backend_dev_by_name("HTP0");
    if (!q4_devices[0]) return o.fail("The Hexagon backend did not register HTP0");
    q4_weights[0] = {"^output\\.weight$", ggml_backend_dev_buffer_type(q4_devices[0])};
    mparams.devices = q4_devices;
    mparams.n_gpu_layers = 0;
    mparams.tensor_buft_overrides = q4_weights;
    log_printf(LogLevel::Info, "Qwen4 vocabulary projection requested on %s", ggml_backend_dev_name(q4_devices[0]));
}
