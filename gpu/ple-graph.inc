    auto *kw = model.layers[il].ple_key;
    auto *vw = model.layers[il].ple_value;
    const auto &owner = static_cast<const qwen4_android_model &>(model);
    auto host_bf16 = [](ggml_tensor *w, int rows) {
        return w->type == GGML_TYPE_BF16 && ggml_is_matrix(w) && ggml_is_contiguous(w) &&
               w->ne[0] == 2048 && w->ne[1] == rows && w->data && w->buffer &&
               ggml_backend_buffer_is_host(w->buffer);
    };
    ggml_tensor *key = nullptr, *value = nullptr;
    if (getenv("Q4_GPU_PLE") && n_tokens <= 64 && emb->ne[0] == 2048 &&
            emb->type == GGML_TYPE_F32 && ggml_is_contiguous(emb) &&
            loras->empty() && (!hdmd || (hdmd->rot.count(kw) == 0 && hdmd->rot.count(vw) == 0)) &&
            (!prec_policy || (prec_policy->prec_src1.empty() && prec_policy->prec_acc.empty())) &&
            host_bf16(kw, 8192) && host_bf16(vw, 2048)) {
        std::call_once(owner.gpu_init, [&] { owner.ple_gpu = PleVulkan::create(kw, vw); });
        if (owner.ple_gpu && owner.ple_gpu->active()) {
            ggml_tensor *args[] = {emb};
            auto *both = ggml_custom_4d(ctx0, GGML_TYPE_F32, 10240, n_tokens, 1, 1, args, 1,
                                         PleVulkan::compute, 1, owner.ple_gpu.get());
            ggml_set_name(both, "qwen4.ple_gpu_key_value");
            key = ggml_view_2d(ctx0, both, 8192, n_tokens, 8192*sizeof(float), 0);
            value = ggml_view_2d(ctx0, both, 2048, n_tokens, 2048*sizeof(float), 8192*n_tokens*sizeof(float));
        }
    }
    if (!key) {
        key = build_lora_mm(kw, emb);
        value = build_lora_mm(vw, emb);
    }
