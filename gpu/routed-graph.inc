    ggml_tensor * experts;
    const char * sidecar = std::getenv("Q4_ROUTED_DIR");
    const char * device = std::getenv("Q4_ROUTED_DEVICE");
    const bool pool = q4_routing::pool_enabled();
    if (arch == LLM_ARCH_QWEN4EXP && sidecar && device &&
        (pool ? (n_tokens == 1 && q4_routing::pool_layer(il)) : q4_routing::expert_for(il) >= 0) &&
        q4_routing::supports_width(n_tokens) && n_embd == 2048 && n_expert == 256 && n_expert_used == 8 &&
        selected_experts->ne[0] == 8 && selected_experts->type == GGML_TYPE_I32 &&
        cur->type == GGML_TYPE_F32 && cur->nb[0] == sizeof(float) &&
        !cache.slots && !cache.cpu_ids && can_cpu_share && type_op == LLM_FFN_SILU &&
        hparams.swiglu_clamp_exp[il] == 0 && !up_exps_s && !gate_exps_s && !down_exps_s &&
        !up_exps_b && !gate_exps_b && !gate_up_exps_b && down_exps &&
        down_exps->ne[0] == 512 && down_exps->ne[1] == 2048 && down_exps->ne[2] == 256 &&
        selected_experts->op == GGML_OP_VIEW && selected_experts->src[0] &&
        selected_experts->src[0]->op == GGML_OP_ARGSORT && !selected_experts_in &&
        (gate_up_exps || (gate_exps && up_exps))) {
        const auto & owner = static_cast<const qwen4_android_model &>(model);
        const int index = il;
        if (pool && n_tokens == 1) {
            std::call_once(owner.routed_pool_init[index], [&] {
                owner.routed_pool[index] = std::make_shared<RoutedExpertPool>(il, sidecar, device);
            });
            auto *slot = owner.routed_pool[index].get();
            ggml_set_name(selected_experts->src[0], q4_routing::marked_sort);
            ggml_tensor * id_args[] = {selected_experts, cur};
            auto *masked = ggml_custom_4d(ctx0, GGML_TYPE_I32, 8, n_tokens, 1, 1,
                                         id_args, 2, RoutedExpertPool::mask, 1, slot);
            ggml_backend_sched_set_tensor_backend(sched, masked, backend_cpu);
            auto *ordinary = build_experts(cur, selected_experts, masked, false);
            ggml_tensor * args[] = {cur, selected_experts, masked};
            experts = ggml_custom_inplace(ctx0, ordinary, args, 3, RoutedExpertPool::merge, 1, slot);
            ggml_backend_sched_set_tensor_backend(sched, experts, backend_cpu);
        } else {
            std::call_once(owner.routed_init[index], [&] {
                owner.routed[index] = std::make_shared<RoutedExpert>(il, sidecar, device);
            });
            auto *slot = owner.routed[index].get();
            ggml_set_name(selected_experts->src[0], q4_routing::marked_sort);
            ggml_tensor * id_args[] = {selected_experts, cur};
            const bool async_mask = n_tokens == 1 && std::getenv("Q4_ROUTED_ASYNC");
            auto *masked = ggml_custom_4d(ctx0, GGML_TYPE_I32, 8, n_tokens, 1, 1,
                                         id_args, async_mask ? 2 : 1, RoutedExpert::mask, 1, slot);
            ggml_backend_sched_set_tensor_backend(sched, masked, backend_cpu);
            auto *ordinary = build_experts(cur, selected_experts, masked, false);
            ggml_tensor * args[] = {cur, selected_experts, masked};
            experts = ggml_custom_inplace(ctx0, ordinary, args, 3, RoutedExpert::merge, 1, slot);
            ggml_backend_sched_set_tensor_backend(sched, experts, backend_cpu);
        }
    } else {
        experts = build_experts(cur, selected_experts, cache.slots, true);
    }
