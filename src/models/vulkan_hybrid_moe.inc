// A partially resident layer must submit/read its routes before computing
// the CPU complement. Fully resident MoE never enters this path.
void append_hybrid_moe(VkContext& ctx, VulkanDispatch::Batch& batch, const VulkanMoeWeights& layer,
                       VulkanDispatch::MoeScratch& moe, const Tensor& input, const Tensor& output,
                       int hidden, int rows, std::unique_ptr<CpuWorkers>& workers, CpuMoeWorkspace& workspace) {
    VulkanDispatch::append_moe_route(batch, layer, moe, input, hidden, rows);
    const auto flush = [&] {
        execute_batch(ctx, batch);
        batch.ops.clear();
        batch.push.clear();
    };
    flush();
    const auto ids = ctx.download(moe.indices);
    const auto* indices = ids.data<int32_t>();
    const std::span routes{indices, static_cast<size_t>(rows) * layer.cfg.top_k};
    const auto is_cold = [&](int id) {
        return id >= 0 && (layer.expert_to_slot.empty() || layer.expert_to_slot[id] < 0);
    };
    VulkanDispatch::append_moe_experts(batch, layer, moe, input, output, hidden, rows);
    if (std::any_of(routes.begin(), routes.end(), is_cold)) {
        const auto weights = ctx.download(moe.weights);
        const auto normalized = ctx.download(moe.normalized);
        HostTensor cold({rows, hidden}, DType::F32);
        if (!workers) workers = std::make_unique<CpuWorkers>();
        const auto start = std::chrono::steady_clock::now();
        const int count = cpu_moe_accumulate_layer(workers.get(), workspace, layer.cpu_gate, layer.cpu_up,
            layer.cpu_down, indices, weights.data<float>(), 0, 0, rows, layer.cfg.top_k,
            normalized.data<float>(), cold.data<float>(), CpuMoeMode::ParallelQ8_1, layer.router_scale.vk_buffer != 0,
            layer.cpu_gate_scale.data<float>(), layer.cpu_up_scale.data<float>(),
            layer.expert_to_slot.empty() ? nullptr : layer.expert_to_slot.data());
        if (layer.cache && layer.cache_hardware.cpu_q4_gemv_gbps <= 0) {
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
            if (ns > 0) layer.cache_hardware.cpu_q4_gemv_gbps = vulkan_detail::cache_copy_bytes(layer) * count / ns;
        }
        const auto update = ctx.upload(cold, false);
        VulkanDispatch::append_scale_add(batch, output, update, output, rows, hidden, 1.f, 1.f);
    }
    if (layer.cache && MoeDecodeScope::active_for(&ctx)) {
        flush();
        vulkan_detail::update_expert_cache(ctx, layer, routes);
    }
}
