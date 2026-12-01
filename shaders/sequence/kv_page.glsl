// Keep in sync with VulkanSessionManager::page_tokens. Only cache addresses
// use physical positions; masking, windowing and RoPE stay in logical order.
#ifdef FUSIONRT_PAGED_KV
layout(std430, binding = KV_PAGE_BINDING) readonly buffer KvPageTable { uint kv_pages[]; };
#endif

uint kv_physical_token(uint logical_token) {
#ifdef FUSIONRT_PAGED_KV
    return kv_pages[logical_token >> 7u] * 128u + (logical_token & 127u);
#else
    return logical_token;
#endif
}
