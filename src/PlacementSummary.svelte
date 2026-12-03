<script lang="ts">
  import type { Copy } from './i18n'
  import { sizeLabel, type Placement } from './runtime'

  let { t, placement, estimated = false }: { t: Copy; placement: Placement; estimated?: boolean } = $props()
</script>

<dl class="metric-list">
  <div><dt>{t.gpuResidentLayers}</dt><dd>{placement.gpu_resident_layers} / {placement.total_layers}</dd></div>
  {#if placement.host_streamed_weight_bytes > 0}
    <div><dt>{t.streamedWeights}</dt><dd>{sizeLabel(placement.host_streamed_weight_bytes)}</dd></div>
  {/if}
  {#if placement.total_experts > 0}
    <div><dt>{t.gpuResidentExperts}</dt><dd>{placement.gpu_resident_experts.toLocaleString()} / {placement.total_experts.toLocaleString()}</dd></div>
  {/if}
  <div><dt>{t.requiredDevice}</dt><dd>{sizeLabel(placement.required_device_bytes)}</dd></div>
  <div><dt>{t.deviceBudget}</dt><dd>{sizeLabel(placement.device_budget_bytes)}</dd></div>
  {#if placement.attached_device_bytes > 0}
    <div><dt>{t.attachedMemory}</dt><dd>{sizeLabel(placement.attached_device_bytes)}</dd></div>
  {/if}
  {#if estimated}
    <div><dt>{t.kv}</dt><dd>{placement.kv_dtype.toUpperCase()}</dd></div>
    <div><dt>{t.activeBudget}</dt><dd>{placement.max_active_tokens.toLocaleString()}</dd></div>
  {/if}
</dl>
