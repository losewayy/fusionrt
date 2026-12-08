<script lang="ts">
  import type { Copy } from './i18n'
  import { bandwidthLabel, percentLabel, sizeLabel, type Placement } from './runtime'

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
  {#if placement.moe_window_bytes !== undefined && placement.moe_window_bytes > 0}
    <div><dt>{t.moeWindow}</dt><dd>{sizeLabel(placement.moe_window_bytes)}{placement.moe_windows ? ` · ${placement.moe_windows}×` : ''}</dd></div>
  {/if}
  {#if placement.moe_pcie_frac !== undefined && placement.moe_pcie_frac >= 0}
    <div><dt>{t.moePcieFrac}</dt><dd>{placement.moe_pcie_frac === 0 ? t.off : percentLabel(placement.moe_pcie_frac)}</dd></div>
  {/if}
  <div><dt>{t.requiredDevice}</dt><dd>{sizeLabel(placement.required_device_bytes)}</dd></div>
  <div><dt>{t.deviceBudget}</dt><dd>{sizeLabel(placement.device_budget_bytes)}</dd></div>
  {#if placement.attached_device_bytes > 0}
    <div><dt>{t.attachedMemory}</dt><dd>{sizeLabel(placement.attached_device_bytes)}</dd></div>
  {/if}
  {#if placement.host_kv_budget_bytes !== undefined && placement.host_kv_budget_bytes > 0}
    <div><dt>{t.hostKvBudget}</dt><dd>{sizeLabel(placement.host_kv_budget_bytes)}</dd></div>
  {/if}
  {#if placement.host_checkpoint_budget_bytes !== undefined && placement.host_checkpoint_budget_bytes > 0}
    <div><dt>{t.hostCheckpointBudget}</dt><dd>{sizeLabel(placement.host_checkpoint_budget_bytes)}</dd></div>
  {/if}
  {#if placement.tier3_ssd_bytes !== undefined && placement.tier3_ssd_bytes > 0}
    <div><dt>{t.tier3Ssd}</dt><dd>{sizeLabel(placement.tier3_ssd_bytes)}</dd></div>
  {/if}
  {#if placement.tier3_ram_lru_bytes !== undefined && placement.tier3_ram_lru_bytes > 0}
    <div><dt>{t.tier3RamLru}</dt><dd>{sizeLabel(placement.tier3_ram_lru_bytes)}</dd></div>
  {/if}
  {#if placement.storage_read_256k_gbps !== undefined && placement.storage_read_256k_gbps > 0}
    <div><dt>{t.storageReadBw}</dt><dd>{bandwidthLabel(placement.storage_read_256k_gbps)}</dd></div>
  {/if}
  {#if estimated}
    <div><dt>{t.kv}</dt><dd>{placement.kv_dtype.toUpperCase()}</dd></div>
    <div><dt>{t.activeBudget}</dt><dd>{placement.max_active_tokens.toLocaleString()}</dd></div>
  {/if}
</dl>
