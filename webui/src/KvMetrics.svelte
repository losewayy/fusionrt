<script lang="ts">
  import type { Copy } from './i18n'
  import { sizeLabel, type Health } from './runtime'
  import { grouped } from './telemetry'

  let { t, health }: { t: Copy; health: Health } = $props()
</script>

<div><dt>{t.kvMemory}</dt><dd>{sizeLabel(health.kv_bytes)}</dd></div>
<div><dt>{t.reservedKV}</dt><dd>{sizeLabel(health.kv_reserved_bytes)}</dd></div>
{#if health.kv_vram_budget_bytes}
  <div><dt>{t.kvVramBudget}</dt><dd>{sizeLabel(health.kv_vram_budget_bytes)}</dd></div>
{/if}
<div><dt>{t.hostMemory}</dt><dd>{sizeLabel(health.host_kv_bytes)}</dd></div>
{#if health.nvme_kv_bytes}
  <div><dt>NVMe KV</dt><dd>{sizeLabel(health.nvme_kv_bytes)}</dd></div>
{/if}
{#if health.kv_page_ins != null && health.kv_page_outs != null}
  <div><dt>{t.kvTransfers}</dt><dd>{grouped(health.kv_page_ins)} / {grouped(health.kv_page_outs)}</dd></div>
{/if}
