<script lang="ts">
  import type { Copy } from './i18n'
  import { grouped, percent, residencyCells } from './telemetry'

  let { t, known, total, resident, tier3 }: {
    t: Copy
    known: boolean
    total: number
    resident: number
    tier3?: string
  } = $props()

  const map = $derived(residencyCells(total, resident))
  const columns = $derived(map.cells > 64 ? 16 : 8)
  const cells = $derived(Array.from({ length: map.cells }, (_, index) => index < map.resident))
</script>

{#if !known}
  <div class="w-full h-2 rounded-full meter-track"></div>
  <p class="mt-2 text-[11px] font-mono-num" style="color: var(--ink-secondary);">{t.noPlacement}</p>
{:else if total > 0}
  <div class="map-grid" style="grid-template-columns: repeat({columns}, minmax(0, 1fr));">
    {#each cells as hot, index (index)}
      <div class="map-cell" class:hot class:host={!hot} title={hot ? t.gpuResident : t.hostStreamedCell}></div>
    {/each}
  </div>
  <div class="mt-2 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono-num" style="color: var(--ink-secondary);">
    <span class="flex items-center gap-1"><span class="w-2 h-2 rounded-[2px] inline-block" style="background: var(--accent);"></span>{t.gpuResident}</span>
    <span class="flex items-center gap-1"><span class="w-2 h-2 rounded-[2px] inline-block" style="background: var(--bg-well); border: 1px solid var(--border-strong);"></span>{t.hostStreamedCell}</span>
    {#if tier3}<span>{tier3}</span>{/if}
    {#if map.perCell > 1}<span>1 = {grouped(map.perCell)}</span>{/if}
  </div>
  <p class="mt-2 text-[11px] font-mono-num" style="color: var(--ink-muted);">
    {grouped(resident)} / {grouped(total)} {t.expertsOnGpu} · {percent(resident / total)}
  </p>
{:else}
  <div class="w-full h-2 rounded-full meter-track overflow-hidden">
    <div class="h-full" style="width: 100%; background: var(--accent);"></div>
  </div>
  <p class="mt-2 text-[11px] font-mono-num" style="color: var(--ink-secondary);">{t.denseResident}</p>
{/if}
