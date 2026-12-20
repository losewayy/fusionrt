<script lang="ts">
  import MemoryMetrics from './MemoryMetrics.svelte'
  import PlacementSummary from './PlacementSummary.svelte'
  import ResidencyMap from './ResidencyMap.svelte'
  import type { Copy } from './i18n'
  import { bandwidthLabel, sizeLabel, type Health } from './runtime'
  import { devicePlan, fixed, gib, grouped, percent, ratio, type RequestRow } from './telemetry'

  let { t, health, row }: { t: Copy; health?: Health; row?: RequestRow } = $props()

  const placement = $derived(health?.placement)
  const planned = $derived(placement ? devicePlan(placement) : undefined)
  const budget = $derived(placement?.device_budget_bytes)
  const resident = $derived(row?.gpu_resident_experts ?? health?.gpu_resident_experts ?? placement?.gpu_resident_experts)
  const tier3 = $derived(placement?.tier3_ssd_bytes ? 'Tier 3 ' + sizeLabel(placement.tier3_ssd_bytes) : undefined)
  const routeHit = $derived(ratio(row?.vram_hit_routes, row?.total_expert_routes))
</script>

{#if health}
  <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6 p-4 sm:p-6">
    <section>
      <h3>{t.engineStatus}</h3>
      <dl class="metric-list">
        {#if health.lifecycle}
          <div><dt>{t.status}</dt><dd>{{ ready: t.ready, sleeping: t.sleeping, unloaded: t.notLoaded, fatal_gpu_error: t.deviceError }[health.lifecycle]}</dd></div>
        {/if}
        <div><dt>{t.modelSettings}</dt><dd>{health.model}</dd></div>
        <div><dt>{t.device}</dt><dd>{health.device ?? '--'}</dd></div>
        <div><dt>{t.backend}</dt><dd>{health.backend.toUpperCase()}</dd></div>
        <div><dt>{t.architecture}</dt><dd>{health.arch ?? '--'}</dd></div>
        <div><dt>{t.contextActual}</dt><dd>{grouped(health.max_seq)}</dd></div>
        <div><dt>{t.activeBudget}</dt><dd>{grouped(health.max_active_tokens)}</dd></div>
        <div><dt>{t.slots}</dt><dd>{grouped(health.scheduler_slots)}</dd></div>
        <div><dt>{t.kv}</dt><dd>{health.kv_dtype?.toUpperCase() ?? '--'}</dd></div>
        {#if health.graph_enabled != null}
          <div><dt>{t.graph}</dt><dd>{health.graph_enabled ? t.on : t.off}</dd></div>
        {/if}
        {#if health.vision != null}
          <div><dt>{t.vision}</dt><dd>{health.vision ? t.yes : t.no}</dd></div>
        {/if}
        {#if health.speculative_mode}
          <div><dt>{t.speculative}</dt><dd>{health.speculative_mode === 'none' ? t.off : health.speculative_mode.toUpperCase()}</dd></div>
        {/if}
        {#if health.spec_accept_rate != null}
          <div><dt>{t.specAcceptRate}</dt><dd>{percent(health.spec_accept_rate)}</dd></div>
        {/if}
      </dl>
    </section>
    <section>
      <h3>{t.memory}</h3>
      {#if planned !== undefined && budget}
        <div class="flex items-center justify-between gap-2 mb-2">
          <span>{t.vramPlan}</span>
          <span class="font-mono-num">{fixed(gib(planned), 2)} / {fixed(gib(budget), 2)} GiB</span>
        </div>
        <div class="meter-track overflow-hidden h-1.5 rounded-full">
          <div style="width: {Math.min(100, (planned / budget) * 100)}%; background: var(--accent);" class="h-full"></div>
        </div>
      {/if}
      <dl class="metric-list">
        <MemoryMetrics {t} {health} />
        {#if placement?.storage_read_256k_gbps}
          <div><dt>{t.storageRead}</dt><dd>{bandwidthLabel(placement.storage_read_256k_gbps)}</dd></div>
        {/if}
        {#if routeHit !== undefined}<div><dt>{t.routeHit}</dt><dd>{percent(routeHit)}</dd></div>{/if}
      </dl>
      {#if placement && placement.total_experts > 0 && resident != null}
        <h3 class="mt-4">
          {t.expertResidency}
          {#if row?.gpu_resident_experts != null}<small> · #{row.id} {t.afterPrefill}</small>{/if}
          {#if row?.gpu_resident_experts == null && health.gpu_resident_experts == null} · {t.plannedLabel}{/if}
        </h3>
        <ResidencyMap {t} known total={placement.total_experts} {resident} {tier3} />
      {/if}
    </section>
    <section>
      <h3>{t.placement} · {t.plannedLabel}</h3>
      {#if placement}<PlacementSummary {t} {placement} />{:else}<p>{t.noPlacement}</p>{/if}
    </section>
  </div>
{:else}
  <p class="p-8 text-center">{t.notExposed}</p>
{/if}

<style>
  section { min-width: 0; }
  h3 { margin-bottom: 16px; font-size: 14px; font-weight: 550; }
  section :global(.metric-list) { max-width: none; gap: 8px; }
  section :global(.metric-list > div) { grid-template-columns: minmax(80px, 1fr) minmax(0, auto); }
  section :global(.metric-list dt), p { color: var(--ink-secondary); }
</style>
