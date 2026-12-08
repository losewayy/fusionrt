<script lang="ts">
  import Oscilloscope from './Oscilloscope.svelte'
  import Sparkline from './Sparkline.svelte'
  import type { Copy } from './i18n'
  import { bandwidthLabel, sizeLabel, type Health, type LaunchConfig, type Model, type Runtime } from './runtime'
  import {
    average, devicePlan, expertResidency, fixed, gib, grouped, hostResidentBytes, peak, percent, series,
    type Sample, type Trace,
  } from './telemetry'

  type Channel = 'decode' | 'prefill' | 'hit'
  type Filter = 'all' | 'decode' | 'prefill'

  let {
    t, model, config, runtime, health, connected, traces, samples, streaming, liveRate,
    loadLabel, canLoad, loading, start, unload, openPanel, copyApi, retry, addModel, openSettings, openPlayground,
  }: {
    t: Copy
    model?: Model
    config?: LaunchConfig
    runtime: Runtime
    health?: Health
    connected: boolean
    traces: Trace[]
    samples: Sample[]
    streaming: boolean
    liveRate?: number
    loadLabel: string
    canLoad: boolean
    loading: boolean
    start: () => void
    unload: () => void
    openPanel: () => void
    copyApi: () => void
    retry: () => void
    addModel: () => void
    openSettings: () => void
    openPlayground: () => void
  } = $props()

  let channels = $state<Record<Channel, boolean>>({ decode: true, prefill: true, hit: true })
  let filter = $state<Filter>('all')
  let selectedId = $state('')

  const placement = $derived(health?.placement)
  const latest = $derived(traces[0])
  const decode = $derived(streaming && liveRate !== undefined ? liveRate : latest?.decode)
  const planBytes = $derived(placement ? devicePlan(placement) : undefined)
  const budgetBytes = $derived(placement?.device_budget_bytes)
  const kvBytes = $derived(health?.kv_bytes ?? health?.kv_reserved_bytes ?? 0)
  const visionBytes = $derived(placement?.attached_device_bytes ?? 0)
  const weightBytes = $derived(Math.max(0, (planBytes ?? 0) - kvBytes - visionBytes))
  const residency = $derived(placement ? expertResidency(placement) : undefined)
  const hostBytes = $derived(health ? hostResidentBytes(health) : undefined)
  const share = (bytes: number) => budgetBytes ? Math.min(100, (bytes / budgetBytes) * 100) : 0
  const backend = $derived((health?.backend ?? config?.backend ?? '').toUpperCase())
  const arch = $derived(health?.arch)
  const kvLabel = $derived(health?.kv_dtype ?? config?.kv)
  const graphMode = $derived(runtime.config?.graph ?? config?.graph)
  const moeWindow = $derived(placement?.moe_window_bytes ? sizeLabel(placement.moe_window_bytes) +
    (placement.moe_windows ? ' ×' + placement.moe_windows : '') : '--')
  const storageRead = $derived(placement?.storage_read_256k_gbps === undefined ? '--' : bandwidthLabel(placement.storage_read_256k_gbps))
  const residencyCells = $derived.by(() => {
    const total = 48
    const hot = residency === undefined ? 0 : Math.round(total * residency)
    return Array.from({ length: total }, (_, index) => index < hot)
  })
  const filtered = $derived(traces.filter((trace) => filter === 'all' || trace.kind === filter).slice(0, 50))
  const latestSample = $derived(samples[samples.length - 1])
  const selected = $derived(filtered.find((trace) => trace.id === selectedId) ?? filtered[0])
  const apiLabel = $derived('API ' + location.host)

  function toggle(channel: Channel) {
    channels[channel] = !channels[channel]
  }
</script>

<section class="space-y-4">
  <div class="flex flex-wrap items-center justify-between gap-3">
    <div class="flex flex-wrap items-center gap-2">
      <span class="font-mono-num text-[11px] font-medium px-2 py-0.5 rounded badge-live">{backend || '--'}{arch ? ' · ' + arch : ''}</span>
      <span class="font-mono-num text-[11px] px-2 py-0.5 rounded badge-neutral">{model ? model.format.toUpperCase() : '--'}</span>
      <span class="font-mono-num text-[11px] px-2 py-0.5 rounded badge-neutral">{t.graph} {graphMode ? t[graphMode] : '--'}</span>
      <span class="font-mono-num text-[11px] px-2 py-0.5 rounded badge-neutral">KV {kvLabel && kvLabel !== 'auto' ? kvLabel.toUpperCase() : kvLabel === 'auto' ? t.auto : '--'}</span>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      {#if model}
        <button type="button" class="btn-accent px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5" onclick={start} disabled={!canLoad}>
          {#if loading}<span class="spinner" aria-hidden="true"></span>{/if}{loadLabel}
        </button>
      {/if}
      {#if runtime.phase === 'ready'}
        <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" onclick={unload}>{t.unload}</button>
      {/if}
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" onclick={openPanel} disabled={!config}>{t.configure}</button>
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs font-mono-num" title={t.copyApi} onclick={copyApi}>{apiLabel}</button>
    </div>
  </div>

  {#if !connected}
    <div class="surface-card rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs" style="color: var(--ink-secondary);">
      <span class="flex items-center gap-2.5"><span class="pulse-dot idle"></span>{t.disconnected} · {t.disconnectedHint}</span>
      <button type="button" class="btn-instrument px-2.5 py-1 rounded text-xs" onclick={retry}>{t.retry}</button>
    </div>
  {:else if !model}
    <div class="surface-card rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs" style="color: var(--ink-secondary);">
      <span>{t.noModels}</span>
      <span class="flex items-center gap-2">
        <button type="button" class="btn-accent px-2.5 py-1 rounded text-xs font-medium" onclick={addModel}>{t.fromDisk}</button>
        <button type="button" class="btn-instrument px-2.5 py-1 rounded text-xs" onclick={openSettings}>{t.modelLibrary}</button>
      </span>
    </div>
  {/if}

  <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
    <div class="surface-card rounded-xl p-4 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.kpiDecode}</span>
        <span class="font-mono-num text-[11px]" style="color: {streaming ? 'var(--accent)' : 'var(--ink-muted)'};">{streaming ? t.scopeStateLive : t.lastMeasured}</span>
      </div>
      <div class="mt-2.5 flex items-baseline gap-1.5">
        <span class="font-mono-num text-3xl font-semibold tracking-tight">{fixed(decode, 1)}</span>
        <span class="font-mono-num text-xs" style="color: var(--ink-muted);">tok/s</span>
      </div>
      <div class="mt-2"><Sparkline values={series(samples, 'decode')} color="var(--accent)" /></div>
      <div class="mt-2 pt-2.5 hairline-t flex items-center justify-between text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span title={t.intervalPerToken}>{decode ? fixed(1000 / decode, 2) : '--'} ms/tok</span>
        <span>{latest ? grouped(latest.usage.completionTokens) + ' tok' : '--'}</span>
      </div>
    </div>

    <div class="surface-card rounded-xl p-4 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.kpiPrefill}</span>
        <span class="font-mono-num text-[11px]" style="color: var(--signal-blue);">{health?.max_seq ? 'CTX ' + grouped(health.max_seq) : '--'}</span>
      </div>
      <div class="mt-2.5 flex items-baseline gap-1.5">
        <span class="font-mono-num text-3xl font-semibold tracking-tight">{grouped(latest?.prefill)}</span>
        <span class="font-mono-num text-xs" style="color: var(--ink-muted);">tok/s</span>
      </div>
      <div class="mt-2"><Sparkline values={series(samples, 'prefill')} color="var(--signal-blue)" /></div>
      <div class="mt-2 pt-2.5 hairline-t flex items-center justify-between text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span>{latest ? grouped(latest.usage.cachedTokens) + ' / ' + grouped(latest.usage.inputTokens) + ' ' + t.cachedLabel : '--'}</span>
        <span>{percent(latest?.hit)}</span>
      </div>
    </div>

    <div class="surface-card rounded-xl p-4 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.kpiVram}</span>
        <span class="font-mono-num text-[11px] font-medium" style="color: var(--signal-green);">{residency === undefined ? '--' : percent(residency)}</span>
      </div>
      <div class="mt-2.5 flex items-baseline gap-1.5">
        <span class="font-mono-num text-3xl font-semibold tracking-tight">{fixed(gib(planBytes), 2)}</span>
        <span class="font-mono-num text-xs" style="color: var(--ink-muted);">/ {fixed(gib(budgetBytes), 2)} GiB</span>
      </div>
      <div class="mt-2">
        <div class="w-full h-1.5 rounded-full overflow-hidden flex meter-track">
          <div style="width: {share(weightBytes)}%; background: var(--ink-primary);" title={t.weightsSegment}></div>
          <div style="width: {share(visionBytes)}%; background: var(--accent);" title={t.visionReserve}></div>
          <div style="width: {share(kvBytes)}%; background: var(--signal-blue);" title={t.kv}></div>
        </div>
        <div class="mt-1.5"><Sparkline values={series(samples, 'vram')} color="var(--ink-secondary)" height={20} /></div>
      </div>
      <div class="mt-2 pt-2.5 hairline-t flex items-center justify-between text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span>{!placement ? t.noPlacement : placement.total_experts > 0 ? grouped(placement.gpu_resident_experts) + ' / ' + grouped(placement.total_experts) + ' ' + t.expertsOnGpu : t.denseResident}</span>
        <span>{placement ? sizeLabel(placement.host_streamed_weight_bytes) : '--'}</span>
      </div>
    </div>

    <div class="surface-card rounded-xl p-4 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.kpiHost}</span>
        <span class="font-mono-num text-[11px]" style="color: var(--ink-muted);">{health?.engine_version ?? '--'}</span>
      </div>
      <div class="mt-2.5 flex items-baseline gap-1.5">
        <span class="font-mono-num text-3xl font-semibold tracking-tight">{fixed(gib(hostBytes), 2)}</span>
        <span class="font-mono-num text-xs" style="color: var(--ink-muted);">GiB</span>
      </div>
      <div class="mt-2"><Sparkline values={series(samples, 'host')} color="var(--signal-amber)" /></div>
      <div class="mt-2 pt-2.5 hairline-t flex items-center justify-between text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span>{t.hostMemory} {health?.host_kv_bytes === undefined ? '--' : sizeLabel(health.host_kv_bytes)}</span>
        <span>{placement ? sizeLabel(placement.host_streamed_weight_bytes) : '--'}</span>
      </div>
    </div>
  </div>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
    <div class="lg:col-span-8 surface-card rounded-xl p-4 sm:p-5 flex flex-col">
      <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <div class="micro-label">{t.oscilloscope}</div>
          <h2 class="text-sm font-semibold mt-0.5">{t.scopeTitle}</h2>
        </div>
        <div class="flex items-center gap-1.5">
          <button type="button" class="chan-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num flex items-center gap-1.5"
            data-on={channels.decode} aria-pressed={channels.decode} onclick={() => toggle('decode')}>
            <span class="w-2 h-2 rounded-full" style="background: var(--accent);"></span>
            <span>{t.channelDecode} {fixed(latestSample?.decode, 1)} tok/s</span>
          </button>
          <button type="button" class="chan-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num flex items-center gap-1.5"
            data-on={channels.prefill} aria-pressed={channels.prefill} onclick={() => toggle('prefill')}>
            <span class="w-2 h-2 rounded-full" style="background: var(--signal-blue);"></span>
            <span>{t.channelPrefill} {grouped(latestSample?.prefill)} tok/s</span>
          </button>
          <button type="button" class="chan-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num flex items-center gap-1.5"
            data-on={channels.hit} aria-pressed={channels.hit} onclick={() => toggle('hit')}>
            <span class="w-2 h-2 rounded-full" style="background: var(--signal-green);"></span>
            <span>{t.channelHit} {percent(latestSample?.hit)}</span>
          </button>
        </div>
      </div>

      <Oscilloscope {samples} {channels} {t} />

      <div class="mt-3 pt-3 hairline-t flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span>{t.scopeSampling}</span>
        <span>{t.scopePeak}: {fixed(peak(samples, 'decode'), 1)} tok/s · {t.scopeAvg}: {fixed(average(samples, 'decode'), 1)} tok/s · {t.channelPrefill} {t.scopePeak}: {grouped(peak(samples, 'prefill'))} tok/s</span>
      </div>
    </div>

    <div class="lg:col-span-4 surface-card rounded-xl p-4 sm:p-5 flex flex-col justify-between space-y-4">
      <div>
        <div class="micro-label">{t.hardwareEnvelope}</div>
        <h2 class="text-sm font-semibold mt-0.5">{health?.device ?? t.deviceUnknown}{arch ? ' · ' + arch : ''}</h2>

        <div class="mt-3.5 space-y-3">
          <div>
            <div class="flex justify-between text-xs font-mono-num mb-1">
              <span style="color: var(--ink-secondary);">{t.vramPlan}</span>
              <span class="font-medium">{fixed(gib(planBytes), 2)} / {fixed(gib(budgetBytes), 2)} GiB</span>
            </div>
            <div class="w-full h-2 rounded-full overflow-hidden meter-track">
              <div class="h-full rounded-full transition-all duration-300" style="width: {budgetBytes && planBytes ? Math.min(100, (planBytes / budgetBytes) * 100) : 0}%; background: var(--accent);"></div>
            </div>
          </div>

          <div class="grid grid-cols-3 gap-2">
            <div class="recessed-well rounded-lg p-2.5">
              <div class="micro-label">{t.kvMemory}</div>
              <div class="font-mono-num text-sm font-semibold mt-1">{health?.kv_bytes === undefined ? '--' : sizeLabel(health.kv_bytes)}</div>
            </div>
            <div class="recessed-well rounded-lg p-2.5">
              <div class="micro-label">{t.moeWindow}</div>
              <div class="font-mono-num text-sm font-semibold mt-1">{moeWindow}</div>
            </div>
            <div class="recessed-well rounded-lg p-2.5">
              <div class="micro-label">{t.storageRead}</div>
              <div class="font-mono-num text-sm font-semibold mt-1">{storageRead}</div>
            </div>
          </div>

          <p class="text-[10px] font-mono-num" style="color: var(--ink-secondary);">GPU {t.temp} / {t.power} / {t.clock} · {t.notExposed}</p>
        </div>
      </div>

      <div class="pt-3.5 hairline-t">
        <div class="flex items-center justify-between mb-2">
          <span class="micro-label">{t.expertResidency}</span>
          <span class="font-mono-num text-[11px]" style="color: var(--ink-secondary);">
            {residency === undefined ? t.noPlacement : percent(residency) + ' ' + t.gpuResident}
          </span>
        </div>
        <div class="grid gap-1" style="grid-template-columns: repeat(16, minmax(0, 1fr));">
          {#each residencyCells as hot, index (index)}
            <div class="residency-cell" class:hot class:host={!hot} title={hot ? t.gpuResident : t.hostStreamedCell}></div>
          {/each}
        </div>
        <div class="mt-2 flex items-center justify-between text-[10px] font-mono-num" style="color: var(--ink-secondary);">
          <span class="flex items-center gap-1"><span class="w-2 h-2 rounded-sm inline-block" style="background: var(--accent);"></span>{t.gpuResident}</span>
          <span class="flex items-center gap-1"><span class="w-2 h-2 rounded-sm inline-block" style="background: var(--bg-well); border: 1px solid var(--border-strong);"></span>{t.hostStreamedCell}</span>
        </div>
      </div>
    </div>
  </div>

  <div class="surface-card rounded-xl overflow-hidden">
    <div class="px-4 sm:px-5 py-3.5 hairline-b flex flex-wrap items-center justify-between gap-2">
      <div>
        <div class="micro-label">{t.traceLedger}</div>
        <h2 class="text-sm font-semibold mt-0.5">{t.traceLedgerHint}</h2>
      </div>
      <div class="flex items-center gap-1.5">
        <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={filter === 'all'} onclick={() => (filter = 'all')}>{t.filterAll}</button>
        <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={filter === 'decode'} onclick={() => (filter = 'decode')}>{t.filterDecode}</button>
        <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={filter === 'prefill'} onclick={() => (filter = 'prefill')}>{t.filterPrefill}</button>
      </div>
    </div>

    <div class="overflow-x-auto">
      <table class="w-full text-left border-collapse">
        <thead>
          <tr class="hairline-b text-[10px] font-mono-num uppercase tracking-wider" style="color: var(--ink-muted); background: var(--bg-well);">
            <th class="py-2.5 px-4">{t.traceId}</th>
            <th class="py-2.5 px-4">{t.workload}</th>
            <th class="py-2.5 px-4">{t.promptGen}</th>
            <th class="py-2.5 px-4 text-right">{t.tracePrefill}</th>
            <th class="py-2.5 px-4 text-right">{t.traceDecode}</th>
            <th class="py-2.5 px-4 text-right">{t.ttft}</th>
          </tr>
        </thead>
        <tbody class="divide-y text-xs font-mono-num" style="border-color: var(--border-hairline);">
          {#each filtered as trace (trace.id)}
            <!-- svelte-ignore a11y_no_noninteractive_element_interactions (A trace row selects its breakdown.) -->
            <tr class="trace-row" class:selected={selected?.id === trace.id} tabindex="0"
              onclick={() => (selectedId = trace.id)}
              onkeydown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); selectedId = trace.id } }}>
              <td class="py-2.5 px-4 font-medium" style="color: var(--ink-primary);">{trace.id}</td>
              <td class="py-2.5 px-4" style="color: var(--ink-secondary);">{trace.modelName} · {trace.kind === 'prefill' ? t.dominantPrefill : t.dominantDecode}</td>
              <td class="py-2.5 px-4" style="color: var(--ink-muted);">{grouped(trace.usage.inputTokens)} / {grouped(trace.usage.completionTokens)}</td>
              <td class="py-2.5 px-4 text-right" style="color: var(--signal-blue);">{grouped(trace.prefill)} tok/s</td>
              <td class="py-2.5 px-4 text-right font-semibold" style="color: var(--ink-primary);">{fixed(trace.decode, 2)} tok/s</td>
              <td class="py-2.5 px-4 text-right" style="color: var(--ink-secondary);">{fixed(trace.usage.firstTokenMs, 0)} ms</td>
            </tr>
          {:else}
            <tr>
              <td class="py-8 px-4 text-center" colspan="6" style="color: var(--ink-muted);">
                <div class="flex flex-col items-center gap-2">
                  <span>{t.scopeAwait}</span>
                  <button type="button" class="btn-instrument px-2.5 py-1 rounded text-[11px]" style="color: var(--ink-primary);" onclick={openPlayground}>{t.goPlayground}</button>
                </div>
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>

    <div class="px-4 sm:px-5 py-3 hairline-t flex flex-wrap items-center justify-between gap-3 text-xs font-mono-num" style="background: var(--bg-well); color: var(--ink-secondary);">
      <span>
        {#if selected}
          [{selected.id}] {selected.modelName} · {grouped(selected.usage.cachedTokens)} / {grouped(selected.usage.inputTokens)} {t.cachedLabel} · {fixed(selected.usage.elapsedMs / 1000, 2)} s
          {#if selected.finishReason === 'length'}· {t.truncated}{/if}
        {:else}
          {t.traceSelectHint}
        {/if}
      </span>
      <span class="px-2 py-0.5 rounded text-[11px]" style="background: var(--bg-surface); border: 1px solid var(--border-hairline); color: var(--ink-primary);">{traces.length} {t.measuredTurns}</span>
    </div>
  </div>
</section>
