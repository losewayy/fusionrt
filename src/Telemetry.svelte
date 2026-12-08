<script lang="ts">
  import Oscilloscope from './Oscilloscope.svelte'
  import PlacementSummary from './PlacementSummary.svelte'
  import ResidencyMap from './ResidencyMap.svelte'
  import Sparkline from './Sparkline.svelte'
  import type { Copy } from './i18n'
  import { formatTime, streamRate } from './metrics'
  import { bandwidthLabel, percentLabel, sizeLabel, type Health, type LaunchConfig, type Model, type Runtime } from './runtime'
  import {
    average, devicePlan, expertResidency, fixed, gib, grouped, heat, heatColor, logLevel, peak, percent, series, traceReport,
    type Sample, type Trace,
  } from './telemetry'

  type Channel = 'decode' | 'prefill' | 'hit'
  type Filter = 'all' | 'decode' | 'prefill'
  type Panel = 'requests' | 'engine' | 'logs'

  let {
    t, model, config, runtime, health, connected, traces, samples, streaming, liveRate,
    loadLabel, canLoad, loading, start, unload, openPanel, copyApi, retry, addModel, openSettings, openPlayground,
    panel = $bindable(), logs, refreshLogs, copy,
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
    panel: Panel
    logs: string[]
    refreshLogs: () => void
    copy: (value: string) => void
  } = $props()

  let channels = $state<Record<Channel, boolean>>({ decode: true, prefill: true, hit: true })
  let filter = $state<Filter>('all')
  let selectedId = $state('')
  let follow = $state(true)
  let warningsOnly = $state(false)
  let logBox = $state<HTMLDivElement>()

  const placement = $derived(health?.placement)
  const latest = $derived(traces[0])
  const decode = $derived(streaming && liveRate !== undefined ? liveRate : latest?.decode)
  const planBytes = $derived(placement ? devicePlan(placement) : undefined)
  const budgetBytes = $derived(placement?.device_budget_bytes)
  const kvBytes = $derived(health?.kv_bytes ?? health?.kv_reserved_bytes ?? 0)
  const visionBytes = $derived(placement?.attached_device_bytes ?? 0)
  const weightBytes = $derived(Math.max(0, (planBytes ?? 0) - kvBytes - visionBytes))
  const residency = $derived(placement ? expertResidency(placement) : undefined)
  const share = (bytes: number) => budgetBytes ? Math.min(100, (bytes / budgetBytes) * 100) : 0
  const backend = $derived((health?.backend ?? config?.backend ?? '').toUpperCase())
  const arch = $derived(health?.arch)
  const kvLabel = $derived(health?.kv_dtype ?? config?.kv)
  const graphMode = $derived(runtime.config?.graph ?? config?.graph)
  const moeWindow = $derived(placement?.moe_window_bytes ? sizeLabel(placement.moe_window_bytes) +
    (placement.moe_windows ? ' ×' + placement.moe_windows : '') : '--')
  const storageRead = $derived(placement?.storage_read_256k_gbps === undefined ? '--' : bandwidthLabel(placement.storage_read_256k_gbps))
  const tier3 = $derived(placement?.tier3_ssd_bytes ? 'Tier 3 ' + sizeLabel(placement.tier3_ssd_bytes) : undefined)
  const filtered = $derived(traces.filter((trace) => filter === 'all' || trace.kind === filter).slice(0, 50))
  const latestSample = $derived(samples[samples.length - 1])
  const selected = $derived(filtered.find((trace) => trace.id === selectedId) ?? filtered[0])
  const apiLabel = $derived('API ' + location.host)
  const heatReady = $derived(samples.length >= 3)
  const decodeHeat = $derived(heatReady ? heatColor(heat(decode, peak(samples, 'decode')), 40) : 'var(--ink-primary)')
  const prefillHeat = $derived(heatReady ? heatColor(heat(latest?.prefill, peak(samples, 'prefill')), 28) : 'var(--ink-primary)')
  const rate = $derived(latest?.usage ? streamRate(latest.usage) : undefined)
  const bytes = (value?: number) => value === undefined ? '--' : sizeLabel(value)
  const traceSamples = $derived(traces.map((trace) => ({ decode: trace.decode, prefill: trace.prefill, hit: trace.hit })))
  const bestDecode = $derived(peak(traceSamples, 'decode'))
  const sessionHit = $derived.by(() => {
    const input = traces.reduce((total, trace) => total + (trace.usage.inputTokens ?? 0), 0)
    const cached = traces.reduce((total, trace) => total + (trace.usage.cachedTokens ?? 0), 0)
    return input > 0 ? cached / input : undefined
  })
  const logLines = $derived(logs.map((text, index) => ({ number: index + 1, text, level: logLevel(text) })))
  const visibleLogs = $derived(warningsOnly ? logLines.filter((line) => line.level !== 'info') : logLines)
  const warningCount = $derived(logLines.filter((line) => line.level !== 'info').length)

  function toggle(channel: Channel) {
    channels[channel] = !channels[channel]
  }

  $effect(() => {
    if (panel !== 'logs') return
    refreshLogs()
    const timer = setInterval(refreshLogs, 3000)
    return () => clearInterval(timer)
  })

  $effect(() => {
    const count = logs.length
    if (follow && logBox && count) logBox.scrollTop = logBox.scrollHeight
  })
</script>

<svelte:window onkeydown={(event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return
  const target = event.target as HTMLElement | null
  if (target && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) return
  if (event.key === '1') panel = 'requests'
  else if (event.key === '2') panel = 'engine'
  else if (event.key === '3') panel = 'logs'
}} />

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

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-4">
    <div class="lg:col-span-4 surface-card rounded-xl p-4 sm:p-5 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.kpiDecode}</span>
        <span class="font-mono-num text-[11px]" style="color: {streaming ? 'var(--accent)' : 'var(--ink-muted)'};">{streaming ? t.scopeStateLive : t.lastMeasured}</span>
      </div>
      <div class="mt-3 flex items-baseline gap-2">
        <span class="font-mono-num hero-figure font-semibold" style="color: {decode === undefined ? 'var(--ink-muted)' : decodeHeat};">{fixed(decode, 1)}</span>
        <span class="font-mono-num text-xs" style="color: var(--ink-muted);">tok/s</span>
      </div>
      <div class="mt-3"><Sparkline values={series(samples, 'decode')} color="var(--accent)" height={34} /></div>
      <div class="mt-3 pt-2.5 hairline-t flex items-center justify-between text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span title={t.intervalPerToken}>{decode ? fixed(1000 / decode, 2) : '--'} ms/tok</span>
        <span>{latest ? grouped(latest.usage.completionTokens) + ' tok' : '--'}</span>
        <span>{t.scopePeak} {fixed(peak(samples, 'decode'), 1)}</span>
      </div>
    </div>

    <div class="lg:col-span-4 surface-card rounded-xl p-4 sm:p-5 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.kpiPrefill}</span>
        <span class="font-mono-num text-[11px]" style="color: var(--signal-blue);">{health?.max_seq ? 'CTX ' + grouped(health.max_seq) : '--'}</span>
      </div>
      <div class="mt-3 flex items-baseline gap-2">
        <span class="font-mono-num hero-figure secondary font-semibold" style="color: {latest?.prefill === undefined ? 'var(--ink-muted)' : prefillHeat};">{grouped(latest?.prefill)}</span>
        <span class="font-mono-num text-xs" style="color: var(--ink-muted);">tok/s</span>
      </div>
      <div class="mt-3"><Sparkline values={series(samples, 'prefill')} color="var(--signal-blue)" height={34} /></div>
      <div class="mt-3 pt-2.5 hairline-t flex items-center justify-between text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span>{latest ? grouped(latest.usage.cachedTokens) + ' / ' + grouped(latest.usage.inputTokens) + ' ' + t.cachedLabel : '--'}</span>
        <span>{t.channelHit} {percent(latest?.hit)}</span>
      </div>
    </div>

    <div class="lg:col-span-4 surface-card rounded-xl p-4 sm:p-5 flex flex-col justify-between">
      <div class="flex items-center justify-between">
        <span class="micro-label">{t.expertResidency}</span>
        <span class="font-mono-num text-[11px] font-medium" style="color: var(--signal-green);">{residency === undefined ? '--' : percent(residency)}</span>
      </div>
      <div class="mt-3">
        <ResidencyMap {t} known={!!placement} total={placement?.total_experts ?? 0} resident={placement?.gpu_resident_experts ?? 0} {tier3} />
      </div>
      <div class="mt-3 pt-2.5 hairline-t">
        <div class="flex items-center justify-between text-[11px] font-mono-num mb-1.5" style="color: var(--ink-secondary);">
          <span>{t.vramPlan}</span>
          <span>{fixed(gib(planBytes), 2)} / {fixed(gib(budgetBytes), 2)} GiB</span>
        </div>
        <div class="w-full h-1.5 rounded-full overflow-hidden flex meter-track">
          <div style="width: {share(weightBytes)}%; background: var(--ink-primary);" title={t.weightsSegment}></div>
          <div style="width: {share(visionBytes)}%; background: var(--accent);" title={t.visionReserve}></div>
          <div style="width: {share(kvBytes)}%; background: var(--signal-blue);" title={t.kv}></div>
        </div>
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
              <div class="font-mono-num text-sm font-semibold mt-1">{bytes(health?.kv_bytes)}</div>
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

          <div class="grid grid-cols-3 gap-2">
            <div class="recessed-well rounded-lg p-2.5">
              <div class="micro-label">{t.hostMemory}</div>
              <div class="font-mono-num text-sm font-semibold mt-1">{bytes(health?.host_kv_bytes)}</div>
            </div>
            <div class="recessed-well rounded-lg p-2.5">
              <div class="micro-label">{t.streamedWeights}</div>
              <div class="font-mono-num text-sm font-semibold mt-1">{bytes(placement?.host_streamed_weight_bytes)}</div>
            </div>
            <div class="recessed-well rounded-lg p-2.5">
              <div class="micro-label">{t.tier3RamLru}</div>
              <div class="font-mono-num text-sm font-semibold mt-1">{bytes(placement?.tier3_ram_lru_bytes)}</div>
            </div>
          </div>

          <p class="text-[10px] font-mono-num" style="color: var(--ink-secondary);">GPU {t.temp} / {t.power} / {t.clock} · {t.notExposed}</p>
        </div>
      </div>
    </div>
  </div>

  <div class="surface-card rounded-xl overflow-hidden">
    <div class="px-4 sm:px-5 py-3 hairline-b flex flex-wrap items-center justify-between gap-2">
      <div class="seg-control flex items-center" role="tablist" aria-label={t.traceLedger}>
        <button type="button" role="tab" aria-selected={panel === 'requests'} class="seg-btn px-3 py-1 text-xs font-medium" class:active={panel === 'requests'}
          onclick={() => (panel = 'requests')}>{t.traceLedger}</button>
        <button type="button" role="tab" aria-selected={panel === 'engine'} class="seg-btn px-3 py-1 text-xs font-medium" class:active={panel === 'engine'}
          onclick={() => (panel = 'engine')}>{t.engineStatus}</button>
        <button type="button" role="tab" aria-selected={panel === 'logs'} class="seg-btn px-3 py-1 text-xs font-medium" class:active={panel === 'logs'}
          onclick={() => (panel = 'logs')}>{t.runtimeLogs}</button>
      </div>

      {#if panel === 'requests'}
        <div class="flex items-center gap-1.5">
          <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={filter === 'all'} onclick={() => (filter = 'all')}>{t.filterAll}</button>
          <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={filter === 'decode'} onclick={() => (filter = 'decode')}>{t.filterDecode}</button>
          <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={filter === 'prefill'} onclick={() => (filter = 'prefill')}>{t.filterPrefill}</button>
        </div>
      {:else if panel === 'logs'}
        <div class="flex items-center gap-1.5">
          <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={!warningsOnly}
            onclick={() => (warningsOnly = false)}>{t.filterAll}</button>
          <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={warningsOnly}
            onclick={() => (warningsOnly = true)}>{t.filterWarnings} {warningCount}</button>
          <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={follow}
            aria-pressed={follow} onclick={() => (follow = !follow)}>{t.follow}</button>
          <button type="button" class="btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" onclick={() => copy(logs.join('\n'))}>{t.copy}</button>
          <button type="button" class="btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" onclick={refreshLogs}>{t.loadLogs}</button>
        </div>
      {/if}
    </div>

    <div class="panel-body">
      {#if panel === 'requests'}
        <div class="px-4 sm:px-5 py-3 hairline-b grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono-num">
          <div>
            <div class="micro-label">{t.measuredTurns}</div>
            <div class="mt-1 text-sm font-semibold">{traces.length}</div>
          </div>
          <div>
            <div class="micro-label">{t.scopeAvg} · {t.traceDecode}</div>
            <div class="mt-1 text-sm font-semibold">{fixed(average(traceSamples, 'decode'), 1)} <span class="text-[10px]" style="color: var(--ink-muted);">tok/s</span></div>
          </div>
          <div>
            <div class="micro-label">{t.scopePeak} · {t.traceDecode}</div>
            <div class="mt-1 text-sm font-semibold">{fixed(bestDecode, 1)} <span class="text-[10px]" style="color: var(--ink-muted);">tok/s</span></div>
          </div>
          <div>
            <div class="micro-label">{t.cacheRate}</div>
            <div class="mt-1 text-sm font-semibold">{percent(sessionHit)}</div>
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
                <th class="py-2.5 px-4 text-right normal-case">{t.ttft}</th>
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
                  <td class="py-2.5 px-4 text-right">
                    <div class="font-semibold" style="color: var(--ink-primary);">{fixed(trace.decode, 2)} tok/s</div>
                    <div class="mt-1 h-1 rounded-full meter-track overflow-hidden flex justify-end">
                      <div style="width: {bestDecode && trace.decode ? Math.min(100, (trace.decode / bestDecode) * 100) : 0}%; background: var(--accent);"></div>
                    </div>
                  </td>
                  <td class="py-2.5 px-4 text-right" style="color: var(--ink-secondary);">{fixed(trace.usage.firstTokenMs, 0)} ms</td>
                </tr>
              {:else}
                <tr>
                  <td class="py-10 px-4 text-center" colspan="6" style="color: var(--ink-muted);">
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
      {:else if panel === 'engine'}
        <div class="p-4 sm:p-5 grid grid-cols-1 lg:grid-cols-3 gap-4 items-start">
          <section class="recessed-well rounded-lg p-3.5">
            <div class="micro-label mb-2">{t.engineStatus}</div>
            {#if health}
              <dl class="metric-list">
                <div><dt>{t.engineVersion}</dt><dd>{health.engine_version ?? '--'}</dd></div>
                <div><dt>{t.backend}</dt><dd>{backend || '--'}</dd></div>
                <div><dt>{t.architecture}</dt><dd>{health.arch ?? '--'}</dd></div>
                <div><dt>{t.contextActual}</dt><dd>{health.max_seq?.toLocaleString() ?? '--'}</dd></div>
                <div><dt>{t.activeBudget}</dt><dd>{health.max_active_tokens?.toLocaleString() ?? '--'}</dd></div>
                <div><dt>{t.slots}</dt><dd>{health.scheduler_slots ?? '--'}</dd></div>
                <div><dt>{t.kv}</dt><dd>{kvLabel && kvLabel !== 'auto' ? kvLabel.toUpperCase() : '--'}</dd></div>
                <div><dt>{t.vision}</dt><dd>{health.vision ? t.yes : t.no}</dd></div>
                <div><dt>{t.speculative}</dt><dd>{health.speculative_mode && health.speculative_mode !== 'none' ? health.speculative_mode.toUpperCase() : t.off}</dd></div>
                {#if health.spec_accept_rate !== undefined}
                  <div><dt>{t.specAcceptRate}</dt><dd>{percentLabel(health.spec_accept_rate)}</dd></div>
                {/if}
              </dl>
            {:else}
              <p class="text-xs" style="color: var(--ink-muted);">{t.notExposed}</p>
            {/if}
          </section>

          <section class="recessed-well rounded-lg p-3.5">
            <div class="micro-label mb-2">{t.placement}</div>
            {#if placement}
              <PlacementSummary {t} {placement} />
            {:else}
              <p class="text-xs" style="color: var(--ink-muted);">{t.noPlacement}</p>
            {/if}
          </section>

          <section class="recessed-well rounded-lg p-3.5">
            <div class="micro-label mb-2">{t.lastTurn}</div>
            {#if latest}
              <dl class="metric-list">
                <div><dt>{t.firstToken}</dt><dd>{formatTime(latest.usage.firstTokenMs)}</dd></div>
                <div><dt>{t.inputTokens}</dt><dd>{latest.usage.inputTokens ?? '--'}</dd></div>
                <div><dt>{t.cached}</dt><dd>{latest.usage.cachedTokens ?? '--'}</dd></div>
                <div><dt>{t.completion}</dt><dd>{latest.usage.completionTokens ?? '--'}</dd></div>
                <div title={t.rateHint}><dt>{t.rate}</dt><dd>{rate === undefined ? '--' : rate.toFixed(1) + ' tok/s'}</dd></div>
                <div><dt>{t.elapsed}</dt><dd>{formatTime(latest.usage.elapsedMs)}</dd></div>
              </dl>
            {:else}
              <p class="text-xs" style="color: var(--ink-muted);">{t.scopeAwait}</p>
            {/if}
          </section>
        </div>
      {:else}
        <div class="log-view" bind:this={logBox}>
          {#each visibleLogs as line (line.number)}
            <div class="log-line" data-level={line.level}>
              <span class="log-no">{line.number}</span>
              <span class="log-text">{line.text}</span>
            </div>
          {:else}
            <p class="p-4 text-xs" style="color: var(--ink-muted);">{warningsOnly ? t.noWarnings : t.noLogs}</p>
          {/each}
        </div>
      {/if}
    </div>

    {#if panel === 'requests'}
      <div class="px-4 sm:px-5 py-3 hairline-t flex flex-wrap items-center justify-between gap-3 text-[11px] font-mono-num" style="background: var(--bg-well); color: var(--ink-secondary);">
        {#if selected}
          <div class="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span class="font-medium" style="color: var(--ink-primary);">{selected.id}</span>
            <span>{selected.modelName}</span>
            <span>{t.firstToken} {fixed(selected.usage.firstTokenMs, 0)} ms</span>
            <span>{t.tracePrefill} {grouped(selected.prefill)} tok/s</span>
            <span>{t.cached} {grouped(selected.usage.cachedTokens)} / {grouped(selected.usage.inputTokens)}</span>
            <span>{t.elapsed} {fixed(selected.usage.elapsedMs / 1000, 2)} s</span>
            {#if selected.finishReason === 'length'}<span style="color: var(--signal-amber);">{t.truncated}</span>{/if}
          </div>
          <button type="button" class="btn-instrument px-2 py-1 rounded text-[11px]" onclick={() => copy(JSON.stringify(traceReport(selected), null, 2))}>{t.copy}</button>
        {:else}
          <span>{t.traceSelectHint}</span>
        {/if}
      </div>
    {/if}
  </div>
</section>
