<script lang="ts">
  import { tick, type Snippet } from 'svelte'
  import Overview from './Overview.svelte'
  import Oscilloscope from './Oscilloscope.svelte'
  import EngineMetrics from './EngineMetrics.svelte'
  import RequestHistory from './RequestHistory.svelte'
  import type { Copy } from './i18n'
  import type { Health } from './runtime'
  import {
    currentRequest, duration, effortLabel, freshTokens, grouped, percent, phaseLabel, prefillProgress,
    ratio, speed, type Feed, type Point,
  } from './telemetry'

  type Panel = 'requests' | 'engine' | 'logs'
  let {
    t, health, feed, panel = $bindable('requests'), logPanel, openPlayground, copy,
  }: {
    t: Copy
    health?: Health
    feed: Feed
    panel?: Panel
    logPanel?: Snippet
    openPlayground?: () => void
    copy: (value: string) => void
  } = $props()

  let ledger = $state<ReturnType<typeof RequestHistory>>()
  async function inspect(id: number) {
    panel = 'requests'
    await tick()
    await ledger?.reveal(id)
  }

  let selection = $state<{ instance: string; id: number }>()
  const active = $derived((selection?.instance === feed.instance && feed.active.find((item) => item.id === selection?.id))
    || currentRequest(feed.active))
  const online = $derived(feed.status === 'online')
  // An active request always owns the entire instrument, including missing values.
  // Only the explicitly labelled idle summary can display the previous request.
  const row = $derived(online ? active ?? feed.recent[0] : undefined)
  const queued = $derived(feed.active.filter((item) => item.phase === 'queued').length)
  const progress = $derived(prefillProgress(row))
  const fresh = $derived(freshTokens(row))
  const trace = $derived(row && feed.curves.get(row.id))
  const prefill = $derived(points(trace?.prefill, row?.prefill_ms, row?.prefill_tok_s, row?.prefill_partial))
  const decode = $derived(points(trace?.decode, row?.decode_ms, row?.decode_tok_s))
  const previous = $derived(active && feed.recent[0] ? feed.curves.get(feed.recent[0].id) : undefined)
  const runningMean = $derived(active && active.decode_ms && active.generated_tokens > 1
    ? (active.generated_tokens - 1) * 1000 / active.decode_ms : undefined)
  const cache = $derived(ratio(row?.cached_tokens, row?.prompt_tokens))
  const routeHit = $derived(ratio(row?.vram_hit_routes, row?.total_expert_routes))
  const accepted = $derived(ratio(row?.spec_accepted, row?.spec_proposed))
  const notice = $derived({
    connecting: t.connecting, reconnecting: t.reconnecting, offline: t.notLoaded,
    paused: t.paused, online: t.waiting,
  }[feed.status])

  function points(samples?: Point[], ms?: number, rate?: number, partial?: boolean): Point[] {
    if (samples?.length) return samples
    // A request can finish in one event. Such a request has a point, not a curve.
    return ms != null && rate != null ? [{ ms, rate, partial }] : []
  }
</script>

<svelte:window onkeydown={(event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return
  const target = event.target as HTMLElement | null
  if (target && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) return
  if (event.key === '1') panel = 'requests'
  else if (event.key === '2') panel = 'engine'
  else if (event.key === '3' && logPanel) panel = 'logs'
}} />

<section class="monitor space-y-4" aria-label={t.telemetry}>
  <Overview totals={feed.totals} {t} {inspect} rows={feed.recent} />
  <div class="surface-card rounded-xl">
    <div class="request-bar flex flex-wrap items-center justify-between gap-2 hairline-b px-4 sm:px-6">
      <div class="flex flex-wrap items-center gap-3">
        <h2 class="text-sm font-semibold">{row ? active ? t.currentRequest : t.lastRequest : notice}</h2>
        {#if row}
          {#if queued}<span class="muted">{t.queued} {queued}</span>{/if}
            <span class="font-mono-num muted">#{row.id}</span>
            <span class="phase" data-phase={row.phase} role="status">
              {#if active}<span class="pulse-dot busy"></span>{/if}
              {phaseLabel(t, row.phase)}
            </span>
        {/if}
      </div>
      <span class="muted ml-auto">{t.requestTime} <b class="font-mono-num">{duration(row?.elapsed_ms)}</b></span>
    </div>

    {#if row && feed.active.length > 1}
      <div class="flex gap-2 overflow-x-auto px-4 py-2" role="group" aria-label={t.currentRequest}>
        {#each feed.active as item (item.id)}
          <button type="button" class="seg-btn shrink-0 rounded-md px-3 py-2 text-xs" class:active={row.id === item.id}
            aria-pressed={row.id === item.id} onclick={() => selection = { instance: feed.instance, id: item.id }}>
            #{item.id} · {phaseLabel(t, item.phase)}
            {#if item.phase === 'decode'} · {grouped(item.generated_tokens)} tok · {speed(item.decode_tok_s)} tok/s
            {:else if item.phase === 'prefill'} · {percent(prefillProgress(item), 0)}{/if}
          </button>
        {/each}
      </div>
    {/if}
    <div class="grid grid-cols-1 sm:grid-cols-2">
      <section class="channel prefill" aria-label={t.kpiPrefill}>
        <div class="channel-head">
          <h3>{row?.phase === 'completed' ? t.meanPrefill : t.kpiPrefill}</h3>
          <span class="font-mono-num">{duration(row?.prefill_ms)}</span>
        </div>
        <div class="rate font-mono-num" class:pending={row?.prefill_tok_s == null}>
          <strong>{speed(row?.prefill_tok_s, row?.prefill_partial)}</strong><span>tok/s</span>
        </div>
        <div class="progress-line" title={row?.prefill_partial ? t.partialProgress : undefined}>
          <span>{t.freshInput}</span>
          <b class="font-mono-num">
            {#if row?.prefill_partial && progress !== undefined && fresh !== undefined}
              ≈{grouped(Math.floor(progress * fresh))}
            {:else}
              {grouped(row?.prefilled_tokens)}
            {/if}
            / {grouped(fresh)} tok
          </b>
          {#if progress !== undefined}
            <progress max="1" value={progress} aria-label={t.kpiPrefill}></progress>
            <span class="font-mono-num">{row?.prefill_partial ? '≈' : ''}{Math.floor(progress * 100)}%</span>
          {/if}
        </div>
        <div class="trace">
          {#if prefill.length < 2 && cache != null && fresh != null && (row?.phase === 'decode' || row?.phase === 'completed')}
            <div class="breakdown">
              <div class="split">
                <span>{t.channelHit}<b>{percent(cache)}</b></span>
                <span>{t.freshInput}<b>{percent(1 - cache)}</b></span>
              </div>
              <div class="meter"><div style:width={percent(cache)}></div></div>
              <div class="split font-mono-num">
                <span>{grouped(row.cached_tokens)} tok</span>
                <span>{grouped(fresh)} tok</span>
              </div>
            </div>
          {:else if !prefill.length && previous?.prefill.length && fresh !== 0}
            <div class="prior" inert><Oscilloscope points={previous.prefill} label={t.priorTrace} empty="" /></div>
            <span class="caption">{t.priorTrace} #{feed.recent[0].id}</span>
          {:else}
            <Oscilloscope points={prefill} label={t.kpiPrefill}
              empty={fresh === 0 ? t.cacheOnly : active ? t.waitingSample : row ? t.noSamples : ''} />
          {/if}
        </div>
      </section>

      <section class="channel decode" aria-label={t.kpiDecode}>
        <div class="channel-head">
          <h3>{row?.phase === 'completed' ? t.meanDecode : t.kpiDecode}</h3>
          <span class="font-mono-num">{duration(row?.decode_ms)}</span>
        </div>
        <div class="rate font-mono-num" class:pending={row?.decode_tok_s == null}>
          <strong>{speed(row?.decode_tok_s)}</strong><span>tok/s</span>
          {#if active}
            <span class="running">{t.currentMean}<b>{speed(runningMean)}</b></span>
          {/if}
        </div>
        <div class="progress-line">
          <span>{t.outputCount}</span>
          <b class="font-mono-num">{grouped(row?.generated_tokens)} tok</b>
          {#if row?.reasoning_tokens}
            <span class="ml-auto">{t.reasoningTokens} <b class="font-mono-num">{grouped(row.reasoning_tokens)}</b></span>
          {:else if row?.decode_tok_s}
            <span class="ml-auto font-mono-num">{(1000 / row.decode_tok_s).toFixed(1)} ms/tok</span>
          {/if}
        </div>
        <div class="trace">
          {#if !decode.length && previous?.decode.length }
            <div class="prior" inert><Oscilloscope points={previous.decode} label={t.priorTrace} empty="" /></div>
            <span class="caption">{t.priorTrace} #{feed.recent[0].id}</span>
          {:else}
            <Oscilloscope points={decode} average={runningMean ?? (row?.phase === 'completed' ? row.decode_tok_s : undefined)} label={t.kpiDecode} empty={active ? t.waitingSample : row ? t.noSamples : ''} />
          {/if}
        </div>
      </section>
    </div>

    <dl class="summary hairline-t">
      <div><dt>{t.queueTime}</dt><dd>{duration(row?.queue_ms)}</dd></div>
      <div><dt>{t.firstToken}</dt><dd>{duration(row?.first_token_ms)}</dd></div>
      <div><dt>{t.inputTokens}</dt><dd>{grouped(row?.prompt_tokens)}</dd></div>
      <div><dt>{t.cached}</dt><dd>{grouped(row?.cached_tokens)}</dd></div>
      <div><dt>{t.channelHit}</dt><dd>{percent(cache)}</dd></div>
      <div><dt>{t.reasoningEffort}</dt><dd>{row?.reasoning?.effective_effort ? effortLabel(t, row.reasoning.effective_effort) : '--'}</dd></div>
      <div><dt>{t.specAcceptRate}</dt><dd>{percent(accepted)}</dd></div>
      <div><dt>{t.routeHit}</dt><dd>{percent(routeHit)}</dd></div>
    </dl>
  </div>

  <div class="surface-card rounded-xl overflow-hidden">
    <div class="px-4 sm:px-6 py-3 hairline-b flex flex-wrap items-center justify-between gap-2">
      <div class="seg-control flex items-center">
        <button type="button" aria-pressed={panel === 'requests'} class="seg-btn px-3 py-1 font-medium" class:active={panel === 'requests'}
          onclick={() => (panel = 'requests')}>{t.traceLedger}</button>
        <button type="button" aria-pressed={panel === 'engine'} class="seg-btn px-3 py-1 font-medium" class:active={panel === 'engine'}
          onclick={() => (panel = 'engine')}>{t.engineStatus}</button>
        {#if logPanel}
          <button type="button" aria-pressed={panel === 'logs'} class="seg-btn px-3 py-1 font-medium" class:active={panel === 'logs'}
            onclick={() => (panel = 'logs')}>{t.runtimeLogs}</button>
        {/if}
      </div>
      {#if panel === 'requests'}
        <span class="muted">{t.recentWindow.replace('{n}', String(feed.recent.length))}</span>
      {/if}
    </div>
    {#if panel === 'requests'}
      {#key feed.instance}
        <RequestHistory bind:this={ledger} {t} rows={feed.recent} curves={feed.curves} {openPlayground} {copy} />
      {/key}
    {:else if panel === 'engine'}
      <EngineMetrics {t} {health} {row} />
    {:else if logPanel}
      {@render logPanel()}
    {/if}
  </div>
</section>

<style>
  .monitor { container-type:inline-size; font-size: 12px; font-variant-numeric: tabular-nums; }
  .muted, .channel-head, .summary dt, .progress-line, .rate span { color: var(--ink-secondary); }
  b { font-weight: 550; color: var(--ink-primary); }
  .request-bar { min-height: 56px; padding-block: 8px; }
  .phase { display: flex; align-items: center; gap: 8px; color: var(--ink-secondary); }
  .phase[data-phase="decode"], .phase[data-phase="prefill"] {
    background:var(--accent-soft); color:var(--accent); padding:3px 10px; border-radius:20px;
  }
  .phase[data-phase="prefill"] { background:color-mix(in srgb,var(--signal-blue) 12%,transparent); color:var(--signal-blue); }
  .phase .pulse-dot { background:currentColor; box-shadow:none; }
  .phase[data-phase="completed"] { color: var(--signal-green); }
  .phase[data-phase="failed"] { color: var(--danger); }
  .prefill { --trace-color: var(--signal-blue); }
  .decode { --trace-color: var(--accent); border-left: 1px solid var(--border-hairline); }
  .channel { min-width: 0; padding: 20px 24px; container-type:inline-size; }
  .channel-head, .channel h3, .rate, .progress-line { display: flex; align-items: center; gap: 8px; }
  .channel-head { justify-content: space-between; }
  .channel h3 { font-size: 14px; font-weight: 550; color: var(--ink-primary); }
  .channel h3::before { content: ''; width: 8px; height: 8px; border-radius: 50%; background: var(--trace-color); }
  .rate { margin-block: 12px; align-items: baseline; }
  .rate strong { font-size: clamp(40px, 4.3vw, 60px); font-weight: 550; line-height: 1.1; letter-spacing: -.04em; }
  .trace { position:relative; }
  .breakdown { height:clamp(132px,19vh,194px); display:flex; flex-direction:column; justify-content:center; gap:10px; color:var(--ink-secondary); }
  .split { display:flex; justify-content:space-between; font-size:11px; }
  .split b { display:block; font:550 20px/1.5 var(--font-mono); color:var(--signal-green); }
  .split span:last-child { text-align:right; }
  .split span:last-child b { color:var(--signal-blue); }
  .meter { height:12px; background:var(--signal-blue); border-radius:4px; overflow:hidden; }
  .meter div { height:100%; background:var(--signal-green); }
  @media(max-width:639px) { .breakdown { height:98px; gap:6px; } }
  .prior { opacity:.32; }
  .caption { position:absolute; inset:0; display:grid; place-items:center; color:var(--ink-secondary); }
  .running { margin-left:auto; display:grid; justify-items:end; gap:2px; font:11px var(--font-sans); align-self:center; }
  .running b { display:flex; align-items:center; gap:6px; color:var(--accent); font:550 16px var(--font-mono); }
  .running b::before { content:''; width:16px; border-top:1px dashed currentColor; }
  @container (max-width:315px) {
    .rate strong { font-size:32px; }
    .progress-line { font-size:11px; gap:4px; }
    .running b { font-size:14px; }
  }
  .rate.pending { color: var(--ink-muted); }
  .progress-line { margin-bottom: 16px; min-height:20px; flex-wrap: wrap; }
  progress { appearance: none; flex: 1; min-width: 24px; width: 0; height: 5px; border: 0; background: var(--bg-well); border-radius: 4px; overflow: hidden; }
  progress::-webkit-progress-bar { background: var(--bg-well); }
  progress::-webkit-progress-value { background: var(--trace-color); }
  progress::-moz-progress-bar { background: var(--trace-color); }
  .summary { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; padding: 16px 24px; }
  .summary dd { font: 550 14px/1.5 var(--font-mono); margin-top: 4px; }
  .summary dt { font-size:11px; }
  @container (min-width:1080px) {
    .summary { grid-template-columns:repeat(8,minmax(0,1fr)); }
  }
  @media (min-width: 640px) and (max-width: 799px) {
    .channel { padding: 16px; }
    .progress-line { font-size: 11px; gap: 6px; }
  }
  @media (max-width: 639px) {
    .channel { padding: 16px; }
    .decode { border: 0; border-top: 1px solid var(--border-hairline); }
    .rate { margin-block: 8px; }
    .rate strong { font-size: 32px; }
    .progress-line { margin-bottom: 8px; }
    .summary { grid-template-columns: repeat(2, minmax(0, 1fr)); padding: 16px; gap: 12px; }
    .summary dd { margin: 0; font-size: 13px; }
    .seg-control { flex-wrap: wrap; }
  }
</style>
