<script lang="ts">
  import type { Copy } from './i18n'
  import { duration, grouped, phaseLabel, speed, type RequestRow } from './telemetry'

  let { t, rows, inspect }: { t: Copy; rows: RequestRow[]; inspect: (id: number) => void } = $props()
  let limit = $state(50)
  let hover = $state<number>()
  let focusedGroup = $state<string>()
  let focused = $state<number>()
  function navigate(event: KeyboardEvent) {
    const item = event.currentTarget as HTMLButtonElement
    const target = {
      ArrowLeft: item.previousElementSibling, ArrowRight: item.nextElementSibling,
      Home: item.parentElement?.firstElementChild, End: item.parentElement?.lastElementChild,
    }[event.key]
    if (target instanceof HTMLButtonElement) {
      event.preventDefault()
      target.focus()
    }
  }
  const history = $derived(rows.slice(0, limit).reverse())
  const selected = $derived(history.find(r => r.id === (hover ?? focused)))
  const done = $derived(history.filter(r => r.phase === 'completed'))
  const ttft = $derived(done.flatMap(r => r.first_token_ms ?? []))
  const channels = $derived([
    { key: 'prefill', title: t.meanPrefill, color: 'var(--signal-blue)' },
    { key: 'decode', title: t.meanDecode, color: 'var(--accent)' },
  ] as const)
  function series(key: 'prefill' | 'decode') {
    let time = 0, work = 0, peak = 0
    const bars = history.map(r => {
      const rate = r[key === 'decode' ? 'decode_tok_s' : 'prefill_tok_s']
      const ms = r[key === 'decode' ? 'decode_ms' : 'prefill_ms']
      if (r.phase !== 'completed' || rate == null || !ms) return { id: r.id, rate: undefined }
      time += ms
      work += ms * rate
      peak = Math.max(peak, rate)
      return { id: r.id, rate }
    })
    return { bars, average: time ? work / time : undefined, peak }
  }
</script>

<section class="overview surface-card rounded-xl" aria-label={t.overview}>
  <div class="range">
    <select class="btn-instrument rounded-md px-2 py-1" aria-label={t.overview} bind:value={limit}>
      {#each [5, 20, 50] as n}
        <option value={n}>{t.recentWindow.replace('{n}', String(n))}</option>
      {/each}
    </select>
    <small>{t.successCount} {done.length} / {history.length}</small>
  </div>
  {#each channels as channel}
    {@const data = series(channel.key)}
    <div class="metric" style:--tone={channel.color} title={t.weightedRate}>
      <span>{channel.title}</span>
      <div><b>{speed(data.average)}</b> tok/s</div>
      <div class="bars" role="group" aria-label={channel.title}>
        {#each data.bars as bar (bar.id)}
          <button type="button" class:linked={bar.id === selected?.id}
            aria-label={t.traceLedgerHint + ' #' + bar.id + ' · ' + channel.title + ' ' + speed(bar.rate) + ' tok/s'}
            tabindex={bar.id === (focusedGroup === channel.key ? focused : history.at(-1)?.id) ? 0 : -1}
            onpointerenter={() => hover = bar.id} onpointerleave={() => hover = undefined}
            onfocus={() => { focused = bar.id; focusedGroup = channel.key }}
            onblur={() => { focused = undefined; focusedGroup = undefined }}
            onkeydown={navigate} onclick={() => { hover = undefined; inspect(bar.id) }}>
            <i style:height={(data.peak ? (bar.rate ?? 0) / data.peak * 100 : 0) + '%'} class:missing={bar.rate == null}></i>
          </button>
        {/each}
      </div>
    </div>
  {/each}
  <div><span>{t.meanFirst}</span><b>{duration(ttft.length ? ttft.reduce((a,b) => a+b,0) / ttft.length : undefined)}</b></div>
  <div><span>{t.totalOutput}</span><b>{grouped(done.reduce((s,r) => s + r.generated_tokens, 0))}</b></div>
  {#if selected}
    <div class="readout">
      <span>#{selected.id} · {phaseLabel(t,selected.phase)}</span>
      <span>{t.tracePrefill} <strong>{speed(selected.prefill_tok_s)}</strong></span>
      <span>{t.traceDecode} <strong>{speed(selected.decode_tok_s)}</strong> tok/s</span>
      <span>{duration(selected.elapsed_ms)}</span>
    </div>
  {/if}
</section>

<style>
  .overview { position:relative; display:grid; grid-template-columns:auto 1fr 1fr auto auto; align-items:center; gap:clamp(18px,3vw,52px); padding:16px 24px; color:var(--ink-secondary); }
  .range { display:grid; gap:6px; justify-items:start; }
  small { font-size:11px; }
  b { display:block; color:var(--ink-primary); font:550 clamp(18px,1.6vw,24px)/1.4 var(--font-mono); }
  .metric { min-width:0; display:grid; grid-template-columns:auto minmax(0,1fr); column-gap:14px; align-items:center; }
  .metric b { display:inline; color:var(--tone); }
  .bars { display:flex; grid-area:1/2/3/3; height:38px; align-items:stretch; justify-content:flex-end; border-bottom:1px solid var(--border-hairline); }
  .bars button { flex:1; max-width:22px; min-width:0; padding-inline: .5px; display:flex; align-items:end; justify-content:center; border-radius:3px; }
  .bars button.linked { background:color-mix(in srgb,var(--tone) 16%,transparent); }
  .bars button.linked i { opacity:1; }
  .readout { position:absolute; z-index:4; top:calc(100% + 5px); left:50%; transform:translateX(-50%); pointer-events:none;
    display:flex; gap:6px 14px; justify-content:center; flex-wrap:wrap; width:max-content; max-width:96%; padding:9px 14px;
    background:var(--bg-elevated); border:1px solid var(--border-strong); border-radius:9px; box-shadow:0 6px 18px rgb(0 0 0 / .14); }
  .readout strong { font:550 13px var(--font-mono); color:var(--signal-blue); }
  .readout span:nth-child(3) strong { color:var(--accent); }
  .readout span:first-child { color:var(--ink-primary); }
  i { max-width:12px; pointer-events:none; background:var(--tone); opacity:.72; width:100%; border-radius:2px 2px 0 0; min-height:2px; }
  i.missing { background:var(--ink-muted); }

  @media(max-width:1050px) {
    .overview { grid-template-columns:auto 1fr 1fr; gap:12px 24px; }
    .range { grid-row:span 2; }
  }
  @media(max-width:700px) {
    .overview { grid-template-columns:repeat(2,minmax(0,1fr)); padding:14px; gap:10px 14px; }
    .range { grid-area:1/1/2/3; display:flex; align-items:center; justify-content:space-between; }
    .metric { display:block; }
    .bars { height:24px; margin-top:4px; justify-content:start; }
  }
</style>
