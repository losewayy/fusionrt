<script lang="ts">
  import { duration, fixed, grouped, speed, type Point } from './telemetry'

  let { points, label, empty, average }: { average?: number; points: Point[]; label: string; empty: string } = $props()
  const id = $props.id()
  let width = $state(0)
  let height = $state(0)
  let cursor = $state<number>()
  const left = $derived(points.some((p) => p.rate >= 10000) ? 52 : 40)
  const right = $derived(Math.max(left, width - 10))
  const top = 10
  const bottom = $derived(Math.max(top, height - 24))
  const first = $derived(points.length > 1 ? points[0].ms : 0)
  const last = $derived(points.at(-1)?.ms ?? 0)
  const span = $derived(Math.max(1, last - first))
  const ticks = $derived(width >= 420 ? 4 : 2)
  const ceiling = $derived.by(() => {
    const max = Math.max(1, average ?? 0, ...points.map((point) => point.rate)) * 1.05
    const step = 10 ** (Math.floor(Math.log10(max)) - 1)
    return Math.ceil(max / step) * step
  })
  const plot = $derived(points.map((point) => ({
    ...point,
    x: left + (point.ms - first) * (right - left) / span,
    y: bottom - point.rate * (bottom - top) / ceiling,
  })))

  // Horizontal tangents pass through the measured samples without overshoot.
  const line = $derived(plot.map(({ x, y }, i) => {
    if (!i) return 'M' + x + ',' + y
    const prev = plot[i - 1]
    const bend = (x - prev.x) / 3
    return 'C' + (prev.x + bend) + ',' + prev.y + ' ' + (x - bend) + ',' + y + ' ' + x + ',' + y
  }).join(''))
  const nearest = $derived.by(() => {
    const x = cursor
    if (x === undefined || !plot.length) return plot.at(-1)
    return plot.reduce((best, point) => Math.abs(point.x - x) < Math.abs(best.x - x) ? point : best)
  })

  function timeLabel(ms: number) {
    return last < 1000 ? fixed(ms, 0) + ' ms' : fixed(ms / 1000, span < 1000 ? 2 : 1) + ' s'
  }
</script>

<div class="scope-frame" bind:clientWidth={width} bind:clientHeight={height}>
  {#if width > 0 && height > 0}
    <svg {width} {height} role="img" aria-label={label}
      onpointermove={(event) => (cursor = event.clientX - event.currentTarget.getBoundingClientRect().left)}
      onpointerleave={() => (cursor = undefined)} onpointercancel={() => (cursor = undefined)}>
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--trace-color)" stop-opacity="0.15" />
          <stop offset="100%" stop-color="var(--trace-color)" stop-opacity="0" />
        </linearGradient>
      </defs>
      {#each [0, 1, 2] as i}
        {@const y = top + (bottom - top) * i / 2}
        {@const value = ceiling * (2 - i) / 2}
        <line x1={left} x2={right} y1={y} y2={y} stroke="var(--grid-line)" stroke-dasharray={i === 2 ? 'none' : '4 3'} />
        {#if points.length}
          <text x={left - 8} y={y + 3} text-anchor="end">{value < 10 && value ? fixed(value) : grouped(value)}</text>
        {/if}
      {/each}
      {#if points.length}
        {#each Array.from({ length: ticks + 1 }, (_, i) => i) as i}
          {@const x = left + (right - left) * i / ticks}
          <text x={x} y={bottom + 18} text-anchor={i === 0 ? 'start' : i === ticks ? 'end' : 'middle'}>
            {timeLabel(first + (last - first) * i / ticks)}
          </text>
        {/each}
        {#if plot.length > 1}
          <path d={line + 'L' + right + ',' + bottom + 'L' + left + ',' + bottom + 'Z'} fill={'url(#' + id + ')'} />
          <path d={line} fill="none" stroke="var(--trace-color)" stroke-width="1.8" />
        {/if}
        {#if average != null && plot.length > 1}
          {@const baseline = bottom - average * (bottom - top) / ceiling}
          <line x1={left} x2={right} y1={baseline} y2={baseline} stroke="var(--trace-color)" stroke-opacity=".55" stroke-dasharray="5 4" />
        {/if}
        {#if nearest}
          {#if cursor !== undefined}
            <line x1={nearest.x} x2={nearest.x} y1={top} y2={bottom} stroke="var(--border-strong)" />
          {/if}
          <circle cx={nearest.x} cy={nearest.y} r="3.5" fill="var(--trace-color)" stroke="var(--bg-surface)" stroke-width="1.5" />
        {/if}
      {:else}
        <text x={width / 2} y={(top + bottom) / 2 + 4} text-anchor="middle" class="empty">{empty}</text>
      {/if}
    </svg>
    {#if nearest && cursor !== undefined}
      <div class="readout" style:left={Math.min(Math.max(0, nearest.x - 58), width - 118) + 'px'}>
        {duration(nearest.ms)}<br /><b>{speed(nearest.rate, nearest.partial)} tok/s</b>
      </div>
    {/if}
  {/if}
</div>

<style>
  .scope-frame { height: clamp(132px, 19vh, 194px); }
  text { font: 10px var(--font-mono); fill: var(--ink-secondary); font-variant-numeric: tabular-nums; }
  .empty { font: 12px var(--font-sans); }
  .readout {
    position: absolute;
    top: 0;
    width: 116px;
    pointer-events: none;
    padding: 6px 8px;
    border-radius: 8px;
    background: var(--bg-elevated);
    border: 1px solid var(--border-hairline);
    box-shadow: var(--shadow-subtle);
    font: 11px/1.5 var(--font-mono);
    color: var(--ink-secondary);
  }
  b { color: var(--ink-primary); }
  @media (max-width: 639px) {
    .scope-frame { height: 98px; }
  }
</style>
