<script lang="ts">
  import type { Copy } from './i18n'
  import { grouped, type Sample } from './telemetry'

  type Channel = 'decode' | 'prefill' | 'hit'

  let { samples, channels, t }: {
    samples: Sample[]
    channels: Record<Channel, boolean>
    t: Copy
  } = $props()

  let width = $state(0)
  let height = $state(0)

  const pad = { left: 46, right: 40, top: 10, bottom: 20 }
  const plotWidth = $derived(Math.max(0, width - pad.left - pad.right))
  const plotHeight = $derived(Math.max(0, height - pad.top - pad.bottom))
  const baseline = $derived(pad.top + plotHeight)
  const scaleMax = (values: (number | undefined)[]) => {
    const known = values.filter((value): value is number => value !== undefined)
    return known.length ? Math.max(1, Math.max(...known) * 1.15) : 1
  }
  const leftMax = $derived(scaleMax(samples.map((sample) => sample.decode)))
  const prefillMax = $derived(scaleMax(samples.map((sample) => sample.prefill)))
  const rows = [0, 1, 2, 3]
  const columns = [0, 1, 2, 3, 4, 5, 6, 7]

  function tickLabel(value: number) {
    return leftMax >= 100 ? grouped(value) : leftMax >= 10 ? String(Math.round(value)) : value.toFixed(1)
  }

  function xAt(index: number) {
    return pad.left + (index / Math.max(1, samples.length - 1)) * plotWidth
  }

  function yLeft(value: number) {
    return baseline - (value / leftMax) * plotHeight
  }

  function yPrefill(value: number) {
    return baseline - (value / prefillMax) * plotHeight
  }

  function yRight(ratio: number) {
    return baseline - Math.min(1, Math.max(0, ratio)) * plotHeight
  }

  function points(values: (number | undefined)[], scale: (value: number) => number) {
    const runs: { x: number; y: number }[][] = [[]]
    values.forEach((value, index) => {
      if (value === undefined) {
        if (runs[runs.length - 1].length) runs.push([])
        return
      }
      runs[runs.length - 1].push({ x: xAt(index), y: scale(value) })
    })
    return runs.filter((run) => run.length > 0)
  }

  function linePath(values: (number | undefined)[], scale: (value: number) => number) {
    return points(values, scale)
      .map((run) => run.map((point, index) => `${index ? 'L' : 'M'}${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(''))
      .join('')
  }

  function areaPath(values: (number | undefined)[], scale: (value: number) => number) {
    return points(values, scale)
      .filter((run) => run.length > 1)
      .map((run) => `M${run[0].x.toFixed(1)},${baseline.toFixed(1)}` +
        run.map((point) => `L${point.x.toFixed(1)},${point.y.toFixed(1)}`).join('') +
        `L${run[run.length - 1].x.toFixed(1)},${baseline.toFixed(1)}Z`)
      .join('')
  }

  const decodeValues = $derived(samples.map((sample) => sample.decode))
  const prefillValues = $derived(samples.map((sample) => sample.prefill))
  const hitValues = $derived(samples.map((sample) => sample.hit))
</script>

<div class="scope-frame" bind:clientWidth={width} bind:clientHeight={height}>
  {#if width > 0 && height > 0}
    <svg {width} {height} role="img" aria-label={t.scopeTitle}>
      {#each rows as row (row)}
        {@const y = pad.top + (plotHeight * row) / 3}
        <line x1={pad.left} x2={pad.left + plotWidth} y1={y} y2={y} stroke="var(--grid-line)" stroke-width="1" />
        <text x={pad.left - 8} y={y + 3} text-anchor="end" class="scope-tick">{tickLabel((leftMax * (3 - row)) / 3)}</text>
        <text x={pad.left + plotWidth + 8} y={y + 3} text-anchor="start" class="scope-tick">{Math.round(((3 - row) / 3) * 100)}%</text>
      {/each}
      {#each columns as column (column)}
        {@const x = pad.left + (plotWidth * column) / 7}
        <line x1={x} x2={x} y1={pad.top} y2={baseline} stroke="var(--grid-line)" stroke-width="1" />
      {/each}

      {#if channels.decode}
        <path d={areaPath(decodeValues, yLeft)} fill="var(--accent)" fill-opacity="0.10" />
        <path d={linePath(decodeValues, yLeft)} fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" />
      {/if}
      {#if channels.prefill}
        <path d={linePath(prefillValues, yPrefill)} fill="none" stroke="var(--signal-blue)" stroke-width="1.5" stroke-linejoin="round" />
      {/if}
      {#if channels.hit}
        <path d={linePath(hitValues, yRight)} fill="none" stroke="var(--signal-green)" stroke-width="1.6" stroke-dasharray="4 3" />
      {/if}

      {#if !samples.length}
        <text x={pad.left + plotWidth / 2} y={pad.top + plotHeight / 2} text-anchor="middle" class="scope-empty">{t.scopeAwait}</text>
      {/if}
    </svg>
  {/if}
</div>

<style>
  .scope-tick {
    font-family: var(--font-mono);
    font-size: 10px;
    fill: var(--ink-muted);
    font-variant-numeric: tabular-nums;
  }

  .scope-empty {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    fill: var(--ink-muted);
  }
</style>
