<script lang="ts">
  let { values, color = 'var(--accent)', height = 26 }: {
    values: (number | undefined)[]
    color?: string
    height?: number
  } = $props()

  let width = $state(0)
  const known = $derived(values.filter((value): value is number => value !== undefined))
  const low = $derived(known.length ? Math.min(...known) : 0)
  const span = $derived(known.length ? Math.max(...known) - low || 1 : 1)
  const points = $derived(known.length < 2 || width <= 0 ? [] : known.map((value, index) => ({
    x: (index / (known.length - 1)) * width,
    y: height - 2 - ((value - low) / span) * (height - 4),
  })))
  const line = $derived(points.map((point, index) => `${index ? 'L' : 'M'}${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(''))
  const area = $derived(points.length
    ? `${line}L${points[points.length - 1].x.toFixed(1)},${height}L${points[0].x.toFixed(1)},${height}Z`
    : '')
  const last = $derived(points.length ? points[points.length - 1] : undefined)
</script>

<div class="w-full" style="height: {height}px" bind:clientWidth={width}>
  {#if points.length}
    <svg {width} {height} aria-hidden="true">
      <path d={area} fill={color} fill-opacity="0.10" />
      <path d={line} fill="none" stroke={color} stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round" />
      {#if last}<circle cx={last.x} cy={last.y} r="2" fill={color} />{/if}
    </svg>
  {/if}
</div>
