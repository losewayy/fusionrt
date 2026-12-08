<script lang="ts">
  let { used, limit, size = 30 }: { used?: number; limit?: number; size?: number } = $props()

  const circumference = 2 * Math.PI * 15
  const ratio = $derived(used !== undefined && limit ? Math.min(1, Math.max(0, used / limit)) : 0)
  const tone = $derived(ratio >= 0.95 ? 'var(--danger)' : ratio >= 0.8 ? 'var(--signal-amber)' : 'var(--ink-primary)')
</script>

<svg width={size} height={size} viewBox="0 0 36 36" aria-hidden="true" class="shrink-0">
  <circle cx="18" cy="18" r="15" fill="none" stroke="var(--bg-well)" stroke-width="4" />
  <circle cx="18" cy="18" r="15" fill="none" stroke={tone} stroke-width="4" stroke-linecap="round"
    stroke-dasharray={circumference} stroke-dashoffset={circumference * (1 - ratio)} transform="rotate(-90 18 18)" />
  <text x="18" y="21" text-anchor="middle" class="ring-label">{used === undefined || !limit ? '--' : Math.round(ratio * 100)}</text>
</svg>

<style>
  .ring-label {
    font-family: var(--font-mono);
    font-size: 9px;
    font-weight: 600;
    fill: var(--ink-secondary);
    font-variant-numeric: tabular-nums;
  }
</style>
