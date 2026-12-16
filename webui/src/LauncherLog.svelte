<script lang="ts">
  import { onMount } from 'svelte'
  import type { Copy } from './i18n'
  import { logLevel } from './telemetry'

  let { t, logs, refreshLogs, copy }: {
    t: Copy
    logs: string[]
    refreshLogs: () => void
    copy: (value: string) => void
  } = $props()

  let follow = $state(true)
  let warningsOnly = $state(false)
  let logBox = $state<HTMLDivElement>()

  const logLines = $derived(logs.map((text, index) => ({ number: index + 1, text, level: logLevel(text) })))
  const visibleLogs = $derived(warningsOnly ? logLines.filter((line) => line.level !== 'info') : logLines)
  const warningCount = $derived(logLines.filter((line) => line.level !== 'info').length)

  onMount(() => {
    refreshLogs()
    const timer = setInterval(refreshLogs, 3000)
    return () => clearInterval(timer)
  })

  $effect(() => {
    const count = logs.length
    if (follow && logBox && count) logBox.scrollTop = logBox.scrollHeight
  })
</script>

<div class="flex flex-wrap items-center gap-2 p-4 hairline-b">
  <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={!warningsOnly}
    onclick={() => (warningsOnly = false)}>{t.filterAll}</button>
  <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={warningsOnly}
    onclick={() => (warningsOnly = true)}>{t.filterWarnings} {warningCount}</button>
  <button type="button" class="filter-btn btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" data-active={follow}
    aria-pressed={follow} onclick={() => (follow = !follow)}>{t.follow}</button>
  <button type="button" class="btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" onclick={() => copy(logs.join('\n'))}>{t.copy}</button>
  <button type="button" class="btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" onclick={refreshLogs}>{t.loadLogs}</button>
</div>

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
