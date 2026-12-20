<script lang="ts">
  import { applyTheme } from './theme'
  import { onMount } from 'svelte'
  import { Copy, Moon, Sun, Settings, X } from '@lucide/svelte'
  import Telemetry from './Telemetry.svelte'
  import { copy } from './i18n'
  import { liveHealth, type Health } from './runtime'
  import { currentRequest, emptyFeed, subscribeTelemetry } from './telemetry'

  import { createLanguage } from './language.svelte'
  import Appearance from './Appearance.svelte'

  const languageKey = 'fusionrt-dashboard-language'
  function savedLanguage() {
    try { return localStorage.getItem(languageKey) } catch { return null }
  }
  const language = createLanguage(savedLanguage())
  const t = $derived(copy[language.locale])
  let settings: HTMLDialogElement
  const themeKey = 'fusionrt-dashboard-theme'
  function initialTheme() {
    try {
      const stored = localStorage.getItem(themeKey)
      if (stored === 'dark' || stored === 'light') return stored
    } catch { /* Preferences may be disabled. */ }
    return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  }

  let theme = $state<'dark' | 'light'>(initialTheme())
  let health = $state.raw<Health>()
  let feed = $state.raw(emptyFeed())
  let notice = $state('')
  let fallback = $state('')
  let noticeTimer: ReturnType<typeof setTimeout>
  const online = $derived(feed.status === 'online')
  const active = $derived(currentRequest(feed.active))
  const row = $derived(online ? active ?? feed.recent[0] : undefined)
  const api = $derived.by(() => {
    const url = new URL('/v1', location.origin)
    if (health?.api_port) url.port = String(health.api_port)
    return url.href
  })

  $effect(() => {
    applyTheme(theme)
    document.documentElement.lang = language.locale
    try { localStorage.setItem(languageKey, language.preference) } catch { /* optional */ }
    document.title = 'FusionRT'
    try { localStorage.setItem(themeKey, theme) } catch { /* optional */ }
  })

  onMount(() => {
    let revision = 0
    let retry: ReturnType<typeof setTimeout>
    async function refreshHealth() {
      clearTimeout(retry)
      const request = ++revision
      const next = await liveHealth().catch(() => undefined)
      if (request !== revision) return
      if (next) health = next
      // No request has to finish for the background expert cache to fill.
      if (next?.warmup_state === 'warming' || (!next && feed.status !== 'reconnecting'))
        retry = setTimeout(refreshHealth, 3000)
    }
    void refreshHealth()
    const close = subscribeTelemetry((next) => {
      const changed = feed.instance && feed.instance !== next.instance
      if (changed) health = undefined
      const transitioned = next.lifecycle && next.lifecycle !== (feed.lifecycle ?? health?.lifecycle)
      // Short requests can finish between two SSE snapshots without an active row.
      const finished = feed.totals && next.totals && feed.totals.finished !== next.totals.finished
      if (next.status === 'online' && (changed || transitioned || feed.status === 'reconnecting' ||
          (!next.active.length && (feed.active.length || finished)))) void refreshHealth()
      feed = next
    })
    return () => {
      close()
      revision++
      clearTimeout(retry)
      clearTimeout(noticeTimer)
    }
  })

  async function copyValue(value: string) {
    clearTimeout(noticeTimer)
    fallback = ''
    try {
      await navigator.clipboard.writeText(value)
      notice = t.copied
      noticeTimer = setTimeout(() => { notice = '' }, 1800)
    } catch {
      // A LAN HTTP address may have no Clipboard API. Offer selectable text.
      notice = t.copyFailed
      fallback = value
    }
  }
</script>

<header class="instrument-bar">
  <div class="instrument-line max-w-[1440px] mx-auto px-4 sm:px-6">
    <h1 class="flex items-center gap-2 text-base font-semibold tracking-tight">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <rect x="2" y="2" width="20" height="20" rx="4" stroke="currentColor" stroke-width="1.8" />
        <rect x="6" y="6" width="5" height="12" rx="1" fill="var(--accent)" />
        <rect x="13" y="6" width="5" height="5" rx="1" fill="currentColor" />
        <rect x="13" y="13" width="5" height="5" rx="1" fill="currentColor" fill-opacity="0.35" />
      </svg>
      FusionRT
    </h1>
    <div class="status flex items-center gap-2 text-xs" role="status">
      <span class="pulse-dot" class:idle={!online}></span>
      {online ? t.online : feed.status === 'reconnecting' ? t.reconnecting : t.connecting}
    </div>
    <div class="model flex items-center gap-4 min-w-0 text-xs">
      {#if health}
        <span class="font-mono-num truncate font-medium" title={health.model}>{health.model}</span>
        <span class="acceleration flex items-center gap-2 font-mono-num shrink-0" title={active ? t.currentRequest : t.lastRequest}>
          {health.backend.toUpperCase()}{row?.cuda_graph ? ' Graph' : ''}
          {#if row?.speculative_active && row.speculative_mode && row.speculative_mode !== 'none'}
            <span>{row.speculative_mode.toUpperCase()}</span>
          {/if}
        </span>
      {/if}
    </div>
    <div class="flex items-center gap-2">
      <button type="button" class="btn-instrument h-8 px-3 rounded-md flex items-center gap-2 text-xs" title={api}
        aria-label={t.copyApi} onclick={() => copyValue(api)}><Copy size={14} strokeWidth={1.5} /><span class="hidden sm:inline">{t.copy} API</span></button>
      <button type="button" class="btn-instrument w-8 h-8 rounded-md flex items-center justify-center"
        aria-haspopup="dialog" title={t.settings} aria-label={t.settings} onclick={() => settings.showModal()}>
        <Settings size={16} strokeWidth={1.5} />
      </button>
      <button type="button" class="theme-toggle btn-instrument w-8 h-8 rounded-md flex items-center justify-center"
        title={t.themeHint} aria-label={t.themeHint} onclick={() => (theme = theme === 'dark' ? 'light' : 'dark')}>
        {#if theme === 'dark'}<Sun size={16} strokeWidth={1.5} />{:else}<Moon size={16} strokeWidth={1.5} />{/if}
      </button>
    </div>
  </div>
</header>

<dialog bind:this={settings} aria-labelledby="appearance-title" class="surface-card rounded-xl p-5">
  <div class="flex items-center justify-between gap-3 mb-5">
    <h2 id="appearance-title" class="font-semibold">{t.appearance}</h2>
    <button type="button" class="btn-instrument w-8 h-8 rounded-md flex items-center justify-center"
      aria-label={t.closeSettings} onclick={() => settings.close()}><X size={16} /></button>
  </div>
  <Appearance {t} bind:language={language.preference} bind:theme />
</dialog>

<main class="max-w-[1440px] mx-auto px-4 sm:px-6 py-4 sm:py-6">
  <Telemetry {t} {feed} {health} copy={copyValue} />
</main>

{#if notice}
  <div class="toast-bar" role="status">
    {notice}
    {#if fallback}
      <button type="button" class="ml-3 underline" onclick={() => (notice = '')}>{t.dismiss}</button>
      <textarea class="block mt-2 font-mono-num w-full" readonly value={fallback} aria-label={t.copy}
        onfocus={(event) => event.currentTarget.select()}></textarea>
    {/if}
  </div>
{/if}

<style>
  :global(body) {
    min-width: 0;
    --font-sans: "Inter Variable", "Noto Sans SC", "PingFang SC", "Microsoft YaHei UI", sans-serif;
    --font-mono: "JetBrains Mono Variable", "Noto Sans SC", "PingFang SC", "Microsoft YaHei UI", monospace;
    font-family: var(--font-sans);
  }
  dialog { margin:auto; width:min(480px, 94vw); color:var(--ink-primary); background:var(--bg-surface); }
  dialog::backdrop { background:rgb(0 0 0 / .42); }
  .instrument-line {
    display: grid;
    grid-template-columns: auto auto minmax(0, 1fr) auto;
    align-items: center;
    gap: 16px;
    min-height: 60px;
  }
  .status, .acceleration { color: var(--ink-secondary); }
  .model { padding-left: 16px; border-left: 1px solid var(--border-hairline); }
  @media (max-width: 720px) {
    .instrument-line { grid-template-columns: auto 1fr auto; gap: 8px 12px; padding-block: 12px; }
    .model { grid-row: 2; grid-column: 1 / -1; padding: 0; border: 0; justify-content: space-between; }
    .model:empty { display: none; }
  }
  @media (max-width: 360px) {
    .instrument-line { column-gap: 8px; }
    .instrument-line button { padding-inline: 6px; }
  }
</style>
