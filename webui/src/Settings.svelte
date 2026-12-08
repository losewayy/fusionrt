<script lang="ts">
  import { ArrowLeft, Copy as CopyIcon, FolderOpen, Plus, RefreshCw } from '@lucide/svelte'
  import type { Copy, Locale } from './i18n'
  import type { Library } from './runtime'

  type PathKind = 'model' | 'directory' | 'profile'
  type Theme = 'light' | 'dark'

  let {
    t, locale = $bindable(), theme = $bindable(), library, busy, back, browse, path, scan, copy, quit,
  }: {
    t: Copy
    locale: Locale
    theme: Theme
    library?: Library
    busy: boolean
    back: () => void
    browse: (kind: PathKind) => void
    path: (kind: PathKind, value: string, remove?: boolean) => Promise<boolean>
    scan: () => void
    copy: (value: string) => void
    quit: () => void
  } = $props()

  let entry = $state('')
  let kind = $state<PathKind>('directory')
  const apiAddresses = [
    { label: 'openAIAddress', url: location.origin + '/v1' },
    { label: 'anthropicAddress', url: location.origin },
  ] as const

  async function add(event: SubmitEvent) {
    event.preventDefault()
    if (await path(kind, entry.trim())) entry = ''
  }
</script>

<section class="settings-surface space-y-4" aria-labelledby="settings-heading">
  <div class="surface-card rounded-xl p-4 sm:p-5 space-y-4">
    <div class="flex items-center justify-between gap-2">
      <div>
        <div class="micro-label">{t.settings}</div>
        <h1 id="settings-heading" class="text-base font-semibold mt-0.5">{t.appearance}</h1>
      </div>
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={back}>
        <ArrowLeft size={14} />{t.backToConsole}
      </button>
    </div>
    <div class="settings-grid grid grid-cols-1 sm:grid-cols-2 gap-3">
      <label>{t.language}
        <select class="field-control" aria-label={t.language} bind:value={locale}>
          <option value="zh-CN">简体中文</option><option value="en">English</option>
        </select>
      </label>
      <label>{t.theme}
        <select class="field-control" aria-label={t.theme} bind:value={theme}>
          <option value="light">{t.light}</option><option value="dark">{t.dark}</option>
        </select>
      </label>
    </div>
  </div>

  <div class="surface-card rounded-xl p-4 sm:p-5 space-y-3">
    <div class="flex items-center justify-between gap-2">
      <div>
        <div class="micro-label">{t.modelLibrary}</div>
        <h2 class="text-sm font-semibold mt-0.5">{t.libraryCount} · {library?.models.length ?? 0}</h2>
      </div>
    </div>
    <p class="text-xs" style="color: var(--ink-secondary);">{t.libraryHelp}</p>
    <div class="flex flex-wrap gap-2">
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={() => browse('directory')} disabled={busy}>
        <FolderOpen size={14} />{t.addDirectory}
      </button>
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={() => browse('model')} disabled={busy}>
        <Plus size={14} />{t.fromDisk}
      </button>
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={scan} disabled={busy}>
        <RefreshCw size={14} />{t.rescan}
      </button>
    </div>
    {#if library?.directories?.length}
      <ul class="grid gap-1 text-xs">
        {#each library.directories as dir (dir)}
          <li class="flex items-center justify-between gap-2 py-1 hairline-b">
            <code class="font-mono-num break-all" style="color: var(--ink-secondary);">{dir}</code>
            <button type="button" class="btn-instrument px-2 py-1 rounded text-[11px] shrink-0" aria-label={t.removeDirectory + ' ' + dir}
              onclick={() => path('directory', dir, true)} disabled={busy}>{t.remove}</button>
          </li>
        {/each}
      </ul>
    {:else}
      <p class="text-[11px]" style="color: var(--ink-muted);">{t.noDirectories}</p>
    {/if}
    <form class="grid grid-cols-1 sm:grid-cols-[minmax(115px,auto)_minmax(120px,1fr)_auto] gap-2" onsubmit={add}>
      <select class="field-control" aria-label={t.addPath} bind:value={kind}>
        <option value="directory">{t.directories}</option><option value="model">{t.modelFile}</option><option value="profile">{t.profile}</option>
      </select>
      <input class="field-control" aria-label={t.pastePath} placeholder={t.pastePath} bind:value={entry} required />
      <button type="submit" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" disabled={busy || !entry.trim()}>{t.addPath}</button>
    </form>
  </div>

  <div class="surface-card rounded-xl p-4 sm:p-5 space-y-3">
    <div>
      <div class="micro-label">{t.profile}</div>
      <p class="text-xs mt-1" style="color: var(--ink-secondary);">{t.profileHelp}</p>
    </div>
    <code class="block font-mono-num text-[11px] break-all" style="color: var(--ink-secondary);">{library?.profile || t.autoProfile}</code>
    <div class="flex flex-wrap gap-2">
      <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" onclick={() => browse('profile')} disabled={busy}>{t.pickProfile}</button>
      {#if library?.profile}
        <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" onclick={() => path('profile', '')} disabled={busy}>{t.clearProfile}</button>
      {/if}
    </div>
  </div>

  <div class="surface-card rounded-xl p-4 sm:p-5 space-y-3">
    <div class="micro-label">{t.service}</div>
    <dl class="grid gap-2 text-xs">
      {#each apiAddresses as { label, url } (label)}
        <div class="flex flex-wrap items-center justify-between gap-2">
          <dt style="color: var(--ink-muted);">{t[label]}</dt>
          <dd class="flex items-center gap-2">
            <code class="font-mono-num break-all" style="color: var(--ink-secondary);">{url}</code>
            <button type="button" class="btn-instrument px-2 py-1 rounded text-[11px] flex items-center gap-1" aria-label={t.copy + ' ' + t[label]}
              onclick={() => copy(url)}><CopyIcon size={12} />{t.copy}</button>
          </dd>
        </div>
      {/each}
      <div class="flex flex-wrap items-center justify-between gap-2">
        <dt style="color: var(--ink-muted);">{t.enginePath}</dt>
        <dd><code class="font-mono-num break-all" style="color: var(--ink-secondary);">{library?.engine || '--'}</code></dd>
      </div>
    </dl>
    <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" style="color: var(--danger);" onclick={quit}>{t.quit}</button>
  </div>
</section>
