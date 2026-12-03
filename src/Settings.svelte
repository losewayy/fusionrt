<script lang="ts">
  import { ArrowLeft, Copy as CopyIcon, FolderOpen, Plus, RefreshCw } from '@lucide/svelte'
  import { Button } from '$lib/components/ui/button/index.js'
  import type { Copy, Locale } from './i18n'
  import type { Library } from './runtime'

  type PathKind = 'model' | 'directory' | 'profile'
  type Theme = 'system' | 'light' | 'dark'
  let {
    t, locale = $bindable(), theme = $bindable(), library, busy, back, browse, path, scan, copy, quit,
  }: {
    t: Copy; locale: Locale; theme: Theme; library?: Library; busy: boolean
    back: () => void; browse: (kind: PathKind) => void
    path: (kind: PathKind, value: string, remove?: boolean) => Promise<boolean>
    scan: () => void; copy: (value: string) => void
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

<section class="settings-page" aria-labelledby="settings-heading">
  <div class="settings-surface">
    <Button variant="ghost" size="sm" onclick={back}><ArrowLeft size={16} />{t.back}</Button>
    <h1 id="settings-heading">{t.settings}</h1>

    <section class="settings-section">
      <h2>{t.appearance}</h2>
      <div class="settings-grid">
        <label>{t.language}
          <select aria-label={t.language} bind:value={locale}><option value="zh-CN">简体中文</option><option value="en">English</option></select>
        </label>
        <label>{t.theme}
          <select aria-label={t.theme} bind:value={theme}><option value="system">{t.system}</option><option value="light">{t.light}</option><option value="dark">{t.dark}</option></select>
        </label>
      </div>
    </section>

    <section class="settings-section">
      <div class="settings-section-head"><h2>{t.modelLibrary}</h2><span>{t.libraryCount} · {library?.models.length ?? 0}</span></div>
      <p>{t.libraryHelp}</p>
      <div class="settings-actions">
        <Button variant="outline" size="sm" onclick={() => browse('directory')} disabled={busy}><FolderOpen size={16} />{t.addDirectory}</Button>
        <Button variant="outline" size="sm" onclick={() => browse('model')} disabled={busy}><Plus size={16} />{t.fromDisk}</Button>
        <Button variant="ghost" size="sm" onclick={scan} disabled={busy}><RefreshCw size={15} />{t.rescan}</Button>
      </div>
      {#if library?.directories?.length}
        <ul class="directory-list">
          {#each library.directories as dir (dir)}
            <li><code>{dir}</code><Button variant="ghost" size="sm" aria-label={t.removeDirectory + ' ' + dir} onclick={() => path('directory', dir, true)} disabled={busy}>{t.remove}</Button></li>
          {/each}
        </ul>
      {:else}
        <p class="field-note">{t.noDirectories}</p>
      {/if}
      <form class="settings-path" onsubmit={add}>
        <select aria-label={t.addPath} bind:value={kind}><option value="directory">{t.directories}</option><option value="model">{t.modelFile}</option><option value="profile">{t.profile}</option></select>
        <input aria-label={t.pastePath} placeholder={t.pastePath} bind:value={entry} required />
        <Button type="submit" variant="outline" disabled={busy || !entry.trim()}>{t.addPath}</Button>
      </form>
    </section>

    <section class="settings-section">
      <h2>{t.profile}</h2>
      <p>{t.profileHelp}</p>
      <code class="path-value">{library?.profile || t.autoProfile}</code>
      <div class="settings-actions">
        <Button variant="outline" size="sm" onclick={() => browse('profile')} disabled={busy}>{t.pickProfile}</Button>
        {#if library?.profile}<Button variant="ghost" size="sm" onclick={() => path('profile', '')} disabled={busy}>{t.clearProfile}</Button>{/if}
      </div>
    </section>

    <section class="settings-section">
      <h2>{t.service}</h2>
      <dl class="service-settings">
        {#each apiAddresses as { label, url } (label)}
          <div>
            <dt>{t[label]}</dt>
            <dd><code>{url}</code><Button variant="ghost" size="sm" aria-label={t.copy + ' ' + t[label]} onclick={() => copy(url)}><CopyIcon size={15} />{t.copy}</Button></dd>
          </div>
        {/each}
        <div><dt>{t.enginePath}</dt><dd><code>{library?.engine || '—'}</code></dd></div>
      </dl>
      <Button size="sm" variant="outline" onclick={quit}>{t.quit}</Button>
    </section>
  </div>
</section>
