<script lang="ts">
  import type { Copy } from './i18n'
  import type { Language } from './language.svelte'

  let { t, language = $bindable(), theme = $bindable() }: {
    t: Copy
    language: Language
    theme: 'light' | 'dark'
  } = $props()
</script>

<div class="settings-grid grid grid-cols-1 sm:grid-cols-2 gap-3">
  <label>{t.language}
    <select class="field-control" aria-label={t.language} bind:value={language}>
      <option value="auto">{t.systemLanguage}</option>
      <option value="zh-CN" lang="zh-CN">简体中文</option>
      <option value="en" lang="en">English</option>
    </select>
  </label>
  <label>{t.theme}
    <select class="field-control" aria-label={t.theme} bind:value={theme}>
      <option value="light">{t.light}</option><option value="dark">{t.dark}</option>
    </select>
  </label>
</div>
