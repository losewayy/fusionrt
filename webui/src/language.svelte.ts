import { onMount } from 'svelte'
import type { Locale } from './i18n'

export type Language = 'auto' | Locale

function preferredLocale(): Locale {
  for (const tag of navigator.languages?.length ? navigator.languages : [navigator.language]) {
    const language = tag.toLowerCase().split('-')[0]
    if (language === 'zh') return 'zh-CN'
    if (language === 'en') return 'en'
  }
  return 'en'
}

export function createLanguage(saved: unknown) {
  let preference = $state<Language>(saved === 'en' || saved === 'zh-CN' ? saved : 'auto')
  let system = $state(preferredLocale())
  onMount(() => {
    const refresh = () => { system = preferredLocale() }
    window.addEventListener('languagechange', refresh)
    return () => window.removeEventListener('languagechange', refresh)
  })
  return {
    get preference() { return preference },
    set preference(value: Language) { preference = value },
    get locale() { return preference === 'auto' ? system : preference },
  }
}
