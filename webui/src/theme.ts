let timer: ReturnType<typeof setTimeout>

export function applyTheme(theme: 'light' | 'dark') {
  const root = document.documentElement
  if (root.dataset.theme === theme) return
  if (root.dataset.theme) {
    clearTimeout(timer)
    root.classList.add('theme-changing')
    timer = setTimeout(() => root.classList.remove('theme-changing'), 380)
  }
  root.dataset.theme = theme
}
