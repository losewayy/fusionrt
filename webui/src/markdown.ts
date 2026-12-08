import DOMPurify from 'dompurify'
import { Marked, Renderer, type TokenizerAndRendererExtension, type Tokens } from 'marked'

const formulaLimit = 4096
const delimiters = [
  { open: '$$', close: '$$', display: true },
  { open: '\\[', close: '\\]', display: true },
  { open: '\\(', close: '\\)', display: false },
  { open: '$', close: '$', display: false },
] as const

type Formula = { raw: string; expression: string; display: boolean }

function escapedAt(text: string, index: number) {
  let escapes = 0
  for (let offset = index - 1; text[offset] === '\\'; offset--) escapes++
  return escapes % 2 !== 0
}

function readFormula(source: string, multiline: boolean): Formula | undefined {
  const delimiter = delimiters.find(({ open }) => source.startsWith(open))
  if (!delimiter || (multiline && !delimiter.display)) return
  const { open, close, display } = delimiter
  const rest = source.slice(open.length, open.length + formulaLimit + close.length)
  const search = multiline ? rest : rest.split(/\r?\n/, 1)[0]
  let end = search.indexOf(close)
  while (end >= 0 && escapedAt(search, end)) end = search.indexOf(close, end + close.length)
  if (end < 0) return
  const expression = search.slice(0, end)
  const length = open.length + end + close.length
  if (expression.length > formulaLimit || !expression.trim()) return
  // A closing dollar followed by a digit is usually the start of a second price.
  if (open === '$' && (/^\s|\s$/.test(expression) || /[\d$]/.test(source[length] ?? ''))) return
  return { raw: source.slice(0, length), expression: expression.trim(), display }
}

function escapeHtml(value: string) {
  return value.replace(/[&<>"']/g, (character) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[character] ?? character)
}

function formulaHtml({ raw, expression, display }: Tokens.Generic) {
  if (typeof expression !== 'string') return escapeHtml(raw)
  return '<span data-reply-tex="' + escapeHtml(expression) + '" data-reply-math="' + (display ? 'block' : 'inline') +
    '">' + escapeHtml(raw.trim()) + '</span>'
}

const blockMath: TokenizerAndRendererExtension = {
  name: 'replyBlockMath',
  level: 'block',
  start: (source) => source.search(/(?:^|\n) {0,3}(?=\$\$|\\\[)/),
  tokenizer(source) {
    const indent = /^ {0,3}/.exec(source)?.[0] ?? ''
    const formula = readFormula(source.slice(indent.length), true)
    if (!formula) return
    const lineEnd = /^[ \t]*(?:\r?\n|$)/.exec(source.slice(indent.length + formula.raw.length))
    if (!lineEnd) return
    return { ...formula, type: 'replyBlockMath', raw: indent + formula.raw + lineEnd[0] }
  },
  renderer: formulaHtml,
}

const inlineMath: TokenizerAndRendererExtension = {
  name: 'replyInlineMath',
  level: 'inline',
  start: (source) => source.search(/\$|\\[[(]/),
  tokenizer(source) {
    const formula = readFormula(source, false)
    if (formula) return { ...formula, type: 'replyInlineMath' }
  },
  renderer: formulaHtml,
}

const markdown = new Marked({
  gfm: true,
  extensions: [blockMath, inlineMath],
  renderer: {
    table(token) {
      return '<div data-reply-table>' + Renderer.prototype.table.call(this, token) + '</div>'
    },
  },
})

export function renderReply(text: string) {
  return DOMPurify.sanitize(markdown.parse(text, { async: false }), {
    ALLOWED_TAGS: ['p', 'strong', 'em', 'del', 'pre', 'code', 'a', 'ol', 'ul', 'li', 'blockquote',
      'table', 'thead', 'tbody', 'tr', 'td', 'th', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'br', 'hr', 'div', 'span'],
    ALLOWED_ATTR: ['href', 'title', 'start', 'align', 'data-reply-table', 'data-reply-tex', 'data-reply-math'],
    ADD_URI_SAFE_ATTR: ['data-reply-tex'],
    ALLOW_DATA_ATTR: false,
  })
}

let mathModule: Promise<typeof import('temml')> | undefined

export async function renderReplyMath(root: HTMLElement) {
  const formulas = root.querySelectorAll<HTMLSpanElement>('span[data-reply-tex]')
  if (!formulas.length) return
  const math = await (mathModule ??= import('temml')).catch(() => {
    mathModule = undefined
  })
  if (!math) return
  for (const formula of formulas) {
    const expression = formula.dataset.replyTex
    if (!formula.isConnected || !expression || expression.length > formulaLimit) continue
    try {
      const markup = math.default.renderToString(expression, {
        displayMode: formula.dataset.replyMath === 'block',
        trust: false,
        throwOnError: true,
        maxExpand: 500,
        maxSize: [40, 256],
      })
      const safe = DOMPurify.sanitize(markup, {
        USE_PROFILES: { mathMl: true },
        FORBID_TAGS: ['annotation-xml'],
        FORBID_ATTR: ['href', 'xlink:href', 'src', 'style'],
        ALLOW_DATA_ATTR: false,
        RETURN_DOM_FRAGMENT: true,
      })
      if (safe?.querySelector('math')) formula.replaceChildren(safe)
    } catch {
      // The original source stays readable when the formula cannot be rendered.
    }
  }
}
