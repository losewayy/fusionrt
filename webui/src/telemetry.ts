import type { Copy } from './i18n'
import type { Health, Placement } from './runtime'

export type RequestRow = {
  id: number
  phase: 'queued' | 'preparing' | 'vision' | 'prefill' | 'decode' | 'completed' | 'cancelled' | 'failed'
  prompt_tokens?: number
  cached_tokens?: number
  prefix_common_tokens?: number
  prefix_restore_gap_tokens?: number
  prefilled_tokens?: number
  prefill_partial?: boolean
  prefill_progress?: number
  generated_tokens: number
  reasoning_tokens?: number
  prefill_ms?: number
  decode_ms?: number
  elapsed_ms: number
  queue_ms?: number
  prepare_ms?: number
  first_token_ms?: number
  prefill_tok_s?: number
  decode_tok_s?: number
  reasoning?: { requested_effort: string; effective_effort: string; budget_tokens: number }
  speculative_mode?: string
  speculative_active?: boolean
  spec_proposed?: number
  spec_accepted?: number
  cuda_graph?: boolean
  cuda_graph_partial_fallback?: boolean
  cuda_graph_eager_fallback_steps?: number
  gpu_resident_experts?: number
  total_expert_routes?: number
  vram_hit_routes?: number
}

type Frame = { lifecycle?: Health['lifecycle']; totals?: { prompt: number; cached: number; completed: number; finished: number; generated: number; first_ms?: number; prefill?: number; decode?: number }; instance: string; active: RequestRow[]; recent?: RequestRow[] }
const sampleLimit = 600
export type Point = { ms: number; rate: number; partial?: boolean }
export type Curves = { prefill: Point[]; decode: Point[] }
export type Feed = Frame & {
  recent: RequestRow[]
  status: 'connecting' | 'online' | 'reconnecting'
  curves: Map<number, Curves>
}

export function emptyFeed(): Feed {
  return { status: 'connecting', instance: '', active: [], recent: [], curves: new Map() }
}

// Keep separate time axes: prefill can be over before a single decode sample arrives.
// An end-of-request average is a summary, not another observation of the live rate.
function record(points: Point[], ms?: number, rate?: number, partial?: boolean) {
  if (ms == null || rate == null || !Number.isFinite(ms) || !Number.isFinite(rate)) return points
  const last = points.at(-1)
  if (last && last.ms === ms && last.rate === rate && last.partial === partial) return points
  const retained = last && last.ms === ms ? points.slice(0, -1) : points.slice(1 - sampleLimit)
  return [...retained, { ms, rate, partial }]
}

export function updateFeed(previous: Feed, frame: Frame): Feed {
  const same = previous.instance === frame.instance
  const recent = frame.recent ?? (same ? previous.recent : [])
  const curves = new Map<number, Curves>()
  for (const row of frame.active) {
    const prior = same ? previous.curves.get(row.id) : undefined
    const prefill = prior?.prefill ?? []
    const decode = prior?.decode ?? []
    curves.set(row.id, {
      prefill: record(prefill, row.prefill_ms, row.prefill_tok_s, row.prefill_partial),
      decode: row.phase === 'decode' ? record(decode, row.decode_ms, row.decode_tok_s) : decode,
    })
  }
  if (same) {
    for (const row of recent) {
      const prior = previous.curves.get(row.id)
      if (prior) curves.set(row.id, prior)
    }
  }
  const totals = frame.totals ?? (same ? previous.totals : undefined)
  return { status: 'online', lifecycle: frame.lifecycle, instance: frame.instance, active: frame.active, recent, curves, totals }
}

export function subscribeTelemetry(receive: (feed: Feed) => void) {
  let feed = emptyFeed()
  let source: EventSource
  let retry: ReturnType<typeof setTimeout> | undefined
  let retryDelayMs = 1000
  receive(feed)

  function reconnect() {
    // Network drops reconnect natively. A closed source (e.g. HTTP 503 during
    // engine restart) needs a new EventSource instead.
    clearTimeout(retry)
    const curves = new Map(feed.curves)
    // Keep finished traces, but don't join two live samples across a lost connection.
    for (const row of feed.active) curves.delete(row.id)
    feed = { ...feed, status: 'reconnecting', active: [], curves }
    receive(feed)
    if (source.readyState === EventSource.CLOSED) {
      retry = setTimeout(connect, retryDelayMs)
      retryDelayMs = Math.min(15000, retryDelayMs * 2)
    }
  }

  function connect() {
    source = new EventSource('/v1/telemetry/stream')
    source.onerror = reconnect
    source.onmessage = (event) => {
      retryDelayMs = 1000
      let frame: Frame
      try {
        frame = JSON.parse(event.data)
        if (typeof frame.instance !== 'string' || !Array.isArray(frame.active) ||
            (frame.recent !== undefined && !Array.isArray(frame.recent))) throw new Error('Invalid snapshot')
        feed = updateFeed(feed, frame)
      } catch {
        source.close()
        reconnect()
        return
      }
      receive(feed)
    }
  }

  connect()
  return () => {
    clearTimeout(retry)
    source.close()
  }
}

export function currentRequest(active: RequestRow[]) {
  return active.find((row) => row.phase === 'prefill' || row.phase === 'decode' || row.phase === 'vision')
    ?? active.find((row) => row.phase !== 'queued') ?? active[0]
}

export function phaseLabel(t: Copy, phase: RequestRow['phase']) {
  return {
    queued: t.queued, preparing: t.preparing, vision: t.visionEncoding, prefill: t.prefilling,
    decode: t.generating, completed: t.requestComplete, cancelled: t.requestCancelled, failed: t.requestFailed,
  }[phase]
}

export function effortLabel(t: Copy, value?: string) {
  switch (value) {
    case 'minimal': case 'low': case 'medium': case 'high': case 'xhigh': return t[value]
    case 'none': case 'off': return t.off
    case 'on': return t.on
    case 'auto': case 'default': return t.thinkingDefault
    default: return value || '--'
  }
}

export function freshTokens(row?: RequestRow) {
  return row?.prompt_tokens == null || row.cached_tokens == null
    ? undefined : Math.max(0, row.prompt_tokens - row.cached_tokens)
}

export function prefillProgress(row?: RequestRow) {
  if (!row) return undefined
  if (row.prefill_progress != null) return Math.min(1, Math.max(0, row.prefill_progress))
  const fresh = freshTokens(row)
  if (fresh === 0 && row.prompt_tokens) return 1
  return fresh && row.prefilled_tokens != null ? Math.min(1, row.prefilled_tokens / fresh) : undefined
}

// Includes tool output and delimiters; this is not a count of visible words.
export function nonReasoningRate(row: RequestRow) {
  const { phase, elapsed_ms, generated_tokens, reasoning_tokens } = row
  if (phase !== 'completed' || !(elapsed_ms > 0) || !Number.isFinite(elapsed_ms) ||
      reasoning_tokens == null || reasoning_tokens < 0 || reasoning_tokens > generated_tokens) return undefined
  return (generated_tokens - reasoning_tokens) * 1000 / elapsed_ms
}

// Limit exported JSON to timing and counters, even if a future server adds
// client metadata or text to the event.
export function requestReport(row: RequestRow) {
  return JSON.stringify(row, [
    'id', 'phase', 'prompt_tokens', 'cached_tokens', 'prefilled_tokens', 'prefill_progress', 'prefill_partial',
    'prefix_common_tokens', 'prefix_restore_gap_tokens',
    'generated_tokens', 'reasoning_tokens', 'queue_ms', 'prepare_ms', 'prefill_ms', 'first_token_ms', 'decode_ms',
    'elapsed_ms', 'prefill_tok_s', 'decode_tok_s', 'reasoning', 'requested_effort', 'effective_effort', 'budget_tokens',
    'speculative_mode', 'speculative_active', 'spec_proposed', 'spec_accepted', 'cuda_graph',
    'cuda_graph_partial_fallback', 'cuda_graph_eager_fallback_steps',
    'gpu_resident_experts', 'total_expert_routes', 'vram_hit_routes', 'pcie_hit_routes', 'cpu_fallback_routes',
  ], 2)
}

export function ratio(count?: number, total?: number) {
  return count != null && total && total > 0 ? count / total : undefined
}

export function devicePlan(placement: Placement) {
  return placement.required_device_bytes + placement.attached_device_bytes
}

export function gib(bytes: number | undefined, digits = 2) {
  return bytes === undefined || !Number.isFinite(bytes) ? undefined : Number((bytes / 2 ** 30).toFixed(digits))
}

export function fixed(value: number | undefined, digits = 1) {
  return value === undefined || !Number.isFinite(value) ? '--' : value.toFixed(digits)
}

export function grouped(value: number | undefined) {
  return value === undefined || !Number.isFinite(value) ? '--' : Math.round(value).toLocaleString('en-US')
}

export function percent(value: number | undefined, digits = 1) {
  return value === undefined || !Number.isFinite(value) ? '--' : (value * 100).toFixed(digits) + '%'
}

export function duration(ms?: number) {
  return ms == null || !Number.isFinite(ms) ? '--' : ms < 1000 ? fixed(ms, 0) + ' ms' : fixed(ms / 1000, 2) + ' s'
}

export function speed(rate?: number, partial?: boolean) {
  return rate == null ? '--' : (partial ? '≈' : '') + fixed(rate, rate >= 1000 ? 0 : 1)
}

export function residencyCells(total: number, resident: number, cap = 256) {
  if (total <= 0) return { cells: 0, perCell: 0, resident: 0 }
  const cells = Math.min(cap, total)
  return { cells, perCell: total / cells, resident: Math.round((resident / total) * cells) }
}
