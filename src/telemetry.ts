import type { Conversation, Message, TurnUsage } from './history'
import { streamRate } from './metrics'
import type { Health, Placement } from './runtime'

export type Trace = {
  id: string
  conversationId: string
  modelName: string
  usage: TurnUsage
  decode?: number
  prefill?: number
  hit?: number
  kind: 'decode' | 'prefill'
  finishReason?: string
}

export type Sample = { decode?: number; prefill?: number; hit?: number; vram?: number; host?: number }

export const sampleWindow = 40

export function prefillRate(usage: TurnUsage) {
  const tokens = usage.inputTokens
  const seconds = (usage.firstTokenMs ?? 0) / 1000
  return tokens && seconds > 0 ? tokens / seconds : undefined
}

export function cacheHit(usage: TurnUsage) {
  const input = usage.inputTokens
  return input && input > 0 && usage.cachedTokens !== undefined ? usage.cachedTokens / input : undefined
}

export function dominantPhase(usage: TurnUsage): Trace['kind'] {
  const prefill = usage.firstTokenMs ?? 0
  return prefill > usage.elapsedMs - prefill ? 'prefill' : 'decode'
}

export function toTrace(message: Message, conversation: Conversation): Trace | undefined {
  if (message.role !== 'assistant' || !message.usage) return undefined
  const usage = message.usage
  return {
    id: 'TR-' + message.id.slice(0, 4).toUpperCase(),
    conversationId: conversation.id,
    modelName: message.modelName ?? conversation.modelId,
    usage,
    decode: streamRate(usage),
    prefill: prefillRate(usage),
    hit: cacheHit(usage),
    kind: dominantPhase(usage),
    finishReason: message.finishReason,
  }
}

export function traceReport(trace: Trace) {
  return {
    id: trace.id,
    model: trace.modelName,
    phase: trace.kind,
    finish_reason: trace.finishReason ?? null,
    input_tokens: trace.usage.inputTokens ?? null,
    output_tokens: trace.usage.completionTokens ?? null,
    cached_tokens: trace.usage.cachedTokens ?? null,
    ttft_ms: trace.usage.firstTokenMs ?? null,
    decode_tok_s: trace.decode ?? null,
    prefill_tok_s: trace.prefill ?? null,
    elapsed_ms: Math.round(trace.usage.elapsedMs),
  }
}

export function logLevel(line: string): 'error' | 'warn' | 'info' {
  if (/\b(error|fatal|failed|failure)\b/i.test(line)) return 'error'
  if (/\b(warn|warning)\b/i.test(line)) return 'warn'
  return 'info'
}
export function collectTraces(conversations: Conversation[]) {
  return conversations.flatMap((conversation) =>
    [...conversation.messages].reverse().flatMap((message) => toTrace(message, conversation) ?? []))
}

export function pushSample(samples: Sample[], sample: Sample) {
  return [...samples.slice(-(sampleWindow - 1)), sample]
}

export function devicePlan(placement: Placement) {
  return placement.required_device_bytes + placement.attached_device_bytes
}

export function expertResidency(placement: Placement) {
  return placement.total_experts > 0 ? placement.gpu_resident_experts / placement.total_experts : undefined
}

export function hostResidentBytes(health: Health) {
  const placement = health.placement
  return (health.host_kv_bytes ?? 0) + (placement?.host_streamed_weight_bytes ?? 0) + (placement?.tier3_ram_lru_bytes ?? 0)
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

export function series(samples: Sample[], channel: keyof Sample, limit = 24) {
  return samples.slice(-limit).map((sample) => sample[channel])
}

export function heat(value: number | undefined, best: number | undefined) {
  if (value === undefined || best === undefined || best <= 0) return 0
  return Math.min(1, Math.max(0, value / best))
}

export function residencyCells(total: number, resident: number, cap = 256) {
  if (total <= 0) return { cells: 0, perCell: 0, resident: 0 }
  const cells = Math.min(cap, total)
  return { cells, perCell: total / cells, resident: Math.round((resident / total) * cells) }
}

export function heatColor(ratio: number, cap = 55) {
  const share = Math.round(Math.min(1, Math.max(0, ratio)) ** 3 * cap)
  return `color-mix(in oklab, var(--accent) ${share}%, var(--ink-primary))`
}

export function peak(samples: Sample[], channel: keyof Sample) {
  const values = samples.map((sample) => sample[channel]).filter((value): value is number => value !== undefined)
  return values.length ? Math.max(...values) : undefined
}

export function average(samples: Sample[], channel: keyof Sample) {
  const values = samples.map((sample) => sample[channel]).filter((value): value is number => value !== undefined)
  return values.length ? values.reduce((total, value) => total + value, 0) / values.length : undefined
}
