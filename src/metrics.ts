import type { Message, TurnUsage } from './history'
import type { Health } from './runtime'

export function formatTime(ms?: number) {
  return ms === undefined ? '—' : ms < 1000 ? Math.round(ms) + ' ms' : (ms / 1000).toFixed(2) + ' s'
}

export function streamRate(usage: TurnUsage) {
  const count = usage.completionTokens ?? 0
  const interval = (usage.lastTokenMs ?? usage.elapsedMs) - (usage.firstTokenMs ?? Infinity)
  return count > 1 && interval > 0 ? (count - 1) * 1000 / interval : undefined
}

export function effectiveContext(health: Health) {
  const max = health.max_seq
  const active = health.max_active_tokens
  return active && max ? Math.min(max, active) : active || max
}

export function summarizeTurns(messages: Message[]) {
  let latest: Message | undefined
  let input = 0
  let cached = 0
  for (const message of messages) {
    if (!message.usage) continue
    latest = message
    const { inputTokens, cachedTokens } = message.usage
    if (inputTokens !== undefined && inputTokens > 0 && cachedTokens !== undefined) {
      input += inputTokens
      cached += cachedTokens
    }
  }
  return { latest, input, cached }
}
