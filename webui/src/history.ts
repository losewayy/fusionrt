import type { Sampling } from './runtime'

export type Picture = { name: string; uri: string }

export type Message = {
  id: string
  role: 'user' | 'assistant'
  text: string
  reasoning?: string
  modelName?: string
  pictures?: Picture[]
  unfinished?: boolean
  finishReason?: string
  modelId?: string
  usage?: TurnUsage
}

export type TurnUsage = {
  firstTokenMs?: number
  firstAnswerMs?: number
  lastTokenMs?: number
  completionTokens?: number
  cachedTokens?: number
  inputTokens?: number
  contextLimit?: number
  elapsedMs: number
}

export type Conversation = {
  id: string
  modelId: string
  draft: string
  messages: Message[]
  sampling: Sampling
  usage?: TurnUsage
}

export type History = { conversations: Conversation[]; currentId: string }
const storageKey = 'fusionrt-conversations-v1'
const storageVersion = 2

export function newConversation(modelId = ''): Conversation {
  return { id: crypto.randomUUID(), modelId, draft: '', messages: [], sampling: {} }
}

export function conversationTitle(conversation: Conversation, fallback: string) {
  const first = conversation.messages.find((message) => message.role === 'user')
  return first?.text.trim().replace(/\s+/g, ' ') || first?.pictures?.[0]?.name || fallback
}

function migrateSampling({ temperature, topP, reasoning }: Sampling): Sampling {
  // Version 1 saved these two values even when the user never opened Sampling.
  return { temperature: temperature === 0.7 ? undefined : temperature, topP: topP === 0.9 ? undefined : topP, reasoning }
}

export function loadHistory(): History {
  try {
    const stored = JSON.parse(localStorage.getItem(storageKey) ?? 'null') as (History & { version?: number }) | null
    if (stored && Array.isArray(stored.conversations) &&
        stored.conversations.every((item) => item?.id && Array.isArray(item.messages) && item.sampling) &&
        stored.conversations.some((item) => item.id === stored.currentId)) {
      if (stored.version === storageVersion) return stored
      return { currentId: stored.currentId, conversations: stored.conversations.map((item) => ({ ...item, sampling: migrateSampling(item.sampling) })) }
    }
  } catch {
    // A private browser can block storage.
  }
  const initial = newConversation()
  return { conversations: [initial], currentId: initial.id }
}

export function saveHistory(history: History) {
  try {
    localStorage.setItem(storageKey, JSON.stringify({ ...history, version: storageVersion }))
    return true
  } catch {
    // If large inline image data URIs overflow localStorage quota, retry saving
    // text history without embedded image payloads so conversations are preserved.
    try {
      const compact: History = {
        currentId: history.currentId,
        conversations: history.conversations.map((conv) => ({
          ...conv,
          messages: conv.messages.map(({ pictures: _pictures, ...rest }) => rest),
        })),
      }
      localStorage.setItem(storageKey, JSON.stringify({ ...compact, version: storageVersion }))
      return true
    } catch {
      return false
    }
  }
}
