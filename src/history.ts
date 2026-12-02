import { defaultSampling, type Sampling } from './runtime'

export type Picture = { name: string; uri: string }

export type Message = {
  id: string
  role: 'user' | 'assistant'
  text: string
  reasoning?: string
  modelName?: string
  pictures?: Picture[]
  unfinished?: boolean
}

export type TurnUsage = {
  firstTokenMs?: number
  completionTokens?: number
  cachedTokens?: number
  inputTokens?: number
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

export function newConversation(modelId = ''): Conversation {
  return { id: crypto.randomUUID(), modelId, draft: '', messages: [], sampling: { ...defaultSampling } }
}

export function conversationTitle(conversation: Conversation, fallback: string) {
  const first = conversation.messages.find((message) => message.role === 'user')
  return first?.text.trim().replace(/\s+/g, ' ') || first?.pictures?.[0]?.name || fallback
}

export function loadHistory(): History {
  try {
    const stored = JSON.parse(localStorage.getItem(storageKey) ?? 'null') as History | null
    if (stored && Array.isArray(stored.conversations) &&
        stored.conversations.every((item) => item?.id && Array.isArray(item.messages) && item.sampling) &&
        stored.conversations.some((item) => item.id === stored.currentId)) return stored
  } catch {
    // A private browser can block storage.
  }
  const initial = newConversation()
  return { conversations: [initial], currentId: initial.id }
}

export function saveHistory(history: History) {
  try {
    localStorage.setItem(storageKey, JSON.stringify(history))
    return true
  } catch {
    return false
  }
}
