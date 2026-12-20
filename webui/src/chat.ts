import type { Message, Picture, TurnUsage } from './history'
import { reasoningChoice, type Health, type Sampling } from './runtime.ts'

function wireMessage(message: Message) {
  const content = message.pictures?.length
    ? [
        { type: 'text', text: message.text },
        ...message.pictures.map(({ uri }) => ({ type: 'image_url', image_url: { url: uri } })),
      ]
    : message.text
  return {
    role: message.role, content,
    ...(message.reasoning ? { reasoning_content: message.reasoning } : {}),
  }
}

type ReplyEvent = {
  choices?: { delta?: { content?: string; reasoning_content?: string }; finish_reason?: string | null }[]
  error?: { message?: string } | string
  usage?: {
    prompt_tokens?: number
    completion_tokens?: number
    prompt_tokens_details?: { cached_tokens?: number }
  }
}

type StreamResult = TurnUsage & { finishReason?: string }

async function completion(body: object, signal: AbortSignal) {
  const response = await fetch('/v1/chat/completions', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body), signal,
  })
  if (!response.ok) {
    const data = await response.json().catch(() => null) as ReplyEvent | null
    const message = typeof data?.error === 'string' ? data.error : data?.error?.message
    throw new Error(message || 'Inference HTTP ' + response.status)
  }
  return response
}

export async function streamReply(health: Health, messages: Message[], sampling: Sampling,
  signal: AbortSignal, delta: (content: string, reasoning: string) => void,
  onRequest?: (id: number) => void): Promise<StreamResult> {
  const start = performance.now()
  const reasoning = reasoningChoice(sampling, health)
  const response = await completion({
    model: health.model, messages: messages.map(wireMessage), stream: true, stream_options: { include_usage: true },
    temperature: sampling.temperature, top_p: sampling.topP,
    ...(reasoning !== 'auto' ? { reasoning_effort: reasoning } : {}),
  }, signal)
  if (!response.body) throw new Error('Empty inference stream')
  const requestID = Number(response.headers.get('X-FusionRT-Request-ID'))
  if (Number.isSafeInteger(requestID) && requestID > 0) onRequest?.(requestID)
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  let done = false
  const stats: StreamResult = { elapsedMs: 0 }
  let pendingText = ''
  let pendingReasoning = ''
  let flushTimer: ReturnType<typeof setTimeout> | undefined
  function flush() {
    if (flushTimer !== undefined) clearTimeout(flushTimer)
    flushTimer = undefined
    if (pendingText || pendingReasoning) delta(pendingText, pendingReasoning)
    pendingText = ''
    pendingReasoning = ''
  }
  function event(frame: string, receivedMs: number) {
    const payload = frame.split(/\r?\n/).filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart()).join('\n')
    if (!payload) return
    if (payload === '[DONE]') { done = true; return }
    const packet = JSON.parse(payload) as ReplyEvent
    if (packet.error) throw new Error(typeof packet.error === 'string' ? packet.error : packet.error.message)
    const choice = packet.choices?.[0]
    if (choice?.finish_reason) stats.finishReason = choice.finish_reason
    const text = choice?.delta
    if (text?.content || text?.reasoning_content) {
      stats.firstTokenMs ??= receivedMs
      stats.lastTokenMs = receivedMs
      if (text.content?.trim()) stats.firstAnswerMs ??= receivedMs
      pendingText += text.content ?? ''
      pendingReasoning += text.reasoning_content ?? ''
      flushTimer ??= setTimeout(flush, 24)
    }
    if (packet.usage) {
      stats.inputTokens = packet.usage.prompt_tokens
      stats.completionTokens = packet.usage.completion_tokens
      stats.cachedTokens = packet.usage.prompt_tokens_details?.cached_tokens
    }
  }
  try {
    while (!done) {
      const part = await reader.read()
      const receivedMs = performance.now() - start
      if (part.done) {
        if (buffer.trim()) event(buffer, receivedMs)
        break
      }
      buffer += part.value
      const frames = buffer.split(/\r?\n\r?\n/)
      buffer = frames.pop() ?? ''
      for (const frame of frames) event(frame, receivedMs)
    }
    if (!done) throw new Error('The inference stream ended before completion')
    stats.elapsedMs = performance.now() - start
  } finally {
    flush()
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
  return stats
}

export async function preparePicture(file: File): Promise<Picture> {
  const bitmap = await createImageBitmap(file)
  try {
    let scale = Math.min(1, 1536 / Math.max(bitmap.width, bitmap.height))
    const canvas = document.createElement('canvas')
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Canvas unavailable')
    for (;;) {
      canvas.width = Math.max(1, Math.round(bitmap.width * scale))
      canvas.height = Math.max(1, Math.round(bitmap.height * scale))
      ctx.fillStyle = '#ffffff'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
      const uri = canvas.toDataURL('image/jpeg', 0.92)
      if (uri.length <= 2500000 || scale <= 0.15) return { name: file.name, uri }
      scale *= 0.8
    }
  } finally {
    bitmap.close()
  }
}

export async function verifyToolCall(model: string, signal: AbortSignal): Promise<{ result: number; reply: string }> {
  const tools = [{ type: 'function', function: {
    name: 'add', description: 'Return the sum of two numbers.',
    parameters: { type: 'object', properties: { a: { type: 'number' }, b: { type: 'number' } }, required: ['a', 'b'] },
  } }]
  const prompt = { role: 'user', content: 'Call the add tool with a=12 and b=30, then report its result.' }
  const first = await completion({
    model, messages: [prompt], tools, tool_choice: { type: 'function', function: { name: 'add' } },
  }, signal)
  const { choices } = await first.json()
  const message = choices?.[0]?.message
  const call = message?.tool_calls?.[0]
  if (!call?.id || call.function?.name !== 'add') throw new Error('The model did not call the add tool')
  const { a, b } = JSON.parse(call.function.arguments)
  if (a !== 12 || b !== 30) throw new Error('The model returned unexpected tool arguments')
  const result = a + b
  const second = await completion({
    model, messages: [prompt, message, { role: 'tool', tool_call_id: call.id, content: JSON.stringify({ result }) }],
    tools, tool_choice: 'none',
  }, signal)
  const reply = (await second.json()).choices?.[0]?.message?.content
  if (typeof reply !== 'string' || !reply.includes(String(result))) throw new Error('The model did not report the tool result')
  return { result, reply }
}
