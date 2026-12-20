import assert from 'node:assert/strict'
import test from 'node:test'
import { streamReply } from '../src/chat.ts'
import { reasoningChoice, reasoningChoices } from '../src/runtime.ts'

const qwen = { mode: 'effort', default_effort: 'high', efforts: ['off', 'low', 'high', 'xhigh'] }
const recipient = { mode: 'effort', default_effort: 'xhigh', efforts: ['low', 'medium', 'high', 'xhigh'] }

test('model changes keep the reasoning menu and streamed request in sync', async (t) => {
  let sent
  t.mock.method(globalThis, 'fetch', async (_, options) => {
    sent = JSON.parse(options.body)
    return new Response('data: [DONE]\n\n')
  })
  const saved = Object.freeze({ reasoning: 'off', temperature: 1, topP: 0.95 })
  async function check(reasoning, sampling, expected) {
    const health = { model: 'current', reasoning }
    const visible = reasoningChoice(sampling, health)
    assert.equal(visible, expected)
    if (visible !== 'auto') assert.ok(reasoningChoices(health).includes(visible))
    await streamReply(health, [], sampling, new AbortController().signal, () => {})
    assert.equal(sent.model, health.model)
    assert.equal(sent.reasoning_effort, expected === 'auto' ? undefined : expected)
    assert.equal(sent.temperature, sampling.temperature)
    assert.equal(sent.top_p, sampling.topP)
  }
  await check(recipient, saved, 'auto')
  await check(qwen, saved, 'off')
  await check(recipient, { reasoning: 'none' }, 'auto')
  await check(qwen, { reasoning: 'none' }, 'off')
  await check(recipient, { reasoning: 'minimal' }, 'low')
  await check(recipient, { reasoning: 'medium' }, 'medium')
  await check(qwen, { reasoning: 'medium' }, 'high')
  await check({ mode: 'toggle', efforts: ['off', 'on'] }, { reasoning: 'high' }, 'on')
  await check({ mode: 'none', efforts: [] }, saved, 'auto')
  await check({ mode: 'effort', default_effort: 'medium', efforts: ['low', 'medium', 'high'] }, { reasoning: 'xhigh' }, 'high')
  await check(recipient, { reasoning: 'on' }, 'xhigh')
  await check(undefined, saved, 'auto')
})
