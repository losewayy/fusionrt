import assert from 'node:assert/strict'
import test from 'node:test'
import { build } from 'vite'
import { nonReasoningRate, requestReport } from '../src/telemetry.ts'

test('non-reasoning throughput uses total time and only completed, measured turns', () => {
  const row = { phase: 'completed', generated_tokens: 80, reasoning_tokens: 60, elapsed_ms: 2000, decode_ms: 500 }
  assert.equal(nonReasoningRate(row), 10)
  assert.equal(nonReasoningRate({ ...row, reasoning_tokens: 80 }), 0)
  for (const change of [{ phase: 'failed' }, { reasoning_tokens: undefined }, { reasoning_tokens: 81 }, { elapsed_ms: 0 }])
    assert.equal(nonReasoningRate({ ...row, ...change }), undefined)
})

test('the default build targets the three routes served by the engine', async () => {
  const { output } = await build({ logLevel: 'error', build: { write: false } })
  const assets = new Map(output.map(file => [file.fileName, file]))
  const html = assets.get('dashboard.html')?.source
  assert.ok(html, 'missing dashboard.html')
  assert.match(html, /src=["']\/dashboard\.js["']/)
  assert.match(html, /href=["']\/dashboard\.css["']/)
  assert.ok(assets.get('dashboard.js')?.code)
  const css = assets.get('dashboard.css')?.source
  assert.ok(css)
  // The server has no route for separate font or image files.
  for (const [, url] of css.matchAll(/url\(\s*["']?([^"')]+)/g)) assert.match(url, /^data:/)
})

test('copied request details preserve reported prefix counts and omit missing ones', () => {
  const row = { id: 7, phase: 'completed', prompt_tokens: 512, generated_tokens: 2, elapsed_ms: 90 }
  assert.deepEqual(JSON.parse(requestReport(row)), row)
  const matched = { ...row, prefix_common_tokens: 128, prefix_restore_gap_tokens: 0 }
  assert.deepEqual(JSON.parse(requestReport({ ...matched, prompt: 'private' })), matched)
})
