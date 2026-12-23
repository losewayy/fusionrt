<script lang="ts">
  import { tick } from 'svelte'
  import { ChevronDown } from '@lucide/svelte'
  import Oscilloscope from './Oscilloscope.svelte'
  import type { Copy } from './i18n'
  import {
    duration, effortLabel, grouped, nonReasoningRate, percent, phaseLabel, ratio, requestReport, speed, type Curves, type RequestRow,
  } from './telemetry'

  let { t, rows, curves, copy }: {
    t: Copy
    rows: RequestRow[]
    curves: Map<number, Curves>
    copy: (value: string) => void
  } = $props()

  let table: HTMLTableElement
  export async function reveal(id: number) {
    if (!visible.some(row => row.id === id)) filter = 'all'
    expanded = id
    await tick()
    const trigger = table?.querySelector<HTMLButtonElement>('button[aria-expanded="true"]')
    trigger?.focus({ preventScroll: true })
    trigger?.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
  }
  let expanded = $state<number>()
  let filter = $state<'all' | 'prefill' | 'decode'>('all')
  const visible = $derived(rows.filter((row) => {
    if (filter === 'all') return true
    const prefill = row.prefill_ms ?? 0
    const decode = row.decode_ms ?? 0
    return prefill + decode > 0 && (prefill > decode ? filter === 'prefill' : filter === 'decode')
  }))
  const rates = $derived(visible.filter((row) => row.phase === 'completed').flatMap((row) => row.decode_tok_s ?? []))
  const peak = $derived(rates.length ? Math.max(...rates) : undefined)
</script>

{#if rows.length}
  <div class="report px-4 sm:px-6 py-2 flex items-center flex-wrap justify-between gap-2">
    <div class="flex items-center flex-wrap gap-4">
      <span>{t.bestGeneration} <b>{speed(peak)}</b> tok/s</span>
    </div>
    <select class="btn-instrument px-2 py-1 rounded-md" aria-label={t.workload} bind:value={filter}>
      <option value="all">{t.filterAll}</option>
      <option value="prefill">{t.dominantPrefill}</option>
      <option value="decode">{t.dominantDecode}</option>
    </select>
  </div>
{/if}
<div class="ledger">
  <table bind:this={table} aria-label={t.traceLedger}>
    <thead>
      <tr>
        <th>{t.traceId}</th>
        <th class="status">{t.status}</th>
        <th class="extra">{t.promptGen}</th>
        <th class="extra">{t.channelHit}</th>
        <th>{t.tracePrefill} <span>tok/s</span></th>
        <th>{t.traceDecode} <span>tok/s</span></th>
        <th class="extra">{t.ttft}</th>
        <th>{t.requestTime}</th>
      </tr>
    </thead>
    <tbody>
      {#each visible as row (row.id)}
        {@const open = expanded === row.id}
        {@const accepted = ratio(row.spec_accepted, row.spec_proposed)}
        {@const netRate = nonReasoningRate(row)}
        {@const routeHit = ratio(row.vram_hit_routes, row.total_expert_routes)}
        {@const trace = curves.get(row.id)}
        <tr class="trace-row" class:selected={open} data-phase={row.phase}>
          <td>
            <button type="button" class="flex items-center gap-1" aria-expanded={open} aria-label={t.traceLedgerHint + ' #' + row.id}
              onclick={() => (expanded = open ? undefined : row.id)}>
              <ChevronDown size={14} strokeWidth={1.5} class={open ? '' : '-rotate-90'} />#{row.id}
            </button>
            <span class="compact phase">{phaseLabel(t, row.phase)}</span>
          </td>
          <td class="status phase">{phaseLabel(t, row.phase)}</td>
          <td class="extra">{grouped(row.prompt_tokens)} / {grouped(row.generated_tokens)}</td>
          <td class="extra">{percent(ratio(row.cached_tokens, row.prompt_tokens))}</td>
          <td class="prefill">{speed(row.prefill_tok_s, row.prefill_partial)}</td>
          <td><b>{speed(row.decode_tok_s)}</b></td>
          <td class="extra">{duration(row.first_token_ms)}</td>
          <td>{duration(row.elapsed_ms)}</td>
        </tr>
        {#if open}
          <tr class="details">
            <td colspan="8">
              <dl>
                <div><dt>{t.promptGen}</dt><dd>{grouped(row.prompt_tokens)} / {grouped(row.generated_tokens)}</dd></div>
                <div><dt>{t.cached}</dt><dd>{grouped(row.cached_tokens)}</dd></div>
                {#if row.prefix_common_tokens != null}
                  <div><dt>{t.prefixCommon}</dt><dd>{grouped(row.prefix_common_tokens)}</dd></div>
                {/if}
                {#if row.prefix_restore_gap_tokens != null}
                  <div><dt>{t.prefixRestoreGap}</dt><dd>{grouped(row.prefix_restore_gap_tokens)}</dd></div>
                {/if}
                <div><dt>{t.queueTime}</dt><dd>{duration(row.queue_ms)}</dd></div>
                <div><dt>{t.prepareTime}</dt><dd>{duration(row.prepare_ms)}</dd></div>
                <div><dt>{t.prefillTime}</dt><dd>{duration(row.prefill_ms)}</dd></div>
                <div><dt>{t.firstToken}</dt><dd>{duration(row.first_token_ms)}</dd></div>
                <div><dt>{t.decodeTime}</dt><dd>{duration(row.decode_ms)}</dd></div>
                {#if row.reasoning}
                  <div><dt>{t.reasoningEffort}</dt><dd>
                    {#if row.reasoning.requested_effort !== row.reasoning.effective_effort}
                      {effortLabel(t, row.reasoning.requested_effort)} →
                    {/if}
                    {effortLabel(t, row.reasoning.effective_effort)}
                  </dd></div>
                  {#if row.reasoning.budget_tokens > 0}
                    <div><dt>{t.reasoningBudget}</dt><dd>{grouped(row.reasoning.budget_tokens)}</dd></div>
                  {/if}
                {/if}
                {#if row.reasoning_tokens != null}
                  <div><dt>{t.reasoningTokens}</dt><dd>{grouped(row.reasoning_tokens)}</dd></div>
                {/if}
                {#if netRate !== undefined}
                  <div title={t.nonReasoningHint}><dt>{t.nonReasoningRate}</dt><dd>{speed(netRate)} tok/s</dd></div>
                {/if}
                {#if row.cuda_graph !== undefined}
                  <div><dt>{t.graph}</dt><dd>{row.cuda_graph_partial_fallback ? t.partialGraph : row.cuda_graph ? t.on : t.off}</dd></div>
                {/if}
                {#if row.cuda_graph_eager_fallback_steps}
                  <div><dt>{t.fallbackSteps}</dt><dd>{grouped(row.cuda_graph_eager_fallback_steps)}</dd></div>
                {/if}
                {#if row.speculative_active !== undefined}
                  <div><dt>{t.speculative}</dt><dd>{row.speculative_active ? row.speculative_mode?.toUpperCase() || t.on : t.off}</dd></div>
                {/if}
                {#if accepted !== undefined}
                  <div><dt>{t.specAccepted}</dt><dd>{grouped(row.spec_accepted)} / {grouped(row.spec_proposed)} ({percent(accepted)})</dd></div>
                {/if}
                {#if routeHit !== undefined}<div><dt>{t.routeHit}</dt><dd>{percent(routeHit)}</dd></div>{/if}
                {#if row.gpu_resident_experts != null}
                  <div><dt>{t.gpuResidentExperts}</dt><dd>{grouped(row.gpu_resident_experts)}</dd></div>
                {/if}
              </dl>
              {#if trace && (trace.prefill.length > 1 || trace.decode.length > 1)}
                <div class="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
                  {#each ['prefill', 'decode'] as channel}
                    {@const isPrefill = channel === 'prefill'}
                    {@const label = isPrefill ? t.kpiPrefill : t.kpiDecode}
                    <div class="min-w-0" style:--trace-color={isPrefill ? 'var(--signal-blue)' : 'var(--accent)'}>
                      <span>{label} (tok/s)</span>
                      <Oscilloscope points={isPrefill ? trace.prefill : trace.decode} {label} empty={t.noSamples} />
                    </div>
                  {/each}
                </div>
              {/if}
              <button type="button" class="btn-instrument px-2 py-1 mt-4 rounded-md" onclick={() => copy(requestReport(row))}>
                {t.copy} JSON
              </button>
            </td>
          </tr>
        {/if}
      {:else}
        <tr>
          <td colspan="8">
            <div class="flex flex-col items-center gap-3 py-6">
              <span>{t.noRequests}</span>
            </div>
          </td>
        </tr>
      {/each}
    </tbody>
  </table>
</div>

<style>
  .report, .ledger { color: var(--ink-secondary); }
  .ledger { max-height: min(66vh, 620px); overflow: auto; scrollbar-width: thin; }
  table { width: 100%; white-space: nowrap; text-align: right; }
  thead { position: sticky; top: 0; z-index: 1; background: var(--bg-well); }
  th, td { padding: 12px 8px; }
  th:first-child, td:first-child { padding-left: 24px; text-align: left; }
  th:last-child, td:last-child { padding-right: 24px; }
  th { font-size: 11px; font-weight: 550; padding-block: 8px; }
  th span { font-weight: 400; }
  tbody tr:not(:last-child) { border-bottom: 1px solid var(--border-hairline); }
  b, .trace-row, dd { font-family: var(--font-mono); }
  b, dd, .trace-row button { color: var(--ink-primary); font-weight: 550; }
  .trace-row { position: relative; }
  .trace-row button::after { position: absolute; content: ''; inset: 0; }
  .trace-row td:nth-child(6) b { color:var(--accent); }
  .prefill { color: var(--signal-blue); }
  .phase { font-family: var(--font-sans); }
  tr[data-phase="completed"] .phase { color: var(--signal-green); }
  tr[data-phase="failed"] .phase { color: var(--danger); }
  .compact { display: none; }
  .details td { white-space: normal; padding-block: 16px; }
  dl { display: grid; grid-template-columns: repeat(auto-fit, minmax(138px, 1fr)); gap: 16px; }
  dd { margin-top: 4px; overflow-wrap: anywhere; }
  @media (max-width: 840px) {
    .extra { display: none; }
    th:first-child, td:first-child { padding-left: 16px; }
    th:last-child, td:last-child { padding-right: 16px; }
  }
  @media (max-width: 560px) {
    .status { display: none; }
    .compact, th span { display: block; font-size: 10px; }
    th, td { padding: 8px 4px; }
    .trace-row { font-size: 11px; }
    dl { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
</style>
