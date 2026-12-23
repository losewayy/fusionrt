<script lang="ts">
  import { Copy as CopyIcon, FolderOpen, RotateCcw, Wrench, X } from '@lucide/svelte'
  import PlacementCheck from './PlacementCheck.svelte'
  import MemoryMetrics from './MemoryMetrics.svelte'
  import PlacementSummary from './PlacementSummary.svelte'
  import { reasoningLabel, type Copy } from './i18n'
  import type { TurnUsage } from './history'
  import { formatTime, streamRate } from './metrics'
  import {
    forBackend, kvTypesForBackend, percentLabel, reasoningChoice, reasoningChoices, setReasoning, sizeLabel,
    type DiagnoseFinding, type DiagnoseReport, type Health, type LaunchConfig, type Model, type Runtime, type Sampling,
  } from './runtime'

  let {
    t, open = $bindable(), model, config = $bindable(), sampling = $bindable(), runtime, health, usage, profile,
    busy, active, pending, action, start, command, restore, diagnostics, toolResult, toolBusy, runTool,
  }: {
    t: Copy
    open: boolean
    model?: Model
    config: LaunchConfig
    sampling: Sampling
    runtime: Runtime
    health?: Health
    usage?: TurnUsage
    profile: string
    busy: boolean
    active: boolean
    pending: boolean
    action: string
    start: () => void
    command: () => void
    restore: () => void
    diagnostics: () => void
    toolResult: string
    toolBusy: boolean
    runTool: () => void
  } = $props()

  const modes = ['auto', 'on', 'off'] as const
  const contextPresets = [8, 32, 64, 128, 256]
  let tab = $state<'model' | 'status'>('model')
  let diagnoseReport = $state<DiagnoseReport>()
  let diagnoseError = $state('')
  let diagnoseText = $state('')
  let diagnoseFile = $state<HTMLInputElement>()

  const phase = $derived(runtime.phase === 'ready' ? t.ready : runtime.phase === 'loading' ? t.loading : runtime.phase === 'error' ? t.failed : t.idle)
  const displayKV = (value?: string) => value && value !== 'auto' ? value.toUpperCase() : '--'
  const rate = $derived(usage ? streamRate(usage) : undefined)
  const choices = $derived(reasoningChoices(active ? health : undefined))
  const reasoning = $derived(reasoningChoice(sampling, active ? health : undefined))
  const overridden = $derived(sampling.temperature !== undefined || sampling.topP !== undefined ||
    reasoning !== 'auto')

  const severityLabel = (severity: DiagnoseFinding['severity']) =>
    severity === 'critical' ? t.severityCritical : severity === 'warning' ? t.severityWarning : t.severityInfo

  function readDiagnose(text: string) {
    try {
      const data = JSON.parse(text) as Partial<DiagnoseReport>
      if (data.schema_version !== 'kernprobe.diagnose.v1' || !Array.isArray(data.findings)) {
        diagnoseReport = undefined
        diagnoseError = t.diagnoseInvalid
        return
      }
      diagnoseReport = data as DiagnoseReport
      diagnoseError = ''
    } catch {
      diagnoseReport = undefined
      diagnoseError = t.diagnoseInvalidJson
    }
  }

  async function loadDiagnose(event: Event) {
    const input = event.currentTarget as HTMLInputElement
    const file = input.files?.[0]
    input.value = ''
    if (!file) return
    try {
      readDiagnose(await file.text())
    } catch {
      diagnoseReport = undefined
      diagnoseError = t.diagnoseInvalidJson
    }
  }
</script>

<svelte:window onkeydown={(event) => { if (open && event.key === 'Escape') open = false }} />

{#if open}
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions (The backdrop only dismisses the panel.) -->
  <div class="drawer-backdrop" onclick={() => (open = false)}></div>
  <aside class="drawer" aria-label={t.enginePanel}>
    <div class="px-4 py-3 hairline-b flex items-center justify-between gap-2">
      <div>
        <div class="micro-label">{t.enginePanel}</div>
        <h2 class="text-sm font-semibold mt-0.5">{model?.name ?? t.notSelected}</h2>
      </div>
      <button type="button" class="btn-instrument w-7 h-7 rounded-md flex items-center justify-center" aria-label={t.closePanel} onclick={() => (open = false)}>
        <X size={14} />
      </button>
    </div>

    <div class="px-4 py-2.5 hairline-b">
      <div class="seg-control flex items-center" role="tablist" aria-label={t.enginePanel}>
        <button type="button" role="tab" aria-selected={tab === 'model'} class="seg-btn flex-1 px-3 py-1 text-xs font-medium" class:active={tab === 'model'}
          onclick={() => (tab = 'model')}>{t.launchConfig}</button>
        <button type="button" role="tab" aria-selected={tab === 'status'} class="seg-btn flex-1 px-3 py-1 text-xs font-medium" class:active={tab === 'status'}
          onclick={() => (tab = 'status')}>{t.engineStatus}</button>
      </div>
    </div>

    <div class="panel-scroll p-4">
      {#if tab === 'model'}
        {#if model}
          <div class="mb-3">
            <div class="micro-label">{t.modelSettings}</div>
            <p class="font-mono-num text-[11px] mt-1" style="color: var(--ink-secondary);">{model.format.toUpperCase()} · {sizeLabel(model.size)}</p>
          </div>
          <div class="form-stack">
            <label>{t.backend}
              <select class="field-control" aria-label={t.backend} value={config.backend}
                onchange={(event) => (config = forBackend(config, event.currentTarget.value === 'vulkan' ? 'vulkan' : 'cuda'))}>
                <option value="cuda">CUDA</option><option value="vulkan">Vulkan</option>
              </select>
            </label>
            <div class="grid gap-1.5">
              <label>{t.context}<input class="field-control" type="number" min="128" max="1048576" step="1" bind:value={config.context} /></label>
              <div class="grid grid-cols-5 gap-1" role="group" aria-label={t.contextPresets}>
                {#each contextPresets as size (size)}
                  {@const tokens = size * 1024}
                  <button type="button" class="btn-instrument py-1 rounded text-[11px] font-mono-num" aria-pressed={config.context === tokens}
                    title={tokens.toLocaleString() + ' tokens'} onclick={() => (config.context = tokens)}>{size}K</button>
                {/each}
              </div>
            </div>
            <label>{t.kv}
              <select class="field-control" aria-label={t.kv} bind:value={config.kv}>
                {#each kvTypesForBackend(config.backend) as kv}<option value={kv}>{kv === 'auto' ? t.auto : kv.toUpperCase()}</option>{/each}
              </select>
            </label>
            {#if config.backend === 'cuda'}
              <label>{t.dflash2}
                <input class="field-control" type="text" placeholder={t.absolutePath} spellcheck="false"
                  disabled={!config.dflash2 && (config.slots !== 1 || config.mtp === 'on')}
                  bind:value={config.dflash2} />
              </label>
              <p class="text-[11px]" style="color: var(--ink-muted);">{t.draftHint}</p>
            {/if}
            {#if active}<p class="text-[11px]" style="color: var(--ink-muted);">{t.actualKv} · {displayKV(health?.kv_dtype)}</p>{/if}
          </div>

          {#if model.format === 'gguf' && config.backend === 'cuda'}
            <div class="mt-3">
              <PlacementCheck {t} modelId={model.id} {config} {profile} {runtime} disabled={busy} />
            </div>
          {/if}

          <details class="fold">
            <summary>{t.advanced}</summary>
            <div class="form-stack">
              <label>{t.slots}<input class="field-control" type="number" min="1" max="256" step="1" disabled={!!config.dflash2} bind:value={config.slots} /></label>
              <label>{t.mtp}
                <select class="field-control" aria-label={t.mtp} disabled={!!config.dflash2} bind:value={config.mtp}>{#each modes as mode}<option value={mode}>{t[mode]}</option>{/each}</select>
              </label>
              {#if config.backend === 'cuda'}
                <label>{t.heatFile}
                  <input class="field-control" type="text" placeholder={t.absolutePath} spellcheck="false" bind:value={config.moeFprof} />
                </label>
                <label>{t.fit}
                  <select class="field-control" aria-label={t.fit} bind:value={config.fit}>{#each modes as mode}<option value={mode}>{t[mode]}</option>{/each}</select>
                </label>
                <label>{t.graph}
                  <select class="field-control" aria-label={t.graph} bind:value={config.graph}>{#each modes as mode}<option value={mode}>{t[mode]}</option>{/each}</select>
                </label>
                <label>{t.kvVram}<input class="field-control" type="number" min="0" step="1" bind:value={config.kvVram} /></label>
                <label>{t.hostKV}<input class="field-control" type="number" min="0" step="1" bind:value={config.hostKV} /></label>
              {:else}
                <label>{t.vulkanDevice}<input class="field-control" type="number" min="0" step="1" bind:value={config.vulkanDevice} /></label>
              {/if}
            </div>
          </details>

          <details class="fold">
            <summary>{t.sampling}</summary>
            <div class="form-stack">
              <label>{t.temperature}<input class="field-control" type="number" min="0" max="2" step="0.05" placeholder={t.engineDefault} bind:value={sampling.temperature} /></label>
              <label>{t.topP}<input class="field-control" type="number" min="0" max="1" step="0.05" placeholder={t.engineDefault} bind:value={sampling.topP} /></label>
              {#if choices.length}
                <label>{t.reasoningEffort}
                  <select class="field-control" aria-label={t.reasoningEffort} value={reasoning}
                    onchange={(event) => setReasoning(sampling, event.currentTarget.value)}>
                    {#each choices as mode}<option value={mode}>{reasoningLabel(t, mode)}</option>{/each}
                  </select>
                </label>
              {/if}
            </div>
            {#if overridden}
              <button type="button" class="btn-instrument mt-2 px-2.5 py-1 rounded text-xs flex items-center gap-1.5" onclick={() => (sampling = {})}>
                <RotateCcw size={13} />{t.resetSampling}
              </button>
            {/if}
          </details>

          {#if pending}<p class="mt-3 text-[11px]" role="status" style="color: var(--signal-amber);">{t.pending}</p>{/if}

          <div class="mt-3 flex flex-wrap gap-2">
            {#if !active || pending}
              <button type="button" class="btn-accent px-3 py-1.5 rounded-md text-xs font-medium" onclick={start} disabled={busy}>{action}</button>
            {/if}
            <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={command}>
              <CopyIcon size={13} />{t.copyCommand}
            </button>
          </div>
        {:else}
          <p class="text-xs" style="color: var(--ink-secondary);">{t.noModels}</p>
        {/if}
      {:else}
        <div class="mb-3">
          <div class="micro-label">{t.status}</div>
          <h3 class="text-sm font-semibold mt-0.5">{phase}</h3>
          {#if runtime.model}<p class="font-mono-num text-[11px] mt-0.5 truncate" style="color: var(--ink-secondary);">{runtime.model.name}</p>{/if}
        </div>

        {#if runtime.config}
          <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={diagnostics}>
            <CopyIcon size={13} />{t.copyDiagnostics}
          </button>
        {/if}
        {#if runtime.error || runtime.warning}
          <p class="mt-2 text-[11px] whitespace-pre-wrap break-words" style="color: var(--signal-amber);">{runtime.error || runtime.warning}</p>
        {/if}
        {#if runtime.phase === 'error' && runtime.canRestore}
          <button type="button" class="btn-instrument mt-2 px-2.5 py-1.5 rounded-md text-xs flex items-center gap-1.5" onclick={restore} disabled={busy}>
            <RotateCcw size={13} />{t.restore}
          </button>
        {/if}

        {#if health && runtime.phase === 'ready'}
          <dl class="metric-list">
            {#if health.engine_version}<div><dt>{t.engineVersion}</dt><dd>{health.engine_version}</dd></div>{/if}
            <div><dt>{t.device}</dt><dd>{health.device ?? '--'}</dd></div>
            <div><dt>{t.architecture}</dt><dd>{health.arch ?? '--'}</dd></div>
            <div><dt>{t.contextActual}</dt><dd>{health.max_seq?.toLocaleString() ?? '--'}</dd></div>
            <div><dt>{t.activeBudget}</dt><dd>{health.max_active_tokens?.toLocaleString() ?? '--'}</dd></div>
            <div><dt>{t.kv}</dt><dd>{displayKV(health.kv_dtype)}</dd></div>
            {#if health.backend === 'cuda'}
              <MemoryMetrics {t} {health} />
            {/if}
            {#if health.host_kv_budget_bytes !== undefined && health.placement?.host_kv_budget_bytes === undefined}
              <div><dt>{t.hostKvBudget}</dt><dd>{sizeLabel(health.host_kv_budget_bytes)}</dd></div>
            {/if}
            {#if health.host_checkpoint_budget_bytes !== undefined && health.placement?.host_checkpoint_budget_bytes === undefined}
              <div><dt>{t.hostCheckpointBudget}</dt><dd>{sizeLabel(health.host_checkpoint_budget_bytes)}</dd></div>
            {/if}
            {#if health.gdn_state_dtype}
              <div><dt>{t.gdnStateDtype}</dt><dd>{health.gdn_state_dtype.toUpperCase()}</dd></div>
            {/if}
            <div><dt>{t.vision}</dt><dd>{health.vision ? t.yes : t.no}</dd></div>
            <div><dt>{t.speculative}</dt><dd>{health.speculative_mode && health.speculative_mode !== 'none' ? health.speculative_mode.toUpperCase() : t.off}</dd></div>
            {#if health.speculative_mode && health.speculative_mode !== 'none'}
              {#if health.spec_accept_rate !== undefined}
                <div><dt>{t.specAcceptRate}</dt><dd>{percentLabel(health.spec_accept_rate)}</dd></div>
              {/if}
              {#if health.mtp_graph_draft !== undefined || health.mtp_graph_verify !== undefined}
                <div><dt>{t.mtpGraphHits}</dt><dd>draft {health.mtp_graph_draft ?? 0} · verify {health.mtp_graph_verify ?? 0}</dd></div>
              {/if}
            {/if}
          </dl>
          {#if health.placement}<PlacementSummary {t} placement={health.placement} />{/if}
        {/if}

        {#if usage}
          <h3 class="mt-4 mb-1 text-xs font-semibold">{t.lastTurn}</h3>
          <dl class="metric-list">
            <div><dt>{t.firstToken}</dt><dd>{formatTime(usage.firstTokenMs)}</dd></div>
            <div><dt>{t.inputTokens}</dt><dd>{usage.inputTokens ?? '--'}</dd></div>
            <div><dt>{t.cached}</dt><dd>{usage.cachedTokens ?? '--'}</dd></div>
            <div><dt>{t.completion}</dt><dd>{usage.completionTokens ?? '--'}</dd></div>
            <div title={t.rateHint}><dt>{t.rate}</dt><dd>{rate === undefined ? '--' : rate.toFixed(1) + ' tok/s'}</dd></div>
            <div><dt>{t.elapsed}</dt><dd>{formatTime(usage.elapsedMs)}</dd></div>
          </dl>
        {/if}

        <details class="fold">
          <summary>{t.toolTest}</summary>
          <p class="text-[11px] mb-2" style="color: var(--ink-muted);">{t.toolHelp}</p>
          <button type="button" class="btn-instrument px-2.5 py-1 rounded text-xs flex items-center gap-1.5" onclick={runTool}
            disabled={busy || toolBusy || runtime.phase !== 'ready'}>
            <Wrench size={13} />{toolBusy ? t.toolRunning : t.toolTest}
          </button>
          {#if toolResult}<p class="mt-2 text-[11px] whitespace-pre-wrap break-words" role="status" style="color: var(--ink-secondary);">{toolResult}</p>{/if}
        </details>

        <details class="fold">
          <summary>{t.bottleneckDiagnosis}</summary>
          <p class="text-[11px] mb-2" style="color: var(--ink-muted);">{t.diagnoseHelp}</p>
          <input type="file" accept=".json,application/json" hidden bind:this={diagnoseFile} onchange={loadDiagnose} />
          <button type="button" class="btn-instrument px-2.5 py-1 rounded text-xs flex items-center gap-1.5" onclick={() => diagnoseFile?.click()}>
            <FolderOpen size={13} />{t.loadDiagnoseFile}
          </button>
          <label class="grid gap-1.5 my-2 text-[11px]" style="color: var(--ink-secondary);">{t.pasteDiagnose}
            <textarea class="field-control" rows="3" bind:value={diagnoseText} placeholder={'{\n  "schema_version": "kernprobe.diagnose.v1",\n  "findings": []\n}'}></textarea>
          </label>
          <button type="button" class="btn-instrument px-2.5 py-1 rounded text-xs" onclick={() => readDiagnose(diagnoseText)} disabled={!diagnoseText.trim()}>{t.inspectDiagnose}</button>
          {#if diagnoseError}<p class="mt-2 text-[11px]" role="alert" style="color: var(--danger);">{diagnoseError}</p>{/if}
          {#if diagnoseReport}
            <dl class="metric-list">
              <div><dt>{t.diagnoseBottleneck}</dt><dd>{diagnoseReport.primary_bottleneck}</dd></div>
              {#if diagnoseReport.traced_wall_ms !== undefined}
                <div><dt>{t.diagnoseTracedWall}</dt><dd>{diagnoseReport.traced_wall_ms.toFixed(1)} ms</dd></div>
              {/if}
            </dl>
            {#if diagnoseReport.findings.length}
              <ul class="grid gap-2 mt-2 p-0 list-none">
                {#each diagnoseReport.findings as finding, index (index)}
                  <li class="recessed-well rounded-lg p-2.5 text-[11px]">
                    <div class="flex items-center gap-2 mb-1">
                      <span class="severity-badge" data-severity={finding.severity}>{severityLabel(finding.severity)}</span>
                      <span class="font-semibold break-words">{finding.title}</span>
                    </div>
                    <p class="break-words" style="color: var(--ink-secondary);">{finding.evidence}</p>
                    <p class="mt-1 break-words"><strong style="color: var(--ink-muted);">{t.diagnoseRecommendation}</strong> {finding.recommendation}</p>
                  </li>
                {/each}
              </ul>
            {:else}
              <p class="text-[11px]" style="color: var(--ink-muted);">{t.diagnoseEmpty}</p>
            {/if}
          {/if}
        </details>
      {/if}
    </div>
  </aside>
{/if}
