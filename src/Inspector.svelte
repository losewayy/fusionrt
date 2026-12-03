<script lang="ts">
  import { Copy as CopyIcon, FolderOpen, RotateCcw, Terminal, Wrench } from '@lucide/svelte'
  import { Tabs } from 'bits-ui'
  import { Button } from '$lib/components/ui/button/index.js'
  import { reasoningLabel, type Copy } from './i18n'
  import type { TurnUsage } from './history'
  import { formatTime, streamRate } from './metrics'
  import PlacementCheck from './PlacementCheck.svelte'
  import PlacementSummary from './PlacementSummary.svelte'
  import { forBackend, kvTypes, percentLabel, reasoningModes, setReasoning, sizeLabel, type DiagnoseFinding, type DiagnoseReport, type Health, type LaunchConfig, type Model, type Runtime, type Sampling } from './runtime'

  let {
    t, model, config = $bindable(), sampling = $bindable(), tab = $bindable(), runtime, health, usage, profile,
    busy, active, pending, action, start, command, restore, diagnostics, logs, refreshLogs, toolResult, toolBusy, runTool,
  }: {
    t: Copy; model?: Model; config: LaunchConfig; sampling: Sampling; tab: string; runtime: Runtime; health?: Health
    usage?: TurnUsage; profile: string; busy: boolean; active: boolean; pending: boolean; action: string
    start: () => void; command: () => void; restore: () => void; diagnostics: () => void
    logs: string[]; refreshLogs: () => void; toolResult: string; toolBusy: boolean; runTool: () => void
  } = $props()

  const tabs = ['model', 'sampling', 'status']
  const modes = ['auto', 'on', 'off'] as const
  const contextPresets = [8, 32, 64, 128, 256]
  const phase = $derived(runtime.phase === 'ready' ? t.ready : runtime.phase === 'loading' ? t.loading : runtime.phase === 'error' ? t.failed : t.idle)
  const displayKV = (value?: string) => value && value !== 'auto' ? value.toUpperCase() : '—'
  const rate = $derived(usage ? streamRate(usage) : undefined)
  const overridden = $derived(sampling.temperature !== undefined || sampling.topP !== undefined ||
    (sampling.reasoning !== undefined && sampling.reasoning !== 'auto'))

  let diagnoseReport = $state<DiagnoseReport>()
  let diagnoseError = $state('')
  let diagnoseText = $state('')
  let diagnoseFile = $state<HTMLInputElement>()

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

<aside class="inspector" id="inspector-sidebar" aria-label={t.modelSettings + ' / ' + t.status}>
  <Tabs.Root bind:value={tab}>
    <Tabs.List class="inspector-tabs" aria-label={t.settings} style={'--active-tab: ' + tabs.indexOf(tab)}>
      <Tabs.Trigger value="model">{t.modelSettings}</Tabs.Trigger>
      <Tabs.Trigger value="sampling">{t.sampling}</Tabs.Trigger>
      <Tabs.Trigger value="status" onclick={refreshLogs}>{t.status}</Tabs.Trigger>
    </Tabs.List>
    <div class="inspector-scroll">
      <Tabs.Content value="model" class="side-content">
        {#if model}
          <div class="side-title"><h2 title={model.name}>{model.name}</h2><p>{model.format.toUpperCase()} · {sizeLabel(model.size)}</p></div>
          <div class="form-stack">
            <label>{t.backend}
              <select aria-label={t.backend} value={config.backend} onchange={(event) => (config = forBackend(config, event.currentTarget.value === 'vulkan' ? 'vulkan' : 'cuda'))}>
                <option value="cuda">CUDA</option><option value="vulkan">Vulkan</option>
              </select>
            </label>
            <div class="context-field">
              <label>{t.context}<input type="number" min="128" max="1048576" step="1" bind:value={config.context} /></label>
              <div class="context-presets" role="group" aria-label={t.contextPresets}>
                {#each contextPresets as size (size)}
                  {@const tokens = size * 1024}
                  <Button type="button" variant="outline" size="xs" aria-pressed={config.context === tokens}
                    title={tokens.toLocaleString() + ' tokens'} onclick={() => (config.context = tokens)}>{size}K</Button>
                {/each}
              </div>
            </div>
            <label>{t.kv}
              <select aria-label={t.kv} bind:value={config.kv}>{#each kvTypes as kv}<option value={kv}>{kv === 'auto' ? t.auto : kv.toUpperCase()}</option>{/each}</select>
            </label>
            {#if active}<p class="field-note">{t.actualKv} · {displayKV(health?.kv_dtype)}</p>{/if}
          </div>
          {#if model.format === 'gguf' && config.backend === 'cuda'}
            <PlacementCheck {t} modelId={model.id} {config} {profile} {runtime} disabled={busy} />
          {/if}
          <details class="fold">
            <summary>{t.advanced}</summary>
            <div class="form-stack">
              <label>{t.slots}<input type="number" min="1" max="32" step="1" bind:value={config.slots} /></label>
              <label>{t.mtp}<select aria-label={t.mtp} bind:value={config.mtp}>{#each modes as mode}<option value={mode}>{t[mode]}</option>{/each}</select></label>
              {#if config.backend === 'cuda'}
                <label>{t.fit}<select aria-label={t.fit} bind:value={config.fit}>{#each modes as mode}<option value={mode}>{t[mode]}</option>{/each}</select></label>
                <label>{t.graph}<select aria-label={t.graph} bind:value={config.graph}>{#each modes as mode}<option value={mode}>{t[mode]}</option>{/each}</select></label>
                <label>{t.kvVram}<input type="number" min="0" step="1" bind:value={config.kvVram} /></label>
                <label>{t.hostKV}<input type="number" min="0" step="1" bind:value={config.hostKV} /></label>
              {:else}
                <label>{t.vulkanDevice}<input type="number" min="0" step="1" bind:value={config.vulkanDevice} /></label>
              {/if}
            </div>
          </details>
          {#if pending}<p class="pending-note" role="status">{t.pending}</p>{/if}
          <div class="side-actions">
            {#if !active || pending}<Button onclick={start} disabled={busy}>{action}</Button>{/if}
            <Button variant="ghost" onclick={command}><CopyIcon size={15} />{t.copyCommand}</Button>
          </div>
        {:else}
          <p class="side-empty">{t.noModels}</p>
        {/if}
      </Tabs.Content>
      <Tabs.Content value="sampling" class="side-content">
        <div class="side-title"><h2>{t.sampling}</h2><p>{t.nextMessage}</p></div>
        <div class="form-stack">
          <label>{t.temperature}<input type="number" min="0" max="2" step="0.05" placeholder={t.engineDefault} bind:value={sampling.temperature} /></label>
          <label>{t.topP}<input type="number" min="0" max="1" step="0.05" placeholder={t.engineDefault} bind:value={sampling.topP} /></label>
          <label>{t.reasoningEffort}
            <select id="sampling-reasoning" aria-label={t.reasoningEffort} value={sampling.reasoning ?? 'auto'}
              onchange={(event) => setReasoning(sampling, event.currentTarget.value)}>
              {#each reasoningModes as mode}<option value={mode}>{reasoningLabel(t, mode)}</option>{/each}
            </select>
          </label>
        </div>
        {#if overridden}
          <div class="side-actions"><Button variant="ghost" size="sm" onclick={() => (sampling = {})}><RotateCcw size={14} />{t.resetSampling}</Button></div>
        {/if}
      </Tabs.Content>
      <Tabs.Content value="status" class="side-content">
        <div class="side-title"><h2>{phase}</h2>{#if runtime.model}<p title={runtime.model.name}>{runtime.model.name}</p>{/if}</div>
        {#if runtime.config}
          <Button variant="outline" size="sm" onclick={diagnostics}><CopyIcon size={14} />{t.copyDiagnostics}</Button>
        {/if}
        {#if runtime.error || runtime.warning}<p class="pending-note">{runtime.error || runtime.warning}</p>{/if}
        {#if runtime.phase === 'error' && runtime.canRestore}
          <Button variant="outline" size="sm" class="restore-button" onclick={restore} disabled={busy}><RotateCcw size={14} />{t.restore}</Button>
        {/if}
        {#if health && runtime.phase === 'ready'}
          <dl class="metric-list">
            {#if health.engine_version}<div><dt>{t.engineVersion}</dt><dd>{health.engine_version}</dd></div>{/if}
            <div><dt>{t.device}</dt><dd>{health.device ?? '—'}</dd></div>
            <div><dt>{t.architecture}</dt><dd>{health.arch ?? '—'}</dd></div>
            <div><dt>{t.contextActual}</dt><dd>{health.max_seq?.toLocaleString() ?? '—'}</dd></div>
            <div><dt>{t.activeBudget}</dt><dd>{health.max_active_tokens?.toLocaleString() ?? '—'}</dd></div>
            <div><dt>{t.kv}</dt><dd>{displayKV(health.kv_dtype)}</dd></div>
            {#if health.backend === 'cuda'}
              <div><dt>{t.kvMemory}</dt><dd>{sizeLabel(health.kv_bytes)}</dd></div>
              <div><dt>{t.reservedKV}</dt><dd>{sizeLabel(health.kv_reserved_bytes)}</dd></div>
              <div><dt>{t.hostMemory}</dt><dd>{sizeLabel(health.host_kv_bytes)}</dd></div>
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
          <h3>{t.lastTurn}</h3>
          <dl class="metric-list">
            <div><dt>{t.firstToken}</dt><dd>{formatTime(usage.firstTokenMs)}</dd></div>
            <div><dt>{t.inputTokens}</dt><dd>{usage.inputTokens ?? '—'}</dd></div>
            <div><dt>{t.cached}</dt><dd>{usage.cachedTokens ?? '—'}</dd></div>
            <div><dt>{t.completion}</dt><dd>{usage.completionTokens ?? '—'}</dd></div>
            <div title={t.rateHint}><dt>{t.rate}</dt><dd>{rate === undefined ? '—' : rate.toFixed(1) + ' tok/s'}</dd></div>
            <div><dt>{t.elapsed}</dt><dd>{formatTime(usage.elapsedMs)}</dd></div>
          </dl>
        {/if}
        <details class="fold" ontoggle={(event) => { if (event.currentTarget.open) refreshLogs() }}>
          <summary>{t.runtimeLogs}</summary>
          <Button variant="ghost" size="sm" onclick={refreshLogs}><Terminal size={14} />{t.loadLogs}</Button>
          <pre class="runtime-log">{logs.length ? logs.join('\n') : t.noLogs}</pre>
        </details>
        <details class="fold">
          <summary>{t.toolTest}</summary>
          <p class="field-note">{t.toolHelp}</p>
          <Button variant="outline" size="sm" onclick={runTool} disabled={busy || toolBusy || runtime.phase !== 'ready'}>
            <Wrench size={14} />{toolBusy ? t.toolRunning : t.toolTest}
          </Button>
          {#if toolResult}<p class="pending-note" role="status">{toolResult}</p>{/if}
        </details>
        <details class="fold">
          <summary>{t.bottleneckDiagnosis}</summary>
          <p class="field-note">{t.diagnoseHelp}</p>
          <div class="diagnose-actions">
            <input type="file" accept=".json,application/json" hidden bind:this={diagnoseFile} onchange={loadDiagnose} />
            <Button variant="outline" size="sm" onclick={() => diagnoseFile?.click()}><FolderOpen size={14} />{t.loadDiagnoseFile}</Button>
          </div>
          <label class="diagnose-paste">{t.pasteDiagnose}
            <textarea rows="3" bind:value={diagnoseText} placeholder={'{\n  "schema_version": "kernprobe.diagnose.v1",\n  "findings": []\n}'}></textarea>
          </label>
          <Button variant="ghost" size="sm" onclick={() => readDiagnose(diagnoseText)} disabled={!diagnoseText.trim()}>{t.inspectDiagnose}</Button>
          {#if diagnoseError}<p class="pending-note" role="alert">{diagnoseError}</p>{/if}
          {#if diagnoseReport}
            <dl class="metric-list">
              <div><dt>{t.diagnoseBottleneck}</dt><dd>{diagnoseReport.primary_bottleneck}</dd></div>
              {#if diagnoseReport.traced_wall_ms !== undefined}
                <div><dt>{t.diagnoseTracedWall}</dt><dd>{diagnoseReport.traced_wall_ms.toFixed(1)} ms</dd></div>
              {/if}
            </dl>
            {#if diagnoseReport.findings.length}
              <ul class="diagnose-findings">
                {#each diagnoseReport.findings as finding, index (index)}
                  <li class="diagnose-finding">
                    <div class="diagnose-head">
                      <span class="severity-badge" data-severity={finding.severity}>{severityLabel(finding.severity)}</span>
                      <span class="diagnose-title">{finding.title}</span>
                    </div>
                    <p class="diagnose-evidence">{finding.evidence}</p>
                    <p class="diagnose-recommendation"><strong>{t.diagnoseRecommendation}</strong> {finding.recommendation}</p>
                  </li>
                {/each}
              </ul>
            {:else}
              <p class="field-note">{t.diagnoseEmpty}</p>
            {/if}
          {/if}
        </details>
      </Tabs.Content>
    </div>
  </Tabs.Root>
</aside>
