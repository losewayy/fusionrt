<script lang="ts">
  import { Gauge } from '@lucide/svelte'
  import { Button } from '$lib/components/ui/button/index.js'
  import { Spinner } from '$lib/components/ui/spinner/index.js'
  import type { Copy } from './i18n'
  import PlacementSummary from './PlacementSummary.svelte'
  import { errorText, launcher, type LaunchConfig, type Placement, type Runtime } from './runtime'

  let { t, modelId, config, profile, runtime, disabled }: {
    t: Copy; modelId: string; config: LaunchConfig; profile: string; runtime: Runtime; disabled: boolean
  } = $props()

  const requestKey = $derived(JSON.stringify([modelId, config, profile, runtime.revision]))
  let result = $state<{ key: string; report?: Placement; error?: string }>()
  let inFlight: { key: string; controller: AbortController } | undefined
  const current = $derived(result?.key === requestKey ? result : undefined)
  const pending = $derived(current !== undefined && !current.report && !current.error)

  $effect(() => {
    const key = requestKey
    return () => {
      if (inFlight?.key === key) inFlight.controller.abort()
    }
  })

  async function estimate() {
    const key = requestKey
    const controller = new AbortController()
    inFlight = { key, controller }
    result = { key }
    try {
      const report = await launcher.preflight(modelId, config, controller.signal)
      if (!controller.signal.aborted) result = { key, report }
    } catch (error) {
      if (!controller.signal.aborted) result = { key, error: errorText(error) || t.estimateMemoryFailed }
    } finally {
      if (inFlight?.controller === controller) inFlight = undefined
    }
  }
</script>

<div class="placement-check">
  <Button type="button" variant="outline" size="sm" onclick={estimate} disabled={disabled || pending}>
    {#if pending}<Spinner />{:else}<Gauge size={14} />{/if}{pending ? t.estimatingMemory : t.estimateMemory}
  </Button>
  {#if current?.report}
    <div class="placement-preview" role="status">
      <PlacementSummary {t} placement={current.report} estimated />
      {#if runtime.phase === 'ready'}<p class="field-note">{t.estimateMemoryScope}</p>{/if}
    </div>
  {:else if current?.error}
    <div class="pending-note" role="alert">
      <p>{t.estimateMemoryFailed}</p><p>{current.error}</p>
      {#if runtime.phase === 'ready'}<p>{t.estimateMemoryScope}</p>{/if}
    </div>
  {/if}
</div>
