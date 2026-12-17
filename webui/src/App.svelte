<script lang="ts">
  import { applyTheme } from './theme'
  import { onMount } from 'svelte'
  import { Moon, SlidersHorizontal, Settings as Gear, Sun } from '@lucide/svelte'
  import { Dialog } from 'bits-ui'
  import EnginePanel from './EnginePanel.svelte'
  import Playground from './Playground.svelte'
  import Settings from './Settings.svelte'
  import Telemetry from './Telemetry.svelte'
  import LauncherLog from './LauncherLog.svelte'
  import { preparePicture, streamReply, verifyToolCall } from './chat'
  import { diagnosticText } from './diagnostics'
  import { loadHistory, newConversation, saveHistory, type Conversation, type Message, type Picture } from './history'
  import { createLanguage } from './language.svelte'
  import { copy } from './i18n'
  import { effectiveContext, streamRate, summarizeTurns } from './metrics'
  import {
    errorText, formatCommand, launcher, liveHealth, sameConfig, sizeLabel,
    type Library, type LaunchConfig, type Model, type Runtime,
  } from './runtime'
  import { cacheHit, currentRequest, emptyFeed, phaseLabel, speed, subscribeTelemetry } from './telemetry'

  type Theme = 'light' | 'dark'
  type View = 'telemetry' | 'playground' | 'settings'
  type PathKind = 'directory' | 'model' | 'profile'

  const prefsKey = 'fusionrt-appearance-v1'
  function loadAppearance() {
    try { return JSON.parse(localStorage.getItem(prefsKey) || '{}') } catch { return {} }
  }
  const prefs = loadAppearance()
  const saved = loadHistory()
  const themeQuery = matchMedia('(prefers-color-scheme: dark)')

  const language = createLanguage(prefs.locale)
  const locale = $derived(language.locale)
  let theme = $state<Theme>(prefs.theme === 'dark' || prefs.theme === 'light' ? prefs.theme : themeQuery.matches ? 'dark' : 'light')
  let view = $state<View>('telemetry')
  let panel = $state<'requests' | 'engine' | 'logs'>('requests')
  let panelOpen = $state(false)
  let live = $state(true)
  let history = $state(saved.conversations)
  let currentId = $state(saved.currentId)
  let library = $state<Library>()
  let config = $state<LaunchConfig>()
  let runtime = $state<Runtime>({ phase: 'idle', canRestore: false, revision: 0 })
  let connected = $state(false)
  let polling = false
  let changing = $state(false)
  let pickerBusy = $state(false)
  let pendingReply = $state<{ conversationId: string; controller: AbortController; streaming: boolean } | null>(null)
  let requestLink = $state<{ replyId: string; id: number; revision: number; instance: string }>()
  let pictures = $state<Record<string, Picture[]>>({})
  let deleteId = $state<string | null>(null)
  let deleteOpen = $state(false)
  let quitOpen = $state(false)
  let toast = $state<{ id: number; title: string; detail?: string; sticky?: boolean } | null>(null)
  let logs = $state<string[]>([])
  let toolBusy = $state(false)
  let toolResult = $state('')
  let feed = $state.raw(emptyFeed('offline'))
  let toastTimer: ReturnType<typeof setTimeout> | undefined

  const t = $derived(copy[locale])
  const current = $derived(history.find((item) => item.id === currentId) ?? history[0])
  const selected = $derived(library?.models.find((model) => model.id === current.modelId))
  const loaded = $derived(runtime.phase === 'ready' && runtime.model?.id === selected?.id && !!selected)
  const health = $derived(runtime.phase === 'ready' ? runtime.health : undefined)
  const summary = $derived(summarizeTurns(current.messages))
  const latestUsage = $derived(summary.latest?.usage)
  const modelUsage = $derived(summary.latest?.modelId === selected?.id ? latestUsage : undefined)
  const liveContext = $derived(loaded && health ? effectiveContext(health) : undefined)
  const contextLimit = $derived(liveContext ?? modelUsage?.contextLimit ?? (selected ? config?.context : undefined))
  const contextUsed = $derived(modelUsage?.inputTokens !== undefined && modelUsage?.completionTokens !== undefined &&
    (liveContext === undefined || liveContext === modelUsage.contextLimit) ? modelUsage.inputTokens + modelUsage.completionTokens : undefined)
  const cacheRate = $derived(summary.input > 0
    ? (summary.cached / summary.input).toLocaleString(locale, { style: 'percent', maximumFractionDigits: 1 }) : '--')
  const busy = $derived(changing || runtime.phase === 'loading' || !!pendingReply || toolBusy)
  const generatingHere = $derived(pendingReply?.conversationId === current.id && pendingReply.streaming)
  const pendingConfig = $derived(!!(loaded && config && runtime.config && !sameConfig(config, runtime.config)))
  const loadLabel = $derived(loaded ? t.reload : runtime.phase === 'ready' ? t.switchModel : t.start)
  const sendLabel = $derived(loaded ? t.send : runtime.phase === 'ready' ? t.switchSend : t.startSend)
  const activePictures = $derived(pictures[current.id] ?? [])
  const canSend = $derived(connected && !!selected && !busy && !!(current.draft.trim() || activePictures.length))
  const engineRevision = $derived(connected && runtime.phase === 'ready' ? runtime.revision : null)
  const active = $derived(currentRequest(feed.active))
  // Match the Playground response by its server-issued ID, never by the
  // selected dashboard row. Other clients may be generating at the same time.
  const measuredReply = $derived.by(() => {
    const link = requestLink
    if (!link || link.revision !== engineRevision || current.messages.at(-1)?.id !== link.replyId ||
        (link.instance && link.instance !== feed.instance)) return undefined
    return feed.active.find((row) => row.id === link.id) ?? feed.recent.find((row) => row.id === link.id)
  })
  const liveReply = $derived(generatingHere ? measuredReply : undefined)
  const lastTurn = $derived(latestUsage ? {
    decode: measuredReply ? measuredReply.decode_tok_s : streamRate(latestUsage),
    firstTokenMs: measuredReply ? measuredReply.first_token_ms : latestUsage.firstTokenMs,
    completionTokens: measuredReply?.generated_tokens ?? latestUsage.completionTokens, hit: cacheHit(latestUsage),
  } : undefined)
  const statusLabel = $derived.by(() => {
    if (!connected) return t.disconnected
    if (runtime.phase === 'loading') return t.loading
    if (active) return phaseLabel(t, active.phase)
    if (pendingReply?.streaming) return t.streaming
    if (runtime.phase === 'error') return t.failed
    if (runtime.phase === 'ready') return feed.status === 'reconnecting' ? t.reconnecting : t.ready
    return t.idle
  })
  const statusTone = $derived(!connected || runtime.phase === 'idle' || runtime.phase === 'error' ? 'idle'
    : runtime.phase === 'loading' || active || pendingReply?.streaming ? 'busy' : 'live')

  $effect(() => {
    applyTheme(theme)
    document.documentElement.lang = locale
    document.title = 'FusionRT'
    try { localStorage.setItem(prefsKey, JSON.stringify({ locale: language.preference, theme })) } catch { /* optional preferences */ }
  })

  // A health refresh replaces the runtime object. Only an actual engine
  // change should restart the event stream and discard the request curves.
  $effect(() => {
    if (engineRevision === null || !live) {
      feed = emptyFeed(live ? 'offline' : 'paused')
      return
    }
    return subscribeTelemetry((next) => { feed = next })
  })

  onMount(() => {
    void launcher.library().then(applyLibrary).catch(() => notify(t.disconnected))
    void poll()
    const pollTimer = setInterval(() => { if (!document.hidden && live) void poll() }, 1400)
    const logTimer = setInterval(() => { if (!document.hidden && live && connected) void refreshLogs() }, 4000)
    const visible = () => { if (!document.hidden && live) void poll() }
    document.addEventListener('visibilitychange', visible)
    window.addEventListener('pagehide', save)
    return () => {
      clearInterval(pollTimer)
      clearInterval(logTimer)
      document.removeEventListener('visibilitychange', visible)
      window.removeEventListener('pagehide', save)
      pendingReply?.controller.abort()
    }
  })

  function save() {
    const unavailable = !saveHistory({ conversations: history, currentId })
    if (unavailable && !toast?.sticky) notify(t.historyError, undefined, true)
  }

  function notify(title: string, error?: unknown, sticky = false) {
    const id = Date.now()
    toast = { id, title, detail: error === undefined ? undefined : errorText(error), sticky }
    clearTimeout(toastTimer)
    if (!sticky) toastTimer = setTimeout(() => { if (toast?.id === id) toast = null }, 2600)
  }

  function updateRuntime(next: Runtime) {
    if (next.revision < runtime.revision || (next.revision === runtime.revision && runtime.phase !== 'loading' && next.phase === 'loading')) return
    runtime = next
  }

  let pollFailures = 0

  async function poll() {
    if (polling) return
    polling = true
    try {
      const snapshot = await launcher.state(AbortSignal.timeout(5000))
      pollFailures = 0
      if (!connected) runtime = snapshot
      connected = true
      updateRuntime(snapshot)
      if (snapshot.phase === 'ready' && snapshot.revision === runtime.revision) {
        // Live counters change during generation; a transient health timeout
        // should not discard the supervisor's ready state.
        const metrics = await liveHealth().catch(() => undefined)
        if (metrics && runtime.phase === 'ready' && runtime.revision === snapshot.revision) runtime.health = metrics
      }
    } catch {
      if (++pollFailures >= 2) connected = false
    } finally {
      polling = false
    }
  }

  function resetConfig() {
    if (library) config = { ...(library.presets[current.modelId] ?? library.defaults) }
  }

  function applyLibrary(next: Library) {
    library = next
    if (!current.messages.length && !next.models.some((model) => model.id === current.modelId)) {
      const smallest = next.models.reduce<Model | undefined>((best, model) => !best || model.size < best.size ? model : best, undefined)
      current.modelId = smallest?.id ?? ''
    }
    resetConfig()
  }

  function choose(id: string) {
    if (id === current.modelId) return
    current.modelId = id
    resetConfig()
    toast = null
    save()
  }

  function openConversation(item: Conversation) {
    view = 'playground'
    if (currentId !== item.id) {
      currentId = item.id
      resetConfig()
      toast = null
      save()
    }
  }

  function createConversation() {
    if (current.messages.length || current.draft.trim() || activePictures.length || pendingReply?.conversationId === current.id) {
      const item = newConversation(current.modelId)
      history = [item, ...history]
      openConversation(item)
    } else {
      view = 'playground'
    }
  }

  function askDelete(item: Conversation) {
    deleteId = item.id
    deleteOpen = true
  }

  function deleteConversation() {
    if (deleteId === pendingReply?.conversationId) return
    const id = deleteId
    deleteId = null
    deleteOpen = false
    if (!id) return
    delete pictures[id]
    history = history.filter((item) => item.id !== id)
    if (!history.length) history = [newConversation(selected?.id)]
    if (currentId === id) openConversation(history[0])
    else save()
  }

  async function changePath(kind: PathKind, path: string, remove = false) {
    const before = new Set(library?.models.map((model) => model.id))
    try {
      const next = await launcher.path(kind, path, remove)
      applyLibrary(next)
      if (kind === 'model' && !remove) {
        const model = next.models.find((item) => item.path === path) ?? next.models.find((item) => !before.has(item.id))
        if (model) choose(model.id)
      }
      return true
    } catch (error) {
      notify(t.modelLibrary, error, true)
      return false
    }
  }

  async function browse(kind: PathKind) {
    if (pickerBusy) return
    pickerBusy = true
    try {
      const result = await launcher.pick(kind)
      if (result.path) await changePath(kind, result.path)
    } catch (error) {
      view = 'settings'
      notify(t.modelLibrary, error, true)
    } finally {
      pickerBusy = false
    }
  }

  async function scan() {
    try { applyLibrary(await launcher.scan()) } catch (error) { notify(t.modelLibrary, error, true) }
  }

  async function toClipboard(value: string) {
    try {
      await navigator.clipboard.writeText(value)
      notify(t.copied)
    } catch (error) {
      notify(t.copyFailed, error, true)
    }
  }

  async function copyCommand() {
    if (!selected || !config || !library) return
    try { await toClipboard(formatCommand(await launcher.command(selected.id, config), library.platform)) }
    catch (error) { notify(t.copyFailed, error, true) }
  }

  async function awaitReady(started: Runtime, signal?: AbortSignal) {
    updateRuntime(started)
    while (runtime.revision === started.revision && runtime.phase === 'loading') {
      signal?.throwIfAborted()
      await new Promise((resolve) => setTimeout(resolve, 275))
      signal?.throwIfAborted()
      updateRuntime(await launcher.state(signal))
    }
    signal?.throwIfAborted()
    if (runtime.revision !== started.revision || runtime.phase === 'idle') throw new DOMException(t.aborted, 'AbortError')
    if (runtime.phase !== 'ready' || !runtime.health) throw new Error(runtime.error || t.failed)
    return runtime.health
  }

  async function startModel(restore = false) {
    if (busy || (!restore && (!selected || !config))) return
    const target = current
    changing = true
    toast = null
    try {
      const started = restore ? await launcher.restore() : await launcher.load(selected!.id, config!)
      await awaitReady(started)
      const next = await launcher.library()
      if (restore && started.model) target.modelId = started.model.id
      applyLibrary(next)
      save()
    } catch (error) {
      if (!(error instanceof DOMException && error.name === 'AbortError')) notify(t.failedToLoad, error, true)
    } finally {
      changing = false
    }
  }

  async function unload() {
    if (runtime.phase === 'loading') pendingReply?.controller.abort()
    try { updateRuntime(await launcher.unload()) } catch (error) { notify(t.unload, error, true) }
  }

  async function quit() {
    quitOpen = false
    pendingReply?.controller.abort()
    save()
    try {
      await launcher.quit()
      connected = false
      runtime = { phase: 'idle', canRestore: false, revision: 0 }
    } catch (error) { notify(t.quit, error, true) }
  }

  async function attachImages(event: Event) {
    const picker = event.currentTarget as HTMLInputElement
    const files = Array.from(picker.files ?? [])
    const target = current.id
    const previous = pictures[target] ?? []
    picker.value = ''
    if (previous.length + files.length > 8 || files.some((file) => file.size > 32 * 2 ** 20)) {
      notify(t.imageLimit, undefined, true)
      return
    }
    try { pictures[target] = [...previous, ...await Promise.all(files.map(preparePicture))] }
    catch (error) { notify(t.imageFailed, error, true) }
  }

  function removePicture(index: number) {
    pictures[current.id] = activePictures.filter((_, position) => position !== index)
  }

  async function send() {
    if (!canSend || !selected || !config) return
    const target = current
    const prompt = target.draft.trim()
    const attached = activePictures
    const model = selected
    const requested = { ...config }
    const sampling = { ...target.sampling }
    const controller = new AbortController()
    const { signal } = controller
    if ((sampling.temperature !== undefined && (!Number.isFinite(sampling.temperature) || sampling.temperature < 0 || sampling.temperature > 2)) ||
        (sampling.topP !== undefined && (!Number.isFinite(sampling.topP) || sampling.topP < 0 || sampling.topP > 1))) {
      notify(t.failedToSend, t.sampling, true)
      return
    }
    pendingReply = { conversationId: target.id, controller, streaming: false }
    toast = null
    let reply: Message | undefined
    try {
      const ready = loaded && health ? health : await awaitReady(await launcher.load(model.id, requested), signal)
      signal.throwIfAborted()
      if (library && runtime.config) library.presets[model.id] = { ...runtime.config }
      if (!ready.vision && (attached.length || target.messages.some((message) => message.pictures?.length))) throw new Error(t.imagesUnsupported)
      const promptMessage: Message = { id: crypto.randomUUID(), role: 'user', text: prompt, pictures: attached.length ? attached : undefined }
      const context = [...target.messages.filter((message) => message.role === 'user' || message.text || message.reasoning), promptMessage]
      target.messages.push(promptMessage, { id: crypto.randomUUID(), role: 'assistant', text: '', modelName: model.name, modelId: model.id })
      reply = target.messages[target.messages.length - 1]
      target.draft = ''
      pendingReply.streaming = true
      pictures[target.id] = []
      history = [target, ...history.filter((item) => item.id !== target.id)]
      save()
      const { finishReason, ...usage } = await streamReply(ready.model, context, sampling, signal, (content, reasoning) => {
        if (!reply) return
        reply.text += content
        if (reasoning) reply.reasoning = (reply.reasoning ?? '') + reasoning
      }, (id) => {
        if (reply && pendingReply?.controller === controller) {
          requestLink = { replyId: reply.id, id, revision: runtime.revision, instance: feed.instance }
        }
      })
      reply.finishReason = finishReason
      reply.usage = { ...usage, contextLimit: effectiveContext(ready) }
    } catch (error) {
      if (reply) reply.unfinished = true
      if (!signal.aborted) notify(t.failedToSend, error, true)
    } finally {
      pendingReply = null
      save()
      void poll()
    }
  }

  function stop() {
    pendingReply?.controller.abort()
  }

  async function refreshLogs() {
    try { logs = await launcher.logs() } catch { /* the ticker stays on the last known lines */ }
  }

  async function runTool() {
    if (busy || !health) return
    toolBusy = true
    toolResult = ''
    try {
      const result = await verifyToolCall(health.model, AbortSignal.timeout(180000))
      toolResult = t.toolPassed + ' · ' + result.result + '\n' + result.reply
    } catch (error) {
      toolResult = errorText(error)
    } finally {
      toolBusy = false
    }
  }
</script>

<div class="min-h-screen flex flex-col">
  <header class="instrument-bar">
    <div class="max-w-[1440px] mx-auto px-4 sm:px-6 min-h-14 flex flex-wrap items-center justify-between gap-2 py-2">
      <div class="flex basis-full sm:flex-1 items-center gap-3 min-w-0">
        <div class="flex items-center gap-2 shrink-0">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <rect x="2" y="2" width="20" height="20" rx="4" stroke="currentColor" stroke-width="1.8" />
            <rect x="6" y="6" width="5" height="12" rx="1" fill="var(--accent)" />
            <rect x="13" y="6" width="5" height="5" rx="1" fill="currentColor" />
            <rect x="13" y="13" width="5" height="5" rx="1" fill="currentColor" fill-opacity="0.35" />
          </svg>
          <span class="font-semibold tracking-tight text-sm">FusionRT</span>
        </div>

        <div class="h-4 w-px hidden sm:block" style="background: var(--border-hairline);"></div>

        <div class="relative min-w-0">
          <label for="model-select" class="sr-only">{t.pickModel}</label>
          <select id="model-select" class="model-select font-mono-num text-xs font-medium py-1.5 pl-2.5 pr-7 rounded-md w-full max-w-[270px] truncate"
            value={current.modelId} title={selected?.name} disabled={changing || runtime.phase === 'loading' || !library?.models.length}
            onchange={(event) => choose(event.currentTarget.value)}>
            {#if library?.models.length}
              {#each library.models as model (model.id)}
                <option value={model.id}>{model.name} · {sizeLabel(model.size)}</option>
              {/each}
            {:else}
              <option value="">{t.pickModel}</option>
            {/if}
          </select>
        </div>
      </div>

      <nav class="seg-control flex items-center shrink-0" aria-label="Views">
        <button type="button" class="seg-btn px-2 sm:px-3 py-1 text-xs font-medium" class:active={view === 'telemetry'} onclick={() => (view = 'telemetry')}>{t.telemetry}</button>
        <button type="button" class="seg-btn px-2 sm:px-3 py-1 text-xs font-medium" class:active={view === 'playground'} onclick={() => (view = 'playground')}>{t.playground}</button>
      </nav>

      <div class="flex items-center gap-2 shrink-0">
        <div class="hidden lg:flex items-center gap-2 px-2.5 py-1 rounded-md text-[11px] font-mono-num status-pill" aria-live="polite">
          <span class="pulse-dot" class:idle={statusTone === 'idle'} class:busy={statusTone === 'busy'}></span>
          <span>{statusLabel}</span>
        </div>
        <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs font-mono-num" title={t.liveHint} aria-pressed={live} onclick={() => (live = !live)}>
          <span style="color: {live ? 'var(--signal-green)' : 'var(--ink-muted)'};">{live ? t.live : t.paused}</span>
        </button>
        <button type="button" class="btn-instrument w-8 h-8 rounded-md flex items-center justify-center" title={t.openPanel} aria-label={t.openPanel}
          disabled={!config} onclick={() => (panelOpen = true)}><SlidersHorizontal size={14} /></button>
        <button type="button" class="btn-instrument w-8 h-8 rounded-md flex items-center justify-center" title={t.settings} aria-label={t.settings}
          onclick={() => (view = 'settings')}><Gear size={14} /></button>
        <button type="button" class="theme-toggle btn-instrument w-8 h-8 rounded-md flex items-center justify-center" title={t.themeHint} aria-label={t.themeHint}
          onclick={() => (theme = theme === 'dark' ? 'light' : 'dark')}>
          {#if theme === 'dark'}<Sun size={14} />{:else}<Moon size={14} />{/if}
        </button>
      </div>
    </div>
  </header>

  <main class="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
    {#key view}
      <div class="view-enter">
        {#if view === 'settings'}
          <Settings {t} bind:language={language.preference} bind:theme {library} busy={pickerBusy || busy} back={() => (view = 'telemetry')}
            {browse} path={changePath} {scan} copy={toClipboard} quit={() => (quitOpen = true)} />
        {:else if view === 'telemetry'}
          <div class="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div class="flex flex-wrap items-center gap-2 font-mono-num text-xs" style="color: var(--ink-secondary);">
              {#if health}
                {#if !loaded}<span>{health.model}</span>{/if}
                <span>{health.backend.toUpperCase()}</span>
                {#if health.device}<span>{health.device}</span>{/if}
                {#if health.kv_dtype}<span>KV {health.kv_dtype.toUpperCase()}</span>{/if}
              {:else}
                <span>{statusLabel}</span>
              {/if}
            </div>
            <div class="flex flex-wrap items-center gap-2">
              {#if selected}
                <button type="button" class="btn-accent px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5"
                  onclick={() => startModel()} disabled={!connected || busy || (loaded && !pendingConfig)}>
                  {#if changing || runtime.phase === 'loading'}<span class="spinner" aria-hidden="true"></span>{/if}{loadLabel}
                </button>
              {/if}
              {#if runtime.phase === 'ready'}
                <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" onclick={unload}>{t.unload}</button>
              {/if}
              <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs" onclick={() => (panelOpen = true)} disabled={!config}>{t.configure}</button>
              <button type="button" class="btn-instrument px-2.5 py-1.5 rounded-md text-xs font-mono-num" title={t.copyApi}
                onclick={() => toClipboard(location.origin + '/v1')}>API {location.host}</button>
            </div>
          </div>
          {#if !connected}
            <div class="mb-4 surface-card rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
              <span>{t.disconnectedHint}</span>
              <button type="button" class="btn-instrument px-2.5 py-1 rounded" onclick={() => void poll()}>{t.retry}</button>
            </div>
          {:else if !selected}
            <div class="mb-4 surface-card rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
              <span>{t.noModels}</span>
              <span class="flex items-center gap-2">
                <button type="button" class="btn-accent px-2.5 py-1 rounded font-medium" onclick={() => browse('model')}>{t.fromDisk}</button>
                <button type="button" class="btn-instrument px-2.5 py-1 rounded" onclick={() => (view = 'settings')}>{t.modelLibrary}</button>
              </span>
            </div>
          {/if}
          <Telemetry {t} {health} {feed} bind:panel copy={toClipboard} openPlayground={() => (view = 'playground')}>
            {#snippet logPanel()}
              <LauncherLog {t} {logs} {refreshLogs} copy={toClipboard} />
            {/snippet}
          </Telemetry>
        {:else}
          <Playground {t} {locale} conversation={current} {history} model={selected} {health} {loaded} {busy}
            generating={generatingHere} {canSend} {sendLabel} pictures={activePictures}
            liveRate={liveReply?.decode_tok_s} liveTtft={liveReply?.first_token_ms} liveTokens={liveReply?.generated_tokens}
            lastTurn={generatingHere ? undefined : lastTurn} {contextUsed} {contextLimit} {cacheRate} engine={library?.engine}
            submit={() => void send()} {stop} {openConversation} {createConversation} deleteConversation={askDelete}
            {attachImages} {removePicture} copy={toClipboard} />
        {/if}
      </div>
    {/key}
  </main>

  {#if config}
    <EnginePanel {t} bind:open={panelOpen} model={selected} bind:config bind:sampling={current.sampling} {runtime} {health}
      usage={latestUsage ?? current.usage} busy={busy || !connected} active={loaded} pending={pendingConfig} action={loadLabel}
      start={() => startModel()} command={copyCommand} restore={() => startModel(true)} profile={library?.profile ?? ''}
      diagnostics={() => toClipboard(diagnosticText(runtime))} {toolResult} {toolBusy} {runTool} />
  {/if}

  <footer class="footer-ticker">
    <div class="max-w-[1440px] mx-auto px-4 sm:px-6 h-9 flex items-center justify-between gap-3 text-[11px] font-mono-num" style="color: var(--ink-secondary);">
      <button type="button" class="flex items-center gap-2 min-w-0 text-left" onclick={() => { view = 'telemetry'; panel = 'logs' }}>
        <span class="pulse-dot" class:idle={statusTone === 'idle'} class:busy={statusTone === 'busy'}></span>
        <span class="truncate">{logs.length ? logs[logs.length - 1] : t.noLogs}</span>
      </button>
      <span class="shrink-0 flex items-center gap-3">
        <span>{t.requestCount} {feed.recent.length}</span>
        {#if active}
          <span>#{active.id} {phaseLabel(t, active.phase)}</span>
          {#if active.phase === 'decode' || active.phase === 'prefill'}
            <span>{active.phase === 'decode' ? speed(active.decode_tok_s) : speed(active.prefill_tok_s, active.prefill_partial)} tok/s</span>
          {/if}
        {/if}
      </span>
    </div>
  </footer>

  {#if toast}
    <div class="toast-bar" data-tone={toast.sticky ? 'error' : 'info'} role="status" aria-live="polite">
      <div class="flex items-start gap-3">
        <div>
          <div>{toast.title}</div>
          {#if toast.detail}<div class="mt-0.5 opacity-80 break-words">{toast.detail}</div>{/if}
        </div>
        {#if toast.sticky}
          <button type="button" class="shrink-0 underline" onclick={() => (toast = null)}>{t.dismiss}</button>
        {/if}
      </div>
    </div>
  {/if}
</div>

<Dialog.Root bind:open={deleteOpen}>
  <Dialog.Portal>
    <Dialog.Overlay class="modal-overlay" />
    <Dialog.Content class="confirm-dialog">
      <Dialog.Title>{t.removeChat}</Dialog.Title>
      <Dialog.Description>{t.confirmDelete}</Dialog.Description>
      <div class="flex justify-end gap-2">
        <button type="button" class="btn-instrument px-3 py-1.5 rounded-md text-xs" onclick={() => (deleteOpen = false)}>{t.cancel}</button>
        <button type="button" class="btn-accent px-3 py-1.5 rounded-md text-xs" onclick={deleteConversation}>{t.removeChat}</button>
      </div>
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>

<Dialog.Root bind:open={quitOpen}>
  <Dialog.Portal>
    <Dialog.Overlay class="modal-overlay" />
    <Dialog.Content class="confirm-dialog">
      <Dialog.Title>{t.quit}</Dialog.Title>
      <Dialog.Description>{t.confirmQuit}</Dialog.Description>
      <div class="flex justify-end gap-2">
        <button type="button" class="btn-instrument px-3 py-1.5 rounded-md text-xs" onclick={() => (quitOpen = false)}>{t.cancel}</button>
        <button type="button" class="btn-accent px-3 py-1.5 rounded-md text-xs" onclick={quit}>{t.quit}</button>
      </div>
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>
