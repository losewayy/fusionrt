<script lang="ts">
  import { onMount, tick } from 'svelte'
  import {
    ArrowRight, ArrowUp, Box, ChevronDown, Ellipsis, MessageCircle, Moon, PanelLeft,
    PanelRight, Paperclip, Play, Plus, Settings as Gear, Square, Sun, X,
  } from '@lucide/svelte'
  import { Dialog } from 'bits-ui'
  import { Button } from '$lib/components/ui/button/index.js'
  import * as Alert from '$lib/components/ui/alert/index.js'
  import * as Dropdown from '$lib/components/ui/dropdown-menu/index.js'
  import * as Scroller from '$lib/components/ui/message-scroller/index.js'
  import * as Input from '$lib/components/ui/input-group/index.js'
  import { Spinner } from '$lib/components/ui/spinner/index.js'
  import Inspector from './Inspector.svelte'
  import AssistantReply from './AssistantReply.svelte'
  import ResizeHandle from './ResizeHandle.svelte'
  import Settings from './Settings.svelte'
  import { copy, reasoningLabel, type Locale } from './i18n'
  import { conversationTitle, loadHistory, newConversation, saveHistory, type Conversation, type Message, type Picture } from './history'
  import { preparePicture, streamReply, verifyToolCall } from './chat'
  import { diagnosticText } from './diagnostics'
  import { effectiveContext, summarizeTurns } from './metrics'
  import { errorText, formatCommand, launcher, liveHealth, reasoningModes, sameConfig, setReasoning, sizeLabel, type Library, type LaunchConfig, type Model, type Runtime } from './runtime'

  type Theme = 'system' | 'light' | 'dark'
  type PathKind = 'directory' | 'model' | 'profile'
  const prefsKey = 'fusionrt-appearance-v1'
  const splitterWidth = 7
  const chatReserve = 340
  const minLeft = 158
  const minRight = 245
  function loadAppearance() {
    try { return JSON.parse(localStorage.getItem(prefsKey) || '{}') } catch { return {} }
  }
  const prefs = loadAppearance()
  const saved = loadHistory()
  const themeQuery = matchMedia('(prefers-color-scheme: dark)')
  const motionQuery = matchMedia('(prefers-reduced-motion: reduce)')
  let locale = $state<Locale>(prefs.locale === 'en' ? 'en' : prefs.locale === 'zh-CN' || navigator.language.startsWith('zh') ? 'zh-CN' : 'en')
  let theme = $state<Theme>(prefs.theme === 'dark' || prefs.theme === 'light' ? prefs.theme : 'system')
  let systemDark = $state(themeQuery.matches)
  let reduceMotion = $state(motionQuery.matches)
  let leftWidth = $state(clampSize(prefs.leftWidth, 232, minLeft, 400))
  let rightWidth = $state(clampSize(prefs.rightWidth, 304, minRight, 450))
  let leftOpen = $state(prefs.leftOpen !== false)
  let rightOpen = $state(prefs.rightOpen !== false)
  let inspectorTab = $state('model')
  let workspaceWidth = $state(1200)
  let page = $state<'chat' | 'settings'>('chat')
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
  let newMessageIds = $state<string[]>([])
  let pictures = $state<Record<string, Picture[]>>({})
  let deleteId = $state<string | null>(null)
  let deleteOpen = $state(false)
  let quitOpen = $state(false)
  let notice = $state<{ title: string; detail?: string } | null>(null)
  let storageUnavailable = $state(false)
  let logs = $state<string[]>([])
  let toolBusy = $state(false)
  let toolResult = $state('')
  let imageInput = $state<HTMLInputElement>()
  let composer = $state<HTMLTextAreaElement | null>(null)
  let transcript = $state<ReturnType<typeof Scroller.Viewport>>()

  const t = $derived(copy[locale])
  const isDark = $derived(theme === 'dark' || (theme === 'system' && systemDark))
  const current = $derived(history.find((item) => item.id === currentId) ?? history[0])
  const selected = $derived(library?.models.find((model) => model.id === current.modelId))
  const reasoning = $derived(current.sampling.reasoning ?? 'auto')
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
    ? (summary.cached / summary.input).toLocaleString(locale, { style: 'percent', maximumFractionDigits: 1 }) : '—')
  const busy = $derived(changing || runtime.phase === 'loading' || !!pendingReply || toolBusy)
  const generatingHere = $derived(pendingReply?.conversationId === current.id && pendingReply.streaming)
  const pendingConfig = $derived(!!(loaded && config && runtime.config && !sameConfig(config, runtime.config)))
  const loadLabel = $derived(loaded ? t.reload : runtime.phase === 'ready' ? t.switchModel : t.start)
  const sendLabel = $derived(loaded ? t.send : runtime.phase === 'ready' ? t.switchSend : t.startSend)
  const activePictures = $derived(pictures[current.id] ?? [])
  const canSend = $derived(connected && !!selected && !busy && !!(current.draft.trim() || activePictures.length))
  const showRight = $derived(page === 'chat' && rightOpen)
  const sideSpace = $derived(workspaceWidth - chatReserve)
  const shownLeft = $derived(Math.min(leftWidth, Math.max(minLeft, sideSpace - (showRight ? minRight + splitterWidth : 0))))
  const maxRight = $derived(Math.min(450, Math.max(minRight, sideSpace - (leftOpen ? shownLeft + splitterWidth : 0))))
  const shownRight = $derived(Math.min(rightWidth, maxRight))
  const maxLeft = $derived(Math.min(400, Math.max(minLeft, sideSpace - (showRight ? shownRight + splitterWidth : 0))))
  const statusLabel = $derived(!connected ? t.disconnected : runtime.phase === 'loading' ? t.loading : runtime.phase === 'ready' ? t.ready : runtime.phase === 'error' ? t.failed : t.idle)

  function clampSize(value: unknown, fallback: number, min: number, max: number) {
    return typeof value === 'number' && Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback
  }

  $effect(() => {
    document.documentElement.dataset.theme = isDark ? 'dark' : 'light'
    document.documentElement.lang = locale
    document.title = 'FusionRT'
    try { localStorage.setItem(prefsKey, JSON.stringify({ locale, theme, leftWidth, rightWidth, leftOpen, rightOpen })) } catch { /* optional preferences */ }
  })

  onMount(() => {
    const updateTheme = () => { systemDark = themeQuery.matches }
    const updateMotion = () => { reduceMotion = motionQuery.matches }
    themeQuery.addEventListener('change', updateTheme)
    motionQuery.addEventListener('change', updateMotion)
    void launcher.library().then(applyLibrary).catch((error) => notify(t.disconnected, error))
    void poll()
    const timer = setInterval(() => { if (!document.hidden) void poll() }, 1400)
    const visible = () => { if (!document.hidden) void poll() }
    document.addEventListener('visibilitychange', visible)
    window.addEventListener('pagehide', save)
    return () => {
      clearInterval(timer)
      themeQuery.removeEventListener('change', updateTheme)
      motionQuery.removeEventListener('change', updateMotion)
      document.removeEventListener('visibilitychange', visible)
      window.removeEventListener('pagehide', save)
      pendingReply?.controller.abort()
    }
  })

  function save() {
    storageUnavailable = !saveHistory({ conversations: history, currentId })
  }

  function notify(title: string, error?: unknown) {
    notice = { title, detail: error === undefined ? undefined : errorText(error) }
  }

  function updateRuntime(next: Runtime) {
    if (next.revision < runtime.revision || (next.revision === runtime.revision && runtime.phase !== 'loading' && next.phase === 'loading')) return
    runtime = next
  }

  async function poll() {
    if (polling) return
    polling = true
    try {
      const snapshot = await launcher.state(AbortSignal.timeout(2000))
      if (!connected) runtime = snapshot
      connected = true
      updateRuntime(snapshot)
      if (snapshot.phase === 'ready' && snapshot.revision === runtime.revision) {
        // The live counters are useful after generation; a transient health timeout
        // should not discard the supervisor's ready state.
        const metrics = await liveHealth().catch(() => undefined)
        if (metrics && runtime.phase === 'ready' && runtime.revision === snapshot.revision) runtime.health = metrics
      }
    } catch {
      connected = false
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
    notice = null
    save()
  }

  function openConversation(item: Conversation) {
    page = 'chat'
    if (currentId !== item.id) {
      currentId = item.id
      newMessageIds = []
      resetConfig()
      notice = null
      save()
    }
  }

  function openSettings() {
    newMessageIds = []
    page = 'settings'
  }

  function openSampling() {
    rightOpen = true
    inspectorTab = 'sampling'
    void tick().then(() => document.getElementById('sampling-reasoning')?.focus({ preventScroll: true }))
  }

  function createConversation() {
    if (current.messages.length || current.draft.trim() || activePictures.length || pendingReply?.conversationId === current.id) {
      const item = newConversation(current.modelId)
      history = [item, ...history]
      openConversation(item)
    } else {
      page = 'chat'
    }
    void tick().then(() => composer?.focus())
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
      notify(t.modelLibrary, error)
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
      page = 'settings'
      notify(t.modelLibrary, error)
    } finally {
      pickerBusy = false
    }
  }

  async function scan() {
    try { applyLibrary(await launcher.scan()) } catch (error) { notify(t.modelLibrary, error) }
  }

  async function toClipboard(value: string) {
    try {
      await navigator.clipboard.writeText(value)
      notify(t.copied)
    } catch (error) {
      notify(t.copyFailed, error)
    }
  }

  async function copyCommand() {
    if (!selected || !config || !library) return
    try { await toClipboard(formatCommand(await launcher.command(selected.id, config), library.platform)) }
    catch (error) { notify(t.copyFailed, error) }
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
    notice = null
    try {
      const started = restore ? await launcher.restore() : await launcher.load(selected!.id, config!)
      await awaitReady(started)
      const next = await launcher.library()
      if (restore && started.model) target.modelId = started.model.id
      applyLibrary(next)
      save()
    } catch (error) {
      if (!(error instanceof DOMException && error.name === 'AbortError')) notify(t.failedToLoad, error)
    } finally {
      changing = false
    }
  }

  async function unload() {
    if (runtime.phase === 'loading') pendingReply?.controller.abort()
    try { updateRuntime(await launcher.unload()) } catch (error) { notify(t.unload, error) }
  }

  async function quit() {
    quitOpen = false
    pendingReply?.controller.abort()
    save()
    try {
      await launcher.quit()
      connected = false
      runtime = { phase: 'idle', canRestore: false, revision: 0 }
    } catch (error) { notify(t.quit, error) }
  }

  async function attachImages(event: Event) {
    const picker = event.currentTarget as HTMLInputElement
    const files = Array.from(picker.files ?? [])
    const target = current.id
    const previous = pictures[target] ?? []
    picker.value = ''
    if (previous.length + files.length > 2 || files.some((file) => file.size > 16 * 2 ** 20)) {
      notify(t.imageLimit)
      return
    }
    try { pictures[target] = [...previous, ...await Promise.all(files.map(preparePicture))] }
    catch (error) { notify(t.imageFailed, error) }
  }

  async function send(event: SubmitEvent) {
    event.preventDefault()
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
      notify(t.failedToSend, t.sampling)
      return
    }
    pendingReply = { conversationId: target.id, controller, streaming: false }
    notice = null
    let reply: Message | undefined
    try {
      const live = loaded && health ? health : await awaitReady(await launcher.load(model.id, requested), signal)
      signal.throwIfAborted()
      if (library && runtime.config) library.presets[model.id] = { ...runtime.config }
      if (!live.vision && (attached.length || target.messages.some((message) => message.pictures?.length))) throw new Error(t.imagesUnsupported)
      const promptMessage: Message = { id: crypto.randomUUID(), role: 'user', text: prompt, pictures: attached.length ? attached : undefined }
      const context = [...target.messages.filter((message) => message.role === 'user' || message.text || message.reasoning), promptMessage]
      const replyId = crypto.randomUUID()
      const visibleTurn = page === 'chat' && target.id === currentId
      if (visibleTurn) transcript?.followIfAtBottom()
      target.messages.push(promptMessage, { id: replyId, role: 'assistant', text: '', modelName: model.name, modelId: model.id })
      if (visibleTurn) newMessageIds = [promptMessage.id, replyId]
      reply = target.messages[target.messages.length - 1]
      target.draft = ''
      pendingReply.streaming = true
      pictures[target.id] = []
      history = [target, ...history.filter((item) => item.id !== target.id)]
      save()
      const { finishReason, ...usage } = await streamReply(live.model, context, sampling, signal, (content, reasoning) => {
        if (!reply) return
        reply.text += content
        if (reasoning) reply.reasoning = (reply.reasoning ?? '') + reasoning
      })
      reply.finishReason = finishReason
      reply.usage = { ...usage, contextLimit: effectiveContext(live) }
    } catch (error) {
      if (reply) reply.unfinished = true
      if (!signal.aborted) notify(t.failedToSend, error)
    } finally {
      pendingReply = null
      save()
      void poll()
    }
  }

  function composerKey(event: KeyboardEvent) {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault()
      const textarea = event.currentTarget as HTMLTextAreaElement
      textarea.form?.requestSubmit()
    }
  }

  async function refreshLogs() {
    try { logs = await launcher.logs() } catch (error) { notify(t.runtimeLogs, error) }
  }

  async function runTool() {
    if (busy || !health) return
    toolBusy = true
    toolResult = ''
    try {
      const result = await verifyToolCall(health.model, AbortSignal.timeout(60000))
      toolResult = t.toolPassed + ' · ' + result.result + '\n' + result.reply
    } catch (error) {
      toolResult = errorText(error)
    } finally {
      toolBusy = false
    }
  }
</script>

<header class="topbar">
  <div class="top-left">
    <Button variant="ghost" size="icon-sm" aria-label={leftOpen ? t.hideHistory : t.showHistory} title={leftOpen ? t.hideHistory : t.showHistory} aria-controls="history-sidebar" aria-pressed={leftOpen} onclick={() => (leftOpen = !leftOpen)}><PanelLeft size={17} /></Button>
    <span class="wordmark">FusionRT</span>
  </div>
  <div class="top-actions">
    <span class="app-status" data-phase={connected ? runtime.phase : 'disconnected'} aria-live="polite"><span></span>{statusLabel}</span>
    <Button variant="ghost" size="icon-sm" class="theme-toggle" aria-label={isDark ? t.light : t.dark} title={isDark ? t.light : t.dark} onclick={() => (theme = isDark ? 'light' : 'dark')}>{#if isDark}<Sun size={17} />{:else}<Moon size={17} />{/if}</Button>
    <Button variant="ghost" size="icon-sm" aria-label={showRight ? t.hideInspector : t.showInspector} title={showRight ? t.hideInspector : t.showInspector} aria-controls="inspector-sidebar"
      aria-pressed={showRight} onclick={() => { if (page === 'settings') { page = 'chat'; rightOpen = true } else rightOpen = !rightOpen }}><PanelRight size={17} /></Button>
  </div>
</header>

<main class="workspace" bind:clientWidth={workspaceWidth}
  style:--workspace-width={workspaceWidth + 'px'} style:--chat-reserve={chatReserve + 'px'} style:--splitter-width={splitterWidth + 'px'}
  style:--left-preferred={leftWidth + 'px'} style:--right-preferred={rightWidth + 'px'}
  style:--left-min={minLeft + 'px'} style:--right-min={minRight + 'px'}
  class:left-open={leftOpen} class:right-open={showRight}>
  <div class="workspace-rail history-rail" inert={!leftOpen}>
    <aside class="library" id="history-sidebar" aria-label={t.conversations}>
      <div class="library-title"><h2>{t.conversations}</h2></div>
      <Button size="sm" variant="outline" class="new-conversation" onclick={createConversation}><Plus size={15} />{t.newChat}</Button>
      <div class="conversation-list">
        {#each history as item (item.id)}
          {@const title = conversationTitle(item, t.untitled)}
          <div class="history-row" class:current={item.id === current.id && page === 'chat'}>
            <button class="conversation-item" type="button" aria-current={item.id === current.id && page === 'chat' ? 'true' : undefined} title={title} onclick={() => openConversation(item)}>
              <MessageCircle size={15} strokeWidth={1.7} /><span>{title}</span>
              {#if pendingReply?.conversationId === item.id}<Spinner class="history-spinner" aria-label={t.generating} />{/if}
            </button>
            <Dropdown.Root>
              <Dropdown.Trigger class="history-more" aria-label={title + ' · ' + t.settings}><Ellipsis size={16} /></Dropdown.Trigger>
              <Dropdown.Content align="end">
                <Dropdown.Item variant="destructive" disabled={pendingReply?.conversationId === item.id} onSelect={() => { deleteId = item.id; deleteOpen = true }}>{t.removeChat}</Dropdown.Item>
              </Dropdown.Content>
            </Dropdown.Root>
          </div>
        {/each}
      </div>
      <div class="library-footer">
        <Button variant="ghost" class="settings-button" aria-current={page === 'settings' ? 'page' : undefined} onclick={openSettings}><Gear size={17} />{t.settings}</Button>
      </div>
    </aside>
    <ResizeHandle label={t.resizeHistory} controls="history-sidebar" value={shownLeft} min={minLeft} max={maxLeft} direction={1} change={(width) => (leftWidth = width)} />
  </div>

  <div class="content">
    {#if notice || storageUnavailable}
      <Alert.Root class="notice">
        <div><strong>{notice?.title ?? t.historyError}</strong>{#if notice?.detail}<p>{notice.detail}</p>{/if}</div>
        {#if notice}<Button size="icon-sm" variant="ghost" aria-label={t.dismiss} onclick={() => (notice = null)}><X size={16} /></Button>{/if}
      </Alert.Root>
    {/if}
    {#if page === 'settings'}
      <Settings {t} bind:locale bind:theme {library} busy={pickerBusy || busy}
        back={() => (page = 'chat')} {browse} path={changePath} {scan} copy={toClipboard} quit={() => (quitOpen = true)} />
    {:else}
      <section class="conversation" aria-labelledby="model-heading">
        <header class="chat-toolbar">
          <div class="chat-model">
            <div class="chat-model-title">
              <h1 id="model-heading">
                <Dropdown.Root>
                  <Dropdown.Trigger class="model-picker" aria-label={t.pickModel + (selected ? ' · ' + selected.name : '')} title={t.pickModel} disabled={changing || runtime.phase === 'loading'}>
                    <span>{selected?.name ?? t.pickModel}</span><ChevronDown size={15} />
                  </Dropdown.Trigger>
                  <Dropdown.Content align="start" sideOffset={7} class="model-menu">
                    <Dropdown.Label>{t.localModels}</Dropdown.Label>
                    <Dropdown.RadioGroup value={current.modelId} onValueChange={choose}>
                      {#each library?.models ?? [] as model (model.id)}
                        <Dropdown.RadioItem value={model.id} textValue={model.name} class="model-option" closeOnSelect>
                          <Box size={15} />
                          <div><span title={model.path}>{model.name}</span><small>{model.format.toUpperCase()} · {sizeLabel(model.size)}</small></div>
                          {#if runtime.phase === 'ready' && runtime.model?.id === model.id}<small class="menu-live">{t.running}</small>{/if}
                        </Dropdown.RadioItem>
                      {/each}
                    </Dropdown.RadioGroup>
                    <Dropdown.Separator />
                    <Dropdown.Item onSelect={() => browse('model')} disabled={pickerBusy || !connected}><Plus size={16} />{t.fromDisk}</Dropdown.Item>
                    <Dropdown.Item onSelect={openSettings}><Gear size={16} />{t.modelLibrary}</Dropdown.Item>
                  </Dropdown.Content>
                </Dropdown.Root>
              </h1>
              {#if loaded}<span class="model-status live"><span></span>{t.running}</span>{/if}
            </div>
            {#if health && loaded}
              <p class="model-config">
                {health.backend.toUpperCase()} · {health.max_seq?.toLocaleString(locale) ?? '—'} tokens{health.kv_dtype && health.kv_dtype !== 'auto' ? ' · KV ' + health.kv_dtype.toUpperCase() : ''}
                {#if health.placement && (health.placement.host_streamed_weight_bytes > 0 || health.placement.gpu_resident_experts < health.placement.total_experts)}
                  <button type="button" class="placement-link" onclick={() => { rightOpen = true; inspectorTab = 'status' }}>
                    {health.placement.host_streamed_weight_bytes > 0 ? t.streamingWeights : t.cpuExperts}
                  </button>
                {/if}
              </p>
            {:else if selected && config}
              <p class="model-config">{config.backend.toUpperCase()} · {config.context?.toLocaleString(locale) ?? '—'} tokens · KV {config.kv === 'auto' ? t.auto : config.kv.toUpperCase()}</p>
            {/if}
          </div>
          <div class="chat-actions">
            {#if runtime.phase === 'loading'}
              <Button size="sm" variant="ghost" onclick={unload}><X size={15} />{t.stopLoad}</Button>
            {:else if selected}
              {#if !loaded || pendingConfig}
                <Button size="sm" onclick={() => startModel()} disabled={busy || !connected}><Play size={14} />{loadLabel}</Button>
              {/if}
              {#if runtime.phase === 'ready'}
                <Button size="icon-sm" variant="ghost" title={t.unload} aria-label={t.unload} disabled={busy} onclick={unload}><Square size={15} /></Button>
              {/if}
            {/if}
          </div>
        </header>
        {#if runtime.phase === 'error'}
          <div class="chat-notice" role="alert"><div><strong>{t.failed}</strong><p>{runtime.error}</p></div>
            {#if runtime.canRestore}<Button variant="outline" size="sm" onclick={() => startModel(true)} disabled={busy}>{t.restore}</Button>{/if}
          </div>
        {:else if pendingReply && pendingReply.conversationId !== current.id && runtime.phase === 'ready'}
          <p class="conversation-note" role="status">{t.otherChat}</p>
        {:else if runtime.phase === 'ready' && !loaded}
          <p class="conversation-note">{t.active} · {runtime.model?.name}</p>
        {/if}

        <div class="conversation-body">
          {#key current.id}
            <Scroller.Provider autoScroll={true}>
              <Scroller.Root class="message-scroller">
                <Scroller.Viewport bind:this={transcript} aria-label={t.historyLabel}>
                  <Scroller.Content class="message-list" aria-label={t.messages}>
                    {#each current.messages as message (message.id)}
                      {@const streaming = generatingHere && message.id === current.messages[current.messages.length - 1]?.id}
                      <Scroller.Item id={message.id} class="message-row" data-role={message.role} data-enter={newMessageIds.includes(message.id) ? message.role : undefined}>
                        {#if message.pictures?.length}
                          <div class="message-pictures">{#each message.pictures as picture}<img src={picture.uri} alt={picture.name} loading="lazy" />{/each}</div>
                        {/if}
                        {#if message.role === 'assistant'}
                          <AssistantReply {message} {streaming} {t} {locale} {openSampling} />
                        {:else if message.text || !message.pictures?.length}
                          <p class="message-text"><span class="sr-only">{t.roleUser} </span>{message.text}</p>
                        {/if}
                      </Scroller.Item>
                    {/each}
                  </Scroller.Content>
                </Scroller.Viewport>
                {#if current.messages.length}<Scroller.Button aria-label={t.latest} behavior={reduceMotion ? 'instant' : 'smooth'} />{/if}
              </Scroller.Root>
            </Scroller.Provider>
          {/key}
          {#if !current.messages.length}
            <div class="chat-empty">
              <div class="chat-empty-icon"><MessageCircle size={24} strokeWidth={1.4} /></div>
              <h2>{t.emptyTitle}</h2>
              <p>{runtime.phase === 'loading' ? t.loading : loaded ? t.emptyReady : selected ? t.emptyModel : t.emptyLibrary}</p>
              {#if !selected && runtime.phase !== 'loading'}
                <Button variant="outline" size="sm" onclick={openSettings}>{t.modelLibrary}<ArrowRight size={15} /></Button>
              {/if}
            </div>
          {/if}
        </div>

        <form class="composer" onsubmit={send}>
          {#if activePictures.length}
            <div class="picture-drafts">
              {#each activePictures as picture, index}
                <div><img src={picture.uri} alt={picture.name} /><Button type="button" variant="ghost" size="icon-xs" aria-label={t.removeImage + ' ' + picture.name}
                  disabled={!!pendingReply} onclick={() => (pictures[current.id] = activePictures.filter((_, i) => i !== index))}><X size={13} /></Button></div>
              {/each}
            </div>
          {/if}
          <Input.Root class="composer-box">
            <Input.Textarea bind:ref={composer} bind:value={current.draft} class="composer-input" rows={1} placeholder={t.composer} aria-label={t.composer}
              readonly={pendingReply?.conversationId === current.id && !generatingHere} onkeydown={composerKey} />
            <Input.Addon align="inline-end" class="composer-actions">
              {#if selected}
                <Dropdown.Root>
                  <Dropdown.Trigger type="button" class="reasoning-picker" aria-label={t.reasoningEffort + ' · ' + reasoningLabel(t, reasoning)}>
                    <span>{t.thinkingControl}</span><strong>{reasoning === 'auto' ? t.thinkingDefault : reasoningLabel(t, reasoning)}</strong><ChevronDown size={12} aria-hidden="true" />
                  </Dropdown.Trigger>
                  <Dropdown.Content align="end" side="top" sideOffset={7}>
                    <Dropdown.RadioGroup value={reasoning} onValueChange={(value) => { setReasoning(current.sampling, value); save() }}>
                      {#each reasoningModes as mode (mode)}
                        <Dropdown.RadioItem value={mode} closeOnSelect>{reasoningLabel(t, mode)}</Dropdown.RadioItem>
                      {/each}
                    </Dropdown.RadioGroup>
                  </Dropdown.Content>
                </Dropdown.Root>
              {/if}
              {#if loaded && health?.vision}
                <Input.Button type="button" size="icon-sm" title={t.attachment} aria-label={t.attachment} disabled={busy} onclick={() => imageInput?.click()}><Paperclip size={16} /></Input.Button>
                <input class="sr-only" tabindex="-1" type="file" accept="image/jpeg,image/png,image/webp" multiple aria-label={t.attachment} bind:this={imageInput} onchange={attachImages} />
              {/if}
              {#if generatingHere}
                <Input.Button type="button" size="icon-sm" class="send-button" title={t.stop} aria-label={t.stop} onclick={() => pendingReply?.controller.abort()}><Square size={14} fill="currentColor" /></Input.Button>
              {:else if selected && !loaded && current.draft.trim()}
                <Input.Button type="submit" class="send-button" disabled={!canSend}><ArrowUp size={16} />{sendLabel}</Input.Button>
              {:else}
                <Input.Button type="submit" size="icon-sm" class="send-button" title={sendLabel} aria-label={sendLabel} disabled={!canSend}><ArrowUp size={18} /></Input.Button>
              {/if}
            </Input.Addon>
          </Input.Root>
          <dl class="composer-metrics">
            <div title={t.contextUsageHint}>
              <dt>{t.contextUsage}</dt>
              <dd>{contextUsed?.toLocaleString(locale) ?? '—'} / {contextLimit?.toLocaleString(locale) ?? '—'} tokens</dd>
            </div>
            <div title={t.cacheRateHint}>
              <dt>{t.cacheRate}</dt><dd>{cacheRate}</dd>
            </div>
          </dl>
        </form>
      </section>
    {/if}
  </div>

  <div class="workspace-rail inspector-rail" inert={!showRight}>
    <ResizeHandle label={t.resizeInspector} controls="inspector-sidebar" value={shownRight} min={minRight} max={maxRight} direction={-1} change={(width) => (rightWidth = width)} />
    {#if config}
      <Inspector {t} model={selected} bind:config bind:sampling={current.sampling} bind:tab={inspectorTab} {runtime} {health} usage={latestUsage ?? current.usage}
        busy={busy || !connected} active={loaded} pending={pendingConfig} action={loadLabel}
        start={() => startModel()} command={copyCommand} restore={() => startModel(true)}
        profile={library?.profile ?? ''} diagnostics={() => toClipboard(diagnosticText(runtime))}
        {logs} {refreshLogs} {toolResult} {toolBusy} {runTool} />
    {:else}
      <aside class="inspector" id="inspector-sidebar"><p class="side-empty">{t.noModels}</p></aside>
    {/if}
  </div>
</main>

<Dialog.Root bind:open={deleteOpen}>
  <Dialog.Portal>
    <Dialog.Overlay class="modal-overlay" />
    <Dialog.Content class="confirm-dialog">
      <Dialog.Title>{t.removeChat}</Dialog.Title>
      <Dialog.Description>{t.confirmDelete}</Dialog.Description>
      <div>
        <Button variant="outline" onclick={() => (deleteOpen = false)}>{t.cancel}</Button>
        <Button variant="destructive" onclick={deleteConversation}>{t.removeChat}</Button>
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
      <div>
        <Button variant="outline" onclick={() => (quitOpen = false)}>{t.cancel}</Button>
        <Button variant="destructive" onclick={quit}>{t.quit}</Button>
      </div>
    </Dialog.Content>
  </Dialog.Portal>
</Dialog.Root>
