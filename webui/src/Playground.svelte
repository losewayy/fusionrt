<script lang="ts">
  import { ChevronDown, MessageSquare, Paperclip, Plus, Square, Trash2, X } from '@lucide/svelte'
  import * as Dropdown from '$lib/components/ui/dropdown-menu/index.js'
  import AssistantReply from './AssistantReply.svelte'
  import ContextRing from './ContextRing.svelte'
  import { conversationTitle, type Conversation, type Picture } from './history'
  import { reasoningLabel, type Copy, type Locale } from './i18n'
  import { quickPrompts, type PresetKey } from './presets'
  import { reasoningModes, setReasoning, type Health, type Model } from './runtime'
  import { fixed, grouped, percent } from './telemetry'

  let {
    t, locale, conversation, history, model, health, loaded, busy, generating, canSend, sendLabel,
    pictures, liveRate, liveTtft, liveTokens, lastTurn, contextUsed, contextLimit, cacheRate, engine,
    submit, stop, openConversation, createConversation, deleteConversation, attachImages, removePicture, copy,
  }: {
    t: Copy
    locale: Locale
    conversation: Conversation
    history: Conversation[]
    model?: Model
    health?: Health
    loaded: boolean
    busy: boolean
    generating: boolean
    canSend: boolean
    sendLabel: string
    pictures: Picture[]
    liveRate?: number
    liveTtft?: number
    liveTokens?: number
    lastTurn?: { decode?: number; firstTokenMs?: number; completionTokens?: number; hit?: number }
    contextUsed?: number
    contextLimit?: number
    cacheRate: string
    engine?: string
    submit: () => void
    stop: () => void
    openConversation: (item: Conversation) => void
    createConversation: () => void
    deleteConversation: (item: Conversation) => void
    attachImages: (event: Event) => void
    removePicture: (index: number) => void
    copy: (value: string) => void
  } = $props()

  let feed = $state<HTMLDivElement>()
  let imageInput = $state<HTMLInputElement>()
  let composer = $state<HTMLTextAreaElement>()
  let stick = $state(true)
  let showReasoning = $state(true)
  let reasoning = $derived(conversation.sampling.reasoning ?? 'auto')
  const presets = $derived(quickPrompts(locale))
  const apiBase = $derived(location.origin + '/v1')
  const speed = $derived(generating ? liveRate : lastTurn?.decode)
  const ttft = $derived(generating ? liveTtft : lastTurn?.firstTokenMs)
  const tokens = $derived(generating ? liveTokens : lastTurn?.completionTokens)
  const overridden = $derived(conversation.sampling.temperature !== undefined || conversation.sampling.topP !== undefined ||
    (conversation.sampling.reasoning !== undefined && conversation.sampling.reasoning !== 'auto'))

  $effect(() => {
    const count = conversation.messages.length
    const last = conversation.messages[count - 1]
    void count
    void (last?.text.length ?? 0)
    void (last?.reasoning?.length ?? 0)
    if (feed && stick) feed.scrollTop = feed.scrollHeight
  })

  function follow() {
    if (feed) stick = feed.scrollHeight - feed.clientHeight - feed.scrollTop <= 24
  }

  function sendPreset(prompt: string) {
    conversation.draft = prompt
    submit()
  }

  function composerKey(event: KeyboardEvent) {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault()
      composer?.form?.requestSubmit()
    }
  }

  function resetSampling() {
    conversation.sampling = {}
  }
</script>

<section class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
  <div class="lg:col-span-8 surface-card rounded-xl flex flex-col" style="min-height: 620px;">
    <div class="px-4 sm:px-5 py-3 hairline-b flex flex-wrap items-center justify-between gap-2">
      <div class="flex items-center gap-2 min-w-0">
        <span class="micro-label">{t.streamingPlayground}</span>
        <span class="font-mono-num text-[11px] px-2 py-0.5 rounded badge-neutral truncate">{model?.name ?? t.notSelected}</span>
      </div>
      <div class="flex items-center gap-1.5">
        <Dropdown.Root>
          <Dropdown.Trigger class="btn-instrument px-2.5 py-1 rounded text-xs flex items-center gap-1.5" aria-label={t.conversations}>
            <MessageSquare size={13} />
            <span class="max-w-[180px] truncate">{conversationTitle(conversation, t.untitled)}</span>
            <ChevronDown size={13} />
          </Dropdown.Trigger>
          <Dropdown.Content align="end" class="min-w-64">
            <Dropdown.Label>{t.conversations}</Dropdown.Label>
            {#each history as item (item.id)}
              <Dropdown.Item onSelect={() => openConversation(item)} class="flex items-center justify-between gap-2">
                <span class="truncate">{conversationTitle(item, t.untitled)}</span>
                <span class="font-mono-num text-[10px]" style="color: var(--ink-muted);">{item.messages.length}</span>
              </Dropdown.Item>
            {/each}
            <Dropdown.Separator />
            <Dropdown.Item variant="destructive" onSelect={() => deleteConversation(conversation)} disabled={history.length < 2}>
              <Trash2 size={14} />{t.removeChat}
            </Dropdown.Item>
          </Dropdown.Content>
        </Dropdown.Root>
        <button type="button" class="btn-instrument px-2.5 py-1 rounded text-xs flex items-center gap-1.5" onclick={createConversation}>
          <Plus size={13} />{t.newChat}
        </button>
      </div>
    </div>

    <div class="px-4 sm:px-5 py-2.5 hairline-b flex flex-wrap items-center gap-2" style="background: var(--bg-well);">
      <span class="micro-label mr-1">{t.quickTest}:</span>
      {#each presets as preset (preset.key)}
        <button type="button" class="btn-instrument px-2.5 py-1 rounded-md text-xs" disabled={busy || !model}
          onclick={() => sendPreset(preset.prompt)}>{preset.label}</button>
      {/each}
    </div>

    <div class="chat-feed flex-1 p-4 sm:p-5 space-y-4" bind:this={feed} onscroll={follow} aria-label={t.messages}>
      {#if !conversation.messages.length}
        <div class="h-full flex flex-col items-center justify-center text-center py-14 px-4">
          <div class="recessed-well w-11 h-11 rounded-xl flex items-center justify-center mb-3" style="color: var(--accent);">
            <MessageSquare size={20} strokeWidth={1.6} />
          </div>
          <div class="micro-label mb-2">{t.emptyConsole}</div>
          <p class="text-sm max-w-md" style="color: var(--ink-secondary);">{t.emptyConsoleHint}</p>
        </div>
      {/if}
      {#each conversation.messages as message (message.id)}
        {#if message.pictures?.length}
          <div class="flex flex-wrap gap-2 justify-end message-enter">
            {#each message.pictures as picture (picture.name)}
              <img src={picture.uri} alt={picture.name} class="max-h-40 rounded-lg" loading="lazy" />
            {/each}
          </div>
        {/if}
        {#if message.role === 'assistant'}
          <div class="message-enter">
            <AssistantReply {message} streaming={generating && message.id === conversation.messages[conversation.messages.length - 1]?.id}
              {t} {locale} {showReasoning} openSampling={() => document.getElementById('rail-temperature')?.focus()} />
          </div>
        {:else if message.text || !message.pictures?.length}
          <div class="flex justify-end message-enter">
            <div class="user-bubble max-w-[85%] rounded-xl px-3.5 py-2.5 text-sm leading-relaxed">{message.text}</div>
          </div>
        {/if}
      {/each}
    </div>

    <form class="p-3.5 sm:p-4 hairline-t" onsubmit={(event) => { event.preventDefault(); submit() }}>
      {#if pictures.length}
        <div class="flex gap-2 mb-2">
          {#each pictures as picture, index (picture.name)}
            <div class="relative">
              <img src={picture.uri} alt={picture.name} class="h-14 w-16 object-cover rounded-lg" style="border: 1px solid var(--border-hairline);" />
              <button type="button" class="btn-instrument absolute top-1 right-1 w-5 h-5 rounded flex items-center justify-center"
                aria-label={t.removeImage + ' ' + picture.name} onclick={() => removePicture(index)}><X size={11} /></button>
            </div>
          {/each}
        </div>
      {/if}
      <div class="flex items-stretch gap-2.5">
        <div class="flex-1">
          <label for="chat-input" class="sr-only">{t.composer}</label>
          <textarea id="chat-input" rows="2" bind:this={composer} bind:value={conversation.draft} onkeydown={composerKey}
            placeholder={t.composer} readonly={busy && !generating}
            class="composer-input block w-full resize-none rounded-lg px-3 py-2 text-sm focus:outline-none"></textarea>
        </div>
        {#if loaded && health?.vision}
          <button type="button" class="btn-instrument px-2.5 rounded-lg flex items-center justify-center" title={t.attachment} aria-label={t.attachment}
            disabled={busy} onclick={() => imageInput?.click()}><Paperclip size={15} /></button>
          <input class="sr-only" tabindex="-1" type="file" accept="image/jpeg,image/png,image/webp" multiple
            aria-label={t.attachment} bind:this={imageInput} onchange={attachImages} />
        {/if}
        {#if generating}
          <button type="button" class="btn-accent px-4 rounded-lg text-xs font-semibold shrink-0 flex items-center justify-center gap-1.5" onclick={stop}>
            <Square size={12} fill="currentColor" />{t.stop}
          </button>
        {:else}
          <button type="submit" class="btn-accent px-4 rounded-lg text-xs font-semibold shrink-0 flex items-center justify-center" disabled={!canSend}>{sendLabel}</button>
        {/if}
      </div>
      <div class="mt-2 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-num" style="color: var(--ink-secondary);">
        <span class="flex items-center gap-2" title={t.contextUsageHint}>
          <ContextRing used={contextUsed} limit={contextLimit} />
          <span>{t.contextUsage} {grouped(contextUsed)} / {grouped(contextLimit)} tokens</span>
        </span>
        <span title={t.cacheRateHint}>{t.cacheRate} {cacheRate}</span>
      </div>
    </form>
  </div>

  <aside class="lg:col-span-4 space-y-4">
    <div class="surface-card rounded-xl p-4 sm:p-5 space-y-4">
      <div class="flex items-center justify-between">
        <div>
          <div class="micro-label">{t.livePulse}</div>
          <h3 class="text-sm font-semibold mt-0.5">{t.activeGeneration}</h3>
        </div>
        <span class="font-mono-num text-[11px] px-2 py-0.5 rounded" class:badge-accent={generating} class:badge-neutral={!generating}>
          {generating ? t.scopeStateLive : t.scopeStateIdle}
        </span>
      </div>

      <div class="grid grid-cols-2 gap-2.5">
        <div class="recessed-well rounded-lg p-3">
          <div class="micro-label">{t.currentSpeed}</div>
          <div class="mt-1 flex items-baseline gap-1">
            <span class="font-mono-num text-xl font-semibold">{fixed(speed, 1)}</span>
            <span class="font-mono-num text-[10px]" style="color: var(--ink-muted);">tok/s</span>
            {#if generating && speed !== undefined}<span class="font-mono-num text-[10px]" style="color: var(--ink-muted);">{t.estimated}</span>{/if}
          </div>
        </div>
        <div class="recessed-well rounded-lg p-3">
          <div class="micro-label normal-case">{t.ttft}</div>
          <div class="mt-1 flex items-baseline gap-1">
            <span class="font-mono-num text-xl font-semibold">{ttft === undefined ? '--' : fixed(ttft, 0)}</span>
            <span class="font-mono-num text-[10px]" style="color: var(--ink-muted);">ms</span>
          </div>
        </div>
        <div class="recessed-well rounded-lg p-3" title={t.notExposed}>
          <div class="micro-label">{t.l1Hit}</div>
          <div class="font-mono-num text-base font-semibold mt-1" style="color: var(--ink-muted);">--</div>
        </div>
        <div class="recessed-well rounded-lg p-3">
          <div class="micro-label normal-case">{t.tokensEmitted}</div>
          <div class="font-mono-num text-base font-semibold mt-1">{tokens === undefined ? '--' : grouped(tokens)}</div>
        </div>
      </div>

      <div class="pt-3.5 hairline-t space-y-3.5">
        <div class="flex items-center justify-between">
          <div class="micro-label">{t.runtimeParameters}</div>
          {#if overridden}
            <button type="button" class="text-[11px] font-mono-num underline" style="color: var(--ink-muted);" onclick={resetSampling}>{t.resetSampling}</button>
          {/if}
        </div>

        <div>
          <div class="flex justify-between text-xs font-mono-num mb-1">
            <label for="rail-temperature" style="color: var(--ink-secondary);">{t.temperature}</label>
            <span>{conversation.sampling.temperature === undefined ? t.engineDefault : conversation.sampling.temperature.toFixed(2)}</span>
          </div>
          <input id="rail-temperature" type="range" min="0" max="2" step="0.05" value={conversation.sampling.temperature ?? 0.7}
            oninput={(event) => (conversation.sampling.temperature = Number(event.currentTarget.value))} />
        </div>

        <div>
          <div class="flex justify-between text-xs font-mono-num mb-1">
            <label for="rail-top-p" style="color: var(--ink-secondary);">{t.topP}</label>
            <span>{conversation.sampling.topP === undefined ? t.engineDefault : conversation.sampling.topP.toFixed(2)}</span>
          </div>
          <input id="rail-top-p" type="range" min="0" max="1" step="0.05" value={conversation.sampling.topP ?? 0.9}
            oninput={(event) => (conversation.sampling.topP = Number(event.currentTarget.value))} />
        </div>

        <div class="flex items-center justify-between pt-1">
          <span class="text-xs" style="color: var(--ink-secondary);">{t.showReasoning}</span>
          <button type="button" class="btn-instrument px-2.5 py-1 rounded text-[11px] font-mono-num" aria-pressed={showReasoning}
            onclick={() => (showReasoning = !showReasoning)}>{showReasoning ? t.on : t.off}</button>
        </div>

        <div class="flex items-center justify-between gap-2">
          <label for="rail-reasoning" class="text-xs shrink-0" style="color: var(--ink-secondary);">{t.reasoningEffort}</label>
          <select id="rail-reasoning" class="field-control w-auto min-w-[140px]" value={reasoning}
            onchange={(event) => setReasoning(conversation.sampling, event.currentTarget.value)}>
            {#each reasoningModes as mode (mode)}
              <option value={mode}>{reasoningLabel(t, mode)}</option>
            {/each}
          </select>
        </div>
      </div>
    </div>

    <div class="surface-card rounded-xl p-4 text-xs space-y-2" style="color: var(--ink-secondary);">
      <div class="micro-label">{t.service}</div>
      <div class="flex items-center justify-between gap-2">
        <span class="font-mono-num truncate">{apiBase}</span>
        <button type="button" class="btn-instrument px-2 py-1 rounded text-[11px] shrink-0" onclick={() => copy(apiBase)}>{t.copy}</button>
      </div>
      <p class="leading-relaxed break-all" style="color: var(--ink-muted);">{t.enginePath} · {engine ?? '--'}</p>
      {#if lastTurn?.hit !== undefined}
        <p class="font-mono-num text-[11px]" style="color: var(--ink-muted);">{t.channelHit} {percent(lastTurn.hit)}</p>
      {/if}
    </div>
  </aside>
</section>
