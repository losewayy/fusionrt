<script lang="ts">
  import { ArrowUpRight, CircleAlert } from '@lucide/svelte'
  import AssistantText from './AssistantText.svelte'
  import type { Message } from './history'
  import type { Copy, Locale } from './i18n'
  import { formatTime, streamRate } from './metrics'

  let { message, streaming, t, locale, showReasoning = true, openSampling }: {
    message: Message
    streaming: boolean
    t: Copy
    locale: Locale
    showReasoning?: boolean
    openSampling: () => void
  } = $props()

  const hasAnswer = $derived(!!message.text.trim())
  const thinking = $derived(streaming && !hasAnswer && !!message.reasoning)
  const rate = $derived(message.usage ? streamRate(message.usage) : undefined)
  const status = $derived(
    streaming ? undefined :
    message.unfinished ? t.stopped :
    message.finishReason === 'length' ? (hasAnswer ? t.outputLimit : t.noAnswerAtLimit) :
    !hasAnswer ? (message.reasoning ? t.reasoningOnly : t.noAnswer) : undefined,
  )
</script>

<div class="space-y-2">
  <div class="flex items-center gap-2">
    <span class="micro-label" style="color: var(--accent);">FusionRT</span>
    <span class="font-mono-num text-[10px] truncate" style="color: var(--ink-muted);">{message.modelName || t.roleModel}</span>
  </div>

  {#if message.reasoning && showReasoning}
    <details class="reasoning-fold recessed-well rounded-lg px-3 py-2 text-xs" open={thinking}>
      <summary class="cursor-pointer font-mono-num select-none flex items-center gap-2" style="color: var(--ink-muted);">
        <span>{thinking ? t.thinking : t.reasoning}</span>
      </summary>
      <!-- svelte-ignore a11y_no_noninteractive_tabindex (The scrollable reasoning trace needs keyboard focus.) -->
      <div class="reasoning-copy mt-2" role="region" aria-label={t.reasoning} tabindex="0">{message.reasoning}</div>
    </details>
  {/if}

  {#if hasAnswer}
    <AssistantText text={message.text} live={streaming} />
  {:else if streaming && !thinking}
    <div class="message-wait flex items-center min-h-[24px]" role="status">
      <span class="sr-only">{t.generating}</span>
      <span class="waiting-dots" aria-hidden="true"><span></span><span></span><span></span></span>
    </div>
  {/if}

  {#if status}
    <div class="flex flex-wrap items-center gap-2 text-xs" style="color: {message.unfinished ? 'var(--ink-muted)' : 'var(--signal-amber)'};">
      {#if !message.unfinished}<CircleAlert size={14} strokeWidth={1.7} aria-hidden="true" />{/if}
      <span>{status}</span>
      {#if !message.unfinished}
        <button type="button" class="btn-instrument px-2 py-0.5 rounded text-[11px] flex items-center gap-1" onclick={openSampling}>
          {t.adjustSampling}<ArrowUpRight size={12} aria-hidden="true" />
        </button>
      {/if}
    </div>
  {/if}

  {#if message.usage && !streaming}
    {@const usage = message.usage}
    <dl class="flex flex-wrap gap-x-4 gap-y-1 pt-1 font-mono-num text-[10px]" style="color: var(--ink-muted);" aria-label={t.replyMetrics}>
      <div class="flex items-baseline gap-1">
        <dt>{usage.firstAnswerMs !== undefined ? t.firstAnswer : t.firstToken}</dt>
        <dd style="color: var(--ink-secondary);">{formatTime(usage.firstAnswerMs ?? usage.firstTokenMs)}</dd>
      </div>
      <div class="flex items-baseline gap-1" title={t.rateHint}>
        <dt>{t.rate}</dt>
        <dd style="color: var(--ink-secondary);">{rate === undefined ? '--' : rate.toLocaleString(locale, { maximumFractionDigits: 1 }) + ' tok/s'}</dd>
      </div>
      <div class="flex items-baseline gap-1">
        <dt>{t.completion}</dt>
        <dd style="color: var(--ink-secondary);">{usage.completionTokens?.toLocaleString(locale) ?? '--'}</dd>
      </div>
      <div class="flex items-baseline gap-1">
        <dt>{t.elapsed}</dt>
        <dd style="color: var(--ink-secondary);">{formatTime(usage.elapsedMs)}</dd>
      </div>
    </dl>
  {/if}
</div>
