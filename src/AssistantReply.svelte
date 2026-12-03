<script lang="ts">
  import { ArrowUpRight, ChevronRight, CircleAlert } from '@lucide/svelte'
  import { Button } from '$lib/components/ui/button/index.js'
  import AssistantText from './AssistantText.svelte'
  import type { Message } from './history'
  import type { Copy, Locale } from './i18n'
  import { formatTime, streamRate } from './metrics'

  let { message, streaming, t, locale, openSampling }: {
    message: Message; streaming: boolean; t: Copy; locale: Locale; openSampling: () => void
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

<div class="assistant-reply">
  <header class="reply-byline" title={message.modelName}>{message.modelName || t.roleModel}</header>

  {#if message.reasoning}
    <details class="reasoning">
      <summary>
        <ChevronRight size={14} aria-hidden="true" />
        <span>{thinking ? t.thinking : t.reasoning}</span>
        {#if thinking}<span class="thinking-dot" aria-hidden="true"></span>{/if}
      </summary>
      <!-- svelte-ignore a11y_no_noninteractive_tabindex (The scrollable transcript needs keyboard focus.) -->
      <div class="reasoning-copy" role="region" aria-label={t.reasoning} tabindex="0">{message.reasoning}</div>
    </details>
  {/if}

  {#if hasAnswer}
    <AssistantText text={message.text} live={streaming} />
  {:else if streaming && !thinking}
    <div class="message-wait" role="status">
      <span class="sr-only">{t.generating}</span>
      <span class="waiting-dots" aria-hidden="true"><span></span><span></span><span></span></span>
    </div>
  {/if}

  {#if status}
    <div class="reply-status" class:reply-warning={!message.unfinished}>
      {#if !message.unfinished}<CircleAlert size={15} strokeWidth={1.7} aria-hidden="true" />{/if}
      <span>{status}</span>
      {#if !message.unfinished}
        <Button size="xs" variant="ghost" class="reply-adjust" onclick={openSampling}>{t.adjustSampling}<ArrowUpRight size={13} aria-hidden="true" /></Button>
      {/if}
    </div>
  {/if}

  {#if message.usage && !streaming}
    {@const usage = message.usage}
    <dl class="reply-metrics" aria-label={t.replyMetrics}>
      <div><dt>{usage.firstAnswerMs !== undefined ? t.firstAnswer : t.firstToken}</dt><dd>{formatTime(usage.firstAnswerMs ?? usage.firstTokenMs)}</dd></div>
      <div title={t.rateHint}><dt>{t.rate}</dt><dd>{rate === undefined ? '—' : rate.toLocaleString(locale, { maximumFractionDigits: 1 }) + ' tok/s'}</dd></div>
      <div><dt>{t.completion}</dt><dd>{usage.completionTokens?.toLocaleString(locale) ?? '—'}</dd></div>
      <div><dt>{t.elapsed}</dt><dd>{formatTime(usage.elapsedMs)}</dd></div>
    </dl>
  {/if}
</div>
