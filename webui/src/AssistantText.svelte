<script lang="ts">
  import { renderReply, renderReplyMath } from './markdown'

  let { text, live }: { text: string; live: boolean } = $props()
  let reply = $state<HTMLDivElement>()
  const html = $derived(live ? '' : renderReply(text))

  $effect(() => {
    if (html && reply) void renderReplyMath(reply)
  })
</script>

{#if live}
  <p class="message-text">{text}</p>
{:else}
  <div class="message-text markdown" bind:this={reply}>{@html html}</div>
{/if}
