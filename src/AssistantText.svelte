<script lang="ts">
  import DOMPurify from 'dompurify'
  import { marked } from 'marked'

  let { text, live }: { text: string; live: boolean } = $props()
  const html = $derived(live ? '' : DOMPurify.sanitize(marked.parse(text, { async: false }), {
    ALLOWED_TAGS: ['p', 'strong', 'em', 'del', 'pre', 'code', 'a', 'ol', 'ul', 'li', 'blockquote',
      'table', 'thead', 'tbody', 'tr', 'td', 'th', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'br', 'hr'],
    ALLOWED_ATTR: ['href', 'title', 'start'],
    ALLOW_DATA_ATTR: false,
  }))
</script>

{#if live}
  <p class="message-text">{text}</p>
{:else}
  <div class="message-text markdown">{@html html}</div>
{/if}
