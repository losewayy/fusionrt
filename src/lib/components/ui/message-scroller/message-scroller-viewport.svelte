<script lang="ts">
	import { MessageScroller as MessageScrollerPrimitive, useMessageScroller } from "@shadcn-svelte/primitives/message-scroller";
	import { cn } from "$lib/utils.js";

	let {
		class: className,
		ref = $bindable(null),
		onwheel,
		...restProps
	}: MessageScrollerPrimitive.ViewportProps = $props();

	const { scrollToEnd } = useMessageScroller();

	export function followIfAtBottom() {
		if (ref && ref.scrollHeight - ref.clientHeight - ref.scrollTop <= 8) {
			scrollToEnd({ behavior: "instant" });
		}
	}
</script>

<MessageScrollerPrimitive.Viewport
	bind:ref
	data-slot="message-scroller-viewport"
	onwheel={(event) => {
		onwheel?.(event);
		if (!event.defaultPrevented && event.deltaY > 0) followIfAtBottom();
	}}
	class={cn(
		"size-full min-h-0 min-w-0 scroll-fade-b scrollbar-thin scrollbar-gutter-stable overflow-y-auto overscroll-contain contain-content data-autoscrolling:scrollbar-thumb-transparent data-autoscrolling:scrollbar-track-transparent data-pending-scroll:invisible",
		className
	)}
	{...restProps}
/>
