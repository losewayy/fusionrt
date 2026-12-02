<script lang="ts">
  let {
    label, controls, value, min, max, direction, change,
  }: {
    label: string
    controls: string
    value: number
    min: number
    max: number
    direction: 1 | -1
    change: (value: number) => void
  } = $props()

  let drag: { pointer: number; x: number; width: number } | undefined

  function set(width: number) {
    change(Math.round(Math.max(min, Math.min(max, width))))
  }

  function start(event: PointerEvent) {
    if (event.button !== 0) return
    const handle = event.currentTarget as HTMLElement
    handle.setPointerCapture(event.pointerId)
    drag = { pointer: event.pointerId, x: event.clientX, width: value }
  }

  function move(event: PointerEvent) {
    if (drag?.pointer === event.pointerId) set(drag.width + (event.clientX - drag.x) * direction)
  }

  function finish(event: PointerEvent) {
    if (drag?.pointer === event.pointerId) drag = undefined
  }

  function key(event: KeyboardEvent) {
    const step = event.shiftKey ? 40 : 12
    if (event.key === 'Home') set(min)
    else if (event.key === 'End') set(max)
    else if (event.key === 'ArrowLeft') set(value - step * direction)
    else if (event.key === 'ArrowRight') set(value + step * direction)
    else return
    event.preventDefault()
  }
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions (A window splitter is a keyboard-focusable separator.) -->
<div class="resize-handle" role="separator" tabindex="0" aria-orientation="vertical"
  aria-label={label} aria-controls={controls} aria-valuemin={min} aria-valuemax={max} aria-valuenow={value}
  onpointerdown={start} onpointermove={move} onpointerup={finish} onlostpointercapture={finish} onkeydown={key}></div>
