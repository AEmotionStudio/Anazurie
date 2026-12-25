<script lang="ts">
  import { untrack, type Snippet } from "svelte";
  import Icon from "./Icon.svelte";
  import { useUi } from "./ui.svelte";

  // The one panel beside the rail. The view next to it takes what is left of the width.
  let {
    title,
    width = 320,
    beside = 420,
    children,
    footer,
    head,
    tool,
    onclose,
    closeLabel = "Close",
  }: { title: string; width?: number; beside?: number; children: Snippet; footer?: Snippet; head?: Snippet; tool?: Snippet; onclose?: () => void; closeLabel?: string } = $props();
  const ui = useUi();
  const id = $props.id();
  let heading: HTMLHeadingElement;
  $effect(() => {
    if (untrack(() => ui.touched)) heading.focus({ preventScroll: true });
  });
</script>

<section class="panel" aria-labelledby={id} style:--wide={`${width}px`} style:--beside={`${beside}px`}>
  <header>
    <h2 {id} data-heading tabindex="-1" bind:this={heading} {title}>{title}</h2>
    {#if tool}{@render tool()}{/if}
    <button type="button" class="plain close" title={closeLabel} aria-label={closeLabel} onclick={() => (onclose ?? (() => ui.close()))()}><Icon name="close" /></button>
  </header>
  {#if head}{@render head()}{/if}
  <div class="body">{@render children()}</div>
  {#if footer}<footer>{@render footer()}</footer>{/if}
</section>

<style>
  .panel {
    display: flex;
    flex-direction: column;
    width: min(var(--wide), max(280px, 100vw - 64px - var(--beside)));
    height: 100%;
    min-height: 0;
    background: var(--panel);
    animation: come 0.16s ease-out;
  }
  @keyframes come {
    from {
      translate: -10px 0;
    }
  }
  header {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 14px 10px 10px 20px;
  }
  h2 {
    flex: 1;
    min-width: 0;
    margin: 0;
    overflow: hidden;
    font-size: 19px;
    font-weight: 600;
    line-height: 26px;
    letter-spacing: -0.005em;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .close {
    padding: 6px;
    color: var(--muted);
  }
  .body {
    flex: 1;
    min-height: 0;
    padding: 6px 20px 20px;
    overflow-y: auto;
  }
  footer {
    padding: 14px 20px 18px;
    border-top: 1px solid var(--line);
  }
  @media (max-width: 760px) {
    .panel {
      width: 100%;
    }
  }
</style>
