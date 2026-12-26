<script lang="ts">
  import { formatBytes } from "../lib/api";
  import { PICTURES } from "../lib/files";
  import { preview } from "../lib/preview";
  import { useStudio, type ExtraKey } from "../lib/studio.svelte";
  import Confirm from "./Confirm.svelte";
  import Icon from "./Icon.svelte";
  import { stay, useUi } from "./ui.svelte";

  // A small print for one more picture. Empty it is only a place to drop on; filled it says what is in it.
  let { slot, label, title = label }: { slot: ExtraKey; label: string; title?: string } = $props();
  const studio = useStudio();
  const ui = useUi();
  let box = $state<HTMLElement>();
  const file = $derived(studio.files(slot)[0] ?? null);
  const several = $derived(studio.photos.length > 1);
  function chosen(input: HTMLInputElement) {
    const files = [...(input.files ?? [])];
    input.value = "";
    if (files.length) stay(box, () => ui.take(files, slot));
  }
</script>

<div class="place-for" bind:this={box}>
{#if file}
  <div class="filled" class:several data-drop={slot}>
    <img use:preview={{ file, onbad: (bad) => studio.unreadable(slot, bad) }} alt={`${title}: ${file.name}`} />
    <div class="text">
      <strong>{label}</strong>
      <span class="name" title={file.name}>{file.name}</span>
      <span class="size">{several ? "Not used with several photos" : formatBytes(file.size)}</span>
      <span class="ways">
        <label class="file link">Replace<span class="aside-text"> {title}</span><input type="file" accept={PICTURES} onchange={(e) => chosen(e.currentTarget)} /></label>
        <button type="button" class="link" onclick={() => stay(box, () => studio.remove(slot))}>Remove<span class="aside-text"> {title}</span></button>
      </span>
    </div>
    <div class="ask"><Confirm {slot} /></div>
  </div>
{:else}
  <label class="file empty" {title} data-drop={slot}>
    <span class="place"><Icon name="plus" /></span>
    <span>{label}</span>
    <input type="file" accept={PICTURES} aria-label={title} disabled={several} onchange={(e) => chosen(e.currentTarget)} />
  </label>
{/if}
</div>
{#if studio.slotErrors[slot]}<p class="problem" role="alert">{studio.slotErrors[slot]}</p>{/if}

<style>
  .place-for {
    min-width: 0;
  }
  .empty {
    display: grid;
    justify-items: start;
    gap: 5px;
    width: 72px;
    border-radius: 3px;
    color: var(--muted);
    font-size: 13px;
    line-height: 16px;
    white-space: nowrap;
  }
  .place {
    display: grid;
    place-items: center;
    width: 64px;
    height: 44px;
    border: 1px solid var(--edge);
    border-radius: 2px;
  }
  .empty:hover,
  .empty:global(.over) {
    color: var(--text);
  }
  .empty:hover .place,
  .empty:global(.over) .place {
    border-color: var(--paper);
    background: var(--raised);
  }
  .empty:has(input:disabled) {
    cursor: not-allowed;
  }
  .filled {
    display: grid;
    grid-template-columns: 72px minmax(0, 1fr);
    gap: 0 10px;
    width: 218px;
    font-size: 13px;
    line-height: 17px;
  }
  .filled:global(.over) img {
    outline: 2px solid var(--accent);
  }
  img {
    width: 72px;
    height: 72px;
    border: 3px solid var(--paper);
    border-radius: 2px;
    background: var(--paper);
    object-fit: contain;
  }
  .several img {
    opacity: 0.45;
  }
  .text {
    display: grid;
    align-content: start;
    min-width: 0;
  }
  strong {
    font-weight: 600;
  }
  .name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .size {
    color: var(--muted);
  }
  .ways {
    display: flex;
    gap: 12px;
  }
  .ask {
    grid-column: 1 / -1;
  }
  .ask :global(.confirm) {
    margin-top: 8px;
  }
  .ask :global(.confirm p) {
    flex-basis: 100%;
  }
  .problem {
    flex-basis: 100%;
    margin: 0;
    color: var(--danger);
    overflow-wrap: anywhere;
  }
</style>
