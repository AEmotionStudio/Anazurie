<script lang="ts">
  import { onMount } from "svelte";
  // A question in the place where it came up.
  let { text, yes, no = "Keep", onyes, onno }: { text: string; yes: string; no?: string; onyes: () => void; onno: () => void } = $props();
  let box: HTMLDivElement;
  onMount(() => box.querySelector<HTMLElement>("button:last-child")?.focus());
</script>

<div class="ask" bind:this={box} role="group" aria-label={text}>
  <p>{text}</p>
  <button type="button" class="danger" onclick={onyes}>{yes}</button>
  <button type="button" class="plain" onclick={onno} onkeydown={(e) => { if (e.key === "Escape") { e.stopPropagation(); onno(); } }}>{no}</button>
</div>

<style>
  .ask {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    padding: 12px;
    border-radius: 6px;
    background: var(--field);
  }
  p {
    flex-basis: 100%;
    margin: 0;
  }
</style>
