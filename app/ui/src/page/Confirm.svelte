<script lang="ts">
  import { useStudio, type ExtraKey } from "../lib/studio.svelte";
  // A file that was chosen for another photo goes along only when the user says so.
  let { slot }: { slot: ExtraKey } = $props();
  const studio = useStudio();
</script>

{#if studio.photo && studio.needsConfirming(slot)}
  <div class="confirm" role="group" aria-label={`Use with ${studio.photo.name}?`}>
    <p>Use with {studio.photo.name}?</p>
    <span><button type="button" class="yes" onclick={() => studio.confirm(slot)}>Use it</button>
    <button type="button" onclick={() => studio.discard(slot)}>Remove</button></span>
  </div>
{/if}

<style>
  .confirm {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    padding: 10px 12px;
    border-radius: 6px;
    background: var(--paper);
    color: var(--ink);
  }
  p {
    flex: 1 1 100px;
    margin: 0;
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  span {
    display: flex;
    gap: 8px;
  }
  .confirm button {
    border-color: var(--ink-muted);
    background: none;
    color: var(--ink);
  }
  .confirm .yes {
    background: var(--ink);
    color: var(--paper);
  }
  .confirm button:focus-visible {
    outline-color: #1b4ea8;
  }
  .confirm button:hover {
    border-color: var(--ink);
  }
</style>
