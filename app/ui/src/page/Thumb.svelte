<script lang="ts">
  import type { JobActions } from "../lib/jobActions.svelte";
  // The small print of a job: its picture, or the first words of its description until there is one.
  let { actions, size = 56 }: { actions: JobActions; size?: number } = $props();
  const words = $derived(String(actions.job.params.concept?.prompt ?? actions.job.name));
</script>

<span class="thumb" style:width={`${size}px`} style:height={`${size}px`}>
  {#if actions.thumbnail}<img src={actions.thumbnail} alt="" loading="lazy" decoding="async" />{:else if size > 40}<span>{words}</span>{/if}
</span>

<style>
  .thumb {
    flex: none;
    display: block;
    border: 2px solid var(--paper);
    border-radius: 2px;
    background: var(--paper);
    overflow: hidden;
  }
  img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .thumb span {
    display: block;
    padding: 2px;
    color: var(--ink);
    font-size: 12px;
    font-stretch: 75%;
    font-weight: 500;
    line-height: 13px;
    overflow-wrap: anywhere;
  }
</style>
