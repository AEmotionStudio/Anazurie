<script lang="ts">
  import type { SettingsForm } from "../lib/settings.svelte";
  import { useStudio } from "../lib/studio.svelte";
  // What would stop a job with these settings, and what can be done about it.
  let { form }: { form: SettingsForm } = $props();
  const studio = useStudio();
</script>

{#if form.gaps.length}
  <div class="notice" role="status">
    <p><strong>A job with these settings cannot run.</strong></p>
    <ul>
      {#each form.gaps as gap (gap.stage)}
        <li><strong>{gap.title}:</strong> {gap.why}</li>
      {/each}
    </ul>
    <button type="button" onclick={studio.openModels}>Choose models</button>
  </div>
{/if}
{#if form.mismatch}
  <div class="notice" role="status">
    <p>{form.mismatchText}</p>
    {#if form.mismatch === "missing"}
      <button type="button" onclick={() => form.drawViews(true)}>Switch Four views on</button>
    {:else}
      {#if form.mismatch === "unused"}<button type="button" onclick={() => form.usePixal3d()}>Use Pixal3D</button>{/if}
      <button type="button" onclick={() => form.drawViews(false)}>Switch Four views off</button>
    {/if}
  </div>
{/if}

<style>
  .notice {
    margin-bottom: 16px;
    padding: 12px 14px;
    border: 1px solid var(--edge);
    border-radius: 6px;
  }
  p,
  ul {
    margin: 0 0 8px;
  }
  ul {
    padding-left: 16px;
    color: var(--muted);
  }
  li strong {
    color: var(--text);
  }
  button {
    margin-right: 6px;
  }
</style>
