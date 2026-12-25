<script lang="ts">
  import { fileUrl } from "../lib/api";
  import type { Result } from "../lib/results";
  import { useStudio } from "../lib/studio.svelte";
  import Panel from "./Panel.svelte";
  import { useUi } from "./ui.svelte";

  // Everything the job can show, by what it is for. The rough shapes share one row.
  const studio = useStudio();
  const ui = useUi();
  const isRough = (r: Result) => r.key.startsWith("geometry.coarse_mesh");
  const src = (r: Result) => fileUrl(studio.selected!.id, r.file);

  // Up and down go along the list and show at once, except what is slow to load.
  function keys(e: KeyboardEvent) {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (!step) return;
    const all = [...(e.currentTarget as HTMLElement).querySelectorAll<HTMLElement>("button")].filter((b) => b.offsetParent);
    const next = all[all.indexOf(e.target as HTMLElement) + step];
    if (!next) return;
    e.preventDefault();
    next.focus();
  }
</script>

{#snippet one(r: Result)}
  {@const on = studio.shown?.key === r.key}
  <button type="button" class="row" class:on aria-current={on ? "true" : undefined} onclick={() => ui.choose(r.key)}>
    {#if r.image}<img src={src(r)} alt="" loading="lazy" decoding="async" />{/if}
    <span>{r.name}</span>
    {#if r.slow}<small>slow to load</small>{/if}
  </button>
{/snippet}

<Panel title="View" width={280}>
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div onkeydown={keys}>
    {#each studio.resultGroups as group (group.key)}
      {@const rough = group.results.filter(isRough)}
      {#snippet list()}
        {#each group.results.filter((r) => rough.length < 2 || !isRough(r)) as r (r.key)}{@render one(r)}{/each}
        {#if rough.length > 1}
          <div class="row rough">
            <span id={`rough-${group.key}`}>Rough shape</span>
            <span class="choices" role="group" aria-labelledby={`rough-${group.key}`}>
              {#each rough as r, i (r.key)}<button type="button" aria-label={`Rough shape ${i + 1}`} aria-pressed={studio.shown?.key === r.key} onclick={() => ui.choose(r.key)}>{i + 1}</button>{/each}
            </span>
          </div>
        {/if}
      {/snippet}
      {#if group.key === "before"}
        <details open={studio.shown?.before}>
          <summary>{group.title} the last run</summary>
          {@render list()}
        </details>
      {:else}
        <section aria-label={group.title}>
          <h3>{group.title}</h3>
          {@render list()}
        </section>
      {/if}
    {:else}
      <p>Nothing to show yet. Results appear here as the steps finish.</p>
    {/each}
  </div>
</Panel>

<style>
  section,
  details {
    margin: 0 -10px 20px;
  }
  h3,
  summary {
    margin: 0 0 4px;
    padding: 2px 10px;
    font-size: 14px;
    font-weight: 600;
    line-height: 20px;
  }
  h3 {
    color: var(--muted);
    font-weight: 500;
  }
  summary {
    border-radius: 6px;
    color: var(--accent);
    cursor: pointer;
  }
  .row {
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    min-height: 36px;
    padding: 4px 10px;
    text-align: left;
  }
  button.row {
    border: 0;
    background: none;
  }
  section button.row:hover,
  details button.row:hover {
    background: var(--raised);
  }
  section button.row.on,
  details button.row.on {
    background: var(--accent-soft);
    font-weight: 600;
  }
  .row > span:first-of-type {
    flex: 1;
  }
  small {
    color: var(--muted);
    font-size: 13px;
    font-weight: 400;
  }
  img {
    width: 40px;
    height: 40px;
    border: 2px solid var(--paper);
    border-radius: 2px;
    background: var(--paper);
    object-fit: cover;
  }
  .rough button {
    min-width: 32px;
    padding: 5px 8px;
  }
  p {
    margin: 0;
    color: var(--muted);
  }
</style>
