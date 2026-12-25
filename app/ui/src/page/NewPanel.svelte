<script lang="ts">
  import { stepName } from "../lib/steps";
  import { useStudio } from "../lib/studio.svelte";
  import FormNotices from "./FormNotices.svelte";
  import Icon from "./Icon.svelte";
  import MakeBar from "./MakeBar.svelte";
  import Panel from "./Panel.svelte";
  import Switch from "./Switch.svelte";
  import { split, useUi } from "./ui.svelte";

  const studio = useStudio();
  const ui = useUi();
  const form = $derived(studio.form);
  const changed = $derived(form.changes.length);
  const running = $derived(form.running);
  const PLAIN = { name: "", title: "Standard", description: "Detailed and textured, no skeleton." };
  // Shorter words for the presets whose own description is long; all of it is one click away.
  const SHORT: Record<string, string> = {
    "low-poly": "Light, for games: 20,000 triangles.",
    "max-detail": "A million triangles, large files.",
    "game-character": "Low-poly, textured, with a skeleton.",
    "animated-character": "The same, with idle, walk and run.",
  };
  const presets = $derived([PLAIN, ...studio.presets]);
  const short = (p: { name: string; description: string }) => SHORT[p.name] ?? split(p.description)[0];
  let long = $state(false);
  const small = (name: string) => name[0].toLowerCase() + name.slice(1);
</script>

<Panel title="New model" width={320} beside={556}>
  <div class="parts">
    {#if studio.canDescribe}
      <div class="part">
        <span class="label" id="from">Start from</span>
        <div class="choices wide" role="group" aria-labelledby="from">
          <button type="button" aria-pressed={studio.source === "photos"} onclick={() => (studio.source = "photos")}>Photos</button>
          <button type="button" aria-pressed={studio.source === "text"} onclick={() => (studio.source = "text")}>A description</button>
        </div>
      </div>
    {/if}

    {#if studio.presets.length}
      <div class="part">
        <span class="label" id="outcome">What to make</span>
        <div class="presets" role="radiogroup" aria-labelledby="outcome">
          {#each presets as p (p.name)}
            {@const on = studio.presetName === p.name}
            <label class:on>
              <input type="radio" name="preset" checked={on} onchange={() => { long = false; studio.choosePreset(p.name); }} />
              <span class="what">{p.title}</span>
              <span class="help">{on && long ? p.description : short(p)}</span>
            </label>
          {/each}
        </div>
        {#if studio.presetChanged || (studio.preset && studio.preset.description !== short(studio.preset))}
          <p class="help more">
            {#if studio.preset && studio.preset.description !== short(studio.preset)}<button type="button" class="link" aria-expanded={long} onclick={() => (long = !long)}>{long ? "Less" : "More"} about {studio.preset.title}</button>{/if}
            {#if studio.presetChanged}<span>Changed by you. <button type="button" class="link" onclick={() => studio.choosePreset(studio.presetName)}>Reset</button></span>{/if}
          </p>
        {/if}
        {#if form.before}
          <p class="help" role="status">This took the place of your earlier settings. <button type="button" class="link" onclick={() => studio.undoPreset()}>Undo</button></p>
        {/if}
      </div>
    {/if}

    {#if studio.pauseLabel}
      <label class="pause">
        <span>{studio.pauseLabel}</span>
        <Switch checked={studio.review} onchange={(on) => (studio.review = on)} />
      </label>
    {/if}

    <div class="part">
      <button type="button" class="all" onclick={() => ui.settings()}>
        <Icon name="settings" />
        <span>All settings</span>
        <span class="count">{changed ? `${changed} changed` : "No changes"}</span>
        <Icon name="right" size={16} />
      </button>
      {#if running.length}<p class="help steps">Steps: {running.map((m, i) => (i ? small(stepName(m)) : stepName(m))).join(", ")}.</p>{/if}
    </div>

    <FormNotices {form} />
    {#if studio.downloadText}<p class="help" role="status">{studio.downloadText}</p>{/if}
  </div>
  {#snippet footer()}<MakeBar />{/snippet}
</Panel>

<style>
  .parts {
    display: grid;
    gap: 18px;
  }
  .part {
    display: grid;
    gap: 6px;
  }
  .label {
    font-weight: 600;
  }
  .presets {
    display: grid;
    margin: 0 -10px;
  }
  .presets label {
    display: grid;
    grid-template-columns: 16px minmax(0, 1fr);
    column-gap: 10px;
    padding: 5px 10px;
    border-radius: 6px;
    cursor: pointer;
  }
  .presets label:hover {
    background: var(--raised);
  }
  .presets label.on {
    background: var(--accent-soft);
  }
  .presets input {
    width: 16px;
    height: 16px;
    margin: 2px 0 0;
    accent-color: var(--accent);
  }
  .presets .what {
    font-weight: 500;
    line-height: 20px;
  }
  .presets .on .what {
    font-weight: 600;
  }
  .presets .help {
    grid-column: 2;
    line-height: 17px;
  }
  .presets .on .help {
    color: var(--text);
  }
  .more {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 14px;
  }
  .wide {
    display: flex;
  }
  .wide button {
    flex: 1;
  }
  .help {
    margin: 0;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
  }
  .pause {
    display: flex;
    align-items: start;
    justify-content: space-between;
    gap: 16px;
    cursor: pointer;
  }
  .all {
    display: flex;
    align-items: center;
    gap: 8px;
    min-height: 40px;
    padding: 6px 8px 6px 10px;
    text-align: left;
  }
  .count {
    flex: 1;
    color: var(--muted);
    font-weight: 400;
    text-align: right;
    white-space: nowrap;
  }
  /* In a low window only the chosen preset explains itself, so that everything here fits. */
  @media (max-height: 860px) {
    .parts {
      gap: 14px;
    }
    .presets label {
      padding-block: 3px;
    }
    .presets label:not(.on) .help,
    .steps {
      display: none;
    }
  }
</style>
