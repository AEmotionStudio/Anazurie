<script lang="ts">
  import { useStudio } from "../lib/studio.svelte";
  import type { Mode } from "../lib/viewing";
  import Icon from "./Icon.svelte";

  // How to look at the model. What is shown is chosen below it and in the View panel.
  const studio = useStudio();
  const NAMES: Record<Mode, string> = { textured: "Colour", clay: "Clay", normals: "Normals", wireframe: "Wireframe", parts: "Parts" };
  const live = $derived(studio.viewer?.live);
  const ready = $derived(live?.phase === "ready" && !live.recording);
</script>

<div class="bar" role="toolbar" aria-label="How to look at it">
  {#if studio.shown?.image && studio.shownUrl}
    <a href={studio.shownUrl} target="_blank" rel="noreferrer"><Icon name="open" size={18} />Open at full size</a>
  {:else if studio.shown}
    <div class="choices" role="group" aria-label="Surface">
      {#each studio.modes as m (m)}<button type="button" aria-pressed={studio.shownMode === m} onclick={() => (studio.mode = m)}>{NAMES[m]}</button>{/each}
    </div>
    <span class="gap"></span>
    <select aria-label="Light" title="Light" bind:value={studio.light}>
      <option value="soft">Soft light</option>
      <option value="side">Side light</option>
      <option value="front">Front light</option>
    </select>
    <button type="button" class="plain" disabled={!ready} title="Save this view as a picture" onclick={() => studio.savePicture()}><Icon name="camera" size={18} /><span>Picture</span></button>
    <button type="button" class="plain" disabled={!ready} title="Record one full turn as a video" onclick={() => studio.saveTurntable()}><Icon name="turn" size={18} /><span>{live?.recording ? "Recording" : "Turntable"}</span></button>
  {/if}
</div>

<style>
  .bar {
    display: flex;
    align-items: center;
    gap: 6px;
    min-height: 56px;
    padding: 10px 16px;
  }
  .gap {
    flex: 1;
  }
  .bar button,
  a {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  a {
    min-height: 34px;
    margin-left: auto;
    text-decoration: none;
    font-weight: 500;
  }
  a:hover {
    text-decoration: underline;
  }
  .bar button.plain:disabled {
    border-color: transparent;
  }
  .bar select {
    width: auto;
    min-width: 104px;
    border-color: transparent;
    background-color: transparent;
    font-weight: 500;
  }
  .bar select:hover {
    background-color: var(--raised);
  }
  @container (max-width: 640px) {
    .bar button.plain span {
      display: none;
    }
    .bar :global(.choices button) {
      padding-inline: 8px;
    }
  }
  @container (max-width: 480px) {
    .bar {
      flex-wrap: wrap;
      gap: 4px;
      padding: 8px;
    }
    .choices {
      flex: 1 0 100%;
    }
    .choices button {
      flex: 1;
      justify-content: center;
    }
  }
</style>
