<script lang="ts">
  import { useStudio } from "../lib/studio.svelte";
  import type { Tool } from "../lib/viewing";
  import Icon from "./Icon.svelte";
  import { useUi } from "./ui.svelte";

  // Clips, bones and the tools that correct a skeleton, for a model that has one.
  const studio = useStudio();
  const ui = useUi();
  const live = $derived(studio.viewer?.live);
  let open = $state(false);
  let box = $state<HTMLDivElement>();
  const TOOLS: Record<Tool, [string, string]> = {
    bones: ["Place bones", "Drag the joints to where they belong"],
    weights: ["Paint weights", "Say how strongly each bone moves the skin"],
    weapon: ["Place weapon", "Move, turn and size it in the hand"],
    parts: ["Pick parts", "Click on a part to make it a piece of its own"],
  };
  function start(tool: Tool) {
    open = false;
    ui.show(null);
    studio.viewer?.openTool(tool);
  }
  $effect(() => {
    if (open) box?.querySelector<HTMLElement>(".menu button")?.focus();
  });
</script>

<svelte:window onpointerdown={(e) => { if (open && !box?.contains(e.target as Node)) open = false; }} />

{#if live?.rigged}
  {#if live.clips.length > 3}
    <select aria-label="Clip" title="Clip" value={live.playing} onchange={(e) => studio.viewer?.play(Number(e.currentTarget.value))}>
      <option value={-1}>Rest pose</option>
      {#each live.clips as name, i (i)}<option value={i}>{name}</option>{/each}
    </select>
  {:else if live.clips.length}
    <div class="choices" role="group" aria-label="Clip">
      <button type="button" aria-pressed={live.playing === -1} onclick={() => studio.viewer?.play(-1)}>Rest pose</button>
      {#each live.clips as name, i (i)}<button type="button" aria-pressed={live.playing === i} onclick={() => studio.viewer?.play(i)}>{name}</button>{/each}
    </div>
  {/if}
  <button type="button" class="plain bones" class:on={live.bones} aria-pressed={live.bones} title="Draw the skeleton over the model" onclick={() => studio.viewer?.toggleBones()}>Bones</button>
  {#if live.tools.length}
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div class="correct" bind:this={box} onkeydown={(e) => { if (open && e.key === "Escape") { e.stopPropagation(); open = false; box?.querySelector("button")?.focus(); } }}>
      <button type="button" class="plain" aria-expanded={open} onclick={() => (open = !open)}>Correct the rig<Icon name="down" size={16} /></button>
      {#if open}
        <div class="menu" role="group" aria-label="Correct the rig">
          {#each live.tools as t (t)}<button type="button" onclick={() => start(t)}><strong>{TOOLS[t][0]}</strong><span>{TOOLS[t][1]}</span></button>{/each}
        </div>
      {/if}
    </div>
  {/if}
{/if}

<style>
  select {
    width: auto;
    max-width: 200px;
  }
  .bones.on {
    background: var(--accent-soft);
  }
  .correct {
    position: relative;
  }
  .correct > button {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .menu {
    position: absolute;
    right: 0;
    bottom: calc(100% + 6px);
    z-index: 5;
    display: grid;
    width: 290px;
    padding: 6px;
    border: 1px solid var(--edge);
    border-radius: 8px;
    background: var(--panel);
    box-shadow: 0 12px 32px rgb(0 0 0 / 0.45);
  }
  .menu button {
    display: grid;
    padding: 8px 10px;
    border: 0;
    background: none;
    text-align: left;
  }
  .menu button:hover {
    background: var(--raised);
  }
  .menu strong {
    font-weight: 600;
  }
  .menu span {
    color: var(--muted);
    font-size: 13px;
    font-weight: 400;
  }
</style>
