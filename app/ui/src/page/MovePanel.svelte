<script lang="ts">
  import type { JobActions } from "../lib/jobActions.svelte";
  import ClipLibrary from "../lib/ClipLibrary.svelte";
  import { useStudio } from "../lib/studio.svelte";
  import WeaponPanel from "../lib/WeaponPanel.svelte";
  import Panel from "./Panel.svelte";
  import { useUi } from "./ui.svelte";

  // Clips for a model with a skeleton, and a weapon for its hand.
  let { actions }: { actions: JobActions } = $props();
  const studio = useStudio();
  const ui = useUi();
  const job = $derived(actions.job);
  const rigged = $derived(!!job.stages.rig?.outputs.mesh);
  const busy = $derived(actions.active || actions.waitsForUser);

  function place() {
    if (studio.viewer?.live.tools.includes("weapon")) return openIt();
    // The weapon can be moved only on a model that has it in the hand.
    const key = ["animate.mesh", "rig.mesh"].find((k) => studio.results.some((r) => r.key === k && !r.before));
    if (!key) return;
    ui.tool = "weapon";
    ui.show(null);
    ui.choose(key);
  }
  function openIt() {
    ui.show(null);
    studio.viewer?.openTool("weapon");
  }
</script>

<Panel title="Move" width={520}>
  {#if !rigged}
    <div class="none">
      {#if busy}
        <p>Clips and a weapon need a skeleton. If this job makes one, they can be chosen here when it is done.</p>
      {:else}
        <p>This model has no skeleton yet. With one it can walk, run and hold a weapon.</p>
        {#if actions.canEdit}<button type="button" onclick={() => ui.jobSettings("rig")}>Add a skeleton</button>{/if}
      {/if}
    </div>
  {:else if busy}
    <p class="none">The job is still at work. Clips and the weapon can be changed when it is done.</p>
  {:else}
    <div class="choices tabs" role="group" aria-label="Move">
      <button type="button" aria-pressed={ui.moveTab === "clips"} onclick={() => (ui.moveTab = "clips")}>Clips</button>
      <button type="button" aria-pressed={ui.moveTab === "weapon"} onclick={() => (ui.moveTab = "weapon")}>Weapon</button>
    </div>
    <div class="clips" hidden={ui.moveTab !== "clips"}>
      {#if studio.canAnimate}
        <ClipLibrary job={job.id} chosen={studio.readyClips} chosenOwn={studio.ownClips} wordsToo={studio.wordsToo} choice={actions.clips} onchoice={(c) => (actions.clips = c)} onapply={(ready, words, mine) => ui.leave(() => studio.animateWith(ready, words, mine))} />
      {:else}<p>Clips cannot be made on this computer yet.</p>{/if}
    </div>
    <div class="arm" hidden={ui.moveTab !== "weapon"}>
      {#if studio.canArm}
        <WeaponPanel {job} others={studio.jobs} onchange={(changes) => ui.leave(() => studio.rig(changes))} onplace={place} />
      {:else}<p>Only a two-legged character with hands can hold a weapon.</p>{/if}
    </div>
    {#if studio.problem}<p class="problem" role="alert">{studio.problem}</p>{/if}
  {/if}
</Panel>

<style>
  .none {
    margin: 0;
    color: var(--muted);
  }
  .none p {
    margin: 0 0 12px;
  }
  .tabs {
    margin-bottom: 14px;
  }
  .arm p,
  .clips p {
    color: var(--muted);
  }
  .problem {
    color: var(--danger);
  }
  /* The shared parts in the page's sizes and order: the clips first, the user's own files after them. */
  .clips :global(.library) {
    display: flex;
    flex-direction: column;
    margin: 0;
    font-size: 14px;
  }
  .clips :global(.library .own) {
    order: 2;
    margin: 20px 0 0;
    padding: 16px 0 0;
    border-top: 1px solid var(--line);
    border-bottom: 0;
  }
  .clips :global(.library .own .title) {
    flex: 1;
    order: -2;
    font-weight: 600;
  }
  .clips :global(.library .own .button) {
    order: -1;
    padding: 6px 12px;
    border-color: transparent;
    border-radius: 6px;
    background: var(--button);
    font-weight: 500;
  }
  .clips :global(.library .button:hover),
  .arm :global(.weapon .button:hover) {
    border-color: var(--edge);
  }
  .clips :global(.library .own .note) {
    flex-basis: 100%;
  }
  .clips :global(.library .note) {
    margin: 0 0 12px;
    font-size: 13px;
    line-height: 19px;
  }
  .clips :global(.library .bar) {
    gap: 8px;
    margin: 0 0 12px;
  }
  .clips :global(.library .bar input[type="search"]) {
    flex-basis: 100%;
  }
  .clips :global(.library .bar select) {
    flex: 1 1 140px;
    min-width: 0;
  }
  .clips :global(.library .bar label) {
    flex: 1 1 200px;
    color: var(--text);
  }
  .clips :global(.library .bar .facts) {
    font-size: 13px;
  }
  .clips :global(.library .body) {
    gap: 16px;
  }
  .clips :global(.library .body > ul) {
    height: clamp(200px, 100vh - 530px, 560px);
    max-height: none;
    columns: auto;
  }
  .clips :global(.library ul li) {
    min-height: 32px;
    padding: 0 6px;
  }
  .clips :global(.library ul li label) {
    flex: 1;
    gap: 10px;
  }
  .clips :global(.library ul li .name) {
    flex: 1;
    min-height: 32px;
    padding: 6px 0;
    border: 0;
    background: none;
    font-weight: 400;
  }
  .clips :global(.library li .facts) {
    font-size: 13px;
  }
  .clips :global(.library .remove) {
    border: 0;
    background: none;
  }
  .clips :global(.library video) {
    border: 5px solid var(--paper);
    border-radius: 2px;
  }
  .arm :global(.weapon) {
    gap: 10px 12px;
    margin: 0;
    font-size: 14px;
  }
  .arm :global(.weapon .title) {
    flex-basis: 100%;
    font-weight: 600;
  }
  .arm :global(.weapon .note) {
    flex-basis: 100%;
  }
  .arm :global(.weapon .button) {
    min-height: 34px;
    padding: 6px 12px;
    border-color: transparent;
    border-radius: 6px;
    background: var(--button);
    font-weight: 500;
  }
  @media (max-width: 1000px) {
    .clips :global(.library .body) {
      grid-template-columns: minmax(0, 1fr) 120px;
    }
  }
</style>
