<script lang="ts">
  // The page, laid out like a light table: the model fills the window; one panel at a time beside it, the jobs as a strip below.
  import { dragged } from "../lib/files";
  import { useStudio } from "../lib/studio.svelte";
  import FilesPanel from "./FilesPanel.svelte";
  import Filmstrip from "./Filmstrip.svelte";
  import JobsPanel from "./JobsPanel.svelte";
  import MovePanel from "./MovePanel.svelte";
  import NewPanel from "./NewPanel.svelte";
  import Rail from "./Rail.svelte";
  import SettingsSheet from "./SettingsSheet.svelte";
  import Stage from "./Stage.svelte";
  import StepsPanel from "./StepsPanel.svelte";
  import Trays from "./Trays.svelte";
  import { provideUi, type Zone } from "./ui.svelte";
  import ViewPanel from "./ViewPanel.svelte";
  import "./page.css";

  const studio = useStudio();
  const ui = provideUi(studio);
  const actions = $derived(studio.selected ? studio.actionsFor(studio.selected.id) : null);

  // Without a job there is nothing for the other panels.
  $effect(() => {
    if (studio.loaded && !studio.jobs.length && ui.panel && ui.panel !== "new") ui.show("new", false);
  });

  function keys(e: KeyboardEvent) {
    if (e.key !== "Escape" || e.defaultPrevented || studio.choosing || ui.wanted || studio.viewer?.live.tool) return;
    if ((e.target as Element).closest?.("dialog, select") || !ui.panel) return;
    if (ui.sheet) ui.sheet = false;
    // Escape must not put a filled table away by accident.
    else if (ui.panel !== "new") ui.close();
  }

  // Files dropped anywhere are for the next model only while it is being put together; else they are for the open panel.
  let over: Element | null = null;
  function mark(next: Element | null) {
    if (next === over) return;
    over?.classList.remove("over");
    next?.classList.add("over");
    over = next;
  }
  const takes = () => !studio.choosing && !ui.wanted;
  function drag(e: DragEvent) {
    const kind = dragged(e.dataTransfer);
    if (!kind || !takes()) return;
    e.preventDefault();
    if (!ui.making) return;
    ui.dragging = kind;
    mark((e.target as Element).closest?.("[data-drop]") ?? null);
  }
  function leave(e: DragEvent) {
    if (e.relatedTarget) return;
    ui.dragging = null;
    mark(null);
  }
  function drop(e: DragEvent) {
    const files = [...(e.dataTransfer?.files ?? [])];
    const zone = (e.target as Element).closest?.<HTMLElement>("[data-drop]")?.dataset.drop as Zone | undefined;
    ui.dragging = null;
    mark(null);
    if (!files.length || !takes()) return;
    e.preventDefault();
    if (ui.making) ui.take(files, zone);
    else if (ui.panel === "move") give(files);
    else ui.message = { text: "Files for a new model go into New.", action: "Open New", go: () => ui.show("new") };
  }
  /** Hands files to the input of the clip library or the weapon, which check them themselves. */
  function give(files: File[]) {
    const input = document.querySelector<HTMLInputElement>(ui.moveTab === "clips" ? ".library .own input[type=file]" : ".weapon input[type=file]");
    const good = files.filter((f) => (ui.moveTab === "clips" ? /\.(fbx|glb|mp4|mov|webm|mkv|avi|m4v)$/i : /\.glb$/i).test(f.name));
    if (!input || input.disabled) return;
    if (!good.length) {
      ui.message = { text: ui.moveTab === "clips" ? "Clips are FBX or GLB files, or videos." : "A weapon is a GLB file." };
      return;
    }
    const data = new DataTransfer();
    for (const f of ui.moveTab === "clips" ? good : good.slice(0, 1)) data.items.add(f);
    ui.message = null;
    input.files = data.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }
  const modal = (dialog: HTMLDialogElement) => dialog.showModal();
  // What needs the user is said once, without taking the screen.
  const turn = $derived(studio.needsYou.length ? `Waiting for you: ${studio.needsYou.map((j) => j.name).join(", ")}.` : "");
</script>

<svelte:window onkeydown={keys} ondragenter={drag} ondragover={drag} ondragleave={leave} ondrop={drop} />

<div class="page">
  <Rail />
  <div class="slot" class:open={ui.panel}>
    {#if ui.panel === "new"}
      {#if ui.sheet}<SettingsSheet form={studio.form} />{:else}<NewPanel />{/if}
    {:else if actions}
      {#if ui.panel === "view"}<ViewPanel />
      {:else if ui.panel === "steps"}
        {#key actions}
          {#if ui.sheet && actions.canEdit}<SettingsSheet form={actions.form} {actions} />{:else}<StepsPanel {actions} />{/if}
        {/key}
      {:else if ui.panel === "files"}<FilesPanel />
      {:else if ui.panel === "move"}{#key actions}<MovePanel {actions} />{/key}
      {:else if ui.panel === "jobs"}<JobsPanel />{/if}
    {/if}
  </div>
  <main class:sheet={ui.sheet}>
    {#if ui.making || studio.mesh}<Trays />{/if}
    <Stage />
    {#if ui.message}
      <p class="message" role="status">
        {ui.message.text}
        {#if ui.message.action}<button type="button" onclick={ui.message.go}>{ui.message.action}</button>{/if}
        <button type="button" class="plain" onclick={() => (ui.message = null)}>Dismiss</button>
      </p>
    {/if}
  </main>
  <Filmstrip />
  <p class="aside-text" role="status">{turn}</p>
</div>

{#if ui.wanted}
  <dialog use:modal onclose={() => (ui.wanted = null)} aria-labelledby="drop-question">
    <p id="drop-question">Your changes in the 3D view are not applied. Going on drops them.</p>
    <button type="button" onclick={() => (ui.wanted = null)}>Stay</button>
    <button type="button" class="danger" onclick={() => { const go = ui.wanted!; ui.wanted = null; studio.viewer?.closeTool(); go(); }}>Drop them and go on</button>
  </dialog>
{/if}

<style>
  .page {
    position: relative;
    display: grid;
    grid-template: "rail slot main" minmax(0, 1fr) "rail film film" auto / 72px auto minmax(0, 1fr);
    height: 100%;
    background: var(--bg);
  }
  .page > :global(nav) {
    grid-area: rail;
  }
  .slot {
    grid-area: slot;
    min-height: 0;
  }
  .page > :global(.film) {
    grid-area: film;
  }
  /* The lit part of the table is behind what stands on it. */
  main {
    grid-area: main;
    position: relative;
    min-width: 0;
    min-height: 0;
    background: radial-gradient(closest-side at 50% 44%, var(--lit), var(--bg));
    overflow: hidden;
  }
  .message {
    position: absolute;
    left: 50%;
    bottom: 16px;
    z-index: 6;
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0;
    padding: 8px 8px 8px 16px;
    border: 1px solid var(--edge);
    border-radius: 8px;
    background: var(--panel);
    translate: -50% 0;
    white-space: nowrap;
  }
  dialog {
    width: min(400px, calc(100vw - 32px));
    padding: 20px;
    border: 1px solid var(--edge);
    border-radius: 8px;
    background: var(--panel);
    color: var(--text);
  }
  dialog::backdrop {
    background: var(--backdrop);
  }
  dialog p {
    margin: 0 0 16px;
    font-size: 15px;
  }
  dialog button {
    margin-right: 6px;
  }
  @media (max-width: 1080px) {
    .page {
      grid-template-columns: 64px auto minmax(0, 1fr);
    }
  }
  @media (max-width: 760px) {
    .page {
      grid-template: "main" minmax(0, 1fr) "slot" auto "film" auto "rail" auto / minmax(0, 1fr);
    }
    .slot.open {
      height: 44vh;
    }
  }
</style>
