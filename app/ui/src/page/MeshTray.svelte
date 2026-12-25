<script lang="ts">
  import { formatBytes } from "../lib/api";
  import { MESHES } from "../lib/files";
  import { useStudio } from "../lib/studio.svelte";
  import Confirm from "./Confirm.svelte";
  import { stay, useUi } from "./ui.svelte";

  // The user's own rough mesh in a dark case with a rim: nothing like the print next to it.
  let { active }: { active: boolean } = $props();
  const studio = useStudio();
  const ui = useUi();
  const mesh = $derived(studio.mesh);
  const several = $derived(studio.photos.length > 1);
  const lit = $derived(ui.dragging === "mesh" || ui.dragging === "unknown");
  let box = $state<HTMLElement>();
  let view = $state<{ front: () => void } | null>(null);

  function chosen(input: HTMLInputElement) {
    const files = [...(input.files ?? [])];
    input.value = "";
    if (files.length) stay(box, () => ui.take(files, "mesh"));
  }
</script>

<section class="mesh" bind:this={box} aria-labelledby="mesh-title">
  <header>
    <h3 id="mesh-title">Your own rough mesh</h3>
    {#if !mesh}<span>optional</span>{/if}
  </header>
  <div class="case" class:lit class:unused={several && mesh} data-drop="mesh">
    {#if mesh}
      {#await import("../lib/MeshPreview.svelte") then { default: MeshPreview }}
        <MeshPreview bind:this={view} file={mesh} disc spin {active} ontriangles={(n) => (studio.meshTriangles = n)} onproblem={(p) => (studio.meshProblem = p)} />
      {:catch}
        <p class="none">The preview could not be loaded. The file can still be sent.</p>
      {/await}
    {:else}
      <label class="file empty">
        <input type="file" accept={MESHES} onchange={(e) => chosen(e.currentTarget)} />
        <svg viewBox="0 0 120 96" width="120" height="96" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true">
          <ellipse cx="60" cy="80" rx="46" ry="11" fill="#1b1d21" />
          <path d="M60 10L36 34l8 30 16 12 16-12 8-30zM36 34l24 8 24-8M60 42v34M60 10v32M44 64l16-22 16 22" />
        </svg>
        <strong>Drop a 3D file here</strong>
        <span class="choose">Choose a 3D file</span>
        <span class="tips">It sets the shape, together with a photo. GLB, OBJ or PLY, facing the same way as the photo.</span>
      </label>
    {/if}
  </div>
  {#if mesh}
    <div class="facts">
      <strong title={mesh.name}>{mesh.name}</strong>
      {#if studio.meshTriangles}<span>{studio.meshTriangles.toLocaleString("en-GB")} triangles</span>{/if}
      <span>{formatBytes(mesh.size)}</span>
      <span class="ways">
        <label class="file link">Replace<span class="aside-text"> {mesh.name}</span><input type="file" accept={MESHES} onchange={(e) => chosen(e.currentTarget)} /></label>
        <button type="button" class="link" onclick={() => stay(box, () => studio.remove("mesh"))}>Remove<span class="aside-text"> {mesh.name}</span></button>
        {#if studio.meshTriangles}<button type="button" class="link" title="The mesh should face the same way as the photo" onclick={() => view?.front()}>From the front</button>{/if}
      </span>
    </div>
    {#if several}<p class="note">Not used with several photos. It is kept for when there is one.</p>{/if}
    <Confirm slot="mesh" />
  {/if}
  {#if studio.slotErrors.mesh}<p class="problem" role="alert">{studio.slotErrors.mesh}</p>{/if}
</section>

<style>
  .mesh {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
    min-height: 0;
  }
  .mesh:has(.empty) {
    min-height: 330px;
  }
  header {
    display: flex;
    align-items: baseline;
    gap: 14px;
    min-height: 24px;
  }
  h3 {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    line-height: 22px;
  }
  header span,
  .facts > span:not(.ways),
  .note {
    color: var(--muted);
  }
  .case {
    position: relative;
    flex: 1;
    min-height: 100px;
    border: 2px solid var(--edge);
    border-radius: 14px;
    background: var(--case);
    box-shadow:
      inset 0 0 0 5px #1b1c1f,
      inset 0 14px 26px rgb(0 0 0 / 0.8);
    overflow: hidden;
  }
  .case.lit {
    border-color: var(--accent);
  }
  .case:global(.over) {
    background: #22303f;
  }
  .unused :global(canvas) {
    opacity: 0.45;
  }
  .empty {
    display: grid;
    align-content: center;
    justify-items: center;
    gap: 8px;
    height: 100%;
    padding: 20px;
    border-radius: 12px;
    text-align: center;
  }
  .case .empty:has(input:focus-visible) {
    outline-offset: -6px;
  }
  .empty svg {
    color: #a9a39a;
    margin-bottom: 4px;
  }
  .empty strong {
    font-size: 16px;
    font-weight: 600;
    line-height: 22px;
  }
  .choose {
    margin: 4px 0;
    padding: 6px 14px;
    border: 1px solid var(--edge);
    border-radius: 6px;
    font-weight: 500;
  }
  .empty:hover .choose {
    border-color: var(--text);
  }
  .tips {
    max-width: 32ch;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
  }
  .none {
    padding: 20px;
    text-align: center;
  }
  .facts {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0 14px;
  }
  .facts strong {
    max-width: 100%;
    overflow: hidden;
    font-weight: 600;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .ways {
    flex-basis: 100%;
    display: flex;
    flex-wrap: wrap;
    gap: 0 14px;
  }
  .note,
  .problem {
    margin: 0;
    overflow-wrap: anywhere;
  }
  .problem {
    color: var(--danger);
  }
</style>
