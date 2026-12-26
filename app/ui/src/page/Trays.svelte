<script lang="ts">
  import { VIEWS } from "../lib/api";
  import { useStudio, type ExtraKey } from "../lib/studio.svelte";
  import MeshTray from "./MeshTray.svelte";
  import PhotoTray from "./PhotoTray.svelte";
  import SideFrame from "./SideFrame.svelte";
  import { useUi } from "./ui.svelte";

  // What the next model is made from, at full size, before anything is sent: the photo left, the mesh right.
  const studio = useStudio();
  const ui = useUi();
  const kept = $derived([...studio.photos.map((p) => p.name), ...studio.extras.map((e) => e.file.name)]);
  const used = $derived(studio.extras.some((e) => e.key !== "mesh"));
  // Places that cannot be filled now, or that would leave too little room for the photo, are not shown empty.
  const several = $derived(studio.photos.length > 1);
  const empties = $derived(!several && !ui.sheet);
  const filled = (key: ExtraKey) => studio.files(key).length > 0;
</script>

<div class="table" hidden={!ui.making}>
  {#if studio.source === "text"}
    <div class="sheet">
      <label for="prompt">Describe the object</label>
      <textarea
        id="prompt"
        bind:value={studio.prompt}
        maxlength="2000"
        placeholder="A bronze knight with a round shield and a red cape"
        aria-describedby="prompt-tip"
        onkeydown={(e) => {
          if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) ui.start();
        }}
      ></textarea>
      <p id="prompt-tip">A picture is drawn from this first, and the model is built from the picture. Say what it is, what it is made of and its colours. One object works best.</p>
      <p class="end"><span>{studio.review ? "You will see the picture before the model is made." : "Switch on the check on the left to see the picture before the model is made."}</span><span>{studio.prompt.length} of 2,000</span></p>
    </div>
    {#if kept.length}<p class="kept">{kept.join(", ")}: kept for when you start from photos again.</p>{/if}
  {:else}
    <div class="trays" class:several>
      <PhotoTray />
      <MeshTray active={ui.making} />
      {#if empties || used}
        <section class="sides" aria-labelledby="sides-title">
          <h3 id="sides-title">More pictures {#if empties}<span>optional</span>{/if}</h3>
          <div class="frames" class:used>
            {#each VIEWS as v (v.key)}{#if empties || filled(v.key) || studio.slotErrors[v.key]}<SideFrame slot={v.key} label={v.label} title={v.title} />{/if}{/each}
            {#if empties || filled("clay") || studio.slotErrors.clay}<SideFrame slot="clay" label="Clay render" title="Clay render or normal map, same view as the photo" />{/if}
          </div>
          {#if empties}<p>Other sides are for the texture; without them the back is made up. A clay render or normal map, in the same view as the photo, sharpens the detail.</p>{/if}
        </section>
      {:else if several && !ui.sheet}
        <p class="alone">With a single photo you can also add pictures of its other sides.</p>
      {/if}
    </div>
  {/if}
  <p class="notice" role="status">{studio.notice}</p>
</div>

<style>
  .table {
    container-type: inline-size;
    display: flex;
    flex-direction: column;
    height: 100%;
    padding: 20px 28px 16px;
    overflow-y: auto;
  }
  @media (max-width: 1080px) {
    .table {
      padding: 18px 20px 14px;
    }
  }
  .trays {
    flex: 1;
    display: grid;
    grid-template: "photo mesh" minmax(220px, 1fr) "sides sides" auto / minmax(0, 1.35fr) minmax(0, 1fr);
    gap: 20px 36px;
    min-height: min-content;
    max-height: 860px;
  }
  .trays > :global(.photo) {
    grid-area: photo;
  }
  .trays > :global(.mesh) {
    grid-area: mesh;
  }
  .sides {
    grid-area: sides;
  }
  h3 {
    margin: 0 0 10px;
    font-size: 14px;
    font-weight: 600;
    line-height: 20px;
  }
  h3 span {
    margin-left: 10px;
    color: var(--muted);
    font-weight: 400;
  }
  .frames {
    display: flex;
    flex-wrap: wrap;
    gap: 12px 10px;
    align-items: start;
  }
  .used {
    gap: 14px 18px;
  }
  .alone {
    grid-area: sides;
  }
  .sides p,
  .alone,
  .notice,
  .kept {
    margin: 10px 0 0;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
  }
  .notice {
    color: var(--text);
  }
  .notice:empty {
    display: none;
  }
  .sheet {
    display: flex;
    flex-direction: column;
    gap: 14px;
    width: min(100%, 720px);
    min-height: 300px;
    max-height: 520px;
    flex: 1;
    margin: auto;
    padding: 28px 32px;
    border-radius: 3px;
    background: var(--paper);
    box-shadow: var(--print-shadow);
    color: var(--ink);
  }
  .sheet label {
    font-size: 16px;
    font-weight: 600;
  }
  .sheet textarea {
    flex: 1;
    min-height: 90px;
    border-color: var(--ink-muted);
    background: #ffffff;
    color: var(--ink);
    font: inherit;
    font-size: 20px;
    line-height: 30px;
    resize: none;
  }
  .sheet textarea::placeholder {
    color: var(--ink-muted);
  }
  .sheet textarea:focus-visible {
    outline-color: #1b4ea8;
  }
  .sheet p {
    margin: 0;
    color: var(--ink-muted);
  }
  .end {
    display: flex;
    justify-content: space-between;
    gap: 16px;
    font-size: 13px;
  }
  .kept {
    text-align: center;
  }
  /* Side by side for as long as it goes: both files stay in sight without scrolling. */
  @container (max-width: 660px) {
    .trays {
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 20px;
    }
    .trays.several {
      grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr);
    }
  }
  @container (max-width: 420px) {
    .trays {
      grid-template: "photo" minmax(210px, 1fr) "mesh" minmax(210px, 1fr) "sides" auto / minmax(0, 1fr);
      gap: 18px;
    }
  }
</style>
