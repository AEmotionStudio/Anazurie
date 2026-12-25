<script lang="ts">
  import { useStudio } from "../lib/studio.svelte";
  import Icon from "./Icon.svelte";
  import Panel from "./Panel.svelte";
  import { useUi } from "./ui.svelte";

  // The finished model first, then other formats, then every file there is.
  const studio = useStudio();
  const ui = useUi();
  const job = $derived(studio.selected!);
  const actions = $derived(studio.actionsFor(job.id));
  const formats = $derived(studio.exportFormats);
  const exported = $derived(studio.downloads.filter((d) => d.stage === "export"));
  const steps = $derived([...new Set(studio.downloads.map((d) => d.title))].map((title) => ({ title, files: studio.downloads.filter((d) => d.title === title) })));
  const has = (...names: string[]) => names.some((n) => formats[n]);
  const rigged = $derived(!!job.stages.rig?.outputs.mesh);

  const GROUPS: { title: string; formats: [key: string, name: string, about: string][] }[] = [
    {
      title: "For a game engine",
      formats: [
        ["godot", "Godot", "Zip for Godot 4: GLB, clips that repeat named so that Godot loops them, and a note on importing."],
        ["unity", "Unity", "Zip for Unity: FBX, pictures arranged for Unity's materials, and a note on importing."],
        ["unreal", "Unreal", "Zip for Unreal Engine 5: FBX with Unreal's bone names, pictures arranged for Unreal, and a note on importing."],
      ],
    },
    {
      title: "For other programs",
      formats: [
        ["glb", "GLB", "At the height given, in metres, standing on the floor."],
        ["fbx", "FBX", "Colour and normal pictures inside; skeleton and clips when the model has them."],
        ["obj", "OBJ", "OBJ, MTL and texture files in one zip."],
      ],
    },
    {
      title: "For 3D printing",
      formats: [
        ["stl", "STL", "Shape only, from the full-detail mesh."],
        ["3mf", "3MF", "Shape only, from the full-detail mesh."],
        ["parts_stl", "STL parts", "One STL for each part, zipped, all in one size, for printing in pieces."],
      ],
    },
  ];
</script>

<Panel title="Files" width={360}>
  <section>
    {#if studio.best}
      <a class="best" href={studio.best.url}><Icon name="files" />{studio.best.label}</a>
      <p class="help">{studio.best.file.split("/").pop()}</p>
    {:else}<p class="help">There is no finished model yet.</p>{/if}
  </section>

  {#if exported.length}
    <section>
      <h3>Exported</h3>
      <ul>{#each exported as d (d.key)}<li><a href={d.url}>{d.name}</a></li>{/each}</ul>
    </section>
  {/if}

  <section>
    <h3>Make other formats</h3>
    {#if studio.canExport}
      {#each GROUPS as g (g.title)}
        <fieldset>
          <legend>{g.title}</legend>
          {#each g.formats as [key, name, about] (key)}
            {#if key !== "parts_stl" || studio.hasParts}
              <label class="format"><input type="checkbox" bind:checked={formats[key]} /><span>{name}</span></label>
              {#if formats[key]}<p class="help under">{about}</p>{/if}
            {/if}
          {/each}
          {#if g.title === "For 3D printing" && studio.pickable && !studio.hasParts}
            <p class="help">To print in pieces, separate the model into parts first: <button type="button" class="link" onclick={() => ui.pickParts()}>pick parts</button> by clicking on them.</p>
          {/if}
        </fieldset>
      {/each}
      {#if has("godot", "unity", "unreal", "glb", "fbx", "obj")}
        <div class="options">
          <label for="ex-model">Model</label>
          <select id="ex-model" bind:value={studio.exportModel}>
            <option value="auto">Most finished</option>
            <option value="game">Game model</option>
            <option value="detailed">Detailed model</option>
          </select>
          {#if has("godot", "unity", "unreal", "glb", "fbx")}
            <label for="ex-height">Height in metres</label>
            <input id="ex-height" type="number" min="0.01" max="100" step="0.05" bind:value={studio.exportHeight} />
          {/if}
          {#if has("unity", "unreal", "glb", "fbx")}
            <label for="ex-lods">Lighter copies</label>
            <select id="ex-lods" bind:value={studio.exportLods}>
              {#each [0, 1, 2, 3] as count (count)}<option value={count}>{count === 0 ? "None" : count}</option>{/each}
            </select>
            <p class="help">Levels of detail for an engine to show from further away, each with half the triangles of the one before.{formats.godot ? " Godot makes its own." : ""}</p>
          {/if}
          {#if has("godot", "unity", "unreal", "fbx") && !rigged}
            <label for="ex-collision">Collision</label>
            <select id="ex-collision" bind:value={studio.exportCollision}>
              <option value="none">None</option>
              <option value="hulls">Convex parts</option>
              <option value="hull">One hull</option>
            </select>
            <p class="help">Simple shapes around the model for an engine's physics.</p>
          {/if}
        </div>
      {/if}
      <button type="button" class="go" class:primary={!studio.best} disabled={!studio.exporting.length} onclick={() => studio.runExport()}>{studio.exporting.length ? `Export ${studio.exporting.length === 1 ? "this format" : `these ${studio.exporting.length} formats`}` : "Export"}</button>
      {#if !studio.exporting.length}<p class="help">Tick a format first.</p>{/if}
    {:else}
      <p class="help">{actions.active ? "Possible when the job is done." : actions.waitsForUser ? "Possible when the job is done. It waits for your answer below the model." : "Possible once the model has a texture."}</p>
    {/if}
    {#if studio.problem}<p class="problem" role="alert">{studio.problem}</p>{/if}
  </section>

  {#if steps.length}
    <details>
      <summary>All {studio.downloads.length} files</summary>
      {#each steps as s (s.title)}
        <h4>{s.title}</h4>
        <ul>{#each s.files as d (d.key)}<li><a href={d.url}>{d.name}</a></li>{/each}</ul>
      {/each}
    </details>
  {/if}
</Panel>

<style>
  section {
    margin-bottom: 26px;
  }
  h3 {
    margin: 0 0 8px;
    font-size: 15px;
    font-weight: 600;
    line-height: 20px;
  }
  h4 {
    margin: 12px 0 0;
    color: var(--muted);
    font-size: 13px;
    font-weight: 500;
  }
  .best {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    min-height: 44px;
    padding: 8px 14px;
    border-radius: 6px;
    background: var(--paper);
    color: var(--ink);
    font-size: 15px;
    font-weight: 600;
    text-decoration: none;
  }
  .best:hover {
    background: #ffffff;
  }
  .help {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
  }
  fieldset {
    margin: 0 0 12px;
    padding: 0;
    border: 0;
  }
  legend {
    padding: 0;
    color: var(--muted);
    font-size: 13px;
  }
  .format {
    display: flex;
    align-items: center;
    gap: 10px;
    min-height: 32px;
    cursor: pointer;
  }
  .under {
    margin: -2px 0 6px 26px;
  }
  .options {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 150px;
    gap: 8px 12px;
    align-items: center;
    margin-bottom: 14px;
    padding-top: 14px;
    border-top: 1px solid var(--line);
  }
  .options .help {
    grid-column: 1 / -1;
    margin: -4px 0 6px;
  }
  .go {
    width: 100%;
    min-height: 38px;
  }
  ul {
    margin: 0;
    padding: 0;
    list-style: none;
  }
  li a {
    display: block;
    padding: 5px 0;
    overflow-wrap: anywhere;
    text-decoration: none;
  }
  li a:hover {
    text-decoration: underline;
  }
  summary {
    padding: 4px 0;
    border-radius: 4px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
  }
  .problem {
    color: var(--danger);
  }
</style>
