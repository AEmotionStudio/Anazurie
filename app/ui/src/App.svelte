<script lang="ts">
  import { onMount } from "svelte";
  import {
    createJob,
    fileUrl,
    formatBytes,
    getDisk,
    getJobs,
    getPresets,
    getStages,
    listen,
    rerunJob,
    slimAll,
    VIEWS,
    type Disk,
    type Job,
    type Manifest,
    type Params,
    type Preset,
  } from "./lib/api";
  import JobCard from "./lib/JobCard.svelte";
  import Settings from "./lib/Settings.svelte";
  import Viewer, { type Light, type Mode } from "./lib/Viewer.svelte";

  let stages = $state<Manifest[]>([]);
  let jobs = $state<Job[]>([]);
  let params = $state<Params>({});
  let presets = $state<Preset[]>([]);
  let presetName = $state("");
  const preset = $derived(presets.find((p) => p.name === presetName) ?? null);
  let photos = $state<File[]>([]);
  let clay = $state<File | null>(null);
  let coarse = $state<File | null>(null);
  let views = $state<Record<string, File>>({});
  let light = $state<Light>("soft");
  let viewer = $state<ReturnType<typeof Viewer> | null>(null);
  let disk = $state<Disk | null>(null);
  let confirmSlim = $state(false);
  let exportFormats = $state<Record<string, boolean>>({ obj: false, fbx: false, glb: false, godot: false, unity: false, unreal: false, stl: false, "3mf": false });
  let exportModel = $state("auto");
  let exportHeight = $state(1.7);
  let dragging = $state(false);
  let sending = $state(false);
  let problem = $state("");
  let selectedId = $state<string | null>(null);
  let mode = $state<Mode>("textured");
  let pick = $state<string | null>(null);
  let now = $state(Date.now());
  let review = $state(false);
  const pauseLabel = $derived(stages.find((m) => m.pause)?.pause?.label ?? null);

  const isImage = (file: File) => /^image\/(png|jpeg|webp)$/.test(file.type);
  const selected = $derived(jobs.find((j) => j.id === selectedId) ?? null);

  // What the selected job can show, best first: its models, then the images behind them.
  const choices = [
    { key: "animate.mesh", label: "Animated" },
    { key: "rig.mesh", label: "Rigged model" },
    { key: "lowbake.mesh", label: "Game model" },
    { key: "bake.mesh", label: "Final" },
    { key: "texture.mesh", label: "Textured" },
    { key: "retopo.mesh", label: "Low-poly" },
    { key: "unwrap.mesh", label: "Low-poly UVs" },
    { key: "bridge.mesh", label: "Prepared" },
    { key: "geometry.mesh", label: "Full detail" },
    { key: "geometry.coarse_mesh", label: "Rough" },
    { key: "geometry.coarse_mesh_2", label: "Rough 2" },
    { key: "geometry.coarse_mesh_3", label: "Rough 3" },
    { key: "geometry.coarse_mesh_4", label: "Rough 4" },
    { key: "animate.clips", label: "Clips" },
    { key: "rig.skeleton", label: "Skeleton" },
    { key: "rig.pose_test", label: "Pose test" },
    { key: "lowbake.comparison", label: "Detailed vs game model" },
    { key: "unwrap.layout", label: "UV layout" },
    { key: "enhance.reference", label: "Detail reference" },
    { key: "cutout.cutout", label: "Cut-out" },
  ];
  const available = $derived.by(() => {
    const found: { key: string; label: string; file: string; image: boolean }[] = [];
    for (const c of choices) {
      const [stage, output] = c.key.split(".");
      const state = selected?.stages[stage];
      const file = state?.status === "done" || state?.status === "review" ? state.outputs[output] : undefined;
      if (!file) continue;
      const lower = file.toLowerCase();
      if (lower.endsWith(".glb")) found.push({ ...c, file, image: false });
      else if (/\.(png|jpe?g|webp)$/.test(lower)) found.push({ ...c, file, image: true });
    }
    const photo = selected?.params.geometry?.image ?? selected?.params.texture?.image;
    if (typeof photo === "string") found.push({ key: "input.photo", label: "Photo", file: photo, image: true });
    // Several rough shapes to choose from: number the first one too.
    if (found.some((c) => c.key === "geometry.coarse_mesh_2")) {
      const first = found.find((c) => c.key === "geometry.coarse_mesh");
      if (first) first.label = "Rough 1";
    }
    return found;
  });
  // While a job waits at its rough shapes, the one on screen is the one "continue" will use.
  const shapeChoice = $derived.by(() => {
    if (selected?.stages.geometry?.status !== "review") return null;
    if (!selected.stages.geometry.outputs.coarse_mesh_2) return null;
    const match = /^geometry\.coarse_mesh(?:_(\d))?$/.exec(shown?.key ?? "");
    const number = match ? Number(match[1] ?? 1) : 1;
    return { params: { geometry: { pick: number } } as Params, label: `shape ${number}` };
  });
  // By default: the best model that is quick to load, else the pictures made on the way while the job is still working.
  const shown = $derived(
    available.find((c) => c.key === pick) ??
      available.find((c) => !c.image && c.key !== "geometry.mesh") ??
      available.find((c) => c.key === "enhance.reference") ??
      available.find((c) => c.key === "cutout.cutout") ??
      null,
  );
  const canExport = $derived(
    !!selected && selected.status === "done" && !!(selected.stages.bake?.outputs.mesh ?? selected.stages.texture?.outputs.mesh) && stages.some((m) => m.name === "export"),
  );

  async function refreshDisk() {
    try {
      disk = await getDisk();
    } catch {
      disk = null;
    }
  }

  async function runExport() {
    if (!selected) return;
    const formats = Object.keys(exportFormats).filter((f) => exportFormats[f]).join(",");
    if (!formats) return;
    problem = "";
    try {
      upsert(await rerunJob(selected.id, "export", { export: { formats, model: exportModel, height_m: Math.min(100, Math.max(0.01, Number(exportHeight) || 1.7)) } }));
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  async function freeSpace() {
    confirmSlim = false;
    try {
      await slimAll();
      await refresh();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
    refreshDisk();
  }
  const shownUrl = $derived(selected && shown ? fileUrl(selected.id, shown.file) : null);
  const downloads = $derived.by(() => {
    if (!selected) return [];
    return stages.flatMap((m) => {
      const state = selected.stages[m.name];
      if (state?.status !== "done" && state?.status !== "review") return [];
      return Object.entries(state.outputs)
        .filter(([key]) => key !== "raw_mesh" && key !== "flat")
        .map(([key, file]) => ({ label: `${m.title}: ${file.split("/").pop()}`, url: fileUrl(selected.id, file, true), key: `${m.name}.${key}` }));
    });
  });

  function upsert(job: Job) {
    const index = jobs.findIndex((j) => j.id === job.id);
    if (index < 0) jobs = [job, ...jobs];
    else jobs[index] = job;
  }

  async function refresh() {
    try {
      jobs = await getJobs();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  onMount(() => {
    getStages().then((s) => (stages = s), (e) => (problem = e.message));
    getPresets().then((p) => (presets = p), () => {});
    refreshDisk();
    refresh();
    const stop = listen(upsert, (id) => (jobs = jobs.filter((j) => j.id !== id)), refresh);
    const tick = setInterval(() => (now = Date.now()), 1000);
    return () => {
      stop();
      clearInterval(tick);
    };
  });

  function addPhotos(files: Iterable<File>) {
    const good = [...files].filter(isImage);
    if (!good.length) {
      problem = "Only PNG, JPEG and WebP photos can be used.";
      return;
    }
    problem = "";
    photos = [...photos, ...good];
  }

  async function start() {
    sending = true;
    problem = "";
    const batch = photos;
    const single = batch.length === 1;
    try {
      for (const image of batch) {
        const job = await createJob({
          image,
          name: image.name.replace(/\.[^.]+$/, "").slice(0, 80) || "Untitled",
          params,
          review,
          clay: single ? clay : null,
          coarse: single ? coarse : null,
          views: single ? views : {},
        });
        upsert(job);
        // Show the first new job straight away, with whatever model it has so far.
        if (image === batch[0]) {
          selectedId = job.id;
          pick = null;
        }
        photos = photos.filter((p) => p !== image);
      }
      clay = null;
      coarse = null;
      views = {};
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    } finally {
      sending = false;
    }
  }

  $effect(() => {
    // Follow the newest job until the user picks one.
    if (!selectedId && jobs.length) selectedId = jobs[0].id;
    if (selectedId && !jobs.some((j) => j.id === selectedId)) selectedId = jobs[0]?.id ?? null;
  });

  // Disk use changes when a job stops working; look again then.
  let busy = 0;
  $effect(() => {
    const count = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
    if (count < busy) refreshDisk();
    busy = count;
  });
</script>

<div class="layout">
  <section class="left">
    <h1>3DStudio</h1>

    <label
      class="drop"
      class:dragging
      ondragover={(e) => {
        e.preventDefault();
        dragging = true;
      }}
      ondragleave={() => (dragging = false)}
      ondrop={(e) => {
        e.preventDefault();
        dragging = false;
        if (e.dataTransfer) addPhotos(e.dataTransfer.files);
      }}
    >
      <input
        type="file"
        accept="image/png,image/jpeg,image/webp"
        multiple
        onchange={(e) => {
          addPhotos(e.currentTarget.files ?? []);
          e.currentTarget.value = "";
        }}
      />
      <strong>Drop photos here</strong>
      <span>or click to choose. Each photo becomes one model.</span>
    </label>
    <p class="tip">Best results: one object, seen from the front, in flat even light. Shadows and highlights in the photo end up painted onto the model.</p>

    {#if photos.length}
      <ul class="photos">
        {#each photos as photo (photo)}
          <li>
            <span>{photo.name}</span>
            <button type="button" class="link" onclick={() => (photos = photos.filter((p) => p !== photo))}>Remove</button>
          </li>
        {/each}
      </ul>
    {/if}

    <details class="extras">
      <summary>Optional extras (single photo only)</summary>
      <label>
        <span>Clay render or normal map of the same view</span>
        <input type="file" accept="image/png,image/jpeg,image/webp" disabled={photos.length > 1} onchange={(e) => (clay = e.currentTarget.files?.[0] ?? null)} />
      </label>
      <label>
        <span>Your own rough mesh (GLB, OBJ, PLY)</span>
        <input type="file" accept=".glb,.obj,.ply" disabled={photos.length > 1} onchange={(e) => (coarse = e.currentTarget.files?.[0] ?? null)} />
      </label>
      <p class="tip inside">Photos of the other sides, for the texture. Without them the back is made up from the front photo.</p>
      {#each VIEWS as v (v.key)}
        <label class="side">
          <span>{v.label}</span>
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp"
            disabled={photos.length > 1}
            onchange={(e) => {
              const file = e.currentTarget.files?.[0];
              const next = { ...views };
              if (file) next[v.key] = file;
              else delete next[v.key];
              views = next;
            }}
          />
        </label>
      {/each}
    </details>

    {#if pauseLabel}
      <label class="check">
        <input type="checkbox" bind:checked={review} />
        <span>{pauseLabel}</span>
      </label>
    {/if}

    {#if presets.length}
      <label class="preset">
        <span>Preset</span>
        <select
          bind:value={presetName}
          onchange={() => {
            // A preset replaces whatever was changed by hand; it can be adjusted afterwards.
            params = structuredClone($state.snapshot(preset?.settings ?? {})) as Params;
          }}
        >
          <option value="">Standard</option>
          {#each presets as p (p.name)}
            <option value={p.name}>{p.title}</option>
          {/each}
        </select>
      </label>
      {#if preset?.description}<p class="tip">{preset.description}</p>{/if}
    {/if}

    <Settings {stages} bind:values={params} />

    <button type="button" class="primary start" disabled={!photos.length || sending} onclick={start}>
      {sending ? "Sending…" : photos.length > 1 ? `Make ${photos.length} models` : "Make model"}
    </button>
    {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
  </section>

  <section class="middle">
    <div class="toolbar">
      <div class="group" role="group" aria-label="Model">
        {#each available as c (c.key)}
          <button type="button" class:on={shown?.key === c.key} onclick={() => (pick = c.key)} title={c.key === "geometry.mesh" ? "Millions of triangles: slow to load" : ""}>{c.label}</button>
        {/each}
      </div>
      <div class="group" role="group" aria-label="Display" class:dim={shown?.image}>
        {#each ["textured", "clay", "normals", "wireframe"] as const as m}
          <button type="button" class:on={mode === m} onclick={() => (mode = m)}>{m[0].toUpperCase() + m.slice(1)}</button>
        {/each}
      </div>
      <div class="group" role="group" aria-label="View tools" class:dim={shown?.image || !shown}>
        <select bind:value={light} aria-label="Lighting" title="Lighting">
          <option value="soft">Soft light</option>
          <option value="side">Side light</option>
          <option value="front">Front light</option>
        </select>
        <button type="button" title="Download this view as a picture" onclick={() => viewer?.snapshot(selected?.name ?? "model")}>Picture</button>
        <button
          type="button"
          title="Record one full turn and download it as a video"
          onclick={async () => {
            if (viewer && !(await viewer.turntable(selected?.name ?? "model"))) problem = "This browser cannot record video from the viewer.";
          }}>Turntable</button
        >
      </div>
    </div>
    <div class="stage">
      {#if shown?.image && shownUrl}
        <div class="picture" class:checker={shown.key === "cutout.cutout"}><img src={shownUrl} alt={shown.label} /></div>
      {:else}
        <Viewer bind:this={viewer} url={shownUrl} {mode} {light} />
      {/if}
    </div>
    {#if shown?.key === "bake.mesh"}
      <p class="tip">The textured model with a normal map baked from the full-detail mesh. Switch to Clay to see the surface detail without the colours.</p>
    {/if}
    {#if shown?.key === "animate.mesh"}
      <p class="tip">The rigged model with its animation clips in one file. Pick a clip in the corner of the view to play it; Rest pose stops it. Looping clips stay on the spot unless that setting is off.</p>
    {/if}
    {#if shown?.key === "animate.clips"}
      <p class="tip">Six moments of every clip, one clip to a row. The motion is written for a person and fitted to this model, so look for feet through the floor, arms through the body and a cloak or weapon bending where it should not.</p>
    {/if}
    {#if shown?.key === "rig.mesh"}
      <p class="tip">The game model with its skeleton and skin weights inside the file. Bones draws the skeleton over it; the Skeleton and Pose test pictures show how the rig holds up.</p>
    {/if}
    {#if shown?.key === "rig.skeleton"}
      <p class="tip">The skeleton over the model from the front, side and back. Each colour is the area one bone moves; where colours blend, two bones share the surface.</p>
    {/if}
    {#if shown?.key === "rig.pose_test"}
      <p class="tip">The model bent into a test pose to show how the rig holds up. Red faces were stretched to more than twice their size or squashed. A few at the edge of a cloak are normal; red across a limb means that joint will look wrong when animated, and another seed may do better.</p>
    {/if}
    {#if shown?.key === "lowbake.mesh"}
      <p class="tip">The low-poly mesh carrying the colour, surface detail, metallic, roughness and occlusion of the detailed model. Switch to Wireframe to see how few triangles it has.</p>
    {/if}
    {#if shown?.key === "lowbake.comparison"}
      <p class="tip">Top: the detailed, textured model. Bottom: the game model, under the same light. They should differ only along the outline and where the low-poly mesh has smoothed a shape away.</p>
    {/if}
    {#if shown?.key === "retopo.mesh"}
      <p class="tip">The low-poly game mesh, not textured yet. Switch to Wireframe to see how its triangles are laid out.</p>
    {/if}
    {#if shown?.key === "unwrap.mesh"}
      <p class="tip">The low-poly mesh with its UV layout, shown with a checker pattern. Where the squares stay square and the same size, a texture will sit on it without stretching. The colours change across the layout, so a sharp change of colour on the model is a seam.</p>
    {/if}
    {#if shown?.key === "cutout.cutout"}
      <p class="tip">Everything is built from this cut-out. If part of the object is missing or background was kept, use a cleaner photo, or one that already has a transparent background.</p>
    {/if}
    {#if shown?.key === "enhance.reference"}
      <p class="tip">The detail pass follows this image. If it changed something that matters, such as the eyes or an emblem, run the job again with Enhance off or with a new Enhance seed.</p>
    {/if}
    {#if downloads.length}
      <p class="downloads">
        Download:
        {#each downloads as d (d.key)}<a href={d.url}>{d.label}</a>{/each}
      </p>
    {/if}
    {#if canExport}
      <p class="downloads export">
        Other formats:
        <label title="OBJ, MTL and texture files in one zip"><input type="checkbox" bind:checked={exportFormats.obj} /> OBJ</label>
        <label title="Colour and normal pictures embedded; skeleton and animation clips when the model has them"><input type="checkbox" bind:checked={exportFormats.fbx} /> FBX</label>
        <label title="At the height given, in metres, standing on the floor"><input type="checkbox" bind:checked={exportFormats.glb} /> GLB</label>
        <label title="Zip for Godot 4: GLB, clips that repeat named so that Godot loops them, and a note on importing"><input type="checkbox" bind:checked={exportFormats.godot} /> Godot</label>
        <label title="Zip for Unity: FBX, pictures arranged for Unity's materials, and a note on importing"><input type="checkbox" bind:checked={exportFormats.unity} /> Unity</label>
        <label title="Zip for Unreal Engine 5: FBX with Unreal's bone names, pictures arranged for Unreal, and a note on importing"><input type="checkbox" bind:checked={exportFormats.unreal} /> Unreal</label>
        <label title="Shape only, from the full-detail mesh, for 3D printing"><input type="checkbox" bind:checked={exportFormats.stl} /> STL</label>
        <label title="Shape only, from the full-detail mesh, for 3D printing"><input type="checkbox" bind:checked={exportFormats["3mf"]} /> 3MF</label>
        <label title="Which model to write. Most finished: animated, else rigged, else the game model, else the detailed model. STL and 3MF always use the full-detail mesh.">
          Model
          <select bind:value={exportModel}>
            <option value="auto">Most finished</option>
            <option value="game">Game model</option>
            <option value="detailed">Detailed model</option>
          </select>
        </label>
        <label title="How tall the model is in FBX, GLB and the engine packages. It stands on the floor.">
          Height (m) <input type="number" min="0.01" max="100" step="0.05" bind:value={exportHeight} />
        </label>
        <button type="button" disabled={!Object.values(exportFormats).some(Boolean)} onclick={runExport}>Export</button>
      </p>
    {/if}
  </section>

  <section class="right">
    <h2>Jobs</h2>
    {#if disk && jobs.length}
      <p class="disk">
        <span>{formatBytes(disk.total)} used{disk.free != null ? ` · ${formatBytes(disk.free)} free` : ""}</span>
        {#if confirmSlim}
          <span class="ask">Delete the full-detail and rough meshes of every finished job? The finished models stay.</span>
          <button type="button" class="danger" onclick={freeSpace}>Free space</button>
          <button type="button" onclick={() => (confirmSlim = false)}>Keep</button>
        {:else}
          <button type="button" class="link" onclick={() => (confirmSlim = true)}>Free space</button>
        {/if}
      </p>
    {/if}
    {#if !jobs.length}
      <p class="tip">Nothing yet. Jobs run one at a time, in the order you add them.</p>
    {/if}
    {#each jobs as job (job.id)}
      <JobCard
        {job}
        {stages}
        {now}
        bytes={disk?.jobs[job.id]}
        choice={shapeChoice?.params}
        choiceLabel={shapeChoice?.label}
        selected={job.id === selectedId}
        onselect={() => { selectedId = job.id; pick = null; }}
        onerror={(m) => (problem = m)}
        onchange={refreshDisk}
      />
    {/each}
  </section>
</div>

<style>
  .layout {
    display: grid;
    grid-template-columns: 22rem minmax(0, 1fr) 21rem;
    gap: 1rem;
    height: 100%;
    padding: 1rem;
  }
  section {
    min-height: 0;
    overflow-y: auto;
  }
  h1 {
    margin: 0 0 0.75rem;
    font-size: 1.25rem;
  }
  h2 {
    margin: 0 0 0.6rem;
    font-size: 1rem;
  }
  .drop {
    display: grid;
    gap: 0.2rem;
    place-items: center;
    padding: 1.6rem 1rem;
    border: 2px dashed var(--line);
    border-radius: var(--radius);
    text-align: center;
    color: var(--muted);
    cursor: pointer;
  }
  .drop strong {
    color: var(--text);
  }
  .drop.dragging,
  .drop:hover {
    border-color: var(--accent);
    background: var(--accent-soft);
  }
  .drop input {
    position: absolute;
    opacity: 0;
    width: 1px;
    height: 1px;
  }
  .drop:focus-within {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  .tip {
    margin: 0.5rem 0 0.75rem;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .photos {
    list-style: none;
    margin: 0 0 0.75rem;
    padding: 0;
    font-size: 0.86rem;
  }
  .photos li {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    padding: 0.15rem 0;
  }
  .photos span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .extras {
    margin-bottom: 0.5rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
  }
  .extras summary {
    padding: 0.55rem 0.75rem;
    cursor: pointer;
    font-weight: 600;
  }
  .extras label {
    display: grid;
    gap: 0.25rem;
    padding: 0 0.75rem 0.7rem;
    font-size: 0.84rem;
  }
  .extras .side {
    grid-template-columns: 5.5rem minmax(0, 1fr);
    align-items: center;
    padding-bottom: 0.4rem;
  }
  .tip.inside {
    margin: 0;
    padding: 0 0.75rem 0.5rem;
  }
  .disk {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem 0.6rem;
    margin: 0 0 0.6rem;
    font-size: 0.8rem;
    color: var(--muted);
  }
  .disk .ask {
    flex-basis: 100%;
    color: var(--text);
  }
  .export label {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
  }
  .export input[type="number"] {
    width: 4.5rem;
  }
  .export select,
  .export input[type="number"] {
    font: inherit;
    padding: 0.1rem 0.3rem;
  }
  .picture.checker {
    background: repeating-conic-gradient(#2b2e34 0% 25%, #1f2125 0% 50%) 0 0 / 24px 24px;
  }
  .check {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0.25rem 0 0.6rem;
    font-size: 0.9rem;
  }
  .preset {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.25rem 0 0.5rem;
    font-size: 0.9rem;
    font-weight: 600;
  }
  .preset select {
    flex: 1;
  }
  .start {
    width: 100%;
    margin-top: 0.75rem;
    padding: 0.6rem;
  }
  .problem {
    margin: 0.6rem 0 0;
    color: #ff9c92;
    font-size: 0.86rem;
    overflow-wrap: anywhere;
  }
  .middle {
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    overflow: hidden;
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
  }
  .group {
    display: flex;
    gap: 0.3rem;
  }
  .group button.on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .stage {
    flex: 1;
    min-height: 0;
  }
  .picture {
    display: grid;
    place-items: center;
    width: 100%;
    height: 100%;
    min-height: 320px;
    border-radius: var(--radius);
    background: #1b1d21;
    overflow: hidden;
  }
  .picture {
    position: relative;
  }
  .picture img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .group.dim {
    opacity: 0.4;
    pointer-events: none;
  }
  .downloads {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem 1rem;
    margin: 0;
    font-size: 0.84rem;
    color: var(--muted);
  }
  .right :global(.card + .card) {
    margin-top: 0.6rem;
  }
  @media (max-width: 1100px) {
    .layout {
      grid-template-columns: 1fr;
      height: auto;
    }
    section {
      overflow: visible;
    }
    .stage {
      height: 60vh;
      flex: none;
    }
  }
</style>
