<script lang="ts">
  import { onMount } from "svelte";
  import { createJob, fileUrl, getJobs, getPresets, getStages, listen, type Job, type Manifest, type Params, type Preset } from "./lib/api";
  import JobCard from "./lib/JobCard.svelte";
  import Settings from "./lib/Settings.svelte";
  import Viewer, { type Mode } from "./lib/Viewer.svelte";

  let stages = $state<Manifest[]>([]);
  let jobs = $state<Job[]>([]);
  let params = $state<Params>({});
  let presets = $state<Preset[]>([]);
  let presetName = $state("");
  const preset = $derived(presets.find((p) => p.name === presetName) ?? null);
  let photos = $state<File[]>([]);
  let clay = $state<File | null>(null);
  let coarse = $state<File | null>(null);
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
    { key: "bake.mesh", label: "Final" },
    { key: "texture.mesh", label: "Textured" },
    { key: "bridge.mesh", label: "Prepared" },
    { key: "geometry.mesh", label: "Full detail" },
    { key: "geometry.coarse_mesh", label: "Rough" },
    { key: "enhance.reference", label: "Detail reference" },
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
    return found;
  });
  // By default: the best model that is quick to load, else the detail reference while the job is still working.
  const shown = $derived(
    available.find((c) => c.key === pick) ??
      available.find((c) => !c.image && c.key !== "geometry.mesh") ??
      available.find((c) => c.key === "enhance.reference") ??
      null,
  );
  const shownUrl = $derived(selected && shown ? fileUrl(selected.id, shown.file) : null);
  const downloads = $derived.by(() => {
    if (!selected) return [];
    return stages.flatMap((m) => {
      const state = selected.stages[m.name];
      if (state?.status !== "done" && state?.status !== "review") return [];
      return Object.entries(state.outputs)
        .filter(([key]) => key !== "raw_mesh")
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
          review: review && !(single && coarse),
          clay: single ? clay : null,
          coarse: single ? coarse : null,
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
    </div>
    <div class="stage">
      {#if shown?.image && shownUrl}
        <div class="picture"><img src={shownUrl} alt={shown.label} /></div>
      {:else}
        <Viewer url={shownUrl} {mode} />
      {/if}
    </div>
    {#if shown?.key === "bake.mesh"}
      <p class="tip">The textured model with a normal map baked from the full-detail mesh. Switch to Clay to see the surface detail without the colours.</p>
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
  </section>

  <section class="right">
    <h2>Jobs</h2>
    {#if !jobs.length}
      <p class="tip">Nothing yet. Jobs run one at a time, in the order you add them.</p>
    {/if}
    {#each jobs as job (job.id)}
      <JobCard {job} {stages} {now} selected={job.id === selectedId} onselect={() => { selectedId = job.id; pick = null; }} onerror={(m) => (problem = m)} />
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
  .picture img {
    max-width: 100%;
    max-height: 100%;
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
