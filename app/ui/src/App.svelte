<script lang="ts">
  import { onMount, setContext } from "svelte";
  import {
    createJob,
    fileUrl,
    formatBytes,
    getDisk,
    getDownload,
    getJobs,
    getModels,
    getPresets,
    getStages,
    listen,
    rerunJob,
    slimAll,
    VIEWS,
    type Disk,
    type Download,
    type Job,
    type Manifest,
    type ModelList,
    type Params,
    type Preset,
  } from "./lib/api";
  import logo from "./lib/logo.svg";
  import JobCard from "./lib/JobCard.svelte";
  import type { PlacedJoints } from "./lib/boneEditor";
  import type { PaintedWeights } from "./lib/weightBrush";
  import ClipLibrary from "./lib/ClipLibrary.svelte";
  import WeaponPanel from "./lib/WeaponPanel.svelte";
  import type { Grip } from "./lib/api";
  import Settings from "./lib/Settings.svelte";
  import Models from "./lib/Models.svelte";
  import Viewer, { type Light, type Mode } from "./lib/Viewer.svelte";
  import { preview } from "./lib/preview";

  let stages = $state<Manifest[]>([]);
  let jobs = $state<Job[]>([]);
  let params = $state<Params>({});
  let presets = $state<Preset[]>([]);
  let presetName = $state("");
  const preset = $derived(presets.find((p) => p.name === presetName) ?? null);
  let photos = $state<File[]>([]);
  // A job starts from photos, or from a description drawn into a picture first.
  let source = $state<"photos" | "text">("photos");
  let prompt = $state("");
  let photoSize = $state("");
  let clay = $state<File | null>(null);
  let coarse = $state<File | null>(null);
  let views = $state<Record<string, File>>({});
  let light = $state<Light>("soft");
  let viewer = $state<ReturnType<typeof Viewer> | null>(null);
  let disk = $state<Disk | null>(null);
  let confirmSlim = $state(false);
  let exportFormats = $state<Record<string, boolean>>({ obj: false, fbx: false, glb: false, godot: false, unity: false, unreal: false, stl: false, "3mf": false, parts_stl: false });
  let exportModel = $state("auto");
  let exportHeight = $state(1.7);
  let exportLods = $state(0);
  let exportCollision = $state("none");
  let dragging = $state(false);
  let sending = $state(false);
  let problem = $state("");
  let lost = $state("");
  let cannot = $state("");
  let selectedId = $state<string | null>(null);
  let mode = $state<Mode>("textured");
  let pick = $state<string | null>(null);
  let now = $state(Date.now());
  let review = $state(false);
  const canDescribe = $derived(stages.some((m) => m.name === "concept"));
  // The check box names the first place the job will stop: the drawn picture only for a description.
  const pauseLabel = $derived(
    stages.find((m) => m.pause && (source === "text" ? true : m.name !== "concept"))?.pause?.label ?? null,
  );
  // The picture stage's switch and description are set by the server from the job; its other settings only matter for a description.
  const settingStages = $derived(
    source === "text"
      ? stages.map((m) => (m.name === "concept" ? { ...m, settings: m.settings.filter((s) => s.key !== "enabled" && s.key !== "prompt") } : m))
      : stages.filter((m) => m.name !== "concept"),
  );
  const ready = $derived(source === "text" ? prompt.trim().length > 0 : photos.length > 0);

  const isImage = (file: File) => /^image\/(png|jpeg|webp)$/.test(file.type);
  const selected = $derived(jobs.find((j) => j.id === selectedId) ?? null);

  // What the selected job can show, best first: its models, then the images behind them.
  const choices = [
    { key: "face.mesh", label: "With face" },
    { key: "animate.mesh", label: "Animated" },
    { key: "hair.mesh", label: "With hair" },
    { key: "clothes.mesh", label: "With loose cloth" },
    { key: "rig.mesh", label: "Rigged model" },
    { key: "lowbake.mesh", label: "Game model" },
    { key: "rig.draft", label: "Skeleton to correct" },
    { key: "bake.mesh", label: "Final" },
    { key: "texture.mesh", label: "Textured" },
    { key: "parts.mesh", label: "Parts" },
    { key: "parts.game_mesh", label: "Game parts" },
    { key: "retopo.mesh", label: "Low-poly" },
    { key: "unwrap.mesh", label: "Low-poly UVs" },
    { key: "bridge.mesh", label: "Prepared" },
    { key: "geometry.mesh", label: "Full detail" },
    { key: "geometry.coarse_mesh", label: "Rough" },
    { key: "geometry.coarse_mesh_2", label: "Rough 2" },
    { key: "geometry.coarse_mesh_3", label: "Rough 3" },
    { key: "geometry.coarse_mesh_4", label: "Rough 4" },
    { key: "animate.clips", label: "Clips" },
    { key: "face.faces", label: "Face shapes" },
    { key: "hair.sheet", label: "Hair cards" },
    { key: "clothes.sheet", label: "Loose cloth" },
    { key: "rig.skeleton", label: "Skeleton" },
    { key: "rig.pose_test", label: "Pose test" },
    { key: "rig.tries", label: "All tries" },
    { key: "lowbake.comparison", label: "Detailed vs game model" },
    { key: "unwrap.layout", label: "UV layout" },
    { key: "enhance.reference", label: "Detail reference" },
    { key: "turnaround.sheet", label: "Turnaround" },
    { key: "cutout.cutout", label: "Cut-out" },
    { key: "pose.image", label: "Neutral pose" },
    { key: "concept.image", label: "Drawn picture" },
  ];
  const available = $derived.by(() => {
    const found: { key: string; label: string; file: string; image: boolean }[] = [];
    for (const c of choices) {
      const [stage, output] = c.key.split(".");
      const state = selected?.stages[stage];
      let file = state?.status === "done" || state?.status === "review" ? state.outputs[output] : undefined;
      let label = c.label;
      if (!file) {
        // Not made again yet: show what was there before the rerun.
        const before = selected?.previous?.stages[stage]?.outputs[output];
        if (!before?.startsWith(`${stage}/`)) continue;
        file = `previous/${before}`;
        label = `${c.label} (before)`;
      }
      const lower = file.toLowerCase();
      if (lower.endsWith(".glb")) found.push({ ...c, label, file, image: false });
      else if (/\.(png|jpe?g|webp)$/.test(lower)) found.push({ ...c, label, file, image: true });
    }
    const photo = selected?.params.geometry?.image ?? selected?.params.texture?.image;
    if (typeof photo === "string" && !photo.startsWith("concept/")) found.push({ key: "input.photo", label: "Photo", file: photo, image: true });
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
      available.find((c) => !c.image && c.key !== "geometry.mesh" && !c.key.startsWith("parts.")) ??
      available.find((c) => c.key === "enhance.reference") ??
      available.find((c) => c.key === "turnaround.sheet") ??
      available.find((c) => c.key === "cutout.cutout") ??
      available.find((c) => c.key === "concept.image") ??
      null,
  );
  const MODES = ["textured", "clay", "normals", "wireframe"] as const;
  const showsParts = $derived(shown?.key.startsWith("parts.") ?? false);
  const shownMode = $derived(mode === "parts" && !showsParts ? "textured" : mode);

  function choose(key: string) {
    if (key.startsWith("parts.") && !showsParts) mode = "parts"; // the pieces look like one model otherwise
    pick = key;
  }

  const canExport = $derived(
    !!selected && !["queued", "running", "review"].includes(selected.status) && !!(selected.stages.bake?.outputs.mesh ?? selected.stages.texture?.outputs.mesh) && stages.some((m) => m.name === "export"),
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
    const formats = Object.keys(exportFormats)
      .filter((f) => exportFormats[f] && (f !== "parts_stl" || selected?.stages.parts?.outputs.mesh))
      .join(",");
    if (!formats) return;
    problem = "";
    // The other export settings of the job, such as the print size, stay as they are.
    const kept = selected.params.export ?? {};
    try {
      upsert(await rerunJob(selected.id, "export", { export: { ...kept, formats, model: exportModel, height_m: Math.min(100, Math.max(0.01, Number(exportHeight) || 1.7)), lods: Number(exportLods), collision: exportCollision } }));
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  // The joints the user placed in this job before, and running its Rig step again with others.
  const joints = $derived.by((): PlacedJoints | null => {
    try {
      const given = selected?.params.rig?.joints;
      return typeof given === "string" && given ? JSON.parse(given) : null;
    } catch {
      return null;
    }
  });
  const paintedWeights = $derived.by((): PaintedWeights | null => {
    try {
      const given = selected?.params.rig?.painted;
      return typeof given === "string" && given ? JSON.parse(given) : null;
    } catch {
      return null;
    }
  });
  const canPlace = $derived(
    !!selected && !!shown && ["animate.mesh", "rig.mesh", "rig.draft"].includes(shown.key) && !shown.file.startsWith("previous/") && !["queued", "running", "review"].includes(selected.status),
  );

  async function rig(changes: Record<string, unknown>) {
    if (!selected) return;
    problem = "";
    // File wiring stays on the server; only send plain settings back.
    const files = stages.find((m) => m.name === "rig")?.settings.filter((s) => s.type === "path").map((s) => s.key) ?? [];
    const kept = Object.fromEntries(Object.entries(selected.params.rig ?? {}).filter(([key]) => !files.includes(key)));
    try {
      upsert(await rerunJob(selected.id, "rig", { rig: { ...kept, ...changes } }));
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }

  // The weapon in the hand: where the Rig step put it, as its result says.
  const canArm = $derived(!!selected && !!selected.stages.rig?.outputs.mesh && !["queued", "running", "review"].includes(selected.status));
  let grip = $state.raw<Grip | null>(null);
  let hasHands = $state(false); // only a two-legged character's skeleton has hands to hold with
  $effect(() => {
    const id = selected?.id;
    const made = selected?.stages.rig?.seconds;
    void selected?.stages.rig?.started; // read again after every run
    const held = selected?.params.rig?.weapon;
    grip = null;
    hasHands = false;
    if (!id || made == null) return;
    fetch(fileUrl(id, "rig/result.json"))
      .then((r) => (r.ok ? r.json() : null))
      .then((r) => {
        if (id !== selected?.id) return;
        grip = held ? (r?.metrics?.weapon_grip ?? null) : null;
        hasHands = r?.metrics?.humanoid === true;
      })
      .catch(() => {});
  });

  // The ready-made clips of the job, and running its Animate step again with others.
  const canAnimate = $derived(
    !!selected && !!selected.stages.rig?.outputs.mesh && stages.some((m) => m.name === "animate") && !["queued", "running", "review"].includes(selected.status),
  );
  const readyClips = $derived(
    String(selected?.params.animate?.library ?? "")
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean),
  );

  const ownClips = $derived(
    String(selected?.params.animate?.own ?? "")
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean),
  );

  async function animateWith(names: string[], words: boolean, mine: string[]) {
    if (!selected) return;
    problem = "";
    const files = stages.find((m) => m.name === "animate")?.settings.filter((s) => s.type === "path").map((s) => s.key) ?? [];
    const kept = Object.fromEntries(Object.entries(selected.params.animate ?? {}).filter(([key]) => !files.includes(key)));
    const model = words ? (kept.model === "library" ? "auto" : (kept.model ?? "auto")) : "library";
    try {
      upsert(await rerunJob(selected.id, "animate", { animate: { ...kept, enabled: true, library: names.join("; "), own: mine.join("; "), model } }));
      pick = "animate.mesh";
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
    // The most finished files first.
    return [...stages].reverse().flatMap((m) => {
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

  // The window in which models are chosen. It opens by itself until that was done once.
  let modelList = $state.raw<ModelList | null>(null);
  let choosing = $state(false);
  let download = $state.raw<Download | null>(null);

  async function readModels() {
    try {
      modelList = await getModels();
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }
  async function openModels() {
    await readModels();
    choosing = modelList !== null;
  }
  setContext("models", openModels);

  /** After a choice, or when a model has arrived: what can be used has changed. */
  function modelsChanged() {
    getStages().then((s) => (stages = s), () => {});
    readModels();
  }
  async function followDownload() {
    try {
      const before = download;
      download = await getDownload();
      if (before?.running && (!download.running || download.done !== before.done)) modelsChanged();
    } catch {
      // The line at the top of the page says that the server is gone.
    }
  }
  $effect(() => {
    if (!download?.running) return;
    const timer = setInterval(followDownload, 1000);
    return () => clearInterval(timer);
  });

  onMount(() => {
    getStages().then((s) => (stages = s), (e) => (problem = e.message));
    readModels().then(() => (choosing = modelList?.answered === false));
    followDownload();
    getPresets().then((p) => (presets = p), () => {});
    refreshDisk();
    refresh();
    const stop = listen(upsert, (id) => (jobs = jobs.filter((j) => j.id !== id)), refresh, (why) => (lost = why));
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
    if (!photos.length) photoSize = "";
    photos = [...photos, ...good];
  }

  async function start() {
    if (source === "text") return startFromText();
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

  async function startFromText() {
    sending = true;
    problem = "";
    try {
      // The server names the job after the description.
      const job = await createJob({ prompt: prompt.trim(), name: "", params, review });
      upsert(job);
      selectedId = job.id;
      pick = null;
      prompt = "";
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

  // So that the browser's tab says how things stand while the user does something else.
  const working = $derived(jobs.find((j) => j.status === "running"));
  const asking = $derived(jobs.some((j) => j.status === "review"));
  let finished = $state("");
  let wasWorking: string | null = null;
  $effect(() => {
    if (working) {
      wasWorking = working.id;
      finished = "";
    } else if (wasWorking) {
      const job = jobs.find((j) => j.id === wasWorking);
      wasWorking = null;
      finished = job?.status === "done" ? "Done" : job?.status === "failed" ? "Failed" : "";
    }
  });
  $effect(() => {
    const step = working && stages.findIndex((m) => working.stages[m.name]?.status === "running") + 1;
    const state = lost ? "No connection" : asking ? "Waiting for you" : working ? `Step ${step || 1} of ${stages.length}` : finished;
    document.title = state ? `${state} · Anazurie` : "Anazurie";
  });

  // Disk use changes when a job stops working; look again then.
  let busy = 0;
  $effect(() => {
    const count = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
    if (count < busy) refreshDisk();
    busy = count;
  });
</script>

{#if lost}<p class="lost" role="alert">{lost}</p>{/if}

{#if choosing && modelList}
  <Models
    list={modelList}
    {download}
    onsaved={(d) => {
      download = d;
      modelsChanged();
    }}
    onclose={() => (choosing = false)}
  />
{/if}

<div class="layout">
  <section class="left">
    <h1><img src={logo} alt="" />Anazurie <button type="button" class="models" onclick={openModels}>Models</button></h1>
    {#if download?.running}
      <p class="tip" role="status">
        Setting up {download.title}{download.waiting ? ", after the running job" : download.fraction != null ? `, ${Math.round(download.fraction * 100)} % of this file` : ""}. {download.left} left.
      </p>
    {:else if download?.failed.length}
      <p class="problem">{download.failed.map((f) => f.title).join(", ")} could not be set up. <button type="button" class="link" onclick={openModels}>See why</button></p>
    {/if}

    {#if canDescribe}
      <div class="group source" role="group" aria-label="Start from">
        <button type="button" class:on={source === "photos"} onclick={() => (source = "photos")}>From photos</button>
        <button type="button" class:on={source === "text"} onclick={() => (source = "text")}>From a description</button>
      </div>
    {/if}

    {#if source === "text"}
      <label class="describe">
        <span>Describe the object</span>
        <textarea
          bind:value={prompt}
          rows="4"
          maxlength="2000"
          placeholder="A bronze knight with a round shield and a red cape"
          onkeydown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && ready && !sending) start();
          }}
        ></textarea>
      </label>
      <p class="tip">A picture is drawn from this first, and the model is built from the picture. Say what it is, what it is made of and its colours. One object works best. Tick the check box below to see the picture before the model is made.</p>
    {:else}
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

    {#if photos.length === 1}
      {@const photo = photos[0]}
      <figure class="chosen">
        <div class="frame checker">
          {#key photo}
            <img
              use:preview={photo}
              alt={photo.name}
              onload={(e) => {
                const img = e.currentTarget as HTMLImageElement;
                photoSize = `${img.naturalWidth} × ${img.naturalHeight}`;
              }}
            />
          {/key}
        </div>
        <figcaption>
          <span class="name" title={photo.name}>{photo.name}</span>
          <span class="meta">{photoSize ? `${photoSize} · ` : ""}{formatBytes(photo.size)}</span>
          <button type="button" class="link" onclick={() => { photos = []; photoSize = ""; }}>Remove</button>
        </figcaption>
      </figure>
    {:else if photos.length > 1}
      <ul class="thumbs">
        {#each photos as photo (photo)}
          <li title={photo.name}>
            <div class="frame checker"><img use:preview={photo} alt={photo.name} /></div>
            <span>{photo.name}</span>
            <button type="button" class="remove" aria-label={`Remove ${photo.name}`} onclick={() => (photos = photos.filter((p) => p !== photo))}>✕</button>
          </li>
        {/each}
      </ul>
    {/if}

    <details class="extras">
      <summary>Optional extras (single photo only)</summary>
      <label>
        <span>Clay render or normal map of the same view</span>
        <input type="file" accept="image/png,image/jpeg,image/webp" disabled={photos.length > 1} onchange={(e) => (clay = e.currentTarget.files?.[0] ?? null)} />
        {#if clay}<img class="mini" use:preview={clay} alt="Clay render or normal map" />{/if}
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
          {#if views[v.key]}<img class="mini" use:preview={views[v.key]} alt={v.label} />{/if}
        </label>
      {/each}
    </details>
    {/if}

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

    <Settings stages={settingStages} bind:values={params} bind:cannot ownShape={source === "photos" && photos.length === 1 && !!coarse} />

    <div class="go">
    {#if cannot}<p class="problem">{cannot} cannot run yet; the notice above says why.</p>{/if}
    <button type="button" class="primary start" disabled={!ready || sending || !!cannot} onclick={start}>
      {sending ? "Sending…" : source === "photos" && photos.length > 1 ? `Make ${photos.length} models` : "Make model"}
    </button>
    {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
    </div>
  </section>

  <section class="middle">
    <div class="toolbar">
      <div class="group" role="group" aria-label="Model">
        {#each available as c (c.key)}
          <button type="button" class:on={shown?.key === c.key} onclick={() => choose(c.key)} title={c.key === "geometry.mesh" ? "Millions of triangles: slow to load" : ""}>{c.label}</button>
        {/each}
      </div>
      <div class="group" role="group" aria-label="Display" class:dim={shown?.image}>
        {#each showsParts ? (["parts", ...MODES] as const) : MODES as m}
          <button type="button" class:on={shownMode === m} title={m === "parts" ? "One colour for each part" : ""} onclick={() => (mode = m)}>{m[0].toUpperCase() + m.slice(1)}</button>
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
        <Viewer bind:this={viewer} url={shownUrl} mode={shownMode} {light}
          placed={joints}
          onplace={canPlace ? (made) => rig({ joints: made ? JSON.stringify(made) : "" }) : undefined}
          painted={paintedWeights}
          onpaint={canPlace ? (made) => rig({ painted: made ? JSON.stringify(made) : "" }) : undefined}
          {grip}
          ongrip={canPlace ? (made) => rig({ weapon_grip: made ? JSON.stringify(made) : "" }) : undefined}
          onperson={canPlace && selected?.params.rig?.body !== "person" ? () => rig({ body: "person", joints: "" }) : undefined}
        />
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
    {#if shown?.key === "hair.mesh"}
      <p class="tip">The rigged model with hair cards on chains of bones under the head; the model's own hair is drawn in a little under the cards and moves with them. The Animate step swings these bones after the body. Bones shows the chains.</p>
    {/if}
    {#if shown?.key === "hair.sheet"}
      <p class="tip">Top: the head with its cards from the front, the side, the back and three quarters, each chain of bones drawn in orange. Bottom: the hair found on the model, marked. Cards in the wrong place? Run Hair again with another seed, or more takes to choose from.</p>
    {/if}
    {#if shown?.key === "clothes.mesh"}
      <p class="tip">The rigged model with chains of bones hanging from the hips in its loose cloth (a skirt, a dress, coat tails), the cloth bound to them. The Animate step swings them after the body, keeping the cloth out of the legs. Bones shows the chains.</p>
    {/if}
    {#if shown?.key === "clothes.sheet"}
      <p class="tip">The model from the front, the side and the back, the cloth found tinted red and each chain of bones drawn in yellow. Trousers or a body suit tinted? Switch Loose cloth off for this model; the springs would tear them from the legs.</p>
    {/if}
    {#if shown?.key === "rig.mesh"}
      <p class="tip">The game model with its skeleton and skin weights inside the file. Bones draws the skeleton over it; the Skeleton and Pose test pictures show how the rig holds up. A joint in the wrong place? Place bones lets you drag it.</p>
    {/if}
    {#if shown?.key === "rig.draft"}
      <p class="tip">The best skeleton the Rig step could make, not good enough to use as it is. Press Place bones in the corner of the view and drag the joints to where they belong; after Apply the job goes on with your skeleton.</p>
    {/if}
    {#if shown?.key === "rig.skeleton"}
      <p class="tip">The skeleton over the model from the front, side and back. Each colour is the area one bone moves; where colours blend, two bones share the surface.</p>
    {/if}
    {#if shown?.key === "rig.tries"}
      <p class="tip">The skeletons of all tries, front and side. If another suits the model better than the used one, enter its number as Use try under Change settings, in Rig. The skeletons are not made again.</p>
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
    {#if shown?.key === "parts.mesh"}
      <p class="tip">The finished model in separate pieces, numbered from the largest. Point at a name to see that piece alone. The names are the model's guesses and often wrong. Not the split you wanted? Run Parts again with a new seed, or ask for another number under Change settings.</p>
    {/if}
    {#if shown?.key === "parts.game_mesh"}
      <p class="tip">The game model cut along the same borders. It has few triangles, so its edges are coarser, and very small parts can be missing. This model has no skeleton.</p>
    {/if}
    {#if shown?.key === "unwrap.mesh"}
      <p class="tip">The low-poly mesh with its UV layout, shown with a checker pattern. Where the squares stay square and the same size, a texture will sit on it without stretching. The colours change across the layout, so a sharp change of colour on the model is a seam.</p>
    {/if}
    {#if shown?.key === "cutout.cutout"}
      <p class="tip">Everything is built from this cut-out. If part of the object is missing or background was kept, use a cleaner photo, or one that already has a transparent background.</p>
    {/if}
    {#if shown?.key === "concept.image"}
      <p class="tip">Drawn from your description; everything after is built from this picture. Not what you meant? Use Try another picture while the job waits, or start again with different words.</p>
    {/if}
    {#if shown?.key === "turnaround.sheet"}
      <p class="tip">The object drawn from the front, left, back and right. Only the Pixal3D rough-shape model builds from these views. If one is wrong, the shape will be too: use Draw another turnaround while the job waits, or run the job again with a new Turnaround seed.</p>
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
    {#if canArm && hasHands && selected}
      <WeaponPanel job={selected} others={jobs} onchange={rig} />
    {/if}
    {#if canAnimate && selected}
      <ClipLibrary job={selected.id} chosen={readyClips} chosenOwn={ownClips} wordsToo={selected?.params.animate?.model !== "library"} onapply={animateWith} />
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
        {#if selected?.stages.parts?.outputs.mesh}
          <label title="One STL for each part, zipped, all in one size, for printing in pieces"><input type="checkbox" bind:checked={exportFormats.parts_stl} /> STL parts</label>
        {/if}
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
        <label title="Lighter copies of the model for an engine to show from further away, each with half the triangles of the one before. They keep the UVs, textures and skin weights. In FBX, GLB, Unity and Unreal; Godot makes its own.">
          Levels of detail
          <select bind:value={exportLods}>
            {#each [0, 1, 2, 3] as count (count)}<option value={count}>{count === 0 ? "None" : count}</option>{/each}
          </select>
        </label>
        <label title="Convex shapes around the model for an engine's physics, made by Hullyeah (part by part when the job was split into parts). In FBX, Godot, Unity and Unreal. Only for models without a skeleton: a moving character gets a capsule from the engine.">
          Collision
          <select bind:value={exportCollision}>
            <option value="none">None</option>
            <option value="hulls">Convex parts</option>
            <option value="hull">One hull</option>
          </select>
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
          <span class="ask">Delete the full-detail and rough meshes, and the earlier versions, of every finished job? The finished models stay.</span>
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
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 0 0 0.75rem;
    font-size: 1.25rem;
  }
  h1 .models {
    margin-left: auto;
    font-size: 0.86rem;
    font-weight: 500;
  }
  h1 img {
    width: 2rem;
    height: 2rem;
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
  .source {
    margin-bottom: 0.75rem;
  }
  .source button {
    flex: 1;
  }
  .describe {
    display: grid;
    gap: 0.35rem;
    font-size: 0.9rem;
    font-weight: 600;
  }
  .describe textarea {
    font: inherit;
    font-weight: normal;
    resize: vertical;
    min-height: 5rem;
    padding: 0.5rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    color: var(--text);
  }
  .describe textarea:focus {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }
  .checker {
    background: repeating-conic-gradient(#2b2e34 0% 25%, #1f2125 0% 50%) 0 0 / 16px 16px;
  }
  .frame {
    border-radius: var(--radius);
    overflow: hidden;
  }
  .frame img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .chosen {
    margin: 0 0 0.75rem;
  }
  .chosen .frame {
    height: 16rem;
    border: 1px solid var(--line);
  }
  .chosen figcaption {
    display: flex;
    align-items: baseline;
    gap: 0.5rem;
    margin-top: 0.35rem;
    font-size: 0.84rem;
  }
  .chosen .name {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .chosen .meta {
    color: var(--muted);
    white-space: nowrap;
  }
  .thumbs {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.5rem;
    list-style: none;
    margin: 0 0 0.75rem;
    padding: 0;
    font-size: 0.75rem;
  }
  .thumbs li {
    position: relative;
    display: grid;
    gap: 0.2rem;
    min-width: 0;
  }
  .thumbs .frame {
    aspect-ratio: 1;
    border: 1px solid var(--line);
  }
  .thumbs span {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--muted);
  }
  .thumbs .remove {
    position: absolute;
    top: 0.25rem;
    right: 0.25rem;
    padding: 0 0.35rem;
    line-height: 1.4;
    font-size: 0.75rem;
  }
  .extras .mini {
    width: 4rem;
    height: 4rem;
    object-fit: contain;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: #1b1d21;
  }
  .extras .side .mini {
    grid-column: 2;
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
  .lost {
    position: fixed;
    inset: 0 0 auto 0;
    z-index: 10;
    margin: 0;
    padding: 0.6rem 1rem;
    background: #7a2e26;
    color: #fff;
    text-align: center;
  }
  /* Always in sight, however long the settings above it are. */
  .go {
    position: sticky;
    bottom: 0;
    padding: 0.75rem 0 0.25rem;
    background: var(--bg);
  }
  .start {
    width: 100%;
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
    flex-wrap: wrap;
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
