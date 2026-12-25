<script lang="ts">
  import { getContext } from "svelte";
  import { onDestroy, onMount } from "svelte";
  import { addOwnClips, fileUrl, getLibrary, getOwnClips, libraryVideo, removeOwnClip, type LibraryClip, type OwnClipFile } from "./api";
  import type { ClipChoice } from "./jobActions.svelte";

  // `chosen` and `chosenOwn`: the ready-made clips and the files of the user's own that the job has now; `wordsToo`: whether
  // the clips written in words are made as well. `choice`: what was ticked instead and is not applied yet. `onapply` runs
  // the Animate step again with it. `job`: the job, whose skeleton says which clips fit.
  let {
    job,
    chosen,
    chosenOwn,
    wordsToo,
    choice,
    onchoice,
    onapply,
  }: {
    job: string;
    chosen: string[];
    chosenOwn: string[];
    wordsToo: boolean;
    choice: ClipChoice | null;
    onchoice: (choice: ClipChoice | null) => void;
    onapply: (names: string[], wordsToo: boolean, own: string[]) => void;
  } = $props();
  const chooseModels = getContext<() => void>("models");

  let clips = $state<LibraryClip[] | null>(null);
  let search = $state("");
  let tag = $state("");
  let shown = $state<LibraryClip | null>(null);
  let mine = $state<OwnClipFile[]>([]);
  let adding = $state(false);
  // Files that arrive after this was closed are in the job, but must not be ticked for the job open by then.
  let closed = false;
  onDestroy(() => (closed = true));
  let problem = $state("");
  /** Which explanation is shown in full. */
  let full = $state({ own: false, library: false });
  let body = $state<LibraryClip["kind"]>("person");
  // Any animal's clips fit any body that is not a person's, by its shape; these are what each was made for.
  const BODIES: [LibraryClip["kind"], string][] = [
    ["person", "For people"],
    ["four-legged", "For four-legged animals (fox, horse)"],
    ["bird", "For birds"],
    ["dragon", "For dragons"],
    ["two-legged beast", "For two-legged beasts with a tail (kaiju)"],
    ["fish", "For fish (shark)"],
    ["snake", "For snakes"],
    ["spider", "For spiders"],
  ];
  // What is ticked is kept outside, with the job, so that it is still there after a look at another job.
  const ticked = $derived(choice?.ready ?? chosen);
  const mineTicked = $derived(choice?.mine ?? chosenOwn);
  const words = $derived(choice?.words ?? wordsToo);
  const same = (a: string[], b: string[]) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());
  const changed = $derived(!same(ticked, chosen) || !same(mineTicked, chosenOwn) || words !== wordsToo);
  function tick(part: Partial<ClipChoice>) {
    const next = { ready: ticked, mine: mineTicked, words, ...part };
    onchoice(same(next.ready, chosen) && same(next.mine, chosenOwn) && next.words === wordsToo ? null : next);
  }
  const flip = (list: string[], name: string) => (list.includes(name) ? list.filter((n) => n !== name) : [...list, name]);

  onMount(() => {
    getLibrary().then((r) => (clips = r.clips), () => (clips = []));
  });
  // A skeleton the Rig step found not to be a person's takes the animals' clips; the Animate step leaves out the others.
  $effect(() => {
    const id = job;
    problem = "";
    getOwnClips(id).then(
      (r) => {
        if (id === job) mine = r.files;
      },
      () => {},
    );
    fetch(fileUrl(id, "rig/result.json"))
      .then((r) => (r.ok ? r.json() : null))
      .then((r) => {
        if (id === job) body = r?.metrics?.body === "limbless" ? "snake" : r?.metrics?.humanoid === false ? "four-legged" : "person";
      })
      .catch(() => {});
  });

  const tags = $derived([...new Set((clips ?? []).filter((c) => c.kind === body).flatMap((c) => c.tags))].sort());
  const plain = (s: string) => s.toLowerCase().replace(/[_-]+/g, " ");
  const found = $derived(
    (clips ?? []).filter((c) => c.kind === body && (!tag || c.tags.includes(tag)) && plain(`${c.name} ${c.tags.join(" ")}`).includes(plain(search.trim()))),
  );
  const count = $derived(ticked.length + mineTicked.length);
  // In clips, not files: every animation in a file of the user's own is one.
  const clipCount = $derived(ticked.length + mineTicked.reduce((sum, name) => sum + (mine.find((f) => f.name === name)?.animations.length || 1), 0));

  async function add(event: Event) {
    const input = event.currentTarget as HTMLInputElement;
    const files = [...(input.files ?? [])];
    input.value = "";
    if (!files.length) return;
    adding = true;
    problem = "";
    try {
      const before = new Set(mine.map((f) => f.name));
      mine = (await addOwnClips(job, files)).files;
      if (closed) return;
      // What was just added is ticked, to be used at the next Apply.
      tick({ mine: [...new Set([...mineTicked, ...mine.filter((f) => !before.has(f.name)).map((f) => f.name)])] });
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    } finally {
      adding = false;
    }
  }

  async function remove(name: string) {
    problem = "";
    try {
      mine = (await removeOwnClip(job, name)).files;
      if (!closed) tick({ mine: mineTicked.filter((n) => n !== name) });
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
  }
</script>

{#snippet explained(key: "own" | "library", short: string, about: string, long: string)}
  {full[key] ? long : short}
  <button type="button" class="link" aria-expanded={full[key]} aria-label={`${full[key] ? "Less" : "More"} about ${about}`} onclick={() => (full[key] = !full[key])}>{full[key] ? "Less" : "More"}</button>
{/snippet}

<div class="library">
  <div class="own">
    <span class="title">Your own clips</span>
    <span class="note">{@render explained(
        "own",
        "FBX or GLB files, such as Mixamo's, or videos to copy the motion from.",
        "your own clips",
        "FBX or GLB files, such as Mixamo's; every animation in a file becomes a clip. Bones with Mixamo, Unreal or VRoid names are taken for a person's, any other skeleton for an animal's: four-legged, a bird, a dragon, a spider, a snake. It faces where a bone named head, neck, skull, jaw, beak or snout is. A video (MP4, MOV, WebM, MKV or AVI, up to 30 seconds of it) shows one person or animal, whole, that your model then moves like; it need not be built like your model. It works best filmed level and from the side, and needs MoCapAnything V2, under Models.",
      )}</span>
    <label class="button" class:disabled={adding}>
      {adding ? "Adding…" : "Add files…"}
      <input type="file" accept=".fbx,.glb,.mp4,.mov,.webm,.mkv,.avi,.m4v" multiple disabled={adding} onchange={add} />
    </label>
    {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
    {#if mine.length}
      <ul class="files" aria-label="Your own clips">
        {#each mine as file (file.name)}
          <li>
            <label>
              <input
                type="checkbox"
                checked={mineTicked.includes(file.name)}
                onchange={() => tick({ mine: flip(mineTicked, file.name) })}
              />
              {file.name.replace(/\.glb$/, "")}
            </label>
            <span class="facts">{file.animations.join(", ")}</span>
            <button type="button" class="remove" title="Remove this file from the job" aria-label="Remove {file.name}" onclick={() => remove(file.name)}>×</button>
          </li>
        {/each}
      </ul>
    {/if}
  </div>
  {#if clips === null}
    <p class="note">Loading…</p>
  {:else if !clips.length}
    <p class="note">The clip library is not set up. <button type="button" class="link" onclick={chooseModels}>Choose the Mesh2Motion clips</button> under Models: 334 ready-made clips for people and animals, about 50 MB, free for any use.</p>
  {:else}
    <p class="note">{@render explained(
        "library",
        "Tick clips, then Apply: each is fitted to your model in a few seconds.",
        "the ready-made clips",
        "Ready-made clips from Mesh2Motion (CC0, free for any use), for upright two-legged characters and for animals: four-legged ones, birds, dragons, kaiju, fish, snakes and spiders. An animal's clips are fitted to any body by its shape, so a dragon's clips also move a bat, and a fox's a cat. The video shows a clip on Mesh2Motion's own figure; tick the ones you want, then Apply to fit them to yours, in a few seconds each.",
      )}</p>
    <div class="bar">
      <input type="search" placeholder="Search: walk, sword, dance…" bind:value={search} aria-label="Search the clips" />
      <select bind:value={body} aria-label="For which body" onchange={() => (tag = "")}>
        {#each BODIES as [value, label] (value)}<option {value}>{label}</option>{/each}
      </select>
      <select bind:value={tag} aria-label="Kind of clip">
        <option value="">All kinds</option>
        {#each tags as t}<option value={t}>{t.replace(/-/g, " ")}</option>{/each}
      </select>
      <label title="Off: only the clips ticked here; the Clips written in words in the settings of Clips are left out, and no motion model is needed"><input type="checkbox" checked={words} onchange={(e) => tick({ words: e.currentTarget.checked })} /> Also the clips written in words</label>
      <button type="button" class="primary" disabled={!changed || (!count && !words)} onclick={() => onapply(ticked, words, mineTicked)}>Apply</button>
      <span class="facts" role="status">{clipCount} {clipCount === 1 ? "clip" : "clips"} chosen{changed ? ", not applied yet" : ""}</span>
    </div>
    <div class="body">
      <ul aria-label="Clips">
        {#each found as clip (clip.name)}
          <li class:on={shown === clip}>
            <label>
              <input type="checkbox" checked={ticked.includes(clip.name)} onchange={() => tick({ ready: flip(ticked, clip.name) })} />
              <button type="button" class="name" onclick={() => (shown = clip)} onmouseenter={() => (shown = clip)}>{clip.name.replace(/_/g, " ").replace("/", ": ")}</button>
            </label>
            <span class="facts">{clip.seconds.toFixed(1)} s{clip.loop ? ", loops" : ""}</span>
          </li>
        {:else}
          <li class="note">No clip matches.</li>
        {/each}
      </ul>
      <div class="preview">
        {#if shown}
          <!-- svelte-ignore a11y_media_has_caption -->
          <video src={libraryVideo(shown.video)} autoplay loop muted playsinline></video>
          <span>{shown.name.replace(/_/g, " ").replace("/", ": ")}{shown.tags.length ? `: ${shown.tags.join(", ")}` : ""}</span>
        {:else}
          <p class="note">Point at a clip to see it.</p>
        {/if}
      </div>
    </div>
  {/if}
</div>

<style>
  .own {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.3rem 0.6rem;
    margin: 0.5rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--line);
  }
  .own .title {
    color: var(--text);
  }
  .own .note {
    flex: 1 1 20rem;
    margin: 0;
  }
  .button {
    padding: 0.2rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    cursor: pointer;
  }
  /* The file input stays under its label, unseen, so that the keyboard can reach it. */
  .button {
    position: relative;
  }
  .button input {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    min-height: 0;
    opacity: 0;
    cursor: inherit;
  }
  .button:has(input:focus-visible) {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  .button.disabled {
    opacity: 0.6;
    cursor: progress;
  }
  .problem {
    flex-basis: 100%;
    margin: 0;
    color: var(--danger);
  }
  ul.files {
    flex-basis: 100%;
    max-height: none;
    columns: 1;
  }
  ul.files li {
    justify-content: flex-start;
  }
  ul.files .facts {
    flex: 1;
  }
  .remove {
    padding: 0 0.4rem;
    border: 0;
    background: none;
    color: var(--muted);
    cursor: pointer;
  }
  .library {
    margin-top: 0.6rem;
    font-size: 0.84rem;
  }
  .note {
    margin: 0.4rem 0;
    color: var(--muted);
  }
  .bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    margin: 0.4rem 0;
  }
  .bar input[type="search"] {
    flex: 1 1 14rem;
    width: auto;
  }
  .bar select {
    flex: 0 1 12rem;
    width: auto;
  }
  .bar label {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    color: var(--muted);
  }
  .body {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 180px;
    gap: 0.6rem;
  }
  ul {
    max-height: 260px;
    margin: 0;
    padding: 0;
    overflow-y: auto;
    list-style: none;
    columns: 2 12rem;
  }
  li {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
    padding: 0.05rem 0.3rem;
    border-radius: 4px;
    break-inside: avoid;
  }
  li.on {
    background: var(--accent-soft);
  }
  li label {
    display: flex;
    align-items: center;
    gap: 0.3rem;
    min-width: 0;
  }
  .name {
    overflow: hidden;
    padding: 0;
    border: 0;
    background: none;
    color: var(--text);
    font: inherit;
    text-align: left;
    text-overflow: ellipsis;
    white-space: nowrap;
    cursor: pointer;
  }
  .facts {
    flex: none;
    color: var(--muted);
    font-size: 0.78rem;
  }
  .preview {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    color: var(--muted);
  }
  video {
    width: 100%;
    aspect-ratio: 1;
    border-radius: var(--radius);
    background: var(--picture);
    object-fit: contain;
  }
</style>
