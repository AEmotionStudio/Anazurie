<script lang="ts">
  import { onMount } from "svelte";
  import { fileUrl, getLibrary, libraryVideo, type LibraryClip } from "./api";

  // `chosen`: the clips the job has now. `wordsToo`: whether the clips written in words are made as well.
  // `onapply` runs the Animate step again with the clips ticked here. `job`: the job, whose skeleton says which clips fit.
  let { job, chosen, wordsToo, busy = false, onapply }: { job: string; chosen: string[]; wordsToo: boolean; busy?: boolean; onapply: (names: string[], wordsToo: boolean) => void } = $props();

  let clips = $state<LibraryClip[] | null>(null);
  let search = $state("");
  let tag = $state("");
  let shown = $state<LibraryClip | null>(null);
  let ticked = $state<string[]>([]);
  let words = $state(true);
  let body = $state<LibraryClip["kind"]>("person");
  $effect(() => {
    ticked = [...chosen];
    words = wordsToo;
  });

  onMount(() => {
    getLibrary().then((r) => (clips = r.clips), () => (clips = []));
  });
  // A skeleton the Rig step found not to be a person's takes the animals' clips; the Animate step leaves out the others.
  $effect(() => {
    const id = job;
    fetch(fileUrl(id, "rig/result.json"))
      .then((r) => (r.ok ? r.json() : null))
      .then((r) => {
        if (id === job) body = r?.metrics?.humanoid === false ? "four-legged" : "person";
      })
      .catch(() => {});
  });

  const tags = $derived([...new Set((clips ?? []).filter((c) => c.kind === body).flatMap((c) => c.tags))].sort());
  const plain = (s: string) => s.toLowerCase().replace(/[_-]+/g, " ");
  const found = $derived(
    (clips ?? []).filter((c) => c.kind === body && (!tag || c.tags.includes(tag)) && plain(`${c.name} ${c.tags.join(" ")}`).includes(plain(search.trim()))),
  );
  const changed = $derived(JSON.stringify([...ticked].sort()) !== JSON.stringify([...chosen].sort()) || words !== wordsToo);

  function toggle(name: string) {
    ticked = ticked.includes(name) ? ticked.filter((n) => n !== name) : [...ticked, name];
  }
</script>

<details class="library">
  <summary>Clip library{ticked.length ? ` · ${ticked.length} chosen` : ""}</summary>
  {#if clips === null}
    <p class="note">Loading…</p>
  {:else if !clips.length}
    <p class="note">The clip library is not set up. Run <code>scripts/studio.sh models</code> and choose the Mesh2Motion clips: 280 ready-made clips for people and four-legged animals, about 45 MB, free for any use.</p>
  {:else}
    <p class="note">Ready-made clips from Mesh2Motion (CC0, free for any use), for upright two-legged characters and, from a fox and a horse, for four-legged animals. The video shows a clip on Mesh2Motion's own figure; tick the ones you want, then Apply to fit them to yours, in a few seconds each.</p>
    <div class="bar">
      <input type="search" placeholder="Search: walk, sword, dance…" bind:value={search} aria-label="Search the clips" />
      <select bind:value={body} aria-label="For which body" onchange={() => (tag = "")}>
        <option value="person">For people</option>
        <option value="four-legged">For four-legged animals</option>
      </select>
      <select bind:value={tag} aria-label="Kind of clip">
        <option value="">All kinds</option>
        {#each tags as t}<option value={t}>{t.replace(/-/g, " ")}</option>{/each}
      </select>
      <label title="Off: only the clips ticked here; the Clips written in words in the Animate settings are left out, and no motion model is needed"><input type="checkbox" bind:checked={words} /> Also the clips written in words</label>
      <button type="button" class="primary" disabled={!changed || busy || (!ticked.length && !words)} onclick={() => onapply(ticked, words)}>Apply</button>
    </div>
    <div class="body">
      <ul aria-label="Clips">
        {#each found as clip (clip.name)}
          <li class:on={shown === clip}>
            <label>
              <input type="checkbox" checked={ticked.includes(clip.name)} onchange={() => toggle(clip.name)} />
              <button type="button" class="name" onclick={() => (shown = clip)} onmouseenter={() => (shown = clip)}>{clip.name.replace(/_/g, " ").replace("/", ": ")}</button>
            </label>
            <span class="facts">{clip.seconds.toFixed(1)} s{clip.loop ? " · loops" : ""}</span>
          </li>
        {:else}
          <li class="note">No clip matches.</li>
        {/each}
      </ul>
      <div class="preview">
        {#if shown}
          <!-- svelte-ignore a11y_media_has_caption -->
          <video src={libraryVideo(shown.video)} autoplay loop muted playsinline></video>
          <span>{shown.name.replace(/_/g, " ").replace("/", ": ")}{shown.tags.length ? ` · ${shown.tags.join(", ")}` : ""}</span>
        {:else}
          <p class="note">Point at a clip to see it.</p>
        {/if}
      </div>
    </div>
  {/if}
</details>

<style>
  .library {
    margin-top: 0.6rem;
    font-size: 0.84rem;
  }
  summary {
    cursor: pointer;
    color: var(--text);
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
    background: #1b1d21;
    object-fit: contain;
  }
</style>
