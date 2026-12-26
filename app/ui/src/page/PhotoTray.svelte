<script lang="ts">
  import { formatBytes } from "../lib/api";
  import { PICTURES } from "../lib/files";
  import { preview } from "../lib/preview";
  import { useStudio } from "../lib/studio.svelte";
  import Icon from "./Icon.svelte";
  import { stay, useUi, type Zone } from "./ui.svelte";

  // The photo as a print with a white edge, whole and as large as there is room for.
  const studio = useStudio();
  const ui = useUi();
  const photos = $derived(studio.photos);
  const photo = $derived(studio.photo);
  let box = $state<HTMLElement>();
  let ratio = $state(1);
  const lit = $derived(ui.dragging === "picture" || ui.dragging === "unknown");

  function chosen(input: HTMLInputElement, zone: Zone) {
    const files = [...(input.files ?? [])];
    input.value = "";
    if (files.length) stay(box, () => ui.take(files, zone));
  }
  function another(input: HTMLInputElement, old: File) {
    const file = input.files?.[0];
    input.value = "";
    if (file) stay(box, () => studio.replace("photos", file, old));
  }
  const onbad = (file: File) => studio.unreadable("photos", file);
  function measured(img: HTMLImageElement) {
    ratio = img.naturalWidth / img.naturalHeight || 1;
    studio.photoSize = `${img.naturalWidth} by ${img.naturalHeight}`;
  }
</script>

<section class="photo" bind:this={box} aria-labelledby="photo-title">
  <header>
    <h3 id="photo-title">{photos.length > 1 ? `${photos.length} photos, ${photos.length} models` : "Photo"}</h3>
    {#if photos.length > 1}
      <label class="file link">Add more photos<input type="file" accept={PICTURES} multiple onchange={(e) => chosen(e.currentTarget, "photo-add")} /></label>
      <button type="button" class="link" onclick={() => stay(box, () => studio.remove("photos"))}>Remove all</button>
    {:else if !photo}<span>needed</span>{/if}
  </header>

  <div class="tray" class:lit class:one={photo} class:list={photos.length > 1} style:--ratio={ratio}>
    {#if photo}
      <div class="stand">
        {#key photo}
          <img class="print" use:preview={{ file: photo, onbad }} alt={`Your photo, ${photo.name}`} onload={(e) => measured(e.currentTarget as HTMLImageElement)} />
        {/key}
      </div>
    {:else if photos.length}
      <ul>
        {#each photos as p (p)}
          <li>
            <img use:preview={{ file: p, onbad }} alt="" />
            <span class="name" title={p.name}>{p.name}</span>
            <span class="size">{formatBytes(p.size)}</span>
            <span class="ways">
              <label class="file link">Replace<span class="aside-text"> {p.name}</span><input type="file" accept={PICTURES} onchange={(e) => another(e.currentTarget, p)} /></label>
              <button type="button" class="link" onclick={() => stay(box, () => studio.remove("photos", p))}>Remove<span class="aside-text"> {p.name}</span></button>
            </span>
          </li>
        {/each}
      </ul>
    {:else}
      <label class="file blank" data-drop="photos">
        <input type="file" accept={PICTURES} multiple onchange={(e) => chosen(e.currentTarget, "photos")} />
        <Icon name="photo" size={36} />
        <strong>{studio.mesh ? "Add a photo to go with your mesh" : "Drop a photo here"}</strong>
        <span class="choose">Choose photos</span>
        <span class="tips">One object, from the front, in flat even light. Shadows and highlights end up painted onto the model.</span>
        <span class="tips">PNG, JPEG or WebP. Several photos make several models.</span>
      </label>
    {/if}
    {#if ui.dragging && ui.dragging !== "mesh" && photos.length}
      <div class="zones">
        {#if photo}<div data-drop="photo-replace">Replace this photo</div>{/if}
        <div data-drop="photo-add">{photo ? "Make another model from it" : "Add to these photos"}</div>
      </div>
    {/if}
  </div>

  {#if photo}
    <div class="facts">
      <strong title={photo.name}>{photo.name}</strong>
      <span class="numbers">{#if studio.photoSize}<span>{studio.photoSize}</span>{/if}<span>{formatBytes(photo.size)}</span></span>
      <span class="ways">
        <label class="file link">Replace<span class="aside-text"> {photo.name}</span><input type="file" accept={PICTURES} onchange={(e) => chosen(e.currentTarget, "photo-replace")} /></label>
        <button type="button" class="link" onclick={() => stay(box, () => studio.remove("photos"))}>Remove<span class="aside-text"> {photo.name}</span></button>
        <label class="file link" title="Each photo becomes a model of its own">Add more photos<input type="file" accept={PICTURES} multiple onchange={(e) => chosen(e.currentTarget, "photo-add")} /></label>
      </span>
    </div>
  {/if}
  {#if studio.slotErrors.photos}<p class="problem" role="alert">{studio.slotErrors.photos}</p>{/if}
</section>

<style>
  .photo {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 0;
    min-height: 210px;
    /* The grid gives the height; a tall photo must not ask for more. */
    container-type: size;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 0 14px;
    min-height: 24px;
  }
  h3 {
    margin: 0;
    font-size: 16px;
    font-weight: 600;
    line-height: 22px;
  }
  header > span {
    color: var(--muted);
  }
  .tray {
    position: relative;
    flex: 1;
    min-height: 0;
    border-radius: 3px;
  }
  /* No taller than the print, so that its name and size stand right under it. */
  .tray.one {
    flex: 0 1 calc((100cqw - 16px) / var(--ratio) + 16px);
  }
  .tray.list {
    min-height: 0;
  }
  .photo:has(.blank) {
    min-height: 300px;
  }
  .tray.lit {
    outline: 2px solid var(--accent);
    outline-offset: 6px;
  }
  .stand {
    container-type: size;
    display: grid;
    justify-items: start;
    height: 100%;
  }
  /* As large as there is room for, in the photo's own proportions; the checker shows through where it is clear. */
  .print {
    box-sizing: content-box;
    width: min(100cqw - 16px, (100cqh - 16px) * var(--ratio));
    aspect-ratio: var(--ratio);
    border: 8px solid var(--paper);
    border-radius: 2px;
    background: repeating-conic-gradient(var(--checker-a) 0% 25%, var(--checker-b) 0% 50%) 0 0 / 18px 18px;
    box-shadow: var(--print-shadow);
    object-fit: contain;
  }
  .blank {
    display: grid;
    align-content: center;
    justify-items: center;
    gap: 10px;
    height: 100%;
    padding: 20px;
    overflow: hidden;
    border-radius: 3px;
    background: var(--paper);
    box-shadow: var(--print-shadow);
    color: var(--ink);
    text-align: center;
    transition: background-color 0.14s;
  }
  .blank:hover,
  .lit .blank {
    background: #ffffff;
  }
  .blank strong {
    font-size: 20px;
    font-weight: 600;
    line-height: 26px;
  }
  .blank .choose {
    margin-bottom: 6px;
    padding: 8px 18px;
    border-radius: 6px;
    background: var(--ink);
    color: var(--paper);
    font-weight: 600;
  }
  .blank .tips {
    max-width: 42ch;
    color: var(--ink-muted);
    font-size: 13px;
    line-height: 19px;
  }
  ul {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(128px, 45%), 1fr));
    gap: 16px 14px;
    align-content: start;
    height: 100%;
    margin: 0;
    padding: 0 0 8px;
    overflow-y: auto;
    list-style: none;
  }
  li {
    display: grid;
    min-width: 0;
    font-size: 13px;
    line-height: 18px;
  }
  li img {
    width: 100%;
    aspect-ratio: 1;
    margin-bottom: 6px;
    border: 5px solid var(--paper);
    border-radius: 2px;
    background: var(--paper);
    box-shadow: var(--print-shadow);
    object-fit: contain;
  }
  .name {
    overflow: hidden;
    font-weight: 600;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .size {
    color: var(--muted);
  }
  .ways {
    display: flex;
    flex-wrap: wrap;
    gap: 0 14px;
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
  .numbers {
    display: flex;
    gap: 14px;
    color: var(--muted);
  }
  .facts .ways {
    flex-basis: 100%;
  }
  .zones {
    position: absolute;
    inset: 0;
    display: grid;
    grid-auto-flow: column;
    grid-auto-columns: 1fr;
    gap: 8px;
  }
  .zones div {
    display: grid;
    place-items: center;
    padding: 12px;
    border: 2px solid var(--ink-muted);
    border-radius: 3px;
    background: rgb(248 244 236 / 0.95);
    color: var(--ink);
    font-size: 16px;
    font-weight: 600;
    text-align: center;
  }
  .zones div:global(.over) {
    background: var(--accent);
  }
  .problem {
    margin: 0;
    color: var(--danger);
    overflow-wrap: anywhere;
  }
</style>
