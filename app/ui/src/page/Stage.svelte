<script lang="ts">
  import { onDestroy, untrack } from "svelte";
  import JobViewer from "../lib/JobViewer.svelte";
  import { fileUrl } from "../lib/api";
  import { resultTip } from "../lib/results";
  import { useStudio } from "../lib/studio.svelte";
  import Icon from "./Icon.svelte";
  import Motion from "./Motion.svelte";
  import Turn from "./Turn.svelte";
  import ViewBar from "./ViewBar.svelte";
  import { fill } from "./fit";
  import { split, useUi } from "./ui.svelte";

  // The model or picture of the selected job in the space the panel leaves, and a band below it for every word about it.
  const studio = useStudio();
  const ui = useUi();
  const job = $derived(studio.selected);
  const actions = $derived(job ? studio.actionsFor(job.id) : null);
  const photo = $derived(studio.results.find((r) => r.key === "input.photo"));
  // Until there is a result, the photo stands in for it.
  const shown = $derived(studio.shown ?? photo ?? null);
  const url = $derived(job && shown ? fileUrl(job.id, shown.file) : null);
  const live = $derived(studio.viewer?.live);
  const tool = $derived(live?.tool ?? null);
  const TOOL_NAMES = { bones: "Place bones", weights: "Paint weights", weapon: "Place weapon", parts: "Pick parts" };
  const parts = $derived(studio.shown?.image ? [] : (live?.parts ?? []));
  const beside = $derived(!!tool || (parts.length > 0 && studio.shownMode === "parts"));
  const [tip, more] = $derived(split(resultTip(shown?.key)));
  let long = $state(false);
  $effect(() => {
    void shown?.key;
    long = false;
  });

  // A picture that was made from the photo is judged next to it.
  const source = $derived(photo ?? studio.results.find((r) => r.key === "concept.image" && !r.before));
  const compared = $derived(source && shown && ["cutout.cutout", "pose.image", "enhance.reference"].includes(shown.key) && !shown.before ? fileUrl(job!.id, source.file) : null);

  // These have no colours yet: in clay one sees their shape. Colour comes back with the first model that has some.
  const bare = $derived(!!shown && ["geometry", "bridge", "retopo"].includes(shown.stage));
  let clayed = false;
  function uncover() {
    if (clayed && studio.mode === "clay") studio.mode = "textured";
    clayed = false;
  }
  $effect(() => {
    const plain = bare;
    untrack(() => {
      if (!plain) uncover();
      else if (studio.mode === "textured") {
        studio.mode = "clay";
        clayed = true;
      }
    });
  });
  onDestroy(uncover);

  // While a job waits, what it asks about is on screen, unless the user chose something else.
  $effect(() => {
    const step = actions?.paused?.name;
    if (!step || studio.pick) return;
    const asked = studio.results.find((r) => r.stage === step && !r.before);
    if (asked && asked.key !== studio.shown?.key) studio.choose(asked.key);
  });
  // The model as large as the space allows, until the user moves it.
  let view = $state<HTMLDivElement>();
  let moved = false;
  const fit = () => {
    if (!moved && view && !ui.making && studio.viewer?.live.phase === "ready") fill(studio.viewer, view, studio.viewer.live.tools.length ? 250 : 0);
  };
  $effect(() => {
    void url;
    if (live?.phase !== "ready") return;
    untrack(() => {
      moved = false;
      fit();
    });
  });
  $effect(() => {
    if (!view) return;
    const host = view;
    const own = (e: Event) => {
      if (e.isTrusted && (e.target as Element).tagName === "CANVAS") moved = true;
    };
    let next = 0;
    // After the view itself has taken its new size.
    const sizes = new ResizeObserver(() => {
      cancelAnimationFrame(next);
      next = requestAnimationFrame(fit);
    });
    sizes.observe(host);
    host.addEventListener("wheel", own, { passive: true, capture: true });
    host.addEventListener("pointerdown", own, true);
    return () => {
      sizes.disconnect();
      cancelAnimationFrame(next);
      host.removeEventListener("wheel", own, true);
      host.removeEventListener("pointerdown", own, true);
    };
  });
  // A tool asked for somewhere else opens once the model it works on is there.
  $effect(() => {
    if (ui.tool && live?.tools.includes(ui.tool)) {
      studio.viewer?.openTool(ui.tool);
      ui.tool = null;
    }
  });
</script>

{#if job && actions}
  <div class="stage" class:shared={ui.panel} hidden={ui.making}>
    <ViewBar />
    <div class="view" class:beside bind:this={view}>
      {#if shown?.image && url}
        <div class="prints" class:two={compared}>
          {#if compared}<figure><img src={compared} alt="As you chose it" /><figcaption>{photo ? "Your photo" : source?.name}</figcaption></figure>{/if}
          <figure><img class:checker={shown.key === "cutout.cutout"} src={url} alt={shown.label} />{#if compared}<figcaption>{shown.name}</figcaption>{/if}</figure>
        </div>
      {:else}
        <JobViewer active={!ui.making} />
        {#if beside && !tool}
          <ul class="parts" aria-label="Parts" onmouseleave={() => studio.viewer?.showAlone(-1)}>
            {#each parts as part, i (i)}
              <li><button type="button" class:on={live?.alone === i} onmouseenter={() => studio.viewer?.showAlone(i)} onfocus={() => studio.viewer?.showAlone(i)} onblur={() => studio.viewer?.showAlone(-1)}><span class="swatch" style:background={part.colour}></span>{part.label}{#if part.guess}<small>{part.guess}?</small>{/if}</button></li>
            {/each}
          </ul>
        {/if}
      {/if}
    </div>
    <div class="band">
      {#if studio.problem && !ui.making && ui.panel !== "files" && ui.panel !== "move" && ui.panel !== "jobs"}
        <p class="problem" role="alert">{studio.problem} <button type="button" class="link" onclick={() => (studio.problem = "")}>Dismiss</button></p>
      {/if}
      {#if tool || live?.recording}
        <p class="hint" role="status">{#if tool}<strong>{TOOL_NAMES[tool]}.</strong>{" "}{/if}{live?.hint}</p>
      {:else}
        <Turn {actions} />
        <div class="label">
          <div class="words">
            <h1 title={job.name}>{job.name}</h1>
            <p class="facts">
              {#if shown}<button type="button" class="link what" title="Show something else" aria-expanded={ui.panel === "view"} onclick={() => ui.toggle("view")}>{shown.label}<Icon name="down" size={16} /></button>{:else}<span>Nothing to show yet</span>{/if}
              {#if !shown?.image && live?.phase === "ready"}<span>{live.triangles.toLocaleString("en-GB")} triangles</span><span class="mouse">{live.hint}</span>{/if}
            </p>
            {#if tip && !actions.waitsForUser}
              <p class="tip" class:long>{tip}{#if more}{#if long}{" "}{more}{/if} <button type="button" class="link" aria-expanded={long} onclick={() => (long = !long)}>{long ? "Less" : "More"}</button>{/if}</p>
            {/if}
          </div>
          <div class="does">
            {#if shown?.key === "rig.draft" && live?.tools.includes("bones")}
              <button type="button" class="primary" onclick={() => { ui.show(null); studio.viewer?.openTool("bones"); }}>Place bones</button>
            {:else if shown?.key === "rig.tries" && actions.canEdit}
              <button type="button" onclick={() => ui.jobSettings("rig")}>Use another try</button>
            {/if}
            {#if studio.pickable && ["bake", "texture", "parts"].includes(shown?.stage ?? "") && !shown?.before}
              <button type="button" title="Click on a hat, a shirt or a tail to make it a piece of its own" onclick={() => ui.pickParts()}>Pick parts</button>
            {/if}
            {#if !shown?.image}<Motion />{/if}
            {#if studio.best && !actions.active && !actions.waitsForUser}
              <a class="get" class:quiet={job.status === "failed"} href={studio.best.url} title={studio.best.label}><Icon name="files" size={18} />Download<span class="aside-text"> the {studio.best.name}</span></a>
            {/if}
          </div>
        </div>
      {/if}
    </div>
  </div>
{:else if !ui.making && ui.touched}
  <p class="empty">No model yet. <button type="button" class="link" onclick={() => ui.show("new")}>Start a new one</button></p>
{/if}

<style>
  .stage {
    container-type: inline-size;
    display: flex;
    flex-direction: column;
    height: 100%;
    min-width: 0;
  }
  .view {
    position: relative;
    flex: 1;
    min-height: 120px;
    margin: 0 16px;
  }
  .view.beside {
    margin-right: 264px;
  }
  .prints {
    display: grid;
    height: 100%;
    gap: 24px;
  }
  .prints.two {
    grid-template-columns: 1fr 1fr;
  }
  figure {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 10px;
    min-width: 0;
    min-height: 0;
    margin: 0;
  }
  figure img {
    min-height: 0;
    max-width: 100%;
    max-height: 100%;
    border: 9px solid var(--paper);
    border-radius: 2px;
    background: var(--paper);
    box-shadow: var(--print-shadow);
    object-fit: contain;
  }
  figure img.checker {
    background: repeating-conic-gradient(var(--checker-a) 0% 25%, var(--checker-b) 0% 50%) 0 0 / 18px 18px;
  }
  figcaption {
    font-weight: 600;
  }
  .band {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 14px;
    padding: 14px 24px 18px;
  }
  .label {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    gap: 12px 24px;
  }
  .words {
    flex: 1 1 280px;
    min-width: 0;
  }
  h1 {
    margin: 0;
    overflow: hidden;
    font-size: 22px;
    font-weight: 600;
    line-height: 28px;
    letter-spacing: -0.01em;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  p {
    margin: 0;
  }
  .facts {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0 16px;
    color: var(--muted);
  }
  .what {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .tip {
    max-width: 76ch;
    overflow: hidden;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
  }
  .tip.long {
    max-height: 120px;
    overflow-y: auto;
  }
  .tip button {
    min-height: 19px;
    padding: 0;
    font-size: 13px;
    line-height: 19px;
  }
  .does {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .get {
    display: flex;
    align-items: center;
    gap: 8px;
    min-height: 36px;
    padding: 6px 16px 6px 12px;
    border-radius: 6px;
    background: var(--paper);
    color: var(--ink);
    font-weight: 600;
    text-decoration: none;
  }
  .get:hover {
    background: #ffffff;
  }
  .get.quiet {
    background: var(--button);
    color: var(--text);
  }
  .get.quiet:hover {
    background: var(--raised);
    text-decoration: underline;
  }
  .hint {
    min-height: 40px;
    font-size: 15px;
  }
  .problem {
    color: var(--danger);
  }
  .empty {
    display: grid;
    place-content: center;
    height: 100%;
    justify-items: center;
    color: var(--muted);
  }
  .parts {
    position: absolute;
    left: calc(100% + 16px);
    top: 0;
    width: 232px;
    max-height: 100%;
    margin: 0;
    padding: 8px;
    overflow-y: auto;
    border-radius: 8px;
    background: var(--panel);
    list-style: none;
  }
  .parts button {
    display: flex;
    align-items: center;
    gap: 10px;
    width: 100%;
    min-height: 32px;
    padding: 4px 8px;
    text-align: left;
  }
  ul.parts button {
    border: 0;
    background: none;
  }
  ul.parts button.on {
    background: var(--accent-soft);
  }
  .parts small {
    color: var(--muted);
    font-size: 13px;
    font-weight: 400;
  }
  .swatch {
    flex: none;
    width: 14px;
    height: 14px;
    border-radius: 3px;
  }
  @container (max-width: 860px) {
    .mouse {
      display: none;
    }
  }
  @media (max-width: 760px) {
    .view.beside {
      margin-right: 16px;
    }
    .parts {
      left: auto;
      right: 0;
      max-height: 40%;
    }
    .band {
      padding: 10px 16px;
    }
    /* The open panel takes half the height: only the name and what is shown stay below the model. */
    .shared :is(.tip, .does) {
      display: none;
    }
  }
</style>
