<script lang="ts">
  import { formatBytes, formatSeconds, type Job } from "../lib/api";
  import { stepName } from "../lib/steps";
  import { preview } from "../lib/preview";
  import { useStudio } from "../lib/studio.svelte";
  import Icon from "./Icon.svelte";
  import Thumb from "./Thumb.svelte";
  import { dayAndHour, madeAt, useUi } from "./ui.svelte";

  const studio = useStudio();
  const ui = useUi();
  // What asks for attention first, then what runs, then the rest, newest first.
  const active = $derived([...studio.needsYou, ...studio.working, ...studio.waiting]);
  const order = $derived([...active, ...studio.finished]);
  const draft = $derived(studio.photos.length > 0 || !!studio.mesh || studio.prompt.trim().length > 0);
  const current = $derived(ui.making ? null : studio.selectedId);
  let strip = $state<HTMLDivElement>();

  function second(job: Job): string {
    if (job.status === "queued") return "Waiting";
    if (job.status === "failed") return "Failed";
    if (job.status === "cancelled") return "Cancelled";
    if (studio.actionsFor(job.id).doubtful) return "Please check";
    return "";
  }
  // One tab stop; the arrows go along the strip.
  function keys(e: KeyboardEvent) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step || !strip) return;
    const all = [...strip.querySelectorAll<HTMLElement>("button")];
    const next = all[all.indexOf(e.target as HTMLElement) + step];
    if (!next) return;
    e.preventDefault();
    next.focus();
  }
  function wheel(e: WheelEvent) {
    if (!strip || strip.scrollWidth <= strip.clientWidth || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return;
    e.preventDefault();
    strip.scrollLeft += e.deltaY;
  }
  // A job that was just started, or chosen in the list of all jobs, comes into sight.
  $effect(() => {
    const id = current;
    if (id) strip?.querySelector(`[data-job="${CSS.escape(id)}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
  const stop = (id: string, i: number) => (current ? id === current : i === 0);
</script>

<section class="film" aria-label="Jobs">
  {#if draft}
    <button type="button" class="frame draft" class:on={ui.making} aria-current={ui.making ? "true" : undefined} title="Your next model, not started yet" onclick={() => ui.show("new")}>
      {#if studio.source === "photos" && studio.photos[0]}
        <img class="mini" use:preview={{ file: studio.photos[0] }} alt="" />
      {:else}<span class="mini"><Icon name={studio.source === "text" ? "pencil" : "view"} /></span>{/if}
      <span class="name">Next model</span>
      <span class="state">Not started</span>
    </button>
    <span class="rule"></span>
  {/if}
  {#if order.length}
    <!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
    <div class="strip" role="group" aria-label="Choose a job with the arrow keys" bind:this={strip} onkeydown={keys} onwheel={wheel}>
      {#each order as job, i (job.id)}
        {@const actions = studio.actionsFor(job.id)}
        {@const at = job.status === "running" ? actions.position : null}
        {@const [day, hour] = dayAndHour(job.created, studio.now)}
        {#if i === active.length && i > 0}<span class="rule"></span>{/if}
        <button
          type="button"
          class="frame {job.status}"
          class:on={job.id === current}
          class:doubt={actions.doubtful}
          data-job={job.id}
          tabindex={stop(job.id, i) ? 0 : -1}
          aria-current={job.id === current ? "true" : undefined}
          title={`${job.name}. ${actions.status}. Added: ${madeAt(job.created, studio.now)}.`}
          onclick={() => ui.selectJob(job.id)}
        >
          <Thumb {actions} />
          {#if !at}<span class="made"><span>{day}</span><span>{hour}</span></span>{/if}
          {#if at}
            <span class="live">
              <span class="step">{stepName(at.stage)}</span>
              <span class="time">{at.state.started ? formatSeconds(studio.now / 1000 - at.state.started) : ""}</span>
              <progress max="1" value={at.state.fraction ?? undefined} aria-label={`${stepName(at.stage)}, step ${at.number} of ${at.total}`}></progress>
              <span class="count">Step {at.number} of {at.total}</span>
            </span>
          {/if}
          <span class="name">{job.name}</span>
          {#if job.status === "review"}<span class="state turn">Your turn</span>{:else if !at && second(job)}<span class="state">{second(job)}</span>{/if}
        </button>
      {/each}
    </div>
    <button type="button" class="plain all" class:on={ui.panel === "jobs"} data-opens="jobs" aria-expanded={ui.panel === "jobs"} onclick={() => ui.toggle("jobs")}>
      <strong>All {studio.jobs.length} {studio.jobs.length === 1 ? "job" : "jobs"}</strong>
      {#if studio.disk}<span>{formatBytes(studio.disk.total)} used</span>{/if}
    </button>
  {:else}
    <p class="none">No jobs yet. They run one at a time, in the order you add them.</p>
  {/if}
</section>

<style>
  .film {
    display: flex;
    align-items: stretch;
    min-width: 0;
    height: 124px;
    padding-left: 12px;
    background: var(--rail);
  }
  .strip {
    flex: 1;
    display: flex;
    gap: 6px;
    min-width: 0;
    padding: 0 4px;
    overflow: auto hidden;
  }
  .frame {
    flex: none;
    display: grid;
    grid-template-columns: 60px 1fr;
    grid-template-rows: 60px auto 16px;
    align-content: start;
    justify-items: start;
    width: 122px;
    padding: 9px 6px 0;
    border: 0;
    border-radius: 0;
    background: none;
    font-size: 12px;
    font-stretch: 88%;
    text-align: left;
  }
  .film .frame:hover:not(.on) {
    background: var(--panel);
  }
  .film .frame:focus-visible {
    outline-offset: -3px;
  }
  .film .frame.on {
    background: var(--raised);
  }
  .frame :global(.thumb),
  .mini {
    width: 54px !important;
    height: 54px !important;
  }
  .frame.on :global(.thumb),
  .frame.on .mini {
    outline: 2px solid var(--accent);
    outline-offset: 1px;
  }
  .queued :global(.thumb img) {
    opacity: 0.55;
  }
  .mini {
    display: grid;
    place-items: center;
    border: 2px solid var(--paper);
    border-radius: 2px;
    background: var(--paper);
    color: var(--ink);
    object-fit: cover;
  }
  .made {
    display: grid;
    align-self: start;
    padding-top: 1px;
    color: var(--muted);
    line-height: 16px;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }
  .name,
  .state {
    grid-column: 1 / -1;
    max-width: 100%;
    overflow: hidden;
    line-height: 15px;
  }
  .name {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    font-weight: 500;
    overflow-wrap: anywhere;
  }
  .on .name {
    font-weight: 600;
  }
  .state {
    color: var(--muted);
  }
  .doubt .state {
    color: var(--warn);
    font-weight: 600;
  }
  .failed .state {
    color: var(--danger);
    font-weight: 600;
  }
  .state.turn {
    width: auto;
    padding: 0 6px;
    border-radius: 3px;
    background: var(--turn);
    color: var(--ink);
    font-weight: 600;
  }
  .running {
    grid-template-columns: 60px 128px;
    width: 208px;
    column-gap: 6px;
  }
  .live {
    display: grid;
    grid-template-columns: 1fr auto;
    align-self: start;
    align-content: center;
    width: 100%;
    height: 56px;
    row-gap: 3px;
    line-height: 16px;
  }
  .step {
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .time,
  .count {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  progress {
    grid-column: 1 / -1;
    width: 100%;
    height: 4px;
    accent-color: var(--accent);
  }
  .rule {
    flex: none;
    width: 1px;
    margin: 18px 6px;
    background: var(--line);
  }
  .all {
    flex: none;
    display: grid;
    align-content: center;
    gap: 2px;
    padding: 0 18px;
    border-left-color: var(--line);
    border-radius: 0;
    font-size: 13px;
    text-align: left;
    white-space: nowrap;
  }
  .all strong {
    font-weight: 600;
  }
  .all span {
    color: var(--muted);
    font-size: 12px;
  }
  .film .all.on {
    background: var(--raised);
  }
  .none {
    align-self: center;
    margin: 0 8px;
    color: var(--muted);
  }
  @media (max-height: 820px) {
    .film {
      height: 118px;
    }
    .frame {
      padding-top: 6px;
    }
  }
  @media (max-width: 760px) {
    .all {
      padding: 0 10px;
    }
  }
</style>
