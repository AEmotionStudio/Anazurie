<script lang="ts">
  import { stageLabel, type JobActions } from "../lib/jobActions.svelte";
  import { stepName } from "../lib/steps";
  import { useStudio } from "../lib/studio.svelte";
  import { useUi } from "./ui.svelte";

  // What the job does or asks, right below what it is about: a question, a failure, or how far it is.
  let { actions }: { actions: JobActions } = $props();
  const studio = useStudio();
  const ui = useUi();
  const job = $derived(actions.job);
  const at = $derived(actions.position);
  const paused = $derived(actions.paused);
  const shapes = $derived(studio.shapeChoice ? studio.results.filter((r) => r.key.startsWith("geometry.coarse_mesh") && !r.before) : []);
  const failed = $derived(job.status === "failed" ? actions.shownStages.find((m) => job.stages[m.name].status === "failed") : undefined);

  function accept() {
    ui.leave(async () => {
      // What comes next is shown as it arrives.
      if (await actions.accept(studio.shapeChoice?.params)) studio.pick = null;
    });
  }
  const again = (step: string, seed = false) => ui.leave(() => { studio.pick = null; actions.rerun(step, seed); });
</script>

{#if actions.waitsForUser}
  <section class="box turn" aria-label="Your turn">
    <p><strong>Your turn.</strong> {paused?.pause?.message ?? "Ready for you to check."}</p>
    <div class="ways">
      {#if shapes.length > 1}
        <span class="choices" role="group" aria-label="Rough shape">
          {#each shapes as r, i (r.key)}<button type="button" aria-label={`Show shape ${i + 1}`} aria-pressed={studio.shapeChoice?.number === i + 1} onclick={() => ui.choose(r.key)}>Shape {i + 1}</button>{/each}
        </span>
      {/if}
      <span class="gap"></span>
      {#if paused?.pause?.retry}<button type="button" class="plain" disabled={actions.busy} onclick={() => ui.leave(() => { studio.pick = null; actions.retry(); })}>{paused.pause.retry}</button>{/if}
      <button type="button" class="yes" disabled={actions.busy} onclick={accept}>{paused?.pause?.accept ?? "Continue"}{studio.shapeChoice ? ` with ${studio.shapeChoice.label}` : ""}</button>
    </div>
    {#if actions.refused}<p class="refused" role="alert">{actions.refused}</p>{/if}
  </section>
{:else if failed}
  <section class="box failed" aria-label="Failed">
    <p><strong>{stepName(failed)} stopped.</strong> <span class="why">{job.stages[failed.name].error}</span></p>
    <div class="ways">
      <button type="button" class="plain" onclick={() => ui.jobSettings(failed.name)}>Change settings</button>
      <span class="gap"></span>
      {#if actions.hasSeed(failed.name)}<button type="button" disabled={actions.busy} onclick={() => again(failed.name, true)}>Try a new seed</button>{/if}
      <button type="button" class="primary" disabled={actions.busy} onclick={() => again(failed.name)}>Run again from {stepName(failed)}</button>
    </div>
    {#if actions.refused}<p class="refused" role="alert">{actions.refused}</p>{/if}
  </section>
{:else if actions.active}
  <section class="line" aria-label="Progress">
    {#if job.status === "queued"}
      <p>Waits for its turn{studio.waiting.length > 1 ? `, number ${studio.waiting.findIndex((j) => j.id === job.id) + 1} of ${studio.waiting.length}` : ""}.</p>
    {:else if at}
      <p><strong>{stepName(at.stage)}</strong><span>step {at.number} of {at.total}</span><span class="time">{stageLabel(at.state, studio.now)}</span>{#if at.state.message}<span class="message">{at.state.message}</span>{/if}</p>
    {/if}
    <button type="button" disabled={actions.busy} onclick={() => actions.cancel()}>Cancel</button>
    {#if job.status === "running" && at}<progress max="1" value={at.state.fraction ?? undefined} aria-label={stepName(at.stage)}></progress>{/if}
    {#if actions.refused}<p class="refused" role="alert">{actions.refused}</p>{/if}
  </section>
{:else if job.status === "cancelled"}
  <section class="line" aria-label="Cancelled">
    <p>Cancelled{at ? ` at ${stepName(at.stage)}` : ""}.</p>
    {#if at && actions.canRerunFrom(at.stage.name)}<button type="button" disabled={actions.busy} onclick={() => again(at.stage.name)}>Run again from {stepName(at.stage)}</button>{/if}
    {#if actions.refused}<p class="refused" role="alert">{actions.refused}</p>{/if}
  </section>
{:else if actions.doubtful}
  <section class="line" aria-label="Please check">
    <p class="doubt"><strong>Please check.</strong> {#each actions.warnings as w, i (i)}<span class="said">{stepName(w.stage)}: {w.text}</span>{/each}</p>
  </section>
{/if}

<style>
  .box {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px 24px;
    padding: 14px 16px;
    border-radius: 8px;
  }
  .turn {
    background: var(--turn-panel);
    box-shadow: inset 0 0 0 1px var(--turn);
  }
  .turn strong {
    color: var(--turn);
  }
  .failed {
    background: var(--danger-soft);
  }
  .failed strong {
    color: var(--danger);
  }
  p {
    margin: 0;
    overflow-wrap: anywhere;
  }
  .why {
    white-space: pre-line;
  }
  .failed p {
    max-height: 100px;
    overflow-y: auto;
  }
  .ways {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .box > p:first-child {
    flex: 1 1 400px;
  }
  .ways:has(.choices) {
    flex-basis: 100%;
  }
  .gap {
    flex: 1;
  }
  .ways .yes:not(:disabled) {
    border-color: var(--turn);
    background: var(--turn);
    color: var(--ink);
    font-weight: 600;
  }
  .ways .yes:hover:not(:disabled) {
    background: #f5c766;
  }
  .line {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    align-items: center;
    gap: 8px 16px;
  }
  .line p {
    display: flex;
    flex-wrap: wrap;
    gap: 0 14px;
    color: var(--muted);
  }
  .line strong {
    color: var(--text);
  }
  .line .time {
    min-width: 56px;
    font-variant-numeric: tabular-nums;
  }
  progress {
    grid-column: 1 / -1;
    width: 100%;
    height: 4px;
    accent-color: var(--accent);
  }
  .line .doubt {
    grid-column: 1 / -1;
    color: var(--warn);
  }
  .doubt strong {
    color: var(--warn);
  }
  .refused,
  .line .refused {
    grid-column: 1 / -1;
    flex-basis: 100%;
    color: var(--danger);
  }
</style>
