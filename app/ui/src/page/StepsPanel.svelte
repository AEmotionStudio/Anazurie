<script lang="ts">
  import { formatBytes } from "../lib/api";
  import { stageLabel, wasSkipped, type JobActions } from "../lib/jobActions.svelte";
  import { stepName } from "../lib/steps";
  import { useStudio } from "../lib/studio.svelte";
  import Ask from "./Ask.svelte";
  import Icon from "./Icon.svelte";
  import Panel from "./Panel.svelte";
  import Thumb from "./Thumb.svelte";
  import { useUi } from "./ui.svelte";

  // What was made, step by step, and everything that can be done to the job.
  let { actions }: { actions: JobActions } = $props();
  const studio = useStudio();
  const ui = useUi();
  const job = $derived(actions.job);
  const steps = $derived(actions.shownStages.filter((m) => !wasSkipped(job.stages[m.name]) || job.stages[m.name].warnings?.length));
  const skipped = $derived(actions.shownStages.filter((m) => !steps.includes(m)));
  const bytes = $derived(studio.disk?.jobs[job.id]);
  const anyAgain = $derived(actions.shownStages.some((m) => actions.canRerunFrom(m.name)));
  let renaming = $state(false);
  let name = $state("");
  let asking = $state<"delete" | "slim" | null>(null);

  function rename() {
    renaming = false;
    actions.rename(name);
  }
  const again = (step: string, seed = false) => ui.leave(() => actions.rerun(step, seed));
</script>

{#snippet row(m: (typeof steps)[number])}
  {@const s = job.stages[m.name]}
  <li class={s.status}>
    <span class="name" title={m.title === stepName(m) ? undefined : m.title}>{stepName(m)}</span>
    <span class="time">{stageLabel(s, studio.now)}</span>
    <span class="tools">
      {#if actions.canRerunFrom(m.name)}
        {#if actions.hasSeed(m.name)}
          <button type="button" class="plain" title={`Run again from ${stepName(m)} with a new seed`} aria-label={`Run again from ${stepName(m)} with a new seed`} disabled={actions.busy} onclick={() => again(m.name, true)}><Icon name="seed" size={18} /></button>
        {/if}
        <button type="button" class="plain" title={`Run again from ${stepName(m)}`} aria-label={`Run again from ${stepName(m)}`} disabled={actions.busy} onclick={() => again(m.name)}><Icon name="again" size={18} /></button>
      {/if}
    </span>
    {#if s.status === "running"}
      <progress max="1" value={s.fraction ?? undefined} aria-label={stepName(m)}></progress>
      {#if s.message}<p>{s.message}</p>{/if}
    {/if}
    {#if s.error}<p class="error">{s.error}</p>{/if}
    {#each s.warnings ?? [] as warning}<p class="doubt">{warning}</p>{/each}
  </li>
{/snippet}

<Panel title="Steps" width={360}>
  <div class="who">
    <Thumb {actions} size={52} />
    {#if renaming}
      <form onsubmit={(e) => { e.preventDefault(); rename(); }}>
        <!-- svelte-ignore a11y_autofocus -->
        <input type="text" bind:value={name} maxlength="80" aria-label="Name of the job" autofocus onkeydown={(e) => { if (e.key === "Escape") { e.stopPropagation(); renaming = false; } }} />
        <button type="submit">Save</button>
      </form>
    {:else}
      <div class="title">
        <strong title={job.name}>{job.name}</strong>
        <span class="status {job.status}">{actions.status}</span>
      </div>
      <button type="button" class="plain icon" title="Rename" aria-label="Rename" onclick={() => { name = job.name; renaming = true; }}><Icon name="pencil" size={18} /></button>
    {/if}
  </div>

  {#if actions.refused}<p class="error said" role="alert">{actions.refused}</p>{/if}
  {#if actions.canEdit}
    <button type="button" class="change" onclick={() => ui.jobSettings()}>
      <Icon name="settings" />
      <span>Change settings or add steps</span>
      <Icon name="right" size={16} />
    </button>
    {#if actions.editing && actions.changes.length}<p class="kept">Changed but not run yet: {actions.changes.map(stepName).join(", ")}.</p>{/if}
  {:else if actions.waitsForUser}
    <p class="kept">Settings can be changed once you have answered the question below the model.</p>
  {/if}

  {#if anyAgain}
    <p class="legend"><span><Icon name="seed" size={16} /> new seed</span><span><Icon name="again" size={16} /> run again from here</span></p>
  {/if}
  <ol>{#each steps as m (m.name)}{@render row(m)}{/each}</ol>
  {#if skipped.length}
    <details>
      <summary>{skipped.length} {skipped.length === 1 ? "step was" : "steps were"} skipped</summary>
      <ol>{#each skipped as m (m.name)}{@render row(m)}{/each}</ol>
    </details>
  {/if}

  {#if actions.limited.length}
    <p class="licence">
      {actions.limitedText}
      {#each actions.limited as x, i (x.id)}{i ? ", " : " "}<a href={x.url} target="_blank" rel="noreferrer" title={x.licence}>{x.title}</a>{/each}
    </p>
  {/if}

  <div class="job">
    {#if actions.canEdit && job.previous}
      <button type="button" class="plain" title="Exchanges the results with the version from before the last run. Press again to come back." onclick={() => ui.leave(() => { actions.swap(); })}>Switch to the other version</button>
    {/if}
    {#if asking === "slim"}
      <Ask text="Delete the full-detail and rough meshes of this job, and its earlier version? The finished model stays. Run Shape again to rebuild them." yes="Free space" onyes={() => { asking = null; actions.slim(); }} onno={() => (asking = null)} />
    {:else if actions.canSlim}
      <button type="button" class="plain" onclick={() => (asking = "slim")}>Free space {#if bytes != null}<span>{formatBytes(bytes)} used</span>{/if}</button>
    {:else if bytes != null}<p>{formatBytes(bytes)} on disk</p>{/if}
    {#if actions.active}
      <button type="button" class="plain" onclick={() => actions.cancel()}>Cancel this job</button>
    {:else if asking === "delete"}
      <Ask text="Delete this job and its files?" yes="Delete" onyes={() => { asking = null; ui.leave(() => { actions.remove(); }); }} onno={() => (asking = null)} />
    {:else}
      <button type="button" class="plain" onclick={() => (asking = "delete")}>Delete this job</button>
    {/if}
  </div>
</Panel>

<style>
  .who {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }
  .title {
    flex: 1;
    display: grid;
    min-width: 0;
  }
  .title strong {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
    line-clamp: 2;
    overflow: hidden;
    font-weight: 600;
    overflow-wrap: anywhere;
  }
  .status {
    color: var(--muted);
  }
  .status.review {
    color: var(--turn);
    font-weight: 600;
  }
  .status.failed {
    color: var(--danger);
  }
  form {
    flex: 1;
    display: flex;
    gap: 6px;
    min-width: 0;
  }
  .icon,
  .tools button {
    padding: 7px;
    color: var(--muted);
  }
  .icon:hover,
  .tools button:hover {
    color: var(--text);
  }
  .change {
    display: flex;
    align-items: center;
    gap: 8px;
    width: 100%;
    min-height: 40px;
    padding: 6px 8px 6px 10px;
    text-align: left;
  }
  .change span {
    flex: 1;
  }
  .kept {
    margin: 8px 0 0;
    color: var(--muted);
    font-size: 13px;
  }
  .legend {
    display: flex;
    justify-content: flex-end;
    gap: 14px;
    margin: 14px 0 2px;
    color: var(--muted);
    font-size: 12px;
  }
  .legend span {
    display: flex;
    align-items: center;
    gap: 5px;
  }
  ol {
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .legend + ol {
    margin-top: 0;
  }
  .change ~ ol {
    margin-top: 4px;
  }
  li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto auto;
    align-items: center;
    column-gap: 8px;
    min-height: 34px;
    border-top: 1px solid var(--line);
  }
  ol:first-of-type li:first-child {
    border-top: 0;
  }
  .running .name,
  .review .name {
    font-weight: 600;
  }
  .pending .name,
  .queued .name {
    color: var(--muted);
  }
  .time {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  li.failed .time {
    color: var(--danger);
    font-weight: 600;
  }
  li.review .time {
    color: var(--turn);
  }
  .tools {
    display: flex;
    justify-content: flex-end;
  }
  li p,
  progress {
    grid-column: 1 / -1;
    margin: 0 0 8px;
    font-size: 13px;
    line-height: 19px;
    overflow-wrap: anywhere;
  }
  progress {
    width: 100%;
    height: 4px;
    accent-color: var(--accent);
  }
  li p {
    color: var(--muted);
  }
  li .error,
  .said {
    color: var(--danger);
  }
  li .doubt {
    color: var(--warn);
  }
  .doubt::first-letter {
    text-transform: uppercase;
  }
  .said {
    margin: 0 0 12px;
  }
  details {
    border-top: 1px solid var(--line);
  }
  summary {
    padding: 8px 0;
    border-radius: 4px;
    color: var(--muted);
    cursor: pointer;
  }
  .licence {
    margin: 12px 0 0;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
  }
  .job {
    display: grid;
    gap: 2px;
    margin: 20px -10px 0;
  }
  .job > button {
    display: flex;
    justify-content: space-between;
    padding: 7px 10px;
    text-align: left;
  }
  .job button span,
  .job p {
    color: var(--muted);
    font-weight: 400;
  }
  .job p {
    margin: 6px 10px;
  }
</style>
