<script lang="ts">
  import { cancelJob, continueJob, deleteJob, fileUrl, formatSeconds, rerunJob, type Job, type Manifest, type Params } from "./api";

  let {
    job,
    stages,
    selected,
    now,
    onselect,
    onerror,
  }: {
    job: Job;
    stages: Manifest[];
    selected: boolean;
    now: number;
    onselect: () => void;
    onerror: (message: string) => void;
  } = $props();

  const labels: Record<string, string> = {
    pending: "Not started",
    queued: "Waiting",
    running: "Running",
    done: "Done",
    review: "Your turn",
    failed: "Failed",
    cancelled: "Cancelled",
  };

  const active = $derived(job.status === "queued" || job.status === "running");
  const thumbnail = $derived.by(() => {
    const image = job.params.geometry?.image ?? job.params.texture?.image;
    return typeof image === "string" ? fileUrl(job.id, image) : null;
  });
  let confirmDelete = $state(false);

  async function attempt(action: () => Promise<unknown>) {
    try {
      await action();
    } catch (error) {
      onerror(error instanceof Error ? error.message : String(error));
    }
  }

  function rerun(from: string, newSeed: boolean) {
    let params: Params | undefined;
    if (newSeed) {
      const stage = stages.find((m) => m.name === from);
      if (stage?.settings.some((s) => s.key === "seed")) {
        const old = { ...(job.params[from] ?? {}) };
        // File wiring stays on the server; only send plain settings back.
        for (const s of stage.settings) if (s.type === "path") delete old[s.key];
        params = { [from]: { ...old, seed: Math.floor(Math.random() * 1_000_000) } };
      }
    }
    return attempt(() => rerunJob(job.id, from, params));
  }

  const hasSeed = (name: string) => stages.find((m) => m.name === name)?.settings.some((s) => s.key === "seed") ?? false;
</script>

<article class="card" class:selected>
  <button type="button" class="head" onclick={onselect} aria-pressed={selected}>
    {#if thumbnail}<img src={thumbnail} alt="" />{/if}
    <span class="name">{job.name}</span>
    <span class="chip {job.status}">{labels[job.status]}</span>
  </button>

  <ol>
    {#each stages as m (m.name)}
      {@const s = job.stages[m.name]}
      {#if s}
        <li>
          <div class="row">
            <span class="stage">{m.title}</span>
            <span class="state {s.status}">
              {#if s.status === "running" && s.started}
                {formatSeconds(now / 1000 - s.started)}
              {:else if s.status === "done" && Object.keys(s.outputs).length === 0}
                Skipped
              {:else if (s.status === "done" || s.status === "review") && s.seconds != null}
                {formatSeconds(s.seconds)}
              {:else}
                {labels[s.status]}
              {/if}
            </span>
          </div>
          {#if s.status === "running"}
            <progress max="1" value={s.fraction ?? undefined}></progress>
            {#if s.message}<p class="message">{s.message}</p>{/if}
          {/if}
          {#if s.error}<p class="error">{s.error}</p>{/if}
          {#if !active && s.status !== "pending" && job.status !== "review"}
            <div class="again">
              <button type="button" class="link" onclick={() => rerun(m.name, false)}>Run again from here</button>
              {#if hasSeed(m.name)}
                <button type="button" class="link" onclick={() => rerun(m.name, true)}>…with a new seed</button>
              {/if}
            </div>
          {/if}
        </li>
      {/if}
    {/each}
  </ol>

  {#if job.status === "review"}
    {@const paused = stages.find((m) => job.stages[m.name]?.status === "review")}
    <div class="approve">
      <p>The rough shape is ready. Look at it in the viewer: the detail pass keeps this shape, so a wrong shape is cheaper to redo now.</p>
      <button type="button" class="primary" onclick={() => attempt(() => continueJob(job.id))}>Looks right, add detail</button>
      {#if paused}
        <button type="button" onclick={() => rerun(paused.name, true)}>Try another shape</button>
      {/if}
    </div>
  {/if}

  <div class="actions">
    {#if active}
      <button type="button" onclick={() => attempt(() => cancelJob(job.id))}>Cancel</button>
    {:else if confirmDelete}
      <span>Delete this job and its files?</span>
      <button type="button" class="danger" onclick={() => attempt(() => deleteJob(job.id))}>Delete</button>
      <button type="button" onclick={() => (confirmDelete = false)}>Keep</button>
    {:else}
      <button type="button" onclick={() => (confirmDelete = true)}>Delete</button>
    {/if}
  </div>
</article>

<style>
  .card {
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
    padding: 0.6rem;
  }
  .card.selected {
    border-color: var(--accent);
  }
  .head {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    width: 100%;
    padding: 0;
    border: 0;
    background: none;
    color: inherit;
    text-align: left;
  }
  .head img {
    width: 44px;
    height: 44px;
    object-fit: cover;
    border-radius: 6px;
    background: #fff;
  }
  .name {
    flex: 1;
    min-width: 0;
    font-weight: 600;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .chip {
    font-size: 0.72rem;
    padding: 0.1rem 0.5rem;
    border-radius: 999px;
    background: var(--line);
    white-space: nowrap;
  }
  .chip.running,
  .chip.queued {
    background: var(--accent-soft);
    color: var(--accent);
  }
  .chip.review {
    background: #4a3d16;
    color: #ffd479;
  }
  .approve {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.6rem;
    padding: 0.6rem;
    border-radius: 8px;
    background: #2a2618;
    font-size: 0.84rem;
  }
  .approve p {
    flex-basis: 100%;
    margin: 0;
  }
  .chip.done {
    background: #1f3b2a;
    color: #7fd69b;
  }
  .chip.failed {
    background: #47211f;
    color: #ff9c92;
  }
  ol {
    list-style: none;
    margin: 0.6rem 0 0;
    padding: 0;
  }
  li + li {
    margin-top: 0.4rem;
  }
  .row {
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.86rem;
  }
  .state {
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .state.failed {
    color: #ff9c92;
  }
  progress {
    width: 100%;
    height: 6px;
    margin-top: 0.25rem;
    accent-color: var(--accent);
  }
  .message,
  .error {
    margin: 0.2rem 0 0;
    font-size: 0.78rem;
    color: var(--muted);
    overflow-wrap: anywhere;
  }
  .error {
    color: #ff9c92;
  }
  .again {
    display: flex;
    gap: 0.75rem;
    font-size: 0.78rem;
  }
  .actions {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.5rem;
    margin-top: 0.6rem;
    font-size: 0.82rem;
  }
</style>
