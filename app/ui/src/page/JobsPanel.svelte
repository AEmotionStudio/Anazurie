<script lang="ts">
  import { formatBytes, type Job } from "../lib/api";
  import { useStudio } from "../lib/studio.svelte";
  import Ask from "./Ask.svelte";
  import Panel from "./Panel.svelte";
  import Thumb from "./Thumb.svelte";
  import { madeAt, useUi } from "./ui.svelte";

  // All jobs with their size, to find one, or to clear several away at once.
  const studio = useStudio();
  const ui = useUi();
  let text = $state("");
  let only = $state<"all" | "active" | "review" | "failed">("all");
  let ticked = $state<string[]>([]);
  let asking = $state<"delete" | "slim" | "slimAll" | null>(null);
  let working = $state(false);

  const fits: Record<typeof only, (j: Job) => boolean> = {
    all: () => true,
    active: (j) => j.status === "running" || j.status === "queued",
    review: (j) => j.status === "review",
    failed: (j) => j.status === "failed" || j.status === "cancelled",
  };
  const FILTERS: [typeof only, string][] = [
    ["all", "All"],
    ["active", "Working"],
    ["review", "Your turn"],
    ["failed", "Failed"],
  ];
  const order = $derived([...studio.needsYou, ...studio.working, ...studio.waiting, ...studio.finished]);
  const shown = $derived(order.filter((j) => fits[only](j) && j.name.toLowerCase().includes(text.trim().toLowerCase())));
  const chosen = $derived(ticked.filter((id) => shown.some((j) => j.id === id)));
  const slims = $derived(chosen.filter((id) => studio.actionsFor(id).canSlim));

  const flip = (id: string) => (ticked = ticked.includes(id) ? ticked.filter((x) => x !== id) : [...ticked, id]);
  async function each(ids: string[], what: "remove" | "slim") {
    asking = null;
    working = true;
    const refused: string[] = [];
    for (const id of ids) {
      const actions = studio.actionsFor(id);
      if (!(await actions[what]())) refused.push(`${actions.job.name}: ${actions.refused}`);
    }
    working = false;
    ticked = [];
    studio.problem = refused.join(" ");
  }
  const clear = () => {
    const ids = chosen;
    if (studio.selectedId && ids.includes(studio.selectedId)) ui.leave(() => void each(ids, "remove"));
    else each(ids, "remove");
  };
</script>

<Panel title="All jobs" width={400}>
  {#snippet head()}
    <div class="top">
      <input type="search" placeholder="Search by name" aria-label="Search the jobs by name" bind:value={text} />
      <div class="choices" role="group" aria-label="Which jobs">
        {#each FILTERS as [key, name] (key)}<button type="button" aria-pressed={only === key} onclick={() => (only = key)}>{name}</button>{/each}
      </div>
    </div>
  {/snippet}
  <ul>
    {#each shown as job (job.id)}
      {@const actions = studio.actionsFor(job.id)}
      <li class:on={job.id === studio.selectedId}>
        <input type="checkbox" aria-label={`Select ${job.name}`} disabled={actions.active} title={actions.active ? "Cancel it first" : "Select"} checked={ticked.includes(job.id)} onchange={() => flip(job.id)} />
        <button type="button" onclick={() => ui.leave(() => studio.select(job.id))} aria-current={job.id === studio.selectedId ? "true" : undefined}>
          <Thumb {actions} size={40} />
          <span class="text">
            <span class="name" title={job.name}>{job.name}</span>
            <span class="facts"><span class={job.status}>{actions.status}</span><span>{madeAt(job.created, studio.now)}</span>{#if studio.disk?.jobs[job.id] != null}<span>{formatBytes(studio.disk.jobs[job.id])}</span>{/if}</span>
          </span>
        </button>
      </li>
    {:else}<li class="none">No job matches.</li>{/each}
  </ul>
  {#snippet footer()}
    {#if studio.problem}<p class="problem" role="alert">{studio.problem}</p>{/if}
    {#if asking === "delete"}
      <Ask text={`Delete ${chosen.length === 1 ? "this job and its" : `these ${chosen.length} jobs and their`} files?`} yes="Delete" onyes={clear} onno={() => (asking = null)} />
    {:else if asking === "slim"}
      <Ask text="Delete the full-detail and rough meshes, and the earlier versions, of the selected jobs? The finished models stay." yes="Free space" onyes={() => each(slims, "slim")} onno={() => (asking = null)} />
    {:else if asking === "slimAll"}
      <Ask text="Delete the full-detail and rough meshes, and the earlier versions, of every finished job? The finished models stay." yes="Free space" onyes={() => { asking = null; studio.freeSpace(); }} onno={() => (asking = null)} />
    {:else if chosen.length}
      <div class="foot">
        <span>{chosen.length} selected</span>
        <button type="button" disabled={!slims.length || working} onclick={() => (asking = "slim")}>Free space</button>
        <button type="button" class="danger" disabled={working} onclick={() => (asking = "delete")}>Delete</button>
        <button type="button" class="plain" onclick={() => (ticked = [])}>Clear</button>
      </div>
    {:else if studio.disk}
      <div class="foot">
        <span>{formatBytes(studio.disk.total)} used{#if studio.disk.free != null}, {formatBytes(studio.disk.free)} free{/if}</span>
        <button type="button" onclick={() => (asking = "slimAll")}>Free space</button>
      </div>
    {/if}
  {/snippet}
</Panel>

<style>
  .top {
    display: grid;
    gap: 10px;
    padding: 0 20px 10px;
  }
  .top input {
    width: 100%;
  }
  .top .choices {
    display: flex;
  }
  .top .choices button {
    flex: 1;
  }
  ul {
    margin: 0 -10px;
    padding: 0;
    list-style: none;
  }
  li {
    display: flex;
    align-items: center;
    padding-left: 10px;
    border-radius: 6px;
  }
  li:hover {
    background: var(--raised);
  }
  li.on {
    background: var(--accent-soft);
  }
  li > button {
    flex: 1;
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
    padding: 6px 10px;
    text-align: left;
  }
  ul li > button {
    border: 0;
    background: none;
  }
  .text {
    flex: 1;
    display: grid;
    min-width: 0;
  }
  .name {
    overflow: hidden;
    font-weight: 600;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .facts {
    display: flex;
    gap: 12px;
    color: var(--muted);
    font-size: 13px;
    font-weight: 400;
    white-space: nowrap;
  }
  .facts .failed {
    color: var(--danger);
  }
  .facts .review {
    color: var(--turn);
    font-weight: 600;
  }
  .none {
    padding: 10px;
    color: var(--muted);
  }
  .foot {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .foot span {
    flex: 1;
    color: var(--muted);
  }
  .problem {
    margin: 0 0 10px;
    color: var(--danger);
  }
</style>
