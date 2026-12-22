<script lang="ts">
  import { getContext } from "svelte";
  import type { Manifest, Params, Setting } from "./api";

  // `values` holds only what the user changed; everything else uses the stage's default.
  // `ownShape`: the user supplied a rough mesh, so no rough-shape model runs.
  // `prefix` keeps the ids apart when the page shows this form more than once.
  let { stages, values = $bindable(), ownShape = false, prefix = "", cannot = $bindable("") }: { stages: Manifest[]; values: Params; ownShape?: boolean; prefix?: string; cannot?: string } = $props();

  const chooseModels = getContext<() => void>("models");

  const shown = (m: Manifest) => m.settings.filter((s) => s.type !== "path" && !s.hidden);

  function current(stage: string, s: Setting): unknown {
    return values[stage]?.[s.key] ?? s.default ?? (s.type === "bool" ? false : "");
  }

  function set(stage: string, s: Setting, raw: unknown) {
    const next = { ...(values[stage] ?? {}) };
    let value: unknown = raw;
    if (s.type === "int" || s.type === "float") {
      const n = typeof raw === "number" ? raw : Number(raw);
      value = raw === "" || Number.isNaN(n) ? undefined : s.type === "int" ? Math.round(n) : n;
    }
    if (value === undefined || value === s.default) delete next[s.key];
    else next[s.key] = value;
    apply(stage, next);
  }

  // The drawn views and the Pixal3D rough-shape model are only of use together, so choosing
  // the model switches the Turnaround stage, and leaving it switches the stage off again.
  const roughModel = (v: Params) => v.geometry?.rough_model ?? stages.find((m) => m.name === "geometry")?.settings.find((s) => s.key === "rough_model")?.default;
  const linked = $derived(stages.some((m) => m.name === "turnaround"));

  function apply(stage: string, next: Record<string, unknown>) {
    const before = roughModel(values) === "pixal3d";
    const changed = { ...values, [stage]: next };
    const after = roughModel(changed) === "pixal3d";
    if (linked && before !== after) changed.turnaround = withViews(changed, after);
    values = changed;
  }

  function withViews(v: Params, on: boolean): Record<string, unknown> {
    const { enabled: _, ...rest } = v.turnaround ?? {};
    return on ? { ...rest, enabled: true } : rest;
  }

  const drawn = $derived(values.turnaround?.enabled === true);
  const pixal = $derived(roughModel(values) === "pixal3d");
  const problem = $derived.by(() => {
    if (!linked) return null;
    if (drawn && ownShape) return "unused-own";
    if (drawn && !pixal) return "unused";
    if (!drawn && pixal && !ownShape) return "missing";
    return null;
  });

  // Choices whose model was not chosen or downloaded; the Models window changes that.
  const blocked = (m: Manifest, s: Setting, value: unknown) => m.unavailable?.[`${s.key}=${value}`];
  const runs = (m: Manifest) => {
    const s = m.settings.find((s) => s.key === "enabled");
    return !s || current(m.name, s) === true;
  };
  const gaps = $derived(
    stages.filter(runs).flatMap((m) => {
      const own = m.unavailable?.["enabled=true"];
      const picked = m.settings
        .filter((s) => s.choices && !(ownShape && s.key === "rough_model"))
        .map((s) => blocked(m, s, current(m.name, s)))
        .find(Boolean);
      const why = own ?? picked;
      return why ? [{ title: m.title, why }] : [];
    }),
  );

  // The first stage that cannot run, for whoever shows the start button.
  $effect(() => {
    cannot = gaps[0]?.title ?? "";
  });

  const changed = (stage: string) => Object.keys(values[stage] ?? {}).length;
</script>

{#each stages as m (m.name)}
  {#if shown(m).length}
    <details class="stage">
      <summary>
        <span>{m.title} settings</span>
        {#if changed(m.name)}
          <span class="badge">{changed(m.name)} changed</span>
          <button
            type="button"
            class="link"
            onclick={(e) => {
              e.preventDefault();
              apply(m.name, {});
            }}>Reset</button
          >
        {/if}
      </summary>
      {#if m.description}<p class="about">{m.description}</p>{/if}
      <div class="grid">
        {#each shown(m) as s (s.key)}
          {@const id = `${prefix}${m.name}-${s.key}`}
          <label for={id}>{s.label ?? s.key}</label>
          {#if s.type === "bool"}
            <input {id} type="checkbox" checked={current(m.name, s) === true} onchange={(e) => set(m.name, s, e.currentTarget.checked)} />
          {:else if s.choices}
            <select
              {id}
              value={String(current(m.name, s))}
              onchange={(e) => set(m.name, s, s.type === "string" ? e.currentTarget.value : Number(e.currentTarget.value))}
            >
              {#each s.choices as choice}
                {@const why = blocked(m, s, choice)}
                <option value={String(choice)} disabled={!!why} title={why}>{choice}{why ? " (not set up)" : ""}</option>
              {/each}
            </select>
          {:else if s.type === "string"}
            <input {id} type="text" value={String(current(m.name, s))} onchange={(e) => set(m.name, s, e.currentTarget.value)} />
          {:else}
            <input
              {id}
              type="number"
              min={s.min}
              max={s.max}
              step={s.type === "int" ? 1 : "any"}
              placeholder="default"
              value={current(m.name, s) as number | ""}
              onchange={(e) => set(m.name, s, e.currentTarget.value)}
            />
          {/if}
          {#if m.name === "geometry" && s.key === "rough_model" && pixal && drawn && !ownShape}
            <p class="note" role="status">Turnaround is switched on, because Pixal3D builds from its four views.</p>
          {/if}
          {#if s.help}<p class="help">{s.help}</p>{/if}
        {/each}
      </div>
    </details>
  {/if}
{/each}

{#if gaps.length}
  <div class="warning" role="status">
    <p>A job with these settings cannot run:</p>
    <ul>
      {#each gaps as gap}<li><strong>{gap.title}:</strong> {gap.why}</li>{/each}
    </ul>
    <button type="button" onclick={chooseModels}>Choose models</button>
  </div>
{/if}

{#if problem}
  <div class="warning" role="status">
    {#if problem === "missing"}
      <p>Pixal3D needs the four views that Turnaround draws, but Turnaround is off. The job will stop with an error.</p>
      <button type="button" onclick={() => (values = { ...values, turnaround: withViews(values, true) })}>Switch Turnaround on</button>
    {:else}
      <p>
        {problem === "unused-own"
          ? "Turnaround is on, but its views will not be used: the shape is built from your own rough mesh."
          : "Turnaround is on, but its views will not be used: only the Pixal3D rough-shape model builds from them."}
      </p>
      {#if problem === "unused"}
        <button type="button" onclick={() => apply("geometry", { ...(values.geometry ?? {}), rough_model: "pixal3d" })}>Use Pixal3D</button>
      {/if}
      <button type="button" onclick={() => (values = { ...values, turnaround: withViews(values, false) })}>Switch Turnaround off</button>
    {/if}
  </div>
{/if}

<style>
  .about {
    margin: 0;
    padding: 0 0.75rem 0.5rem;
    font-size: 0.82rem;
  }
  .note {
    grid-column: 1 / -1;
    margin: 0;
    font-size: 0.78rem;
    color: var(--accent);
  }
  .warning {
    margin-top: 0.5rem;
    padding: 0.6rem 0.75rem;
    border: 1px solid var(--gold);
    border-radius: var(--radius);
    font-size: 0.82rem;
  }
  .warning ul {
    margin: 0 0 0.5rem;
    padding-left: 1.1rem;
  }
  .warning p {
    margin: 0 0 0.5rem;
  }
  .warning p:last-child {
    margin-bottom: 0;
  }
  .stage {
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--panel);
  }
  .stage + :global(.stage) {
    margin-top: 0.5rem;
  }
  summary {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.55rem 0.75rem;
    cursor: pointer;
    font-weight: 600;
  }
  .badge {
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.05rem 0.45rem;
    border-radius: 999px;
    background: var(--accent-soft);
    color: var(--accent);
  }
  .grid {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 8.5rem;
    gap: 0.45rem 0.75rem;
    align-items: center;
    padding: 0.25rem 0.75rem 0.75rem;
  }
  .grid input[type="checkbox"] {
    justify-self: start;
  }
  .help {
    grid-column: 1 / -1;
    margin: -0.25rem 0 0.3rem;
    white-space: pre-line;
    font-size: 0.78rem;
    color: var(--muted);
  }
</style>
