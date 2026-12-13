<script lang="ts">
  import type { Manifest, Params, Setting } from "./api";

  // `values` holds only what the user changed; everything else uses the stage's default.
  let { stages, values = $bindable() }: { stages: Manifest[]; values: Params } = $props();

  const shown = (m: Manifest) => m.settings.filter((s) => s.type !== "path");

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
    values = { ...values, [stage]: next };
  }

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
              values = { ...values, [m.name]: {} };
            }}>Reset</button
          >
        {/if}
      </summary>
      <div class="grid">
        {#each shown(m) as s (s.key)}
          {@const id = `${m.name}-${s.key}`}
          <label for={id} title={s.help ?? ""}>{s.label ?? s.key}</label>
          {#if s.type === "bool"}
            <input {id} type="checkbox" checked={current(m.name, s) === true} onchange={(e) => set(m.name, s, e.currentTarget.checked)} />
          {:else if s.choices}
            <select
              {id}
              value={String(current(m.name, s))}
              onchange={(e) => set(m.name, s, s.type === "string" ? e.currentTarget.value : Number(e.currentTarget.value))}
            >
              {#each s.choices as choice}
                <option value={String(choice)}>{choice}</option>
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
          {#if s.help}<p class="help">{s.help}</p>{/if}
        {/each}
      </div>
    </details>
  {/if}
{/each}

<style>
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
    font-size: 0.78rem;
    color: var(--muted);
  }
</style>
