<script lang="ts">
  import type { Manifest, Setting } from "../lib/api";
  import FormatTicks from "../lib/FormatTicks.svelte";
  import type { SettingsForm } from "../lib/settings.svelte";
  import { choiceHelp, choiceName, generalHelp, shortHelp, stepName, valueName } from "../lib/steps";
  import Icon from "./Icon.svelte";
  import Switch from "./Switch.svelte";
  import { split } from "./ui.svelte";

  // One setting: name and one line of help left, its control right. `prefix` keeps the ids of two forms apart; `flip` switches a step
  // with those it needs.
  let { form, m, s, prefix, flip }: { form: SettingsForm; m: Manifest; s: Setting; prefix: string; flip: (step: Manifest, on: boolean) => void } = $props();
  const id = $derived(`${prefix}${m.name}-${s.key}`);
  const value = $derived(form.current(m.name, s));
  const changed = $derived(form.isChanged(m.name, s));
  const name = $derived(s.label ?? s.key);
  const short = $derived(shortHelp(m.name, s));
  const line = $derived(short || generalHelp(s).split("\n")[0]);
  // What the choice made means, in one sentence, where the line above does not say it.
  const about = $derived.by(() => {
    if (!s.choices || (short && !changed)) return "";
    const [first] = split(choiceHelp(s, value));
    const label = choiceName(m.name, s.key, value);
    return !first || first.startsWith(label) ? first : `${label}: ${first[0].toLowerCase()}${first.slice(1)}`;
  });
  const more = $derived(!!s.help && s.help.trim() !== line);
  const why = $derived(s.choices || s.type === "bool" ? form.blocked(m, s, value) : undefined);
  const wide = $derived(s.type === "string" && !s.choices);
  let open = $state(false);
</script>

{#snippet toggle()}
  {#if more}<button type="button" class="link more" aria-expanded={open} onclick={() => (open = !open)}>{open ? "Less" : "More"}<span class="aside-text"> about {name}</span></button>{/if}
{/snippet}

<div class="row" class:wide data-setting={`${m.name}.${s.key}`}>
  <div class="text">
    <label for={id}>{name}</label>
    {#if changed}
      <span class="changed">changed</span>
      <button type="button" class="link" title={`Back to ${valueName(m.name, s, s.default)}`} onclick={() => form.resetSetting(m.name, s)}>Reset<span class="aside-text"> {name}</span></button>
    {/if}
    {#if line && !open}<p class="help" class:cut={!short} id={`${id}-help`}>{line}{#if short && !about}{" "}{@render toggle()}{/if}</p>{/if}
    {#if about && !open}<p class="help">{about}</p>{/if}
    {#if open}<p class="help full" id={`${id}-help`}>{s.help}</p>{/if}
    {#if why}<p class="why">{why}</p>{/if}
    {#if m.name === "geometry" && s.key === "rough_model" && form.pixal && form.drawn && !form.ownShape}
      <p class="help" role="status">Four views is switched on, because Pixal3D builds from them.</p>
    {/if}
    {#if open || !short || about}{@render toggle()}{/if}
  </div>
  <div class="control">
    {#if s.type === "bool"}
      <Switch {id} checked={value === true} onchange={(on) => (s.key === "enabled" ? flip(m, on) : form.set(m.name, s, on))} />
    {:else if s.choices}
      <select {id} value={String(value)} aria-describedby={`${id}-help`} onchange={(e) => form.setChoice(m.name, s, e.currentTarget.value)}>
        {#each s.choices as choice (choice)}
          {@const blocked = form.blocked(m, s, choice)}
          <option value={String(choice)} disabled={!!blocked} title={blocked}>{choiceName(m.name, s.key, choice)}{blocked ? " (not set up)" : ""}</option>
        {/each}
      </select>
    {:else if s.key === "formats"}
      <FormatTicks {form} {m} {s} {id} />
    {:else if s.type === "string"}
      <input {id} type="text" value={String(value)} aria-describedby={`${id}-help`} onchange={(e) => form.set(m.name, s, e.currentTarget.value)} />
    {:else}
      <input
        {id}
        type="number"
        min={s.min}
        max={s.max}
        step={s.type === "int" ? 1 : "any"}
        placeholder="Default"
        value={value as number | ""}
        title={s.min != null && s.max != null ? `From ${s.min} to ${s.max}` : undefined}
        aria-describedby={`${id}-help`}
        onchange={(e) => form.set(m.name, s, e.currentTarget.value)}
      />
      {#if s.key === "seed"}<button type="button" class="seed" title="A new seed" aria-label={`A new seed for ${stepName(m)}`} onclick={() => form.newSeed(m.name)}><Icon name="seed" /></button>{/if}
    {/if}
  </div>
</div>

<style>
  .row {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 196px;
    gap: 6px 24px;
    padding: 14px 0;
    border-top: 1px solid var(--line);
  }
  .row.wide {
    grid-template-columns: minmax(0, 1fr);
  }
  label {
    font-weight: 600;
  }
  .changed {
    margin-left: 8px;
    color: var(--accent);
    font-size: 13px;
  }
  .changed + button {
    margin-left: 8px;
    font-size: 13px;
  }
  .help,
  .why {
    max-width: 60ch;
    margin: 2px 0 0;
    color: var(--muted);
    font-size: 13px;
    line-height: 19px;
    overflow-wrap: anywhere;
  }
  .why {
    color: var(--warn);
  }
  .cut {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .full {
    white-space: pre-line;
  }
  .row .more {
    min-height: 19px;
    padding: 0;
    font-size: 13px;
    line-height: 19px;
  }
  .control {
    display: flex;
    gap: 6px;
    align-items: start;
    justify-content: flex-end;
  }
  .control input {
    min-width: 0;
  }
  .seed {
    padding: 6px;
  }
  @container (max-width: 420px) {
    .row {
      grid-template-columns: minmax(0, 1fr);
    }
    .control {
      justify-content: flex-start;
    }
  }
</style>
