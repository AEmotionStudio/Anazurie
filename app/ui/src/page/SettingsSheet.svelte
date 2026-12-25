<script lang="ts">
  import { tick } from "svelte";
  import type { Manifest } from "../lib/api";
  import type { SettingsForm } from "../lib/settings.svelte";
  import type { JobActions } from "../lib/jobActions.svelte";
  import { advancedSettings, mainSettings, phasesOf, stepAbout, stepName, switchOf, visibleSettings } from "../lib/steps";
  import { useStudio } from "../lib/studio.svelte";
  import FormNotices from "./FormNotices.svelte";
  import MakeBar from "./MakeBar.svelte";
  import Panel from "./Panel.svelte";
  import SettingRow from "./SettingRow.svelte";
  import Switch from "./Switch.svelte";
  import { useUi } from "./ui.svelte";

  // Every setting of every step: the steps left, one of them right. For the next model, or for the job given with `actions`.
  let { form, actions = null }: { form: SettingsForm; actions?: JobActions | null } = $props();
  const studio = useStudio();
  const ui = useUi();
  const prefix = $derived(actions ? `t-${actions.job.id}-` : "t-");
  let text = $state("");
  let searchBox: HTMLInputElement;
  let right: HTMLDivElement;
  /** Steps that were switched along with another one. */
  let along = $state<{ on: boolean; names: string[] } | null>(null);

  const groups = $derived(phasesOf(form.stages).map((p) => p.steps.filter((m) => visibleSettings(m).length)).filter((g) => g.length));
  const found = $derived(text.trim() ? form.search(text) : null);
  const m = $derived(ui.step ? (form.stage(ui.step) ?? form.stages[0]) : undefined);
  const gapsIn = $derived(new Set(form.gaps.map((g) => g.stage)));
  // The same step can hold many of the settings listed: name it once.
  const byStep = $derived.by(() => {
    const list = found ?? (m ? [] : form.changes);
    const steps = new Map<Manifest, typeof list>();
    for (const x of list) steps.set(x.stage, [...(steps.get(x.stage) ?? []), x]);
    return [...steps];
  });

  /** On, with all it needs: Low-poly UVs is on by default but does nothing until there is a low-poly mesh. */
  const works = (step: Manifest) => form.runs(step) && !form.missing(step.name).length;

  function open(step: string) {
    ui.step = step;
    text = "";
    tick().then(() => (right.scrollTop = 0));
  }
  function flip(step: Manifest, on: boolean) {
    const others = form.switchStage(step.name, on);
    along = others.length ? { on, names: others.map(stepName) } : null;
  }
  function undo() {
    if (actions) form.undo();
    else studio.undoPreset();
    along = null;
  }
  function back() {
    ui.sheet = false;
  }
  export function search() {
    searchBox.focus();
  }
</script>

<svelte:window
  onkeydown={(e) => {
    if (e.key !== "/" || e.ctrlKey || e.metaKey || (e.target as Element).closest("input, textarea, select, dialog")) return;
    e.preventDefault();
    search();
  }}
/>

<Panel title={actions ? `Settings for ${actions.job.name}` : "Settings for the next model"} width={800} beside={284} onclose={back} closeLabel="Back">
  {#snippet tool()}
    <div class="find">
      <input type="search" placeholder="Search all settings" aria-label="Search all settings" bind:value={text} bind:this={searchBox} />
    </div>
  {/snippet}
  <div class="two">
    <nav aria-label="Steps">
      <button type="button" class="step" class:on={!ui.step && !found} aria-current={!ui.step && !found ? "true" : undefined} onclick={() => open("")}>Changed<span class="count">{form.changes.length || "None"}</span></button>
      {#each groups as group, i (i)}
        <ul>
          {#each group as step (step.name)}
            {@const sw = switchOf(step)}
            {@const n = form.changed(step.name)}
            {@const here = m?.name === step.name && !found}
            <li class:here class:off={!works(step)}>
              <button type="button" class="step" aria-current={here ? "true" : undefined} onclick={() => open(step.name)}>
                <span class="title">{stepName(step)}</span>
                {#if gapsIn.has(step.name)}<span class="gap" title="No model for it yet">No model</span>
                {:else if n}<span class="count" title={`${n} changed`}>{n}</span>{/if}
              </button>
              {#if sw}<Switch checked={works(step)} label={stepName(step)} onchange={(on) => flip(step, on)} />{/if}
            </li>
          {/each}
        </ul>
      {/each}
    </nav>
    <div class="right" bind:this={right}>
      {#if along}
        <p class="along" role="status">{along.names.join(", ")} {along.names.length > 1 ? "were" : "was"} switched {along.on ? "on, because this step needs" : "off too, because without this step there is nothing for"} {along.names.length > 1 ? "them" : "it"}{along.on ? "" : " to work on"}. <button type="button" class="link" onclick={undo}>Undo</button></p>
      {:else if form.before}
        <p class="along" role="status">Your earlier settings were replaced. <button type="button" class="link" onclick={undo}>Undo</button></p>
      {/if}
      <FormNotices {form} />
      {#if found || !m}
        <h3>{found ? `Found for "${text.trim()}"` : "Everything that was changed"}</h3>
        {#each byStep as [step, list] (step.name)}
          <h4><button type="button" class="link" onclick={() => open(step.name)}>{stepName(step)}</button></h4>
          {#each list as x (x.setting.key)}<SettingRow {form} m={step} s={x.setting} {prefix} {flip} />{/each}
        {:else}
          <p class="none">{found ? "No setting matches." : "Every setting is at its default."}</p>
        {/each}
      {:else}
        {@const main = mainSettings(m)}
        {@const rest = advancedSettings(m)}
        {@const sw = switchOf(m)}
        {#key m.name}
          <div class="about">
            <h3>{stepName(m)}</h3>
            {#if form.changed(m.name)}<button type="button" onclick={() => form.reset(m.name)}>Reset step</button>{/if}
          </div>
          <p class="help">{stepAbout(m)}</p>
          <details class="long">
            <summary>More about this step</summary>
            <p>{m.description}</p>
            {#if m.title !== stepName(m)}<p>In messages it is called {m.title}.</p>{/if}
          </details>
          {#if sw && !works(m)}
            <p class="offline">This step is off. <button type="button" onclick={() => flip(m, true)}>Switch on</button></p>
          {/if}
          {#each main as s (s.key)}<SettingRow {form} {m} {s} {prefix} {flip} />{/each}
          {#if rest.length}
            {@const n = rest.filter((s) => form.isChanged(m.name, s)).length}
            <details class="rest" open={!main.length || n > 0}>
              <summary>{rest.length} more {rest.length === 1 ? "setting" : "settings"}{n ? `, ${n} changed` : ""}</summary>
              {#each rest as s (s.key)}<SettingRow {form} {m} {s} {prefix} {flip} />{/each}
            </details>
          {/if}
        {/key}
      {/if}
    </div>
  </div>
  {#snippet footer()}
    {#if actions}
      {#if actions.refused}<p class="refused" role="alert">{actions.refused}</p>{/if}
      <div class="foot">
        <span class="what">{actions.changes.length ? `Changed: ${actions.changes.map(stepName).join(", ")}. The steps after it run again too.` : "Nothing changed yet."}</span>
        {#if actions.changes.length}<button type="button" class="plain" onclick={() => actions!.edit()}>Undo changes</button>{/if}
        <button type="button" class="primary" disabled={!actions.changes.length || actions.busy} onclick={() => ui.leave(async () => { if (await actions!.runChanged()) ui.sheet = false; })}>
          {actions.changes.length ? `Run again from ${stepName(actions.changes[0])}` : "Run again"}
        </button>
      </div>
    {:else}
      <div class="foot make"><button type="button" class="plain" onclick={back}>Back</button><MakeBar /></div>
    {/if}
  {/snippet}
</Panel>

<style>
  .find {
    flex: 0 1 280px;
    min-width: 140px;
  }
  .find input {
    width: 100%;
  }
  .two {
    display: grid;
    grid-template-columns: 232px minmax(0, 1fr);
    height: calc(100% + 26px);
    margin: -6px -20px -20px;
    border-top: 1px solid var(--line);
  }
  nav {
    min-height: 0;
    padding: 8px;
    overflow-y: auto;
    border-right: 1px solid var(--line);
  }
  ul {
    margin: 8px 0 0;
    padding: 0;
    list-style: none;
  }
  li {
    display: flex;
    align-items: center;
    padding-right: 6px;
    border-radius: 6px;
  }
  .step {
    flex: 1;
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
    width: 100%;
    text-align: left;
  }
  nav .step {
    min-height: 29px;
    padding: 4px 10px;
    border: 0;
    background: none;
    line-height: 20px;
  }
  li:hover,
  nav > .step:hover {
    background: var(--raised);
  }
  li.here,
  nav > .step.on {
    background: var(--accent-soft);
  }
  .here .step,
  .step.on {
    font-weight: 600;
  }
  li.off .title {
    color: var(--muted);
  }
  .title {
    flex: 1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .count {
    margin-left: auto;
    color: var(--accent);
    font-variant-numeric: tabular-nums;
  }
  .gap {
    color: var(--warn);
    font-size: 12px;
  }
  .right {
    container-type: inline-size;
    min-height: 0;
    padding: 16px 20px 24px;
    overflow-y: auto;
  }
  .about {
    display: flex;
    align-items: center;
    gap: 12px;
    min-height: 34px;
  }
  h3 {
    flex: 1;
    margin: 0;
    font-size: 17px;
    font-weight: 600;
    line-height: 24px;
  }
  h4 {
    margin: 18px 0 4px;
    font-size: 14px;
  }
  .help {
    margin: 0;
    color: var(--muted);
  }
  summary {
    width: fit-content;
    padding: 4px 0;
    border-radius: 4px;
    color: var(--accent);
    font-weight: 500;
    cursor: pointer;
  }
  .long {
    margin-bottom: 12px;
    font-size: 13px;
  }
  .long p {
    max-width: 62ch;
    margin: 4px 0 8px;
    color: var(--muted);
    line-height: 19px;
    white-space: pre-line;
  }
  .rest {
    border-top: 1px solid var(--line);
  }
  .rest > summary {
    padding: 12px 0;
  }
  .offline {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 0 0 12px;
    padding: 8px 8px 8px 14px;
    border-radius: 6px;
    background: var(--field);
  }
  .along {
    margin: 0 0 14px;
    padding: 10px 14px;
    border-radius: 6px;
    background: var(--field);
  }
  .none {
    color: var(--muted);
  }
  .foot {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .foot .what {
    flex: 1;
    color: var(--muted);
  }
  .refused {
    margin: 0 0 10px;
    color: var(--danger);
  }
  .foot.make {
    align-items: end;
    justify-content: space-between;
  }
  .foot.make :global(.make) {
    flex: 1;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: flex-end;
    gap: 6px 16px;
  }
  .foot.make :global(.make p) {
    flex: 1 1 220px;
  }
  .foot.make :global(.make .primary) {
    min-height: 36px;
    order: 1;
  }
  @media (max-width: 1080px) {
    .two {
      grid-template-columns: 200px minmax(0, 1fr);
    }
    .find {
      flex-basis: 190px;
    }
  }
  @media (max-width: 760px) {
    .two {
      grid-template-columns: 1fr;
      grid-template-rows: 180px 1fr;
    }
    nav {
      border-right: 0;
      border-bottom: 1px solid var(--line);
    }
  }
</style>
