<script lang="ts">
  import logo from "../lib/logo.svg";
  import { useStudio } from "../lib/studio.svelte";
  import Icon from "./Icon.svelte";
  import { PANELS, useUi } from "./ui.svelte";

  const studio = useStudio();
  const ui = useUi();
  const download = $derived(studio.download);
  const failed = $derived(!download?.running && download?.failed.length ? `${download.failed.map((f) => f.title).join(", ")} could not be set up. Press to see why.` : "");
  const percent = $derived(download?.running && download.fraction != null ? Math.round(download.fraction * 100) : null);
</script>

<nav aria-label="Anazurie">
  <button type="button" class="item logo" title="Anazurie: show only the model" aria-label="Anazurie, show only the model" onclick={() => ui.show(null)}><img src={logo} alt="" /></button>
  {#each PANELS as p (p.name)}
    {@const off = p.name !== "new" && !studio.selected}
    <button
      type="button"
      class="item"
      class:on={ui.panel === p.name}
      data-opens={p.name}
      aria-expanded={ui.panel === p.name}
      disabled={off}
      title={off ? "There is no model yet" : p.about}
      onclick={() => ui.toggle(p.name)}
    >
      <Icon name={p.name} />{p.title}
    </button>
  {/each}
  <span class="gap"></span>
  <button type="button" class="item" class:failed={!!failed} title={studio.downloadText || failed || "Choose the models that do the work"} onclick={studio.openModels}>
    <Icon name="models" />
    {failed ? "Failed" : download?.running ? (percent != null ? `${percent}%` : "Setting up") : "Models"}
    {#if download?.running}<span class="bar"><span style:width={`${percent ?? 15}%`}></span></span>{/if}
    <span class="aside-text">{studio.downloadText || failed}</span>
  </button>
</nav>

<style>
  nav {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    position: relative;
    z-index: 1;
    min-height: 0;
    padding: 10px 6px;
    overflow-y: auto;
    background: var(--rail);
  }
  .item {
    position: relative;
    display: grid;
    flex: none;
    gap: 3px;
    justify-items: center;
    align-content: center;
    width: 60px;
    height: 54px;
    padding: 4px 0;
    border: 0;
    background: none;
    color: var(--muted);
    font-size: 12px;
    font-stretch: 92%;
    line-height: 16px;
  }
  nav .item:hover:not(:disabled) {
    background: var(--panel);
    color: var(--text);
  }
  nav .item.on {
    background: var(--raised);
    color: var(--text);
    font-weight: 600;
  }
  nav .item:disabled {
    color: #8b8277;
  }
  /* A bar as well as a ground: what is open must not look like what is only pointed at. */
  nav .item.on::before {
    content: "";
    position: absolute;
    left: 0;
    top: 12px;
    bottom: 12px;
    width: 3px;
    border-radius: 2px;
    background: var(--accent);
  }
  .logo {
    margin-bottom: 6px;
  }
  .logo img {
    width: 32px;
    height: 32px;
  }
  .gap {
    flex: 1;
  }
  .failed {
    color: var(--danger);
  }
  .bar {
    width: 44px;
    height: 3px;
    border-radius: 2px;
    background: var(--edge);
    overflow: hidden;
  }
  .bar span {
    display: block;
    height: 100%;
    background: var(--accent);
  }
  @media (max-height: 640px) {
    .item {
      height: 46px;
    }
  }
  @media (max-width: 760px) {
    nav {
      flex-direction: row;
      padding: 4px 8px;
      overflow: auto hidden;
    }
    .logo {
      display: none;
    }
  }
</style>
