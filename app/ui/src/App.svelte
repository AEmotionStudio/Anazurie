<script lang="ts">
  // What stands around the page: the state with its one live connection, the window for models, the line about a lost
  // connection and the tab's title.
  import { onMount } from "svelte";
  import Models from "./lib/Models.svelte";
  import { createStudio } from "./lib/studio.svelte";
  import Page from "./page/Page.svelte";

  const studio = createStudio();
  studio.watch();
  onMount(() => studio.connect());
  $effect(() => {
    document.title = studio.title;
  });

  // A file dropped beside a place for files would replace the page with that file.
  function stray(event: DragEvent) {
    const files = event.dataTransfer?.types.includes("Files");
    if (files && !event.defaultPrevented && !(event.target as Element).closest?.("input[type=file]")) event.preventDefault();
  }
</script>

<svelte:window ondragover={stray} ondrop={stray} />

{#if studio.lost}<p class="lost" role="alert">{studio.lost}</p>{/if}

{#if studio.choosing && studio.modelList}
  <Models
    list={studio.modelList}
    download={studio.download}
    onsaved={(d) => {
      studio.download = d;
      studio.modelsChanged();
    }}
    onclose={() => (studio.choosing = false)}
  />
{/if}

<div class="below"><Page /></div>

<style>
  /* The line about a lost connection stands above the page, which fills what is left of the window. */
  :global(#app) {
    display: flex;
    flex-direction: column;
  }
  .below {
    flex: 1;
    min-height: 0;
  }
  .lost {
    flex: none;
    margin: 0;
    padding: 0.6rem 1rem;
    background: var(--lost);
    color: var(--on-lost);
    text-align: center;
  }
</style>
