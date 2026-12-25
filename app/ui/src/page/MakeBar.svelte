<script lang="ts">
  import { useStudio } from "../lib/studio.svelte";
  import { useUi } from "./ui.svelte";

  // What will be made, why not, and the one main button of this place.
  const studio = useStudio();
  const ui = useUi();
</script>

<div class="make">
  <p class="what" class:problem={studio.meshUseless && !studio.sending} role="status">
    {#if studio.sending}
      Sending {studio.source === "text" ? "your description" : studio.photos.length > 1 ? `${studio.photos.length} photos, one after the other` : "your files"}.
    {:else if studio.meshUseless}{studio.blocked}
    {:else}{studio.summary}{/if}
  </p>
  {#if studio.meshUseless}
    <p><button type="button" class="link" onclick={() => studio.remove("mesh")}>Go on without the mesh</button></p>
  {:else if studio.ready && studio.blocked}
    <p class="stop">{studio.blocked} <button type="button" class="link" onclick={studio.openModels}>Choose models</button></p>
  {/if}
  {#if studio.meshWarning}<p class="stop" role="status">{studio.meshWarning}</p>{/if}
  {#if studio.problem}<p class="problem" role="alert">{studio.problem}</p>{/if}
  <button type="button" class="primary" disabled={!studio.canStart} onclick={() => ui.start()}>{studio.startLabel}</button>
</div>

<style>
  .make {
    display: grid;
    gap: 10px;
  }
  p {
    margin: 0;
    overflow-wrap: anywhere;
  }
  .what {
    color: var(--text);
  }
  .problem {
    max-height: 100px;
    overflow-y: auto;
    color: var(--danger);
  }
  .stop {
    color: var(--warn);
  }
  .primary {
    min-height: 44px;
    font-size: 15px;
  }
</style>
