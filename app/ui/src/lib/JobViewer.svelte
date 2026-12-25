<script lang="ts">
  // The 3D view of the selected job: the Viewer with everything it needs from the page's state. The picture results
  // are not models; the page shows those itself, in the same place.
  import { useStudio } from "./studio.svelte";
  import Viewer from "./Viewer.svelte";

  let { active = true }: { active?: boolean } = $props();
  const studio = useStudio();
  const canPlace = $derived(studio.canPlace);
</script>

<Viewer
  bind:this={studio.viewer}
  url={studio.shown?.image ? null : studio.shownUrl}
  mode={studio.shownMode}
  light={studio.light}
  {active}
  placed={studio.joints}
  onplace={canPlace ? (made) => studio.rig({ joints: made ? JSON.stringify(made) : "" }) : undefined}
  painted={studio.painted}
  onpaint={canPlace ? (made) => studio.rig({ painted: made ? JSON.stringify(made) : "" }) : undefined}
  grip={studio.grip}
  ongrip={canPlace ? (made) => studio.rig({ weapon_grip: made ? JSON.stringify(made) : "" }) : undefined}
  pick={studio.canPick ? studio.askPick : undefined}
  picked={studio.pickedParts}
  split={studio.splitsRest}
  onpicked={(parts, rest) => studio.cutParts(parts, rest)}
  onpickend={studio.endPick}
  onperson={canPlace && studio.selected?.params.rig?.body !== "person" ? () => studio.rig({ body: "person", joints: "" }) : undefined}
/>
