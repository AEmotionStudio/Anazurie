<script lang="ts">
  import { addWeapon, removeWeapon, type Job } from "./api";

  // A weapon for the character to hold: a GLB file, or the game model of another job. `onchange` runs the Rig step
  // again with these settings.
  let { job, others, onchange }: { job: Job; others: Job[]; onchange: (changes: Record<string, unknown>) => void } = $props();

  let busy = $state(false);
  let problem = $state("");
  const held = $derived(String(job.params.rig?.weapon ?? ""));
  const hand = $derived(String(job.params.rig?.weapon_hand ?? "right"));
  const models = $derived(others.filter((j) => j.id !== job.id && j.stages.lowbake?.outputs.mesh));

  async function give(from: File | string) {
    busy = true;
    problem = "";
    try {
      const made = await addWeapon(job.id, from);
      onchange({ weapon: made.weapon, weapon_grip: "" });
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
    busy = false;
  }

  async function drop() {
    busy = true;
    problem = "";
    try {
      await removeWeapon(job.id);
      onchange({ weapon: "", weapon_grip: "" });
    } catch (error) {
      problem = error instanceof Error ? error.message : String(error);
    }
    busy = false;
  }
</script>

<div class="weapon">
  <span class="title">Weapon in the hand</span>
  {#if held}
    <label
      >Hand
      <select value={hand} disabled={busy} onchange={(e) => onchange({ weapon_hand: (e.currentTarget as HTMLSelectElement).value, weapon_grip: "" })}>
        <option value="right">Right</option>
        <option value="left">Left</option>
      </select></label
    >
    <span class="note">Place weapon in the corner of the view moves, turns and sizes it.</span>
    <button type="button" class="button" disabled={busy} onclick={drop}>Remove</button>
  {:else}
    <span class="note">A sword, staff or any other model, joined to the hand on a bone of its own: it moves with every clip and goes into every export.</span>
  {/if}
  <label class="button" class:disabled={busy}>
    {held ? "Another file…" : "From a file…"}
    <input type="file" accept=".glb" disabled={busy} hidden onchange={(e) => { const file = (e.currentTarget as HTMLInputElement).files?.[0]; if (file) give(file); }} />
  </label>
  {#if models.length}
    <select aria-label="From another job" disabled={busy} value="" onchange={(e) => { const id = (e.currentTarget as HTMLSelectElement).value; if (id) give(id); }}>
      <option value="">From another job…</option>
      {#each models as other (other.id)}<option value={other.id}>{other.name}</option>{/each}
    </select>
  {/if}
  {#if problem}<p class="problem" role="alert">{problem}</p>{/if}
</div>

<style>
  .weapon {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.3rem 0.6rem;
    margin: 0.6rem 0;
    font-size: 0.84rem;
  }
  .weapon label:not(.button) {
    display: flex;
    align-items: center;
    gap: 0.3rem;
  }
  .weapon select {
    width: auto;
  }
  .title {
    color: var(--text);
  }
  .note {
    flex: 1 1 18rem;
    color: var(--muted);
  }
  .button {
    padding: 0.2rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: none;
    color: inherit;
    font: inherit;
    cursor: pointer;
  }
  .button.disabled {
    opacity: 0.6;
    cursor: progress;
  }
  .problem {
    flex-basis: 100%;
    margin: 0;
    color: var(--gold);
  }
</style>
