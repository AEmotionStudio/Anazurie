<script lang="ts">
  // The formats of the Files step as tick boxes. The server takes them as one line with commas (stages/export/stage.toml).
  import type { Manifest, Setting } from "./api";
  import type { SettingsForm } from "./settings.svelte";

  let { form, m, s, id }: { form: SettingsForm; m: Manifest; s: Setting; id: string } = $props();
  const FORMATS: [key: string, name: string][] = [
    ["obj", "OBJ"],
    ["fbx", "FBX"],
    ["glb", "GLB"],
    ["godot", "Godot"],
    ["unity", "Unity"],
    ["unreal", "Unreal"],
    ["stl", "STL"],
    ["3mf", "3MF"],
    ["parts_stl", "STL parts"],
  ];
  const chosen = $derived(
    String(form.current(m.name, s))
      .split(",")
      .map((f) => f.trim())
      .filter(Boolean),
  );
  // One file for each part needs the step that makes the parts.
  const parts = $derived(form.stage("parts"));
  const offered = $derived(FORMATS.filter(([key]) => key !== "parts_stl" || chosen.includes(key) || (!!parts && form.runs(parts))));
  const flip = (key: string) => form.set(m.name, s, FORMATS.map(([f]) => f).filter((f) => (f === key) !== chosen.includes(f)).join(","));
</script>

<div class="formats" {id} role="group" aria-label={s.label ?? s.key} aria-describedby={`${id}-help`}>
  {#each offered as [key, name] (key)}
    <label><input type="checkbox" checked={chosen.includes(key)} onchange={() => flip(key)} />{name}</label>
  {/each}
</div>

<style>
  .formats {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 18px;
  }
  label {
    display: flex;
    align-items: center;
    gap: 7px;
    min-height: 28px;
    white-space: nowrap;
    cursor: pointer;
  }
</style>
