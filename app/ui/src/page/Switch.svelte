<script lang="ts">
  // A check box that looks like a switch. The label is next to it, or given as `label`.
  let { checked, onchange, id, label, disabled = false }: { checked: boolean; onchange: (on: boolean) => void; id?: string; label?: string; disabled?: boolean } = $props();
</script>

<input {id} {checked} {disabled} type="checkbox" role="switch" aria-label={label} onchange={(e) => onchange(e.currentTarget.checked)} />

<style>
  input {
    flex: none;
    appearance: none;
    position: relative;
    width: 34px;
    height: 20px;
    margin: 0;
    border: 1px solid var(--edge);
    border-radius: 10px;
    background: var(--field);
    cursor: pointer;
    transition: background-color 0.14s;
  }
  input::before {
    content: "";
    position: absolute;
    top: 3px;
    left: 3px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--muted);
    transition: translate 0.14s;
  }
  /* A larger target than the picture. */
  input::after {
    content: "";
    position: absolute;
    inset: -7px -6px;
  }
  input:checked {
    border-color: var(--accent);
    background: var(--accent);
  }
  input:checked::before {
    translate: 14px 0;
    background: var(--ink);
  }
  input:disabled {
    cursor: not-allowed;
    border-style: dashed;
  }
</style>
