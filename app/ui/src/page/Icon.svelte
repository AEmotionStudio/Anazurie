<script lang="ts" module>
  // Drawn for this page on a 20 by 20 grid.
  const PATHS = {
    new: "M3.5 3.5h13v13h-13zM10 7v6M7 10h6",
    view: "M10 2.8l6.5 3.6v7.2L10 17.2l-6.5-3.6V6.4zM3.7 6.5L10 10l6.3-3.5M10 10v7",
    steps: "M8.5 5h8M8.5 10h8M8.5 15h8M3 5l1.2 1.2L6.4 4M3 10l1.2 1.2L6.4 9M3.6 15h2",
    move: "M11.5 5.2a1.7 1.7 0 1 0 0-3.4 1.7 1.7 0 0 0 0 3.4zM4 9.5l3.2-2.7 3.6.4 2 3 3.2.6M10.4 7.2L8.6 11.8l3.2 2.4.4 4M8.4 12.2L7 15.4l-3.6 1",
    files: "M10 3v9M6.3 8.6L10 12.3l3.7-3.7M3.5 13.5v3h13v-3",
    models: "M10 2.8L17 6.4l-7 3.6-7-3.6zM3 10l7 3.6L17 10M3 13.6l7 3.6 7-3.6",
    close: "M5 5l10 10M15 5L5 15",
    again: "M15.8 7.2A6.4 6.4 0 1 0 16.4 10M16.2 3.2v4.2H12",
    seed: "M4 4h12v12H4zM7.4 7.4h.01M12.6 7.4h.01M10 10h.01M7.4 12.6h.01M12.6 12.6h.01",
    down: "M5.5 8l4.5 4.5L14.5 8",
    right: "M8 5.5l4.5 4.5L8 14.5",
    back: "M12 5.5L7.5 10l4.5 4.5",
    plus: "M10 4.5v11M4.5 10h11",
    settings: "M3 6h7M14 6h3M3 14h3M10 14h7M12 4v4M8 12v4",
    check: "M4.5 10.5l3.6 3.6 7.4-8",
    pencil: "M4 16l.8-3.4L13.4 4 16 6.6 7.4 15.2zM11.6 5.8l2.6 2.6",
    photo: "M3 4h14v12H3zM3.4 13.6l4-4 3 3 2.4-2.2 3.8 3.4M12.8 7.6h.01",
    camera: "M3 6h3.4l1.2-2h4.8l1.2 2H17v10H3zM10 13.4a2.7 2.7 0 1 0 0-5.4 2.7 2.7 0 0 0 0 5.4z",
    turn: "M10 4.4c4 0 7 1.7 7 4s-3 4-7 4-7-1.7-7-4c0-1.300 1-2.400 2.600-3.200M8 10l2.200 2.400L8 15",
    open: "M8 4H4v12h12v-4M11 4h5v5M16 4l-7 7",
  };
  export type IconName = keyof typeof PATHS;
</script>

<script lang="ts">
  let { name, size = 20 }: { name: IconName; size?: number } = $props();
</script>

<svg width={size} height={size} viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width={name === "seed" ? 1.9 : 1.6} stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d={PATHS[name]} /></svg>

<style>
  svg {
    flex: none;
    display: block;
  }
</style>
