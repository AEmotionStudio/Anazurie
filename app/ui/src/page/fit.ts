// The shared view keeps a wide margin round a model. The page shows it as large as the free space allows: it measures
// what is drawn and turns the wheel by what is missing, once for each model and again when the space changes.
import type Viewer from "../lib/Viewer.svelte";

type View = ReturnType<typeof Viewer>;
const SAMPLE = 160;
/** How far in front of its middle a model has its outline, as a share of the distance to it: about right for most. */
const NEAR = 0.12;

/** How much of the half width and half height the model reaches from the middle; null when nothing is drawn. */
function reach(view: View, canvas: HTMLCanvasElement): { x: number; y: number } | null {
  // Drawn anew by this call: the drawing can be read only within the same task.
  if (!view.thumbnail(8, "clay")) return null;
  const small = document.createElement("canvas");
  small.width = small.height = SAMPLE;
  const to = small.getContext("2d", { willReadFrequently: true });
  if (!to) return null;
  to.drawImage(canvas, 0, 0, SAMPLE, SAMPLE);
  const { data } = to.getImageData(0, 0, SAMPLE, SAMPLE);
  let [x, y] = [0, 0];
  for (let i = 3, n = 0; i < data.length; i += 4, n++) {
    if (data[i] < 24) continue;
    x = Math.max(x, Math.abs((n % SAMPLE) + 0.5 - SAMPLE / 2));
    y = Math.max(y, Math.abs(Math.floor(n / SAMPLE) + 0.5 - SAMPLE / 2));
  }
  return x && y ? { x: (x * 2) / SAMPLE, y: (y * 2) / SAMPLE } : null;
}

/** `aside`: width in pixels to leave free at the sides for tools that open next to the model. */
export function fill(view: View, host: HTMLElement, aside: number) {
  const canvas = host.querySelector<HTMLCanvasElement>(".viewer canvas");
  if (!canvas?.clientWidth || !canvas.clientHeight) return;
  // A clip moves the model about, so it gets more room.
  const [wide, high] = [0.94 * Math.max(0.5, 1 - aside / canvas.clientWidth), view.live.clips.length ? 0.84 : 0.9];
  // What is near grows faster than what is far, so it goes in steps: fewer with a heavy model, since each look at it is
  // a drawing more, but never one alone, which can leave a foot outside.
  for (let i = view.live.triangles > 200_000 ? 2 : 3; i > 0; i--) {
    const at = reach(view, canvas);
    if (!at) return;
    const share = Math.max(at.x / wide, at.y / high);
    if (share > 0.95 && share < 1.03) return;
    // At the edge it may reach further than can be seen.
    const cut = at.x > 0.98 || at.y > 0.98 ? 1.1 : 1;
    const distance = Math.max(0.25, NEAR + (1 - NEAR) * share) * cut;
    canvas.dispatchEvent(new WheelEvent("wheel", { deltaY: (-100 * Math.log(distance)) / Math.log(0.95), cancelable: true }));
  }
}
