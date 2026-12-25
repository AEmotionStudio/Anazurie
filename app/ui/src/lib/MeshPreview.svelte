<script lang="ts" module>
  export type MeshProblem = "points" | "empty" | "compressed" | "broken" | "webgl";
</script>

<script lang="ts">
  // A mesh file of the user's own before it is sent: in plain clay, from the front, to turn and zoom. GLB, OBJ and PLY.
  // Get it with `import("./MeshPreview.svelte")`: with its loaders it is only needed once there is a mesh.
  // Colours: --mesh-clay, --mesh-disc (hex or rgb()) and --mesh-text on the page, or `clay` and `discColour` here.
  import { onMount, untrack } from "svelte";
  import * as THREE from "three";
  import { formatBytes } from "./api";

  let {
    file,
    disc = false,
    spin = false,
    wheel = true,
    active = true,
    clay,
    discColour,
    limit = {},
    ontriangles,
    onproblem,
  }: {
    file: File;
    /** Stand the mesh on a round disc. It then turns only about its upright axis. */
    disc?: boolean;
    /** Turn slowly until it is touched; never for those who asked for less motion. */
    spin?: boolean;
    /** Zoom with the wheel; off, the wheel scrolls the page. */
    wheel?: boolean;
    /** False while it is hidden: it stands still. */
    active?: boolean;
    clay?: string;
    discColour?: string;
    /** Larger files, in bytes, are shown only on request: text takes far longer to read than GLB. */
    limit?: { glb?: number; other?: number };
    /** How many triangles, once read; null while there are none to count. */
    ontriangles?: (count: number | null) => void;
    onproblem?: (problem: { kind: MeshProblem; text: string } | null) => void;
  } = $props();

  const TEXTS: Record<MeshProblem, string> = {
    points: "This file has only points and no surface. A mesh with faces is needed.",
    empty: "There is no surface in this file.",
    compressed: "This file is compressed, which Anazurie cannot read. Save it again without compression.",
    broken: "This file could not be read here. It may be damaged, but you can still send it.",
    webgl: "This browser cannot show 3D here. You can still send the file.",
  };
  class Unusable extends Error {
    kind: MeshProblem;
    constructor(kind: MeshProblem) {
      super(kind);
      this.kind = kind;
    }
  }

  let host: HTMLDivElement;
  let phase = $state<"waiting" | "reading" | "ready" | "problem">("reading");
  let text = $state("");
  let asked = $state.raw<File | null>(null);
  const ending = $derived(file.name.split(".").pop()!.toLowerCase());
  const large = $derived(file.size > (ending === "glb" ? (limit.glb ?? 40e6) : (limit.other ?? 15e6)));

  let renderer: THREE.WebGLRenderer | undefined;
  let scene: THREE.Scene;
  let camera: THREE.PerspectiveCamera;
  let mesh: THREE.Object3D | null = null;
  let plate: THREE.Mesh | null = null;
  let material: THREE.MeshStandardMaterial;
  // Half its height, and how far it reaches from its upright axis.
  let tall = 1;
  let wide = 1;
  // The pipeline takes +Z for the front and +Y for up, as glTF does (stages/export/run.py, stages/texture/run.py).
  let turn = 0;
  let tilt = 0;
  let zoomed = 1;
  const TILT = 0.28; // looking down on the disc a little, so that it shows as one
  let touched = $state(false);
  let frame = 0;
  let spinning = 0;
  let loadId = 0;

  const own = (name: string, fallback: string) => getComputedStyle(host).getPropertyValue(name).trim() || fallback;

  function begin(): boolean {
    if (renderer) return true;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      return false;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    host.prepend(renderer.domElement);
    // The browser can take the graphics away for a while. The renderer sets itself up again, but draws only when told to.
    renderer.domElement.addEventListener("webglcontextrestored", draw);
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x59616c, 1.6));
    const lamp = new THREE.DirectionalLight(0xffffff, 2);
    lamp.position.set(-1.2, 1.4, 1);
    camera.add(lamp);
    scene.add(camera);
    material = new THREE.MeshStandardMaterial({ roughness: 0.85, metalness: 0, side: THREE.DoubleSide });
    fit();
    return true;
  }

  function fit() {
    const { clientWidth: w, clientHeight: h } = host;
    if (!renderer || !w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    draw();
  }

  function place() {
    const down = disc ? TILT : tilt;
    // What it covers while it turns: a drum as wide as the mesh is at its widest, seen from this height.
    const up = Math.cos(down) * tall + Math.abs(Math.sin(down)) * wide;
    const view = Math.tan((camera.fov * Math.PI) / 360);
    const distance = (Math.max(up / view, wide / (view * camera.aspect)) * 1.06 + wide) / zoomed;
    camera.position.set(Math.sin(-turn) * Math.cos(down), Math.sin(down), Math.cos(turn) * Math.cos(down)).multiplyScalar(distance);
    camera.lookAt(0, 0, 0);
    camera.near = distance / 200;
    camera.far = distance + (tall + wide) * 4;
    camera.updateProjectionMatrix();
  }
  function render() {
    if (!renderer || !mesh) return;
    place();
    renderer.render(scene, camera);
  }
  function draw() {
    if (frame || !renderer) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      render();
    });
  }

  function release(object: THREE.Object3D | null) {
    object?.traverse((o) => {
      (o as THREE.Mesh).geometry?.dispose();
      const made = (o as THREE.Mesh).material;
      for (const m of made ? (Array.isArray(made) ? made : [made]) : []) if (m !== material) m.dispose();
    });
  }
  function clear() {
    cancelAnimationFrame(spinning);
    spinning = 0;
    for (const object of [mesh, plate]) {
      if (object) scene.remove(object);
      release(object);
    }
    plate?.geometry.dispose();
    mesh = plate = null;
    renderer?.clear();
  }

  /** The GLB without its materials and pictures: only the shape is used, and pictures can be in forms that need more loaders. */
  function bare(data: ArrayBuffer): ArrayBuffer {
    const view = new DataView(data);
    if (data.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67 || view.getUint32(16, true) !== 0x4e4f534a) throw new Unusable("broken");
    const length = view.getUint32(12, true);
    const json = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 20, length)));
    const primitives = (json.meshes ?? []).flatMap((m: { primitives?: unknown[] }) => m.primitives ?? []) as { material?: number; extensions?: Record<string, unknown> }[];
    const packed = (o: { extensions?: Record<string, unknown> }) => Object.keys(o.extensions ?? {}).some((name) => /draco|meshopt/i.test(name));
    if (primitives.some(packed) || (json.bufferViews ?? []).some(packed)) throw new Unusable("compressed");
    for (const p of primitives) delete p.material;
    for (const key of ["materials", "textures", "images", "samplers", "animations"]) delete json[key];
    for (const key of ["extensionsUsed", "extensionsRequired"]) if (json[key]) json[key] = json[key].filter((name: string) => !/texture|materials/i.test(name));
    let head = new TextEncoder().encode(JSON.stringify(json));
    if (head.length % 4) head = new TextEncoder().encode(JSON.stringify(json) + " ".repeat(4 - (head.length % 4)));
    const rest = new Uint8Array(data, 20 + length);
    const out = new Uint8Array(20 + head.length + rest.length);
    out.set(new Uint8Array(data, 0, 20));
    out.set(head, 20);
    out.set(rest, 20 + head.length);
    const lengths = new DataView(out.buffer);
    lengths.setUint32(8, out.length, true);
    lengths.setUint32(12, head.length, true);
    return out.buffer;
  }

  async function read(from: File, kind: string): Promise<THREE.Object3D> {
    if (kind === "glb") {
      const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
      return (await new GLTFLoader().parseAsync(bare(await from.arrayBuffer()), "")).scene;
    }
    if (kind === "ply") {
      const { PLYLoader } = await import("three/addons/loaders/PLYLoader.js");
      const data = await from.arrayBuffer();
      if (new TextDecoder().decode(new Uint8Array(data, 0, Math.min(3, data.byteLength))) !== "ply") throw new Unusable("broken");
      const geometry = new PLYLoader().parse(data);
      if (geometry.index) return new THREE.Mesh(geometry);
      return new THREE.Points(geometry);
    }
    const { OBJLoader } = await import("three/addons/loaders/OBJLoader.js");
    return new OBJLoader().parse(await from.text());
  }

  function tell(kind: MeshProblem) {
    phase = "problem";
    text = TEXTS[kind];
    onproblem?.({ kind, text });
  }

  async function load(from: File, kind: string) {
    const id = ++loadId;
    clear();
    phase = "reading";
    text = "";
    turn = tilt = 0;
    zoomed = 1;
    touched = false;
    ontriangles?.(null);
    onproblem?.(null);
    // Reading can hold up the page: let it say so first.
    await new Promise((done) => setTimeout(done, 30));
    if (id !== loadId) return;
    let found: THREE.Object3D | null = null;
    try {
      found = await read(from, kind);
      if (id !== loadId) return release(found);
      let triangles = 0;
      let points = 0;
      const others: THREE.Object3D[] = [];
      found.updateMatrixWorld(true);
      found.traverse((o) => {
        const part = o as THREE.Mesh;
        const count = part.geometry?.attributes.position?.count ?? 0;
        if (!part.isMesh || !count) {
          if (part.geometry) {
            others.push(o);
            points += count;
          }
          return;
        }
        triangles += Math.floor((part.geometry.index?.count ?? count) / 3);
      });
      if (!triangles) throw new Unusable(points ? "points" : "empty");
      for (const o of others) o.visible = false;
      if (!begin()) {
        release(found);
        tell("webgl");
        ontriangles?.(Math.round(triangles));
        return;
      }
      found.traverse((o) => {
        const part = o as THREE.Mesh;
        if (!part.isMesh) return;
        for (const m of Array.isArray(part.material) ? part.material : [part.material]) m?.dispose();
        part.material = material;
        part.frustumCulled = false;
        if (!part.geometry.attributes.normal) part.geometry.computeVertexNormals();
      });
      const box = new THREE.Box3();
      found.traverse((o) => {
        if ((o as THREE.Mesh).isMesh && o.visible) box.expandByObject(o);
      });
      const size = box.getSize(new THREE.Vector3());
      if (![size.x, size.y, size.z].every(Number.isFinite) || !size.length()) throw new Unusable("broken");
      const holder = new THREE.Group();
      found.position.sub(box.getCenter(new THREE.Vector3()));
      holder.add(found);
      tall = size.y / 2;
      wide = Math.hypot(size.x, size.z) / 2;
      if (disc) {
        wide *= 1.08;
        const thick = Math.max(tall, wide) * 0.04;
        plate = new THREE.Mesh(new THREE.CylinderGeometry(wide, wide, thick, 96), new THREE.MeshStandardMaterial({ roughness: 0.9 }));
        plate.position.y = -tall - thick / 2;
        scene.add(plate);
      }
      mesh = holder;
      scene.add(holder);
      recolour();
      phase = "ready";
      ontriangles?.(Math.round(triangles));
      fit();
      start();
    } catch (error) {
      release(found);
      if (id === loadId) tell(error instanceof Unusable ? error.kind : "broken");
    }
  }

  function recolour() {
    if (!renderer) return;
    material.color.set(clay ?? own("--mesh-clay", "#b9b9b9"));
    if (plate) (plate.material as THREE.MeshStandardMaterial).color.set(discColour ?? own("--mesh-disc", "#2b3547"));
    draw();
  }

  function start() {
    if (spinning || !spin || touched || !active || phase !== "ready" || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let last = performance.now();
    const step = (time: number) => {
      spinning = 0;
      if (!renderer || touched || !active || !spin) return;
      turn += (Math.min(time - last, 100) / 24_000) * Math.PI * 2;
      last = time;
      if (host.clientWidth) render();
      spinning = requestAnimationFrame(step);
    };
    spinning = requestAnimationFrame(step);
  }

  const zoom = (by: number) => (zoomed = Math.min(8, Math.max(0.5, zoomed * by)));
  const lean = (by: number) => (tilt = Math.min(1.5, Math.max(-1.5, tilt + by)));

  /** Back to the view from the front. */
  export function front() {
    touched = true;
    turn = tilt = 0;
    zoomed = 1;
    draw();
  }
  /** What is on screen as a small picture with a transparent background, as a data URL; null while there is nothing. */
  export function thumbnail(size = 160): string | null {
    if (!renderer || phase !== "ready") return null;
    render();
    const from = renderer.domElement;
    const to = document.createElement("canvas");
    to.width = to.height = size;
    const scale = Math.min(size / from.width, size / from.height);
    to.getContext("2d")!.drawImage(from, (size - from.width * scale) / 2, (size - from.height * scale) / 2, from.width * scale, from.height * scale);
    return to.toDataURL("image/png");
  }

  let held: { id: number; x: number; y: number } | null = null;
  function down(event: PointerEvent) {
    if (phase !== "ready" || event.button !== 0 || held) return;
    touched = true;
    held = { id: event.pointerId, x: event.clientX, y: event.clientY };
    host.setPointerCapture(event.pointerId);
  }
  function move(event: PointerEvent) {
    if (held?.id !== event.pointerId) return;
    turn += (event.clientX - held.x) * 0.01;
    lean((event.clientY - held.y) * 0.01);
    held = { id: held.id, x: event.clientX, y: event.clientY };
    draw();
  }
  function up(event: PointerEvent) {
    if (held?.id === event.pointerId) held = null;
  }
  function scroll(event: WheelEvent) {
    if (!wheel || phase !== "ready") return;
    event.preventDefault();
    touched = true;
    zoom(Math.exp(-event.deltaY * 0.0015));
    draw();
  }
  function keys(event: KeyboardEvent) {
    if (phase !== "ready" || event.target !== host || event.ctrlKey || event.metaKey || event.altKey) return;
    const does: Record<string, () => void> = {
      ArrowLeft: () => (turn -= 0.2),
      ArrowRight: () => (turn += 0.2),
      ArrowUp: () => lean(-0.2),
      ArrowDown: () => lean(0.2),
      "+": () => zoom(1.2),
      "=": () => zoom(1.2),
      "-": () => zoom(1 / 1.2),
      Home: front,
    };
    if (!does[event.key]) return;
    event.preventDefault();
    event.stopPropagation(); // the arrows mean something else to the page around it
    touched = true;
    does[event.key]();
    draw();
  }

  onMount(() => {
    const resize = new ResizeObserver(fit);
    resize.observe(host);
    host.addEventListener("wheel", scroll, { passive: false });
    return () => {
      loadId++;
      resize.disconnect();
      host.removeEventListener("wheel", scroll);
      cancelAnimationFrame(frame);
      if (!renderer) return;
      clear();
      material.dispose();
      renderer.dispose();
      renderer.domElement.removeEventListener("webglcontextrestored", draw);
      renderer.forceContextLoss(); // the browser keeps only a few contexts
      renderer.domElement.remove();
      renderer = undefined;
    };
  });

  $effect(() => {
    const [target, kind] = [file, ending];
    const wait = large && asked !== target;
    untrack(() => {
      if (!wait) return void load(target, kind);
      loadId++;
      if (renderer) clear();
      phase = "waiting";
      ontriangles?.(null);
      onproblem?.(null);
    });
  });
  $effect(() => {
    void [clay, discColour];
    recolour();
  });
  $effect(() => {
    if (active && spin && phase === "ready") start();
  });
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<div
  class="mesh"
  class:ready={phase === "ready"}
  class:upright={disc}
  bind:this={host}
  role="group"
  aria-label={`3D preview of ${file.name}${phase === "ready" ? ". The arrow keys turn it, plus and minus zoom, Home shows the front." : ""}`}
  tabindex={phase === "ready" ? 0 : undefined}
  onpointerdown={down}
  onpointermove={move}
  onpointerup={up}
  onpointercancel={up}
  onkeydown={keys}
>
  {#if phase === "waiting"}
    <div class="note">
      <span>This file is large ({formatBytes(file.size)}). Reading it can hold up the page for a while.</span>
      <button type="button" onclick={() => (asked = file)}>Show preview</button>
    </div>
  {:else if phase === "reading"}
    <p class="note" role="status">Reading {file.name}…</p>
  {:else if phase === "problem"}
    <p class="note" role="alert">{text}</p>
  {/if}
</div>

<style>
  .mesh {
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 6rem;
    overflow: hidden;
  }
  .ready {
    cursor: grab;
    touch-action: none;
  }
  .ready.upright {
    touch-action: pan-y;
  }
  .ready:active {
    cursor: grabbing;
  }
  .mesh :global(canvas) {
    position: absolute;
    inset: 0;
    display: block;
    width: 100%;
    height: 100%;
  }
  .mesh:not(.ready) :global(canvas) {
    visibility: hidden;
  }
  .note {
    position: absolute;
    inset: 0;
    display: grid;
    gap: 0.6rem;
    place-content: center;
    justify-items: center;
    margin: 0;
    padding: 0.75rem;
    font-size: 0.84rem;
    text-align: center;
    overflow-wrap: anywhere;
    color: var(--mesh-text);
  }
</style>
