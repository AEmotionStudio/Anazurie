<script lang="ts">
  import { onMount, untrack } from "svelte";
  import * as THREE from "three";
  import { OrbitControls } from "three/addons/controls/OrbitControls.js";
  import { TransformControls } from "three/addons/controls/TransformControls.js";
  import { BoneEditor, type PlacedJoints } from "./boneEditor";
  import { WeightBrush, HELD, type BrushMode, type PaintedWeights } from "./weightBrush";
  import type { Grip } from "./api";
  import { PartPicker, partColour, pickColour, type AskPick, type PickedPart } from "./partPicker";
  import type { Light, Mode, Tool } from "./viewing";
  import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
  import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

  // `placed`: the joints the user placed in this model before. `onplace`: the Rig step can run now, with these joints,
  // or null for the skeleton as it was made; `onperson`: with a standard person's skeleton instead. `painted` and
  // `onpaint`: the same for the weights painted with the brush. `grip`: where the weapon in the hand sits now;
  // `ongrip`: the Rig step can run with it somewhere else, or null for the place it finds itself.
  // `pick`: asks the server what a click on this model means; `picked`: the parts picked before; `onpicked`: the step that
  // cuts can run now, with these parts, and split the rest by itself or not (`split`: how it is now; null: it cannot);
  // `onpickend`: the tool is closed.
  // `active`: false while the view is hidden: clips stand still and keys are left alone. Over the view are
  // only the controls of an open tool; the page has the others, reads `live` and calls the functions exported here.
  let {
    url,
    mode = "textured",
    light = "soft",
    placed = null,
    onplace,
    onperson,
    painted = null,
    onpaint,
    grip = null,
    ongrip,
    pick,
    picked = [],
    split = null,
    onpicked,
    onpickend,
    active = true,
  }: {
    url: string | null;
    mode?: Mode;
    light?: Light;
    placed?: PlacedJoints | null;
    onplace?: (joints: PlacedJoints | null) => void;
    onperson?: () => void;
    painted?: PaintedWeights | null;
    onpaint?: (weights: PaintedWeights | null) => void;
    grip?: Grip | null;
    ongrip?: (grip: Grip | null) => void;
    pick?: AskPick;
    picked?: PickedPart[];
    split?: boolean | null;
    onpicked?: (parts: PickedPart[], split: boolean) => void;
    onpickend?: () => void;
    active?: boolean;
  } = $props();

  // What is drawn in 3D cannot use CSS colours by itself.
  const COLOURS = { clay: "#b9b9b9", wire: "#9fd3ff", bone: "#ffd23c", moved: "#5fd38a", held: "#ffffff", web: "#ffffff", edge: "#14161a", ring: "#ffffff", video: "#1b1d21" };
  type Colour = keyof typeof COLOURS;
  function colour(name: Colour): string {
    return getComputedStyle(host).getPropertyValue(`--viewer-${name}`).trim() || COLOURS[name];
  }

  let host: HTMLDivElement;
  let phase = $state<"empty" | "loading" | "ready" | "error">("empty");
  let detail = $state("");
  let faces = $state(0);

  let renderer: THREE.WebGLRenderer | undefined;
  let scene: THREE.Scene;
  let camera: THREE.PerspectiveCamera;
  let controls: OrbitControls;
  let model: THREE.Object3D | null = null;
  let lamp: THREE.DirectionalLight;
  let room: THREE.WebGLRenderTarget | undefined;
  let recording = $state(false);
  let frame = 0;
  let loadId = 0;
  const originals = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  const clay = new THREE.MeshStandardMaterial({ color: COLOURS.clay, roughness: 0.85, metalness: 0 });
  const normals = new THREE.MeshNormalMaterial();
  const wire = new THREE.MeshBasicMaterial({ color: COLOURS.wire, wireframe: true });

  // A model in separate parts: its objects are named part_01, part_02… and may carry the name the user gave it, or the one it was guessed to have.
  interface Part {
    label: string;
    guess: string;
    colour: string;
    meshes: THREE.Mesh[];
  }
  let parts = $state.raw<Part[]>([]);
  let alone = $state(-1);
  const partPaint = new Map<THREE.Mesh, THREE.MeshStandardMaterial>();

  function findParts(root: THREE.Object3D) {
    const found: Part[] = [];
    for (const object of root.children) {
      const number = /^part_(\d+)$/.exec(object.name)?.[1];
      if (!number) continue;
      const index = Number(number) - 1;
      const colour = partColour(index);
      const meshes: THREE.Mesh[] = [];
      object.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o as THREE.Mesh));
      const paint = new THREE.MeshStandardMaterial({ color: colour, roughness: 0.75, metalness: 0 });
      for (const mesh of meshes) partPaint.set(mesh, paint);
      found.push({ label: String(object.userData.given || `Part ${index + 1}`), guess: String(object.userData.guess ?? ""), colour: `#${colour.getHexString()}`, meshes });
    }
    parts = found;
  }

  /** Show one of live.parts by itself; -1: all of them. */
  export function showAlone(index: number) {
    alone = index;
    parts.forEach((part, i) => part.meshes.forEach((mesh) => (mesh.visible = index < 0 || i === index)));
    draw();
  }

  // A rigged model: its animation clips, which one is playing (-1: the rest pose), and the skeleton drawn over it.
  let clips = $state<string[]>([]);
  let playing = $state(-1);
  let rigged = $state(false);
  let showBones = $state(false);
  let mixer: THREE.AnimationMixer | null = null;
  let actions: THREE.AnimationAction[] = [];
  let bones: THREE.SkeletonHelper | null = null;
  const clock = new THREE.Clock();

  // Placing the bones by hand. The Rig step marks the models it can do this for.
  let editor: BoneEditor | null = null;
  let mark = $state("");
  let byHand = $state(false);
  let editing = $state(false);
  let joint = $state("");
  let canUndo = $state(false);
  let canMirror = $state(false);
  let snap = $state(true);
  let mirror = $state(true);

  // Painting the weights.
  let brush: WeightBrush | null = null;
  let painting = $state(false);
  let paintBone = $state(0);
  let paintBones = $state.raw<{ index: number; label: string }[]>([]);
  let paintMode = $state<BrushMode>("add");
  let paintSize = $state(5);
  let paintStrength = $state(30);
  let paintMirror = $state(true);
  let paintCanMirror = $state(false);
  let paintUndo = $state(false);
  let paintCount = $state(0);
  let paintNote = $state("");

  function startPainting() {
    const mesh = [...originals.keys()].find((m) => (m as THREE.SkinnedMesh).isSkinnedMesh) as THREE.SkinnedMesh | undefined;
    if (!renderer || !model || !mesh || recording) return;
    play(-1);
    model.updateMatrixWorld(true);
    brush = new WeightBrush(mesh, mark, painted, camera, renderer.domElement, () => {
      paintBone = brush?.bone ?? 0;
      paintUndo = brush?.canUndo ?? false;
      paintCount = brush?.painted ?? 0;
      paintNote = brush?.note ?? "";
      draw();
    }, colour("ring"));
    paintBones = brush.bones;
    paintBone = brush.bone;
    paintCanMirror = brush.canMirror;
    paintMirror = brush.mirror;
    paintCount = brush.painted;
    Object.assign(brush, { mode: paintMode, radius: paintSize / 100, strength: paintStrength / 100 });
    scene.add(brush.group);
    painting = true;
    draw();
  }

  function stopPainting() {
    if (!brush) return;
    scene.remove(brush.group);
    brush.dispose();
    brush = null;
    painting = false;
    paintUndo = false;
    renderer!.domElement.style.cursor = "";
    draw();
  }

  // Placing the weapon in the hand: its bone is moved and turned with handles, and made larger or smaller.
  let weapon = $state.raw<THREE.Bone | null>(null);
  let handles: TransformControls | null = null;
  let arming = $state(false);
  let armTool = $state<"translate" | "rotate">("translate");
  let armSize = $state(100);
  let armMoved = $state(false);
  type Pose = { position: THREE.Vector3; quaternion: THREE.Quaternion; scale: THREE.Vector3 };
  let armHome: Pose | null = null; // as the model was loaded: what `grip` describes
  let armFrom: Pose | null = null; // as the tool was opened: what Cancel goes back to
  const poseOf = (o: THREE.Object3D): Pose => ({ position: o.position.clone(), quaternion: o.quaternion.clone(), scale: o.scale.clone() });

  function startArming() {
    if (!renderer || !model || !weapon || recording) return;
    play(-1);
    armFrom = poseOf(weapon);
    armSize = 100;
    // Still where it was dragged when an earlier Apply was refused.
    armMoved = !!armHome && !(weapon.position.equals(armHome.position) && weapon.quaternion.equals(armHome.quaternion) && weapon.scale.equals(armHome.scale));
    handles = new TransformControls(camera, renderer.domElement);
    handles.setSpace("local");
    handles.setMode(armTool);
    handles.size = 0.8;
    handles.attach(weapon);
    handles.addEventListener("dragging-changed", (event) => (controls.enabled = !event.value));
    handles.addEventListener("objectChange", () => (armMoved = true));
    handles.addEventListener("change", draw);
    scene.add(handles.getHelper());
    arming = true;
    draw();
  }

  function stopArming(keep = false) {
    if (!handles) return;
    if (!keep && weapon && armFrom) {
      weapon.position.copy(armFrom.position);
      weapon.quaternion.copy(armFrom.quaternion);
      weapon.scale.copy(armFrom.scale);
    }
    scene.remove(handles.getHelper());
    handles.detach();
    handles.dispose();
    handles = null;
    controls.enabled = true;
    arming = false;
    draw();
  }

  /** The grip the weapon is in now: its bone's change since the model was loaded, put onto the grip it was made with. */
  function armed(): Grip | null {
    if (!weapon || !armHome || !grip) return null;
    const change = weapon.quaternion.clone().multiply(armHome.quaternion.clone().invert());
    const turn = change.multiply(new THREE.Quaternion(...grip.turn)).normalize();
    const round = (x: number) => Math.round(x * 1e6) / 1e6;
    return {
      at: weapon.position.toArray().map(round) as [number, number, number],
      turn: turn.toArray().map(round) as [number, number, number, number],
      size: round(grip.size * (weapon.scale.x / armHome.scale.x)),
    };
  }

  function resize() {
    if (!weapon || !armFrom) return;
    weapon.scale.copy(armFrom.scale).multiplyScalar(armSize / 100);
    armMoved = true;
    draw();
  }

  // Picking parts by clicking on them.
  let picker: PartPicker | null = null;
  let picking = $state(false);
  let pickBusy = $state(false);
  let pickNote = $state("");
  let pickMode = $state<"add" | "remove">("add");
  let pickParts = $state.raw<{ name: string; colour: string; clicks: number; count: number }[]>([]);
  let pickCurrent = $state(0);
  let pickUndo = $state(false);
  let pickMore = $state(false);
  let pickChanged = $state(false);
  let pickSplit = $state(false);
  const pickReady = $derived(pickParts.some((p) => p.count > 0) && !pickBusy);
  /** The one mesh of a finished model without a skeleton. */
  let whole = $state.raw<THREE.Mesh | null>(null);

  function startPicking() {
    if (!renderer || !model || !whole || !pick || recording) return;
    pickMode = "add";
    pickSplit = split ?? false;
    // Told of its first question while it is still being made.
    const told = () => {
      if (!picker) return;
      pickBusy = picker.busy;
      pickNote = picker.note;
      pickMode = picker.mode;
      pickParts = picker.parts.map((p, i) => ({ name: p.name, colour: `#${pickColour(i).getHexString()}`, clicks: p.pieces.length, count: p.count }));
      pickCurrent = picker.current;
      pickUndo = picker.canUndo;
      pickMore = picker.canAddPart;
      pickChanged = picker.changed;
      draw();
    };
    picker = new PartPicker(whole, camera, renderer.domElement, pick, picked, told);
    scene.add(picker.group);
    picking = true;
    told();
  }

  function stopPicking() {
    if (!picker) return;
    scene.remove(picker.group);
    picker.dispose();
    picker = null;
    picking = false;
    pickChanged = false;
    renderer!.domElement.style.cursor = "";
    onpickend?.();
    draw();
  }

  /** Open a tool; only when live.tools has it. The user ends it with Apply or Cancel, or the look with closeTool(). */
  export function openTool(tool: Tool) {
    if (phase !== "ready" || !live.tools.includes(tool)) return;
    closeTool();
    if (tool === "bones") startPlacing();
    else if (tool === "weights") startPainting();
    else if (tool === "parts") startPicking();
    else startArming();
  }
  /** End the open tool without applying what was changed. */
  export function closeTool() {
    stopPlacing();
    stopPainting();
    stopArming();
    stopPicking();
  }

  function startPlacing() {
    const mesh = [...originals.keys()].find((m) => (m as THREE.SkinnedMesh).isSkinnedMesh) as THREE.SkinnedMesh | undefined;
    if (!renderer || !model || !mesh || recording) return;
    play(-1);
    model.updateMatrixWorld(true);
    editor = new BoneEditor(mesh, mark, placed, camera, renderer.domElement, () => {
      joint = editor?.label ?? "";
      canUndo = editor?.canUndo ?? false;
      draw();
    }, { bone: colour("bone"), moved: colour("moved"), held: colour("held"), edge: colour("edge"), web: colour("web") });
    editor.snap = snap;
    mirror = editor.mirror;
    canMirror = editor.canMirror;
    if (bones) bones.visible = false;
    scene.add(editor.group);
    editing = true;
    draw();
  }

  function stopPlacing() {
    if (!editor) return;
    play(-1);
    scene.remove(editor.group);
    editor.dispose();
    editor = null;
    editing = false;
    joint = "";
    canUndo = false;
    renderer!.domElement.style.cursor = "";
    if (bones) bones.visible = showBones;
    draw();
  }

  function finishPlacing(then: () => void) {
    stopPlacing();
    then();
  }

  // These run ahead of the orbit controls, which must not turn the view while a dot is dragged.
  function pointer(event: PointerEvent) {
    if (picker && renderer) {
      // Never taken from the orbit controls: a press that moves turns the view.
      if (event.type === "pointerdown" && event.target === renderer.domElement) picker.down(event);
      else if (event.type === "pointerup") picker.up(event);
      renderer.domElement.style.cursor = picker.busy ? "progress" : "crosshair";
      return;
    }
    if (brush && renderer && playing < 0 && (event.type === "pointerup" || event.target === renderer.domElement)) {
      const taken = event.type === "pointerdown" ? brush.down(event) : event.type === "pointermove" ? brush.move(event) : brush.up();
      if (taken) event.stopPropagation();
      if (taken && event.type === "pointerdown") renderer.domElement.setPointerCapture(event.pointerId);
      return;
    }
    if (!editor || !renderer || playing >= 0 || (event.type !== "pointerup" && event.target !== renderer.domElement)) return;
    const taken = event.type === "pointerdown" ? editor.down(event) : event.type === "pointermove" ? editor.move(event) : editor.up();
    if (taken) event.stopPropagation();
    if (taken && event.type === "pointerdown") renderer.domElement.setPointerCapture(event.pointerId);
    renderer.domElement.style.cursor = editor.label ? "grab" : "";
  }

  function keys(event: KeyboardEvent) {
    if (!active) return;
    if (brush && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !(event.target as HTMLElement).closest?.("input:not([type=checkbox]):not([type=range]), textarea")) {
      event.preventDefault();
      brush.undo();
      return;
    }
    if (picker && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !(event.target as HTMLElement).closest?.("input:not([type=checkbox]), textarea")) {
      event.preventDefault();
      picker.undo();
      return;
    }
    if (!editor || (event.target as HTMLElement).closest?.("input:not([type=checkbox]), textarea, select")) return;
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      editor.undo();
    }
  }
  let ticking = 0;

  function tick() {
    ticking = 0;
    if (!renderer || !mixer || playing < 0 || !active) return;
    mixer.update(Math.min(clock.getDelta(), 0.1));
    if (!recording) {
      controls.update();
      renderer.render(scene, camera);
    }
    ticking = requestAnimationFrame(tick);
  }

  /** Play a clip by its place in live.clips; -1: the rest pose. */
  export function play(index: number) {
    if (!mixer || (handles && index >= 0)) return;
    playing = index;
    mixer.stopAllAction(); // puts the bones back in the rest pose
    // Placing bones, a clip plays with the joints where they were put; at rest they are dragged on the model as it was.
    if (editor) {
      editor.bend(index >= 0);
      editor.group.visible = index < 0;
    }
    if (index >= 0) {
      actions[index].reset().play();
      clock.getDelta();
      if (!ticking) ticking = requestAnimationFrame(tick);
    }
    draw();
  }

  export function toggleBones() {
    showBones = !showBones;
    if (bones) bones.visible = showBones;
    draw();
  }

  function draw() {
    if (frame || !renderer) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      controls.update();
      renderer!.render(scene, camera);
    });
  }

  // Soft: even light from all round. Side: one strong light from the upper
  // left, which brings out surface relief. Front: a light at the camera.
  function applyLight(current: Light) {
    scene.environmentIntensity = current === "soft" ? 1 : current === "side" ? 0.2 : 0.35;
    lamp.intensity = current === "soft" ? 0 : current === "side" ? 3.2 : 2.2;
    if (current === "side") lamp.position.set(-1.4, 1.1, 0.5);
    else lamp.position.set(0, 0, 1);
    draw();
  }

  function save(blob: Blob | null, name: string) {
    if (!blob) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
  }

  /** Download the current view as a PNG with a transparent background. */
  export function snapshot(name = "model") {
    if (!renderer || phase !== "ready") return;
    renderer.render(scene, camera);
    renderer.domElement.toBlob((blob) => save(blob, `${name}.png`), "image/png");
  }

  /** A small square picture of the model from the front, at rest, on a transparent background, as a data URL; null when there is no model to show or it is being worked on. */
  export function thumbnail(size = 256, as: Mode = "textured"): string | null {
    if (!renderer || phase !== "ready" || !model || recording || live.tool) return null;
    const was = { size: renderer.getSize(new THREE.Vector2()), ratio: renderer.getPixelRatio(), bones: bones?.visible, time: actions[playing]?.time ?? 0 };
    mixer?.stopAllAction();
    if (bones) bones.visible = false;
    dress(as);
    model.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(model);
    const [middle, span] = [box.getCenter(new THREE.Vector3()), box.getSize(new THREE.Vector3())];
    const away = ((Math.max(span.x, span.y) / 2) * 1.12) / Math.tan((camera.fov * Math.PI) / 360) + span.z / 2;
    const eye = new THREE.PerspectiveCamera(camera.fov, 1, camera.near, camera.far);
    const lit = new THREE.DirectionalLight(0xffffff, 1);
    eye.position.copy(middle).add(new THREE.Vector3(0.25, 0.15, 1).normalize().multiplyScalar(away || 1));
    eye.lookAt(middle);
    lit.position.copy(eye.position);
    lit.target.position.copy(middle);
    const own = { lamp: lamp.intensity, room: scene.environmentIntensity };
    lamp.intensity = 0;
    scene.environmentIntensity = 0.8;
    scene.add(lit, lit.target);
    // The canvas itself is used, and put back before the browser shows anything.
    renderer.setPixelRatio(1);
    renderer.setSize(size, size, false);
    renderer.render(scene, eye);
    const picture = renderer.domElement.toDataURL("image/png");
    scene.remove(lit, lit.target);
    lit.dispose();
    lamp.intensity = own.lamp;
    scene.environmentIntensity = own.room;
    dress(mode);
    if (bones) bones.visible = was.bones ?? false;
    if (playing >= 0) {
      actions[playing].reset().play();
      actions[playing].time = was.time;
      mixer?.update(0);
    }
    renderer.setPixelRatio(was.ratio);
    renderer.setSize(was.size.x, was.size.y, false);
    renderer.render(scene, camera);
    return picture;
  }

  /** Record one full turn of the model and download it as a video. Resolves to false when the browser cannot record. Another model in the view ends it without a file. */
  export async function turntable(name = "model", seconds = 6): Promise<boolean> {
    if (!renderer || phase !== "ready" || recording) return false;
    const type = ["video/webm;codecs=vp9", "video/webm"].find((t) => window.MediaRecorder?.isTypeSupported(t));
    if (!type) return false;
    const canvas = renderer.domElement;
    const filmed = loadId;
    const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 8_000_000 });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => event.data.size && chunks.push(event.data);
    const finished = new Promise<void>((resolve) => (recorder.onstop = () => resolve()));
    const offset = camera.position.clone().sub(controls.target);
    const up = new THREE.Vector3(0, 1, 0);
    recording = true;
    controls.enabled = false;
    scene.background = new THREE.Color(colour("video")); // video has no transparency
    recorder.start();
    const began = performance.now();
    await new Promise<void>((resolve) => {
      const step = (time: number) => {
        if (loadId !== filmed) return resolve();
        const turn = Math.min(1, (time - began) / (seconds * 1000));
        camera.position.copy(controls.target).add(offset.clone().applyAxisAngle(up, turn * Math.PI * 2));
        camera.lookAt(controls.target);
        renderer?.render(scene, camera);
        if (turn < 1 && renderer) requestAnimationFrame(step);
        else resolve();
      };
      requestAnimationFrame(step);
    });
    recorder.stop();
    await finished;
    if (!renderer) return true; // the view was closed meanwhile: half a turn is no use
    scene.background = null;
    controls.enabled = true;
    recording = false;
    if (loadId !== filmed) {
      draw();
      return true;
    }
    camera.position.copy(controls.target).add(offset);
    draw();
    save(new Blob(chunks, { type: "video/webm" }), `${name}-turntable.webm`);
    return true;
  }

  function disposeModel() {
    if (!model) return;
    stopArming();
    stopPicking();
    whole = null;
    weapon = null;
    stopPlacing();
    stopPainting();
    mark = "";
    byHand = false;
    cancelAnimationFrame(ticking);
    ticking = 0;
    mixer?.stopAllAction();
    mixer = null;
    actions = [];
    clips = [];
    playing = -1;
    rigged = false;
    if (bones) {
      scene.remove(bones);
      bones.dispose();
      bones = null;
    }
    scene.remove(model);
    for (const [mesh, material] of originals) {
      mesh.geometry.dispose();
      for (const m of Array.isArray(material) ? material : [material]) {
        for (const value of Object.values(m)) {
          if (value instanceof THREE.Texture) value.dispose();
        }
        m.dispose();
      }
    }
    originals.clear();
    for (const made of clayWithDetail.values()) made.dispose();
    clayWithDetail.clear();
    for (const paint of new Set(partPaint.values())) paint.dispose();
    partPaint.clear();
    parts = [];
    alone = -1;
    model = null;
  }

  // Clay keeps the model's normal map, so baked surface detail shows without the colours.
  const clayWithDetail = new Map<THREE.Mesh, THREE.MeshStandardMaterial>();
  function clayFor(mesh: THREE.Mesh, material: THREE.Material | THREE.Material[]): THREE.Material {
    const source = (Array.isArray(material) ? material[0] : material) as THREE.MeshStandardMaterial;
    if (!source?.normalMap) return clay;
    let made = clayWithDetail.get(mesh);
    if (!made) {
      made = clay.clone();
      made.normalMap = source.normalMap;
      made.normalScale.copy(source.normalScale);
      clayWithDetail.set(mesh, made);
    }
    return made;
  }

  function dress(current: Mode) {
    for (const [mesh, material] of originals) {
      mesh.material =
        current === "textured" ? material : current === "parts" ? (partPaint.get(mesh) ?? material) : current === "clay" ? clayFor(mesh, material) : current === "normals" ? normals : wire;
    }
  }
  function applyMode(current: Mode) {
    dress(current);
    draw();
  }

  function load(target: string | null) {
    const id = ++loadId;
    disposeModel();
    draw();
    if (!target) {
      phase = "empty";
      return;
    }
    phase = "loading";
    detail = "";
    new GLTFLoader().load(
      target,
      (gltf) => {
        if (id !== loadId) return;
        model = gltf.scene;
        const skeleton = gltf.asset.extras?.skeleton as { mark?: string; placed?: boolean } | undefined;
        mark = skeleton?.mark ?? "";
        byHand = !!skeleton?.placed;
        let count = 0;
        model.traverse((object) => {
          const mesh = object as THREE.Mesh;
          if (!mesh.isMesh) return;
          originals.set(mesh, mesh.material);
          if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) {
            rigged = true;
            mesh.frustumCulled = false; // its box is that of the rest pose; a clip can carry it outside
          }
          if (!mesh.geometry.attributes.normal) mesh.geometry.computeVertexNormals();
          if ((mesh as THREE.SkinnedMesh).isSkinnedMesh) weapon ??= (mesh as THREE.SkinnedMesh).skeleton.bones.find((b) => HELD.test(b.name)) ?? null;
          const g = mesh.geometry;
          count += (g.index ? g.index.count : g.attributes.position.count) / 3;
        });
        armHome = weapon && poseOf(weapon);
        faces = Math.round(count);
        findParts(model);
        const only = [...originals.keys()];
        whole = only.length === 1 && !rigged ? only[0] : null;

        // Centre the model and pull the camera back until it fits.
        const box = new THREE.Box3().setFromObject(model);
        const sphere = box.getBoundingSphere(new THREE.Sphere());
        const radius = sphere.radius || 1;
        controls.target.copy(sphere.center);
        const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 1.15;
        camera.position.copy(sphere.center).add(new THREE.Vector3(0.45, 0.25, 1).normalize().multiplyScalar(distance));
        camera.near = distance / 100;
        camera.far = distance * 100;
        camera.updateProjectionMatrix();

        scene.add(model);
        applyMode(mode);
        if (rigged) {
          bones = new THREE.SkeletonHelper(model);
          const line = bones.material as THREE.LineBasicMaterial;
          line.depthTest = false; // seen through the surface
          line.transparent = true;
          line.vertexColors = false;
          line.color.set(colour("bone"));
          bones.visible = showBones;
          scene.add(bones);
          mixer = new THREE.AnimationMixer(model);
          actions = gltf.animations.map((clip) => mixer!.clipAction(clip));
          clips = gltf.animations.map((clip, i) => clip.name || `Clip ${i + 1}`);
        }
        phase = "ready";
        if (clips.length) play(0);
      },
      (progress) => {
        if (id === loadId && progress.total) detail = `${Math.round((progress.loaded / progress.total) * 100)}%`;
      },
      () => {
        if (id !== loadId) return;
        phase = "error";
      },
    );
  }

  /** The soft light from all sides, drawn on the graphics card. */
  function lightRoom() {
    const pmrem = new THREE.PMREMGenerator(renderer!);
    const lamps = new RoomEnvironment();
    room = pmrem.fromScene(lamps, 0.04);
    scene.environment = room.texture;
    lamps.dispose();
    pmrem.dispose();
  }

  onMount(() => {
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      phase = "error";
      detail = "This browser could not start 3D graphics (WebGL).";
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.NeutralToneMapping;
    host.appendChild(renderer.domElement);

    scene = new THREE.Scene();
    lightRoom();
    // The browser can take the graphics away, for instance when a job needs the card's memory. three.js sends the model
    // again by itself, but not what was drawn on the card: without its light the model would stay black.
    const restored = () => {
      lightRoom();
      draw();
    };
    renderer.domElement.addEventListener("webglcontextrestored", restored);

    camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    camera.position.set(1, 0.6, 2.2);
    // The lamp rides on the camera, so the relief stays lit from the same side while orbiting.
    lamp = new THREE.DirectionalLight(0xffffff, 0);
    camera.add(lamp);
    scene.add(camera);
    applyLight(light);
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    controls.addEventListener("change", draw);

    const resize = new ResizeObserver(() => {
      const { clientWidth: w, clientHeight: h } = host;
      if (!w || !h) return;
      renderer!.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      draw();
    });
    resize.observe(host);

    const moves = ["pointerdown", "pointermove", "pointerup", "pointercancel"] as const;
    for (const name of moves) host.addEventListener(name, pointer, { capture: true });
    window.addEventListener("keydown", keys);

    return () => {
      for (const name of moves) host.removeEventListener(name, pointer, { capture: true });
      window.removeEventListener("keydown", keys);
      loadId++;
      resize.disconnect();
      disposeModel();
      cancelAnimationFrame(frame); // closing an open tool asks for one more
      controls.dispose();
      for (const m of [clay, normals, wire]) m.dispose();
      renderer?.domElement.removeEventListener("webglcontextrestored", restored);
      room?.dispose();
      renderer?.dispose();
      renderer?.forceContextLoss(); // the browser keeps only a few contexts, and drops the oldest when there are more
      renderer?.domElement.remove();
      renderer = undefined;
    };
  });

  $effect(() => {
    const target = url;
    if (renderer) load(target);
  });

  $effect(() => {
    const current = mode;
    if (renderer) applyMode(current);
  });

  $effect(() => {
    const current = light;
    if (renderer) applyLight(current);
  });

  $effect(() => {
    const [body, lines, bone] = [colour("clay"), colour("wire"), colour("bone")];
    clay.color.set(body);
    for (const made of clayWithDetail.values()) made.color.set(body);
    wire.color.set(lines);
    if (bones) (bones.material as THREE.LineBasicMaterial).color.set(bone);
    draw();
  });

  $effect(() => {
    if (!active || !renderer) return;
    clock.getDelta(); // the time it was hidden does not count
    untrack(() => {
      if (playing >= 0 && !ticking) ticking = requestAnimationFrame(tick);
      draw();
    });
  });

  const tool = $derived<Tool | null>(editing ? "bones" : painting ? "weights" : arming ? "weapon" : picking ? "parts" : null);
  // What the user can do now, in one or more short sentences.
  const hint = $derived.by((): string[] => {
    if (recording) return ["Recording one full turn…"];
    if (arming) return ["Drag the arrows to move the weapon, or the rings to turn it, in the hand's own directions", "drag beside it to orbit"];
    if (picking) {
      if (pickBusy) return [pickParts.some((p) => p.count) ? "Looking…" : "Getting ready; the first time takes about ten seconds…"];
      if (pickNote) return [pickNote];
      const part = pickParts[pickCurrent];
      if (!part?.clicks) return ["Click the part you want on the model, such as a hat, a shirt or a tail", "drag to orbit"];
      return ["Too much or too little? Try Other guess, or click more to add, and Alt-click to take away", "drag to orbit"];
    }
    if (painting) {
      if (playing >= 0) return ["Painting waits while a clip plays", "choose Rest pose to go on"];
      if (paintNote) return [paintNote];
      const done = `${paintCount.toLocaleString()} vertices painted`;
      if (paintMode === "piece") return ["Click a piece of the model, such as a sword modelled with it, to give all of it to the chosen bone, so that it stays stiff", done];
      return ["Paint on the model", "Alt-click picks the bone there", "drag beside the model to orbit", done];
    }
    if (editing) {
      if (playing >= 0) return ["Bending with the bones where you put them; the skin around them is fitted roughly, and properly by the Skeleton step after Apply", "choose Rest pose to go on placing"];
      return ["Drag a dot to where the joint belongs; with Shift, everything below it comes along", "drag beside the dots to orbit"];
    }
    return ["drag to orbit, scroll to zoom, right-drag to pan"];
  });

  /** How things stand, for the page, which has the controls. Each value follows what happens in the view. */
  export const live = {
    get phase() {
      return phase;
    },
    /** While loading: how far, such as "40%". After an error: why, when that is known. */
    get detail() {
      return detail;
    },
    get triangles() {
      return faces;
    },
    get rigged() {
      return rigged;
    },
    get clips() {
      return clips;
    },
    /** The clip that plays, -1 for the rest pose. */
    get playing() {
      return playing;
    },
    /** The skeleton is drawn over the model. */
    get bones() {
      return showBones;
    },
    get parts() {
      return parts;
    },
    get alone() {
      return alone;
    },
    get recording() {
      return recording;
    },
    /** The tools that can be opened on this model now. */
    get tools(): Tool[] {
      return [...(mark && onplace ? (["bones"] as const) : []), ...(mark && onpaint ? (["weights"] as const) : []), ...(weapon && grip && ongrip ? (["weapon"] as const) : []), ...(whole && pick && onpicked ? (["parts"] as const) : [])];
    },
    /** The tool that is open. */
    get tool() {
      return tool;
    },
    /** Changes made with the open tool that were not applied. */
    get unsaved() {
      return (editing && canUndo) || (painting && paintUndo) || (arming && armMoved) || (picking && pickChanged);
    },
    /** What the mouse does now, in sentences. */
    get hint(): string {
      return hint.map((h) => h[0].toUpperCase() + h.slice(1) + (/[.…]$/.test(h) ? "" : ".")).join(" ");
    },
  };
</script>

<div class="viewer" bind:this={host}>
  {#if phase === "empty"}
    <p class="note">No model yet. It appears here as soon as a stage finishes.</p>
  {:else if phase === "loading"}
    <p class="note">Loading model… {detail}</p>
  {:else if phase === "error"}
    <p class="note">{detail || "The model could not be loaded."}</p>
  {:else}
    {#if editing}
      <div class="rig" role="group" aria-label="Place bones">
        <button type="button" class="go" disabled={!canUndo || !onplace} title="Runs the Skeleton step and what follows it: the skin is fitted to the bones where you put them" onclick={() => { const made = editor!.result(); finishPlacing(() => onplace?.(made)); }}>Apply</button>
        <button type="button" disabled={!canUndo} title="Ctrl+Z" onclick={() => editor?.undo()}>Undo</button>
        <button type="button" onclick={stopPlacing}>Cancel</button>
        <label title="Puts the dot in the middle of the limb under the pointer. Off: the dot keeps its distance from you."><input type="checkbox" bind:checked={snap} onchange={() => editor && (editor.snap = snap)} /> Snap to middle</label>
        {#if canMirror}
          <label title="The other side follows, as in a mirror. Starts switched off when the two sides of the skeleton differ."><input type="checkbox" bind:checked={mirror} onchange={() => editor && (editor.mirror = mirror)} /> Both sides</label>
        {/if}
        {#if byHand}
          <button type="button" disabled={!onplace} title="Puts every bone back where it was before you moved any" onclick={() => finishPlacing(() => onplace?.(null))}>Start over</button>
        {/if}
        {#if clips.length}
          <select aria-label="Try a clip" title="Play a clip with the bones where you put them, to see where the model bends. The skin is fitted roughly here; the Skeleton step fits it properly after Apply. Dragging waits while it plays." value={playing} onchange={(e) => play(Number((e.currentTarget as HTMLSelectElement).value))}>
            <option value={-1}>Rest pose</option>
            {#each clips as name, i (i)}<option value={i}>{name}</option>{/each}
          </select>
        {/if}
        {#if onperson}
          <button type="button" title="For when arms or legs are missing: replaces the skeleton with that of a person, sized to the model, for you to put in place" onclick={() => finishPlacing(() => onperson?.())}>Use a person's skeleton</button>
        {/if}
      </div>
      <span class="joint">{joint}</span>
    {:else if painting}
      <div class="rig" role="group" aria-label="Paint weights">
        <button type="button" class="go" disabled={!paintUndo || !onpaint} title="Runs the Skeleton step again with these weights, and what follows it" onclick={() => { const made = brush!.result(); stopPainting(); onpaint?.(made); }}>Apply</button>
        <button type="button" disabled={!paintUndo} title="Ctrl+Z" onclick={() => brush?.undo()}>Undo</button>
        <button type="button" onclick={stopPainting}>Cancel</button>
        <select aria-label="Bone" title="The bone whose share you paint; Alt-click on the model picks the one that moves that spot most" bind:value={paintBone} onchange={() => brush?.choose(paintBone)}>
          {#each paintBones as b (b.index)}<option value={b.index}>{b.label}</option>{/each}
        </select>
        {#each [["add", "Add"], ["remove", "Take away"], ["smooth", "Even out"], ["piece", "Whole piece"]] as [value, label] (value)}
          <button type="button" class:on={paintMode === value} onclick={() => { paintMode = value as BrushMode; paintNote = ""; if (brush) Object.assign(brush, { mode: paintMode, note: "" }); }}>{label}</button>
        {/each}
        <label title="How wide the brush is, as a share of the model's height">Size <input type="range" min="1" max="25" bind:value={paintSize} oninput={() => brush && (brush.radius = paintSize / 100)} /></label>
        <label title="How much one pass changes">Strength <input type="range" min="5" max="100" bind:value={paintStrength} oninput={() => brush && (brush.strength = paintStrength / 100)} /></label>
        {#if paintCanMirror}
          <label title="The same bone on the other side is painted as in a mirror"><input type="checkbox" bind:checked={paintMirror} onchange={() => brush && (brush.mirror = paintMirror)} /> Both sides</label>
        {/if}
        {#if painted && painted.skeleton === mark}
          <button type="button" disabled={!onpaint} title="Back to the weights as the Skeleton step made them" onclick={() => { stopPainting(); onpaint?.(null); }}>Start over</button>
        {/if}
        {#if clips.length}
          <select aria-label="Try a clip" title="Play a clip to see how the skin moves; painting waits while it plays" value={playing} onchange={(e) => play(Number((e.currentTarget as HTMLSelectElement).value))}>
            <option value={-1}>Rest pose</option>
            {#each clips as name, i (i)}<option value={i}>{name}</option>{/each}
          </select>
        {/if}
      </div>
    {:else if arming}
      <div class="rig" role="group" aria-label="Place weapon">
        <button type="button" class="go" disabled={!armMoved} title="Runs the Skeleton step again with the weapon here, and what follows it" onclick={() => { const made = armed(); stopArming(true); if (made) ongrip?.(made); }}>Apply</button>
        <button type="button" onclick={() => stopArming()}>Cancel</button>
        <button type="button" class:on={armTool === "translate"} onclick={() => { armTool = "translate"; handles?.setMode("translate"); }}>Move</button>
        <button type="button" class:on={armTool === "rotate"} onclick={() => { armTool = "rotate"; handles?.setMode("rotate"); }}>Turn</button>
        <label title="Larger or smaller than now">Size <input type="range" min="25" max="300" bind:value={armSize} oninput={resize} /> {armSize}%</label>
        <button type="button" title="Back to where the Skeleton step puts it by itself: the handle in the palm, the blade forward" onclick={() => { stopArming(); ongrip?.(null); }}>Start over</button>
      </div>
    {:else if picking}
      <div class="rig" role="group" aria-label="Pick parts">
        <button type="button" class="go" disabled={!pickReady} title="Runs the Separate parts step with what you picked" onclick={() => { const made = picker!.result(); const rest = pickSplit; stopPicking(); onpicked?.(made, rest); }}>Cut out {pickParts.filter((p) => p.count).length > 1 ? "these parts" : "this part"}</button>
        <button type="button" class:on={pickMode === "add"} aria-pressed={pickMode === "add"} title="A click adds what is there to the part" onclick={() => picker && (picker.mode = pickMode = "add")}>Add</button>
        <button type="button" class:on={pickMode === "remove"} aria-pressed={pickMode === "remove"} title="A click takes what is there away from the part; Alt-click does so at any time" onclick={() => picker && (picker.mode = pickMode = "remove")}>Take away</button>
        <button type="button" disabled={pickBusy || !pickParts[pickCurrent]?.clicks} title="The last click can mean more or less of the model: shows the next answer to it" onclick={() => picker?.otherGuess()}>Other guess</button>
        <button type="button" disabled={!pickUndo} title="Ctrl+Z" onclick={() => picker?.undo()}>Undo</button>
        <ul class="picked wide">
          {#each pickParts as part, i (i)}
            <li class:on={i === pickCurrent}>
              <button type="button" class="swatch" style:background={part.colour} aria-label={`Go on with ${part.name || `part ${i + 1}`}`} aria-pressed={i === pickCurrent} onclick={() => picker?.choose(i)}></button>
              <input type="text" maxlength="40" placeholder={`Part ${i + 1}`} aria-label={`Name of part ${i + 1}`} value={part.name} onfocus={() => picker?.choose(i)} oninput={(e) => picker?.rename(i, e.currentTarget.value)} />
              <button type="button" class="drop" aria-label={`Remove ${part.name || `part ${i + 1}`}`} title="Remove" disabled={pickBusy} onclick={() => picker?.removePart(i)}>×</button>
            </li>
          {/each}
        </ul>
        <button type="button" class="wide" disabled={!pickMore} onclick={() => picker?.addPart()}>Pick another part</button>
        {#if split !== null}
          <label title="PartLLM splits what you did not pick. Off: the rest stays in one piece."><input type="checkbox" bind:checked={pickSplit} /> Split the rest too</label>
        {/if}
        <button type="button" class="wide" onclick={stopPicking}>Cancel</button>
      </div>
    {/if}
    {#if tool || recording}<span class="count">{live.hint}</span>{/if}
  {/if}
</div>

<style>
  .viewer {
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 320px;
    border-radius: var(--radius);
    background: var(--viewer);
    overflow: hidden;
  }
  .viewer :global(canvas) {
    display: block;
    width: 100%;
    height: 100%;
    touch-action: none;
  }
  .note {
    position: absolute;
    inset: 0;
    display: grid;
    place-items: center;
    margin: 0;
    padding: 1rem;
    text-align: center;
    color: var(--viewer-text);
    pointer-events: none;
  }
  .rig {
    position: absolute;
    left: 0.6rem;
    top: 0.6rem;
    right: 0.6rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    pointer-events: none;
  }
  .rig button {
    pointer-events: auto;
    padding: 0.25rem 0.6rem;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: var(--viewer-tool);
    color: var(--viewer-tool-text);
    font: inherit;
    font-size: 0.82rem;
    cursor: pointer;
  }
  .rig button:disabled {
    opacity: 0.45;
    cursor: default;
  }
  .rig select {
    pointer-events: auto;
    width: auto;
    max-width: 14rem;
    padding: 0.2rem 0.4rem;
    background: var(--viewer-tool);
    color: var(--viewer-tool-text);
    font-size: 0.82rem;
  }
  .rig label {
    pointer-events: auto;
    display: flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.25rem 0.5rem;
    border-radius: 6px;
    background: var(--viewer-tool);
    color: var(--viewer-tool-text);
    font-size: 0.82rem;
  }
  .picked {
    display: grid;
    gap: 4px;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .picked li {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 3px 4px;
    border-radius: 6px;
  }
  .picked li.on {
    background: var(--accent-soft);
  }
  .picked input {
    pointer-events: auto;
    flex: 1;
    min-width: 0;
    min-height: 28px;
    padding: 2px 6px;
    font-size: 13px;
  }
  .rig .picked .swatch {
    flex: none;
    width: 20px;
    height: 20px;
    padding: 0;
    border-radius: 4px;
  }
  .rig .picked .drop {
    flex: none;
    padding: 0 6px;
    border: 0;
    background: none;
  }
  .joint {
    position: absolute;
    right: 0.75rem;
    bottom: 0.6rem;
    color: var(--viewer-text-strong);
    font-size: 0.95rem;
    pointer-events: none;
  }
  .rig button.go:not(:disabled),
  .rig button.on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .count {
    position: absolute;
    left: 0.75rem;
    bottom: 0.6rem;
    font-size: 0.78rem;
    color: var(--viewer-text);
    pointer-events: none;
  }
</style>
