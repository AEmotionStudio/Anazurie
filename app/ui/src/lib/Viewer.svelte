<script lang="ts">
  import { onMount } from "svelte";
  import * as THREE from "three";
  import { OrbitControls } from "three/addons/controls/OrbitControls.js";
  import { TransformControls } from "three/addons/controls/TransformControls.js";
  import { BoneEditor, type PlacedJoints } from "./boneEditor";
  import { WeightBrush, HELD, type BrushMode, type PaintedWeights } from "./weightBrush";
  import type { Grip } from "./api";
  import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
  import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

  export type Mode = "textured" | "clay" | "normals" | "wireframe" | "parts";
  export type Light = "soft" | "side" | "front";

  // `placed`: the joints the user placed in this model before. `onplace`: the Rig step can run now, with these joints,
  // or null for the skeleton as it was made; `onperson`: with a standard person's skeleton instead. `painted` and
  // `onpaint`: the same for the weights painted with the brush. `grip`: where the weapon in the hand sits now;
  // `ongrip`: the Rig step can run with it somewhere else, or null for the place it finds itself.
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
  } = $props();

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
  let recording = $state(false);
  let frame = 0;
  let loadId = 0;
  const originals = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  const clay = new THREE.MeshStandardMaterial({ color: 0xb9b9b9, roughness: 0.85, metalness: 0 });
  const normals = new THREE.MeshNormalMaterial();
  const wire = new THREE.MeshBasicMaterial({ color: 0x9fd3ff, wireframe: true });

  // A model in separate parts: its objects are named part_01, part_02… and may carry the name it was guessed to have.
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
      // Steps of the golden angle keep neighbouring numbers apart in colour.
      const colour = new THREE.Color().setHSL((index * 0.618034) % 1, 0.62, [0.58, 0.44, 0.7][index % 3]);
      const meshes: THREE.Mesh[] = [];
      object.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o as THREE.Mesh));
      const paint = new THREE.MeshStandardMaterial({ color: colour, roughness: 0.75, metalness: 0 });
      for (const mesh of meshes) partPaint.set(mesh, paint);
      found.push({ label: `Part ${index + 1}`, guess: String(object.userData.guess ?? ""), colour: `#${colour.getHexString()}`, meshes });
    }
    parts = found;
  }

  function showAlone(index: number) {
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
    });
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
  let armFrom: { position: THREE.Vector3; quaternion: THREE.Quaternion; scale: THREE.Vector3 } | null = null;

  function startArming() {
    if (!renderer || !model || !weapon || recording) return;
    play(-1);
    armFrom = { position: weapon.position.clone(), quaternion: weapon.quaternion.clone(), scale: weapon.scale.clone() };
    armSize = 100;
    armMoved = false;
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

  /** The grip the weapon is in now: its bone's change since the start, put onto the grip it was made with. */
  function armed(): Grip | null {
    if (!weapon || !armFrom || !grip) return null;
    const change = weapon.quaternion.clone().multiply(armFrom.quaternion.clone().invert());
    const turn = change.multiply(new THREE.Quaternion(...grip.turn)).normalize();
    const round = (x: number) => Math.round(x * 1e6) / 1e6;
    return {
      at: weapon.position.toArray().map(round) as [number, number, number],
      turn: turn.toArray().map(round) as [number, number, number, number],
      size: round(grip.size * (weapon.scale.x / armFrom.scale.x)),
    };
  }

  function resize() {
    if (!weapon || !armFrom) return;
    weapon.scale.copy(armFrom.scale).multiplyScalar(armSize / 100);
    armMoved = true;
    draw();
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
    });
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
    if (brush && (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z" && !(event.target as HTMLElement).closest?.("input:not([type=checkbox]):not([type=range]), textarea")) {
      event.preventDefault();
      brush.undo();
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
    if (!renderer || !mixer || playing < 0) return;
    mixer.update(Math.min(clock.getDelta(), 0.1));
    if (!recording) {
      controls.update();
      renderer.render(scene, camera);
    }
    ticking = requestAnimationFrame(tick);
  }

  function play(index: number) {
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

  function toggleBones() {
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

  /** Record one full turn of the model and download it as a video. Resolves to false when the browser cannot record. */
  export async function turntable(name = "model", seconds = 6): Promise<boolean> {
    if (!renderer || phase !== "ready" || recording) return false;
    const type = ["video/webm;codecs=vp9", "video/webm"].find((t) => window.MediaRecorder?.isTypeSupported(t));
    if (!type) return false;
    const canvas = renderer.domElement;
    const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 8_000_000 });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (event) => event.data.size && chunks.push(event.data);
    const finished = new Promise<void>((resolve) => (recorder.onstop = () => resolve()));
    const offset = camera.position.clone().sub(controls.target);
    const up = new THREE.Vector3(0, 1, 0);
    recording = true;
    controls.enabled = false;
    scene.background = new THREE.Color(0x1b1d21); // video has no transparency
    recorder.start();
    const began = performance.now();
    await new Promise<void>((resolve) => {
      const step = (time: number) => {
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
    scene.background = null;
    controls.enabled = true;
    recording = false;
    camera.position.copy(controls.target).add(offset);
    draw();
    save(new Blob(chunks, { type: "video/webm" }), `${name}-turntable.webm`);
    return true;
  }

  function disposeModel() {
    if (!model) return;
    stopArming();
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

  function applyMode(current: Mode) {
    for (const [mesh, material] of originals) {
      mesh.material =
        current === "textured" ? material : current === "parts" ? (partPaint.get(mesh) ?? material) : current === "clay" ? clayFor(mesh, material) : current === "normals" ? normals : wire;
    }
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
        faces = Math.round(count);
        findParts(model);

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
          line.color.set(0xffd23c);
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
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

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
      cancelAnimationFrame(frame);
      cancelAnimationFrame(ticking);
      disposeModel();
      controls.dispose();
      for (const m of [clay, normals, wire]) m.dispose();
      renderer?.dispose();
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
        <button type="button" class="go" disabled={!canUndo || !onplace} title="Runs the Rig step and what follows it: the skin is fitted to the bones where you put them" onclick={() => { const made = editor!.result(); finishPlacing(() => onplace?.(made)); }}>Apply</button>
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
          <select aria-label="Try a clip" title="Play a clip with the bones where you put them, to see where the model bends. The skin is fitted roughly here; the Rig step fits it properly after Apply. Dragging waits while it plays." value={playing} onchange={(e) => play(Number((e.currentTarget as HTMLSelectElement).value))}>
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
        <button type="button" class="go" disabled={!paintUndo || !onpaint} title="Runs the Rig step again with these weights, and what follows it" onclick={() => { const made = brush!.result(); stopPainting(); onpaint?.(made); }}>Apply</button>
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
          <button type="button" disabled={!onpaint} title="Back to the weights as the Rig step made them" onclick={() => { stopPainting(); onpaint?.(null); }}>Start over</button>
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
        <button type="button" class="go" disabled={!armMoved} title="Runs the Rig step again with the weapon here, and what follows it" onclick={() => { const made = armed(); stopArming(true); if (made) ongrip?.(made); }}>Apply</button>
        <button type="button" onclick={() => stopArming()}>Cancel</button>
        <button type="button" class:on={armTool === "translate"} onclick={() => { armTool = "translate"; handles?.setMode("translate"); }}>Move</button>
        <button type="button" class:on={armTool === "rotate"} onclick={() => { armTool = "rotate"; handles?.setMode("rotate"); }}>Turn</button>
        <label title="Larger or smaller than now">Size <input type="range" min="25" max="300" bind:value={armSize} oninput={resize} /> {armSize} %</label>
        <button type="button" title="Back to where the Rig step puts it by itself: the handle in the palm, the blade forward" onclick={() => { stopArming(); ongrip?.(null); }}>Start over</button>
      </div>
    {:else if rigged}
      <div class="rig" role="group" aria-label="Animation">
        {#if clips.length}
          <button type="button" class:on={playing === -1} onclick={() => play(-1)}>Rest pose</button>
          {#each clips as name, i (i)}
            <button type="button" class:on={playing === i} onclick={() => play(i)}>{name}</button>
          {/each}
        {/if}
        <button type="button" class:on={showBones} onclick={toggleBones} title="Draw the skeleton over the model">Bones</button>
        {#if mark && onplace}
          <button type="button" onclick={startPlacing} title="Drag the joints to where they belong">Place bones</button>
        {/if}
        {#if mark && onpaint}
          <button type="button" onclick={startPainting} title="Paint how strongly each bone moves the skin">Paint weights</button>
        {/if}
        {#if weapon && grip && ongrip}
          <button type="button" onclick={startArming} title="Move, turn and size the weapon in the hand">Place weapon</button>
        {/if}
      </div>
    {/if}
    {#if parts.length}
      <ul class="parts" aria-label="Parts" onmouseleave={() => showAlone(-1)}>
        {#each parts as part, i (part.label)}
          <li>
            <button type="button" class:on={alone === i} onmouseenter={() => showAlone(i)} onfocus={() => showAlone(i)} onblur={() => showAlone(-1)}>
              <span class="swatch" style:background={part.colour}></span>{part.label}{#if part.guess}<span class="guess">{part.guess}?</span>{/if}
            </button>
          </li>
        {/each}
      </ul>
    {/if}
    <span class="count">
      {recording ? "Recording one full turn…" : arming ? "Drag the arrows to move the weapon, or the rings to turn it, in the hand's own directions · drag beside it to orbit" : painting ? (playing >= 0 ? "Painting waits while a clip plays · choose Rest pose to go on" : paintNote ? paintNote : paintMode === "piece" ? `Click a piece of the model, such as a sword modelled with it, to give all of it to the chosen bone, so that it stays stiff · ${paintCount.toLocaleString()} vertices painted` : `Paint on the model · Alt-click picks the bone there · drag beside the model to orbit · ${paintCount.toLocaleString()} vertices painted`) : editing ? (playing >= 0 ? "Bending with the bones where you put them; the skin around them is fitted roughly, and properly by the Rig step after Apply · choose Rest pose to go on placing" : "Drag a dot to where the joint belongs; with Shift, everything below it comes along · drag beside the dots to orbit") : `${faces.toLocaleString()} triangles · drag to orbit, scroll to zoom, right-drag to pan`}
    </span>
  {/if}
</div>

<style>
  .viewer {
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 320px;
    border-radius: var(--radius);
    background: radial-gradient(circle at 50% 35%, #33405a, #141a25 75%);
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
    color: var(--muted);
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
    background: rgb(30 33 37 / 0.85);
    color: var(--text);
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
    background: rgb(30 33 37 / 0.85);
    font-size: 0.82rem;
  }
  .rig label {
    pointer-events: auto;
    display: flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.25rem 0.5rem;
    border-radius: 6px;
    background: rgb(30 33 37 / 0.85);
    font-size: 0.82rem;
  }
  .joint {
    position: absolute;
    right: 0.75rem;
    bottom: 0.6rem;
    font-size: 0.95rem;
    pointer-events: none;
  }
  .rig button.go:not(:disabled),
  .rig button.on {
    border-color: var(--accent);
    background: var(--accent-soft);
    color: var(--accent);
  }
  .parts {
    position: absolute;
    top: 0.6rem;
    right: 0.6rem;
    max-height: calc(100% - 3rem);
    margin: 0;
    padding: 0.35rem;
    overflow-y: auto;
    list-style: none;
    border: 1px solid var(--line);
    border-radius: 6px;
    background: rgb(30 33 37 / 0.85);
  }
  .parts button {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    width: 100%;
    padding: 0.15rem 0.4rem;
    border: 0;
    border-radius: 4px;
    background: none;
    color: var(--text);
    font: inherit;
    font-size: 0.82rem;
    text-align: left;
    cursor: default;
  }
  .parts button.on {
    background: var(--accent-soft);
    color: var(--accent);
  }
  .swatch {
    flex: none;
    width: 0.75rem;
    height: 0.75rem;
    border-radius: 3px;
  }
  .guess {
    color: var(--muted);
  }
  .count {
    position: absolute;
    left: 0.75rem;
    bottom: 0.6rem;
    font-size: 0.78rem;
    color: var(--muted);
    pointer-events: none;
  }
</style>
