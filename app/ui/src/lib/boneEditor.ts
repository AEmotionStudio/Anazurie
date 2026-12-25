// Dragging a model's joints to other places. The model itself stays still: the Rig step moves the bones and fits the skin to them.
import * as THREE from "three";

/** Where joints belong: the number of the bone in the skin, and its place in the model. */
export type Places = Record<string, number[]>;
export interface PlacedJoints {
  /** Which skeleton the numbers count in, as the Rig step wrote it into the model. */
  skeleton: string;
  at: Places;
}

const ROLES = ["Hips", "Left hip", "Right hip", "Lower back", "Left knee", "Right knee", "Middle back", "Left ankle", "Right ankle", "Upper back", "Left toes", "Right toes", "Neck", "Left collarbone", "Right collarbone", "Head", "Left shoulder", "Right shoulder", "Left elbow", "Right elbow", "Left wrist", "Right wrist"];
// The same bones in the same order, by the names each naming scheme gives them.
const NAMES = [
  "Hips LeftUpLeg RightUpLeg Spine LeftLeg RightLeg Spine1 LeftFoot RightFoot Spine2 LeftToeBase RightToeBase Neck LeftShoulder RightShoulder Head LeftArm RightArm LeftForeArm RightForeArm LeftHand RightHand",
  "pelvis thigh_l thigh_r spine_01 calf_l calf_r spine_02 foot_l foot_r spine_03 ball_l ball_r neck_01 clavicle_l clavicle_r head upperarm_l upperarm_r lowerarm_l lowerarm_r hand_l hand_r",
  "J_Bip_C_Hips J_Bip_L_UpperLeg J_Bip_R_UpperLeg J_Bip_C_Spine J_Bip_L_LowerLeg J_Bip_R_LowerLeg J_Bip_C_Chest J_Bip_L_Foot J_Bip_R_Foot J_Bip_C_UpperChest J_Bip_L_ToeBase J_Bip_R_ToeBase J_Bip_C_Neck J_Bip_L_Shoulder J_Bip_R_Shoulder J_Bip_C_Head J_Bip_L_UpperArm J_Bip_R_UpperArm J_Bip_L_LowerArm J_Bip_R_LowerArm J_Bip_L_Hand J_Bip_R_Hand",
];
const BODY = new Map(NAMES.flatMap((line) => line.split(" ").map((name, i) => [name, ROLES[i]] as const)));
/** Everything below these moves with them: fingers with the wrist, toes with the ankle. */
const WHOLE = /ankle|wrist|^Head$/;
const REACH = 14; // pixels around a dot that still count as on it
const STILL = 3; // pixels the pointer may move in a click
const EVEN = 0.03; // of the height: how far the two sides may differ for mirroring to start switched on
const ASTRAY = 0.1; // of the height: left and right bones further than this from facing each other were named for another body

/** A bone's name as a person would say it. */
export function friendly(name: string, person = true): string {
  const role = person && BODY.get(name);
  if (role) return role;
  const plain = name
    .replace(/^J_(Bip|Sec|Adj)_/, "")
    .replace(/^C_/, "")
    .replace(/([a-z])([A-Z0-9])/g, "$1 $2")
    .replace(/_/g, " ")
    .toLowerCase()
    .replace(/^l | l$/, " left ")
    .replace(/^r | r$/, " right ")
    .replace(/\s+/g, " ")
    .trim();
  return plain.charAt(0).toUpperCase() + plain.slice(1);
}

/** The name of the same bone on the other side, or null for one in the middle. */
function otherSide(name: string): string | null {
  const pairs: [RegExp, string][] = [
    [/^Left/, "Right"],
    [/^Right/, "Left"],
    [/_l$/, "_r"],
    [/_r$/, "_l"],
    [/^(J_[A-Za-z]+)_L_/, "$1_R_"],
    [/^(J_[A-Za-z]+)_R_/, "$1_L_"],
  ];
  for (const [side, other] of pairs) if (side.test(name)) return name.replace(side, other);
  return null;
}

function dotPicture(edge: string): THREE.Texture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const pen = canvas.getContext("2d")!;
  pen.beginPath();
  pen.arc(32, 32, 26, 0, Math.PI * 2);
  pen.fillStyle = "#fff";
  pen.fill();
  pen.lineWidth = 7;
  pen.strokeStyle = edge;
  pen.stroke();
  const picture = new THREE.CanvasTexture(canvas);
  picture.colorSpace = THREE.SRGBColorSpace;
  return picture;
}

/** Colours of the dots: as they were, put somewhere else, under the pointer; of their outline and of the lines between them. */
export interface BoneColours {
  bone: string;
  moved: string;
  held: string;
  edge: string;
  web: string;
}

export class BoneEditor {
  readonly group = new THREE.Group();
  snap = true;
  mirror: boolean;
  readonly canMirror: boolean;

  private places: THREE.Vector3[];
  /** Where the joints were when the editor opened. */
  private readonly origin: THREE.Vector3[];
  /** The model as it was, while it bends with the joints where they were put (see bend). */
  private saved: { positions: THREE.Vector3[]; inverses: THREE.Matrix4[]; index: Float32Array; weight: Float32Array } | null = null;
  private readonly parents: number[];
  private readonly partner: number[];
  private readonly person: boolean;
  private readonly dots: number[];
  private readonly middle: number;
  private readonly moved: Set<number>;
  private readonly history: { places: THREE.Vector3[]; moved: number[] }[] = [];
  private readonly solid: THREE.Mesh;
  private readonly points: THREE.Points;
  private readonly lines: THREE.LineSegments;
  private readonly ray = new THREE.Raycaster();
  private readonly plain: THREE.Color;
  private readonly placed: THREE.Color;
  private readonly held: THREE.Color;
  private over = -1;
  private drag: { bone: number; from: THREE.Vector2; offset: THREE.Vector2; begun: boolean; alone: boolean } | null = null;

  constructor(
    private readonly mesh: THREE.SkinnedMesh,
    private readonly mark: string,
    earlier: PlacedJoints | null,
    private readonly camera: THREE.PerspectiveCamera,
    private readonly canvas: HTMLCanvasElement,
    private readonly changed: () => void,
    colours: BoneColours,
  ) {
    this.plain = new THREE.Color(colours.bone);
    this.placed = new THREE.Color(colours.moved);
    this.held = new THREE.Color(colours.held);
    const bones = mesh.skeleton.bones;
    this.places = bones.map((b) => b.getWorldPosition(new THREE.Vector3()));
    this.origin = this.places.map((p) => p.clone());
    this.parents = bones.map((b) => bones.indexOf(b.parent as THREE.Bone));
    this.moved = new Set(earlier?.skeleton === mark ? Object.keys(earlier.at).map(Number) : []);
    // A dot for each bone that moves something, and for the body's main joints; finger bones without any skin would only be in the way.
    const used = new Set<number>();
    const { skinIndex, skinWeight } = mesh.geometry.attributes;
    for (let v = 0; v < skinIndex.count; v++) for (let c = 0; c < 4; c++) if (skinWeight.getComponent(v, c) > 0) used.add(skinIndex.getComponent(v, c));
    this.dots = bones.map((_, i) => i).filter((i) => (used.has(i) || BODY.has(bones[i].name)) && !/^weapon_[rl]$/.test(bones[i].name));

    mesh.geometry.computeBoundingBox();
    const box = mesh.geometry.boundingBox!;
    const height = box.max.y - box.min.y;
    const half = (list: number[]) => [...list].sort((a, b) => a - b)[list.length >> 1];
    const gap = (i: number, k: number) => this.mirrored(this.places[i]).distanceTo(this.places[k]);
    const named = new Map(bones.map((b, i) => [b.name, i]));
    let partner = bones.map((b) => named.get(otherSide(b.name) ?? "") ?? -1);
    let pairs = this.dots.filter((i) => partner[i] > i);
    this.middle = pairs.length ? half(pairs.map((i) => (this.places[i].x + this.places[partner[i]].x) / 2)) : (box.min.x + box.max.x) / 2;
    // One arm in the wrong place is a mistake to put right; nearly half the pairs astray is another kind of body.
    this.person = pairs.length > 0 && pairs.filter((i) => gap(i, partner[i]) > ASTRAY * height).length <= 0.35 * pairs.length;
    if (!this.person) {
      // An animal's bones carry a person's names, the head perhaps that of an arm: go by where they are.
      this.middle = half(this.dots.map((i) => this.places[i].x));
      const facing = (i: number) => this.dots.reduce((best, k) => (gap(i, k) < gap(i, best) ? k : best), i);
      partner = bones.map((_, i) => {
        const k = this.dots.includes(i) ? facing(i) : i;
        return k !== i && facing(k) === i && gap(i, k) < 2 * ASTRAY * height ? k : -1;
      });
      pairs = this.dots.filter((i) => partner[i] > i);
    }
    this.partner = partner;
    this.canMirror = pairs.length > 0;
    this.mirror = this.canMirror && this.person && Math.max(...pairs.map((i) => gap(i, partner[i]))) < EVEN * height;

    // The model at rest, only to find where the pointer goes through it.
    this.solid = new THREE.Mesh(mesh.geometry, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.dots.length * 3), 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(this.dots.length * 3), 3));
    const seen = { depthTest: false, depthWrite: false, transparent: true, toneMapped: false };
    this.points = new THREE.Points(geometry, new THREE.PointsMaterial({ ...seen, size: 13 * Math.min(window.devicePixelRatio, 2), sizeAttenuation: false, vertexColors: true, map: dotPicture(colours.edge) }));
    const web = new THREE.BufferGeometry();
    web.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.dots.length * 6), 3));
    this.lines = new THREE.LineSegments(web, new THREE.LineBasicMaterial({ ...seen, color: colours.web, opacity: 0.8 }));
    this.lines.renderOrder = 10;
    this.points.renderOrder = 11;
    this.lines.frustumCulled = this.points.frustumCulled = false;
    this.group.add(this.lines, this.points);
    this.redraw();
  }

  get canUndo(): boolean {
    return this.history.length > 0;
  }

  /** What the pointer is on, in words. */
  get label(): string {
    const bone = this.drag?.bone ?? this.over;
    return bone < 0 ? "" : friendly(this.mesh.skeleton.bones[bone].name, this.person);
  }

  result(): PlacedJoints {
    const round = (x: number) => Math.round(x * 1e5) / 1e5;
    return { skeleton: this.mark, at: Object.fromEntries([...this.moved].sort((a, b) => a - b).map((i) => [String(i), this.places[i].toArray().map(round)])) };
  }

  undo() {
    const last = this.history.pop();
    if (!last) return;
    this.places = last.places;
    this.moved.clear();
    last.moved.forEach((i) => this.moved.add(i));
    this.redraw();
  }

  /** True when the pointer took hold of a dot, so that the view must not turn. */
  down(event: PointerEvent): boolean {
    if (event.button !== 0 || this.drag) return false;
    const at = this.pixel(event);
    const bone = this.nearest(at);
    if (bone < 0) return false;
    // Keep the dot under the same spot of the pointer.
    this.drag = { bone, from: at, offset: this.onScreen(this.places[bone]).sub(at), begun: false, alone: !event.shiftKey };
    this.redraw();
    return true;
  }

  move(event: PointerEvent): boolean {
    const at = this.pixel(event);
    const drag = this.drag;
    if (!drag) {
      const over = this.nearest(at);
      if (over !== this.over) {
        this.over = over;
        this.redraw();
      }
      return false;
    }
    if (!drag.begun) {
      if (at.distanceTo(drag.from) < STILL) return true;
      drag.begun = true;
      this.history.push({ places: this.places.map((p) => p.clone()), moved: [...this.moved] });
    }
    this.put(drag.bone, this.under(at.add(drag.offset), this.places[drag.bone]), drag.alone);
    this.redraw();
    return true;
  }

  up(): boolean {
    if (!this.drag) return false;
    this.drag = null;
    this.redraw();
    return true;
  }

  /** On: the skeleton takes the joints where they were put, and the skin around the bones that changed is shared among
   * them and their neighbours by how near each is, roughly as the Rig step will fit it, so that a clip played now shows
   * where the model bends. Off: the model as it was, to go on placing. */
  bend(on: boolean) {
    const skeleton = this.mesh.skeleton;
    const bones = skeleton.bones;
    const { skinIndex, skinWeight } = this.mesh.geometry.attributes as Record<string, THREE.BufferAttribute>;
    if (!on) {
      if (!this.saved) return;
      const saved = this.saved;
      bones.forEach((b, i) => b.position.copy(saved.positions[i]));
      skeleton.boneInverses = saved.inverses;
      for (let i = 0; i < saved.index.length; i++) {
        skinIndex.array[i] = saved.index[i];
        skinWeight.array[i] = saved.weight[i];
      }
      skinIndex.needsUpdate = skinWeight.needsUpdate = true;
      bones.forEach((b) => b.updateMatrixWorld(true));
      this.saved = null;
      return;
    }
    if (this.saved) return;
    this.saved = {
      positions: bones.map((b) => b.position.clone()),
      inverses: skeleton.boneInverses.map((m) => m.clone()),
      index: Float32Array.from(skinIndex.array),
      weight: Float32Array.from(skinWeight.array),
    };
    const depth = (i: number): number => (this.parents[i] < 0 ? 0 : 1 + depth(this.parents[i]));
    for (const i of bones.map((_, i) => i).sort((a, b) => depth(a) - depth(b))) {
      const bone = bones[i];
      bone.parent?.updateWorldMatrix(true, false);
      bone.position.copy(bone.parent ? bone.parent.worldToLocal(this.places[i].clone()) : this.places[i]);
      bone.updateMatrixWorld(true);
    }
    skeleton.calculateInverses();
    this.reweigh(skinIndex, skinWeight);
  }

  private reweigh(skinIndex: THREE.BufferAttribute, skinWeight: THREE.BufferAttribute) {
    const count = this.places.length;
    const children = Array.from({ length: count }, () => [] as number[]);
    this.parents.forEach((p, k) => p >= 0 && children[p].push(k));
    const box = new THREE.Box3().setFromPoints(this.origin);
    const height = Math.max(box.max.y - box.min.y, 1e-6);
    // A bone changed when the way to one of its children did: it is longer, shorter or turned.
    const changed = new Set<number>();
    for (let b = 0; b < count; b++)
      for (const c of children[b]) {
        const now = this.places[c].clone().sub(this.places[b]);
        if (now.distanceTo(this.origin[c].clone().sub(this.origin[b])) > 1e-4 * height) changed.add(b);
      }
    if (!changed.size) return;
    const near = new Set(changed);
    for (const b of changed) {
      if (this.parents[b] >= 0) near.add(this.parents[b]);
      children[b].forEach((c) => near.add(c));
    }
    const toMesh = this.mesh.matrixWorld.clone().invert();
    const at = this.places.map((p) => p.clone().applyMatrix4(toMesh));
    const ends = at.map((p, b) => (children[b].length ? children[b].reduce((sum, c) => sum.add(at[c]), new THREE.Vector3()).divideScalar(children[b].length) : p));
    const segment = new THREE.Line3();
    const closest = new THREE.Vector3();
    const point = new THREE.Vector3();
    const soft = (0.02 * height) ** 2;
    const position = this.mesh.geometry.attributes.position;
    for (let v = 0; v < skinIndex.count; v++) {
      const row = new Map<number, number>();
      for (let c = 0; c < 4; c++) {
        const w = skinWeight.getComponent(v, c);
        if (w > 0) row.set(skinIndex.getComponent(v, c), (row.get(skinIndex.getComponent(v, c)) ?? 0) + w);
      }
      if ([...row].reduce((sum, [b, w]) => sum + (changed.has(b) ? w : 0), 0) < 0.01) continue;
      const share = [...row].reduce((sum, [b, w]) => sum + (near.has(b) ? w : 0), 0);
      point.fromBufferAttribute(position, v);
      const scores = [...near]
        .map((b) => {
          segment.set(at[b], ends[b]).closestPointToPoint(point, true, closest);
          return [b, 1 / (closest.distanceToSquared(point) + soft) ** 2] as [number, number];
        })
        .sort((x, y) => y[1] - x[1])
        .slice(0, 3);
      const total = scores.reduce((sum, [, s]) => sum + s, 0);
      for (const b of near) row.delete(b);
      for (const [b, s] of scores) row.set(b, (s / total) * share);
      const kept = [...row].sort((x, y) => y[1] - x[1]).slice(0, 4);
      const sum = kept.reduce((s, [, w]) => s + w, 0) || 1;
      for (let c = 0; c < 4; c++) {
        skinIndex.setComponent(v, c, kept[c]?.[0] ?? 0);
        skinWeight.setComponent(v, c, (kept[c]?.[1] ?? 0) / sum);
      }
    }
    skinIndex.needsUpdate = skinWeight.needsUpdate = true;
  }

  dispose() {
    this.bend(false);
    (this.solid.material as THREE.Material).dispose();
    const material = this.points.material as THREE.PointsMaterial;
    material.map?.dispose();
    for (const part of [this.points, this.lines]) {
      part.geometry.dispose();
      (part.material as THREE.Material).dispose();
    }
  }

  private mirrored(place: THREE.Vector3): THREE.Vector3 {
    return new THREE.Vector3(2 * this.middle - place.x, place.y, place.z);
  }

  private below(bone: number): number[] {
    const found = [bone];
    for (let i = 0; i < found.length; i++) this.parents.forEach((p, k) => p === found[i] && found.push(k));
    return found;
  }

  private put(bone: number, place: THREE.Vector3, alone: boolean) {
    const shift = place.clone().sub(this.places[bone]);
    const whole = !alone || (this.person && WHOLE.test(friendly(this.mesh.skeleton.bones[bone].name)));
    const set = whole ? this.below(bone) : [bone];
    for (const k of set) {
      this.places[k].add(shift);
      this.moved.add(k);
    }
    if (!this.mirror) return;
    for (const k of set) {
      const other = this.partner[k];
      if (other < 0 || set.includes(other)) continue;
      this.places[other].copy(this.mirrored(this.places[k]));
      this.moved.add(other);
    }
  }

  /** The place in the model under a pixel: the middle of the limb there, or beside the model the same depth as before. */
  private under(pixel: THREE.Vector2, before: THREE.Vector3): THREE.Vector3 {
    const size = this.canvas.getBoundingClientRect();
    this.ray.setFromCamera(new THREE.Vector2((pixel.x / size.width) * 2 - 1, 1 - (pixel.y / size.height) * 2), this.camera);
    const { origin, direction } = this.ray.ray;
    const ahead = this.camera.getWorldDirection(new THREE.Vector3());
    const depth = before.clone().sub(origin).dot(ahead) / direction.dot(ahead);
    if (this.snap) {
      // From where the ray goes in until it has come out of everything it went into, so that clothes over a limb count as one.
      const spans: [number, number][] = [];
      let start = 0;
      let inside = 0;
      for (const hit of this.ray.intersectObject(this.solid, false)) {
        if (hit.face!.normal.dot(direction) < 0) {
          if (!inside++) start = hit.distance;
        } else if (inside && !--inside) spans.push([start, hit.distance]);
      }
      const far = ([a, b]: [number, number]) => Math.max(a - depth, depth - b, 0);
      const span = spans.sort((a, b) => far(a) - far(b))[0];
      if (span) return origin.clone().addScaledVector(direction, (span[0] + span[1]) / 2);
    }
    return origin.clone().addScaledVector(direction, depth);
  }

  private pixel(event: PointerEvent): THREE.Vector2 {
    const size = this.canvas.getBoundingClientRect();
    return new THREE.Vector2(event.clientX - size.left, event.clientY - size.top);
  }

  private onScreen(place: THREE.Vector3): THREE.Vector2 {
    const size = this.canvas.getBoundingClientRect();
    const p = place.clone().project(this.camera);
    return new THREE.Vector2(((p.x + 1) / 2) * size.width, ((1 - p.y) / 2) * size.height);
  }

  private nearest(at: THREE.Vector2): number {
    let best = -1;
    let gap = REACH;
    for (const i of this.dots) {
      const d = this.onScreen(this.places[i]).distanceTo(at);
      if (d < gap) [best, gap] = [i, d];
    }
    return best;
  }

  private redraw() {
    const { position, color } = this.points.geometry.attributes;
    const held = this.drag?.bone ?? this.over;
    this.dots.forEach((bone, i) => {
      position.setXYZ(i, ...this.places[bone].toArray());
      const c = bone === held ? this.held : this.moved.has(bone) ? this.placed : this.plain;
      color.setXYZ(i, c.r, c.g, c.b);
    });
    position.needsUpdate = color.needsUpdate = true;
    const ends = this.lines.geometry.attributes.position;
    this.dots.forEach((bone, i) => {
      let up = this.parents[bone];
      while (up >= 0 && !this.dots.includes(up)) up = this.parents[up];
      ends.setXYZ(2 * i, ...this.places[bone].toArray());
      ends.setXYZ(2 * i + 1, ...this.places[up < 0 ? bone : up].toArray());
    });
    ends.needsUpdate = true;
    this.changed();
  }
}
