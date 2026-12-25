// Painting how strongly each bone moves the skin. The model shows one bone's share as colour, from blue (none) to red
// (all of it), and the brush adds to it, takes from it or evens it out. The other bones of each vertex make room, so
// every vertex keeps a whole share; the change shows at once on the model as it moves.
import * as THREE from "three";
import { friendly } from "./boneEditor";

/** The weights the user painted: for each vertex they touched, its bones and their shares. */
export interface PaintedWeights {
  /** Which skeleton the bone numbers count in, as the Rig step wrote it into the model. */
  skeleton: string;
  at: Record<string, [number, number][]>;
}

/** `piece`: one click gives a whole piece of the mesh, such as a sword modelled with the character, to the bone alone. */
export type BrushMode = "add" | "remove" | "smooth" | "piece";

type Row = Map<number, number>;

function heat(share: number, out: THREE.Color): THREE.Color {
  // Blue, cyan, green, yellow, red.
  return out.setHSL((1 - Math.min(Math.max(share, 0), 1)) * 0.66, 0.9, 0.5);
}

/** The bone a weapon in the hand hangs from (stages/rig/weapon.py). */
export const HELD = /^weapon_[rl]$/;

export class WeightBrush {
  readonly group = new THREE.Group();
  bone = 0;
  mode: BrushMode = "add";
  /** Of the model's height. */
  radius = 0.05;
  strength = 0.3;
  mirror: boolean;
  /** Why the last click did nothing, for the user to read. */
  note = "";
  readonly canMirror: boolean;
  readonly bones: { index: number; label: string }[];

  private readonly rows: Row[];
  private readonly touched: Set<number>;
  /** Vertices of a weapon in the hand: they stay on their bone. */
  private readonly held: boolean[];
  /** For each vertex, the connected piece of the mesh it lies in; made at the first click that needs it. */
  private pieces: Int32Array | null = null;
  // For each stroke, each vertex it changed: its weights before, and whether it had been painted before.
  private readonly history: Map<number, { row: Row; was: boolean }>[] = [];
  private stroke: Map<number, { row: Row; was: boolean }> | null = null;
  private readonly places: THREE.Vector3[];
  private readonly height: number;
  private readonly middle: number;
  private readonly partner: number[];
  private readonly parents: number[];
  private readonly solid: THREE.Mesh;
  private readonly ring: THREE.LineLoop;
  private readonly ray = new THREE.Raycaster();
  private readonly material: THREE.Material | THREE.Material[];
  private readonly colours: THREE.BufferAttribute;
  private readonly hadColours: THREE.BufferAttribute | undefined;

  constructor(
    private readonly mesh: THREE.SkinnedMesh,
    private readonly mark: string,
    earlier: PaintedWeights | null,
    private readonly camera: THREE.PerspectiveCamera,
    private readonly canvas: HTMLCanvasElement,
    private readonly changed: () => void,
    ring: string,
  ) {
    const geometry = mesh.geometry;
    const { skinIndex, skinWeight, position } = geometry.attributes;
    const bones = mesh.skeleton.bones;
    this.rows = [];
    for (let v = 0; v < skinIndex.count; v++) {
      const row: Row = new Map();
      for (let c = 0; c < 4; c++) {
        const w = skinWeight.getComponent(v, c);
        if (w > 0) row.set(skinIndex.getComponent(v, c), (row.get(skinIndex.getComponent(v, c)) ?? 0) + w);
      }
      this.rows.push(row);
    }
    // What was painted before is in the model already; it is kept, so that the next Apply sends it again.
    this.touched = new Set(earlier?.skeleton === mark ? Object.keys(earlier.at).map(Number).filter((v) => v < this.rows.length) : []);
    // Where each vertex is at rest, in the world, as the model is drawn: the file may move or turn the mesh.
    mesh.updateMatrixWorld(true);
    mesh.skeleton.update(); // the bones' matrices are those of the last frame drawn, perhaps in a clip
    this.places = Array.from({ length: position.count }, (_, v) => mesh.getVertexPosition(v, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld));
    const box = new THREE.Box3().setFromPoints(this.places);
    this.height = box.max.y - box.min.y;
    this.middle = (box.min.x + box.max.x) / 2;
    this.parents = bones.map((b) => bones.indexOf(b.parent as THREE.Bone));

    const weapons = new Set(bones.flatMap((b, i) => (HELD.test(b.name) ? [i] : [])));
    this.held = this.rows.map((row) => [...row.keys()].some((b) => weapons.has(b)));
    const used = new Set<number>();
    this.rows.forEach((row) => row.forEach((_, b) => weapons.has(b) || used.add(b)));
    const person = bones.some((b) => /^(Hips|pelvis|J_Bip_C_Hips)$/.test(b.name));
    this.bones = bones.map((b, index) => ({ index, label: friendly(b.name, person) })).filter((b) => used.has(b.index));
    this.bone = this.bones[0]?.index ?? 0;
    const named = new Map(bones.map((b, i) => [b.name, i]));
    const other = (name: string) =>
      [[/^Left/, "Right"], [/^Right/, "Left"], [/_l$/, "_r"], [/_r$/, "_l"], [/_L_/, "_R_"], [/_R_/, "_L_"]]
        .map(([side, to]) => ((side as RegExp).test(name) ? name.replace(side as RegExp, to as string) : null))
        .find(Boolean) ?? null;
    this.partner = bones.map((b) => named.get(other(b.name) ?? "") ?? -1);
    this.canMirror = this.partner.some((p) => p >= 0);
    this.mirror = this.canMirror;

    // The model in colour, by the chosen bone's share.
    this.material = mesh.material;
    this.hadColours = geometry.attributes.color as THREE.BufferAttribute | undefined;
    this.colours = new THREE.BufferAttribute(new Float32Array(position.count * 3), 3);
    geometry.setAttribute("color", this.colours);
    mesh.material = new THREE.MeshLambertMaterial({ vertexColors: true });

    const shape = new THREE.BufferGeometry();
    shape.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.places.flatMap((p) => p.toArray())), 3));
    if (geometry.index) shape.setIndex(geometry.index);
    this.solid = new THREE.Mesh(shape, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
    const circle = new THREE.BufferGeometry().setFromPoints(
      Array.from({ length: 48 }, (_, i) => new THREE.Vector3(Math.cos((i / 48) * Math.PI * 2), Math.sin((i / 48) * Math.PI * 2), 0)),
    );
    this.ring = new THREE.LineLoop(circle, new THREE.LineBasicMaterial({ color: ring, depthTest: false, transparent: true, opacity: 0.9 }));
    this.ring.renderOrder = 12;
    this.ring.visible = false;
    this.group.add(this.ring);
    this.recolour();
  }

  get canUndo(): boolean {
    return this.history.length > 0;
  }

  get painted(): number {
    return this.touched.size;
  }

  choose(bone: number) {
    this.bone = bone;
    this.recolour();
    this.changed();
  }

  result(): PaintedWeights {
    const round = (x: number) => Math.round(x * 1e4) / 1e4;
    return {
      skeleton: this.mark,
      at: Object.fromEntries(
        [...this.touched].sort((a, b) => a - b).map((v) => [String(v), [...this.rows[v]].filter(([, w]) => w > 0).map(([b, w]) => [b, round(w)] as [number, number])]),
      ),
    };
  }

  undo() {
    const last = this.history.pop();
    if (!last) return;
    for (const [v, { row, was }] of last) {
      this.rows[v] = row;
      if (!was) this.touched.delete(v);
      this.write(v);
    }
    this.recolour();
    this.changed();
  }

  /** True when the pointer is on the model, so that the view must not turn while painting. */
  down(event: PointerEvent): boolean {
    if (event.button !== 0) return false;
    const hit = this.hit(event);
    if (!hit) return false;
    if (event.altKey) {
      // Alt-click picks the bone that moves this spot most.
      const v = this.nearestVertex(hit.point);
      const strongest = [...this.rows[v]].sort((a, b) => b[1] - a[1])[0];
      if (strongest) this.choose(strongest[0]);
      return true;
    }
    this.stroke = new Map();
    if (this.mode === "piece") this.givePiece(hit.face?.a ?? this.nearestVertex(hit.point));
    else this.paint(hit.point);
    return true;
  }

  /** The whole piece around vertex `start` to the chosen bone alone. A piece that is most of the model is refused. */
  private givePiece(start: number) {
    const pieces = (this.pieces ??= this.findPieces());
    const piece = pieces[start];
    const members = [];
    for (let v = 0; v < pieces.length; v++) if (pieces[v] === piece && !this.held[v]) members.push(v);
    if (members.length > 0.4 * pieces.length) {
      this.note = "This piece is most of the model: it is joined to the body, so paint it with Add at full strength instead";
      this.changed();
      return;
    }
    this.note = "";
    for (const v of members) {
      if (!this.stroke!.has(v)) this.stroke!.set(v, { row: new Map(this.rows[v]), was: this.touched.has(v) });
      this.rows[v] = new Map([[this.bone, 1]]);
      this.touched.add(v);
      this.write(v);
    }
    this.recolour();
    this.changed();
  }

  /** Vertices joined by faces, those in the same place counted as one (a seam in the UVs does not cut a piece). */
  private findPieces(): Int32Array {
    const count = this.places.length;
    const parent = new Int32Array(count).map((_, i) => i);
    const root = (v: number): number => {
      while (parent[v] !== v) v = parent[v] = parent[parent[v]];
      return v;
    };
    const join = (a: number, b: number) => {
      const ra = root(a);
      const rb = root(b);
      if (ra !== rb) parent[ra] = rb;
    };
    const step = this.height * 1e-5;
    const same = new Map<string, number>();
    this.places.forEach((p, v) => {
      const key = `${Math.round(p.x / step)},${Math.round(p.y / step)},${Math.round(p.z / step)}`;
      const first = same.get(key);
      if (first === undefined) same.set(key, v);
      else join(v, first);
    });
    const index = this.mesh.geometry.index;
    const corner = (i: number) => (index ? index.getX(i) : i);
    const corners = index ? index.count : count;
    for (let i = 0; i + 2 < corners; i += 3) {
      join(corner(i), corner(i + 1));
      join(corner(i), corner(i + 2));
    }
    return parent.map((_, v) => root(v));
  }

  move(event: PointerEvent): boolean {
    const hit = this.hit(event);
    this.ring.visible = !!hit;
    if (hit) {
      const r = this.radius * this.height;
      this.ring.position.copy(hit.point);
      this.ring.scale.setScalar(r);
      this.ring.quaternion.copy(this.camera.quaternion);
    }
    if (this.stroke && hit && this.mode !== "piece") this.paint(hit.point);
    else this.changed();
    return !!this.stroke;
  }

  up(): boolean {
    if (!this.stroke) return false;
    if (this.stroke.size) this.history.push(this.stroke);
    this.stroke = null;
    this.changed();
    return true;
  }

  dispose() {
    const geometry = this.mesh.geometry;
    (this.mesh.material as THREE.Material).dispose();
    this.mesh.material = this.material;
    if (this.hadColours) geometry.setAttribute("color", this.hadColours);
    else geometry.deleteAttribute("color");
    (this.solid.material as THREE.Material).dispose();
    this.solid.geometry.dispose();
    this.ring.geometry.dispose();
    (this.ring.material as THREE.Material).dispose();
  }

  private paint(point: THREE.Vector3) {
    this.dab(point, this.bone);
    const partner = this.partner[this.bone];
    if (this.mirror && partner >= 0) this.dab(new THREE.Vector3(2 * this.middle - point.x, point.y, point.z), partner);
    this.recolour();
    this.changed();
  }

  private dab(point: THREE.Vector3, bone: number) {
    const r = this.radius * this.height;
    const near: [number, number][] = [];
    this.places.forEach((p, v) => {
      const d = p.distanceTo(point);
      if (d < r && !this.held[v]) near.push([v, (1 - (d / r) ** 2) ** 2]);
    });
    if (!near.length) return;
    const mean = near.reduce((sum, [v]) => sum + (this.rows[v].get(bone) ?? 0), 0) / near.length;
    for (const [v, falloff] of near) {
      const amount = this.strength * falloff;
      const row = this.rows[v];
      const before = row.get(bone) ?? 0;
      const after =
        this.mode === "add" ? before + amount * (1 - before) : this.mode === "remove" ? before * (1 - amount) : before + amount * (mean - before);
      if (Math.abs(after - before) < 1e-4) continue;
      if (!this.stroke!.has(v)) this.stroke!.set(v, { row: new Map(row), was: this.touched.has(v) });
      this.rows[v] = this.share(row, bone, after);
      this.touched.add(v);
      this.write(v);
    }
  }

  /** The vertex's weights with this bone at `weight` and the others making room; what is taken from the only bone goes to the one above it. */
  private share(row: Row, bone: number, weight: number): Row {
    const out: Row = new Map();
    const others = [...row].filter(([b]) => b !== bone);
    const rest = others.reduce((sum, [, w]) => sum + w, 0);
    if (rest > 1e-6) for (const [b, w] of others) out.set(b, (w / rest) * (1 - weight));
    else if (weight < 1) out.set(this.parents[bone] >= 0 ? this.parents[bone] : bone, 1 - weight);
    out.set(bone, (out.get(bone) ?? 0) + weight);
    // A model in a game takes four bones to a vertex: the strongest.
    const kept = [...out].filter(([, w]) => w > 1e-4).sort((a, b) => b[1] - a[1]).slice(0, 4);
    const total = kept.reduce((sum, [, w]) => sum + w, 0);
    return new Map(kept.map(([b, w]) => [b, w / total]));
  }

  /** Into the model, so that it moves with the new weights at once. */
  private write(v: number) {
    const { skinIndex, skinWeight } = this.mesh.geometry.attributes;
    const row = [...this.rows[v]];
    for (let c = 0; c < 4; c++) {
      skinIndex.setComponent(v, c, row[c]?.[0] ?? 0);
      skinWeight.setComponent(v, c, row[c]?.[1] ?? 0);
    }
    skinIndex.needsUpdate = skinWeight.needsUpdate = true;
  }

  private recolour() {
    const colour = new THREE.Color();
    this.rows.forEach((row, v) => {
      heat(row.get(this.bone) ?? 0, colour);
      this.colours.setXYZ(v, colour.r, colour.g, colour.b);
    });
    this.colours.needsUpdate = true;
  }

  private nearestVertex(point: THREE.Vector3): number {
    let best = 0;
    this.places.forEach((p, v) => {
      if (p.distanceToSquared(point) < this.places[best].distanceToSquared(point)) best = v;
    });
    return best;
  }

  private hit(event: PointerEvent): THREE.Intersection | null {
    const size = this.canvas.getBoundingClientRect();
    const x = event.clientX - size.left;
    const y = event.clientY - size.top;
    this.ray.setFromCamera(new THREE.Vector2((x / size.width) * 2 - 1, 1 - (y / size.height) * 2), this.camera);
    return this.ray.intersectObject(this.solid, false)[0] ?? null;
  }
}
