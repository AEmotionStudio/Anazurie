// Picking parts by clicking on the finished model. The server finds out how far a part goes (stages/parts/pick.py); here
// are the clicks, the parts they make, and the colours over the model. The model itself is not changed: the Separate
// parts step cuts it.
import * as THREE from "three";

/** One click: its place in the model file, whether it adds to the part or takes away, and which of its answers is used. */
export interface Piece {
  at: [number, number, number];
  add: boolean;
  guess: number;
}
export interface PickedPart {
  name: string;
  pieces: Piece[];
}
/** What the server says to the pieces of a part: one bit for each triangle (base64), and how many answers the last click has (0: maybe more). */
export interface PickAnswer {
  faces?: string;
  count?: number;
  guesses?: number;
}
export type AskPick = (pieces: Piece[]) => Promise<PickAnswer>;

/** Steps of the golden angle keep neighbouring numbers apart in colour. */
export const partColour = (index: number) => new THREE.Color().setHSL((index * 0.618034) % 1, 0.62, [0.58, 0.44, 0.7][index % 3]);

/** The same, strong enough to tell over a coloured model. */
export const pickColour = (index: number) => new THREE.Color().setHSL((index * 0.618034 + 0.9) % 1, 0.95, 0.5);

interface Made {
  name: string;
  pieces: Piece[];
  bits: Uint8Array | null;
  count: number;
  guesses: number;
}
interface Drawn {
  parts: Made[];
  current: number;
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const CLICK = 5; // pixels the pointer may move and still have clicked
const MOST = 40;

function unpacked(text: string): Uint8Array {
  const raw = atob(text);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes;
}

export class PartPicker {
  readonly group = new THREE.Group();
  mode: "add" | "remove" = "add";
  /** Waiting for the server. */
  busy = false;
  /** Something to tell the user, or "". */
  note = "";
  changed = false;
  parts: Made[] = [{ name: "", pieces: [], bits: null, count: 0, guesses: 0 }];
  current = 0;

  #past: Drawn[] = [];
  // One mesh over the model, on the model's own vertices, with a group of triangles for each part.
  #cover = new THREE.BufferGeometry();
  #paints: THREE.MeshStandardMaterial[] = [];
  #ray = new THREE.Raycaster();
  #down: { x: number; y: number; id: number } | null = null;
  #closed = false;
  #triangles: number;

  constructor(
    private mesh: THREE.Mesh,
    private camera: THREE.Camera,
    private canvas: HTMLElement,
    private ask: AskPick,
    before: PickedPart[],
    private told: () => void,
  ) {
    const g = mesh.geometry;
    this.#triangles = (g.index ? g.index.count : g.attributes.position.count) / 3;
    mesh.updateWorldMatrix(true, false);
    this.group.applyMatrix4(mesh.matrixWorld);
    this.#cover.setAttribute("position", g.attributes.position);
    this.#cover.setAttribute("normal", g.attributes.normal);
    this.#cover.setIndex(new THREE.BufferAttribute(new Uint32Array(3 * this.#triangles), 1));
    this.#cover.setDrawRange(0, 0);
    const over = new THREE.Mesh(this.#cover, this.#paints);
    over.frustumCulled = false; // it would be measured by all vertices anyway
    this.group.add(over);
    if (before.length) this.parts = before.map((p) => ({ name: p.name, pieces: p.pieces, bits: null, count: 0, guesses: 0 }));
    this.current = this.parts.length - 1;
    this.#open();
  }

  // The first question starts the program that answers, and brings back the parts of the last time.
  async #open() {
    this.busy = true;
    this.told();
    try {
      await this.ask([]);
      const lost: string[] = [];
      for (const [i, part] of this.parts.entries()) {
        if (!part.pieces.length || this.#closed) continue;
        try {
          this.#take(part, await this.ask(part.pieces));
        } catch {
          lost.push(part.name || `part ${i + 1}`);
          Object.assign(part, { pieces: [], bits: null, count: 0 });
        }
      }
      if (lost.length) this.note = `The model has changed, and ${lost.join(", ")} could not be found on it again. Pick it once more.`;
    } catch (error) {
      this.note = message(error);
    }
    this.#done();
  }
  #take(part: Made, answer: PickAnswer) {
    part.bits = answer.faces ? unpacked(answer.faces) : null;
    part.count = answer.count ?? 0;
    part.guesses = answer.guesses ?? 0;
  }
  #done() {
    this.busy = false;
    if (this.#closed) return;
    this.#paint();
    this.told();
  }

  /** Colours over the model; where parts overlap, the later one has it, as in the step that cuts. */
  #paint() {
    const owner = new Uint8Array(this.#triangles);
    this.parts.forEach((part, k) => {
      if (!part.bits) return;
      for (let i = 0; i < this.#triangles; i++) if (part.bits[i >> 3] & (128 >> (i & 7))) owner[i] = k + 1;
    });
    const next = new Array<number>(this.parts.length + 1).fill(0);
    for (const k of owner) next[k] += 3;
    this.#cover.clearGroups();
    let start = 0;
    for (let k = 1; k < next.length; k++) {
      const count = next[k];
      if (count) this.#cover.addGroup(start, count, k - 1);
      next[k] = start;
      start += count;
    }
    this.#cover.setDrawRange(0, start);
    const index = this.mesh.geometry.index;
    const corners = this.#cover.index!;
    for (let i = 0; i < this.#triangles; i++) {
      if (!owner[i]) continue;
      for (let c = 3 * i; c < 3 * i + 3; c++) corners.setX(next[owner[i]]++, index ? index.getX(c) : c);
    }
    corners.needsUpdate = true;
    while (this.#paints.length < this.parts.length) {
      this.#paints.push(new THREE.MeshStandardMaterial({
        color: pickColour(this.#paints.length), roughness: 0.9, metalness: 0, envMapIntensity: 0.6, transparent: true,
        polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1, depthWrite: false,
      }));
    }
    this.#paints.forEach((paint, k) => (paint.opacity = k === this.current ? 0.85 : 0.65));
  }

  // ---- The pointer: a press that does not move is a click; anything else turns the view ----------------------------

  down(event: PointerEvent) {
    this.#down = event.button === 0 && event.isPrimary ? { x: event.clientX, y: event.clientY, id: event.pointerId } : null;
  }
  up(event: PointerEvent) {
    const from = this.#down;
    this.#down = null;
    if (!from || from.id !== event.pointerId || Math.hypot(event.clientX - from.x, event.clientY - from.y) > CLICK) return;
    const box = this.canvas.getBoundingClientRect();
    this.#ray.setFromCamera(new THREE.Vector2(((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2), this.camera);
    const hit = this.#ray.intersectObject(this.mesh, false)[0];
    if (hit) this.click(this.mesh.worldToLocal(hit.point.clone()).toArray() as [number, number, number], event.altKey ? "remove" : this.mode);
  }

  // ---- What the user does ------------------------------------------------------------------------------------------

  click(at: [number, number, number], mode = this.mode) {
    const part = this.parts[this.current];
    if (mode === "remove" && !part.pieces.length) {
      this.note = "There is nothing to take away from yet. Click the part itself first.";
      this.told();
      return;
    }
    this.#change([...part.pieces, { at: at.map((x) => Math.round(x * 1e5) / 1e5) as [number, number, number], add: mode === "add", guess: 0 }]);
  }
  /** The next answer to the last click. */
  otherGuess() {
    const pieces = this.parts[this.current].pieces;
    const last = pieces.at(-1);
    if (last) this.#change([...pieces.slice(0, -1), { ...last, guess: last.guess + 1 }], true);
  }
  async #change(pieces: Piece[], again = false) {
    if (this.busy) return;
    const part = this.parts[this.current];
    this.busy = true;
    this.note = "";
    this.told();
    try {
      const answer = await this.ask(pieces);
      if (this.#closed) return;
      const last = pieces.at(-1)!;
      // After the last answer comes the first again.
      const round = answer.guesses ? last.guess % answer.guesses : last.guess;
      const same = again && round === part.pieces.at(-1)!.guess;
      if (same) this.note = "There is no other guess for this click. Undo it and click elsewhere on the part, or add and take away pieces.";
      else {
        if (again && round === 0) this.note = "That was the last guess; this is the first one again.";
        this.#remember();
        part.pieces = [...pieces.slice(0, -1), { ...last, guess: round }];
        this.#take(part, answer);
        if (!part.count) this.note = "Nothing is left of this part. Undo, or click the part again.";
      }
    } catch (error) {
      this.note = message(error);
    }
    this.#done();
  }

  #remember() {
    this.#past.push({ parts: this.parts.map((p) => ({ ...p })), current: this.current });
    if (this.#past.length > 100) this.#past.shift();
    this.changed = true;
  }
  get canUndo() {
    return !this.busy && this.#past.length > 0;
  }
  undo() {
    if (!this.canUndo) return;
    const { parts, current } = this.#past.pop()!;
    // Names are typed, not clicked: they stay.
    this.parts = parts.map((p, i) => ({ ...p, name: this.parts[i]?.name || p.name }));
    this.current = current;
    this.note = "";
    this.#done();
  }

  get canAddPart() {
    return !this.busy && this.parts[this.current].count > 0 && this.parts.length < MOST;
  }
  addPart() {
    if (!this.canAddPart) return;
    this.#remember();
    const empty = this.parts.findIndex((p) => !p.pieces.length);
    if (empty >= 0) this.current = empty;
    else this.current = this.parts.push({ name: "", pieces: [], bits: null, count: 0, guesses: 0 }) - 1;
    this.mode = "add";
    this.note = "";
    this.#done();
  }
  choose(index: number) {
    if (this.busy || index === this.current) return;
    this.current = index;
    this.note = "";
    this.#done();
  }
  rename(index: number, name: string) {
    this.parts[index].name = name;
    this.changed = true;
    this.told();
  }
  removePart(index: number) {
    if (this.busy) return;
    this.#remember();
    this.parts = this.parts.filter((_, i) => i !== index);
    if (!this.parts.length) this.parts = [{ name: "", pieces: [], bits: null, count: 0, guesses: 0 }];
    this.current = Math.min(this.current > index ? this.current - 1 : this.current, this.parts.length - 1);
    this.note = "";
    this.#done();
  }

  result(): PickedPart[] {
    return this.parts.filter((p) => p.pieces.length && p.count).map((p) => ({ name: p.name.trim(), pieces: p.pieces }));
  }

  dispose() {
    this.#closed = true;
    this.#cover.dispose();
    for (const paint of this.#paints) paint.dispose();
  }
}
