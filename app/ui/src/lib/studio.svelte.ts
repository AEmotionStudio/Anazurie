// The state of the whole page: jobs, the files and settings of the next job, what is on
// screen, and every call to the server. App makes one with createStudio(); its parts read it with useStudio().
import { getContext, setContext } from "svelte";
import {
  createJob,
  fileUrl,
  getDisk,
  getDownload,
  getJobs,
  getModels,
  getPresets,
  getStages,
  listen,
  pickPart,
  rerunJob,
  slimAll,
  stopPicking,
  VIEWS,
  type Disk,
  type Download,
  type Grip,
  type Job,
  type Manifest,
  type ModelList,
  type Params,
  type Preset,
  type ViewKey,
} from "./api";
import type { PlacedJoints } from "./boneEditor";
import { kindOf, refusal, type FileKind } from "./files";
import { JobActions, positionOf } from "./jobActions.svelte";
import type { MeshProblem } from "./MeshPreview.svelte";
import { defaultResult, finishedModel, groupResults, resultsOf, type Result } from "./results";
import { SettingsForm } from "./settings.svelte";
import { stepName } from "./steps";
import type { Light, Mode } from "./viewing";
import type Viewer from "./Viewer.svelte";
import type { AskPick, PickedPart } from "./partPicker";
import type { PaintedWeights } from "./weightBrush";

/** A place for a file: the photos, a picture of the same view that shows the relief, the user's own mesh, and the other sides. */
export type SlotKey = "photos" | "clay" | "mesh" | ViewKey;
/** Every slot but the photos: these go with one photo only. */
export type ExtraKey = Exclude<SlotKey, "photos">;
export const EXTRAS: { key: ExtraKey; label: string; kind: FileKind }[] = [
  { key: "mesh", label: "Your own mesh", kind: "mesh" },
  { key: "clay", label: "Clay render or normal map", kind: "picture" },
  ...VIEWS.map((v) => ({ key: v.key, label: v.label, kind: "picture" as const })),
];
const kindFor = (slot: SlotKey): FileKind => (slot === "mesh" ? "mesh" : "picture");

export interface Extra {
  key: ExtraKey;
  label: string;
  file: File;
}
export interface DownloadLink {
  key: string;
  label: string;
  url: string;
  stage: string;
  /** The step's name and the file's. */
  title: string;
  name: string;
}

const WORKING = ["queued", "running", "review"];
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
const names = (text: unknown) =>
  String(text ?? "")
    .split(";")
    .map((s) => s.trim())
    .filter(Boolean);
const listed = (parts: string[]) => (parts.length < 2 ? parts.join("") : `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`);

export class Studio {
  // ---- What the server has -------------------------------------------------------------------------------------

  stages = $state<Manifest[]>([]);
  jobs = $state<Job[]>([]);
  /** The list of jobs has come once: before that, no jobs does not mean that there are none. */
  loaded = $state(false);
  presets = $state.raw<Preset[]>([]);
  disk = $state<Disk | null>(null);
  /** The models that can be used, and whether the window to choose them is open. */
  modelList = $state.raw<ModelList | null>(null);
  choosing = $state(false);
  download = $state.raw<Download | null>(null);
  /** Why there is no news from the server, or "". */
  lost = $state("");
  /** What went wrong last, for one line somewhere on the page. */
  problem = $state("");
  /** Milliseconds, once a second. */
  now = $state(Date.now());

  // ---- The next job: files ------------------------------------------------------------------------------------

  /** A job starts from photos, or from a description drawn into a picture first. */
  source = $state<"photos" | "text">("photos");
  prompt = $state("");
  photos = $state.raw<File[]>([]);
  #extras = $state.raw<Partial<Record<ExtraKey, File>>>({});
  // The photo each extra was chosen for; "open": there was none yet, so it goes with the first; "ask": the user has to say.
  #chosenFor = $state.raw<Partial<Record<ExtraKey, File | "open" | "ask">>>({});
  // How things stood before each file came in, for one that turns out to be unreadable.
  #before = new WeakMap<File, { photos: File[]; extras: Partial<Record<ExtraKey, File>>; owners: Partial<Record<ExtraKey, File | "open" | "ask">>; old?: File }>();
  /** Why a slot did not take the last file it was given. */
  slotErrors = $state<Partial<Record<SlotKey, string>>>({});
  /** Where the last files went, when that is not where they were dropped. For an aria-live line. */
  notice = $state("");
  /** Width and height of the single photo, once its preview has loaded. */
  photoSize = $state("");
  /** What the preview of the user's mesh found out; MeshPreview reports it. */
  meshTriangles = $state<number | null>(null);
  meshProblem = $state.raw<{ kind: MeshProblem; text: string } | null>(null);
  /** Stop where a step asks for a check. */
  review = $state(false);
  sending = $state(false);
  /** The jobs made by the last start. */
  started = $state.raw<string[]>([]);

  /** The only photo, when there is just one. */
  readonly photo = $derived.by(() => (this.photos.length === 1 ? this.photos[0] : null));
  get clay(): File | null {
    return this.#extras.clay ?? null;
  }
  get mesh(): File | null {
    return this.#extras.mesh ?? null;
  }
  view(key: ViewKey): File | null {
    return this.#extras[key] ?? null;
  }
  /** What is in a slot. */
  files(slot: SlotKey): File[] {
    if (slot === "photos") return this.photos;
    const file = this.#extras[slot];
    return file ? [file] : [];
  }
  /** Every extra that was chosen, sent or not. */
  readonly extras = $derived.by((): Extra[] => EXTRAS.flatMap(({ key, label }) => (this.#extras[key] ? [{ key, label, file: this.#extras[key] }] : [])));
  /** Extras chosen for another photo than the one there now. They are kept, but not sent until confirm(). */
  readonly unconfirmed = $derived.by((): Extra[] => {
    const photo = this.photo;
    if (!photo) return [];
    return this.extras.filter((e) => {
      const owner = this.#chosenFor[e.key];
      // By the file itself: another photo can have the same name, size and date.
      return owner === "ask" || (owner instanceof File && owner !== photo);
    });
  });
  needsConfirming(slot: ExtraKey): boolean {
    return this.unconfirmed.some((e) => e.key === slot);
  }
  /** The extras that will be sent: with exactly one photo, and only those that belong to it. */
  readonly sent = $derived.by((): Extra[] => (this.source === "photos" && this.photo ? this.extras.filter((e) => !this.unconfirmed.includes(e)) : []));
  /** The user's own mesh sets the shape, so no rough-shape model runs. */
  readonly ownShape = $derived.by(() => this.sent.some((e) => e.key === "mesh"));
  /** The mesh that would be sent has nothing to build from, so no job can start. A file that only this browser failed to read or show can be sent. */
  readonly meshUseless = $derived.by(() => this.ownShape && ["points", "empty", "compressed"].includes(this.meshProblem?.kind ?? ""));
  /** What to know about the mesh that will be sent although its preview failed, or "". */
  readonly meshWarning = $derived.by(() => (this.ownShape && this.meshProblem && !this.meshUseless ? `${this.mesh!.name}: ${this.meshProblem.text}` : ""));

  #remember(file: File, old?: File) {
    this.#before.set(file, { photos: this.photos, extras: this.#extras, owners: this.#chosenFor, old });
  }
  #setPhotos(next: File[]) {
    const old = this.photos;
    const owners = { ...this.#chosenFor };
    for (const key of Object.keys(owners) as ExtraKey[]) {
      if (owners[key] === "open" && next.length) owners[key] = next.length === 1 ? next[0] : "ask";
      // Of several photos one is left: nobody said that the extras belong to that one.
      else if (old.length > 1 && next.length === 1) owners[key] = "ask";
    }
    this.#chosenFor = owners;
    this.photos = next;
    if (next.length !== 1 || next[0] !== old[0]) this.photoSize = "";
  }
  #setExtra(key: ExtraKey, file: File | null) {
    const { [key]: _, ...extras } = this.#extras;
    const { [key]: __, ...owners } = this.#chosenFor;
    this.#extras = file ? { ...extras, [key]: file } : extras;
    this.#chosenFor = file ? { ...owners, [key]: this.photo ?? (this.photos.length ? "ask" : "open") } : owners;
    if (key === "mesh") {
      this.meshTriangles = null;
      this.meshProblem = null;
    }
  }

  /** Put files into a slot: photos are added to those there, any other slot has room for one. Files of another kind are explained. */
  add(slot: SlotKey, files: Iterable<File>) {
    const all = [...files];
    if (!all.length) return;
    const why = all.map((f) => refusal(f, kindFor(slot))).filter(Boolean);
    const good = all.filter((f) => !refusal(f, kindFor(slot)));
    if (slot === "photos") {
      for (const file of good) this.#remember(file);
      if (good.length) this.#setPhotos([...this.photos, ...good]);
    } else if (good.length) {
      this.#remember(good[0], this.#extras[slot]);
      this.#setExtra(slot, good[0]);
      if (good.length > 1) why.push(`Only ${good[0].name} is used: there is room for one file here.`);
    }
    this.slotErrors[slot] = why.join(" ");
    this.problem = "";
    this.notice = "";
  }
  /** Another file in place of the one there; `old`: which photo, when there are several. */
  replace(slot: SlotKey, file: File, old?: File) {
    if (slot !== "photos") return this.add(slot, [file]);
    const why = refusal(file, "picture");
    this.slotErrors.photos = why;
    this.notice = "";
    if (why) return;
    const at = old ? this.photos.indexOf(old) : 0;
    this.#remember(file, this.photos[at]);
    this.#setPhotos(this.photos.length ? this.photos.map((p, i) => (i === at ? file : p)) : [file]);
  }
  /** `file`: which photo, when there are several; without it all of them. */
  remove(slot: SlotKey, file?: File) {
    if (slot === "photos") this.#setPhotos(file ? this.photos.filter((p) => p !== file) : []);
    else this.#setExtra(slot, null);
    this.slotErrors[slot] = "";
    this.notice = "";
  }
  /** A chosen picture is none, whatever its name says: it is taken out again, what it replaced comes back, and the reason is given. */
  unreadable(slot: SlotKey, file: File) {
    if (!this.files(slot).includes(file)) return;
    const said = this.slotErrors[slot];
    const before = this.#before.get(file);
    if (slot === "photos") {
      const next = this.photos.flatMap((p) => (p !== file ? [p] : before?.old ? [before.old] : []));
      this.#setPhotos(next);
      // The photos are those from before it: so is what each extra belongs to.
      if (before && next.length === before.photos.length && next.every((p, i) => p === before.photos[i])) {
        const owners = { ...this.#chosenFor };
        for (const key of Object.keys(owners) as ExtraKey[]) if (this.#extras[key] === before.extras[key]) owners[key] = before.owners[key];
        this.#chosenFor = owners;
      }
    } else {
      this.#setExtra(slot, before?.old ?? null);
      if (before?.old) this.#chosenFor = { ...this.#chosenFor, [slot]: before.owners[slot] };
    }
    this.notice = "";
    this.slotErrors[slot] = `${said ? `${said} ` : ""}${file.name} cannot be read as a picture. Use a PNG, JPEG or WebP picture.`;
  }
  /** The extras do belong to the photo there now: one of them, or all that ask. */
  confirm(slot?: ExtraKey) {
    const photo = this.photo;
    if (!photo) return;
    const owners = { ...this.#chosenFor };
    for (const e of this.unconfirmed) if (!slot || e.key === slot) owners[e.key] = photo;
    this.#chosenFor = owners;
  }
  discard(slot?: ExtraKey) {
    for (const e of this.unconfirmed) if (!slot || e.key === slot) this.#setExtra(e.key, null);
  }

  /**
   * Files dropped or chosen anywhere. Each goes to `slot` when it is of the right kind, else to the slot for its kind,
   * which `notice` then says; what cannot be used is explained in the slot it was dropped on.
   */
  intake(files: Iterable<File>, slot?: SlotKey) {
    const all = [...files];
    if (!all.length) return;
    const here: File[] = [];
    const photos: File[] = [];
    const meshes: File[] = [];
    const wrong: File[] = [];
    for (const file of all) {
      const kind = kindOf(file);
      if (!kind) wrong.push(file);
      else if (slot && kind === kindFor(slot)) here.push(file);
      else if (kind === "mesh") meshes.push(file);
      // A picture dropped on the mesh is the photo when there is none yet; a second photo would make a second job.
      else if (slot === "mesh" && this.photos.length) wrong.push(file);
      else photos.push(file);
    }
    this.slotErrors = {};
    this.notice = "";
    this.problem = "";
    const said: string[] = [];
    if (here.length && slot) this.add(slot, here);
    if (photos.length) this.add("photos", photos);
    if (meshes.length) this.add("mesh", meshes);
    if (slot && photos.length && !this.slotErrors.photos) said.push(`${listed(photos.map((f) => f.name))} ${photos.length > 1 ? "were added as photos" : "was added as a photo"}.`);
    if (slot && meshes.length && !this.slotErrors.mesh) said.push(`${meshes[0].name} was added as your own mesh.`);
    this.notice = said.join(" ");
    if (wrong.length) {
      const place = slot ?? "photos";
      const why = slot
        ? wrong.map((f) => refusal(f, kindFor(slot)))
        : [`${listed(wrong.map((f) => f.name))} cannot be used. Use a PNG, JPEG or WebP picture, or a GLB, OBJ or PLY file.`];
      this.slotErrors[place] = [this.slotErrors[place], ...why].filter(Boolean).join(" ");
    }
    // A description takes no files: show them.
    if (here.length || photos.length || meshes.length) this.source = "photos";
  }

  // ---- The next job: settings ---------------------------------------------------------------------------------

  readonly canDescribe = $derived.by(() => this.stages.some((m) => m.name === "concept"));
  /** The picture stage's switch and description are set by the server from the job; its other settings only matter for a description. */
  readonly settingStages = $derived.by(() =>
    this.source === "text"
      ? this.stages.map((m) => (m.name === "concept" ? { ...m, settings: m.settings.filter((s) => s.key !== "enabled" && s.key !== "prompt") } : m))
      : this.stages.filter((m) => m.name !== "concept"),
  );
  /** The settings of the next job. */
  readonly form = new SettingsForm(
    () => this.settingStages,
    () => this.ownShape,
  );
  /** The first place the job will stop at with the settings as they are: a step that is off never asks. */
  readonly pauseLabel = $derived.by(
    () => this.settingStages.find((m) => m.pause && this.form.runs(m) && !(m.name === "pose" && this.ownShape))?.pause?.label ?? null,
  );

  presetName = $state("");
  // The preset before the last one, and the settings it had, by which undoPreset knows that nothing else came after.
  #presetBefore: { name: string; values: Params | null } = { name: "", values: null };
  readonly preset = $derived.by(() => this.presets.find((p) => p.name === this.presetName) ?? null);
  /** The settings are no longer those of the preset. */
  readonly presetChanged = $derived.by(() => {
    const wanted = this.preset?.settings ?? {};
    const keys = [...new Set([...Object.keys(wanted), ...Object.keys(this.form.values)])];
    return keys.some((stage) => {
      const [a, b] = [wanted[stage] ?? {}, this.form.values[stage] ?? {}];
      return Object.keys({ ...a, ...b }).some((key) => a[key] !== b[key]);
    });
  });
  /** A preset replaces whatever was changed by hand; it can be adjusted afterwards. "" is Standard. */
  choosePreset(name: string) {
    const old = this.presetName;
    this.presetName = name;
    this.form.replace(this.preset?.settings ?? {});
    this.#presetBefore = { name: old, values: this.form.before };
  }
  /** Undo the last big change, whether a preset or a switch that took others along; form.before says whether there is one. */
  undoPreset() {
    if (this.form.before && this.form.before === this.#presetBefore.values) this.presetName = this.#presetBefore.name;
    this.form.undo();
  }

  // ---- The next job: start ------------------------------------------------------------------------------------

  readonly ready = $derived.by(() => (this.source === "text" ? this.prompt.trim().length > 0 : this.photos.length > 0));
  readonly canStart = $derived.by(() => this.ready && !this.sending && !this.form.cannot && !this.meshUseless);
  /** Why the job cannot start, or "". */
  readonly blocked = $derived.by(() => {
    if (!this.ready) return this.source === "text" ? "Describe the object first." : this.mesh ? `Add the photo that goes with ${this.mesh.name}.` : "Add a photo first.";
    if (this.meshUseless) return `${this.mesh!.name} cannot be used. ${this.meshProblem!.text}`;
    return this.form.cannot ? `${this.form.cannot} cannot run yet.` : "";
  });
  readonly startLabel = $derived.by(() => (this.sending ? "Sending…" : this.source === "photos" && this.photos.length > 1 ? `Make ${this.photos.length} models` : "Make model"));
  /** What will be made, in one line. */
  readonly summary = $derived.by(() => {
    if (!this.ready) return this.blocked;
    if (this.source === "text") return "One model from your description.";
    const left = this.photo ? this.unconfirmed : this.extras;
    const unused = listed(left.map((e) => e.file.name));
    if (!this.photo) return `${this.photos.length} models, one from each photo.${unused ? ` Not used: ${unused}, which would need a single photo.` : ""}`;
    const has = (key: ExtraKey) => this.sent.find((e) => e.key === key)?.file.name;
    const sides = this.sent.filter((e) => e.key.startsWith("view_")).length;
    const parts = [
      `One model from ${this.photo.name}`,
      has("mesh") ? `shaped by ${has("mesh")}` : "",
      has("clay") ? `with the detail of ${has("clay")}` : "",
      sides ? `with ${sides} other ${sides > 1 ? "sides" : "side"}` : "",
    ];
    return `${parts.filter(Boolean).join(", ")}.${unused ? ` Not used until you confirm: ${unused}.` : ""}`;
  });

  /** Make the jobs, one for each photo, and select the first unless `unsavedEdit`. Resolves to their ids; what was not sent stays, with the reason in `problem`. */
  async start(): Promise<string[]> {
    if (!this.canStart) return [];
    this.sending = true;
    this.problem = "";
    this.notice = "";
    const made: string[] = [];
    const params = this.form.values;
    const review = this.review;
    const add = (job: Job) => {
      this.upsert(job);
      made.push(job.id);
      // Show the first new job straight away, but never close a tool of the 3D view with changes that were not applied.
      if (made.length === 1 && !this.unsavedEdit) this.select(job.id);
    };
    try {
      if (this.source === "text") {
        // The server names the job after the description.
        add(await createJob({ prompt: this.prompt.trim(), name: "", params, review }));
        this.prompt = "";
      } else {
        const batch = this.photos;
        const sent = new Map(this.sent.map((e) => [e.key, e.file]));
        const views = Object.fromEntries(VIEWS.flatMap((v) => (sent.has(v.key) ? [[v.key, sent.get(v.key)!]] : [])));
        const waiting = batch.length === 1 ? this.unconfirmed.map((e) => e.key) : [];
        const had = this.extras;
        for (const image of batch) {
          add(
            await createJob({
              image,
              name: image.name.replace(/\.[^.]+$/, "").slice(0, 80) || "Untitled",
              params,
              review,
              clay: sent.get("clay") ?? null,
              coarse: sent.get("mesh") ?? null,
              views,
            }),
          );
          this.#setPhotos(this.photos.filter((p) => p !== image));
        }
        // An extra the user was still asked about was not sent: it stays, and so does one chosen while the photos went up.
        for (const e of had) if (!waiting.includes(e.key) && this.#extras[e.key] === e.file) this.#setExtra(e.key, null);
      }
    } catch (error) {
      this.problem = message(error);
    } finally {
      this.sending = false;
      this.started = made;
    }
    return made;
  }

  // ---- Jobs ---------------------------------------------------------------------------------------------------

  selectedId = $state<string | null>(null);
  readonly selected = $derived.by(() => this.jobs.find((j) => j.id === this.selectedId) ?? null);
  /** Running now. */
  readonly working = $derived.by(() => this.jobs.filter((j) => j.status === "running"));
  /** Waiting for their turn, first added first. The server may take one that goes on after a check earlier. */
  readonly waiting = $derived.by(() => this.jobs.filter((j) => j.status === "queued").sort((a, b) => a.created - b.created));
  readonly needsYou = $derived.by(() => this.jobs.filter((j) => j.status === "review"));
  /** Everything else, newest first: done, failed, cancelled. */
  readonly finished = $derived.by(() => this.jobs.filter((j) => !WORKING.includes(j.status)));

  select(id: string) {
    this.selectedId = id;
    this.pick = null;
  }
  upsert(job: Job) {
    const index = this.jobs.findIndex((j) => j.id === job.id);
    if (index < 0) this.jobs = [job, ...this.jobs];
    else this.jobs[index] = job;
  }

  // One for each job for as long as it exists, so that settings changed but not run yet survive another choice.
  #actions = new Map<string, { actions: JobActions; stop: () => void }>();
  actionsFor(id: string): JobActions {
    const known = this.#actions.get(id);
    if (known) return known.actions;
    let actions!: JobActions;
    let last = this.jobs.find((j) => j.id === id)!;
    // Its own root: made by the component that asks first, its derived values would end with that component.
    const stop = $effect.root(() => {
      actions = new JobActions(
        () => (last = this.jobs.find((j) => j.id === id) ?? last),
        () => this.stages,
        () => this.refreshDisk(),
      );
    });
    this.#actions.set(id, { actions, stop });
    return actions;
  }
  #forget(id: string) {
    this.jobs = this.jobs.filter((j) => j.id !== id);
    this.#actions.get(id)?.stop();
    this.#actions.delete(id);
  }

  // ---- What is on screen --------------------------------------------------------------------------------------

  /** The result the user picked; null: the best one, also when a better one arrives. */
  pick = $state<string | null>(null);
  mode = $state<Mode>("textured");
  light = $state<Light>("soft");
  /** The 3D view on the page, if there is one; set by JobViewer. */
  viewer = $state<ReturnType<typeof Viewer> | null>(null);

  readonly results = $derived.by(() => resultsOf(this.selected));
  readonly resultGroups = $derived.by(() => groupResults(this.results));
  readonly shown = $derived.by((): Result | null => this.results.find((r) => r.key === this.pick) ?? defaultResult(this.results));
  readonly shownUrl = $derived.by(() => (this.selected && this.shown ? fileUrl(this.selected.id, this.shown.file) : null));
  readonly showsParts = $derived.by(() => this.shown?.stage === "parts");
  readonly modes = $derived.by((): Mode[] => [...(this.showsParts ? (["parts"] as const) : []), "textured", "clay", "normals", "wireframe"]);
  readonly shownMode = $derived.by((): Mode => (this.mode === "parts" && !this.showsParts ? "textured" : this.mode));
  choose(key: string) {
    if (key.startsWith("parts.") && !this.showsParts) this.mode = "parts"; // the pieces look like one model otherwise
    this.pick = key;
  }
  /** Bones, weights or the weapon were changed in the 3D view and not applied: ask before anything that closes it. */
  readonly unsavedEdit = $derived.by(() => this.viewer?.live.unsaved ?? false);

  savePicture() {
    this.viewer?.snapshot(this.selected?.name ?? "model");
  }
  async saveTurntable() {
    if (this.viewer && !(await this.viewer.turntable(this.selected?.name ?? "model"))) this.problem = "This browser cannot record video from the viewer.";
  }

  /** While a job waits at its rough shapes, the one on screen is the one "continue" will use. */
  readonly shapeChoice = $derived.by(() => {
    if (this.selected?.stages.geometry?.status !== "review") return null;
    if (!this.selected.stages.geometry.outputs.coarse_mesh_2) return null;
    const match = /^geometry\.coarse_mesh(?:_(\d))?$/.exec(this.shown?.key ?? "");
    const number = match ? Number(match[1] ?? 1) : 1;
    return { params: { geometry: { pick: number } } as Params, label: `shape ${number}`, number };
  });

  // ---- Files of the selected job --------------------------------------------------------------------------------

  /** Every file it made, the most finished first. */
  readonly downloads = $derived.by((): DownloadLink[] => {
    const job = this.selected;
    if (!job) return [];
    return [...this.stages].reverse().flatMap((m) => {
      const state = job.stages[m.name];
      if (state?.status !== "done" && state?.status !== "review") return [];
      return Object.entries(state.outputs)
        .filter(([key]) => key !== "raw_mesh" && key !== "flat")
        .map(([key, file]) => {
          const name = file.split("/").pop()!;
          return { key: `${m.name}.${key}`, label: `${stepName(m)}: ${name}`, url: fileUrl(job.id, file, true), stage: m.name, title: stepName(m), name };
        });
    });
  });
  /** The most finished model, for one download button: "Download the animated model". */
  readonly best = $derived.by(() => {
    const found = finishedModel(this.selected);
    return found && { ...found, label: `Download the ${found.name}`, url: fileUrl(this.selected!.id, found.file, true) };
  });

  exportFormats = $state<Record<string, boolean>>({ obj: false, fbx: false, glb: false, godot: false, unity: false, unreal: false, stl: false, "3mf": false, parts_stl: false });
  exportModel = $state("auto");
  exportHeight = $state(1.7);
  exportLods = $state(0);
  exportCollision = $state("none");
  readonly #idle = $derived.by(() => !!this.selected && !WORKING.includes(this.selected.status));
  readonly hasParts = $derived.by(() => !!this.selected?.stages.parts?.outputs.mesh);
  readonly canExport = $derived.by(
    () => this.#idle && !!(this.selected!.stages.bake?.outputs.mesh ?? this.selected!.stages.texture?.outputs.mesh) && this.stages.some((m) => m.name === "export"),
  );
  /** The formats ticked that this job can be written in. */
  readonly exporting = $derived.by(() => Object.keys(this.exportFormats).filter((f) => this.exportFormats[f] && (f !== "parts_stl" || this.hasParts)));
  runExport() {
    if (!this.selected || !this.exporting.length) return;
    // The other export settings of the job, such as the print size, stay as they are.
    return this.#rerun("export", {
      ...(this.selected.params.export ?? {}),
      formats: this.exporting.join(","),
      model: this.exportModel,
      height_m: Math.min(100, Math.max(0.01, Number(this.exportHeight) || 1.7)),
      lods: Number(this.exportLods),
      collision: this.exportCollision,
    });
  }

  // ---- Skeleton, weapon and clips of the selected job ------------------------------------------------------------

  async #rerun(stage: string, params: Record<string, unknown>): Promise<boolean> {
    if (!this.selected) return false;
    this.problem = "";
    try {
      this.upsert(await rerunJob(this.selected.id, stage, { [stage]: params }));
      return true;
    } catch (error) {
      this.problem = message(error);
      return false;
    }
  }
  /** A step's settings in the selected job without its files: file wiring stays on the server. */
  #plain(stage: string): Record<string, unknown> {
    const files = this.stages.find((m) => m.name === stage)?.settings.filter((s) => s.type === "path").map((s) => s.key) ?? [];
    return Object.fromEntries(Object.entries(this.selected?.params[stage] ?? {}).filter(([key]) => !files.includes(key)));
  }
  #written<T>(key: string): T | null {
    try {
      const given = this.selected?.params.rig?.[key];
      return typeof given === "string" && given ? JSON.parse(given) : null;
    } catch {
      return null;
    }
  }

  /** The joints the user placed in this job before, and the weights painted. */
  readonly joints = $derived.by(() => this.#written<PlacedJoints>("joints"));
  readonly painted = $derived.by(() => this.#written<PaintedWeights>("painted"));
  readonly canPlace = $derived.by(() => this.#idle && !!this.shown && ["animate.mesh", "rig.mesh", "rig.draft"].includes(this.shown.key) && !this.shown.before);
  /** Run the Rig step again with these changes. */
  rig(changes: Record<string, unknown>) {
    return this.#rerun("rig", { ...this.#plain("rig"), ...changes });
  }

  /** The weapon in the hand: where the Rig step put it, as its result says. */
  grip = $state.raw<Grip | null>(null);
  /** Only a two-legged character's skeleton has hands to hold with. */
  hasHands = $state(false);
  readonly #hasRig = $derived.by(() => !!this.selected?.stages.rig?.outputs.mesh);
  readonly canArm = $derived.by(() => this.#idle && this.#hasRig && this.hasHands);

  readonly canAnimate = $derived.by(() => this.#idle && this.#hasRig && this.stages.some((m) => m.name === "animate"));
  /** The ready-made clips of the job, those of the user's own, and whether clips written in words are made as well. */
  readonly readyClips = $derived.by(() => names(this.selected?.params.animate?.library));
  readonly ownClips = $derived.by(() => names(this.selected?.params.animate?.own));
  readonly wordsToo = $derived.by(() => this.selected?.params.animate?.model !== "library");
  /** Run the Animate step again with other clips. */
  async animateWith(ready: string[], words: boolean, mine: string[]) {
    const id = this.selectedId;
    const kept = this.#plain("animate");
    const model = words ? (kept.model === "library" ? "auto" : (kept.model ?? "auto")) : "library";
    if (await this.#rerun("animate", { ...kept, enabled: true, library: ready.join("; "), own: mine.join("; "), model })) {
      this.pick = "animate.mesh";
      if (id) this.actionsFor(id).clips = null;
    }
  }

  // ---- Parts of the selected job ----------------------------------------------------------------------------------

  /** The finished model that the Separate parts step cuts, if there is one. */
  readonly #toCut = $derived.by(() => ["bake.mesh", "texture.mesh"].find((k) => this.results.some((r) => r.key === k && !r.before)) ?? null);
  /** Parts can be picked on this job's finished model, whether or not it is on screen. */
  readonly pickable = $derived.by(() => (this.#idle && this.stages.some((m) => m.name === "parts") ? this.#toCut : null));
  readonly canPick = $derived.by(() => !!this.pickable && this.shown?.key === this.pickable);
  /** The parts picked in this job before. */
  readonly pickedParts = $derived.by((): PickedPart[] => {
    try {
      const given = JSON.parse(String(this.selected?.params.parts?.picked || "[]"));
      return Array.isArray(given) ? given.filter((p) => Array.isArray(p?.pieces)).map((p) => ({ name: String(p.name ?? ""), pieces: p.pieces })) : [];
    } catch {
      return [];
    }
  });
  /** What was not picked is split by PartLLM as well; null: it is not set up. A job not split before starts without. */
  readonly splitsRest = $derived.by((): boolean | null => {
    const model = this.modelList?.models.find((m) => m.id === "partllm");
    if (!model?.installed || !model.using) return null;
    const parts = this.selected?.params.parts;
    return !!parts?.enabled && parts.rest !== "one piece";
  });
  #picking: string | null = null;
  askPick: AskPick = (pieces) => {
    this.#picking = this.selected!.id;
    return pickPart(this.#picking, pieces);
  };
  endPick = () => {
    if (this.#picking) stopPicking(this.#picking).catch(() => {});
    this.#picking = null;
  };
  /** Run the Separate parts step with these parts. */
  async cutParts(parts: PickedPart[], split: boolean) {
    if (await this.#rerun("parts", { ...this.#plain("parts"), enabled: true, picked: JSON.stringify(parts), rest: split ? "split" : "one piece" })) this.choose("parts.mesh");
  }

  // ---- Disk and models ----------------------------------------------------------------------------------------

  async refreshDisk() {
    try {
      this.disk = await getDisk();
    } catch {
      this.disk = null;
    }
  }
  /** Delete what the finished jobs can rebuild. */
  async freeSpace() {
    try {
      await slimAll();
      await this.refresh();
    } catch (error) {
      this.problem = message(error);
    }
    this.refreshDisk();
  }
  async refresh() {
    try {
      this.jobs = await getJobs();
      this.loaded = true;
    } catch (error) {
      this.problem = message(error);
    }
  }
  async readModels() {
    try {
      this.modelList = await getModels();
    } catch (error) {
      this.problem = message(error);
    }
  }
  openModels = async () => {
    await this.readModels();
    this.choosing = this.modelList !== null;
  };
  /** After a choice, or when a model has arrived: what can be used has changed. */
  modelsChanged() {
    getStages().then((s) => (this.stages = s), () => {});
    this.readModels();
  }
  async followDownload() {
    try {
      const before = this.download;
      this.download = await getDownload();
      if (before?.running && (!this.download.running || this.download.done !== before.done)) this.modelsChanged();
    } catch {
      // The line at the top of the page says that the server is gone.
    }
  }
  /** What is being set up, in one line, or "". */
  readonly downloadText = $derived.by(() => {
    const d = this.download;
    if (!d?.running) return "";
    return `Setting up ${d.title}${d.waiting ? ", after the running job" : d.fraction != null ? `, ${Math.round(d.fraction * 100)}% of this file` : ""}. ${d.left} left.`;
  });

  // ---- Once, from App -------------------------------------------------------------------------------------------

  /** Reads everything and follows the server; returns what ends it. */
  connect(): () => void {
    getStages().then((s) => (this.stages = s), (e) => (this.problem = message(e)));
    this.readModels().then(() => (this.choosing = this.modelList?.answered === false));
    this.followDownload();
    getPresets().then((p) => (this.presets = p), () => {});
    this.refreshDisk();
    this.refresh();
    const stop = listen(
      (job) => this.upsert(job),
      (id) => this.#forget(id),
      () => this.refresh(),
      (why) => (this.lost = why),
    );
    const tick = setInterval(() => (this.now = Date.now()), 1000);
    return () => {
      stop();
      clearInterval(tick);
    };
  }

  /** The tab's title says how things stand while the user does something else. */
  #ended = $state("");
  readonly title = $derived.by(() => {
    const job = this.working[0];
    const at = job && positionOf(job, this.stages);
    const state = this.lost ? "No connection" : this.needsYou.length ? "Waiting for you" : job ? `Step ${at?.number ?? 1} of ${at?.total ?? this.stages.length}` : this.#ended;
    return state ? `${state} - Anazurie` : "Anazurie";
  });

  /** The effects of the page. Call it while App starts. */
  watch() {
    $effect(() => {
      if (!this.download?.running) return;
      const timer = setInterval(() => this.followDownload(), 1000);
      return () => clearInterval(timer);
    });

    $effect(() => {
      // Follow the newest job until the user picks one.
      if (!this.selectedId && this.jobs.length) this.selectedId = this.jobs[0].id;
      if (this.selectedId && !this.jobs.some((j) => j.id === this.selectedId)) this.selectedId = this.jobs[0]?.id ?? null;
    });

    $effect(() => {
      const id = this.selected?.id;
      const made = this.selected?.stages.rig?.seconds;
      void this.selected?.stages.rig?.started; // read again after every run
      const held = this.selected?.params.rig?.weapon;
      this.grip = null;
      this.hasHands = false;
      if (!id || made == null) return;
      fetch(fileUrl(id, "rig/result.json"))
        .then((r) => (r.ok ? r.json() : null))
        .then((r) => {
          if (id !== this.selected?.id) return;
          this.grip = held ? (r?.metrics?.weapon_grip ?? null) : null;
          this.hasHands = r?.metrics?.humanoid === true;
        })
        .catch(() => {});
    });

    let was: string | null = null;
    $effect(() => {
      const job = this.working[0];
      if (job) {
        was = job.id;
        this.#ended = "";
      } else if (was) {
        const ended = this.jobs.find((j) => j.id === was);
        was = null;
        this.#ended = ended?.status === "done" ? "Done" : ended?.status === "failed" ? "Failed" : "";
      }
    });

    // Disk use changes when a job stops working; look again then.
    let busy = 0;
    $effect(() => {
      const count = this.working.length + this.waiting.length;
      if (count < busy) this.refreshDisk();
      busy = count;
    });
  }
}

const KEY = "studio";
export function createStudio(): Studio {
  const studio = new Studio();
  setContext(KEY, studio);
  // ClipLibrary opens the window for models.
  setContext("models", studio.openModels);
  return studio;
}
export const useStudio = () => getContext<Studio>(KEY);
