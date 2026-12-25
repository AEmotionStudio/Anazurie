// What is open on the page, and the few things its parts tell each other.
import { getContext, setContext, tick } from "svelte";
import type { Studio } from "../lib/studio.svelte";
import { kindOf } from "../lib/files";
import type { SlotKey } from "../lib/studio.svelte";
import type { Tool } from "../lib/viewing";

export type PanelName = "new" | "view" | "steps" | "move" | "files" | "jobs";
export const PANELS: { name: Exclude<PanelName, "jobs">; title: string; about: string }[] = [
  { name: "new", title: "New", about: "Start a new model" },
  { name: "view", title: "View", about: "Everything this model can show" },
  { name: "steps", title: "Steps", about: "What was made, run again, change settings" },
  { name: "move", title: "Move", about: "Clips and a weapon" },
  { name: "files", title: "Files", about: "Download and export" },
];
/** Where a file was let go: a slot, or one of the two places a filled photo tray splits into. */
export type Zone = SlotKey | "photo-replace" | "photo-add";

export class Ui {
  #studio: Studio;
  /** The page opens on New: most visits start a model, and the strip below says how the jobs are doing. */
  panel = $state<PanelName | null>("new");
  /** All settings, in place of the panel New or Steps. */
  sheet = $state(false);
  /** The step open in the sheet; "" is the list of what was changed. */
  step = $state("geometry");
  /** The user has opened or closed something: from then on the focus goes to what opens. */
  touched = $state(false);
  moveTab = $state<"clips" | "weapon">("clips");
  /** Files are being dragged over the page. */
  dragging = $state<"picture" | "mesh" | "unknown" | null>(null);
  /** One line for the user, with what can be done about it. */
  message = $state<{ text: string; action?: string; go?: () => void } | null>(null);
  /** What was asked for while changes in the 3D view are not applied. */
  wanted = $state.raw<(() => void) | null>(null);
  /** A tool to open as soon as the view offers it. */
  tool = $state<Tool | null>(null);

  constructor(studio: Studio) {
    this.#studio = studio;
  }

  get making(): boolean {
    return this.panel === "new";
  }

  show(name: PanelName | null, byUser = true) {
    this.panel = name;
    this.sheet = false;
    this.message = null;
    if (byUser) this.touched = true;
  }
  toggle(name: PanelName) {
    if (this.panel === name && !this.sheet) this.close();
    else this.show(name);
  }
  close() {
    const was = this.panel;
    this.show(null);
    queueMicrotask(() => document.querySelector<HTMLElement>(`[data-opens="${was}"]`)?.focus());
  }

  settings(step?: string) {
    this.panel = "new";
    this.sheet = true;
    this.touched = true;
    if (step !== undefined) this.step = step;
  }
  /** The settings of the job on screen; changes made before and not run are still there. */
  jobSettings(step?: string) {
    const job = this.#studio.selected;
    if (!job) return;
    const actions = this.#studio.actionsFor(job.id);
    if (!actions.canEdit) return;
    if (!actions.editing) actions.edit();
    this.panel = "steps";
    this.sheet = true;
    this.touched = true;
    if (step !== undefined) this.step = step;
  }

  /** Do something that closes the 3D view: asks first when a tool has changes that were not applied. */
  leave(go: () => void) {
    if (this.#studio.unsavedEdit) this.wanted = go;
    else go();
  }
  selectJob(id: string) {
    this.leave(() => {
      this.#studio.select(id);
      this.message = null;
      this.tool = null;
      if (this.panel === "new") this.show(null, false);
      this.sheet = false;
      this.touched = true;
    });
  }
  choose(key: string) {
    if (key !== this.#studio.shown?.key) this.leave(() => this.#studio.choose(key));
  }
  /** Open the tool that picks parts, on the model it works on. */
  pickParts() {
    const key = this.#studio.pickable;
    if (!key) return;
    this.show(null);
    if (this.#studio.shown?.key !== key) this.choose(key);
    this.tool = "parts";
  }
  async start() {
    const made = await this.#studio.start();
    if (!made.length || this.#studio.problem) return;
    this.show(null);
    // It is not opened while the 3D view holds changes that were not applied.
    if (this.#studio.unsavedEdit) this.message = { text: "Added to the jobs. Your changes in the 3D view are still here, not applied yet." };
  }

  /** Files for the next model. One picture on a single photo takes its place: two photos would be two models. */
  take(files: File[], zone?: Zone) {
    const studio = this.#studio;
    const slot = zone === "photo-add" || zone === "photo-replace" ? "photos" : zone;
    const pictures = files.filter((f) => kindOf(f) === "picture");
    const old = studio.photo;
    if (old && pictures.length && (zone === "photo-replace" || zone === "photos" || !zone)) {
      studio.replace("photos", pictures[0]);
      const rest = files.filter((f) => f !== pictures[0]);
      if (studio.slotErrors.photos) return;
      if (rest.length) studio.intake(rest, "photos");
      studio.problem = "";
      studio.source = "photos";
      studio.notice = `${pictures[0].name} takes the place of ${old.name}. ${studio.notice}`.trim();
      return;
    }
    studio.intake(files, slot);
  }
}

const KEY = "ui";
export const provideUi = (studio: Studio) => setContext(KEY, new Ui(studio));
export const useUi = () => getContext<Ui>(KEY);

/** What was pressed is gone once a file is chosen or removed: the focus goes on in the same place, not to the top of the page. */
export async function stay(within: Element | null | undefined, act: () => void) {
  act();
  await tick();
  if (within?.isConnected && document.activeElement === document.body) within.querySelector<HTMLElement>("input:not(:disabled), button:not(:disabled)")?.focus({ preventScroll: true });
}
/** When a job was made: the day, or "Today", and the time. It tells jobs of the same picture and name apart. */
export function dayAndHour(seconds: number, now: number): [day: string, hour: string] {
  const at = new Date(seconds * 1000);
  const today = at.toDateString() === new Date(now).toDateString();
  return [today ? "Today" : at.toLocaleDateString("en-GB", { day: "numeric", month: "short" }), at.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })];
}
export const madeAt = (seconds: number, now: number) => dayAndHour(seconds, now).join(", ");
/** The first sentence, and what follows it. */
export function split(text: string): [string, string] {
  const first = /^.*?[.!?](?=\s|$)/s.exec(text)?.[0] ?? text;
  return [first, text.slice(first.length).trim()];
}
