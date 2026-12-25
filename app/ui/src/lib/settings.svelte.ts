// The settings of a new job, or of a finished one that runs again: values, links between them, what cannot run.
// No form has to be on the page for any of this to work.
import type { Manifest, Params, Setting } from "./api";
import { neededBy, needs, stepName, switchOf, visibleSettings } from "./steps";

export interface Gap {
  stage: string;
  /** The step's name, as stepName() has it. */
  title: string;
  why: string;
}
export interface Change {
  stage: Manifest;
  setting: Setting;
  value: unknown;
}

export class SettingsForm {
  /** Only what differs from the defaults; everything else uses the step's default. Replaced as a whole, never written into. */
  values = $state.raw<Params>({});
  /** What there was before the last big change (a preset, a switch that took others along), for Undo. */
  before = $state.raw<Params | null>(null);
  #stages: () => Manifest[];
  #ownShape: () => boolean;

  /** `ownShape`: the user supplied a rough mesh, so no rough-shape model runs. */
  constructor(stages: () => Manifest[], ownShape: () => boolean = () => false) {
    this.#stages = stages;
    this.#ownShape = ownShape;
  }

  get stages(): Manifest[] {
    return this.#stages();
  }
  get ownShape(): boolean {
    return this.#ownShape();
  }
  stage(name: string): Manifest | undefined {
    return this.stages.find((m) => m.name === name);
  }

  current(stage: string, s: Setting): unknown {
    return this.values[stage]?.[s.key] ?? s.default ?? (s.type === "bool" ? false : "");
  }

  set(stage: string, s: Setting, raw: unknown) {
    const next = { ...(this.values[stage] ?? {}) };
    let value: unknown = raw;
    if (s.type === "int" || s.type === "float") {
      const n = typeof raw === "number" ? raw : Number(raw);
      value = raw === "" || Number.isNaN(n) ? undefined : s.type === "int" ? Math.round(n) : n;
    }
    if (value === undefined || value === s.default) delete next[s.key];
    else next[s.key] = value;
    this.apply(stage, next);
  }
  /** From a select, whose values are always text. */
  setChoice(stage: string, s: Setting, raw: string) {
    this.set(stage, s, s.type === "string" ? raw : Number(raw));
  }
  newSeed(stage: string) {
    const seed = this.stage(stage)?.settings.find((s) => s.key === "seed");
    if (seed) this.set(stage, seed, Math.floor(Math.random() * 1_000_000));
  }

  // The drawn views and the Pixal3D rough-shape model are only of use together, so choosing
  // the model switches the Turnaround stage, and leaving it switches the stage off again.
  #roughModel(v: Params) {
    return v.geometry?.rough_model ?? this.stage("geometry")?.settings.find((s) => s.key === "rough_model")?.default;
  }
  #withViews(v: Params, on: boolean): Record<string, unknown> {
    const { enabled: _, ...rest } = v.turnaround ?? {};
    return on ? { ...rest, enabled: true } : rest;
  }
  /** All settings of one step at once: every change goes through here, for the link above. */
  apply(stage: string, next: Record<string, unknown>) {
    const before = this.#roughModel(this.values) === "pixal3d";
    const changed = { ...this.values, [stage]: next };
    const after = this.#roughModel(changed) === "pixal3d";
    if (this.stage("turnaround") && before !== after) changed.turnaround = this.#withViews(changed, after);
    this.values = changed;
    this.before = null;
  }
  reset(stage: string) {
    this.apply(stage, {});
  }
  resetSetting(stage: string, s: Setting) {
    this.set(stage, s, s.default);
  }
  /** Other values for all steps, such as a preset's; `undo` brings the old ones back. */
  replace(values: Params) {
    const old = this.values;
    this.values = structuredClone(values);
    this.before = this.#changesIn(old) ? old : null;
  }
  undo() {
    if (this.before) this.values = this.before;
    this.before = null;
  }

  readonly drawn = $derived.by(() => this.values.turnaround?.enabled === true);
  readonly pixal = $derived.by(() => this.#roughModel(this.values) === "pixal3d");
  /** Turnaround and the rough-shape model do not go together: the views are missing, or drawn for nothing. */
  readonly mismatch = $derived.by((): "missing" | "unused" | "unused-own" | null => {
    if (!this.stage("turnaround")) return null;
    if (this.drawn && this.ownShape) return "unused-own";
    if (this.drawn && !this.pixal) return "unused";
    if (!this.drawn && this.pixal && !this.ownShape) return "missing";
    return null;
  });
  readonly mismatchText = $derived.by(() => {
    if (!this.mismatch) return "";
    const name = stepName(this.stage("turnaround")!);
    if (this.mismatch === "missing") return `Pixal3D builds from drawn views, but ${name} is off. The job will stop with an error.`;
    return `${name} is on, but nothing will use its pictures: ${this.mismatch === "unused-own" ? "the shape is built from your own mesh" : "only the Pixal3D rough-shape model builds from them"}.`;
  });
  drawViews(on: boolean) {
    this.values = { ...this.values, turnaround: this.#withViews(this.values, on) };
  }
  usePixal3d() {
    this.apply("geometry", { ...(this.values.geometry ?? {}), rough_model: "pixal3d" });
  }

  /** Why this choice cannot be made: its model was not chosen or downloaded; the Models window changes that. */
  blocked(m: Manifest, s: Setting, value: unknown): string | undefined {
    return m.unavailable?.[`${s.key}=${value}`];
  }
  /** The step is switched on, or has no switch. */
  runs(m: Manifest): boolean {
    const s = switchOf(m);
    return !s || this.current(m.name, s) === true;
  }
  /** The steps this one needs that are switched off: it is skipped without them. */
  missing(stage: string): Manifest[] {
    return needs(stage).flatMap((name) => this.stages.filter((m) => m.name === name && !this.runs(m)));
  }
  /** Switched on, with all it needs, so that it does something. */
  willRun(m: Manifest): boolean {
    // Neutral pose leaves a job with a mesh of the user's own alone, and Export does nothing without a format.
    if ((m.name === "pose" && this.ownShape) || (m.name === "export" && !String(this.values.export?.formats ?? "").trim())) return false;
    return this.runs(m) && !this.missing(m.name).length;
  }
  readonly running = $derived.by(() => this.stages.filter((m) => this.willRun(m)));

  /**
   * Switch a step on together with all it needs, or off together with what then has nothing to work on.
   * Returns the other steps that were switched, to tell the user; `undo` takes all of it back.
   */
  switchStage(name: string, on: boolean): Manifest[] {
    const old = this.values;
    const change = (m: Manifest) => {
      const s = switchOf(m);
      if (!s || (this.current(m.name, s) === true) === on) return false;
      this.set(m.name, s, on);
      return true;
    };
    const own = this.stage(name);
    if (!own) return [];
    change(own);
    // A step that is on by default does no harm without the others; it waits for them.
    const others = this.stages.filter((m) => (on ? needs(name).includes(m.name) : neededBy(name).includes(m.name) && switchOf(m)?.default !== true)).filter(change);
    if (others.length) this.before = old;
    return others;
  }

  /** What a job with these settings cannot do on this computer, and why. */
  readonly gaps = $derived.by((): Gap[] =>
    this.stages
      .filter((m) => this.runs(m))
      .flatMap((m) => {
        const own = m.unavailable?.["enabled=true"];
        const picked = m.settings
          .filter((s) => s.choices && !(this.ownShape && s.key === "rough_model"))
          .map((s) => this.blocked(m, s, this.current(m.name, s)))
          .find(Boolean);
        const why = own ?? picked;
        return why ? [{ stage: m.name, title: stepName(m), why }] : [];
      }),
  );
  /** The name of the first step that cannot run, or "": then no job can be started. */
  readonly cannot = $derived.by(() => this.gaps[0]?.title ?? "");

  /** How many settings of a step differ from the defaults. */
  changed(stage: string): number {
    return Object.keys(this.values[stage] ?? {}).length;
  }
  isChanged(stage: string, s: Setting): boolean {
    return this.values[stage]?.[s.key] !== undefined;
  }
  #changesIn(values: Params): number {
    return Object.values(values).reduce((sum, own) => sum + Object.keys(own).length, 0);
  }
  /** Every changed setting, in the order of the steps. */
  readonly changes = $derived.by((): Change[] =>
    this.stages.flatMap((m) => visibleSettings(m).flatMap((s) => (this.isChanged(m.name, s) ? [{ stage: m, setting: s, value: this.values[m.name][s.key] }] : []))),
  );

  /** Settings that match every word, by name, key, choices, step or help; those with it in the name come first. */
  search(text: string): { stage: Manifest; setting: Setting }[] {
    const plain = (s: string) => s.toLowerCase().replace(/[_-]+/g, " ");
    const words = plain(text).split(/\s+/).filter(Boolean);
    if (!words.length) return [];
    const inName: { stage: Manifest; setting: Setting }[] = [];
    const elsewhere: typeof inName = [];
    for (const stage of this.stages) {
      for (const setting of visibleSettings(stage)) {
        const name = plain(`${setting.label ?? ""} ${setting.key}`);
        const all = plain(`${name} ${stage.name} ${stage.title} ${stepName(stage)} ${(setting.choices ?? []).join(" ")} ${setting.help ?? ""}`);
        if (words.every((w) => name.includes(w))) inName.push({ stage, setting });
        else if (words.every((w) => all.includes(w))) elsewhere.push({ stage, setting });
      }
    }
    return [...inName, ...elsewhere];
  }
}
