// One job: how it stands, and everything that can be done to it.
import { cancelJob, continueJob, deleteJob, fileUrl, formatSeconds, renameJob, rerunJob, slimJob, swapPrevious, type Job, type Manifest, type Params, type StageState } from "./api";
import { SettingsForm } from "./settings.svelte";
import { needs } from "./steps";

export const STATUS: Record<string, string> = {
  pending: "Not started",
  queued: "Waiting",
  running: "Running",
  done: "Done",
  review: "Your turn",
  failed: "Failed",
  cancelled: "Cancelled",
};

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
/** The step was switched off, or found nothing to do. */
export const wasSkipped = (s: StageState) => s.status === "done" && (s.skipped || (Object.keys(s.outputs).length === 0 && (s.seconds ?? 0) < 2));

/** The time or state of a step, in words. `now`: milliseconds. */
export function stageLabel(s: StageState, now: number): string {
  if (s.status === "running" && s.started) return formatSeconds(now / 1000 - s.started);
  if (wasSkipped(s)) return "Skipped";
  if (s.status === "done" && s.reused) return "Unchanged";
  if ((s.status === "done" || s.status === "review") && s.seconds != null) return formatSeconds(s.seconds);
  return STATUS[s.status];
}

/** A job made from a photo never draws a picture: that step is left out. */
const belongs = (job: Job, m: Manifest) => !!job.stages[m.name] && !(m.name === "concept" && job.params.concept?.enabled !== true);

/** The steps of a job that do something: switched on, with what they need, and not skipped. */
export function runningStages(job: Job, stages: Manifest[]): Manifest[] {
  const on = (name: string) => {
    const m = stages.find((x) => x.name === name);
    const s = m?.settings.find((x) => x.key === "enabled");
    return !!m && (!s || (job.params[name]?.enabled ?? s.default) === true);
  };
  return stages.filter((m) => {
    if (!belongs(job, m) || wasSkipped(job.stages[m.name])) return false;
    // What ran, runs or failed counts whatever its settings say now.
    if (!["pending", "queued", "cancelled"].includes(job.stages[m.name].status)) return true;
    if (m.name === "export" && !String(job.params.export?.formats ?? "").trim()) return false;
    if (m.name === "pose" && job.params.geometry?.coarse_mesh) return false;
    return on(m.name) && needs(m.name).every(on);
  });
}

export interface Position {
  stage: Manifest;
  state: StageState;
  number: number;
  total: number;
}
/** Where a job is among the steps that do something: the step that runs, waits for the user or failed, else the next one. */
export function positionOf(job: Job, stages: Manifest[]): Position | null {
  const all = runningStages(job, stages);
  const at = (...status: string[]) => all.findIndex((m) => status.includes(job.stages[m.name].status));
  let index = at("running");
  if (index < 0) index = at("review");
  if (index < 0) index = at("failed");
  if (index < 0) index = at("queued", "pending", "cancelled");
  return index < 0 ? null : { stage: all[index], state: job.stages[all[index].name], number: index + 1, total: all.length };
}

/** Clips ticked for a job: ready-made ones, files of the user's own, and whether those written in words are made too. */
export interface ClipChoice {
  ready: string[];
  mine: string[];
  words: boolean;
}

export class JobActions {
  #job: () => Job;
  #stages: () => Manifest[];
  #diskChanged?: () => void;
  /** Why the last click was refused. */
  refused = $state("");
  /** A request is on its way. */
  busy = $state(false);
  /** The settings are open for changing. */
  editing = $state(false);
  /** Clips ticked and not applied yet; null: those the job has. */
  clips = $state.raw<ClipChoice | null>(null);
  readonly form: SettingsForm;

  constructor(job: () => Job, stages: () => Manifest[], diskChanged?: () => void) {
    this.#job = job;
    this.#stages = stages;
    this.#diskChanged = diskChanged;
    this.form = new SettingsForm(() => this.editable, () => typeof job().params.geometry?.coarse_mesh === "string");
  }

  get job(): Job {
    return this.#job();
  }
  get stages(): Manifest[] {
    return this.#stages();
  }

  readonly active = $derived.by(() => this.job.status === "queued" || this.job.status === "running");
  readonly waitsForUser = $derived.by(() => this.job.status === "review");
  /** Its steps can run again: from any that has run, or with other settings. */
  readonly canRerun = $derived.by(() => !this.active && !this.waitsForUser);
  readonly canEdit = $derived.by(() => this.canRerun && this.job.status !== "pending");
  readonly shownStages = $derived.by(() => this.stages.filter((m) => belongs(this.job, m)));
  readonly position = $derived.by(() => positionOf(this.job, this.stages));
  readonly thumbnail = $derived.by(() => {
    const image = this.job.params.geometry?.image ?? this.job.params.texture?.image;
    if (typeof image !== "string") return null;
    // A picture drawn from a description exists only once its stage has made it.
    if (image.startsWith("concept/") && !this.job.stages.concept?.outputs.image) return null;
    return fileUrl(this.job.id, image);
  });
  readonly warnings = $derived.by(() => this.shownStages.flatMap((stage) => (this.job.stages[stage.name].warnings ?? []).map((text) => ({ stage, text }))));
  /** Finished, but a stage has a doubt about its result: say so instead of a plain "Done". */
  readonly doubtful = $derived.by(() => this.job.status === "done" && this.stages.some((m) => this.job.stages[m.name]?.warnings?.length));
  readonly status = $derived.by(() => (this.doubtful ? "Done, please check" : STATUS[this.job.status]));
  /** The models that made it whose licences set limits; when any is non-commercial, only those. */
  readonly limited = $derived.by(() => {
    const used = [...new Map(this.stages.flatMap((m) => (this.job.stages[m.name]?.status === "done" ? (this.job.stages[m.name].models ?? []) : [])).map((x) => [x.id, x])).values()];
    return used.filter((x) => x.terms === (used.some((y) => y.terms === "noncommercial") ? "noncommercial" : "conditions"));
  });
  readonly limitedText = $derived.by(() =>
    this.limited.length ? `Made with models ${this.limited[0].terms === "noncommercial" ? "for non-commercial use only" : "that allow commercial use with conditions"}:` : "",
  );
  /** Bulky files a stage can rebuild: present while the full-detail or rough meshes are still on disk. */
  readonly canSlim = $derived.by(
    () => this.canRerun && (!!this.job.previous || ["mesh", "coarse_mesh"].some((key) => this.job.stages.geometry?.outputs[key]?.startsWith("geometry/"))),
  );
  /** The step that waits for the user. */
  readonly paused = $derived.by(() => (this.waitsForUser ? (this.stages.find((m) => this.job.stages[m.name]?.status === "review") ?? null) : null));

  /** Whether "Run again from here" can be offered at a step. */
  canRerunFrom(stage: string): boolean {
    return this.canRerun && !!this.job.stages[stage] && this.job.stages[stage].status !== "pending";
  }
  hasSeed(stage: string): boolean {
    return this.stages.find((m) => m.name === stage)?.settings.some((s) => s.key === "seed") ?? false;
  }
  /** The steps after this one that would be made again with it. */
  after(stage: string): Manifest[] {
    const all = runningStages(this.job, this.stages);
    const order = this.stages.map((m) => m.name);
    return all.filter((m) => order.indexOf(m.name) > order.indexOf(stage));
  }

  /** Resolves to whether it worked; `refused` says why not. */
  async attempt(action: () => Promise<unknown>): Promise<boolean> {
    this.refused = "";
    this.busy = true;
    try {
      await action();
      return true;
    } catch (error) {
      this.refused = message(error);
      return false;
    } finally {
      this.busy = false;
    }
  }

  async rename(name: string) {
    const next = name.trim();
    if (next && next !== this.job.name) return this.attempt(() => renameJob(this.job.id, next));
    return true;
  }
  cancel() {
    return this.attempt(() => cancelJob(this.job.id));
  }
  remove() {
    return this.attempt(async () => {
      await deleteJob(this.job.id);
      this.#diskChanged?.();
    });
  }
  slim() {
    return this.attempt(async () => {
      await slimJob(this.job.id);
      this.#diskChanged?.();
    });
  }
  swap() {
    return this.attempt(() => swapPrevious(this.job.id));
  }

  rerun(from: string, newSeed = false) {
    let params: Params | undefined;
    if (newSeed) {
      const stage = this.stages.find((m) => m.name === from);
      if (stage?.settings.some((s) => s.key === "seed")) {
        const old = { ...(this.job.params[from] ?? {}) };
        // File wiring stays on the server; only send plain settings back. What was placed by hand belongs to the skeleton of the old seed.
        for (const s of stage.settings) if (s.type === "path" || ["joints", "painted", "weapon_grip"].includes(s.key)) delete old[s.key];
        params = { [from]: { ...old, seed: Math.floor(Math.random() * 1_000_000) } };
      }
    }
    return this.attempt(() => rerunJob(this.job.id, from, params));
  }

  /** Go on after a check. `choice`: what the user was looking at, such as one of several rough shapes. */
  accept(choice?: Params) {
    return this.attempt(() => continueJob(this.job.id, choice));
  }
  /** Do the step that waits for a check once more, with another seed. */
  async retry() {
    return this.paused ? this.rerun(this.paused.name, true) : false;
  }

  // Changing the settings of a finished job. Only what differs is sent, and the job runs again from the first stage
  // that changed. Files stay out of it: the server keeps those.
  readonly editable = $derived.by(() =>
    this.stages
      .filter((m) => m.name !== "export" && (m.name !== "concept" || this.job.params.concept?.enabled === true))
      .map((m) => (m.name === "concept" ? { ...m, settings: m.settings.filter((s) => s.key !== "enabled") } : m)),
  );
  #chosen(m: Manifest, values: Params): Record<string, unknown> {
    const own = values[m.name] ?? {};
    return Object.fromEntries(
      m.settings.filter((s) => s.type !== "path" && own[s.key] !== undefined && own[s.key] !== s.default).map((s) => [s.key, own[s.key]]),
    );
  }
  // The settings as they were when the form was opened. It can stay open for long: what was changed elsewhere since,
  // such as bones placed in the 3D view, must not be put back by it.
  #opened = $state.raw<Params>({});
  #wanted(m: Manifest): Record<string, unknown> {
    const [form, opened, now] = [this.form.values[m.name] ?? {}, this.#opened[m.name] ?? {}, this.job.params[m.name] ?? {}];
    return this.#chosen(m, { [m.name]: Object.fromEntries(m.settings.map((s) => [s.key, (form[s.key] === opened[s.key] ? now : form)[s.key]])) });
  }
  /** The steps whose settings were changed, first one first. */
  readonly changes = $derived.by(() =>
    this.editing ? this.editable.filter((m) => JSON.stringify(this.#wanted(m)) !== JSON.stringify(this.#chosen(m, this.job.params))) : [],
  );

  /** Open the form with the job's settings; changes made in it before are dropped. */
  edit() {
    this.#opened = this.form.values = Object.fromEntries(this.editable.map((m) => [m.name, this.#chosen(m, this.job.params)]));
    this.form.before = null;
    this.editing = true;
  }
  async runChanged() {
    if (!this.changes.length) return false;
    const params = Object.fromEntries(this.changes.map((m) => [m.name, this.#wanted(m)]));
    return this.attempt(async () => {
      await rerunJob(this.job.id, this.changes[0].name, params);
      this.editing = false;
    });
  }
}
