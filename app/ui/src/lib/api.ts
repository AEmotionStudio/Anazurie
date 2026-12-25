// Types and calls for the local server (app/server). Same origin; the session cookie authenticates.

import type { PickAnswer, Piece } from "./partPicker";

export type Status = "pending" | "queued" | "running" | "done" | "review" | "failed" | "cancelled";

export interface Setting {
  key: string;
  type: "int" | "float" | "bool" | "path" | "string";
  default?: unknown;
  min?: number;
  max?: number;
  choices?: (string | number)[];
  label?: string;
  help?: string;
  /** Set by the page in its own way; not in the settings form. */
  hidden?: boolean;
}

export interface Manifest {
  name: string;
  title: string;
  description: string;
  order: number;
  settings: Setting[];
  outputs: { key: string; file: string; description?: string }[];
  /** `setting=value` choices that cannot be used on this computer (no model for them), and why. */
  unavailable?: Record<string, string>;
  /** Present when the stage can stop halfway for the user to check its result. */
  pause?: { setting?: string; label?: string; message?: string; accept?: string; retry?: string };
}

export interface StageState {
  status: Status;
  fraction?: number | null;
  message?: string | null;
  started?: number | null;
  seconds?: number | null;
  error?: string | null;
  outputs: Record<string, string>;
  /** The stage was switched off and did nothing. */
  skipped?: boolean;
  /** What the user should know about the result: a doubt, or why a stage that was switched on did nothing. */
  warnings?: string[];
  /** The models that made the result, and what their licences allow. */
  /** Kept from the version before, because nothing it depends on had changed. */
  reused?: boolean;
  models?: { id: string; title: string; terms: "open" | "conditions" | "noncommercial"; licence: string; url: string }[];
}

export interface Job {
  id: string;
  name: string;
  created: number;
  status: Status;
  review?: boolean;
  params: Record<string, Record<string, unknown>>;
  stages: Record<string, StageState>;
  /** What the job had made before its last rerun; those files lie under `previous/`. */
  previous?: { from: string; status: Status; stages: Record<string, StageState> };
}

/** A model Anazurie can use (stages/models.toml), and how things stand with it on this computer. */
export interface Model {
  id: string;
  title: string;
  use: string;
  /** The part of the pipeline it is for. */
  step: string;
  /** A job needs one model of each group. */
  group: string | null;
  size_gb: number;
  licence: string;
  url: string;
  terms: "open" | "conditions" | "noncommercial";
  /** For a non-commercial model: what does the same job commercially. */
  instead: string | null;
  note: string | null;
  sets: string[];
  needs: string[];
  /** Empty when it only comes along with other models. */
  files: string[];
  installed: boolean;
  /** The program that sets it up has changed since. */
  outdated: boolean;
  using: boolean;
  /** Its licence has to be accepted (non-commercial ones only), and when that was done (seconds since 1970). */
  asks: boolean;
  accepted: number | null;
  /** Programs still to be installed with it; models with the same folder share them. */
  programs: { folder: string; gb: number } | null;
}
export interface ModelList {
  /** False until models were chosen for the first time. */
  answered: boolean;
  models: Model[];
  /** Programs that every model needs are missing or have changed, and what they take. */
  programs_waiting: boolean;
  programs_gb: number;
  free_gb: number | null;
  /** What this computer is too small for. */
  computer: string[];
}
export interface Download {
  running: boolean;
  title: string;
  model: string | null;
  fraction: number | null;
  line: string;
  waiting: boolean;
  done: number;
  left: number;
  failed: { title: string; why: string }[];
}

export type Params = Record<string, Record<string, unknown>>;

/** A named set of setting changes (stages/presets.toml). */
export interface Preset {
  name: string;
  title: string;
  description: string;
  settings: Params;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    throw new Error((await response.text()) || `Request failed (${response.status})`);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const getStages = () => call<Manifest[]>("/api/stages");
export const getPresets = () => call<Preset[]>("/api/presets");
export const getJobs = () => call<Job[]>("/api/jobs");
export const cancelJob = (id: string) => call<void>(`/api/jobs/${id}/cancel`, { method: "POST" });
const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

export const getModels = () => call<ModelList>("/api/models");
/** Use these models from now on, and fetch what is missing. `accept`: non-commercial ones whose licence was accepted just now. */
export const chooseModels = (using: string[], accept: string[]) => call<Download>("/api/models", json("POST", { using, accept }));
export const getDownload = () => call<Download>("/api/models/progress");
export const stopDownload = () => call<void>("/api/models/stop", { method: "POST" });

/** Go on after a check; `params` carries a choice made while checking (which rough shape to use). */
export const continueJob = (id: string, params?: Params) => call<Job>(`/api/jobs/${id}/continue`, json("POST", { params }));
/** Exchange the job's results with the version from before its last rerun. */
export const swapPrevious = (id: string) => call<Job>(`/api/jobs/${id}/previous`, { method: "POST" });
export const renameJob = (id: string, name: string) => call<Job>(`/api/jobs/${id}`, json("PATCH", { name }));
/** Delete a finished job's bulky intermediate files. */
export const slimJob = (id: string) => call<{ freed: number }>(`/api/jobs/${id}/slim`, { method: "POST" });
export const slimAll = () => call<{ freed: number }>("/api/slim", { method: "POST" });

export interface Disk {
  jobs: Record<string, number>;
  total: number;
  free: number | null;
}
export const getDisk = () => call<Disk>("/api/disk");

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return bytes >= 999_500 ? `${Math.round(bytes / 1e6)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

/** Other sides of the object, for the texture. */
export const VIEWS = [
  { key: "view_back", label: "Back", title: "Back of the object" },
  { key: "view_left", label: "Left side", title: "The object's own left side: on your right when it faces you" },
  { key: "view_right", label: "Right side", title: "The object's own right side: on your left when it faces you" },
  { key: "view_top", label: "Top", title: "Top of the object" },
  { key: "view_bottom", label: "Bottom", title: "Bottom of the object" },
] as const;
export type ViewKey = (typeof VIEWS)[number]["key"];
export const deleteJob = (id: string) => call<void>(`/api/jobs/${id}`, { method: "DELETE" });

export const rerunJob = (id: string, from: string, params?: Params) =>
  call<Job>(`/api/jobs/${id}/run`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ from, params }),
  });

/** A job from a photo, or from a description (`prompt`) that is drawn into a picture first. */
export function createJob(input: {
  image?: File | null;
  prompt?: string;
  name: string;
  params: Params;
  review?: boolean;
  clay?: File | null;
  coarse?: File | null;
  views?: Record<string, File>;
}) {
  const form = new FormData();
  // Settings go first so a bad value is refused before the files are stored.
  form.append("params", JSON.stringify(input.params));
  form.append("name", input.name);
  if (input.review) form.append("review", "1");
  if (input.image) form.append("image", input.image);
  if (input.prompt) form.append("prompt", input.prompt);
  if (input.clay) form.append("clay_image", input.clay);
  if (input.coarse) form.append("coarse_mesh", input.coarse);
  for (const [key, file] of Object.entries(input.views ?? {})) form.append(key, file);
  return call<Job>("/api/jobs", { method: "POST", body: form });
}

export function fileUrl(job: string, relative: string, download = false): string {
  const path = relative.split("/").map(encodeURIComponent).join("/");
  return `/api/jobs/${job}/files/${path}${download ? "?download=1" : ""}`;
}

/** Live job updates. Returns a function that stops listening. `onLost` gets what to tell the user while there are none, and "" when they are back. */
export function listen(onJob: (job: Job) => void, onDeleted: (id: string) => void, onReconnect: () => void, onLost: (why: string) => void): () => void {
  const source = new EventSource("/api/events");
  let opened = false;
  source.addEventListener("open", () => {
    if (opened) onReconnect();
    opened = true;
    onLost("");
  });
  source.addEventListener("error", () => {
    // The browser tries again by itself, unless the server refused: after a restart the key in this page is an old one.
    onLost(
      source.readyState === EventSource.CLOSED
        ? "Anazurie was restarted. Open the new link from its terminal; this page no longer gets any news."
        : "No connection to Anazurie. What you see here may be out of date. Is it still running in its terminal?",
    );
  });
  source.addEventListener("job", (event) => {
    const data = JSON.parse((event as MessageEvent<string>).data);
    if (typeof data.deleted === "string") onDeleted(data.deleted);
    else onJob(data as Job);
  });
  return () => source.close();
}

export function formatSeconds(total: number): string {
  const s = Math.max(0, Math.round(total));
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
}

/** A ready-made clip from the Mesh2Motion library, for a person or a four-legged animal (named like "fox/Walk").
 * `video` shows it on Mesh2Motion's own figure. */
export interface LibraryClip {
  name: string;
  kind: "person" | "four-legged" | "bird" | "dragon" | "two-legged beast" | "fish" | "snake" | "spider";
  video: string;
  tags: string[];
  loop: boolean;
  seconds: number;
}
/** An animation file of the user's own kept in a job (an FBX file is kept as GLB), with the names of its
 * animations; or a video, whose only one is called "video". */
export interface OwnClipFile {
  name: string;
  animations: string[];
}
export const getOwnClips = (job: string) => call<{ files: OwnClipFile[] }>(`/api/jobs/${job}/clips`);
export function addOwnClips(job: string, files: File[]) {
  const form = new FormData();
  for (const file of files) form.append("file", file);
  return call<{ files: OwnClipFile[] }>(`/api/jobs/${job}/clips`, { method: "POST", body: form });
}
export const removeOwnClip = (job: string, name: string) =>
  call<{ files: OwnClipFile[] }>(`/api/jobs/${job}/clips/${encodeURIComponent(name)}`, { method: "DELETE" });
export const getLibrary = () => call<{ clips: LibraryClip[] }>("/api/library");
export const libraryVideo = (file: string) => `/api/library/videos/${file.split("/").map(encodeURIComponent).join("/")}`;

/** Which triangles of the finished model the clicks of one part mean; without clicks the server only gets ready. */
export const pickPart = (job: string, pieces: Piece[]) =>
  call<PickAnswer>(`/api/jobs/${job}/pick`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ pieces }) });
/** Clicking is over: the server frees the graphics card. */
export const stopPicking = (job: string) => call<void>(`/api/jobs/${job}/pick`, { method: "DELETE" });

/** Where a weapon sits in the hand (stages/rig/weapon.py): from the hand's joint, turned, and its size against its own file. */
export interface Grip {
  at: [number, number, number];
  turn: [number, number, number, number];
  size: number;
}
/** Give the character a weapon to hold, a GLB file or the game model of another job. Returns its path in the job. */
export function addWeapon(job: string, from: File | string) {
  const form = new FormData();
  if (typeof from === "string") form.append("from", from);
  else form.append("file", from);
  return call<{ weapon: string; name: string }>(`/api/jobs/${job}/weapon`, { method: "POST", body: form });
}
export const removeWeapon = (job: string) => call<{ weapon: string }>(`/api/jobs/${job}/weapon`, { method: "DELETE" });
