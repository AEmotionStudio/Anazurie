// Types and calls for the local server (app/server). Same origin; the session cookie authenticates.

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
}

export interface Manifest {
  name: string;
  title: string;
  description: string;
  order: number;
  settings: Setting[];
  outputs: { key: string; file: string; description?: string }[];
  /** Present when the stage can stop halfway for the user to check its result. */
  pause?: { setting: string; label?: string };
}

export interface StageState {
  status: Status;
  fraction?: number | null;
  message?: string | null;
  started?: number | null;
  seconds?: number | null;
  error?: string | null;
  outputs: Record<string, string>;
}

export interface Job {
  id: string;
  name: string;
  created: number;
  status: Status;
  review?: boolean;
  params: Record<string, Record<string, unknown>>;
  stages: Record<string, StageState>;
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
export const continueJob = (id: string) => call<Job>(`/api/jobs/${id}/continue`, { method: "POST" });
export const deleteJob = (id: string) => call<void>(`/api/jobs/${id}`, { method: "DELETE" });

export const rerunJob = (id: string, from: string, params?: Params) =>
  call<Job>(`/api/jobs/${id}/run`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ from, params }),
  });

export function createJob(input: { image: File; name: string; params: Params; review?: boolean; clay?: File | null; coarse?: File | null }) {
  const form = new FormData();
  // Settings go first so a bad value is refused before the files are stored.
  form.append("params", JSON.stringify(input.params));
  form.append("name", input.name);
  if (input.review) form.append("review", "1");
  form.append("image", input.image);
  if (input.clay) form.append("clay_image", input.clay);
  if (input.coarse) form.append("coarse_mesh", input.coarse);
  return call<Job>("/api/jobs", { method: "POST", body: form });
}

export function fileUrl(job: string, relative: string, download = false): string {
  const path = relative.split("/").map(encodeURIComponent).join("/");
  return `/api/jobs/${job}/files/${path}${download ? "?download=1" : ""}`;
}

/** Live job updates. Returns a function that stops listening. */
export function listen(onJob: (job: Job) => void, onDeleted: (id: string) => void, onReconnect: () => void): () => void {
  const source = new EventSource("/api/events");
  let opened = false;
  source.addEventListener("open", () => {
    if (opened) onReconnect();
    opened = true;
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
