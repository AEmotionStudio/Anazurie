// What kind of file the user brought, before it is sent. The server looks at the content as well (app/server/src/jobs.rs).
import { formatBytes } from "./api";

export type FileKind = "picture" | "mesh";
export const PICTURES = "image/png,image/jpeg,image/webp";
export const MESHES = ".glb,.obj,.ply";
/** The largest files the server takes. */
const LIMITS: Record<FileKind, number> = { picture: 64 * 1024 * 1024, mesh: 512 * 1024 * 1024 };

/** By the ending: browsers know no type for most meshes. */
export function kindOf(file: File): FileKind | null {
  if (/\.(glb|obj|ply)$/i.test(file.name)) return "mesh";
  if (/^image\/(png|jpeg|webp)$/.test(file.type) || (!file.type && /\.(png|jpe?g|webp)$/i.test(file.name))) return "picture";
  return null;
}

/** Why this file cannot be used as `kind`, or "". */
export function refusal(file: File, kind: FileKind): string {
  const is = kindOf(file);
  if (is !== kind) {
    if (kind === "mesh" && /\.gltf$/i.test(file.name)) return `${file.name} keeps its data in other files. Save the model as GLB.`;
    const what = is === "mesh" ? "is a 3D model" : is === "picture" ? "is a picture" : "cannot be used";
    return `${file.name} ${what}. ${kind === "mesh" ? "Use a GLB, OBJ or PLY file." : "Use a PNG, JPEG or WebP picture."}`;
  }
  if (!file.size) return `${file.name} is empty.`;
  if (file.size > LIMITS[kind]) return `${file.name} is ${formatBytes(file.size)}. The most is ${LIMITS[kind] / 1024 / 1024} MB.`;
  return "";
}

/** What is being dragged over the page: browsers tell the type of a picture, of a mesh mostly not. null: no files. */
export function dragged(data: DataTransfer | null): FileKind | "unknown" | null {
  if (!data?.types.includes("Files")) return null;
  const files = [...data.items].filter((i) => i.kind === "file");
  if (files.length && files.every((i) => i.type.startsWith("image/"))) return "picture";
  return files.length && files.every((i) => i.type === "" || i.type.startsWith("model/")) ? "mesh" : "unknown";
}
