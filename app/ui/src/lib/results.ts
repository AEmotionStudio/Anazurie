// What a job can show: its models and pictures, their names, groups and explanations.
import type { Job } from "./api";

export type ResultGroup = "models" | "checks" | "pictures" | "before";
export const RESULT_GROUPS: { key: ResultGroup; title: string }[] = [
  { key: "models", title: "Model" },
  { key: "checks", title: "Checks" },
  { key: "pictures", title: "Pictures" },
  { key: "before", title: "Before" },
];

interface Kind {
  /** Stage and output. */
  key: string;
  label: string;
  group: Exclude<ResultGroup, "before">;
  /** What one sees and what to look for. */
  tip?: string;
}

export interface Result {
  key: string;
  /** With "(before)" when it is from before the last rerun. */
  label: string;
  /** Without it. */
  name: string;
  group: ResultGroup;
  stage: string;
  /** Path in the job's folder. */
  file: string;
  image: boolean;
  before: boolean;
  /** Millions of triangles: slow to load. Never open it unless the user asks for it. */
  slow: boolean;
}

// Best first: the models, then the images behind them.
export const RESULTS: Kind[] = [
  { key: "face.mesh", label: "With face", group: "models" },
  {
    key: "animate.mesh",
    label: "Animated",
    group: "models",
    tip: "The rigged model with its animation clips in one file. Pick a clip to play it; Rest pose stops it. Looping clips stay on the spot unless that setting is off.",
  },
  {
    key: "hair.mesh",
    label: "With hair",
    group: "models",
    tip: "The rigged model with hair cards on chains of bones under the head; the model's own hair is drawn in a little under the cards and moves with them. The Clips step swings these bones after the body. Bones shows the chains.",
  },
  {
    key: "clothes.mesh",
    label: "With loose cloth",
    group: "models",
    tip: "The rigged model with chains of bones hanging from the hips in its loose cloth (a skirt, a dress, coat tails), the cloth bound to them. The Clips step swings them after the body, keeping the cloth out of the legs. Bones shows the chains.",
  },
  {
    key: "rig.mesh",
    label: "Rigged model",
    group: "models",
    tip: "The game model with its skeleton and skin weights inside the file. Bones draws the skeleton over it; the Skeleton and Pose test pictures show how the rig holds up. A joint in the wrong place? Place bones lets you drag it.",
  },
  {
    key: "lowbake.mesh",
    label: "Game model",
    group: "models",
    tip: "The low-poly mesh carrying the colour, surface detail, metallic, roughness and occlusion of the detailed model. Switch to Wireframe to see how few triangles it has.",
  },
  {
    key: "rig.draft",
    label: "Skeleton to correct",
    group: "checks",
    tip: "The best skeleton the Skeleton step could make, not good enough to use as it is. Press Place bones and drag the joints to where they belong; after Apply the job goes on with your skeleton.",
  },
  {
    key: "bake.mesh",
    label: "Final",
    group: "models",
    tip: "The textured model with a normal map baked from the full-detail mesh. Switch to Clay to see the surface detail without the colours.",
  },
  { key: "texture.mesh", label: "Textured", group: "models" },
  {
    key: "parts.mesh",
    label: "Parts",
    group: "models",
    tip: "The finished model in separate pieces, numbered from the largest. Point at a name to see that piece alone. A name with a question mark is the model's guess and often wrong. Not the split you wanted? Pick parts lets you click on what belongs together, or run Separate parts again with a new seed, or ask for another number in its settings.",
  },
  {
    key: "parts.game_mesh",
    label: "Game parts",
    group: "models",
    tip: "The game model cut along the same borders. It has few triangles, so its edges are coarser, and very small parts can be missing. This model has no skeleton.",
  },
  {
    key: "retopo.mesh",
    label: "Low-poly",
    group: "models",
    tip: "The low-poly game mesh, not textured yet. Switch to Wireframe to see how its triangles are laid out.",
  },
  {
    key: "unwrap.mesh",
    label: "Low-poly UVs",
    group: "models",
    tip: "The low-poly mesh with its UV layout, shown with a checker pattern. Where the squares stay square and the same size, a texture will sit on it without stretching. The colours change across the layout, so a sharp change of colour on the model is a seam.",
  },
  { key: "bridge.mesh", label: "Prepared", group: "models" },
  { key: "geometry.mesh", label: "Full detail", group: "models" },
  { key: "geometry.coarse_mesh", label: "Rough", group: "models" },
  { key: "geometry.coarse_mesh_2", label: "Rough 2", group: "models" },
  { key: "geometry.coarse_mesh_3", label: "Rough 3", group: "models" },
  { key: "geometry.coarse_mesh_4", label: "Rough 4", group: "models" },
  {
    key: "animate.clips",
    label: "Clips",
    group: "checks",
    tip: "Six moments of every clip, one clip to a row. The motion is written for a person and fitted to this model, so look for feet through the floor, arms through the body and a cloak or weapon bending where it should not.",
  },
  { key: "face.faces", label: "Face shapes", group: "checks" },
  {
    key: "hair.sheet",
    label: "Hair cards",
    group: "checks",
    tip: "Top: the head with its cards from the front, the side, the back and three quarters, each chain of bones drawn in orange. Bottom: the hair found on the model, marked. Cards in the wrong place? Run Hair again with another seed, or more takes to choose from.",
  },
  {
    key: "clothes.sheet",
    label: "Loose cloth",
    group: "checks",
    tip: "The model from the front, the side and the back, the cloth found tinted red and each chain of bones drawn in yellow. Trousers or a body suit tinted? Switch Loose cloth off for this model; the springs would tear them from the legs.",
  },
  {
    key: "rig.skeleton",
    label: "Skeleton",
    group: "checks",
    tip: "The skeleton over the model from the front, side and back. Each colour is the area one bone moves; where colours blend, two bones share the surface.",
  },
  {
    key: "rig.pose_test",
    label: "Pose test",
    group: "checks",
    tip: "The model bent into a test pose to show how the rig holds up. Red faces were stretched to more than twice their size or squashed. A few at the edge of a cloak are normal; red across a limb means that joint will look wrong when animated, and another seed may do better.",
  },
  {
    key: "rig.tries",
    label: "All tries",
    group: "checks",
    tip: "The skeletons of all tries, front and side. If another suits the model better than the used one, enter its number as Use try in the settings of Skeleton. The skeletons are not made again.",
  },
  {
    key: "lowbake.comparison",
    label: "Detailed vs game model",
    group: "checks",
    tip: "Top: the detailed, textured model. Bottom: the game model, under the same light. They should differ only along the outline and where the low-poly mesh has smoothed a shape away.",
  },
  { key: "unwrap.layout", label: "UV layout", group: "checks" },
  {
    key: "enhance.reference",
    label: "Detail reference",
    group: "pictures",
    tip: "The detail pass follows this image. If it changed something that matters, such as the eyes or an emblem, run the job again with Detail reference off or with a new seed for it.",
  },
  {
    key: "turnaround.sheet",
    label: "Four views",
    group: "pictures",
    tip: "The object drawn from the front, left, back and right. Only the Pixal3D rough-shape model builds from these views. If one is wrong, the shape will be too: use Draw the four views again while the job waits, or run the job again with a new seed for Four views.",
  },
  {
    key: "cutout.cutout",
    label: "Cut-out",
    group: "pictures",
    tip: "Everything is built from this cut-out. If part of the object is missing or background was kept, use a cleaner photo, or one that already has a transparent background.",
  },
  { key: "pose.image", label: "Neutral pose", group: "pictures" },
  {
    key: "concept.image",
    label: "Drawn picture",
    group: "pictures",
    tip: "Drawn from your description; everything after is built from this picture. Not what you meant? Use Try another picture while the job waits, or start again with different words.",
  },
];

const byKey = new Map(RESULTS.map((r) => [r.key, r]));

/** The explanation of a result, or "" when there is none. */
export const resultTip = (key: string | undefined): string => byKey.get(key ?? "")?.tip ?? "";

/** Everything a job can show now, best first. */
export function resultsOf(job: Job | null): Result[] {
  const found: Result[] = [];
  if (!job) return found;
  for (const { key, label, group } of RESULTS) {
    const [stage, output] = key.split(".");
    const state = job.stages[stage];
    let file = state?.status === "done" || state?.status === "review" ? state.outputs[output] : undefined;
    const before = !file;
    if (!file) {
      // Not made again yet: show what was there before the rerun.
      const old = job.previous?.stages[stage]?.outputs[output];
      if (!old?.startsWith(`${stage}/`)) continue;
      file = `previous/${old}`;
    }
    const image = /\.(png|jpe?g|webp)$/i.test(file);
    if (!image && !/\.glb$/i.test(file)) continue;
    found.push({ key, label: before ? `${label} (before)` : label, name: label, group: before ? "before" : group, stage, file, image, before, slow: key === "geometry.mesh" });
  }
  const photo = job.params.geometry?.image ?? job.params.texture?.image;
  if (typeof photo === "string" && !photo.startsWith("concept/"))
    found.push({ key: "input.photo", label: "Photo", name: "Photo", group: "pictures", stage: "input", file: photo, image: true, before: false, slow: false });
  // Several rough shapes to choose from: number the first one too.
  const first = found.find((r) => r.key === "geometry.coarse_mesh");
  if (first && found.some((r) => r.key === "geometry.coarse_mesh_2")) first.label = first.name = "Rough 1";
  return found;
}

/** What to show when the user picked nothing: the best model that is quick to load, else the pictures made on the way while the job is still working. */
export function defaultResult(list: Result[]): Result | null {
  return (
    list.find((r) => !r.image && !r.slow && r.stage !== "parts") ??
    ["enhance.reference", "turnaround.sheet", "cutout.cutout", "concept.image"].map((key) => list.find((r) => r.key === key)).find(Boolean) ??
    null
  );
}

/** The results by group, without the empty groups. */
export const groupResults = (list: Result[]) =>
  RESULT_GROUPS.map((g) => ({ ...g, results: list.filter((r) => r.group === g.key) })).filter((g) => g.results.length);

/** The finished models, best first; what comes before them in the pipeline is not worth a download button of its own. */
const FINISHED: [stage: string, name: string][] = [
  ["face", "animated model with a face"],
  ["animate", "animated model"],
  ["hair", "model with hair"],
  ["clothes", "model with loose cloth"],
  ["rig", "rigged model"],
  ["lowbake", "game model"],
  ["bake", "finished model"],
  ["texture", "textured model"],
];
/** The most finished model a job has now: its stage, output and what to call it. */
export function finishedModel(job: Job | null): { stage: string; file: string; name: string } | null {
  for (const [stage, name] of FINISHED) {
    const state = job?.stages[stage];
    if (state?.status === "done" && state.outputs.mesh) return { stage, file: state.outputs.mesh, name };
  }
  return null;
}
