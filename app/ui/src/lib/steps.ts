// What the page knows about the steps beyond their manifests (stages/*/stage.toml): in which phase they belong, plain
// names, one short line of help for the settings that matter most, readable names for choices, and which step needs
// which. A step, setting or choice missing here still works: it falls back to what its manifest says.
import type { Manifest, Setting } from "./api";

export interface Phase {
  key: string;
  title: string;
  stages: string[];
}
export const PHASES: Phase[] = [
  { key: "picture", title: "Picture", stages: ["concept", "pose", "cutout", "enhance", "turnaround"] },
  { key: "shape", title: "Shape", stages: ["geometry", "bridge"] },
  { key: "surface", title: "Surface", stages: ["texture", "bake"] },
  { key: "game", title: "Game model", stages: ["retopo", "unwrap", "lowbake"] },
  { key: "movement", title: "Movement", stages: ["rig", "clothes", "hair", "animate", "face"] },
  { key: "finish", title: "Finish", stages: ["parts", "export"] },
];

/** The phases with their steps in the order they run. A step this page does not know goes to the phase of the step before it. */
export function phasesOf(stages: Manifest[]): (Phase & { steps: Manifest[] })[] {
  const steps = new Map<string, Manifest[]>(PHASES.map((p) => [p.key, []]));
  let last = PHASES[0].key;
  for (const m of stages) {
    last = PHASES.find((p) => p.stages.includes(m.name))?.key ?? last;
    steps.get(last)!.push(m);
  }
  return PHASES.map((p) => ({ ...p, steps: steps.get(p.key)! })).filter((p) => p.steps.length);
}

/**
 * What a step takes its input from and does nothing without (read from the stages' run.py):
 * unwrap and lowbake skip without the mesh of the step before; rig takes only lowbake's model; clothes, hair, animate
 * and face skip without a rigged one. Turnaround is not here: it needs the Cut-out only when the photo's background
 * is not transparent already. Its link with Pixal3D is in settings.svelte.ts.
 */
const NEEDS: Record<string, string[]> = {
  unwrap: ["retopo"],
  lowbake: ["retopo", "unwrap"],
  rig: ["retopo", "unwrap", "lowbake"],
  clothes: ["retopo", "unwrap", "lowbake", "rig"],
  hair: ["retopo", "unwrap", "lowbake", "rig"],
  animate: ["retopo", "unwrap", "lowbake", "rig"],
  face: ["retopo", "unwrap", "lowbake", "rig"],
};
/** Every step this one needs, in the order they run. */
export const needs = (stage: string): string[] => NEEDS[stage] ?? [];
/** Every step that needs this one. */
export const neededBy = (stage: string): string[] => Object.keys(NEEDS).filter((s) => NEEDS[s].includes(stage));

interface Step {
  /** A plain name. The server's messages use the manifest's title, so show that one as well where they can meet. */
  name: string;
  /** What it does, in one line. */
  about: string;
  /** The settings that matter most, in this order, with one line of help each. All others are advanced. */
  main: Record<string, string>;
}

const STEPS: Record<string, Step> = {
  concept: {
    name: "Picture from text",
    about: "Draws a picture from your description. The model is built from it.",
    main: {
      prompt: "What it is, what it is made of and its colours. One object works best.",
      model: "Which model draws the picture.",
      pose: "Neutral, with the arms away from the body, gives far better skeletons.",
      framing: "Asks for one whole object, from the front, on plain white. Best left on.",
      seed: "Another number draws another picture from the same words.",
    },
  },
  pose: {
    name: "Neutral pose",
    about: "Redraws a character standing upright, arms away from the body. Helps the skeleton.",
    main: {
      note: "Anything the drawing should also respect, such as: Keep the cape.",
      model: "Which model redraws the character.",
      seed: "Another number gives another drawing of the same picture.",
    },
  },
  cutout: {
    name: "Cut-out",
    about: "Cuts the object out of its background. What is missing here is missing from the model.",
    main: {
      model: "BEN3 suits most pictures and sees through glass. BiRefNet-V2 has the most exact edges, but may keep lettering.",
      glass: "Clear glass is left out and put back as a shell; tinted glass becomes solid.",
    },
  },
  enhance: {
    name: "Detail reference",
    about: "Redraws your picture as a relief image, so that fine detail comes out sharper.",
    main: {
      style: "A normal map works best with the usual detail model; clay is plain grey.",
      model: "Which model draws the reference.",
      seed: "Try another number if the reference changed something that matters.",
    },
  },
  turnaround: {
    name: "Four views",
    about: "Draws the object from four sides. Only the Pixal3D rough-shape model uses them.",
    main: {
      front: "A drawn front fits the other views. Use your photo only if it is straight from the front.",
      model: "Which model draws the views.",
      seed: "Try another number if one of the views is wrong.",
    },
  },
  geometry: {
    name: "Shape",
    about: "Builds a rough shape first, then adds the fine surface to it.",
    main: {
      rough_model: "TRELLIS.2 suits most things. Try Pixal3D when a character's sides or back come out wrong.",
      detail_model: "Direct3D-V3 is the usual choice; Hi3D is a second opinion.",
      resolution: "How fine the detail is. 1024 suits most models.",
      candidates: "Makes several to pick from. Tick the check box that pauses the job as well.",
      seed: "Another number gives another shape from the same picture.",
    },
  },
  bridge: {
    name: "Clean-up",
    about: "Cleans the detailed mesh and reduces it to a size that can be textured.",
    main: {
      target_faces: "How many the textured model has. More keeps finer shapes but takes longer.",
      remove_ground_plate: "Cuts away the flat slab that sometimes appears under the feet.",
    },
  },
  texture: {
    name: "Texture",
    about: "Paints the model from the picture, with maps for metal and roughness.",
    main: {
      painter: "UltraTex is the sharpest but not for commercial use; TRELLIS.2 is softer and free to use.",
      texture_size: "In pixels. Larger is sharper up close and makes a larger file.",
      metallic_roughness: "Lets metal look like metal and cloth like cloth. Off is faster.",
      seed: "Another number paints it another way.",
    },
  },
  bake: {
    name: "Fine detail",
    about: "Stores the fine surface of the full mesh in a picture, so a lighter model looks detailed.",
    main: { size: "In pixels. 2048 holds nearly all the detail; 4096 takes four times as long." },
  },
  retopo: {
    name: "Low-poly mesh",
    about: "Rebuilds the model as a light mesh for games and animation.",
    main: {
      method: "Part by part keeps faces and fingers best. Reduce is quick and needs no model.",
      vertex_count: "How many points it has. It gets about twice as many triangles.",
      seed: "Another number lays the same shape out another way.",
    },
  },
  unwrap: {
    name: "Low-poly UVs",
    about: "Lays the low-poly mesh out flat, so that a texture can be put on it.",
    main: { method: "Charts gives a few large pieces and suits most models. Foil is quicker." },
  },
  lowbake: {
    name: "Low-poly textures",
    about: "Copies the colours and detail of the full model onto the low-poly mesh.",
    main: {
      size: "In pixels. 2048 suits a game character.",
      ambient_occlusion: "Adds soft shading in creases and covered places.",
    },
  },
  rig: {
    name: "Skeleton",
    about: "Gives the game model bones, so that it can be posed and animated.",
    main: {
      body: "Automatic looks at the model. Choose a person's skeleton when arms or legs are missing.",
      tries: "Makes this many skeletons and uses the one that bends best.",
      use_try: "0 uses the best one. Or enter the number of a better one from the All tries picture.",
      seed: "Another number gives other skeletons.",
      bone_names: "Choose what matches the program you will use the model in.",
    },
  },
  clothes: {
    name: "Loose cloth",
    about: "Lets skirts, robes and coat tails sway when the character moves.",
    main: { motion: "Springs are quick. NeDO simulates the cloth, which hangs and folds more naturally." },
  },
  hair: {
    name: "Hair",
    about: "Gives a character hair that swings when it moves.",
    main: {
      samples: "Draws this many sets of hair and keeps the closest one.",
      seed: "Another number gives other hair.",
    },
  },
  animate: {
    name: "Clips",
    about: "Makes motion clips, such as walking, and fits them to the model.",
    main: {
      model: "HY-Motion is livelier, Kimodo calmer and free to use. Library uses only ready clips.",
      clips: "Write each as Name: what a person does. Put a semicolon between two clips.",
      seconds: "How much motion is made for each clip.",
      loop: "Joins the ends of a motion that repeats, so that it plays on without a jump.",
      secondary: "Lets ears, a tail or wings swing after the body.",
    },
  },
  face: {
    name: "Face",
    about: "Gives the face expressions, blinks and a mouth that opens.",
    main: {
      blink: "Adds a blink every few seconds to every clip.",
      idle_mouth: "The lips move a little with the breath in clips named idle.",
    },
  },
  parts: {
    name: "Separate parts",
    about: "Splits the finished model into pieces, for printing or recolouring.",
    main: {
      parts: "About how many pieces, from 2 to 40. 0 lets the model decide.",
      rest: "What to do with everything you did not pick in the 3D view.",
      cap_cuts: "Fills the openings that cutting leaves.",
      seed: "Another number can give another split.",
    },
  },
  export: {
    name: "Files",
    about: "Writes the finished model for game engines, other programs and 3D printing.",
    main: {
      formats: "Besides the finished GLB, which is always there.",
      model: "Automatic takes the most finished model. Printing always uses the full detail.",
      height_m: "How tall the model stands in FBX, GLB and the engine packages.",
      lods: "Lighter copies for an engine to show from further away.",
      collision: "Simple shapes around the model for an engine's physics. Not for characters.",
      print_size_mm: "The longest side of the printed model.",
    },
  },
};

export const stepName = (m: Manifest): string => STEPS[m.name]?.name ?? m.title;
/** What a step does in one line; the first sentence of its description when it is not known here. */
export const stepAbout = (m: Manifest): string => STEPS[m.name]?.about ?? firstSentence(m.description);

/** The settings the user can see in a form. */
export const visibleSettings = (m: Manifest): Setting[] => m.settings.filter((s) => s.type !== "path" && !s.hidden);
/** The switch of a step that can be left out. */
export const switchOf = (m: Manifest): Setting | undefined => m.settings.find((s) => s.key === "enabled" && s.type === "bool");

/** The settings that matter most, in the order to show them; the first four of a step that is not known here. The switch is in neither list. */
export function mainSettings(m: Manifest): Setting[] {
  const all = visibleSettings(m).filter((s) => s.key !== "enabled");
  const main = STEPS[m.name]?.main;
  if (!main) return all.slice(0, 4);
  return Object.keys(main).flatMap((key) => all.find((s) => s.key === key) ?? []);
}
export function advancedSettings(m: Manifest): Setting[] {
  const main = mainSettings(m);
  return visibleSettings(m).filter((s) => s.key !== "enabled" && !main.includes(s));
}

function firstSentence(text = ""): string {
  const line = text.split("\n")[0];
  return /^.*?[.!?](?=\s|$)/.exec(line)?.[0] ?? line;
}

/** One line of help, at most 90 characters; "" when there is none that short. The full text is the setting's `help`. */
export function shortHelp(stage: string, s: Setting): string {
  const own = STEPS[stage]?.main[s.key];
  if (own) return own;
  const first = firstSentence(s.help);
  return first.length <= 90 && !isAboutChoice(s, first) ? first : "";
}

// The help of a setting with choices has a line for each: "auto: ...", or "left, right: ..." for two at once.
const choicesOf = (s: Setting, line: string): string[] => {
  const names = /^([^:]{1,60}):/.exec(line)?.[1].split(", ") ?? [];
  return names.length && names.every((n) => s.choices?.map(String).includes(n)) ? names : [];
};
const isAboutChoice = (s: Setting, line: string) => choicesOf(s, line).length > 0;
/** What the help says about one choice, or "". */
export function choiceHelp(s: Setting, value: unknown): string {
  const line = (s.help ?? "").split("\n").find((l) => choicesOf(s, l).includes(String(value)));
  if (!line) return "";
  const text = line.slice(line.indexOf(":") + 1).trim();
  return text[0].toUpperCase() + text.slice(1);
}
/** The help without the lines about single choices. */
export const generalHelp = (s: Setting): string => (s.help ?? "").split("\n").filter((l) => !isAboutChoice(s, l)).join("\n").trim();

const MODELS: Record<string, string> = {
  auto: "Automatic",
  "qwen-image": "Qwen-Image 2.1",
  "moss-image": "MOSS-Image",
  "flux-klein-4b": "FLUX.2 klein 4B",
};
const SIZES: Record<string, string> = { "1024": "1024 pixels", "2048": "2048 pixels", "4096": "4096 pixels", "8192": "8192 pixels" };
const CHOICES: Record<string, Record<string, string>> = {
  "concept.model": MODELS,
  "concept.pose": { auto: "Automatic", neutral: "Neutral", "as described": "As described" },
  "pose.model": MODELS,
  "cutout.model": { auto: "Automatic", ben3: "BEN3", "birefnet-v2": "BiRefNet-V2", birefnet: "BiRefNet" },
  "cutout.glass": { clear: "Clear", tint: "Tinted" },
  "enhance.model": MODELS,
  "enhance.style": { normal: "Normal map", clay: "Clay" },
  "turnaround.model": MODELS,
  "turnaround.front": { drawn: "Drawn", photo: "Your photo" },
  "geometry.rough_model": { trellis2: "TRELLIS.2", pixal3d: "Pixal3D", vecshape: "VecShape" },
  "geometry.detail_model": { "direct3d-v3": "Direct3D-V3", hi3d: "Hi3D" },
  "geometry.steps_to_run": { all: "Rough shape and detail", coarse: "Rough shape only", refine: "Detail only" },
  "texture.painter": { auto: "Automatic", ultratex: "UltraTex", trellis2: "TRELLIS.2" },
  "texture.texture_size": SIZES,
  "texture.unwrap": { auto: "When there are none", always: "Always", never: "Never" },
  "bake.size": SIZES,
  "retopo.method": { auto: "Automatic", lato2_parts: "LATO.2, part by part", lato2: "LATO.2", autoremesher: "AutoRemesher", reduce: "Reduce the detailed mesh" },
  "unwrap.method": { charts: "Charts", foil: "Foil", xatlas: "xatlas" },
  "lowbake.size": SIZES,
  "rig.body": { auto: "Automatic", limbs: "With limbs", limbless: "Without limbs", person: "A person's skeleton" },
  "rig.faces": { auto: "Automatic", forward: "Forward", left: "Left", right: "Right", away: "Away" },
  "rig.bone_names": { mixamo: "Mixamo", ue5: "Unreal Engine", vroid: "VRoid", articulated: "Numbers" },
  "rig.skeleton_style": { articulation: "Detailed", vroid: "Anime avatar", rignet: "Simple" },
  "rig.weights": { full: "Full", int8: "Small" },
  "clothes.motion": { springs: "Springs", nedo: "NeDO simulation" },
  "animate.model": { auto: "Automatic", "hy-motion": "HY-Motion", kimodo: "Kimodo", unimate: "UniMate", library: "Only ready clips" },
  "animate.creatures": { auto: "Automatic", unimate: "UniMate", skip: "No animation" },
  "face.eyes": { auto: "Automatic", parsing: "Face parsing", white: "White of the eye" },
  "parts.rest": { split: "Split it by itself", "one piece": "Leave it in one piece" },
  "export.model": { auto: "Most finished", game: "Game model", detailed: "Detailed model" },
  "export.collision": { none: "None", hulls: "Convex parts", hull: "One hull" },
};
/** A choice in readable words, or the value itself when it is not known here. */
export const choiceName = (stage: string, key: string, value: unknown): string => CHOICES[`${stage}.${key}`]?.[String(value)] ?? String(value);
/** The value of any setting in words: on or off, the choice's name, or the value. */
export function valueName(stage: string, s: Setting, value: unknown): string {
  if (s.type === "bool") return value === true ? "On" : "Off";
  if (value === "" || value === undefined || value === null) return "Default";
  return s.choices ? choiceName(stage, s.key, value) : String(value);
}
