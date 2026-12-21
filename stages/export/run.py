"""Export stage: the finished model in other formats.

* obj  - the model as OBJ + MTL + texture files, zipped.
* fbx  - the model as binary FBX with colour and normal pictures embedded and,
  when the model has them, its skeleton, skin weights and animation clips.
  Written by our own writer (stages/fbxlib.py); nothing else is needed.
* glb  - the model as GLB at its real size, standing on the floor.
* godot, unity, unreal - a zip for that engine: the model in the format and
  size the engine expects, its pictures arranged the engine's way, and a note
  on importing it.
* stl, 3mf - the shape only, from the full-detail mesh, sized in millimetres
  and standing upright (Z up) for 3D printing.
* parts_stl - the pieces made by the parts stage, one STL each, zipped. All in
  one size and where they belong in the whole model.

Which model is exported is the ``model`` setting: the most finished one there
is (animated, then rigged, then the game model, then the detailed model), the
game model or the detailed model.

Runs in the bridge stage's environment (`.venv` is a link to it).
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
sys.path.insert(0, str(STAGE_DIR))
import collision  # noqa: E402
import levels  # noqa: E402
import licences  # noqa: E402
import unity  # noqa: E402
from character import UNREAL_NAMES, Character, resized_glb  # noqa: E402
from bakelib import smooth_normals  # noqa: E402
from fbxlib import write_fbx  # noqa: E402
from stagelib import Stage  # noqa: E402

PRINT = ("stl", "3mf")
SHAPES = (*PRINT, "parts_stl")  # made from meshes of their own, not from the chosen model
ENGINES = ("godot", "unity", "unreal")
WITH_EXTRAS = ("fbx", "glb", *ENGINES)  # the formats that carry levels of detail or collision shapes
FORMATS = ("obj", "fbx", "glb", *SHAPES, *ENGINES)
FILES = {"obj": "model_obj.zip", "fbx": "model.fbx", "glb": "model.glb", "stl": "model.stl", "3mf": "model.3mf", "parts_stl": "parts_stl.zip",
         "godot": "character_godot.zip", "unity": "character_unity.zip", "unreal": "character_unreal.zip"}
# The stages whose model can be exported, most finished first, and what each adds.
SOURCES = (("face", "face"), ("animate", "animated"), ("hair", "rigged"), ("clothes", "rigged"), ("rig", "rigged"), ("lowbake", "game"), ("bake", "detailed"), ("texture", "detailed"))


def outputs_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    return json.loads(path.read_text()).get("outputs", {}) if path.is_file() else {}


def metrics_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    return json.loads(path.read_text()).get("metrics", {}) if path.is_file() else {}


def existing(stage: Stage, relative: str | None) -> Path | None:
    path = stage.job_path(relative) if relative else None
    return path if path is not None and path.is_file() else None


def about(stage: Stage) -> dict:
    """What a GLB says about itself in its `asset` block."""
    models = licences.models_of(stage.job_dir)
    return {"commercialUse": licences.verdict(models),
            "models": [{"title": m["title"], "licence": m["licence"], "url": m["url"]} for m in models]}


def lines(fmt: str, values: np.ndarray) -> bytes:
    out = io.BytesIO()
    np.savetxt(out, values, fmt=fmt)
    return out.getvalue()


def chosen_model(stage: Stage) -> tuple[Path, str]:
    """The model to export and what it is: animated, rigged, game or detailed. An animated or rigged model comes
    from the face stage when that has given it face shapes."""
    which = str(stage.params["model"])
    for name, kind in SOURCES:
        if (which == "detailed") != (kind == "detailed") and which != "auto":
            continue
        found = existing(stage, outputs_of(stage, name).get("mesh"))
        if found is not None:
            # the face stage's model is the animated or the rigged one with face shapes added
            return found, metrics_of(stage, name).get("kind", "animated") if kind == "face" else kind
    if which == "game":
        raise SystemExit("export: this job has no game model; turn on the low-poly mesh and run it, or export the detailed model")
    raise SystemExit("export: there is no textured model to export yet")


def extension(data: bytes) -> str:
    return ".jpg" if data[:2] == b"\xff\xd8" else ".png"


def channels(character: Character) -> dict[str, "Image.Image"]:  # noqa: F821
    """Occlusion (when the model has it), roughness and metallic as separate grey pictures."""
    from PIL import Image

    if "orm" not in character.pictures:
        return {}
    red, green, blue = Image.open(io.BytesIO(character.pictures["orm"])).convert("RGB").split()
    return {**({"occlusion": red} if character.has_occlusion else {}), "roughness": green, "metallic": blue}


def png(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", compress_level=6)
    return out.getvalue()


def export_obj(character: Character, target: Path) -> dict:
    faces = character.faces + 1
    uv, normals = character.uv, character.normals
    pictures = {f"{key}{extension(character.pictures[key])}": character.pictures[key] for key in ("albedo", "normal") if key in character.pictures}
    pictures.update({f"{key}.png": png(image) for key, image in channels(character).items()})
    names = {Path(name).stem: name for name in pictures}

    mtl = ["newmtl anazurie", "Ka 1 1 1", "Kd 1 1 1", "Ks 0 0 0", "illum 2"]
    if "albedo" in names:
        mtl.append(f"map_Kd {names['albedo']}")
    if "roughness" in names:
        mtl.append("map_Pr roughness.png")
    if "metallic" in names:
        mtl.append("map_Pm metallic.png")
    if "occlusion" in names:
        mtl.append("map_Ka occlusion.png")
    if "normal" in names:
        mtl += [f"map_Bump -bm 1.0 {names['normal']}", f"norm {names['normal']}"]

    obj = io.BytesIO()
    obj.write(b"# Anazurie export. Y up, front +Z. Textures: see model.mtl\nmtllib model.mtl\no model\n")
    obj.write(lines("v %.6f %.6f %.6f", character.positions))
    if uv is not None:
        obj.write(lines("vt %.6f %.6f", np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])))  # OBJ counts V from the bottom
    if normals is not None:
        obj.write(lines("vn %.5f %.5f %.5f", normals))
    obj.write(b"usemtl anazurie\ns 1\n")
    corner = "%d" + ("/%d" if uv is not None else "/" if normals is not None else "") + ("/%d" if normals is not None else "")
    repeat = 1 + (uv is not None) + (normals is not None)
    obj.write(lines("f " + " ".join([corner] * 3), np.repeat(faces, repeat, axis=1)))

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.writestr(zipfile.ZipInfo("model.obj"), obj.getvalue(), zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("model.mtl"), "\n".join(mtl) + "\n", zipfile.ZIP_DEFLATED)
        for name, data in pictures.items():
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_STORED)  # PNG is already compressed
    return {"faces": int(len(faces)), "textures": sorted(pictures)}


def sizing(character: Character, height_m: float) -> tuple[float, np.ndarray]:
    """What turns the model's own units into metres at the height asked for, standing on the floor: the factor and
    the move to make first."""
    low, tall = float(character.positions[:, 1].min()), float(np.ptp(character.positions[:, 1]))
    return height_m / max(tall, 1e-9), np.array([0.0, -low, 0.0])


def combined(character: Character) -> dict:
    """The mesh as the FBX writer takes it: the glass, if any, joins it as its second material, its faces after the model's."""
    mesh = {"name": character.name, "positions": character.positions, "faces": character.faces, "normals": character.normals,
            "tangents": character.tangents, "uv": character.uv, "weights": character.weights if character.bones else None,
            "morphs": dict(character.morphs), "morph_normals": dict(character.morph_normals)}
    glass = character.glass
    if glass:
        count = len(glass["positions"])
        for key in ("morphs", "morph_normals"):
            mesh[key] = {name: np.concatenate([delta, np.zeros((count, 3))]) for name, delta in mesh[key].items()}
        mesh["positions"] = np.concatenate([character.positions, glass["positions"]])
        mesh["faces"] = np.concatenate([character.faces, glass["faces"] + len(character.positions)])
        mesh["normals"] = np.concatenate([character.normals, glass["normals"]]) if character.normals is not None else None
        mesh["tangents"] = np.concatenate([character.tangents, np.tile([1.0, 0.0, 0.0, 1.0], (count, 1))]) if character.tangents is not None else None
        mesh["uv"] = np.concatenate([character.uv, glass["uv"]]) if character.uv is not None else None
        if mesh["weights"] is not None:
            held = np.zeros((count, character.weights.shape[1]))
            if glass["bone"] is not None and character.weights.shape[1]:
                held[:, glass["bone"]] = 1.0
            mesh["weights"] = np.concatenate([character.weights, held])
        mesh["glass"] = len(character.faces)
    return mesh


def fbx_file(character: Character, target: Path, pictures: dict, lighter: list | None = None, shapes: list | None = None,
             group: bool = True) -> dict:
    """Write the character, which must already be in centimetres. ``pictures``: FBX slot -> (file name, bytes or None).
    ``lighter``: its levels of detail (export/levels.py copies, in the same units), under a level-of-detail group when
    ``group`` (Unreal), else side by side named <name>_LOD0, _LOD1 and on (Unity). ``shapes``: collision shapes
    [(positions, faces)] in the same units, named UCX_<mesh>_01 and on as Unreal expects."""
    main = combined(character)
    lighter = lighter or []
    if lighter:
        main["name"] = f"{character.name}_LOD0"
    more = [{**combined(copy), "lod": True} for copy in lighter]
    more += [{"name": f"UCX_{main['name']}_{k:02d}", "positions": positions, "faces": faces, "normals": smooth_normals(positions, faces),
              "material": False} for k, (positions, faces) in enumerate(shapes or [], 1)]
    bones = None
    if character.bones:
        bones = {"names": character.bones, "parents": character.parents, "local": character.local, "bind": character.bind,
                 "weights": main["weights"]}
    glass = character.glass
    write_fbx(target, positions=main["positions"], faces=main["faces"], normals=main["normals"], tangents=main["tangents"], uv=main["uv"],
              name=main["name"], colour=character.colour, pictures=pictures, bones=bones, clips=character.clips,
              glass={"colour": glass["colour"], "first_face": main["glass"]} if glass else None, more=more,
              lod_group=character.name if lighter and group else None, material_name=character.name,
              morphs=main["morphs"], morph_normals=main["morph_normals"])
    info = {"faces": int(len(character.faces)), "bones": len(character.bones), "clips": [clip["name"] for clip in character.clips],
            "glass": bool(glass)}
    if character.morphs:
        info["face_shapes"] = len(character.morphs)
    if lighter:
        info["levels"] = [int(len(copy.faces)) for copy in lighter]
    if shapes:
        info["collision_shapes"] = len(shapes)
    return info


class Extras:
    """Levels of detail and collision shapes for the model being exported, worked out once in the model's own space
    and handed to each format."""

    def __init__(self, planned: list | None = None, shapes: list | None = None) -> None:
        self.planned = planned or []
        self.shapes = shapes or []  # [(positions, faces)]

    def lighter(self, character: Character) -> list:
        return levels.copies(character, self.planned)

    def placed(self, factor: float, shift: np.ndarray) -> list:
        """The collision shapes at the size and place the model is written at."""
        return [((positions + shift) * factor, faces) for positions, faces in self.shapes]


def extras_for(stage: Stage, model: Path, kind: str) -> tuple[Extras, dict]:
    count = int(stage.params["lods"])
    wanted = str(stage.params["collision"])
    character = Character(model)
    planned, shapes, info = [], [], {}
    if count:
        planned = levels.plan(character, count)
        info["levels"] = [entry for _, _, entry in planned]
        stage.log("levels of detail: " + ", ".join(f"{entry['faces']:,} triangles" for entry in info["levels"]))
    if wanted != "none":
        if character.bones:
            info["collision"] = {"skipped": "the model has a skeleton"}
            stage.log("no collision shapes: a model with a skeleton gets its collision from the engine (a capsule, or Unreal's Physics Asset)")
        else:
            parts = None
            if wanted == "hulls":
                parts = existing(stage, outputs_of(stage, "parts").get("game_mesh" if kind == "game" else "mesh"))
            pieces = collision.pieces_of(character, parts)
            shapes, made = collision.hulls(pieces, int(stage.params["hulls"]) if wanted == "hulls" else 1)
            info["collision"] = made
            stage.log(f"collision: {made['hulls']} convex hulls" + (f" over {made['parts']} parts" if made["parts"] > 1 else ""))
    return Extras(planned, shapes), info


def export_fbx(model: Path, target: Path, height_m: float, extras: Extras | None = None) -> dict:
    extras = extras or Extras()
    character = Character(model)
    factor, shift = sizing(character, height_m)
    character.resize(factor * 100.0, shift)
    slots = {"DiffuseColor": "albedo", "NormalMap": "normal"}
    pictures = {slot: (key + extension(character.pictures[key]), character.pictures[key]) for slot, key in slots.items() if key in character.pictures}
    return fbx_file(character, target, pictures, extras.lighter(character), extras.placed(factor * 100.0, shift))


def looping(stage: Stage, kind: str) -> list[str]:
    if kind != "animated":
        return []
    return [name for name, clip in metrics_of(stage, "animate").get("clips", {}).items() if clip.get("looped")]


UNTRIED = ("These steps follow {engine}'s documentation. They have not been tried in {engine} itself yet, so a menu may be named a little "
           "differently.")


def package(stage: Stage, engine: str, model: Path, kind: str, target: Path, height_m: float, extras: Extras | None = None) -> dict:
    """A zip for one engine: the model the way that engine reads it best, its pictures, and a note on importing."""
    from PIL import Image, ImageChops

    extras = extras or Extras()
    character = Character(model)
    factor, shift = sizing(character, height_m)
    loops = looping(stage, kind)
    person = metrics_of(stage, "rig").get("humanoid") is True
    files: dict[str, bytes] = {}
    info: dict[str, object] = {}
    work = stage.out_dir / f"_{engine}"
    title = {"animated": "Animated character", "rigged": "Rigged character", "game": "Game model", "detailed": "Detailed model"}[kind]
    steps: list[str] = []

    def holds() -> str:
        text = "the mesh"
        if character.bones:
            text += f", a skeleton of {len(character.bones)} bones and its skin weights"
        if character.morphs:
            text += f", {len(character.morphs)} face shapes with ARKit's names (eyeBlinkLeft, jawOpen, mouthSmileLeft and the rest)"
        if character.clips:
            text += f", and {len(character.clips)} animation clips ({', '.join(clip['name'] for clip in character.clips)})"
        return text

    if engine == "godot":
        renamed = {name: f"{name}-loop" for name in loops}
        shapes = [(f"collision_{k:02d}-convcolonly", positions, faces) for k, (positions, faces) in enumerate(extras.shapes, 1)]
        resized_glb(model, work, factor, shift, clip_names=renamed, about=about(stage), shapes=shapes)
        files["character.glb"] = work.read_bytes()
        work.unlink()
        info["loop_names"] = sorted(renamed.values())
        head = [f"{title} for Godot 4", "",
                f"character.glb holds {holds()}, with its pictures inside. It is {height_m:g} m tall, in metres, Y up, standing on the floor."]
        steps.append("Copy character.glb into your project folder. Godot imports it by itself.")
        if loops:
            steps.append(f"The clips that repeat ({', '.join(loops)}) are named with -loop at the end, which makes Godot's importer set them to loop.")
        if character.bones and person:
            steps.append("To use animations made for other characters: double-click the file, pick the Skeleton3D node, and under "
                         "Retarget set Bone Map to a new BoneMap with the profile SkeletonProfileHumanoid.")
        if shapes:
            steps.append(f"The {len(shapes)} convex collision shapes (nodes ending in -convcolonly) become a StaticBody3D with a "
                         "CollisionShape3D each, and are not drawn.")
        if character.morphs:
            steps.append(f"The {len(character.morphs)} face shapes are blend shapes of the mesh, named as Apple's ARKit names them, so "
                         "face-capture tools that speak ARKit can drive them. The blinks and mouth movement in the clips play by themselves.")
        if extras.planned:
            steps.append("Godot makes its own levels of detail when it imports a mesh, so none are included.")
    else:
        character.resize(factor * 100.0, shift)
        parts = channels(character)
        pictures: dict[str, tuple[str, None]] = {}
        if "albedo" in character.pictures:
            albedo = "albedo" + extension(character.pictures["albedo"])
            files[albedo] = character.pictures["albedo"]
            pictures["DiffuseColor"] = (albedo, None)
        normal = Image.open(io.BytesIO(character.pictures["normal"])).convert("RGB") if "normal" in character.pictures else None
        if engine == "unity":
            head = [f"{title} for Unity", "",
                    f"character.fbx holds {holds()}. It is {height_m:g} m tall (the file is in centimetres, which Unity converts), Y up, "
                    "standing on the floor. The pictures lie beside it. The import was checked in Unity 6.6 with URP."]
            steps.append("Copy every file of this folder into one folder under Assets, all at once, with the .meta files: they hold the import "
                         "settings, so Unity reads the normals and the pictures the right way" +
                         (" and knows which bone is which" if character.bones and person else "") + ". Keep the name character.fbx.")
            if normal is not None:
                files["normal.png"] = character.pictures["normal"] if extension(character.pictures["normal"]) == ".png" else png(normal)
                pictures["NormalMap"] = ("normal.png", None)
                steps.append("Unity makes a material with the colour and normal pictures.")
            steps.append("Select character.fbx. On the Materials tab press Extract Materials, so the material can be changed.")
            if parts:
                # Unity's standard materials read metallic from red and smoothness (the opposite of roughness) from alpha, and
                # occlusion from green, so one picture serves them and HDRP's mask map.
                metal, smooth = parts["metallic"], ImageChops.invert(parts["roughness"])
                files["metallic_smoothness.png"] = png(Image.merge("RGBA", (metal, parts.get("occlusion") or Image.new("L", metal.size, 255), Image.new("L", metal.size, 0), smooth)))
                step = ("In the material, set Metallic Map to metallic_smoothness.png (metallic in red, occlusion in green, smoothness in alpha; "
                        "in HDRP it is the Mask Map), and the Smoothness slider below it to 1")
                if "occlusion" in parts:
                    files["occlusion.png"] = png(parts["occlusion"])
                    step += ". Set Occlusion Map to occlusion.png"
                steps.append(step + ".")
            steps.append("If small holes show, at a collar or in glasses, set Render Face to Both in the material.")
            if character.bones and person:
                if unity.human_bones(character.bones):
                    step = "The character is already set to Humanoid, so animations made for other humanoid characters fit. On the Rig tab press Configure"
                else:
                    step = ("On the Rig tab set Animation Type to Humanoid and press Apply, so animations made for other humanoid characters fit. "
                            "Then press Configure, check that Unity matched the bones rightly")
                steps.append(step + ", and under Pose choose Enforce T-Pose and press Apply: the character was not modelled in one.")
            elif character.bones:
                steps.append("On the Rig tab leave Animation Type at Generic. This skeleton is not that of an upright person, so Humanoid does not work.")
            if loops:
                steps.append(f"On the Animation tab tick Loop Time for the clips that repeat: {', '.join(loops)}.")
            if character.morphs:
                steps.append(f"The {len(character.morphs)} face shapes are blend shapes on the Skinned Mesh Renderer, named as Apple's ARKit "
                             "names them, so face-capture tools that speak ARKit can drive them. The blinks and mouth movement in the clips "
                             "play by themselves.")
        else:
            if character.bones:
                info["bones_renamed"] = character.rename(UNREAL_NAMES)
                character.add_root()
            head = [f"{title} for Unreal Engine 5", "",
                    f"character.fbx holds {holds()}. It is {height_m:g} m tall, in centimetres, Y up (Unreal turns it upright on import), "
                    "standing on the floor. The pictures lie beside it.", "", UNTRIED.format(engine="Unreal")]
            step = "Drag every file of this folder into the Content Browser."
            if character.bones:
                step += " For character.fbx tick Skeletal Mesh" + (" and Import Animations." if character.clips else ".")
            step += " Set Normal Import Method to Import Normals and Tangents: the normal map was made for the ones in the file."
            if character.morphs:
                step += (f" Tick Import Morph Targets: the face has {len(character.morphs)} shapes, named as Apple's ARKit names them, "
                         "and the clips' blinks and mouth movement come with them as curves.")
            steps.append(step)
            wiring = ["albedo to Base Color"] if "albedo" in character.pictures else []
            if normal is not None:
                # Unreal reads the green channel of a normal map the other way up.
                red, green, blue = normal.split()
                files["normal_directx.png"] = png(Image.merge("RGB", (red, ImageChops.invert(green), blue)))
                pictures["NormalMap"] = ("normal_directx.png", None)
                wiring.append("normal_directx to Normal (its green channel is already flipped for Unreal)")
            if parts:
                occlusion = parts.get("occlusion") or Image.new("L", parts["roughness"].size, 255)
                files["orm.png"] = png(Image.merge("RGB", (occlusion, parts["roughness"], parts["metallic"])))
                wiring.append("from orm, red to Ambient Occlusion, green to Roughness and blue to Metallic")
                steps.append("Open orm and turn sRGB off.")
            if wiring:
                steps.append("In the material, connect " + "; ".join(wiring) + ". If small holes show, at a collar or in glasses, tick Two Sided.")
            if character.bones and person:
                steps.append("The bones the Unreal mannequin also has carry its names, under a bone called root, so the engine's retargeting "
                             "tools can match them. The bones do not point the way the mannequin's do, so its animations need retargeting, not copying.")
            if loops:
                steps.append(f"Turn on Loop where you use the clips that repeat: {', '.join(loops)}.")
        if character.glass:
            steps.append("The glass is a second material, called glass. FBX cannot say that it is see-through, so set that by hand: "
                         + ("in Unity, its Surface Type to Transparent and its Base Map alpha to about 0.35." if engine == "unity" else
                            "in Unreal, its Blend Mode to Translucent and its Opacity to about 0.35."))
        lighter, shapes = extras.lighter(character), extras.placed(factor * 100.0, shift)
        if engine == "unity":
            info.update(fbx_file(character, work, pictures, lighter, group=False))
            if lighter:
                steps.append(f"The model comes with {len(lighter)} lighter copies, named _LOD1 and on, which Unity puts in a LOD Group by itself.")
            if shapes:
                # Unity reads no collision shapes from a model file, so they come as meshes of their own.
                hulls = stage.out_dir / "_collision.fbx"
                write_fbx(hulls, positions=shapes[0][0], faces=shapes[0][1], normals=smooth_normals(*shapes[0]), name="collision_01",
                          more=[{"name": f"collision_{k:02d}", "positions": positions, "faces": faces,
                                 "normals": smooth_normals(positions, faces), "material": False}
                                for k, (positions, faces) in enumerate(shapes[1:], 2)])
                files["collision.fbx"] = hulls.read_bytes()
                hulls.unlink()
                info["collision_shapes"] = len(shapes)
                steps.append(f"collision.fbx holds {len(shapes)} convex shapes that together cover the model. For each, add a Mesh Collider "
                             "to the character with that mesh and Convex ticked.")
        else:
            info.update(fbx_file(character, work, pictures, lighter, shapes))
            if lighter:
                steps.append(f"Tick Import Mesh LODs: the model comes with {len(lighter)} lighter copies in a LOD group, each with about "
                             "half the triangles of the one before.")
            if shapes:
                steps.append(f"The {len(shapes)} meshes named UCX_ are convex collision shapes; Unreal uses them as the mesh's collision "
                             "and does not draw them. Turn Auto Generate Collision off.")
        files["character.fbx"] = work.read_bytes()
        if engine == "unity":
            job = stage.out_dir.parent.name
            for name in ("normal.png", "metallic_smoothness.png", "occlusion.png"):
                if name in files:
                    files[f"{name}.meta"] = unity.picture_meta(f"{job}/{name}", normal=name == "normal.png")
            meshes = [f"{character.name}_LOD{k}" for k in range(len(lighter) + 1)] if lighter else [character.name]
            files["character.fbx.meta"] = unity.model_meta(f"{job}/character.fbx", character, unity.human_bones(character.bones) if person else {},
                                                            meshes=meshes)
        work.unlink()

    note = "\n".join([*head, "", *[f"{k}. {step}" for k, step in enumerate(steps, 1)]]) + "\n"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for name, data in files.items():
            stored = zipfile.ZIP_STORED if name.endswith((".png", ".jpg")) else zipfile.ZIP_DEFLATED
            archive.writestr(zipfile.ZipInfo(name), data, stored)
        archive.writestr(zipfile.ZipInfo("README.txt"), note, zipfile.ZIP_DEFLATED)
    return {**info, "files": sorted([*files, "README.txt"])}


def print_mesh(stage: Stage):
    """The shape for printing: full detail where it still exists, reduced, cleaned, upright, in millimetres."""
    import trimesh

    spec = importlib.util.spec_from_file_location("bridge_run", STAGE_DIR.parent / "bridge" / "run.py")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    bridge_out = outputs_of(stage, "bridge")
    source = existing(stage, bridge_out.get("raw_mesh")) or existing(stage, bridge_out.get("mesh"))
    if source is None:
        raise SystemExit("export: there is no mesh to export yet")
    mesh = bridge.load_mesh(source)
    mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    target = int(stage.params["print_faces"])
    if len(mesh.faces) > target:
        v, f = bridge.reduce_faces(np.asarray(mesh.vertices), np.asarray(mesh.faces), target)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh, _ = bridge.drop_small_parts(mesh, 0.001)
    mesh.remove_unreferenced_vertices()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])  # Y up -> Z up
    v -= [*(v[:, :2].min(axis=0) + v[:, :2].max(axis=0)) / 2.0, v[:, 2].min()]  # centred, standing on the bed
    v *= float(stage.params["print_size_mm"]) / float((v.max(axis=0) - v.min(axis=0)).max())
    made = trimesh.Trimesh(vertices=v, faces=np.asarray(mesh.faces), process=False)
    info = {"faces": int(len(made.faces)), "watertight": bool(made.is_watertight), "from": stage.relative(source),
            "size_mm": [round(float(x), 1) for x in made.extents]}
    return made, info


def export_parts(stage: Stage, target: Path) -> dict:
    """One STL per piece of the parts stage, in millimetres, Z up, together as large as the print size asks for."""
    import trimesh
    from glblib import accessor, read_glb

    source = existing(stage, outputs_of(stage, "parts").get("mesh"))
    if source is None:
        raise SystemExit("export: this job has no separate parts; turn on Split into parts and run that step first")
    doc, blob = read_glb(source)
    pieces: list[tuple[str, np.ndarray, np.ndarray]] = []
    for node in doc["nodes"]:
        points, faces, start = [], [], 0
        for primitive in doc["meshes"][node["mesh"]]["primitives"]:  # the surface, then the filled cuts
            p = accessor(doc, blob, primitive["attributes"]["POSITION"])
            points.append(p)
            faces.append(accessor(doc, blob, primitive["indices"]).reshape(-1, 3).astype(np.int64) + start)
            start += len(p)
        places, at = np.unique(np.vstack(points), axis=0, return_inverse=True)
        pieces.append((node["name"], places.astype(np.float64), at.reshape(-1)[np.vstack(faces)]))
    low = np.min([p.min(axis=0) for _, p, _ in pieces], axis=0)
    high = np.max([p.max(axis=0) for _, p, _ in pieces], axis=0)
    factor = float(stage.params["print_size_mm"]) / float((high - low).max())
    origin = np.array([(low[0] + high[0]) / 2.0, low[1], (low[2] + high[2]) / 2.0])
    report = {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for name, p, f in pieces:
            p = (p - origin) * factor
            mesh = trimesh.Trimesh(vertices=np.column_stack([p[:, 0], -p[:, 2], p[:, 1]]), faces=f, process=False)  # Y up -> Z up
            archive.writestr(zipfile.ZipInfo(f"{name}.stl"), mesh.export(file_type="stl"), zipfile.ZIP_DEFLATED)
            # Closed: no edge at which the surface ends. trimesh's own test also fails pieces that touch themselves.
            edges = np.unique(np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)[1]
            report[name] = {"faces": int(len(f)), "closed": bool((edges % 2 == 0).all()), "size_mm": [round(float(x), 1) for x in mesh.extents]}
    return report


def write_3mf(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """A minimal 3MF: one object, in millimetres."""
    model = io.BytesIO()
    model.write(
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        b'<resources><object id="1" type="model"><mesh><vertices>\n'
    )
    model.write(lines('<vertex x="%.4f" y="%.4f" z="%.4f"/>', vertices))
    model.write(b"</vertices><triangles>\n")
    model.write(lines('<triangle v1="%d" v2="%d" v3="%d"/>', faces))
    model.write(b'</triangles></mesh></object></resources>\n<build><item objectid="1"/></build>\n</model>\n')
    types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>\n'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>\n"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.writestr("[Content_Types].xml", types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("3D/3dmodel.model", model.getvalue())


def main() -> None:
    stage = Stage(STAGE_DIR)
    wanted = [f.strip().lower() for f in str(stage.params["formats"] or "").replace(";", ",").split(",") if f.strip()]
    unknown = sorted(set(wanted) - set(FORMATS))
    if unknown:
        raise SystemExit(f"export: unknown format {', '.join(unknown)}; choose from {', '.join(FORMATS)}")
    for old in (*FILES.values(), licences.FILE):
        (stage.out_dir / old).unlink(missing_ok=True)
    if not wanted:
        stage.log("no extra formats asked for")
        stage.finish({}, {"skipped": True})
        return

    outputs: dict[str, str] = {}
    metrics: dict[str, object] = {}
    height = float(stage.params["height_m"])
    extras = Extras()
    if set(wanted) - set(SHAPES):
        model, kind = chosen_model(stage)
        metrics["model"] = {"from": stage.relative(model), "kind": kind}
        stage.log(f"exporting the {kind} model, {stage.relative(model)}")
        if set(wanted) & set(WITH_EXTRAS):
            stage.progress("extras", 0.03, "Making levels of detail and collision shapes")
            extras, info = extras_for(stage, model, kind)
            metrics.update(info)
    done = 0

    def start(fmt: str, message: str) -> Path:
        stage.progress(fmt, 0.05 + 0.9 * done / len(wanted), message)
        outputs[fmt] = stage.relative(stage.out_dir / FILES[fmt])
        return stage.out_dir / FILES[fmt]

    if "obj" in wanted:
        metrics["obj"] = export_obj(Character(model), start("obj", "Writing OBJ and textures"))
        done += 1
    if "fbx" in wanted:
        metrics["fbx"] = export_fbx(model, start("fbx", "Writing FBX"), height, extras)
        done += 1
    if "glb" in wanted:
        target = start("glb", "Writing GLB")
        character = Character(model)
        resized_glb(model, target, *sizing(character, height), about=about(stage), levels=[(used, faces) for used, faces, _ in extras.planned])
        metrics["glb"] = {"faces": int(len(character.faces)), "bones": len(character.bones), "clips": [c["name"] for c in character.clips]}
        if extras.planned:
            metrics["glb"]["levels"] = [entry["faces"] for _, _, entry in extras.planned]
        done += 1
    for engine in ENGINES:
        if engine in wanted:
            metrics[engine] = package(stage, engine, model, kind, start(engine, f"Packing for {engine.capitalize()}"), height, extras)
            done += 1
    if set(wanted) & set(PRINT):
        stage.progress("print", 0.05 + 0.9 * done / len(wanted), "Preparing the mesh for printing")
        mesh, info = print_mesh(stage)
        if not info["watertight"]:
            stage.log("the mesh has open edges; most slicers repair this on import")
        metrics["print"] = info
        for fmt in PRINT:
            if fmt in wanted:
                path = start(fmt, f"Writing {fmt.upper()}")
                if fmt == "stl":
                    mesh.export(path, file_type="stl")
                else:
                    write_3mf(path, np.asarray(mesh.vertices), np.asarray(mesh.faces))
                done += 1
    if "parts_stl" in wanted:
        metrics["parts_stl"] = export_parts(stage, start("parts_stl", "Writing one STL per part"))
        done += 1
    if set(wanted) - set(SHAPES):
        metrics["height_m"] = height
    models = licences.models_of(stage.job_dir)
    note = licences.text(models)
    metrics["commercial_use"] = licences.verdict(models)
    for rel in outputs.values():
        path = stage.job_path(rel)
        if path.suffix == ".zip":
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr(zipfile.ZipInfo(licences.FILE), note, zipfile.ZIP_DEFLATED)
    outputs["licences"] = stage.relative(stage.out_dir / licences.FILE)
    stage.job_path(outputs["licences"]).write_text(note)
    for key, rel in outputs.items():
        metrics.setdefault("bytes", {})[key] = stage.job_path(rel).stat().st_size
    stage.finish(outputs, metrics)


if __name__ == "__main__":
    main()
