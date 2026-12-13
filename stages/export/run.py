"""Export stage: the finished model in other formats.

* obj  - the textured model as OBJ + MTL + texture files, zipped.
* fbx  - the textured model with its textures embedded, written by Blender
  (found on the PATH, as the Flatpak org.blender.Blender, or named in
  STUDIO_BLENDER).
* stl, 3mf - the shape only, from the full-detail mesh, sized in millimetres
  and standing upright (Z up) for 3D printing.

Runs in the bridge stage's environment (`.venv` is a link to it).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

STAGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE_DIR.parent))
from glblib import accessor, image_bytes, read_glb  # noqa: E402
from stagelib import Stage  # noqa: E402

FORMATS = ("obj", "fbx", "stl", "3mf")


def outputs_of(stage: Stage, name: str) -> dict:
    path = stage.job_dir / name / "result.json"
    return json.loads(path.read_text()).get("outputs", {}) if path.is_file() else {}


def existing(stage: Stage, relative: str | None) -> Path | None:
    path = stage.job_path(relative) if relative else None
    return path if path is not None and path.is_file() else None


def lines(fmt: str, values: np.ndarray) -> bytes:
    out = io.BytesIO()
    np.savetxt(out, values, fmt=fmt)
    return out.getvalue()


def export_obj(stage: Stage, target: Path) -> dict:
    model = existing(stage, outputs_of(stage, "bake").get("mesh")) or existing(stage, outputs_of(stage, "texture").get("mesh"))
    if model is None:
        raise SystemExit("export: there is no textured model to export yet")
    doc, blob = read_glb(model)
    prim = doc["meshes"][0]["primitives"][0]
    attributes = prim["attributes"]
    positions = accessor(doc, blob, attributes["POSITION"])
    faces = accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int64) + 1
    uv = accessor(doc, blob, attributes["TEXCOORD_0"]) if "TEXCOORD_0" in attributes else None
    normals = accessor(doc, blob, attributes["NORMAL"]) if "NORMAL" in attributes else None

    material = doc["materials"][prim["material"]] if "material" in prim else {}
    pbr = material.get("pbrMetallicRoughness", {})
    pictures: dict[str, bytes] = {}
    if "baseColorTexture" in pbr:
        pictures["albedo.png"] = image_bytes(doc, blob, pbr["baseColorTexture"]["index"])
    if "normalTexture" in material:
        pictures["normal.png"] = image_bytes(doc, blob, material["normalTexture"]["index"])
    texture_files = outputs_of(stage, "texture")
    for key in ("roughness", "metallic"):
        found = existing(stage, texture_files.get(key))
        if found is not None:
            pictures[f"{key}.png"] = found.read_bytes()

    mtl = ["newmtl studio", "Ka 1 1 1", "Kd 1 1 1", "Ks 0 0 0", "illum 2"]
    if "albedo.png" in pictures:
        mtl.append("map_Kd albedo.png")
    if "roughness.png" in pictures:
        mtl.append("map_Pr roughness.png")
    if "metallic.png" in pictures:
        mtl.append("map_Pm metallic.png")
    if "normal.png" in pictures:
        mtl += ["map_Bump -bm 1.0 normal.png", "norm normal.png"]

    obj = io.BytesIO()
    obj.write(b"# 3DStudio export. Y up, front +Z. Textures: see model.mtl\nmtllib model.mtl\no model\n")
    obj.write(lines("v %.6f %.6f %.6f", positions))
    if uv is not None:
        obj.write(lines("vt %.6f %.6f", np.column_stack([uv[:, 0], 1.0 - uv[:, 1]])))  # OBJ counts V from the bottom
    if normals is not None:
        obj.write(lines("vn %.5f %.5f %.5f", normals))
    obj.write(b"usemtl studio\ns 1\n")
    corner = "%d" + ("/%d" if uv is not None else "/" if normals is not None else "") + ("/%d" if normals is not None else "")
    repeat = 1 + (uv is not None) + (normals is not None)
    obj.write(lines("f " + " ".join([corner] * 3), np.repeat(faces, repeat, axis=1)))

    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        archive.writestr("model.obj", obj.getvalue())
        archive.writestr("model.mtl", "\n".join(mtl) + "\n")
        for name, data in pictures.items():
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_STORED)  # PNG is already compressed
    return {"faces": int(len(faces)), "textures": sorted(pictures), "from": stage.relative(model)}


def blender_command() -> list[str] | None:
    """How to start Blender here, or None when it is not installed."""
    given = os.environ.get("STUDIO_BLENDER")
    if given:
        return shlex.split(given)
    if shutil.which("blender"):
        return ["blender"]
    if shutil.which("flatpak"):
        found = subprocess.run(["flatpak", "info", "org.blender.Blender"], capture_output=True, timeout=30)
        if found.returncode == 0:
            return ["flatpak", "run", "org.blender.Blender"]
    return None


def export_fbx(stage: Stage, target: Path) -> dict:
    model = existing(stage, outputs_of(stage, "bake").get("mesh")) or existing(stage, outputs_of(stage, "texture").get("mesh"))
    if model is None:
        raise SystemExit("export: there is no textured model to export yet")
    blender = blender_command()
    if blender is None:
        raise SystemExit("export: FBX needs Blender, which was not found. Install it, or set STUDIO_BLENDER to the command that starts it.")
    done = subprocess.run(
        [*blender, "--background", "--factory-startup", "--python", str(STAGE_DIR / "blender_fbx.py"), "--", str(model), str(target)],
        capture_output=True, text=True, timeout=900,
    )
    marker = next((line for line in done.stdout.splitlines() if line.startswith("FBX-OK")), None)
    if done.returncode != 0 or marker is None or not target.is_file():
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
        print(tail, file=sys.stderr)
        raise SystemExit("export: Blender did not write the FBX (details in this stage's log)")
    return {"from": stage.relative(model), "blender": " ".join(blender), "faces": int(marker.split("faces=")[1])}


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
    for old in ("model_obj.zip", "model.fbx", "model.stl", "model.3mf"):
        (stage.out_dir / old).unlink(missing_ok=True)
    if not wanted:
        stage.log("no extra formats asked for")
        stage.finish({}, {"skipped": True})
        return

    outputs: dict[str, str] = {}
    metrics: dict[str, object] = {}
    if "obj" in wanted:
        stage.progress("obj", 0.05, "Writing OBJ and textures")
        path = stage.out_dir / "model_obj.zip"
        metrics["obj"] = export_obj(stage, path)
        outputs["obj"] = stage.relative(path)
    if "fbx" in wanted:
        stage.progress("fbx", 0.25, "Writing FBX with Blender")
        path = stage.out_dir / "model.fbx"
        metrics["fbx"] = export_fbx(stage, path)
        outputs["fbx"] = stage.relative(path)
    if "stl" in wanted or "3mf" in wanted:
        stage.progress("print", 0.4, "Preparing the mesh for printing")
        mesh, info = print_mesh(stage)
        if not info["watertight"]:
            stage.log("the mesh has open edges; most slicers repair this on import")
        metrics["print"] = info
        for fmt in ("stl", "3mf"):
            if fmt in wanted:
                stage.progress("print", 0.8, f"Writing {fmt.upper()}")
                path = stage.out_dir / f"model.{fmt}"
                if fmt == "stl":
                    mesh.export(path, file_type="stl")
                else:
                    write_3mf(path, np.asarray(mesh.vertices), np.asarray(mesh.faces))
                outputs[fmt] = stage.relative(path)
    for key, rel in outputs.items():
        metrics.setdefault("bytes", {})[key] = stage.job_path(rel).stat().st_size
    stage.finish(outputs, metrics)


if __name__ == "__main__":
    main()
