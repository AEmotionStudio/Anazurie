"""Ready-made clips from the Mesh2Motion library (CC0), turned into motion the stage fits like that of a motion model.

The library's animals have skeletons of their own, kept whole; beasts.py carries their motion onto the model.
The library's people share one skeleton whose 22 main bones carry Unreal's names, in the stage's own order. Each clip
is a GLB of that skeleton, its data packed with EXT_meshopt_compression. scripts/setup-library.sh unpacks each one
once, with this file, into the same .npz the Kimodo script writes (see kimodo_motion.py): world, at, rest, sole, at
30 frames a second. The stage itself reads only those, and needs no unpacking.

    library.py <folder with the GLB clips> <folder for the .npz files> [--animal]   (needs the meshoptimizer package)"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from glblib import COMPONENTS, DTYPES, read_glb  # noqa: E402
from riglib import BONES, node_matrix  # noqa: E402

FOLDER = Path(__file__).resolve().parent / "vendor" / "mesh2motion"
SOURCE = "Mesh2Motion library"
FPS = 30
JOINTS = BONES["ue5"]


# Mesh2Motion's skeletons of animals, which beasts.py fits to any body, and the kind of body each is made for.
ANIMALS = {"fox": "four-legged", "horse": "four-legged", "bird": "bird", "dragon": "dragon", "kaiju": "two-legged beast",
           "shark": "fish", "snake": "snake", "spider": "spider"}
# Clips of these skeletons that repeat, though the library does not mark them so.
REPEATING = re.compile(r"^(walk|trot|run|gallop|idle|sneak|swim|swim horizontal|fly flap|flap|glide|fly glide|side winding)$", re.IGNORECASE)


def catalogue(folder: Path = FOLDER) -> list[dict]:
    """The clips: name (an animal's begins with its skeleton, as in "fox/Walk"), kind ("person" or "four-legged"), file,
    tags, whether it loops and whether it travels, and seconds."""
    path = folder / "manifest.json"
    if not path.is_file():
        return []
    rigs = json.loads(path.read_text())["rigs"]
    out = []
    for skeleton in ("human", *ANIMALS):
        for a in rigs.get(skeleton, {}).get("animations", []):
            if a["name"].lower().replace("_", " ") == "rest pose" or (skeleton != "human" and not (folder / "clips" / skeleton).is_dir()):
                continue
            animal = skeleton != "human"
            out.append({"name": f"{skeleton}/{a['name']}" if animal else a["name"], "kind": ANIMALS.get(skeleton, "person"),
                        "file": a["file"].removeprefix("human/animations/").replace("/animations/", "/"),
                        "tags": [t for t in a["tags"] if t != "quaternius"], "loop": a["loop"] or bool(animal and REPEATING.match(a["name"])),
                        "travels": a["root_motion"], "seconds": a["duration"]})
    return out


def wanted(text: str) -> list[str]:
    """Clip names from the setting: separated by semicolons."""
    return [name.strip() for name in text.split(";") if name.strip()]


def picked(names: list[str], taken: set[str], folder: Path = FOLDER) -> list[dict]:
    """The catalogue entries of these clips, each with the name it gets in the model (`as`), unlike any in `taken`."""
    clips = catalogue(folder)
    if not clips:
        raise SystemExit("animate: the clip library is not set up; run `scripts/studio.sh models` and choose the Mesh2Motion clips")
    by_name = {clip["name"].lower(): clip for clip in clips}
    unknown = [name for name in names if name.lower() not in by_name]
    if unknown:
        raise SystemExit(f"animate: the clip library has no clip called {', '.join(unknown)}")
    out, taken = [], set(taken)
    for name in dict.fromkeys(name.lower() for name in names):
        clip = dict(by_name[name.lower()])
        shown = re.sub(r"[^A-Za-z0-9 _-]+", "", clip["name"].split("/")[-1]).strip()[:32] or "Clip"
        base, n = shown, 1
        while shown.lower() in taken:
            n += 1
            shown = f"{base} {n}"
        taken.add(shown.lower())
        out.append({**clip, "as": shown, "path": folder / "clips" / Path(clip["file"]).with_suffix(".npz")})
    return out


def write(clips: list[dict], folder: Path) -> list[Path]:
    """Each clip's motion, copied into a fresh folder of the job."""
    import shutil

    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    files = []
    for i, clip in enumerate(clips):
        if not clip["path"].is_file():
            raise SystemExit(f"animate: the clip library misses {clip['file']}; run `scripts/setup-library.sh` again")
        files.append(folder / f"clip{i:02d}.npz")
        shutil.copyfile(clip["path"], files[-1])
    return files


def round_trip(turns: np.ndarray, root: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A looping clip whose last frame leads back to its first, with that first frame put at the end as well, as the
    stage's loops have it. Most of the library's loops are made so; a few end on their first frame already."""
    step = float(np.median(np.abs(np.diff(turns, axis=0)).max(axis=(1, 2, 3))))
    if np.abs(turns[-1] - turns[0]).max() < 0.5 * step:
        return turns, root
    # ``root``: the hips' place [frames, 3], or every joint's [frames, joints, 3]. One more step forward, at the first height.
    ahead = (root[-1] + (root[-1] - root[-2]) - root[0]) * [1.0, 0.0, 1.0]
    return np.concatenate([turns, turns[:1]]), np.concatenate([root, (root[0] + ahead)[None]])


def unpacked(path: Path) -> tuple[dict, bytes]:
    """The GLB with its packed buffer views unpacked into one plain buffer."""
    doc, blob = read_glb(path)
    out, views = bytearray(), []
    for view in doc["bufferViews"]:
        packed = view.get("extensions", {}).get("EXT_meshopt_compression")
        if packed:
            import meshoptimizer  # only scripts/setup-library.sh unpacks; the stage reads the result

            start = packed.get("byteOffset", 0)
            data = blob[start:start + packed["byteLength"]]
            count, stride = packed["count"], packed["byteStride"]
            if packed["mode"] != "ATTRIBUTES":
                raise SystemExit(f"animate: unexpected packing in the library clip {path.name}")
            # One record of `stride` bytes per element: the package makes room for `count` of the given type.
            plain = meshoptimizer.decode_vertex_buffer(count, stride, data, dtype=np.dtype((np.void, stride)))
            kind = packed.get("filter", "NONE")
            if kind == "QUATERNION":
                plain = meshoptimizer.decode_filter_quat(plain, count, stride)
            elif kind == "EXPONENTIAL":
                plain = meshoptimizer.decode_filter_exp(plain, count, stride)
            elif kind == "OCTAHEDRAL":
                plain = meshoptimizer.decode_filter_oct(plain, count, stride)
            data = np.ascontiguousarray(plain).tobytes()
        else:
            start = view.get("byteOffset", 0)
            data = blob[start:start + view["byteLength"]]
        out += b"\0" * (-len(out) % 4)
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data), **({"byteStride": view["byteStride"]} if "byteStride" in view else {})})
        out += data
    doc = {**doc, "bufferViews": views, "buffers": [{"byteLength": len(out)}]}
    return doc, bytes(out)


def values(doc: dict, blob: bytes, index: int) -> np.ndarray:
    """An accessor's numbers, with normalized integers turned into fractions."""
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    width, dtype = COMPONENTS[acc["type"]], np.dtype(DTYPES[acc["componentType"]])
    stride = view.get("byteStride", width * dtype.itemsize)
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    rows = np.ndarray((acc["count"], width), dtype, blob, start, (stride, dtype.itemsize)).astype(np.float64)
    if acc.get("normalized"):
        rows = np.maximum(rows / np.iinfo(dtype).max, -1.0)
    return rows


def sampled(times: np.ndarray, keys: np.ndarray, rows: np.ndarray, how: str, quaternion: bool) -> np.ndarray:
    """A channel at these times."""
    if how == "CUBICSPLINE":
        rows = rows[1::3]  # the values between the tangents; the curve through them is close enough at 30 frames a second
    if len(keys) == 1:
        return np.repeat(rows[:1], len(times), axis=0)
    if how == "STEP":
        return rows[np.clip(np.searchsorted(keys, times, side="right") - 1, 0, len(keys) - 1)]
    i = np.clip(np.searchsorted(keys, times) - 1, 0, len(keys) - 2)
    share = np.clip((times - keys[i]) / np.maximum(keys[i + 1] - keys[i], 1e-9), 0.0, 1.0)[:, None]
    a, b = rows[i], rows[i + 1]
    if quaternion:
        b = np.where((a * b).sum(axis=1, keepdims=True) < 0, -b, b)
        mixed = a + (b - a) * share
        return mixed / np.linalg.norm(mixed, axis=1, keepdims=True)
    return a + (b - a) * share


def matrices(translation: np.ndarray, rotation: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x, y, z, w = rotation.T
    m = np.zeros((len(rotation), 4, 4))
    m[:, :3, :3] = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2) * scale[:, None, :]
    m[:, :3, 3] = translation
    m[:, 3, 3] = 1.0
    return m


def posed(doc: dict, blob: bytes, animation: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every node's transform in the world: at rest [nodes, 4, 4], and at each frame of the animation, 30 a second
    [frames, nodes, 4, 4]."""
    nodes = doc["nodes"]
    ends = [values(doc, blob, s["input"]).max() for s in animation["samplers"]]
    frames = max(2, int(round(max(ends) * FPS)) + 1)
    times = np.arange(frames) / FPS
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}

    # Every node's own transform at every frame, from its channels or else as it stands.
    parts = {i: {"translation": np.array(n.get("translation", (0.0, 0.0, 0.0)), np.float64), "rotation": np.array(n.get("rotation", (0.0, 0.0, 0.0, 1.0)), np.float64),
                 "scale": np.array(n.get("scale", (1.0, 1.0, 1.0)), np.float64)} for i, n in enumerate(nodes)}
    moving: dict[int, dict[str, np.ndarray]] = {}
    for channel in animation["channels"]:
        target, sampler = channel["target"], animation["samplers"][channel["sampler"]]
        if target["path"] not in ("translation", "rotation", "scale") or "node" not in target:
            continue
        keys, rows = values(doc, blob, sampler["input"])[:, 0], values(doc, blob, sampler["output"])
        moving.setdefault(target["node"], {})[target["path"]] = sampled(times, keys, rows, sampler.get("interpolation", "LINEAR"), target["path"] == "rotation")

    still: dict[int, np.ndarray] = {}
    world: dict[int, np.ndarray] = {}

    def at_rest(i: int) -> np.ndarray:
        if i not in still:
            still[i] = (at_rest(parent[i]) if i in parent else np.eye(4)) @ node_matrix(nodes[i])
        return still[i]

    def placed(i: int) -> np.ndarray:
        if i not in world:
            own = {key: moving.get(i, {}).get(key, np.repeat(value[None], frames, axis=0)) for key, value in parts[i].items()}
            world[i] = (placed(parent[i]) if i in parent else np.eye(4)) @ matrices(own["translation"], own["rotation"], own["scale"])
        return world[i]

    return np.array([at_rest(i) for i in range(len(nodes))]), np.stack([placed(i) for i in range(len(nodes))], axis=1)


def motion(path: Path, animal: bool = False) -> dict[str, np.ndarray]:
    """One library clip as the stage's motion: world turns away from the rest pose, joint places, rest and floor.
    For a person the 22 joints the stage works with; for an animal every bone from the hips down, with their names and
    the bone above each (`names`, `parents`), and the floor at height 0 under the rest pose too."""
    doc, blob = unpacked(path)
    nodes = doc["nodes"]
    named = {node.get("name"): i for i, node in enumerate(nodes)}
    joints = JOINTS
    if animal:
        # From the hips down; a skeleton without hips (a snake's) from the top of its skin.
        skin = doc.get("skins", [{}])[0].get("joints", [])
        inside = {child for i in skin for child in nodes[i].get("children", [])}
        top = next((named[n] for n in ("hips", "pelvis") if n in named), next((i for i in skin if i not in inside), None))
        if top is None:
            raise SystemExit(f"animate: the library clip {path.name} has no skeleton")
        joints, below = [], [top]
        for i in below:  # parents first
            joints.append(nodes[i]["name"])
            below.extend(nodes[i].get("children", []))
    missing = [name for name in joints if name not in named]
    if missing or not doc.get("animations"):
        raise SystemExit(f"animate: the library clip {path.name} is not for the person skeleton ({', '.join(missing) or 'no motion'})")
    rest_all, world_all = posed(doc, blob, doc["animations"][0])

    def turn(m: np.ndarray) -> np.ndarray:
        r = m[..., :3, :3]
        return r / np.linalg.norm(r, axis=-2, keepdims=True)

    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    picks = [named[name] for name in joints]
    rest = rest_all[picks, :3, 3]
    turns = turn(world_all[:, picks]) @ np.swapaxes(turn(rest_all[picks]), -1, -2)
    at = world_all[:, picks][..., :3, 3]
    if animal:
        place = {i: k for k, i in enumerate(picks)}
        floor = float(rest[:, 1].min())
        return {"world": turns, "at": at - [0.0, floor, 0.0], "rest": rest - [0.0, floor, 0.0], "names": np.array(joints),
                "parents": np.array([place.get(parent.get(i), -1) for i in picks])}
    floor = float(min(rest_all[i, 1, 3] for i in range(len(nodes)) if re.search(r"ball|toe", nodes[i].get("name", ""), re.IGNORECASE)))
    # The motion is written for a body facing +Z with the floor at height 0; the rest pose has the pelvis at the origin.
    return {"world": turns, "at": at - [0.0, floor, 0.0], "rest": rest - rest[0], "sole": floor - rest[0, 1]}


if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    animal = "--animal" in sys.argv
    target.mkdir(parents=True, exist_ok=True)
    for glb in sorted(source.glob("*.glb")):
        if glb.stem.replace("_", "-").lower() != "rest-pose":
            made = motion(glb, animal)
            np.savez_compressed(target / f"{glb.stem}.npz", **{key: value if value.dtype.kind in "iU" else np.asarray(value, np.float32)
                                                                 for key, value in ((k, np.asarray(v)) for k, v in made.items())})
    print(f"{len(list(target.glob('*.npz')))} clips unpacked")
