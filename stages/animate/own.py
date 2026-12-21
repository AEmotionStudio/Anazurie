"""Animations of the user's own: GLB files, and FBX files that the server turned into GLB when they were added, kept in
the job's input/clips folder. Each animation in them becomes a clip, made ready the same way as the library's.

A skeleton whose bones carry a known set of names (Mixamo's, Unreal's, VRoid's; a prefix such as "mixamorig:" does not
matter) is a person's, and gives the 22 joints the stage fits to a person. Any other is taken apart by its shape as an
animal's, of any build (beasts.py). Either is turned to face +Z first, as the stage expects."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beasts  # noqa: E402
from glblib import read_glb  # noqa: E402
from library import posed  # noqa: E402
from riglib import BONES  # noqa: E402

TITLE = "Your own clip"
# Names that say nothing of the motion, which some programs give every animation: the file's name is used instead.
NAMELESS = re.compile(r"mixamo\.com|^take\s*\d*$|^animation\s*\d*$|layer\s*0|^anim(stack)?\s*\d*$|^default$|^$", re.IGNORECASE)
LOOP_LIMIT = 0.12  # the largest difference between the turns of the first and the last frame of a clip that repeats


def plain(name: str) -> str:
    """A bone's name without the prefix some programs put in front ("mixamorig:Hips", "Armature|Hips")."""
    return re.split(r"[:|]", name)[-1].strip().lower()


def turn(m: np.ndarray) -> np.ndarray:
    r = m[..., :3, :3]
    return r / np.linalg.norm(r, axis=-2, keepdims=True)


def person_joints(names: list[str]) -> list[int] | None:
    """The nodes that are the 22 joints of a person's skeleton, by a naming convention; None if no convention fits."""
    at = {}
    for i, name in enumerate(names):
        at.setdefault(plain(name), i)
    for joints in BONES.values():
        picks = [at.get(name.lower()) for name in joints]
        if all(p is not None for p in picks):
            return picks
    return None


def facing(forward: np.ndarray) -> np.ndarray:
    """The turn about the upright axis that takes this direction to +Z."""
    angle = np.arctan2(forward[0], forward[2])
    c, s = np.cos(-angle), np.sin(-angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def faced(motion: dict, r: np.ndarray) -> dict:
    """The motion turned by r about the upright axis."""
    out = dict(motion)
    out["world"] = r @ motion["world"] @ r.T
    out["at"] = motion["at"] @ r.T
    out["rest"] = motion["rest"] @ r.T
    return out


def skeleton(doc: dict, animation: dict) -> list[int]:
    """The nodes of the skeleton, parents first: everything below the node where the body branches."""
    nodes = doc["nodes"]
    parent = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}

    def above(i: int) -> list[int]:
        out = [i]
        while out[-1] in parent:
            out.append(parent[out[-1]])
        return out

    moving = {c["target"]["node"] for c in animation["channels"] if "node" in c["target"] and c["target"].get("path") == "rotation"}
    if not moving:
        return []
    shared = set.intersection(*(set(above(i)) for i in moving))
    top = max(shared, key=lambda i: len(above(i)))  # the deepest node above all of them
    # Up to just below the outermost node (an "Armature" that holds the skeleton), then down a single line of nodes
    # ("root", then "hips") to where the body branches.
    while top in parent and parent[top] in parent:
        top = parent[top]
    while len(nodes[top].get("children", [])) == 1:
        top = nodes[top]["children"][0]
    out, todo = [], [top]
    for i in todo:
        out.append(i)
        todo.extend(nodes[i].get("children", []))
    return out


def clips_in(path: Path) -> tuple[list[tuple[str, dict, str]], str | None]:
    """Each animation of the file: its name, its motion in the stage's form and the kind of body it is for ("person",
    "animal", or "snake" for one lying down); or why the file cannot be used."""
    doc, blob = read_glb(path)
    if any("EXT_meshopt_compression" in view.get("extensions", {}) for view in doc.get("bufferViews", [])):
        return [], "it is compressed with meshopt; save it again without compression"
    nodes = doc.get("nodes", [])
    names = [node.get("name", "") for node in nodes]
    out = []
    for n, animation in enumerate(doc.get("animations", [])):
        if not animation.get("channels"):
            continue
        rest_all, world_all = posed(doc, blob, animation)
        joints = person_joints(names)
        if joints is not None:
            # A person's names on a body that is not upright, such as a lion rigged with Mixamo's names: an animal.
            up = rest_all[joints[15], :3, 3] - rest_all[joints[0], :3, 3]
            joints = joints if up[1] > 0.7 * np.linalg.norm(up) else None
        title = animation.get("name") or ""
        title = re.split(r"[|]", title)[-1] if "|" in title and not NAMELESS.search(title.split("|")[-1]) else title
        if NAMELESS.search(title):
            title = path.stem if len(doc["animations"]) == 1 else f"{path.stem} {n + 1}"
        if joints is not None:
            rest = rest_all[joints, :3, 3]
            whole = skeleton(doc, animation) or list(range(len(nodes)))
            floor = float(rest_all[whole, 1, 3].min())
            motion = {"world": turn(world_all[:, joints]) @ np.swapaxes(turn(rest_all[joints]), -1, -2),
                      "at": world_all[:, joints][..., :3, 3] - [0.0, floor, 0.0], "rest": rest - [0.0, floor, 0.0]}
            # The person's left thigh lies on +x when it faces +Z.
            left = rest[1] - rest[2]
            r = facing(np.cross(left, [0.0, 1.0, 0.0]))
            motion = faced(motion, r)
            motion["rest"] = motion["rest"] - motion["rest"][0] * [1.0, 0.0, 1.0]
            motion["sole"] = -float(motion["rest"][0, 1])
            motion["rest"] = motion["rest"] - motion["rest"][0]
            out.append((title, motion, "person"))
            continue
        whole = skeleton(doc, animation)
        if len(whole) < 8:
            return [], "its skeleton is too small to tell what kind of body it is for"
        place = {i: k for k, i in enumerate(whole)}
        parents = np.array([place.get(next((p for p, node in enumerate(nodes) if i in node.get("children", [])), -1), -1) for i in whole])
        rest = rest_all[whole, :3, 3]
        floor = float(rest[:, 1].min())
        motion = {"world": turn(world_all[:, whole]) @ np.swapaxes(turn(rest_all[whole]), -1, -2),
                  "at": world_all[:, whole][..., :3, 3] - [0.0, floor, 0.0], "rest": rest - [0.0, floor, 0.0],
                  "names": np.array([names[i] for i in whole]), "parents": parents}
        towards = heading(list(parents), motion["rest"], [names[i] for i in whole])
        if towards is None:
            return [], "its skeleton has no head"
        motion = faced(motion, facing(towards))
        shape = beasts.body(list(parents), motion["rest"], [names[i] for i in whole])
        if len(shape["main"]) < 3:
            return [], "its skeleton has no line from a head to a tail"
        out.append((title, motion, "snake" if shape["lying"] else "animal"))
    if not out:
        return [], "it has no animation"
    return out, None


def heading(parents: list[int], heads: np.ndarray, names: list[str]) -> np.ndarray | None:
    """Which way an animal's skeleton faces, level: towards its head. Standing, the head is the highest end that is not
    a foot and has no twin, as wings, ears and horns have; lying, as a snake does, it is an end of the longest way
    through the skeleton, told by its name or by its height (beasts.body), and the body faces from the other end."""
    count = len(parents)
    ends = [k for k in range(count) if k not in set(parents)]
    root = parents.index(-1)
    # Most skeletons name the head; the head is then where the line from the hips goes.
    named = [k for k in range(count) if HEAD.search(names[k] or "") and k != root]
    if named:
        first = min(named, key=lambda k: depth_of(parents, k))
        towards = (heads[first] - heads[root]) * [1.0, 0.0, 1.0]
        if np.linalg.norm(towards) > 1e-6 * max(float(np.ptp(heads, axis=0).max()), 1e-12):
            return towards
    extent, height = float(np.ptp(heads, axis=0).max()), float(np.ptp(heads[:, 1]))
    low = float(heads[:, 1].min())
    feet = [k for k in ends if heads[k, 1] < low + beasts.FLOOR * height]
    if not feet or height <= beasts.LYING * extent:
        shape = beasts.body(parents, heads, names)
        if len(shape["main"]) < 2:
            return None
        return (heads[shape["main"][0]] - heads[shape["main"][-1]]) * [1.0, 0.0, 1.0]
    upper = [k for k in ends if heads[k, 1] > beasts.FEET * height]
    if not upper:
        return None
    reach = np.linalg.norm(heads - heads[root], axis=1)
    twins = {k for k in upper for j in ends if j != k and abs(heads[j, 1] - heads[k, 1]) < 0.05 * height
             and abs(reach[j] - reach[k]) < 0.05 * extent and np.linalg.norm(heads[j] - heads[k]) > 0.05 * extent}
    # Of a head and a tail, the way to the head passes where the front legs, the wings or the arms branch off.
    children = [sum(1 for p in parents if p == j) for j in range(count)]

    def branches(k: int) -> int:
        found = 0
        while parents[k] >= 0 and parents[k] != root:
            k = parents[k]
            found += children[k] > 1
        return found

    top = max([k for k in upper if k not in twins] or upper, key=lambda k: (branches(k), heads[k, 1]))
    return (heads[top] - heads[root]) * [1.0, 0.0, 1.0]


HEAD = re.compile(r"(^|[^a-z])(head|skull|neck|jaw|beak|snout|muzzle)", re.IGNORECASE)


def depth_of(parents: list[int], k: int) -> int:
    depth = 0
    while parents[k] >= 0:
        k, depth = parents[k], depth + 1
    return depth


def loops(motion: dict) -> bool:
    """Whether the clip ends as it began, so it can repeat."""
    return bool(len(motion["world"]) > 2 and np.abs(motion["world"][-1] - motion["world"][0]).max() < LOOP_LIMIT)


def picked(folder: Path, files: list[str], taken: set[str], out: Path) -> tuple[list[dict], list[str]]:
    """Entries like library.picked's for every animation in these files, their motion written into `out`; and for each
    file that cannot be used, why. A person's clip that does not end as it began carries loop None: the stage looks for a
    loop in it as in the clips it makes."""
    entries, doubts, taken = [], [], set(taken)
    out.mkdir(parents=True, exist_ok=True)
    for file in files:
        path = folder / Path(file).name
        if not path.is_file():
            doubts.append(f"{file} is not among your own clips; add it again with the clip library under the view.")
            continue
        try:
            found, why = clips_in(path)
        except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError) as error:
            found, why = [], f"it could not be read ({error})"
        if why:
            doubts.append(f"{file} was left out: {why}.")
            continue
        for title, motion, kind in found:
            shown = re.sub(r"[^A-Za-z0-9 _-]+", "", title).strip()[:32] or "Clip"
            base, n = shown, 1
            while shown.lower() in taken:
                n += 1
                shown = f"{base} {n}"
            taken.add(shown.lower())
            npz = out / f"{len(entries):02d}.npz"
            np.savez_compressed(npz, **{key: value if np.asarray(value).dtype.kind in "iU" else np.asarray(value, np.float32)
                                        for key, value in motion.items()})
            entries.append({"name": f"{Path(file).stem}/{title}", "kind": kind, "as": shown, "path": npz, "title": TITLE,
                            "loop": loops(motion) or (None if kind == "person" else False)})
    return entries, doubts
