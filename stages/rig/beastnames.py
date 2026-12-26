"""Names for the bones of an animal on four legs, by where they are.

SkinTokens names every skeleton as if it were a person's. On a dog and a horse it called the neck an arm, and hung a front
leg from the "Head". Animation tools, game engines and motion models go by those names."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "animate"))
from beasts import body  # noqa: E402
from riglib import BONES, Rig, humanoid  # noqa: E402

HEAD = 0.6  # of the way from the shoulders to the tip of the head: where the neck ends, when no ears or jaw show it
UNLIKE = 0.25  # of the body's length: a left and a right leg that start or end further apart than this, along or up, are not a pair
COLLAR = 0.7  # a first joint nearer the middle than this share of the next one's distance is a shoulder blade
SPARE = 0.3  # the same, against the next two, for a joint between the hips and the thigh, which has no name of its own


def four_legged(rig: Rig) -> dict[int, str]:
    """The names in Mixamo's way for the bones that have a part to play. Empty unless the skeleton clearly is a body with a
    head in front, two front legs and two hind legs, and no wings or arms besides."""
    if rig.parents.count(-1) != 1 or len(rig.parents) < 12:
        return {}
    heads = rig.heads
    found = body(rig.parents, heads)
    main, limbs = found["main"], found["limbs"]
    if found["lying"] or len(limbs) != 4 or any(limb["kind"] != "leg" or len(limb["joints"]) < 4 for limb in limbs):
        return {}
    place = {k: i for i, k in enumerate(main)}  # from the tip of the head to the tip of the tail
    by_front = sorted(limbs, key=lambda limb: place[limb["joints"][0]])
    front, hind = ({limb["side"]: limb["joints"][1:] for limb in pair} for pair in (by_front[:2], by_front[2:]))
    shoulders, hips = max(place[limb["joints"][0]] for limb in by_front[:2]), min(place[limb["joints"][0]] for limb in by_front[2:])
    if len(front) != 2 or len(hind) != 2 or not 0 < shoulders < hips:
        return {}
    size = float(np.ptp(rig.positions, axis=0).max())
    for pair in (front, hind):
        a, b = pair["left"], pair["right"]
        if any(np.abs(heads[a[i]] - heads[b[i]])[1:].max() > UNLIKE * size for i in (0, -1)) or heads[a[-1]][0] <= heads[b[-1]][0]:
            return {}
    if heads[main[0]][2] <= heads[main[shoulders]][2] or np.mean([heads[w[-1]][2] for w in front.values()]) <= np.mean([heads[w[-1]][2] for w in hind.values()]):
        return {}

    names = {main[hips]: "Hips"}
    for i, k in enumerate(main[shoulders:hips][::-1]):
        names[k] = f"Spine{i or ''}"
    neck = main[:shoulders][::-1]
    along = np.cumsum(np.linalg.norm(np.diff(heads[[main[shoulders], *neck]], axis=0), axis=1))
    # Ears and a jaw hang from the head. Without them it is told by the length of the neck.
    head = next((i for i, k in enumerate(neck) if i and len(rig.children[k]) > 1), int(np.argmax(along >= HEAD * along[-1])))
    for i, k in enumerate(neck[:head]):
        names[k] = f"Neck{i or ''}"
    names[neck[head]] = "Head"
    for i, k in enumerate(main[hips + 1:]):
        if k != rig.parents.index(-1) and not set(rig.subtree(k)) & {main[hips]}:  # not what the hips themselves hang from
            names[k] = f"Tail{sum(n.startswith('Tail') for n in names.values()) + 1}"

    def off(leg: list[int], i: int, middle: int) -> float:
        return abs(float(heads[leg[i]][0] - heads[middle][0]))

    collar = all(len(leg) > 3 and off(leg, 0, main[shoulders]) < COLLAR * off(leg, 1, main[shoulders]) for leg in front.values())
    both = set(hind["left"]) & set(hind["right"])

    # Where each hind leg itself begins: after the joints the two share, then after those that lie in the middle.
    thigh = {side: next((i for i, k in enumerate(leg) if k not in both or len(leg) - i <= 3), 0) for side, leg in hind.items()}

    def spare(side: str) -> bool:
        leg, i = hind[side], thigh[side]
        return len(leg) - i > 3 and off(leg, i, main[hips]) < SPARE * max(off(leg, i + n, main[hips]) for n in (1, 2))

    while len(ready := [side for side in hind if spare(side)]) == 2:
        thigh = {side: i + 1 for side, i in thigh.items()}
    # One leg alone only when it has a joint more than the other: else a hip near the limit would shift the names of one side.
    while len(ready := [side for side in hind if spare(side)]) == 1 and len(hind[ready[0]]) - thigh[ready[0]] > min(len(leg) - thigh[side] for side, leg in hind.items()):
        thigh[ready[0]] += 1

    for side in ("left", "right"):
        parts = [*(["Shoulder"] if collar else []), "Arm", "ForeArm", "Hand"]
        parts += [f"HandMiddle{i + 1}" for i in range(len(front[side]) - len(parts))]
        names.update({k: side.title() + part for k, part in zip(front[side], parts)})
        names.update({k: side.title() + part for k, part in zip(hind[side][thigh[side]:], ("UpLeg", "Leg", "Foot", "ToeBase", "Toe_End"))})
    parts = {side + part for side in ("Left", "Right") for part in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot")}
    return names if parts <= set(names.values()) and len(set(names.values())) == len(names) else {}  # half a set of names misleads


def in_convention(name: str, convention: str) -> str:
    """A name of four_legged in another convention. Bones a person does not have keep to the way of the others."""
    known = dict(zip(BONES["mixamo"], BONES[convention]))
    if name in known or convention != "ue5":
        return known.get(name, name)
    side = "_l" if name.startswith("Left") else "_r"
    if (more := re.fullmatch(r"(Spine|Neck|Tail)(\d+)", name)):
        return f"{more[1].lower()}_{int(more[2]) + (more[1] != 'Tail'):02d}"
    if (toe := re.fullmatch(r"(?:Left|Right)HandMiddle(\d+)", name)):
        return f"middle_{int(toe[1]):02d}{side}"
    return "ball_end" + side


def name_beast(rig: Rig, convention: str) -> bool:
    """Give an animal on four legs names that fit where its bones are. Returns whether it is one and its names changed."""
    if convention not in BONES or humanoid(rig, convention)[0]:
        return False
    names = four_legged(rig)
    if not names:
        return False
    before = list(rig.names)
    rig.names = [in_convention(names[k], convention) if k in names else f"bone_{k}" for k in range(len(before))]
    if rig.names == before or humanoid(rig, convention)[0]:  # an animal must not pass for a person further on
        rig.names = before
        return False
    for k, node in enumerate(rig.joint_nodes):
        rig.doc["nodes"][node]["name"] = rig.names[k]
    return True
