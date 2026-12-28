"""The bones' names for Mixamo, Unreal and VRoid, given by how the bones hang together and where they are."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
# per convention: pelvis, spine(k), neck(k), head, arm chain, finger(side, name, j), leg chain; {S} side letter, {Side} side word
CONVENTIONS = {
    "mixamo": ("Hips", lambda k: "Spine" if k == 1 else f"Spine{k - 1}", lambda k: "Neck" if k == 1 else f"Neck{k - 1}", "Head",
               ("{Side}Shoulder", "{Side}Arm", "{Side}ForeArm", "{Side}Hand"), "{Side}Hand{Finger}{j}",
               ("{Side}UpLeg", "{Side}Leg", "{Side}Foot", "{Side}ToeBase")),
    "ue5": ("pelvis", lambda k: f"spine_{k:02d}", lambda k: f"neck_{k:02d}", "head",
            ("clavicle_{s}", "upperarm_{s}", "lowerarm_{s}", "hand_{s}"), "{finger}_{j:02d}_{s}",
            ("thigh_{s}", "calf_{s}", "foot_{s}", "ball_{s}")),
    "vroid": ("J_Bip_C_Hips", lambda k: ("J_Bip_C_Spine", "J_Bip_C_Chest", "J_Bip_C_UpperChest")[k - 1] if k <= 3 else f"J_Bip_C_UpperChest{k - 2}",
              lambda k: "J_Bip_C_Neck" if k == 1 else f"J_Bip_C_Neck{k}", "J_Bip_C_Head",
              ("J_Bip_{S}_Shoulder", "J_Bip_{S}_UpperArm", "J_Bip_{S}_LowerArm", "J_Bip_{S}_Hand"), "J_Bip_{S}_{Finger}{j}",
              ("J_Bip_{S}_UpperLeg", "J_Bip_{S}_LowerLeg", "J_Bip_{S}_Foot", "J_Bip_{S}_ToeBase")),
}


def convention_names(names, joints_b, parents, convention):
    """Humanoid bone names (CONVENTIONS) for Blender-space joints. Returns names and parents; for UE5 a root bone at the
    origin is appended as the new parent of the pelvis. Unrecognised bones keep their names, except for VRoid where they
    become J_Sec_ chains (hair under the head, skirt under the hips)."""
    names, parents = list(names), list(parents)
    children = defaultdict(list)
    roots = []
    for i, p in enumerate(parents):
        (roots if p == -1 else children[p]).append(i)
    order = []
    stack = list(reversed(roots))
    while stack:
        u = stack.pop()
        order.append(u)
        stack.extend(reversed(children[u]))
    count = {}
    for u in reversed(order):
        count[u] = sum(1 + count[c] for c in children[u])
    pelvis_name, spine_name, neck_name, head_name, arm_names, finger_name, leg_names = CONVENTIONS[convention]
    rename = {}

    def largest(u):
        return max(children[u], key=lambda c: count[c]) if children[u] else None

    def upward(u, c):
        d = joints_b[c] - joints_b[u]
        return d[2] / max(np.linalg.norm(d), 1e-12)

    def chain(start, labels, side):
        """Labels start and its largest-subtree descendants; returns the node given the last label, or None."""
        cur = start
        for label in labels:
            if cur is None:
                return None
            rename[cur] = label.format(S=side[0], s=side[0].lower(), Side=side)
            last = cur
            cur = largest(cur)
        return last

    def two_sides(nodes):
        """The two largest subtrees, left (+X) first."""
        return sorted(sorted(nodes, key=lambda c: count[c], reverse=True)[:2], key=lambda c: joints_b[c][0], reverse=True)

    pelvis = next((u for u in order if len(children[u]) >= 3), order[0])
    rename[pelvis] = pelvis_name
    top, hips = set(), {pelvis}  # neck and head, hips and thighs: where VRoid hangs hair and skirt chains
    torso = largest(pelvis)
    chest, spine, k = None, torso, 1
    while spine is not None:
        rename[spine] = spine_name(k)
        if len(children[spine]) >= 3:
            chest = spine
            break
        spine, k = largest(spine), k + 1

    if chest is not None:
        arms = two_sides(children[chest])
        rest = [c for c in children[chest] if c not in arms]
        neck, k = (max(rest, key=lambda c: upward(chest, c)) if rest else None), 1
        while neck is not None:
            up = max(children[neck], key=lambda c: upward(neck, c)) if children[neck] else None
            top.add(neck)
            if up is None or upward(neck, up) < 0.0:  # hair hangs down from the head
                rename[neck] = head_name
                break
            rename[neck] = neck_name(k)
            neck, k = up, k + 1
        for arm, side in zip(arms, ("Left", "Right")):
            hand = chain(arm, arm_names, side)
            if hand is None or not children[hand]:
                continue
            thumb = min(children[hand], key=lambda f: np.linalg.norm(joints_b[f] - joints_b[hand]))  # the thumb starts nearest the wrist
            # the other fingers in order of distance from the thumb across the palm: index first, pinky last
            along = joints_b[hand] - joints_b[parents[hand]]
            along = along / max(np.linalg.norm(along), 1e-12)
            across = joints_b[thumb] - joints_b[hand]
            across = across - (across @ along) * along
            fingers = [thumb] + sorted([f for f in children[hand] if f != thumb], key=lambda f: -(joints_b[f] - joints_b[hand]) @ across)
            labels = FINGERS if len(fingers) != 3 else ("Thumb", "Index", "Pinky")
            for fi, f in enumerate(fingers):
                finger = labels[fi] if fi < len(labels) else f"Finger{fi}"
                if convention == "vroid" and finger == "Pinky":
                    finger = "Little"
                j = 1
                while f is not None:
                    rename[f] = finger_name.format(S=side[0], s=side[0].lower(), Side=side, Finger=finger, finger=finger.lower(), j=j)
                    f, j = largest(f), j + 1

    lowest = {}
    for u in reversed(order):
        lowest[u] = min([joints_b[u][2]] + [lowest[c] for c in children[u]])
    legs = sorted([c for c in children[pelvis] if c != torso], key=lambda c: lowest[c])[:2]  # legs reach the feet, skirt chains do not
    for leg, side in zip(sorted(legs, key=lambda c: joints_b[c][0], reverse=True), ("Left", "Right")):
        chain(leg, leg_names, side)
        hips.add(leg)

    for i, name in rename.items():
        names[i] = name
    if convention == "vroid":
        chains = defaultdict(int)
        place = {}
        for u in order:
            if u in rename:
                continue
            p = parents[u]
            if p in place and largest(p) == u:  # continues the parent's chain
                group, n, k = place[p][0], place[p][1], place[p][2] + 1
            else:
                anchor = p
                while anchor != -1 and anchor not in rename:
                    anchor = parents[anchor]
                group = "Hair" if anchor in top else "Skirt" if anchor in hips else "Bust" if anchor == chest else ""
                chains[group] += 1
                n, k = chains[group], 1
            place[u] = (group, n, k)
            names[u] = f"J_Sec_{group}{n}_{k:02d}"
    if convention == "ue5":
        names.append("root")
        parents.append(-1)
        parents[pelvis] = len(names) - 1
    return names, parents


def mixamo_end_joints(joints_b, names, parents):
    """Append Mixamo's unweighted end joints (HeadTop_End, <side>Toe_End, finger 4) to the matching leaves, one bone length further on."""
    joints_b, names, parents = list(joints_b), list(names), list(parents)
    leaves = set(range(len(names))) - set(parents)
    for i in sorted(leaves):
        finger = re.fullmatch(r"(.+Hand(?:Thumb|Index|Middle|Ring|Pinky))(\d)", names[i])
        if names[i] == "Head":
            end = "HeadTop_End"
        elif names[i].endswith("ToeBase"):
            end = names[i][:-len("ToeBase")] + "Toe_End"
        elif finger:
            end = finger.group(1) + str(int(finger.group(2)) + 1)
        else:
            continue
        p = parents[i]
        joints_b.append(2 * joints_b[i] - joints_b[p] if p != -1 else joints_b[i])
        names.append(end)
        parents.append(i)
    return np.stack(joints_b), names, parents
