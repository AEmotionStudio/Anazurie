"""The settings files (.meta) that lie beside a package's files, so that Unity imports them the right way by itself.

Left to guess which bone is which, Unity gets a foot, a hand or the head wrong on about every third character, so the
bones are named for it here."""

from __future__ import annotations

import uuid

import numpy as np
from scipy.spatial.transform import Rotation

# Unity's names for the parts of a person, and Mixamo's (the rig stage's) for the same bones.
HUMAN_NAMES = {
    "Hips": "Hips", "Spine": "Spine", "Chest": "Spine1", "UpperChest": "Spine2", "Neck": "Neck", "Head": "Head",
    **{f"{side}{theirs}": f"{side}{ours}" for side in ("Left", "Right") for theirs, ours in (
        ("Shoulder", "Shoulder"), ("UpperArm", "Arm"), ("LowerArm", "ForeArm"), ("Hand", "Hand"),
        ("UpperLeg", "UpLeg"), ("LowerLeg", "Leg"), ("Foot", "Foot"), ("Toes", "ToeBase"))},
    **{f"{side} {theirs} {part}": f"{side}Hand{ours}{n}" for side in ("Left", "Right")
       for theirs, ours in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Little", "Pinky"))
       for n, part in enumerate(("Proximal", "Intermediate", "Distal"), 1)},
}
REQUIRED = {"Hips", "Spine", "Head", *(f"{side}{part}" for side in ("Left", "Right")
                                       for part in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"))}


def human_bones(bones: list[str]) -> dict[str, str]:
    """Unity's name -> this skeleton's bone; empty when a bone Unity cannot do without is missing."""
    found = {theirs: ours for theirs, ours in HUMAN_NAMES.items() if ours in bones}
    return found if REQUIRED <= set(found) else {}


def meta(kind: str, key: str, body: list[str]) -> bytes:
    """``key`` names the file within the job: the same one gets the same number when it is exported again, so that scenes still find it."""
    return "\n".join(["fileFormatVersion: 2", f"guid: {uuid.uuid5(uuid.NAMESPACE_URL, 'anazurie/' + key).hex}", f"{kind}:", *body, ""]).encode()


def placed(name: str, parent: str, local: np.ndarray) -> list[str]:
    """One bone at rest, in metres. Unity's x points the other way than the file's."""
    x, y, z = local[:3, 3] / 100.0
    a, b, c, w = Rotation.from_matrix(local[:3, :3]).as_quat()
    return [f"    - name: {name}", f"      parentName: {parent}", f"      position: {{x: {-x:.8f}, y: {y:.8f}, z: {z:.8f}}}",
            f"      rotation: {{x: {a:.8f}, y: {-b:.8f}, z: {-c:.8f}, w: {w:.8f}}}", "      scale: {x: 1, y: 1, z: 1}"]


def model_meta(key: str, character, human: dict[str, str], file: str = "character", meshes: list[str] | None = None) -> bytes:
    """Normals and tangents as the file has them, and, for a person, Humanoid with its bones named. The character must
    already be in centimetres. Unity keeps the names only when the bones' places at rest come with them."""
    body = ["  serializedVersion: 24600", "  tangentSpace:", "    normalImportMode: 0", "    tangentImportMode: 0"]
    if getattr(character, "morphs", None):  # face shapes: their normals as the file has them, and their curves in the clips
        body += ["    blendShapeNormalImportMode: 0", "  importBlendShapes: 1", "  importBlendShapeDeformPercent: 1"]
    if human:
        body += ["  humanDescription:", "    serializedVersion: 3", "    human:"]
        for theirs, ours in human.items():
            body += [f"    - boneName: {ours}", f"      humanName: {theirs}", "      limit:", "        min: {x: 0, y: 0, z: 0}",
                     "        max: {x: 0, y: 0, z: 0}", "        value: {x: 0, y: 0, z: 0}", "        length: 0", "        modified: 0"]
        top = f"{file}(Clone)"
        body += ["    skeleton:", *placed(top, "", np.eye(4))]
        for mesh in meshes or [character.name]:  # the model, and its levels of detail when it has them
            body += placed(mesh, top, np.eye(4))
        for name, parent, local in zip(character.bones, character.parents, character.local):
            body += placed(name, character.bones[parent] if parent >= 0 else top, local)
        body += ["    armTwist: 0.5", "    foreArmTwist: 0.5", "    upperLegTwist: 0.5", "    legTwist: 0.5",
                 "    armStretch: 0.05", "    legStretch: 0.05", "    feetSpacing: 0", "    globalScale: 1", "    skeletonHasParents: 1",
                 "  autoGenerateAvatarMappingIfUnspecified: 1", "  animationType: 3", "  avatarSetup: 1"]
    return meta("ModelImporter", key, body)


def picture_meta(key: str, normal: bool = False) -> bytes:
    """A picture that holds numbers and not colours (sRGB off), or a normal map."""
    return meta("TextureImporter", key, ["  serializedVersion: 13", "  mipmaps:", "    enableMipMap: 1", "    sRGBTexture: 0",
                                    f"  textureType: {1 if normal else 0}"])
