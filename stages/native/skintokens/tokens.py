"""A skeleton as a row of numbers: a start, a style, three numbers for each joint, and an end. A joint that does not hang on the
one before it is led by a mark and by the place of the one it hangs on. After the end come four numbers for each bone's skin."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

STEPS = 256  # places along each axis
BRANCH, START, END = 256, 257, 258
PARTS = (260, 261, 262)
NO_STYLE = 263
STYLES = {"rignet": 264, "vroid": 265, "articulation": 266}
WORDS = 267  # the skin's numbers begin here
SKIN = 4  # numbers for each bone
VOCABULARY = WORDS + 8 ** 5 + 1
LAST = VOCABULARY - 1

# What the row can stand at.
AT_START, AT_STYLE, AT_PART, AT_Y, AT_Z, AT_NEXT, AT_X, AT_SKIN, AT_END = range(9)


def masks(device: str) -> torch.Tensor:
    """For each state, 0 for the numbers that may follow and minus infinity for the others."""
    places = list(range(STEPS))
    follow = {AT_START: [START], AT_STYLE: [NO_STYLE, *STYLES.values(), *PARTS, *places], AT_PART: [*PARTS, *places, END],
              AT_Y: places, AT_Z: places, AT_NEXT: [*places, *PARTS, BRANCH, END], AT_X: places,
              AT_SKIN: list(range(END, LAST)), AT_END: [LAST]}
    made = torch.full((len(follow), VOCABULARY), float("-inf"), device=device)
    for state, numbers in follow.items():
        made[state, numbers] = 0.0
    return made


@dataclass(frozen=True)
class Place:
    """Where a row stands, and how many bones and skin numbers it has."""

    state: int = AT_START
    branch: bool = False
    bones: int = 0
    skin: int = 0

    def after(self, token: int) -> Place:
        state, branch, bones, skin = self.state, self.branch, self.bones, self.skin
        if state == AT_SKIN:
            skin += 1
            if skin + 1 == bones * SKIN:
                state = AT_END
        elif token == END and state != AT_START:
            state = AT_SKIN
        elif state == AT_START:
            state = AT_STYLE
        elif state == AT_STYLE:
            state = AT_Y if token < STEPS else AT_X if token in PARTS else AT_PART
        elif state == AT_PART:
            state = AT_Y if token < STEPS else AT_PART
        elif state == AT_X:
            state = AT_Y
        elif state == AT_Y:
            state = AT_Z
        elif state == AT_Z:
            bones += not branch  # the place a branch starts from is not a bone of its own
            state, branch = AT_NEXT, False
        elif state == AT_NEXT:
            branch = branch or token == BRANCH
            state = AT_Y if token < STEPS else AT_X
        return Place(state, branch, bones, skin)


def written(joints: np.ndarray, parents: list[int], style: str) -> list[int]:
    """The row of a skeleton. Joints lie from -1 to 1, each after the one it hangs on."""
    above = [0, *parents[1:]]
    places = np.clip(((np.concatenate([joints[above], joints], axis=1) + 1.0) / 2.0 * STEPS).round(), 0, STEPS - 1).astype(np.int64).tolist()
    row = [START, STYLES[style]]
    for i, place in enumerate(places):
        row += [BRANCH, *place] if i > 0 and parents[i] != i - 1 else place[3:]
    return [*row, END]


def read(row: list[int]) -> tuple[np.ndarray, list[int]]:
    """The joints and what each hangs on, from a row with its start and end."""

    def place(at: int) -> np.ndarray:
        return (np.array(row[at:at + 3], np.float32) + 0.5) / STEPS * 2.0 - 1.0

    if row[0] != START or row[-1] != END:
        raise ValueError("SkinTokens wrote a skeleton without a start or an end")
    joints, hangs_on, at = [], [], 1
    while at < len(row) - 1:
        if row[at] < STEPS:
            hangs_on.append(joints[-1] if joints else place(at))
            joints.append(place(at))
            at += 3
        elif row[at] == BRANCH:
            hangs_on.append(place(at + 1))
            joints.append(place(at + 4))
            at += 7
        else:
            at += 1
    if not joints:
        raise ValueError("SkinTokens wrote a skeleton without bones")
    parents = [-1]
    for k in range(1, len(joints)):
        gaps = [((joints[j] - hangs_on[k]) ** 2).sum() for j in range(k)]
        parents.append(k - 1 - int(np.argmin(gaps[::-1])))  # of joints in one place, the latest
    return np.stack(joints), parents
