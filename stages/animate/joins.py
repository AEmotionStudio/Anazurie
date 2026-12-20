"""Spreading the jump where two windows of a clip join. On its own here, away from the model, so it can be tested without one."""

from __future__ import annotations

import numpy as np

EASED = 8  # frames on each side of a join over which a jump is spread


def eased(turn: np.ndarray, at: np.ndarray, parents: np.ndarray, rest: np.ndarray, joins: list[int], loops: bool) -> tuple[np.ndarray, np.ndarray]:
    """The motion without the small jump where one window ends and the next begins. ``joins``: the last frame of each
    window but the last, and of a loop. What a joint does there beyond its usual step is spread over the frames on both sides. In a
    loop the last frame is the first one again, and the frames go round."""
    from scipy.spatial.transform import Rotation

    frames, count = turn.shape[:2]
    own = turn.copy()
    own[:, 1:] = np.swapaxes(turn[:, parents[1:]], -1, -2) @ turn[:, 1:]
    root = at[:, 0].copy()
    travel = np.zeros(3)
    if loops:  # without the travel and without the last frame it is a ring
        travel = root[-1] - root[0]
        frames -= 1
        own, root = own[:frames], root[:frames] - np.arange(frames)[:, None] / frames * travel
    share = 0.25 * (1.0 + np.cos(np.pi * np.arange(EASED) / EASED))  # half on each side, less and less further away

    def step(a: int, b: int) -> np.ndarray:
        """Each joint's turn from one frame to another, in its own frame."""
        return Rotation.from_matrix(np.swapaxes(own[a], -1, -2) @ own[b]).as_rotvec()

    for last in joins:
        before, a, b, after = (last + i for i in (-1, 0, 1, 2))
        if loops:
            before, a, b, after = (i % frames for i in (before, a, b, after))
        elif before < 0 or after >= frames:
            continue
        jump = step(a, b) - (step(before, a) + step(b, after)) / 2
        moved = root[b] - root[a] - (root[a] - root[before] + root[after] - root[b]) / 2
        for i, part in enumerate(share):
            for k, sign in ((a - i, 1.0), (b + i, -1.0)):
                if loops or 0 <= k < frames:
                    k %= frames
                    own[k] = own[k] @ Rotation.from_rotvec(sign * part * jump).as_matrix()
                    root[k] += sign * part * moved
    if loops:
        own = np.concatenate([own, own[:1]])
        root = np.concatenate([root + np.arange(frames)[:, None] / frames * travel, root[:1] + travel])
    turn, at = own.copy(), np.empty_like(at)
    at[:, 0] = root
    for k in range(1, count):
        p = parents[k]
        turn[:, k] = turn[:, p] @ own[:, k]
        at[:, k] = at[:, p] + turn[:, p] @ (rest[k] - rest[p])
    return turn, at
