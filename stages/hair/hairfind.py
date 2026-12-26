"""Where a model's hair is: the face (MediaPipe's 478 points, laid on the mesh) gives the head's size and place, and face
parsing on pictures of the head from all round gives each triangle a vote, hair or not.

Uses the face stage's MediaPipe and face-parsing code (stages/face/facefind.py) and its model files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from facefind import SIZE, FaceFinder, FaceParser, Front

HAIR, HAT, SKIN = 17, 18, 1  # face parsing's classes, in CelebAMask-HQ's order
CHIN, NOSE = 152, 1  # MediaPipe's points
EYELIDS = (159, 386)  # the tops of the eyes
BROWS = (105, 334)  # the tops of the brows
OVER_EYES = 0.4  # a card may come down to this share of the way from the brows to the eyelids, no lower
# HairDeck's head frame: its canonical face measures W across, from the chin to the crown is 1.094 W, and hair tops out
# about 0.16 W above the frame's origin O (measured on its training heads, data/head_frame_train.npz).
W = 0.12759823777166274
O = np.array([0.0, 0.479054948, 0.0258014528])
CHIN_TO_ORIGIN, ORIGIN_TO_TOP = 1.094, 0.16
NOSE_DEPTH = 0.33  # the origin lies this many face widths behind the tip of the nose


@dataclass
class Head:
    """The head's measure: one scale and one shift between the model and HairDeck's head frame."""
    points: np.ndarray  # MediaPipe's 478 points on the model
    found: np.ndarray  # which of them landed on the surface
    chin: np.ndarray
    crown: float  # the top of the head above the face
    width: float  # the model's face width, in HairDeck's sense (W in the model's units)
    anchor: np.ndarray  # where HairDeck's origin O falls on the model

    @property
    def scale(self) -> float:
        return self.width / W

    def to_model(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, np.float64) - O) * self.scale + self.anchor

    def to_frame(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, np.float64) - self.anchor) / self.scale + O


def over_face(head: Head):
    """A test for places in HairDeck's frame: in front of the face, from a little above the eyes down (a card there
    hides the eyes or the mouth). Seen from the front, inside the outline of MediaPipe's points up to that line, and in
    front of the face there, less a small margin."""
    from scipy.spatial import Delaunay

    points = head.to_frame(head.points[head.found])
    y = lambda ks: [head.to_frame(head.points[k][None])[0, 1] for k in ks if head.found[k]]  # noqa: E731
    lids, brows = y(EYELIDS), y(BROWS)
    top = max(lids) + OVER_EYES * (max(brows) - max(lids)) if lids and brows else (max(lids) if lids else np.inf)
    face = points[points[:, 1] <= top]
    if len(face) < 10:
        return lambda p: np.zeros(len(p), bool)
    mesh = Delaunay(face[:, :2])
    margin = 0.05 * W

    def test(p: np.ndarray) -> np.ndarray:
        simplex = mesh.find_simplex(p[:, :2])
        inside = simplex >= 0
        out = np.zeros(len(p), bool)
        if inside.any():
            t = mesh.transform[simplex[inside]]
            b = np.einsum("nij,nj->ni", t[:, :2], p[inside, :2] - t[:, 2])
            bary = np.c_[b, 1 - b.sum(axis=1)]
            z = (face[mesh.simplices[simplex[inside]], 2] * bary).sum(axis=1)
            out[inside] = p[inside, 2] > z - margin
        return out

    return test


def find_head(pos: np.ndarray, faces: np.ndarray, uv: np.ndarray | None, texture: np.ndarray | None, held: np.ndarray,
              mediapipe: FaceFinder) -> tuple[Head | None, float]:
    """MediaPipe on a front picture of the head's triangles; None when it finds no face. Returns the head and the face's
    presence score."""
    keep = np.nonzero(held[faces].mean(axis=1) > 0.5)[0]
    if not len(keep):
        return None, 0.0
    front = Front(pos, faces, keep, uv, texture)
    points, presence = mediapipe.find(front.picture)
    if points is None:
        return None, presence
    at, found = front.at(np.asarray(points), pos)
    if found.sum() < 100 or not found[NOSE]:
        return None, presence
    if not found[CHIN]:  # under a beard that hangs from the neck, and so is not among the head's triangles
        near = np.nonzero(found)[0][np.argmin(np.linalg.norm(np.asarray(points)[found] - np.asarray(points)[CHIN], axis=1))]
        at[CHIN] = [*front.from_px(np.asarray(points)[CHIN]), at[near][2]]
    chin, nose = at[CHIN], at[NOSE]
    face = at[found]
    across = float(np.ptp(face[:, 0]))
    cx = float((face[:, 0].min() + face[:, 0].max()) / 2)
    # the crown: the highest point of the head's skin above the face (not a hat brim to the side, nor a raised arm)
    over = (held > 0.5) & (np.abs(pos[:, 0] - cx) < 0.25 * across) & (pos[:, 2] > nose[2] - 1.5 * across) & (pos[:, 1] > chin[1])
    if not over.any():
        return None, presence
    crown = float(pos[over, 1].max())
    width = (crown - chin[1]) / (CHIN_TO_ORIGIN + ORIGIN_TO_TOP)
    anchor = np.array([cx, chin[1] + CHIN_TO_ORIGIN * width, nose[2] - NOSE_DEPTH * width])
    return Head(at, found, chin, crown, width, anchor), presence


def _turn(degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def neighbours(pos: np.ndarray, faces: np.ndarray):
    """Triangles that share a corner, corners joined by place (the mesh is cut at the picture's seams): a sparse
    [triangles, triangles] matrix of ones."""
    _, weld = np.unique(np.round(pos / (1e-5 * max(np.ptp(pos[:, 1]), 1e-9))).astype(np.int64), axis=0, return_inverse=True)
    corner = weld.reshape(-1)[faces]
    n = len(faces)
    inc = coo_matrix((np.ones(3 * n), (np.repeat(np.arange(n), 3), corner.reshape(-1))), shape=(n, corner.max() + 1)).tocsr()
    adj = (inc @ inc.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    adj.data[:] = 1
    return adj


def triangle_colours(uv: np.ndarray, faces: np.ndarray, texture: np.ndarray) -> np.ndarray:
    """The colour picture at the middle of each triangle, RGB 0-255."""
    mid = uv[faces].mean(axis=1)
    h, w = texture.shape[:2]
    return texture[np.clip((mid[:, 1] * h).astype(int), 0, h - 1), np.clip((mid[:, 0] * w).astype(int), 0, w - 1)][:, :3].astype(float)


def find_hair(pos: np.ndarray, faces: np.ndarray, uv: np.ndarray, texture: np.ndarray, head: Head,
              parser: FaceParser) -> tuple[np.ndarray, dict, list[np.ndarray]]:
    """Which triangles are hair. Face parsing looks at the head close up from eight sides, and at long hair below the
    chin from four; every pixel votes for its triangle, weighted by how squarely the triangle faces that way. Then:
    what the parser calls a hat but has the hair's colour is hair (slicked hair reads as a cap; a real hat keeps its own
    colour); triangles no view sees take the hair's colour rule; speckles are filled from the neighbours; above the chin
    hair grows into hair-coloured neighbours the parser did not call something else; skin-coloured 'hair' is dropped;
    and hair must reach the head. Returns the mask, counts, and four pictures with the hair marked."""
    chin = head.chin
    nose = head.points[NOSE]
    across = float(np.ptp(head.points[head.found][:, 0]))
    cx = float((head.points[head.found][:, 0].min() + head.points[head.found][:, 0].max()) / 2)
    cz = nose[2] - 0.5 * across
    crown = float(pos[:, 1].max())
    head_h = crown - chin[1]
    low = max(chin[1] - 2.5 * head_h, float(pos[:, 1].min()))
    centre = pos[faces].mean(axis=1)
    near_head = np.nonzero(centre[:, 1] > chin[1] - 0.6 * head_h)[0]
    hanging = np.nonzero((centre[:, 1] > low) & (centre[:, 1] < chin[1] + 0.1 * head_h))[0]
    n = len(faces)
    votes = {key: np.zeros(n) for key in ("seen", "hair", "hat", "skin", "other")}
    normal = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    shown: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def vote(view: Front, keep: np.ndarray, labels: np.ndarray, rot: np.ndarray, only: np.ndarray | None = None) -> None:
        hit = view.owner >= 0
        tri, lab = keep[view.owner[hit]], labels[hit]
        weight = np.clip((normal[tri] @ rot.T)[:, 2], 0.15, 1.0)
        if only is not None:
            use = only[tri]
            tri, lab, weight = tri[use], lab[use], weight[use]
        np.add.at(votes["seen"], tri, weight)
        np.add.at(votes["hair"], tri, weight * (lab == HAIR))
        np.add.at(votes["hat"], tri, weight * (lab == HAT))
        np.add.at(votes["skin"], tri, weight * (lab == SKIN))
        np.add.at(votes["other"], tri, weight * ((lab != HAIR) & (lab != HAT) & (lab != 0)))

    below = centre[:, 1] < chin[1]
    for turn in range(0, 360, 45):
        rot = _turn(turn)
        turned = (pos - [cx, 0, cz]) @ rot.T
        view = Front(turned, faces, near_head, uv, texture, frame=(np.array([0.0, (crown + chin[1]) / 2 + 0.05 * head_h]), 1.6 * head_h))
        labels = parser.parse(np.ascontiguousarray(view.picture)).astype(np.int64)
        vote(view, near_head, labels, rot)
        if turn % 90 == 0:
            shown.append((view.picture, view.owner, near_head))
        if low < chin[1] - 0.2 * head_h and turn % 90 == 0 and len(hanging):
            span = 1.15 * max(chin[1] + 0.1 * head_h - low, 1e-6)
            view = Front(turned, faces, hanging, uv, texture, frame=(np.array([0.0, (chin[1] + 0.1 * head_h + low) / 2]), span))
            side = max(int(SIZE * min(1.0, 1.6 * head_h / span)), 32)
            labels = np.zeros((SIZE, SIZE), np.int64)
            lo, hi = SIZE // 2 - side // 2, SIZE // 2 + side // 2
            for y0 in range(0, SIZE, side):
                for x0 in (lo - side, lo, hi):
                    if x0 < 0 or x0 + side > SIZE:
                        continue
                    piece = np.ascontiguousarray(view.picture[y0:y0 + side, x0:x0 + side])
                    if piece.shape[0] > 16:
                        labels[y0:y0 + side, x0:x0 + side] = parser.parse(piece)
            vote(view, hanging, labels, rot, only=below)
    seen = votes["seen"]
    share = np.where(seen > 0, votes["hair"] / np.maximum(seen, 1e-9), np.nan)
    hair = share >= 0.5
    colour = triangle_colours(uv, faces, texture)
    sure = (share >= 0.7) & (centre[:, 1] > chin[1])
    if sure.sum() < 30:
        sure = hair & (seen > 0)
    if sure.sum() < 10:
        return np.zeros(n, bool), {"hair": 0}, []
    mu, sd = colour[sure].mean(axis=0), colour[sure].std(axis=0) + 8
    hair_coloured = lambda limit: (np.abs((colour - mu) / sd) < limit).all(axis=1)  # noqa: E731
    capped = ~hair & (seen > 0) & ((votes["hair"] + votes["hat"]) >= 0.5 * seen) & hair_coloured(2.0)
    hair |= capped
    unseen = np.isnan(share) & (centre[:, 1] > low)
    hair[unseen] = hair_coloured(2.5)[unseen]
    adj = neighbours(pos, faces)
    degree = np.asarray(adj.sum(axis=1)).ravel()
    for _ in range(2):
        hair = (np.asarray(adj @ hair.astype(float)).ravel() + hair) / (degree + 1) >= 0.5
    may_grow = hair_coloured(2.5) & (centre[:, 1] > chin[1]) & (votes["other"] < 0.3 * np.maximum(seen, 1e-9))
    grown = 0
    for _ in range(30):
        add = may_grow & ~hair & (np.asarray(adj @ hair.astype(float)).ravel() > 0)
        if not add.any():
            break
        hair |= add
        grown += int(add.sum())
    skin = (votes["skin"] >= 0.6 * np.maximum(seen, 1e-9)) & (seen > 0) & (centre[:, 1] > chin[1] - 0.3 * head_h)
    skinny = np.zeros(n, bool)
    if skin.sum() >= 30:
        smu, ssd = colour[skin].mean(axis=0), colour[skin].std(axis=0) + 8
        to_skin = np.sqrt((((colour - smu) / ssd) ** 2).sum(axis=1))
        to_hair = np.sqrt((((colour - mu) / sd) ** 2).sum(axis=1))
        skinny = hair & (to_skin < to_hair) & (to_skin < 1.5 * np.sqrt(3))
        hair &= ~skinny
    dropped = 0
    if hair.any():
        idx = np.nonzero(hair)[0]
        _, part = connected_components(adj[hair][:, hair], directed=False)
        headed = np.isin(part, np.unique(part[centre[idx, 1] > chin[1]]))
        dropped = int((~headed).sum())
        hair[idx[~headed]] = False
    counts = {"hair": int(hair.sum()), "capped": int(capped.sum()), "unseen": int(unseen.sum()), "grown": grown,
              "skin": int(skinny.sum()), "dropped": dropped}
    pictures = []
    for picture, owner, keep in shown:
        out = picture.copy()
        on = np.zeros(owner.shape, bool)
        m = owner >= 0
        on[m] = hair[keep[owner[m]]]
        out[on] = (out[on] * 0.45 + np.array([40, 110, 255]) * 0.55).astype(np.uint8)
        pictures.append(out)
    return hair, counts, pictures
