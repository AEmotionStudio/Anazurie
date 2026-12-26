"""Finding the face on a picture of the model's head: a small front renderer, MediaPipe's face models in ONNX, and
face parsing for the eyes and lips. numpy, Pillow and onnxruntime only.

The face models are Google's MediaPipe Face Landmarker (478 points) and its BlazeFace short-range detector, both
Apache-2.0, as converted to ONNX by Yakhyokhuja Valikhujaev (github.com/yakhyo/mediapipe-face-mesh-onnx, Apache-2.0).
The steps around them (anchors, weighted merging of overlapping finds, the turned square cut around the face)
follow that project's Python code, written again here without OpenCV. Face parsing is yakhyo/face-parsing's
SegFormer-B2 (MIT; trained on CelebAMask-HQ).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE = 1024  # the front picture, in pixels

# MediaPipe's 478 points to the common 68-point layout (jaw 0-16, brows 17-26, nose 27-35, eyes 36-47, mouth 48-67).
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334,
        293, 301, 168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0,
        267, 269, 291, 405, 314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
# The eyes' outlines, corner to corner: upper lid, lower lid. "R" is the face's own right eye.
LIDS = {"R": ([33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133]),
        "L": ([263, 466, 388, 387, 386, 385, 384, 398, 362], [263, 249, 390, 373, 374, 380, 381, 382, 362])}
# The inner lip lines, mouth corner to mouth corner.
LIPS = ([78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308])
# Face parsing's classes used here.
PARSE_EYE = {"R": 5, "L": 4}  # its "left eye" is the face's own left
PARSE_UPPER_LIP, PARSE_LOWER_LIP, PARSE_MOUTH = 12, 13, 11


# -- the front picture --------------------------------------------------------


class Front:
    """An orthographic picture of some of the model's triangles seen from the front (+Z), with, for each pixel,
    the triangle seen there and the place in it, so that a point found in the picture leads back to the surface."""

    def __init__(self, pos: np.ndarray, faces: np.ndarray, keep: np.ndarray, uv: np.ndarray | None = None,
                 texture: np.ndarray | None = None, frame: tuple | None = None) -> None:
        tri = faces[keep]
        p = pos[tri.reshape(-1)].reshape(-1, 3, 3)
        if frame is None:
            lo, hi = p[..., :2].reshape(-1, 2).min(axis=0), p[..., :2].reshape(-1, 2).max(axis=0)
            frame = ((lo + hi) / 2, float((hi - lo).max() * 1.1))
        self.frame = frame
        self.mid, self.span = frame
        self.keep, self.tri = keep, tri
        q = self.to_px(p[..., :2])
        depth = np.full((SIZE, SIZE), -np.inf)
        owner = np.full((SIZE, SIZE), -1, np.int64)
        bary = np.zeros((SIZE, SIZE, 3))
        for t in range(len(tri)):
            a, b, c = q[t]
            x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
            x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, SIZE - 1), min(y1, SIZE - 1)
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if x1 < x0 or y1 < y0 or abs(area) < 1e-12:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((b[0] - X) * (c[1] - Y) - (b[1] - Y) * (c[0] - X)) / area
            w1 = ((c[0] - X) * (a[1] - Y) - (c[1] - Y) * (a[0] - X)) / area
            w2 = 1 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            z = w0 * p[t, 0, 2] + w1 * p[t, 1, 2] + w2 * p[t, 2, 2]
            ys, xs = np.nonzero(inside)
            ys, xs, zz = ys + y0, xs + x0, z[inside]
            nearer = zz > depth[ys, xs]
            ys, xs = ys[nearer], xs[nearer]
            depth[ys, xs] = zz[nearer]
            owner[ys, xs] = t
            bary[ys, xs] = np.stack([w0[inside][nearer], w1[inside][nearer], w2[inside][nearer]], axis=-1)
        self.depth, self.owner, self.bary = depth, owner, bary
        self.picture = np.full((SIZE, SIZE, 3), 60, np.uint8)
        hit = owner >= 0
        if uv is not None and texture is not None and hit.any():
            tuv = (uv[tri[owner[hit]]] * bary[hit][..., None]).sum(axis=1)
            h, w = texture.shape[:2]
            self.picture[hit] = texture[np.clip((tuv[:, 1] * h).astype(int), 0, h - 1) % h,
                                        np.clip((tuv[:, 0] * w).astype(int), 0, w - 1) % w][..., :3]

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        return np.stack([(xy[..., 0] - self.mid[0]) / self.span + 0.5, 0.5 - (xy[..., 1] - self.mid[1]) / self.span], axis=-1) * SIZE

    def from_px(self, px: np.ndarray) -> np.ndarray:
        x, y = np.asarray(px, np.float64) / SIZE - 0.5
        return np.array([self.mid[0] + x * self.span, self.mid[1] - y * self.span])

    def at(self, px: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-vertex ``values`` at the surface seen at pixels ``px``; and which pixels see the surface at all."""
        xy = np.clip(np.round(np.asarray(px, np.float64) - 0.5).astype(int), 0, SIZE - 1)
        t, b = self.owner[xy[:, 1], xy[:, 0]], self.bary[xy[:, 1], xy[:, 0]]
        ok = t >= 0
        return (values[self.tri[np.maximum(t, 0)]] * b[..., None]).sum(axis=1), ok


# -- MediaPipe in ONNX ----------------------------------------------------------


def _session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def warp(image: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """``image`` seen through the 2x3 ``matrix`` (picture to output pixels), sampled straight at the output size,
    pixel centres at whole numbers, outside the picture black: what OpenCV's warpAffine does by default."""
    full = np.vstack([matrix, [0.0, 0.0, 1.0]])
    back = np.linalg.inv(full)[:2]
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    sx = back[0, 0] * xs + back[0, 1] * ys + back[0, 2]
    sy = back[1, 0] * xs + back[1, 1] * ys + back[1, 2]
    h, w = image.shape[:2]
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    img = image.astype(np.float64)

    def pick(x, y):
        ok = ((x >= 0) & (x < w) & (y >= 0) & (y < h))[..., None]
        return np.where(ok, img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)], 0.0)

    out = (pick(x0, y0) * (1 - fx) * (1 - fy) + pick(x0 + 1, y0) * fx * (1 - fy)
           + pick(x0, y0 + 1) * (1 - fx) * fy + pick(x0 + 1, y0 + 1) * fx * fy)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _anchors() -> np.ndarray:
    """BlazeFace short-range's 896 anchor centres at 128 x 128 (strides 8, 16, 16, 16; two per cell and layer)."""
    out = []
    for stride, repeats in ((8, 2), (16, 6)):
        cells = 128 // stride
        for y in range(cells):
            for x in range(cells):
                out.extend([((x + 0.5) / cells, (y + 0.5) / cells)] * repeats)
    return np.array(out)


def _merged(rows: np.ndarray, iou: float = 0.3) -> np.ndarray:
    """MediaPipe's weighted merging: finds that overlap the best one are averaged into it, by their scores."""
    rows = rows[np.argsort(-rows[:, 0])]
    out = []
    while len(rows):
        top = rows[0]
        lo, hi = rows[:, 1:3] - rows[:, 3:5] / 2, rows[:, 1:3] + rows[:, 3:5] / 2
        tlo, thi = top[1:3] - top[3:5] / 2, top[1:3] + top[3:5] / 2
        inter = np.prod(np.maximum(0, np.minimum(hi, thi) - np.maximum(lo, tlo)), axis=1)
        union = np.prod(hi - lo, axis=1) + np.prod(thi - tlo) - inter
        over = inter / np.maximum(union, 1e-9) > iou
        blended = top.copy()
        blended[1:] = (rows[over, 1:] * rows[over, :1]).sum(axis=0) / rows[over, 0].sum()
        out.append(blended)
        rows = rows[~over]
    return np.array(out)


class FaceFinder:
    """MediaPipe's Face Landmarker, 478 points, on one face in a picture."""

    def __init__(self, models: Path) -> None:
        self.detector = _session(models / "face_detection_short_range.onnx")
        self.mesher = _session(models / "face_landmarker_Nx3x256x256.onnx")
        self.anchors = _anchors()

    def find(self, rgb: np.ndarray, threshold: float = 0.3) -> tuple[np.ndarray | None, float]:
        """The 478 points in picture pixels and the face's presence score (0 to 1); None when no face is found."""
        h, w = rgb.shape[:2]
        scale = 128 / max(h, w)
        matrix = np.array([[scale, 0.0, (128 - w * scale) / 2], [0.0, scale, (128 - h * scale) / 2]])
        blob = ((warp(rgb, matrix, 128).astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        regress, logits = self.detector.run(None, {self.detector.get_inputs()[0].name: blob})
        score = 1 / (1 + np.exp(-logits[0].ravel().astype(np.float64)))
        keep = score >= threshold
        if not keep.any():
            return None, 0.0
        reg, anchor = regress[0][keep].astype(np.float64), self.anchors[keep]
        rows = np.empty((int(keep.sum()), 17))
        rows[:, 0] = score[keep]
        rows[:, 1:3] = reg[:, 0:2] / 128 + anchor
        rows[:, 3:5] = reg[:, 2:4] / 128
        for k in range(6):
            rows[:, 5 + 2 * k:7 + 2 * k] = reg[:, 4 + 2 * k:6 + 2 * k] / 128 + anchor
        best = _merged(rows)[0]
        back = lambda xy: (xy * 128 - matrix[:, 2]) / scale  # noqa: E731
        centre, half = back(best[1:3]), best[3:5] * 128 / scale / 2
        eyes = back(best[5:9].reshape(2, 2))
        # the square cut around the face: half again as big as the box, turned so the eyes are level
        side = 1.5 * float(max(half) * 2)
        angle = float(np.degrees(np.arctan2(*(eyes[1] - eyes[0])[::-1])))
        size = int(self.mesher.get_inputs()[0].shape[2])
        turn = np.radians(angle)
        k = size / side
        a, b = k * np.cos(turn), k * np.sin(turn)
        cut = np.array([[a, b, size / 2 - a * centre[0] - b * centre[1]], [-b, a, size / 2 + b * centre[0] - a * centre[1]]])
        crop = (warp(rgb, cut, size).astype(np.float32) / 255).transpose(2, 0, 1)[None]
        points, presence = self.mesher.run(None, {self.mesher.get_inputs()[0].name: crop})
        inverse = np.linalg.inv(np.vstack([cut, [0, 0, 1]]))[:2]
        xy = points[0, :, :2].astype(np.float64) @ inverse[:, :2].T + inverse[:, 2]
        return xy, float(1 / (1 + np.exp(-float(np.ravel(presence)[0]))))


class FaceParser:
    """Face parsing: a class for every pixel (eyes, brows, lips, the mouth between them, skin, hair)."""

    def __init__(self, path: Path) -> None:
        self.session = _session(path)

    def parse(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = np.asarray(Image.fromarray(rgb).resize((512, 512), Image.BILINEAR), np.float32) / 255
        x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).astype(np.float32).transpose(2, 0, 1)[None]
        labels = self.session.run(None, {self.session.get_inputs()[0].name: x})[0][0].argmax(axis=0).astype(np.uint8)
        return np.asarray(Image.fromarray(labels).resize((w, h), Image.NEAREST))


# -- eyes and lips in the picture -----------------------------------------------------


def polygon_mask(points: np.ndarray) -> np.ndarray:
    mask = Image.new("1", (SIZE, SIZE))
    ImageDraw.Draw(mask).polygon([tuple(p) for p in points], fill=1)
    return np.array(mask)


def eye_opening(picture: np.ndarray, upper: np.ndarray, lower: np.ndarray, labels: np.ndarray | None, eye_class: int) -> tuple[np.ndarray, str]:
    """The eye's opening as a picture mask: MediaPipe's outline joined with the eye as face parsing sees it, or else
    with the white of the eye around it. Painted cartoon eyes are bigger than MediaPipe's outline, which sits
    inside them. Returns the mask and what widened it ("parsing", "white" or "outline")."""
    from scipy import ndimage
    from scipy.spatial import ConvexHull

    outline = polygon_mask(np.concatenate([upper, lower[::-1]]))
    width = float(np.ptp(np.concatenate([upper, lower])[:, 0]))
    centre = np.concatenate([upper, lower]).mean(axis=0)
    near = np.zeros_like(outline)
    x0, x1 = int(max(centre[0] - width, 0)), int(min(centre[0] + width, SIZE))
    y0, y1 = int(max(centre[1] - 0.8 * width, 0)), int(min(centre[1] + 0.8 * width, SIZE))
    near[y0:y1, x0:x1] = True
    if labels is not None:
        found, _ = ndimage.label((labels == eye_class) & near)
        touching = set(np.unique(found[outline])) - {0}
        eye = np.isin(found, list(touching))
        if eye.sum() >= 0.3 * outline.sum():
            return outline | ndimage.binary_closing(eye, iterations=2), "parsing"
    window = picture[y0:y1, x0:x1].astype(int)
    white = np.zeros_like(outline)
    white[y0:y1, x0:x1] = (window.min(axis=-1) > 170) & (np.ptp(window, axis=-1) < 50)
    found, _ = ndimage.label(white)
    touching = set(np.unique(found[outline])) - {0}
    pick = np.isin(found, list(touching))
    if pick.sum() < 0.2 * outline.sum():
        return outline, "outline"
    ys, xs = np.nonzero(pick)
    hull = ConvexHull(np.stack([xs, ys], axis=-1) + 0.5)
    return outline | polygon_mask(hull.points[hull.vertices]), "white"


def lip_line(points: np.ndarray, labels: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, str]:
    """Where the lips meet, as y over x in the picture from one mouth corner to the other: halfway between
    MediaPipe's inner lip lines, or the border between the lips as face parsing sees it when that agrees."""
    upper, lower = points[LIPS[0]], points[LIPS[1]]
    xs = np.linspace(upper[0, 0], upper[-1, 0], 64)
    line = lambda poly: np.interp(xs, *poly[np.argsort(poly[:, 0])].T)  # noqa: E731
    ys = (line(upper) + line(lower)) / 2
    width = xs[-1] - xs[0]
    if labels is None or width <= 0:
        return xs, ys, "landmarks"
    found = np.full(len(xs), np.nan)
    for k, x in enumerate(xs[3:-3], 3):
        column = labels[:, int(x)]
        top = np.nonzero(column == PARSE_UPPER_LIP)[0]
        bottom = np.nonzero((column == PARSE_LOWER_LIP) | (column == PARSE_MOUTH))[0]
        if len(top) and len(bottom):
            meet = (top.max() + bottom.min()) / 2 + 0.5
            if abs(meet - ys[k]) < 0.15 * width:
                found[k] = meet
    if np.isfinite(found).sum() < 0.6 * len(xs):
        return xs, ys, "landmarks"
    known = np.isfinite(found)
    parsed = np.interp(xs, xs[known], found[known])
    parsed[:3], parsed[-3:] = ys[:3], ys[-3:]  # the corners stay where MediaPipe puts them
    smooth = np.convolve(np.pad(parsed, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    return xs, smooth, "parsing"
