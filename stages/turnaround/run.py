"""Turnaround stage: the cut-out -> front, left, back and right views (Qwen-Image 2.1 or FLUX.2 klein 4B).

Pixal3D's multi-view model builds the rough shape from up to four views 90
degrees apart, which fixes the backs and sides a single photo leaves to guess.
This stage draws them.

How, with Qwen-Image 2.1: it is asked for a four-view turnaround sheet of the object in
the cut-out. Asking it to "turn the camera" one view at a time mostly gives the
photo back unchanged; a sheet gives real turns. What is drawn has the shape of
the first picture shown, so a blank sheet four times as wide as it is high goes
first and the cut-out second. The sheet is split at its empty columns into four
figures, each is cut out with BiRefNet, and all four are framed at one scale,
as Pixal3D expects: the object spans 1/1.1 of the frame at its widest, in any
view, on a common ground line.

FLUX.2 klein 4B is the other way round: it muddles the views on a sheet, but
turns the camera well one view at a time. It draws the front, then the left side
and the back from that front. For the right side it is shown the front mirrored
and asked for the left once more, and the result is mirrored back; asked for the
right, it mostly draws the left again. The views are then scaled to one height
and laid side by side, and go through the same cutting out and framing.

Uses the texture stage's Python environment (.venv is a link to it).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

STAGE_DIR = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}

sys.path.insert(0, str(STAGE_DIR.parent))
import birefnetlib  # noqa: E402
import drawlib  # noqa: E402
import kleinlib  # noqa: E402
import qwenlib  # noqa: E402
from stagelib import Stage  # noqa: E402

VIEWS = ("front", "left", "back", "right")  # left to right on the sheet; Pixal3D's order too
# Worded after trying three prompts on the frog and the axe (docs/build-plan.md): spelling out
# what a true side view looks like is what got edge-on views of thin objects at all.
PROMPT = ("Image 1 is a blank sheet. On it, draw an orthographic turnaround reference sheet of the object in image 2, "
          "as a 3D artist would use for modelling: four views in a row, evenly spaced, left to right: front, left side, "
          "back, right side. Imagine the object on a turntable turned exactly 90 degrees between views. In the side views "
          "the camera looks exactly side-on, so a flat or thin object is seen edge-on and looks narrow, and the parts "
          "that face the camera in the front view now point left or right. The back view shows the reverse side. The same "
          "object in every view, identical in shape, proportions, colours and details, at the same scale and height, on "
          "the same ground line. Plain white background, soft even light, no shadows, no text, no borders.")
KLEIN_FRONT = ("Show the object exactly from the front, the camera level with it, as it faces the camera squarely. Keep its pose, "
               "proportions, colours and details identical. One figure, the whole object in frame, plain white background, "
               "no shadow, no text.")
KLEIN_SIDE = ("Rotate the camera 90 degrees so the object is seen in exact side profile facing left. Keep its pose, proportions, "
              "colours and details identical. One figure, plain white background, no shadow, no text.")
KLEIN_BACK = ("Rotate the camera 180 degrees so the object is seen exactly from behind, its back to the camera, its face hidden. "
              "Keep its pose, proportions, colours and details identical. One figure, plain white background, no shadow, no text.")
FRAME = 1024
PAD = 1.1  # Pixal3D's rig: the object spans 1/1.1 of the frame at its widest
INK = 240  # a sheet pixel darker than this (in grey) is part of a figure
GAP = 6  # empty columns that separate two figures


def source_image(stage: Stage) -> Path:
    """The cut-out when the cut-out stage ran, else the job's picture."""
    result = stage.job_dir / "cutout" / "result.json"
    if result.is_file():
        made = json.loads(result.read_text()).get("outputs", {}).get("cutout")
        if made and stage.job_path(made).is_file():
            return stage.job_path(made)
    concept = stage.job_dir / "concept" / "image.png"
    if concept.is_file():
        return concept
    found = sorted(q for q in (stage.job_dir / "input").glob("image.*") if q.suffix.lower() in IMAGE_SUFFIXES)
    if not found:
        raise SystemExit(f"turnaround: no picture in {stage.job_dir / 'input'}")
    return found[0]


def figure_columns(sheet) -> list[tuple[int, int]]:
    """Column ranges of the figures on a white sheet, the closest ones joined until at most four are left."""
    import numpy as np

    ink = (np.asarray(sheet.convert("L")) < INK).sum(axis=0) > 2
    runs: list[list[int]] = []
    start, blank = None, 0
    for x, inked in enumerate(ink):
        if inked:
            start = x if start is None else start
            blank = 0
        elif start is not None:
            blank += 1
            if blank >= GAP:
                runs.append([start, x - blank + 1])
                start = None
    if start is not None:
        runs.append([start, len(ink)])
    runs = [r for r in runs if r[1] - r[0] > 8]
    # A loose part (a sword tip clear of the hand) makes an extra run: join it to its nearest neighbour.
    while len(runs) > len(VIEWS):
        i = min(range(len(runs) - 1), key=lambda k: runs[k + 1][0] - runs[k][1])
        runs[i:i + 2] = [[runs[i][0], runs[i + 1][1]]]
    return [(a, b) for a, b in runs]


def frame_views(cut: dict[str, object], ground: dict[str, tuple[int, int, int, int]]):
    """Frames every view at one scale: the widest extent of any view spans 1/PAD of the frame."""
    from PIL import Image

    top = min(box[1] for box in ground.values())
    bottom = max(box[3] for box in ground.values())
    extent = max(max(box[2] - box[0] for box in ground.values()), bottom - top)
    side = extent * PAD
    framed = {}
    for view, image in cut.items():
        x0, _, x1, _ = ground[view]
        cx, cy = (x0 + x1) / 2, (top + bottom) / 2
        box = (round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2))
        framed[view] = image.crop(box).resize((FRAME, FRAME), Image.LANCZOS)  # outside the image stays transparent
    return framed


def photo_front(photo, drawn_box: tuple[int, int, int, int]):
    """The cut-out scaled and placed to stand where the drawn front view stands, on a sheet-sized canvas."""
    from PIL import Image

    x0, y0, x1, y1 = photo.getchannel("A").getbbox()
    scale = (drawn_box[3] - drawn_box[1]) / (y1 - y0)
    piece = photo.crop((x0, y0, x1, y1))
    piece = piece.resize((max(1, round(piece.width * scale)), max(1, round(piece.height * scale))), Image.LANCZOS)
    left = round((drawn_box[0] + drawn_box[2]) / 2 - piece.width / 2)
    return piece, (left, drawn_box[3] - piece.height)


def draw_views(stage: Stage, tell: drawlib.Teller, files: dict[str, Path], photo) -> dict[str, object]:
    """FLUX.2 klein 4B: the object on white -> one picture per view."""
    from PIL import ImageOps

    # What is asked for each view, and of which picture: the photo, or the front it drew itself.
    asked = {"front": KLEIN_FRONT, "left": KLEIN_SIDE, "back": KLEIN_BACK, "right": KLEIN_SIDE}
    klein = kleinlib.Klein("turnaround", list(asked.values()), files, tell.between(0.02, 0.25))
    drawn = {}
    for number, (view, prompt) in enumerate(asked.items()):
        tell.begin()
        source = photo if view == "front" else ImageOps.mirror(drawn["front"]) if view == "right" else drawn["front"]
        report = tell.between(0.25 + 0.135 * number, 0.25 + 0.135 * (number + 1), f"Drawing the {view} view")
        drawn[view] = klein(prompt, int(stage.params["seed"]), FRAME, [source], report)
    klein.close()
    drawn["right"] = ImageOps.mirror(drawn["right"])
    return drawn


def draw_sheet(stage: Stage, tell: drawlib.Teller, files: dict[str, Path], photo):
    """Qwen-Image 2.1: the object on white -> a sheet with four figures, where on it they are, and the seed that gave it."""
    from PIL import Image

    resolution, tries, seed = int(stage.params["resolution"]), int(stage.params["tries"]), int(stage.params["seed"])
    # The first image sets the size of what is drawn; the second is the object.
    blank = Image.new("RGB", (4 * resolution, resolution), (255, 255, 255))
    qwen = qwenlib.Qwen("turnaround", [PROMPT], files, tell.between(0.02, 0.35), after=[blank, photo], size=resolution)
    for attempt in range(tries):
        tell.begin()
        words = "Drawing the four views" if attempt == 0 else f"Drawing it again (try {attempt + 1} of {tries})"
        sheet = qwen(PROMPT, seed + attempt, report=tell.between(0.35 + 0.43 * attempt / tries, 0.35 + 0.43 * (attempt + 1) / tries, words))
        columns = figure_columns(sheet)
        stage.log(f"seed {seed + attempt}: {len(columns)} figures at columns {columns}")
        if len(columns) == len(VIEWS):
            qwen.close()
            return sheet, columns, seed + attempt
    sheet.save(stage.out_dir / "sheet.png")
    raise SystemExit(f"turnaround: {tries} sheets in a row did not come out as four separate views "
                     "(the last is in turnaround/sheet.png). Try another seed, or more tries.")


def lay_out(figures: dict[str, object]):
    """Cut-out views of different sizes -> all at the front's height on one ground line, on a sheet-wide canvas each."""
    from PIL import Image

    boxes = {}
    for view, figure in figures.items():
        boxes[view] = figure.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
        if boxes[view] is None:
            raise SystemExit(f"turnaround: the {view} view came out empty")
    height = boxes["front"][3] - boxes["front"][1]
    pieces = {}
    for view, figure in figures.items():
        piece = figure.crop(boxes[view])
        pieces[view] = piece.resize((max(1, round(piece.width * height / piece.height)), height), Image.LANCZOS)
    cell = round(max(height, *(piece.width for piece in pieces.values())) * PAD)
    sheet = Image.new("RGB", (cell * len(VIEWS), cell), (255, 255, 255))
    cut, ground = {}, {}
    for number, view in enumerate(VIEWS):
        piece = pieces[view]
        at = (number * cell + (cell - piece.width) // 2, (cell + height) // 2 - height)
        cut[view] = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
        cut[view].paste(piece, at)
        sheet.paste(piece, at, piece)
        ground[view] = (at[0], at[1], at[0] + piece.width, at[1] + height)
    return sheet, cut, ground


def main() -> None:
    stage = Stage(STAGE_DIR)
    p = stage.params
    if not p["enabled"]:
        stage.log("not enabled; the rough shape is built from the photo alone")
        stage.finish({}, {"skipped": True})
        return
    from PIL import Image, ImageOps

    source = source_image(stage)
    stage.log(f"drawing a turnaround of {stage.relative(source)}")
    with Image.open(source) as opened:
        photo = ImageOps.exif_transpose(opened).convert("RGBA")
    if photo.getchannel("A").getextrema()[0] == 255:
        raise SystemExit("turnaround: the picture has no transparent background. Leave the cut-out stage on.")
    on_white = Image.new("RGB", photo.size, (255, 255, 255))
    on_white.paste(photo, (0, 0), photo)

    choice = stage.model_choice("model")
    klein = choice == "flux-klein-4b"
    lib = kleinlib if klein else qwenlib
    files, remover = lib.files("turnaround"), birefnetlib.file("turnaround")
    models = {key: path.name for key, path in {**files, "birefnet": remover}.items()}
    stage.log(f"models: {models}")
    resolution = int(p["resolution"])
    stage.require_free_gpu("start", lib.needs(FRAME if klein else resolution, PROMPT))
    for old in stage.out_dir.glob("*.png"):
        old.unlink()

    stage.progress("start", 0.0, "Starting")
    tell = drawlib.Teller(stage, "Reading the cut-out", "Drawing the four views", "Decoding the sheet")
    seed = int(p["seed"])
    columns: list[tuple[int, int]] = []
    pieces = {}
    if klein:
        pieces = {view: (picture, 0, 0) for view, picture in draw_views(stage, tell, files, on_white).items()}
    else:
        sheet, columns, seed = draw_sheet(stage, tell, files, on_white)

    # Each figure on its own square of white, for the background remover.
    stage.progress("cut", 0.8, "Cutting the views out")
    for view, (a, b) in zip(VIEWS, columns):
        a, b = max(0, a - GAP), min(sheet.width, b + GAP)
        side = max(b - a, sheet.height)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        offset = ((side - (b - a)) // 2, (side - sheet.height) // 2)
        square.paste(sheet.crop((a, 0, b, sheet.height)), offset)
        pieces[view] = (square, a - offset[0], -offset[1])  # square and where its corner sits on the sheet
    solid = birefnetlib.BiRefNet("turnaround", remover)
    cut, ground, figures = {}, {}, {}
    for number, (view, (square, left, top)) in enumerate(pieces.items()):
        stage.progress("cut", 0.82 + 0.03 * number, f"Cutting out the {view} view")
        figure = square.convert("RGBA")
        figure.putalpha(solid(square))
        figures[view] = figure
        if klein:
            continue
        canvas = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
        canvas.paste(figure, (left, top))
        box = canvas.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
        if box is None:
            raise SystemExit(f"turnaround: the {view} view came out empty")
        cut[view], ground[view] = canvas, box
    if klein:
        sheet, cut, ground = lay_out(figures)
    sheet.save(stage.out_dir / "sheet.png")

    if p["front"] == "photo":
        piece, at = photo_front(photo, ground["front"])
        canvas = Image.new("RGBA", sheet.size, (0, 0, 0, 0))
        canvas.paste(piece, at)
        cut["front"] = canvas
        ground["front"] = canvas.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()
    stage.progress("frame", 0.95, "Framing the views")
    outputs = {"sheet": stage.relative(stage.out_dir / "sheet.png")}
    for view, image in frame_views(cut, ground).items():
        path = stage.out_dir / f"view_{view}.png"
        image.save(path)
        outputs[f"view_{view}"] = stage.relative(path)
    stage.finish(outputs, {"seed": seed, "tries_used": seed - int(p["seed"]) + 1, "front": p["front"], "model": choice,
                           "columns": columns, "boxes": ground, "models": models})


if __name__ == "__main__":
    main()
