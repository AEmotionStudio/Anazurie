#!/usr/bin/env python3
"""Draw the Anazurie logo: an A cut from azurite, with a fleck of gold.

    python3 scripts/make-logo.py

Writes docs/img/anazurie-mark.svg (the crystal), docs/img/anazurie-logo.svg
(crystal and name), and app/ui/src/lib/logo.svg and app/ui/public/icon.svg
(copies of the crystal for the page). Every shape is drawn here, so no font
is needed. Standard library only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The crystal on a 512 grid. The right-hand points mirror the left-hand ones.
LEFT = {
    "shoulder": (152, 232),
    "foot": (44, 436),
    "toe": (122, 490),
    "bar_top": (204, 312),
    "bar_low": (172, 396),
}
MIDDLE = {"tip": (256, 18), "notch": (256, 190), "keel": (256, 432)}

# Each facet: its corners (l: left, r: right, m: middle) and colour. Light comes from the upper left.
FACETS = [
    (("m.tip", "l.shoulder", "m.notch"), "#8fd0ff"),
    (("l.shoulder", "l.bar_top", "m.notch"), "#4f9cf5"),
    (("l.shoulder", "l.foot", "l.bar_top"), "#2f7ce6"),
    (("l.foot", "l.bar_low", "l.bar_top"), "#1f5fc9"),
    (("l.foot", "l.toe", "l.bar_low"), "#5fb0fb"),
    (("m.tip", "r.shoulder", "m.notch"), "#3d8cee"),
    (("r.shoulder", "r.bar_top", "m.notch"), "#2460c4"),
    (("r.shoulder", "r.foot", "r.bar_top"), "#1b4ea8"),
    (("r.foot", "r.bar_low", "r.bar_top"), "#2f73d6"),
    (("r.foot", "r.toe", "r.bar_low"), "#163f8c"),
    (("l.bar_top", "l.bar_low", "m.keel"), "#3a87ea"),
    (("l.bar_top", "r.bar_top", "m.keel"), "#74bffd"),
    (("r.bar_top", "r.bar_low", "m.keel"), "#1d55b5"),
]
GOLD = [
    (((256, 232), (234, 266), (256, 296)), "#ffd978"),
    (((256, 232), (278, 266), (256, 296)), "#d99a2b"),
]

# The name as strokes on a 100-high grid: width, then lines of points. Strokes run past the
# top and bottom and are cut off level there, so every letter ends flat at the same height.
LETTERS = {
    "A": (84, [[(-5, 112), (42, 0), (89, 112)], [(17, 66), (67, 66)]]),
    "N": (70, [[(0, 112), (0, -12)], [(70, 112), (70, -12)], [(-3, -12), (73, 112)]]),
    "Z": (68, [[(0, 0), (68, 0), (0, 100), (68, 100)]]),
    "U": (68, [[(0, -12), (0, 76), (22, 100), (46, 100), (68, 76), (68, -12)]]),
    "R": (62, [[(0, 112), (0, 0), (44, 0), (62, 16), (62, 40), (44, 56), (0, 56)], [(34, 56), (70, 112)]]),
    "I": (0, [[(0, -12), (0, 112)]]),
    "E": (54, [[(54, 0), (0, 0), (0, 100), (54, 100)], [(0, 50), (46, 50)]]),
}
NAME_COLOUR = "#3b86dc"  # readable on white and on near-black


def corner(name: str) -> tuple[int, int]:
    side, key = name.split(".")
    if side == "m":
        return MIDDLE[key]
    x, y = LEFT[key]
    return (x, y) if side == "l" else (512 - x, y)


def crystal() -> str:
    out = []
    for points, colour in [([corner(n) for n in names], c) for names, c in FACETS] + GOLD:
        path = "M" + "L".join(f"{x} {y}" for x, y in points) + "Z"
        # A hairline in the facet's own colour closes the seams between facets.
        out.append(f'<path d="{path}" fill="{colour}" stroke="{colour}" stroke-width="1.5" stroke-linejoin="round"/>')
    return "\n".join(out)


def name(text: str, gap: int = 34) -> tuple[str, int]:
    x, lines = 0, []
    for letter in text:
        width, strokes = LETTERS[letter]
        lines += ["M" + "L".join(f"{x + a} {b}" for a, b in stroke) for stroke in strokes]
        x += width + gap
    clip = f'<clipPath id="level"><path d="M-20 -7H{x}V107H-20Z"/></clipPath>'
    return f'{clip}<path clip-path="url(#level)" d="{"".join(lines)}" fill="none" stroke="{NAME_COLOUR}" stroke-width="14" stroke-linejoin="miter" stroke-miterlimit="3"/>', x - gap


def svg(width: int, height: int, body: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Anazurie">\n'
            f"{body}\n</svg>\n")


def main() -> None:
    mark = svg(512, 512, crystal())
    letters, width = name("ANAZURIE")
    logo = svg(280 + width + 30, 256, f'<g transform="scale(.5)">\n{crystal()}\n</g>\n<g transform="translate(280 88)">{letters}</g>')
    for path, text in {
        "docs/img/anazurie-mark.svg": mark,
        "docs/img/anazurie-logo.svg": logo,
        "app/ui/src/lib/logo.svg": mark,
        "app/ui/public/icon.svg": mark,
    }.items():
        target = ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
        print(path)


if __name__ == "__main__":
    main()
