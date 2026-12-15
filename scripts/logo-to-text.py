#!/usr/bin/env python3
"""Draw the Æmotion Studio logo and the 3DStudio wordmark as terminal text.

    python3 scripts/logo-to-text.py [logo.png] [width]

Prints both as half-block characters (two pixels per character, one above
the other), the form app/server/src/logo.rs keeps them in. Needs Pillow.
The defaults are docs/img/aemotion-logo.png and 28 columns.
"""
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent

# The wordmark, drawn by hand on an 8-pixel-high grid with strokes two pixels
# thick, so the letters are as bold as the logo.
GLYPHS = {
    "3": ["####.", "#####", "...##", ".####", ".####", "...##", "#####", "####."],
    "D": ["####.", "#####", "##.##", "##.##", "##.##", "##.##", "#####", "####."],
    "S": [".####", "#####", "##...", "####.", ".####", "...##", "#####", "####."],
    "T": ["######", "######", "..##..", "..##..", "..##..", "..##..", "..##..", "..##.."],
    "U": ["##.##", "##.##", "##.##", "##.##", "##.##", "##.##", "#####", ".###."],
    "I": ["##"] * 8,
    "O": [".###.", "#####", "##.##", "##.##", "##.##", "##.##", "#####", ".###."],
}


def half_blocks(pixels: list[list[bool]]) -> list[str]:
    rows = []
    for y in range(0, len(pixels), 2):
        top, bottom = pixels[y], pixels[y + 1] if y + 1 < len(pixels) else [False] * len(pixels[y])
        rows.append("".join("█" if t and b else "▀" if t else "▄" if b else " " for t, b in zip(top, bottom)).rstrip())
    return rows


def logo(path: Path, width: int) -> list[str]:
    image = Image.open(path).convert("L").resize((width, width), Image.LANCZOS)
    pixels = [[image.getpixel((x, y)) < 128 for x in range(width)] for y in range(width)]
    rows = half_blocks(pixels)
    while rows and not rows[-1]:
        rows.pop()
    while rows and not rows[0]:
        rows.pop(0)
    return rows


def wordmark(text: str) -> list[str]:
    grid: list[list[bool]] = [[] for _ in range(8)]
    for i, letter in enumerate(text):
        for y, line in enumerate(GLYPHS[letter]):
            grid[y] += ([False] if i else []) + [c == "#" for c in line]
    return half_blocks(grid)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "img" / "aemotion-logo.png"
    width = int(sys.argv[2]) if len(sys.argv) > 2 else 28
    print("\n".join(logo(path, width)))
    print()
    print("\n".join(wordmark("3D")))
    print()
    print("\n".join(wordmark("STUDIO")))


if __name__ == "__main__":
    main()
