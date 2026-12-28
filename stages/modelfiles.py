"""Where the model files are.

Anazurie keeps its models in models/comfy, in a folder for each kind, the way ComfyUI does. When there is a ComfyUI on this
computer its models are used as well, and only read: ~/ComfyUI/models, or the folder named in MAIN_COMFY_MODELS.
`present` in app/server/src/manifest.rs and scripts/get-model.py search the same way.
"""

from __future__ import annotations

import os
from pathlib import Path

OWN = Path(__file__).resolve().parent.parent / "models" / "comfy"
DEPTH = 4  # folders below the one of its kind


def bases() -> list[Path]:
    """The folders to search. Ours comes first."""
    return [OWN, Path(os.environ.get("MAIN_COMFY_MODELS") or Path.home() / "ComfyUI" / "models")]


def find_model_path(kind: str, name: str) -> Path | None:
    """Where a model file is, in the first of the folders that has it, or None."""
    for base in bases():
        folder = base / kind
        # Follows links to folders; the depth keeps a link to a folder above from going round for ever.
        for here, folders, files in os.walk(folder, followlinks=True):
            if name in files and (Path(here) / name).is_file():
                return Path(here) / name
            folders.sort()
            if len(Path(here).relative_to(folder).parts) >= DEPTH:
                folders.clear()
    return None


def need_path(stage_name: str, kind: str, name: str, source: str) -> Path:
    """Like find_model_path, but stops the stage with a plain message when the file is missing."""
    found = find_model_path(kind, name)
    if found is None:
        raise SystemExit(f"{stage_name}: {name} was not found in any {kind} folder. It is part of {source}; "
                         "run `scripts/studio.sh models` to download it.")
    return found
