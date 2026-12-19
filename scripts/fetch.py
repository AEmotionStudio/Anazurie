"""Download one model file and print where it is.

    <python> scripts/fetch.py <repo> <file> [revision]     a file from its original repository
    <python> scripts/fetch.py --mirror <file>              a file that only our mirror has

The original is tried first, at the version stages/mirror.json names when none is
given. When it is gone, or its contents are not the ones we tested, the file comes
from our mirror instead. Files that are already downloaded are not fetched again.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models" / "hf" / "hub"))
MIRROR = json.loads((ROOT / "stages" / "mirror.json").read_text())


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def known(repo: str, file: str) -> dict | None:
    """The mirror's entry for a file of an original repository."""
    return next((f for f in MIRROR["files"] if f.get("from", {}).get("repo") == repo and f["from"]["file"] == file), None)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def from_mirror(path: str) -> str:
    from huggingface_hub import hf_hub_download

    entry = next((f for f in MIRROR["files"] if f["path"] == path), None)
    if entry is None:
        raise SystemExit(f"{path} is not in the mirror")
    home = entry.get("in", MIRROR)  # HY-Motion has a repository of its own
    got = hf_hub_download(home["repo"], path, revision=home["revision"])
    if "sha256" in entry and sha256(Path(got)) != entry["sha256"]:
        raise SystemExit(f"{path} from {home['repo']} is damaged; delete {Path(got).resolve()} and try again")
    return got


def get(repo: str, file: str, revision: str | None = None) -> str:
    from huggingface_hub import hf_hub_download

    entry = known(repo, file)
    try:
        got = hf_hub_download(repo, file, revision=revision or (entry["from"]["revision"] if entry else None))
        if entry and "sha256" in entry and sha256(Path(got)) != entry["sha256"]:
            raise ValueError("the file is not the one Anazurie was tested with")
        return got
    except Exception as error:  # gone, behind a login, unreachable or changed: the mirror covers all of them
        if entry is None:
            raise
        say(f"{repo} could not be used ({type(error).__name__}: {str(error).strip().splitlines()[0][:150]})")
        say(f"fetching {file} from the mirror {entry.get('in', MIRROR)['repo']} instead")
        return from_mirror(entry["path"])


def get_repository(repo: str, patterns: list[str] | None = None) -> None:
    """Fetch the files of `repo` that the mirror lists, into the Hub cache, so that the repository's own
    name finds them offline."""
    from fnmatch import fnmatch

    entries = [f for f in MIRROR["files"] if f.get("from", {}).get("repo") == repo]
    entries = [f for f in entries if not patterns or any(fnmatch(f["from"]["file"], p) for p in patterns)]
    if not entries:
        raise SystemExit(f"stages/mirror.json lists nothing for {repo}; add it with scripts/make-mirror.py")
    home = Path(os.environ["HF_HUB_CACHE"]) / f"models--{repo.replace('/', '--')}"
    revision = entries[0]["from"]["revision"]
    for entry in entries:
        file = entry["from"]["file"]
        got = Path(get(repo, file, revision))
        place = home / "snapshots" / revision / file
        if not place.is_file():
            place.parent.mkdir(parents=True, exist_ok=True)
            place.unlink(missing_ok=True)
            place.symlink_to(got.resolve())
    # Programs ask for the version called "main", which a download by version does not set.
    (home / "refs").mkdir(parents=True, exist_ok=True)
    (home / "refs" / "main").write_text(revision)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--mirror":
        print(from_mirror(sys.argv[2]))
    elif len(sys.argv) in (3, 4) and not sys.argv[1].startswith("-"):
        print(get(*sys.argv[1:]))
    else:
        sys.exit(__doc__)
