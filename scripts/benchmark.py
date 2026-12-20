#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["pillow"]
# ///
"""Run the same characters every time and compare the figures, to see whether a change made things better or worse.

    scripts/benchmark.py                          every character that has no result yet under this name
    scripts/benchmark.py --only knight,dog        some of them
    scripts/benchmark.py --name new --from rig --of old
                                                  the characters of an earlier run again, from one stage on
    scripts/benchmark.py --name new --compare old     only compare two runs that are done
    scripts/benchmark.py --save-baseline          keep this run's figures as the ones to compare with

A character takes about 12 to 15 minutes. The jobs lie in benchmark/runs/<name>, apart from your own, and an interrupted
run goes on where it stopped. The figures only find what can be measured: look at the contact sheet as well.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = ROOT / "benchmark"
STUDIO = ROOT / "app/server/target/release/studio"
SEED = 1234  # for the drawing
NEEDED_GB = 5.0
# What is compared: name, whether more is better (None: neither), and the change that counts.
FIGURES = {
    "finished": (True, 0), "person_right": (True, 0), "rig_usable": (True, 0), "rig_penalty": (False, 0.05), "hands_inside": (False, 0.02),
    "below_floor": (False, 0.01), "torn_edges": (False, 0.005), "loop_gap": (False, 0.005), "foot_slide": (False, 0.01),
    "low_distance": (False, 0.0003), "colour_difference": (False, 0.004), "outline_difference": (False, 0.004),
    "squeezed_texture": (False, 0.005), "open_edges": (False, 20), "warnings": (False, 0), "seconds": (False, 90),
}
PICTURES = (("concept", "image"), ("pose", "image"), ("lowbake", "comparison"), ("rig", "pose_test"), ("animate", "clips"))


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def studio(root: Path, *words: str) -> int:
    return subprocess.run([str(STUDIO), "--root", str(root), *words]).returncode


def prepare(name: str) -> Path:
    """A project folder that borrows the stages and the models, with jobs of its own."""
    root = HOME / "runs" / name
    (root / "jobs").mkdir(parents=True, exist_ok=True)
    for part in ("stages", "models", "scripts"):
        link = root / part
        if not link.exists():
            link.symlink_to(ROOT / part)
    return root


def settings(character: dict, extra: list[str]) -> list[str]:
    chosen = {"concept.seed": SEED}
    if character.get("posed"):
        chosen["concept.pose"] = "as described"
    if character.get("animal"):
        chosen |= {"pose.enabled": "false", "animate.clips": character["animal"], "concept.pose": "as described"}
    if character.get("limbless"):
        chosen |= {"rig.body": "limbless", "concept.pose": "auto"}  # drawn stretched out
    words = [f"{key}={value}" for key, value in chosen.items()] + extra
    return [word for entry in words for word in ("--set", entry)]


def figures(job: Path, character: dict) -> dict:
    """The few numbers that say how a character came out."""
    results = {path.parent.name: read(path) for path in job.glob("*/result.json")}
    of = lambda stage: results.get(stage, {}).get("metrics", {})
    state = read(job / "job.json")
    failed = [name for name, stage in state.get("stages", {}).items() if stage.get("status") == "failed"]
    rig, low, bake = of("rig"), of("retopo"), of("lowbake").get("comparison", {})
    clips = list(of("animate").get("clips", {}).values())
    worst = lambda key: max((clip[key] for clip in clips if clip.get(key) is not None), default=None)
    penalties = [t["penalty"] for t in rig.get("tries", []) if t.get("penalty") is not None]
    found = {
        "finished": int(state.get("status") == "done" and bool(clips)),
        "person_right": int(bool(rig.get("humanoid")) == character["person"]) if rig else None,
        "rig_usable": int(bool(rig["usable"])) if "usable" in rig else None,
        "rig_penalty": min(penalties, default=None),
        "hands_inside": worst("hands_inside_body"), "below_floor": worst("below_floor"), "torn_edges": worst("torn_edges_worst_frame"),
        "loop_gap": worst("loop_gap"), "foot_slide": worst("foot_slide"),
        "low_distance": low.get("distance", {}).get("low_to_prepared", {}).get("mean"), "open_edges": low.get("open_edges"),
        "colour_difference": bake.get("colour_difference"), "outline_difference": bake.get("outline_difference"),
        "squeezed_texture": of("unwrap").get("squeezed_share"),
        "warnings": sum(len(result.get("warnings") or result.get("metrics", {}).get("warnings") or []) for result in results.values()),
        "seconds": round(sum(stage.get("seconds") or 0 for stage in state.get("stages", {}).values())),
    }
    said = [w for result in results.values() for w in (result.get("warnings") or result.get("metrics", {}).get("warnings") or [])]
    models = {stage: of(stage)["model"] for stage in ("concept", "pose", "animate") if isinstance(of(stage).get("model"), str)}
    return {"figures": found, "failed": failed, "said": said, "models": models}


def revision() -> str:
    run = lambda *words: subprocess.run(["git", "-C", str(ROOT), *words], capture_output=True, text=True).stdout.strip()
    return run("rev-parse", "--short", "HEAD") + (" with changes" if run("status", "--porcelain", "--untracked-files=no") else "")


def sheet(root: Path, done: dict) -> Path:
    """One row of pictures for each character."""
    from PIL import Image, ImageDraw

    high, rows = 260, []
    for name, entry in done.items():
        row = []
        for stage, key in PICTURES:
            job = root / "jobs" / entry["job"]
            made = read(job / stage / "result.json").get("outputs", {}).get(key)
            if made and (job / made).is_file():
                with Image.open(job / made) as picture:
                    row.append(picture.convert("RGB").resize((max(1, round(picture.width * high / picture.height)), high)))
        rows.append((name, row))
    wide = max((sum(p.width + 8 for p in row) for _, row in rows), default=100) + 110
    page = Image.new("RGB", (wide, (high + 8) * max(len(rows), 1)), "white")
    draw = ImageDraw.Draw(page)
    for k, (name, row) in enumerate(rows):
        x, y = 110, k * (high + 8)
        draw.text((8, y + 8), name, fill="black")
        for picture in row:
            page.paste(picture, (x, y))
            x += picture.width + 8
    path = root / "sheet.jpg"
    page.save(path, quality=88)
    return path


def compare(new: dict, old: dict, title: str) -> str:
    out = [f"Compared with {title}:"]
    better = worse = 0
    for name, entry in new["characters"].items():
        before = old["characters"].get(name)
        if before is None:
            out.append(f"  {name}: not in the other run")
            continue
        for key, (more, matters) in FIGURES.items():
            a, b = before["figures"].get(key), entry["figures"].get(key)
            if a == b:
                continue
            if a is None or b is None:
                out.append(f"  ?      {name:12} {key}: {a} -> {b}")
            elif abs(b - a) > matters:
                good = (b > a) == more
                better, worse = better + good, worse + (not good)
                out.append(f"  {'better' if good else 'WORSE '} {name:12} {key}: {a:g} -> {b:g}")
    return "\n".join([*out, f"  {better} figures better, {worse} worse; smaller changes are not shown"])


def table(done: dict) -> str:
    keys = ["finished", "person_right", "rig_usable", "rig_penalty", "hands_inside", "below_floor", "torn_edges", "low_distance", "squeezed_texture", "colour_difference", "warnings", "seconds"]
    show = lambda v: "-" if v is None else f"{v:g}"
    lines = [f"{'':12}" + "".join(f"{key[:13]:>14}" for key in keys)]
    for name, entry in done.items():
        lines.append(f"{name:12}" + "".join(f"{show(entry['figures'].get(key)):>14}" for key in keys) + ("  failed: " + ", ".join(entry["failed"]) if entry["failed"] else ""))
    return "\n".join(lines)


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--name", default="current", help="name of this run")
    ask.add_argument("--only", default="", help="characters, with commas between them")
    ask.add_argument("--set", action="append", default=[], metavar="STAGE.KEY=VALUE", help="change a setting for every character")
    ask.add_argument("--from", dest="start", help="begin at this stage, with the results of the run named by --of before it")
    ask.add_argument("--of", help="the earlier run that --from builds on")
    ask.add_argument("--compare", metavar="NAME", help="run nothing; compare with this run")
    ask.add_argument("--again", action="store_true", help="replace results this run already has")
    ask.add_argument("--keep-all", action="store_true", help="keep the bulky files of every job (about 200 MB each)")
    ask.add_argument("--save-baseline", action="store_true", help="write benchmark/baseline.json from this run")
    given = ask.parse_args()
    if any("/" in name or name.startswith(".") for name in (given.name, given.of or "", given.compare or "")):
        ask.error("a run's name cannot hold a slash or begin with a dot")
    if bool(given.start) != bool(given.of) or given.of == given.name:
        ask.error("--from and --of go together, and --of names another run")

    characters = tomllib.loads((HOME / "characters.toml").read_text())
    chosen = [word.strip() for word in given.only.split(",") if word.strip()] or list(characters)
    if unknown := [name for name in chosen if name not in characters]:
        ask.error(f"unknown: {', '.join(unknown)}; there are {', '.join(characters)}")

    root = HOME / "runs" / given.name
    result = read(root / "results.json") or {"characters": {}}
    done = result["characters"]
    if not given.compare and not given.save_baseline:
        if not STUDIO.is_file():
            ask.error("build the program first: scripts/studio.sh --help")
        root = prepare(given.name)
        earlier = read(HOME / "runs" / given.of / "results.json").get("characters", {}) if given.of else {}
        for name in chosen:
            if name in done and not given.again:
                continue
            if shutil.disk_usage(HOME).free < NEEDED_GB * 1e9:
                print(f"Stopped before {name}: less than {NEEDED_GB:g} GB free on the disk.", file=sys.stderr)
                break
            print(f"\n== {name} ==", flush=True)
            before = {path.name for path in (root / "jobs").iterdir()}
            began = time.time()
            if given.start:
                if name not in earlier:
                    print(f"not in the run {given.of}; left out", file=sys.stderr)
                    continue
                job = earlier[name]["job"]
                if job in before:
                    shutil.rmtree(root / "jobs" / job)
                shutil.copytree(HOME / "runs" / given.of / "jobs" / job, root / "jobs" / job)
                code = studio(root, "rerun", job, "--from", given.start, *[word for entry in given.set for word in ("--set", entry)])
            else:
                code = studio(root, "run", "--prompt", characters[name]["prompt"], "--name", name, "--preset", "animated-character",
                              *settings(characters[name], given.set))
                made = sorted({path.name for path in (root / "jobs").iterdir()} - before)
                if not made:
                    print("No job was made, so something is wrong with the setup; stopped.", file=sys.stderr)
                    return 1
                job = made[-1]
            if code < 0 or code == 130:
                print("Interrupted.", file=sys.stderr)
                return 1
            if name in done and done[name]["job"] != job:
                shutil.rmtree(root / "jobs" / done[name]["job"], ignore_errors=True)
            done[name] = {"job": job, "revision": revision(), "date": time.strftime("%Y-%m-%d", time.localtime(began)), **figures(root / "jobs" / job, characters[name])}
            done = result["characters"] = {key: done[key] for key in characters if key in done}
            (root / "results.json").write_text(json.dumps(result, indent=1) + "\n")
            if not given.keep_all:
                studio(root, "slim", job)
    if not done:
        ask.error(f"the run {given.name} has no results")

    print("\n" + table(done))
    for name, entry in done.items():
        for line in entry["said"]:
            print(f"{name}: {line}")
    print(f"\nPictures: {sheet(root, done)}")
    baseline = HOME / "baseline.json"
    if given.save_baseline:
        kept = {name: {key: value for key, value in entry.items() if key != "job"} for name, entry in done.items()}
        baseline.write_text(json.dumps({"characters": kept}, indent=1) + "\n")
        print(f"Saved as {baseline}")
        return 0
    other = read(HOME / "runs" / given.compare / "results.json") if given.compare else read(baseline)
    if given.compare and not other:
        ask.error(f"the run {given.compare} has no results")
    if other:
        print("\n" + compare(result, other, given.compare or "the baseline"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
