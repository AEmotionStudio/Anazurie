"""Shared helpers for stage entry points. Standard library only.

Stage contract
--------------
Every stage is started as::

    <stage python> run.py --job <job dir> [--params <params.json>]

* Inputs are read from the job folder (earlier stages' ``result.json`` files
  and ``<job>/input/``).
* Outputs are written to ``<job>/<stage name>/``.
* Settings come from ``--params`` or ``<job>/<stage name>/params.json``;
  missing keys fall back to the defaults in the stage's ``stage.toml``.
* Progress is reported as one JSON object per line on stdout.
* On success ``<job>/<stage name>/result.json`` is written and the exit code
  is 0. Any other exit code means failure; ``result.json`` is not written.
* A failure that may not happen again is told apart by an ``error`` event with
  the reason ``crashed`` or ``gpu_busy``: the server then runs the stage once
  more. So it does when the stage itself is ended by a crash.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

GPU_CRASH = re.compile(r"out ?of ?memory|CUDA error|cuDNN error|CUBLAS|NVML", re.IGNORECASE)


def crashed(message: str) -> SystemExit:
    """What to raise when something broke that may well work on a second try, such as a program that died."""
    print(json.dumps({"event": "error", "reason": "crashed"}), flush=True)
    return SystemExit(message)


def child_failed(message: str, code: int, said: str = "") -> SystemExit:
    """What to raise when a program the stage started has failed: a crash if a signal ended it or the graphics card let
    it down, and otherwise a fault that would come again."""
    return crashed(message) if code < 0 or code > 128 or GPU_CRASH.search(said) else SystemExit(message)


def _uncaught(kind: type[BaseException], error: BaseException, trace: Any) -> None:
    if issubclass(kind, MemoryError) or GPU_CRASH.search(f"{kind.__name__}: {error}"):
        crashed("")
    sys.__excepthook__(kind, error, trace)


class Stage:
    def __init__(self, stage_dir: Path, argv: list[str] | None = None) -> None:
        sys.excepthook = _uncaught
        self.stage_dir = stage_dir.resolve()
        with open(self.stage_dir / "stage.toml", "rb") as fh:
            self.manifest = tomllib.load(fh)
        self.name: str = self.manifest["name"]

        parser = argparse.ArgumentParser(description=self.manifest.get("title", self.name))
        parser.add_argument("--job", required=True, type=Path, help="job folder")
        parser.add_argument("--params", type=Path, help="settings JSON (default: <job>/<stage>/params.json)")
        args = parser.parse_args(argv)

        self.job_dir: Path = args.job.resolve()
        if not self.job_dir.is_dir():
            parser.error(f"job folder does not exist: {self.job_dir}")
        self.out_dir = self.job_dir / self.name
        self.out_dir.mkdir(parents=True, exist_ok=True)

        params_path = args.params or (self.out_dir / "params.json")
        given: dict[str, Any] = {}
        if params_path.is_file():
            given = json.loads(params_path.read_text())
        self.params = self._resolve_params(given)
        self._use_neutral_pose()
        self._started = time.monotonic()
        self._timings: dict[str, float] = {}

    def _resolve_params(self, given: dict[str, Any]) -> dict[str, Any]:
        known = {s["key"]: s for s in self.manifest.get("settings", [])}
        unknown = sorted(set(given) - set(known))
        if unknown:
            raise SystemExit(f"{self.name}: unknown settings: {', '.join(unknown)}")
        resolved: dict[str, Any] = {}
        for key, spec in known.items():
            value = given.get(key, spec.get("default"))
            if value is not None:
                lo, hi = spec.get("min"), spec.get("max")
                if lo is not None and value < lo or hi is not None and value > hi:
                    raise SystemExit(f"{self.name}: setting {key}={value} is outside {lo}..{hi}")
                choices = spec.get("choices")
                if choices and value not in choices:
                    raise SystemExit(f"{self.name}: setting {key}={value!r} is not one of {choices}")
            resolved[key] = value
        return resolved

    def _use_neutral_pose(self) -> None:
        """Read the picture redrawn by the pose stage where the settings name the one it was drawn from."""
        result = self.job_dir / "pose" / "result.json"
        if self.name in ("concept", "pose") or "image" not in self.params or not result.is_file():
            return
        made = json.loads(result.read_text())
        picture, source = made.get("outputs", {}).get("image"), made.get("metrics", {}).get("source")
        if picture and self.params["image"] in (None, "", source) and (self.job_dir / picture).is_file():
            self.params["image"] = picture

    def model_choice(self, key: str) -> str:
        """The model a setting names. The server replaces "auto" before it starts a stage; by hand it has to be named."""
        if self.params[key] == "auto":
            choices = next(s["choices"] for s in self.manifest["settings"] if s["key"] == key)
            raise SystemExit(f"{self.name}: started by hand, the setting {key} must name a model: {', '.join(choices[1:])}")
        return self.params[key]

    # -- reporting ---------------------------------------------------------

    def emit(self, event: str, **fields: Any) -> None:
        print(json.dumps({"event": event, "stage": self.name, **fields}), flush=True)

    def progress(self, step: str, fraction: float | None = None, message: str | None = None) -> None:
        now = time.monotonic()
        self._timings[step] = now
        self.emit("progress", step=step, fraction=fraction, message=message, elapsed=round(now - self._started, 1))

    def log(self, message: str) -> None:
        print(f"[{self.name}] {message}", file=sys.stderr, flush=True)

    def require_free_gpu(self, step: str, needed_mib: int = 9500) -> None:
        """Stop with a clear message when another program is holding the graphics card.

        The GPU stages need most of a 12 GB card. Starting anyway ends in an
        out-of-memory error minutes later, after the weights have been loaded.
        """
        needed_mib = int(os.environ.get("STUDIO_MIN_FREE_GPU_MIB", needed_mib))
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20, check=True,
            ).stdout.splitlines()[0]
            used, total = (int(x) for x in out.split(","))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            self.log("could not read GPU memory; continuing without the check")
            return
        free = total - used
        if free < needed_mib:
            self.emit("error", step=step, reason="gpu_busy", free_mib=free, needed_mib=needed_mib)
            raise SystemExit(
                f"{self.name}: another program is using the graphics card ({free} MiB free, about "
                f"{needed_mib} needed). Close it and run this stage again."
            )

    # -- inputs and outputs -------------------------------------------------

    def previous_result(self, stage_name: str) -> dict[str, Any]:
        path = self.job_dir / stage_name / "result.json"
        if not path.is_file():
            raise SystemExit(f"{self.name}: missing {path}; run the {stage_name} stage first")
        return json.loads(path.read_text())

    def job_path(self, relative: str) -> Path:
        """Resolve a path stored relative to the job folder, refusing escapes."""
        path = (self.job_dir / relative).resolve()
        if not path.is_relative_to(self.job_dir):
            raise SystemExit(f"{self.name}: path escapes the job folder: {relative}")
        return path

    def relative(self, path: Path) -> str:
        return str(path.resolve().relative_to(self.job_dir))

    def finish(self, outputs: dict[str, str], metrics: dict[str, Any] | None = None) -> None:
        result = {
            "stage": self.name,
            "params": self.params,
            "outputs": outputs,
            "metrics": metrics or {},
            "seconds": round(time.monotonic() - self._started, 1),
        }
        tmp = self.out_dir / "result.json.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(self.out_dir / "result.json")
        self.emit("done", outputs=outputs, seconds=result["seconds"])
