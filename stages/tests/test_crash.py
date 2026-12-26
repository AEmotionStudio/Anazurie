"""A step that breaks says whether another try is worth it; the server then runs it once more (app/server/src/jobs.rs)."""

import json
import subprocess
import sys

import pytest
from conftest import STAGES
from stagelib import child_failed


def reasons(text: str) -> list[str]:
    events = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
    return [e["reason"] for e in events if e["event"] == "error" and "reason" in e]


@pytest.mark.parametrize(("code", "said", "worth_it"), [
    (-11, "", True), (-9, "", True), (137, "", True), (1, "torch.OutOfMemoryError: CUDA out of memory.", True),
    (1, "RuntimeError: CUDA error: an illegal memory access was encountered", True), (1, "ValueError: no faces", False), (2, "", False)])
def test_a_program_that_failed(capsys, code, said, worth_it):
    stopped = child_failed("parts: it failed", code, said)
    assert isinstance(stopped, SystemExit) and str(stopped) == "parts: it failed"
    assert reasons(capsys.readouterr().out) == (["crashed"] if worth_it else [])


@pytest.mark.parametrize(("error", "worth_it"), [
    ("MemoryError()", True), ("RuntimeError('cuDNN error: CUDNN_STATUS_INTERNAL_ERROR')", True), ("ValueError('no faces')", False), ("SystemExit('no picture')", False)])
def test_an_error_nobody_caught(tmp_path, error, worth_it):
    program = f"import sys; sys.path.insert(0, {str(STAGES)!r})\nfrom pathlib import Path\nfrom stagelib import Stage\n" \
              f"Stage(Path({str(STAGES / 'export')!r}), ['--job', {str(tmp_path)!r}])\nraise {error}"
    ran = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert ran.returncode == 1 and error.split("(")[1].strip("')") in ran.stderr
    assert reasons(ran.stdout) == (["crashed"] if worth_it else [])


def test_a_shape_step_ended_by_a_signal(monkeypatch, capsys, tmp_path):
    """The step runs in a program of its own; killed, it cannot say so itself."""
    pytest.importorskip("trimesh")
    from conftest import load
    geometry = load("geometry")
    monkeypatch.setattr(geometry, "plan_steps", lambda stage: ["refine"])
    for code, worth_it in ((-11, True), (137, True), (1, False)):
        monkeypatch.setattr(geometry.subprocess, "call", lambda *a, code=code, **k: code)
        stage = geometry.Stage(STAGES / "geometry", ["--job", str(tmp_path)])
        monkeypatch.setattr(stage, "require_free_gpu", lambda *a: None)
        with pytest.raises(SystemExit):
            geometry.orchestrate(stage)
        assert reasons(capsys.readouterr().out)[-1:] == (["crashed"] if worth_it else [])


def test_comfyui_gone_before_the_workflow_is_sent(monkeypatch, capsys):
    import comfylib
    from types import SimpleNamespace
    comfy = comfylib.Comfy.__new__(comfylib.Comfy)
    comfy.stage, comfy.base = SimpleNamespace(name="texture"), "http://127.0.0.1:9"  # nobody listens there
    done = SimpleNamespace(set=lambda: None, wait=lambda timeout: None)
    monkeypatch.setattr(comfylib, "ProgressWatcher", lambda *a: SimpleNamespace(start=lambda: None, connected=done, stopped=done))
    with pytest.raises(SystemExit, match="did not take the workflow"):
        comfy.run({}, {}, {}, 1)
    assert reasons(capsys.readouterr().out) == ["crashed"]
