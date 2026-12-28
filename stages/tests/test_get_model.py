"""scripts/get-model.py and fetch.py: a model that is in one of the folders the stages search is not fetched, and what is
left on stderr when a set-up script fails is what the page shows as the reason."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "get-model.py"


def project(tmp_path: Path, models: str) -> None:
    for folder in ("scripts", "stages", "models"):
        (tmp_path / folder).mkdir()
    for needed in ("get-model.py", "fetch.py"):
        shutil.copy(SCRIPT.parent / needed, tmp_path / "scripts")
    shutil.copy(SCRIPT.parents[1] / "stages" / "modelfiles.py", tmp_path / "stages")
    (tmp_path / "stages" / "mirror.json").write_text('{"files": []}')
    (tmp_path / "stages" / "models.toml").write_text(f'[[model]]\nid = "x"\ntitle = "X"\nterms = "open"\nlicence = "MIT"\n{models}\n')


def run(tmp_path: Path, *words: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "MAIN_COMFY_MODELS": str(tmp_path / "theirs"), "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1"}
    return subprocess.run([sys.executable, *words], cwd=tmp_path, env=env, capture_output=True, text=True)


def test_the_reason_is_the_scripts_own(tmp_path):
    project(tmp_path, 'run = ["sh scripts/fails.sh"]')
    (tmp_path / "scripts" / "fails.sh").write_text("echo working\necho install the library >&2\nexit 3\n")
    done = run(tmp_path, "scripts/get-model.py", "x")
    assert done.returncode != 0
    assert done.stderr.strip().splitlines()[-1] == "install the library"
    assert "stopped with code 3" in done.stdout


def test_a_model_of_a_comfyui_on_this_computer_is_used(tmp_path):
    project(tmp_path, 'downloads = [{ repo = "o/n", file = "deep/a.safetensors", to = "vae" }]')
    theirs = tmp_path / "theirs" / "vae" / "more" / "a.safetensors"
    theirs.parent.mkdir(parents=True)
    theirs.write_text("x")
    done = run(tmp_path, "scripts/get-model.py", "x")
    assert done.returncode == 0 and "already there: a.safetensors" in done.stdout, done.stderr
    done = run(tmp_path, "scripts/fetch.py", "--model", "vae/a.safetensors", "o/n", "deep/a.safetensors")
    assert done.stdout.strip() == str(theirs)
    assert not (tmp_path / "models" / "comfy").exists()


def test_a_fetched_model_goes_where_the_stages_look(tmp_path):
    pytest.importorskip("huggingface_hub")
    project(tmp_path, "")
    kept = tmp_path / "hub" / "models--o--n" / "snapshots" / ("0" * 40) / "deep" / "a.safetensors"
    kept.parent.mkdir(parents=True)
    kept.write_text("x")
    place = tmp_path / "models" / "comfy" / "vae" / "b.safetensors"
    place.parent.mkdir(parents=True)
    place.symlink_to("gone")
    done = run(tmp_path, "scripts/fetch.py", "--model", "vae/b.safetensors", "o/n", "deep/a.safetensors", "0" * 40)
    assert done.stdout.strip() == str(place), done.stderr
    assert place.read_text() == "x"
