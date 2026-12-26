"""scripts/get-model.py: what is left on stderr when a set-up script fails is what the page shows as the reason."""

import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "get-model.py"


def test_the_reason_is_the_scripts_own(tmp_path):
    for folder in ("scripts", "stages", "models"):
        (tmp_path / folder).mkdir()
    for needed in ("get-model.py", "fetch.py"):
        shutil.copy(SCRIPT.parent / needed, tmp_path / "scripts")
    (tmp_path / "stages" / "mirror.json").write_text('{"files": []}')
    (tmp_path / "stages" / "models.toml").write_text(
        '[[model]]\nid = "x"\ntitle = "X"\nterms = "open"\nlicence = "MIT"\nrun = ["sh scripts/fails.sh"]\n')
    (tmp_path / "scripts" / "fails.sh").write_text("echo working\necho install the library >&2\nexit 3\n")
    done = subprocess.run([sys.executable, "scripts/get-model.py", "x"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode != 0
    assert done.stderr.strip().splitlines()[-1] == "install the library"
    assert "stopped with code 3" in done.stdout
