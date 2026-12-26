"""Every model the setups fetch is in our mirror."""

import json
import re
import tomllib

from conftest import STAGES

SCRIPTS = STAGES.parent / "scripts"
FILES = json.loads((STAGES / "mirror.json").read_text())["files"]


def test_what_the_scripts_ask_the_mirror_for_is_there():
    paths = {f["path"] for f in FILES}
    for name in ("setup-face.sh", "setup-hair.sh"):
        asked = [a for a in re.findall(r"\bfetch ([\w./-]+/[\w./-]+) ", (SCRIPTS / name).read_text())]
        assert asked and set(asked) <= paths, name
    hair = re.findall(r"^([0-9a-f]{64}) ((?:ckpt|data)/\S+)$", (SCRIPTS / "setup-hair.sh").read_text(), flags=re.M)
    assert len(hair) == 9 and {f"hairdeck/{path}" for _, path in hair} <= paths
    library = (SCRIPTS / "setup-library.sh").read_text()
    commit = re.search(r"^COMMIT=(\w{12})", library, flags=re.M)[1]
    clips = next(f for f in FILES if f["path"] == f"mesh2motion/mesh2motion-{commit}.tar")
    assert clips["sha256"] in library


def test_every_listed_download_is_there_at_its_version():
    known = {(f["from"]["repo"], f["from"]["file"]): f["from"]["revision"] for f in FILES if "from" in f}
    for model in tomllib.loads((STAGES / "models.toml").read_text())["model"]:
        for item in model.get("downloads", []):
            if "file" in item:
                assert known[item["repo"], item["file"]] == item.get("revision", known[item["repo"], item["file"]]), model["id"]
            else:
                assert any(repo == item["repo"] for repo, _ in known), model["id"]
    for name in ("mocapanything", "geosam2"):
        text = (SCRIPTS / f"setup-{name}.sh").read_text()
        for key, repo in re.findall(r"^(\w+)_REPO=([\w.-]+/[\w.-]+)$", text, flags=re.M):
            assert re.search(rf"^{key}_REVISION=(\w+)$", text, flags=re.M)[1] in {v for (r, _), v in known.items() if r == repo}, repo
