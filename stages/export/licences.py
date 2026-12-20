"""Which models made a character, and what their licences say about using it. The server notes the models of every stage in
job.json; this puts them into what is exported."""

from __future__ import annotations

import json
from pathlib import Path

FILE = "LICENCES.txt"
SUMMARY = {
    "noncommercial": "Made with models that may only be used non-commercially: {names}. Do not sell the result before you have read below and settled it with their publishers.",
    "conditions": "Made with models that allow commercial use within conditions: {names}.",
    "open": "All models used allow commercial use.",
}
TERMS = {"noncommercial": "the model is for non-commercial use only", "conditions": "commercial use with conditions", "open": "commercial use allowed"}


def models_of(job_dir: Path) -> list[dict]:
    """The models used by the stages that did something, each once, with the titles of the stages it was used in."""
    job = job_dir / "job.json"
    found: dict[str, dict] = {}
    for name, state in (json.loads(job.read_text()).get("stages", {}) if job.is_file() else {}).items():
        if state.get("status") != "done" or state.get("skipped"):
            continue
        for model in state.get("models", []):
            found.setdefault(model["id"], {**model, "stages": []})["stages"].append(name)
    return list(found.values())


def verdict(models: list[dict]) -> str:
    for terms, text in SUMMARY.items():
        names = [m["title"] for m in models if m["terms"] == terms]
        if names:
            return text.format(names=", ".join(names))
    return "It was not recorded which models made this, so look up their licences before you use it commercially."


def text(models: list[dict]) -> str:
    out = ["Made with Anazurie. May it be used commercially?", "", verdict(models), ""]
    for m in models:
        out += [f"{m['title']} ({', '.join(m['stages'])})", f"  {m['licence']}: {TERMS[m['terms']]}", *([f"  {m['note']}"] if m.get("note") else []),
                f"  {m['url']}", ""]
    out += ["This is a summary, not legal advice; the licences themselves decide. The picture you started from has rights of its own."]
    return "\n".join(out) + "\n"
