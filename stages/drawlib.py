"""What the stages that draw have in common: which model does it, what is said meanwhile, and what a description names.

FLUX.2 klein 4B (Apache-2.0) and Qwen-Image 2.1 draw from words and redraw pictures as asked. MOSS-Image (Apache-2.0) draws
from words only: its edit add-on was tried for turnarounds and normal maps and did not keep to the picture.
"""

from __future__ import annotations

import re
import time

import kleinlib
import mosslib
import qwenlib

# Each with the share of the time that passes before it draws.
MODELS = {"flux-klein-4b": (kleinlib, "Klein", 0.6), "moss-image": (mosslib, "Moss", 0.2), "qwen-image": (qwenlib, "Qwen", 0.4)}

# The drawing model gives an animal human arms when the text speaks of arms at all, even to say that it has none
# (seen on a horse and a wolf). So a description that names one is left alone, unless it is said to stand upright.
ANIMALS = re.compile(r"\b(horse|pony|foal|donkey|zebra|unicorn|dog|puppy|cat|kitten|wolf|fox|lion|tiger|leopard|panther|cheetah|bear|"
                     r"cow|bull|ox|buffalo|bison|goat|sheep|lamb|pig|boar|deer|stag|elk|moose|camel|llama|giraffe|elephant|rhino\w*|"
                     r"hippo\w*|crocodile|alligator|lizard|turtle|tortoise|dinosaur|dragon|griffin|snake|python|cobra|worm|slug|snail|"
                     r"spider|scorpion|crab|insect|beetle|bird|eagle|owl|crow|raven|parrot|duck|chicken|fish|shark|dolphin|whale|"
                     r"quadruped|four-legged)(s|es)?\b|\bwolves\b", re.IGNORECASE)
UPRIGHT = re.compile(r"\b(upright|two legs|two-legged|bipedal|humanoid|anthropomorphic|[ta][- ]?pose)\b", re.IGNORECASE)

# Bodies without limbs. Coiled up, such a body touches itself, and the mesh grows together where it does.
LIMBLESS = re.compile(r"\b(snake|serpent|python|cobra|viper|rattlesnake|boa|eel|worm|earthworm)s?\b", re.IGNORECASE)


def names_limbless(text: str) -> bool:
    """Whether a description names a snake or the like, that is not said to stand upright."""
    return bool(LIMBLESS.search(text)) and not UPRIGHT.search(text)


def names_animal(text: str) -> bool:
    """Whether a description names an animal that is not said to stand upright."""
    return bool(ANIMALS.search(text)) and not UPRIGHT.search(text)


class Teller:
    """Passes on to the user how far a model is, in the stage's own words, and gives up when it takes too long."""

    def __init__(self, stage, reading: str, drawing: str, decoding: str):
        self.stage, self.reading, self.drawing, self.decoding = stage, reading, drawing, decoding
        self.begin()

    def begin(self) -> None:
        """The time starts to count, again."""
        self.end = time.monotonic() + 60 * int(self.stage.params["timeout_minutes"])

    def between(self, since: float, until: float, drawing: str = ""):
        """What a model reports to while the stage goes from one share of its work to another."""

        def report(word: str, share: float) -> None:
            if time.monotonic() > self.end:
                raise SystemExit(f"{self.stage.name}: gave up after {self.stage.params['timeout_minutes']} minutes")
            if word.startswith("Reading"):
                word = self.reading
            elif word.startswith("step"):
                word = f"{drawing or self.drawing}: {word}"
            self.stage.progress("work", round(since + (until - since) * share, 3), word or self.decoding)

        return report


def drawn(stage, choice: str, prompt: str, size: int, tell: Teller, after: list = ()):
    """One picture of about ``size`` x ``size`` pixels from words, or ``after`` pictures. Returns also the names of the model's
    files."""
    lib, painter, before = MODELS[choice]
    files = lib.files(stage.name)
    models = {key: path.name for key, path in files.items()}
    stage.log(f"models: {models}")
    stage.log(f"prompt: {prompt}")
    stage.require_free_gpu("start", lib.needs(size, prompt))
    # Qwen-Image looks at the pictures while it reads the words, klein when it draws.
    reading, drawing = {}, {}
    if after:
        reading, drawing = ({"after": after, "size": size}, {}) if lib is qwenlib else ({}, {"after": after})
    draw = getattr(lib, painter)(stage.name, [prompt], files, tell.between(0.02, before), **reading)
    return draw(prompt, int(stage.params["seed"]), size, report=tell.between(before, 0.96), last=True, **drawing), models
