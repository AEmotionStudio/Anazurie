"""Runs PartLLM: which part of the model does each point of its surface belong to, and what is that part called.

    vendor/.venv/bin/python partllm.py --models <folder> --input points.npz --output <folder> --parts 0,10

Started by run.py as its own process, in PartLLM's own environment (scripts/setup-parts.sh). ``points.npz`` holds
``points`` (N x 3), ``normals`` (N x 3) and ``colours`` (N x 3, 0-255). For each number asked for (0: PartLLM decides)
``parts_<number>.npz`` gets ``scores`` (one row per part, the last row for "none of them") and ``names``.

    vendor/.venv/bin/python partllm.py --convert <downloaded folder> --models <folder>

makes the weights used here from the published ones: the language model in 8 bits, without the parts of the download
that are never used (an older point encoder, and the output layer, which repeats the input layer). That brings a job's
weights from 8.7 GB to 4.9 GB.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["QWEN3VL_DISABLE_VISUAL"] = "1"  # the picture encoder is not in the weights: PartLLM looks at points
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

STAGE_DIR = Path(__file__).resolve().parent
CODE = STAGE_DIR / "vendor" / "PartLLM"
WEIGHTS = "partllm_int8.safetensors"
CONFIG_FILES = ("added_tokens.json", "chat_template.jinja", "config.json", "generation_config.json", "merges.txt", "preprocessor_config.json",
                "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json")
PROGRESS_PREFIX = "[partllm progress]"
MOST_PARTS = 64  # more than this means the model is repeating itself
PROMPTS = {  # PartLLM was trained on these sentences
    "decide": "Please segment and name all parts of this 3D object in <point_cloud>.",
    "count": "Please segment and name about {n} parts of this 3D object in <point_cloud>.",
}


def progress(percent: float, text: str) -> None:
    print(f"{PROGRESS_PREFIX} {percent:.0f} {text}", flush=True)


# -- weights ------------------------------------------------------------------------


def used(key: str) -> bool:
    return not key.startswith("model.point_cloud_model.") and key != "lm_head.weight"


def is_packed(key: str, shape) -> bool:
    """The big matrices of the language model's layers are the ones kept in 8 bits."""
    return key.startswith("model.language_model.layers.") and key.endswith(".weight") and len(shape) == 2


def fetch(repo: str, revision: str, name: str, folder: Path) -> None:
    """Put a file into `folder`, from our mirror, or from the original when the mirror fails. Not through the Hub cache,
    so that a file can be deleted once it is converted."""
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from fetch import MIRROR, known, sha256

    entry = known(repo, name)
    if entry and entry["from"]["revision"] != revision:
        entry = None
    for place in ("mirror", "original") if entry else ("original",):
        try:
            if place == "mirror":
                got = Path(hf_hub_download(MIRROR["repo"], entry["path"], revision=MIRROR["revision"], local_dir=folder))
                got = got.replace(folder / name)
            else:
                got = Path(hf_hub_download(repo, name, revision=revision, local_dir=folder))
            if entry and "sha256" in entry and sha256(got) != entry["sha256"]:
                got.unlink()
                raise RuntimeError("not the file Anazurie was tested with")
            return
        except Exception as error:
            if place == "original":
                raise
            print(f"{name}: the mirror could not be used ({type(error).__name__}: {(str(error).strip().splitlines() or [''])[0][:150]}); trying {repo}", file=sys.stderr, flush=True)


def convert(source: Path, models: Path, download: str | None = None) -> None:
    """With ``download`` ("owner/name@revision") each file is fetched when its turn comes and deleted after it, to need less disk."""
    def get(name: str) -> None:
        if download:
            fetch(*download.split("@"), name, source)

    for name in ("model.safetensors.index.json", *CONFIG_FILES):
        get(name)
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    tensors: dict[str, torch.Tensor] = {}
    worst = 0.0
    for shard in sorted(set(index.values())):
        get(shard)
        with safe_open(str(source / shard), "pt") as file:
            for key in file.keys():
                if not used(key):
                    continue
                value = file.get_tensor(key)
                if not is_packed(key, value.shape):
                    tensors[key] = value.clone()  # its own memory, so that the file can go
                    continue
                full = value.float()
                scale = full.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
                packed = torch.round(full / scale).clamp(-127, 127).to(torch.int8)
                worst = max(worst, float((packed.float() * scale - full).norm() / full.norm()))
                tensors[key] = packed
                tensors[key.removesuffix("weight") + "scale"] = scale
        if download:
            (source / shard).unlink()
    models.mkdir(parents=True, exist_ok=True)
    for name in CONFIG_FILES:
        shutil.copyfile(source / name, models / name)
    made = models / (WEIGHTS + ".part")
    save_file(tensors, str(made), {"made_from": "Czvvd/PartLLM", "by": "Anazurie"})
    made.chmod(0o644)
    made.replace(models / WEIGHTS)
    print(f"{models / WEIGHTS}: {(models / WEIGHTS).stat().st_size / 1e9:.1f} GB; largest rounding error of a layer {100 * worst:.2f}%")


class PackedLinear(torch.nn.Module):
    """A linear layer whose weights stay in 8 bits on the card and are unpacked one layer at a time."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale.to(torch.bfloat16))
        self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, (self.weight.to(x.dtype) * self.scale.to(x.dtype)), self.bias)


def load_model(models: Path):
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen3_vl import mask_decoder, utonia
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLModel, Qwen3VLTextRotaryEmbedding

    # PartLLM's way through the model. Only this one file of its training package is needed, not the package.
    spec = importlib.util.spec_from_file_location("partllm_forward", CODE / "verl" / "models" / "transformers" / "qwen3_vl.py")
    forward = importlib.util.module_from_spec(spec)
    sys.modules["partllm_forward"] = forward
    spec.loader.exec_module(forward)
    Qwen3VLModel.forward = forward.qwen3_vl_base_forward

    def next_word(self, input_ids=None, labels=None, **kwargs):
        # As PartLLM's own, but only the last place is turned into words: doing so for all 4,000 takes over 1 GB.
        out = self.model(input_ids, **kwargs)
        return forward.Qwen3VLCausalLMOutputForPPO(logits=self.lm_head(out[0][:, -1:]), past_key_values=out.past_key_values)

    Qwen3VLForConditionalGeneration.forward = next_word

    def interpolate(x, index, weight):
        # As PartLLM's own, for one model, without a second copy of 480 MB.
        return x[0][index[0]].mul_(weight[0].unsqueeze(-1)).sum(-2)[None]

    mask_decoder.interpolate_features = interpolate

    config = AutoConfig.from_pretrained(models, local_files_only=True)
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration._from_config(config, dtype=torch.bfloat16)
    encoder = utonia.model.PointTransformerV3(
        in_channels=int(getattr(config, "utonia_in_channels", 9)), enc_mode=True, traceable=True, enc_channels=tuple(config.utonia_enc_channels),
    )

    state: dict[str, torch.Tensor] = {}
    encoder_state: dict[str, torch.Tensor] = {}
    files = [models / WEIGHTS] if (models / WEIGHTS).is_file() else sorted(models.glob("model-*.safetensors"))
    if not files:
        raise SystemExit(f"partllm: no weights in {models}")
    for path in files:
        with safe_open(str(path), "pt", device="cuda") as file:
            for key in file.keys():
                if key.startswith("model.utonia_model."):
                    encoder_state[key.removeprefix("model.utonia_model.")] = file.get_tensor(key).float()
                elif used(key):
                    state[key] = file.get_tensor(key)
    for key in [k for k in state if k.endswith(".scale")]:
        base = key.removesuffix(".scale")
        parent, _, name = base.rpartition(".")
        setattr(model.get_submodule(parent), name, PackedLinear(state.pop(base + ".weight"), state.pop(key), state.pop(base + ".bias", None)))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    model.lm_head.weight = model.model.language_model.embed_tokens.weight  # the same matrix, stored once
    missing = [k for k in missing if k != "lm_head.weight" and not isinstance(model.get_submodule(k.rpartition(".")[0]), PackedLinear)]
    if missing or unexpected:
        raise SystemExit(f"partllm: the weights do not fit the model (missing {missing[:3]}, unknown {list(unexpected)[:3]})")
    encoder_state.pop("embedding.mask_token", None)  # only for training
    encoder.load_state_dict(encoder_state)
    model.model.language_model.rotary_emb = Qwen3VLTextRotaryEmbedding(config=config.text_config)  # computed, not stored
    model.model.utonia_model = encoder.float()  # its sparse convolutions need full precision
    left = [name for name, value in [*model.named_parameters(), *model.named_buffers()] if value.is_meta]
    if left:
        raise SystemExit(f"partllm: not in the weights: {left[:3]}")
    model.to("cuda").eval()
    processor = AutoProcessor.from_pretrained(models, local_files_only=True)
    processor.num_pc_tokens = config.utonia_num_tokens
    return model, processor, utonia


# -- a run ----------------------------------------------------------------------------


def names_in(answer: str) -> list[str]:
    """The part names, one for each <|SEG|> of the answer, in order."""
    names = []
    for piece in answer.split("<|SEG|>")[:-1]:
        line = piece.strip().splitlines()[-1].strip() if piece.strip() else ""
        for token in ("<|BG|>", "<|im_end|>", "<|endoftext|>"):
            line = line.replace(token, "")
        try:
            line = str(json.loads(line).get("label", ""))
        except (json.JSONDecodeError, AttributeError):
            pass
        names.append(line.strip(" .,;:\"'"))
    return names


@torch.no_grad()
def segment(model, processor, cloud: dict, surface: torch.Tensor, parts: int, seed: int, report) -> tuple[np.ndarray, list[str], str]:
    from transformers import StoppingCriteria, StoppingCriteriaList

    seg, background = model.config.seg_token_id, model.config.bg_token_id
    sentence = PROMPTS["count"].format(n=parts) if parts else PROMPTS["decide"]
    before, after = sentence.split("<point_cloud>")
    content = [{"type": "text", "text": before}, {"type": "point_cloud", "point_cloud": surface}, {"type": "text", "text": after}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, point_clouds=surface, return_tensors="pt").to("cuda")
    start = inputs["input_ids"].shape[1]

    class Enough(StoppingCriteria):
        def __call__(self, ids, scores, **kwargs):
            found = int((ids[0, start:] == seg).sum())
            if ids[0, -1] == seg:
                report(found)
            return bool(ids[0, -1] == background) or found >= MOST_PARTS

    # The same 4096 points for writing the answer and for drawing the parts, chosen by the seed.
    model.model._partllm_fps_indices_cache = {"__seed__": seed}
    model.model._utonia_point_dict_cache = dict(cloud)
    ends = {int(background), int(processor.tokenizer.eos_token_id)}
    ids = model.generate(**inputs, max_new_tokens=4096, do_sample=False, stopping_criteria=StoppingCriteriaList([Enough()]), eos_token_id=sorted(ends))
    torch.cuda.empty_cache()
    answer = processor.decode(ids[0][start:], skip_special_tokens=False)
    written = ids[0, start:]
    if not (written == seg).any():
        raise SystemExit(f"partllm: no parts were found; it answered: {answer[:200]!r}")
    if not (written == background).any():  # it stopped early; the drawing step needs the closing token
        last = int((written == seg).nonzero()[-1]) + start + 1
        ids = torch.cat([ids[:, :last], ids.new_tensor([[background]])], dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), utonia_point_dict=dict(cloud))
    return out.mask_decoder_outputs[0].float().cpu().numpy(), names_in(answer), answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--convert", type=Path)
    parser.add_argument("--download", help="with --convert: owner/name@revision on Hugging Face")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--parts", default="0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.convert:
        convert(args.convert, args.models, args.download)
        return

    progress(0, "Loading PartLLM")
    began = time.monotonic()
    given = np.load(args.input)
    points, normals, colours = (given[k].astype(np.float32) for k in ("points", "normals", "colours"))
    low, high = points.min(axis=0), points.max(axis=0)
    points = (points - (low + high) / 2) / max(float(np.linalg.norm(high - low)), 1e-9)  # PartLLM's own frame
    model, processor, utonia = load_model(args.models)
    print(f"loaded in {time.monotonic() - began:.1f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB on the card", flush=True)

    np.random.seed(args.seed)
    transform = utonia.transform.default(getattr(model.config, "utonia_scale", 5.0), normalize_coord=True, apply_z_positive=False)
    cloud = utonia.data.collate_fn([transform({"coord": points.copy(), "color": colours.copy(), "normal": normals.copy()})])
    cloud = {k: v.to("cuda", torch.float32 if v.is_floating_point() else v.dtype) if isinstance(v, torch.Tensor) else v for k, v in cloud.items()}
    surface = torch.from_numpy(np.concatenate([points, colours / 255.0, np.zeros((len(points), 1), np.float32)], axis=1))[None].to(torch.bfloat16)

    wanted = [int(n) for n in args.parts.split(",")]
    for k, parts in enumerate(wanted):
        progress(20 + 75 * k / len(wanted), f"Finding about {parts} parts" if parts else "Finding the parts")
        t = time.monotonic()

        def report(found: int) -> None:
            done = min(1.0, found / (parts or 16))
            progress(20 + 75 * (k + done) / len(wanted), f"Found {found} part{'' if found == 1 else 's'}")

        scores, names, answer = segment(model, processor, cloud, surface, parts, args.seed, report)
        np.savez_compressed(args.output / f"parts_{parts}.npz", scores=scores.astype(np.float16), names=np.array(names))
        print(f"asked for {parts or 'any number'}: {len(names)} parts in {time.monotonic() - t:.1f} s: {', '.join(names)}", flush=True)
        if len(names) != len(scores) - 1:
            raise SystemExit(f"partllm: {len(names)} names for {len(scores) - 1} parts; it answered: {answer[:400]!r}")
    print(f"most graphics memory used: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    progress(100, "Done")


if __name__ == "__main__":
    main()
