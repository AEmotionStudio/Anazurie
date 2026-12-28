"""What the drawing stages share: which model draws and how it is asked, LoRAs, and BiRefNet. No graphics card and no models."""

import json
import subprocess
import sys

import pytest
from conftest import STAGES, load, wave
from PIL import Image

import birefnetlib
import drawlib
import kleinlib
import mosslib
import qwenlib

torch = pytest.importorskip("torch")
from native import lora, packed  # noqa: E402


def packed_file(path, plain, kind=packed.INT8):
    from safetensors.torch import save_file

    stored = packed.turned(plain)
    scale = stored.abs().amax(1, keepdim=True) / 127
    note = torch.tensor(list(json.dumps({"format": kind, "convrot": True, "convrot_groupsize": 256}).encode()), dtype=torch.uint8)
    save_file({"one.weight": (stored / scale).round().to(torch.int8), "one.weight_scale": scale, "one.comfy_quant": note, "two.weight": torch.ones(2, 3),
               "two.bias": torch.zeros(2)}, path)
    return packed.load("concept", lambda: torch.nn.ModuleDict({"one": torch.nn.Linear(256, 6, bias=False), "two": torch.nn.Linear(3, 2)}), path, "cpu", torch.float32)


def test_a_lora_changes_a_packed_matrix(tmp_path):
    from safetensors.torch import save_file

    plain, up, down = wave(6, 256, k=0.37), wave(6, 4, k=0.9), wave(4, 256, k=0.21)
    network = packed_file(tmp_path / "a.safetensors", plain)
    save_file({"diffusion_model.one.lora_up.weight": up, "diffusion_model.one.lora_down.weight": down, "diffusion_model.one.alpha": torch.tensor(8.0),
               "diffusion_model.two.diff_b": torch.tensor([1.0, 2.0]), "diffusion_model.two.diff": torch.ones(2, 3)}, tmp_path / "lora.safetensors")
    lora.put_on("concept", network, [(tmp_path / "lora.safetensors", 0.5)])
    assert network["one"].weight.dtype == torch.int8 and network["one"].weight.abs().amax() == 127
    assert torch.allclose(network["one"](torch.eye(256)).T, plain + up @ down, atol=0.05)
    assert network["two"].bias.tolist() == [0.5, 1.0] and network["two"].weight.unique().tolist() == [1.5]


@pytest.mark.parametrize("name", ["diffusion_model.three.lora_up.weight", "diffusion_model.one.lora_mid.weight", "one.something"])
def test_a_lora_for_another_network_is_refused(tmp_path, name):
    from safetensors.torch import save_file

    network = packed_file(tmp_path / "a.safetensors", wave(6, 256, k=0.37))
    save_file({name: torch.ones(6, 4), name.replace("_up", "_down"): torch.ones(4, 256)} if "_up" in name else {name: torch.ones(1)}, tmp_path / "lora.safetensors")
    with pytest.raises(SystemExit, match="concept: .*lora.safetensors is not the file this model needs"):
        lora.put_on("concept", network, [(tmp_path / "lora.safetensors", 1.0)])


def test_birefnet_fits_its_file_and_gives_a_mask(tmp_path, monkeypatch):
    pytest.importorskip("torchvision")
    import safetensors.torch

    from native.birefnet import BiRefNet

    network = BiRefNet(operations=torch.nn)
    assert len(network.state_dict()) == 754  # as many as in birefnet.safetensors
    with monkeypatch.context() as patched:  # a file of its size would fill a small disk
        patched.setattr(safetensors.torch, "load_file", lambda _: network.state_dict())
        solid = birefnetlib.BiRefNet("turnaround", tmp_path / "birefnet.safetensors", "cpu")
    monkeypatch.setattr(solid.network, "forward", lambda x: torch.where(x[:, :1] > 0, 20.0, -20.0))
    shown = Image.new("RGB", (300, 200), "black")
    shown.paste("white", (100, 0, 300, 200))
    mask = solid(shown)
    assert mask.size == (300, 200) and mask.mode == "L" and mask.getpixel((50, 100)) == 0 and mask.getpixel((250, 100)) >= 254
    (tmp_path / "broken.safetensors").write_bytes(b"not a model")
    with pytest.raises(SystemExit, match="turnaround: .*broken.safetensors is not the file"):
        birefnetlib.BiRefNet("turnaround", tmp_path / "broken.safetensors", "cpu")


@pytest.mark.parametrize("choice, lib, painter", [("flux-klein-4b", kleinlib, "Klein"), ("qwen-image", qwenlib, "Qwen"), ("moss-image", mosslib, "Moss")])
def test_each_model_is_asked_its_own_way(monkeypatch, stage_of, capsys, choice, lib, painter):
    asked = {}

    class Fake:
        def __init__(self, stage_name, texts, where, report, **more):
            asked.update(texts=texts, read=more)
            report("Reading the description", 0.5)

        def __call__(self, text, seed, size, report, last, **more):
            asked.update(text=text, seed=seed, size=size, last=last, drawn=more)
            report("step 1/4", 0.0)
            report("", 0.8)
            return "a picture"

    monkeypatch.setattr(lib, painter, Fake)
    monkeypatch.setattr(lib, "files", lambda _: {"unet": STAGES / "model.safetensors"})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    stage = stage_of("concept", {"seed": 5})
    after = [] if choice == "moss-image" else ["a photo"]
    made = drawlib.drawn(stage, choice, "an owl", 1280, drawlib.Teller(stage, "Reading it", "Drawing it", "Finishing it"), after)
    assert made == ("a picture", {"unet": "model.safetensors"})
    assert (asked["texts"], asked["text"], asked["seed"], asked["size"], asked["last"]) == (["an owl"], "an owl", 5, 1280, True)
    assert asked["read"] == ({"after": after, "size": 1280} if choice == "qwen-image" else {})
    assert asked["drawn"] == ({"after": after} if choice == "flux-klein-4b" else {})
    said = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"fraction"' in line]
    assert [line["message"] for line in said][-3:] == ["Reading it", "Drawing it: step 1/4", "Finishing it"]


def test_a_sheet_that_does_not_come_out_is_drawn_again(monkeypatch, stage_of):
    turnaround = load("turnaround")
    seeds = []

    class Fake:
        def __init__(self, stage_name, texts, where, report, after, size):
            assert after[0].size == (4 * size, size) and after[1] == "the photo"

        def __call__(self, text, seed, report):
            seeds.append(seed)
            sheet = Image.new("RGB", (400, 100), "white")
            for i in range(len(seeds) + 2):
                sheet.paste("black", (100 * i + 30, 10, 100 * i + 60, 90))
            return sheet

        def close(self):
            pass

    monkeypatch.setattr(qwenlib, "Qwen", Fake)
    stage = stage_of("turnaround", {"seed": 7, "tries": 2, "resolution": 1024})
    tell = drawlib.Teller(stage, "", "", "")
    sheet, columns, seed = turnaround.draw_sheet(stage, tell, {}, "the photo")
    assert seeds == [7, 8] and seed == 8 and columns == [(100 * i + 30, 100 * i + 60) for i in range(4)]
    seeds.clear()
    stage.params["tries"] = 1
    with pytest.raises(SystemExit, match="1 sheets in a row did not come out as four"):
        turnaround.draw_sheet(stage, tell, {}, "the photo")
    assert (stage.out_dir / "sheet.png").is_file()


def test_nothing_that_draws_loads_comfyui():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import birefnetlib, drawlib, kleinlib, mosslib, picturelib, qwenlib\n"
            "import native.flux2, native.lora, native.moss, native.packed, native.qwen, native.words\n"
            "print([m for m in sys.modules if m.split('.')[0] in ('comfy', 'comfylib', 'comfy_kitchen', 'comfy_aimdo')])")
    out = subprocess.run([sys.executable, "-c", code, str(STAGES)], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
    for stage in ("concept", "pose", "enhance", "turnaround"):
        assert "comfylib" not in (STAGES / stage / "run.py").read_text()
