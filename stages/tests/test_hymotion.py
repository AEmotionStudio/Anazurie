"""HY-Motion without ComfyUI: its packed text model, how a description is read, the way from noise to motion, and what
run.py asks of it. Small random networks stand in for the real ones."""

import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from conftest import STAGES, load


@pytest.fixture(scope="module")
def hy():
    """Under another name: Tencent's package, which it imports, is called hymotion as well."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    spec = importlib.util.spec_from_file_location("our_hymotion", STAGES / "animate" / "hymotion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_matrix_with_a_scale_for_every_block(hy, tmp_path):
    import torch
    from native import packed
    from safetensors.torch import save_file

    dice = torch.Generator().manual_seed(0)
    small = torch.randn(8, 12, generator=dice).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 3, generator=dice).to(torch.bfloat16)
    save_file({"a.weight": small, "a.weight_scale_inv": scale}, tmp_path / "a.safetensors")

    def build():
        made = torch.nn.Module()
        made.a = torch.nn.Linear(12, 8, bias=False)
        return made

    layer = packed.load("animate", build, tmp_path / "a.safetensors", "cpu", torch.float32).a
    whole = small.float() * scale.float().repeat_interleave(4, 0).repeat_interleave(4, 1)
    assert isinstance(layer, packed.Packed) and torch.equal(layer.unpacked(torch.float32), whole)
    x = torch.randn(5, 12, generator=dice)
    assert torch.allclose(layer(x), x @ whole.T, atol=1e-6)


def test_every_description_is_filled_up_to_the_same_length(hy):
    pytest.importorskip("tokenizers")
    cut = hy.words.qwen3()
    short, begin, real = hy.asked(cut, "Say what moves.", "A person walks")
    long, same, full = hy.asked(cut, "Say what moves.", "A person walks and turns " * 60)
    assert begin == same and len(short) == len(long) == full == begin + hy.LONGEST
    assert cut.decode(short[begin:real], skip_special_tokens=False) == "A person walks<|im_end|>\n"
    assert set(short[real:]) == {hy.FILL}


def test_a_description_is_read_layer_by_layer(hy, tmp_path, monkeypatch):
    import torch
    from native import flux2
    from safetensors.torch import save_file

    pytest.importorskip("tokenizers")
    torch.manual_seed(0)
    monkeypatch.setattr(hy, "READ_LAYERS", 2)
    monkeypatch.setattr(hy, "READ", 8)
    monkeypatch.setattr(hy, "INNER", 16)
    monkeypatch.setattr(hy, "QWEN", tmp_path / "small.safetensors")
    reader = torch.nn.Module()
    reader.model = torch.nn.Module()
    reader.model.embed_tokens = torch.nn.Embedding(151936, 8)
    reader.model.layers = torch.nn.ModuleList(flux2.ReaderLayer(8, 16) for _ in range(2))
    reader.model.norm = torch.nn.RMSNorm(8, eps=1e-6)
    save_file({name: value.contiguous() for name, value in reader.state_dict().items()}, hy.QWEN)
    done = []
    with torch.inference_mode():
        read = hy.read_long(["A person walks", "A person runs away"], "Say what moves.", "cpu", done.append)
        alone = hy.read_long(["A person walks"], "Say what moves.", "cpu", done.append)
    thoughts, real = read["A person walks"]
    assert thoughts.shape == (1, hy.LONGEST, 8) and real == 5  # three words, the mark for the end and a new line
    assert torch.equal(thoughts, alone["A person walks"][0])  # what else is read makes no difference
    assert not torch.allclose(thoughts[0, 1:3], read["A person runs away"][0][0, 1:3], atol=1e-3)
    assert torch.allclose(thoughts.square().mean(-1).sqrt(), torch.ones(1, hy.LONGEST), atol=1e-3) and done == [0, 0.5] * 2


def test_clip_is_read_at_the_end_of_the_text(hy):
    import torch

    torch.manual_seed(0)
    clip = hy.Clip(known=50, width=16, heads=2, layers=2, longest=10).eval()
    with torch.no_grad():
        text = clip(torch.tensor([[48, 3, 7, 49]]))
        assert text.shape == (1, 16)
        assert torch.allclose(text, clip(torch.tensor([[48, 3, 7, 49, 5, 6]])), atol=1e-6)  # nothing after the end is seen
        assert not torch.allclose(text, clip(torch.tensor([[48, 7, 3, 49]])), atol=1e-3)


@pytest.fixture
def motion(hy):
    """A network whose way is straight: to 1 without a description, and to 3 with one."""
    import torch

    pytest.importorskip("torchdiffeq")
    asked = []

    def network(x, timesteps, vtxt_input, ctxt_input, x_mask_temporal, ctxt_mask_temporal):
        asked.append((x_mask_temporal, ctxt_mask_temporal, ctxt_input))
        return vtxt_input.expand_as(x).clone()

    made = object.__new__(hy.Motion)
    made.network, made.asked = network, asked
    made.nothing = torch.ones(1, 1, 1), torch.zeros(1, 1, 2)
    made.mean, made.spread = torch.full((4,), 10.0), torch.tensor([1.0, 2.0, 1.0, 1e-4])
    return made


def test_the_way_from_noise_to_motion(motion):
    import torch

    done = []
    three, long = torch.full((1, 1, 1), 3.0), torch.ones(1, 6, 2)
    noise = torch.randn((1, 360, 4), generator=torch.Generator().manual_seed(7))[:, :30]
    guided = motion(three, long, 4, 30, 7, 5.0, done.append)
    far = noise + 1 + 5 * (3 - 1)
    assert guided.shape == (1, 30, 4)
    assert torch.allclose(guided[..., :3], far[..., :3] * motion.spread[:3] + 10, atol=1e-4)
    assert (guided[..., 3] == 10).all()  # a number that never changed in training stays what it was
    seen, text, words = motion.asked[0]
    assert seen.sum(1).tolist() == [30, 30] and text.sum(1).tolist() == [4, 4]
    assert (words[0] == 0).all() and (words[1] == 1).all()
    assert done == sorted(done) and 0 <= done[0] and done[-1] <= 1

    motion.asked.clear()
    alone = motion(three, long, 4, 30, 7, 1.0, done.append)
    assert len(motion.asked[0][0]) == 1 and torch.allclose(alone[..., 0], noise[..., 0] + 3 + 10, atol=1e-4)


def test_a_clip_begins_at_the_middle_and_stands_on_the_ground(hy, monkeypatch):
    import torch

    theirs = ModuleType("hymotion.pipeline.motion_diffusion")
    theirs.MotionGeneration = SimpleNamespace(smooth_with_slerp=lambda x, sigma: x, smooth_with_savgol=lambda x, window_length, polyorder: x)
    for name in ("hymotion", "hymotion.pipeline"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "hymotion.pipeline.motion_diffusion", theirs)

    class Body:
        def forward_batch(self, asked, chunk_size):
            joints = asked["trans"][:, :, None].repeat(1, 1, 52, 1)
            return {"keypoints3d": joints, "vertices": joints - torch.tensor([0.0, 0.9, 0.0])}

    made = torch.zeros(1, 3, 201)
    made[0, :, :3] = torch.tensor([[5.0, 1.0, 2.0], [6.0, 0.8, 2.0], [7.0, 1.0, 2.0]])
    made[0, :, 3:135] = torch.arange(132.0)
    clip = hy.posed(made, Body())
    assert clip["rot6d"].shape == (3, 22, 6) and clip["rot6d"][0, 1].tolist() == [6, 7, 8, 9, 10, 11]
    assert clip["keypoints3d"].shape == (3, 22, 3)
    np.testing.assert_allclose(clip["keypoints3d"][:, 0], [[0, 1.1, 0], [1, 0.9, 0], [2, 1.1, 0]], atol=1e-6)


@pytest.fixture
def stage(tmp_path, monkeypatch):
    run = load("animate")
    monkeypatch.setattr(run, "STAGE_DIR", tmp_path)
    (tmp_path / "kept").mkdir()
    told = []
    return run, tmp_path, told, SimpleNamespace(out_dir=tmp_path, progress=lambda *a: told.append(a), params={"seconds": 5.0, "seed": 3, "guidance": 5.0})


def test_what_run_asks_for(stage):
    run, folder, told, about = stage
    (folder / "hymotion.py").write_text("print('Loading')\nprint('{\"done\": 0.5}')\n")
    files = run.run_hy_motion(about, [("Walk", "A person walks"), ("Run", "A person runs")], folder / "kept")
    assert [file.name for file in files] == ["clip00.npz", "clip01.npz"]
    request = json.loads((folder / "kept" / "request.json").read_text())
    assert request["clips"] == [{"prompt": "A person walks", "frames": 150, "seed": 3}, {"prompt": "A person runs", "frames": 150, "seed": 4}]
    assert told == [("motion", 0.425, "Writing the motion")]


def test_a_card_without_room_is_a_fault_that_may_pass(stage, capsys):
    run, folder, _, about = stage
    (folder / "hymotion.py").write_text("raise SystemExit('animate: the graphics card ran out of memory. Was another program using it?')\n")
    with pytest.raises(SystemExit, match="see animate/hymotion.log"):
        run.run_hy_motion(about, [("Walk", "A person walks")], folder / "kept")
    assert "crashed" in capsys.readouterr().out
