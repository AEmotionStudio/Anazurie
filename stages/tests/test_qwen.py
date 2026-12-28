"""Qwen-Image 2.1 as Anazurie runs it, with small networks and made-up numbers: the real ones need a graphics card."""

import json

import pytest
from conftest import load, made_up, wave
from PIL import Image

import picturelib
import qwenlib

torch = pytest.importorskip("torch")
from native import flux2, qwen  # noqa: E402


@pytest.fixture
def small(monkeypatch):
    for name, value in {"WIDTH": 256, "HEADS": 2, "INNER": 768, "BLOCKS": 2, "READ": 64, "READ_INNER": 96, "READ_LAYERS": 2}.items():
        monkeypatch.setattr(qwen, name, value)


def test_the_networks_are_comfyuis(small, monkeypatch):
    # The numbers were made with ComfyUI 0.48.2's own classes, filled the same way; ours differed by less than a ten thousandth.
    with torch.inference_mode():
        network, text = made_up(qwen.Qwen()), wave(1, 20, 64, k=0.9)
        words = network.look_up(text)
        other = network.look_up(torch.cat([text[:, :12], -text[:, 12:]], dim=1))
        for one, two in zip(words.kept[1], other.kept[1]):
            assert torch.allclose(one[:, :, :12], two[:, :, :12], atol=1e-5) and not torch.allclose(one[:, :, 12:], two[:, :, 12:], atol=1e-2), "a word knows only those before it"
        for size, first in ((8, 6), [-1.26784, -1.26547, -1.25355, 1.27852]), ((5, 7), [1.30946, 1.2862, 1.28478, 1.30011]):
            for at_once in (1024, 10):
                monkeypatch.setattr(qwen, "AT_ONCE", at_once)
                way = network(wave(1, 64, *size, k=0.7), words, 0.7)
                assert way.shape == (1, 64, *size) and way.flatten()[:4].tolist() == pytest.approx(first, abs=1e-3)
        ids = torch.randint(0, 50, (1, 150), generator=torch.Generator().manual_seed(1))
        x, mask = wave(50, 64, k=0.33)[ids], torch.ones(150, 150, dtype=torch.bool).tril()
        for _ in range(2):
            x = made_up(flux2.ReaderLayer(64, 96))(x, *qwen.reader_turns([150], x), mask)
        assert x[0, -1, :4].tolist() == pytest.approx([-0.99095, -0.612, -0.26331, -0.0469], abs=1e-3)


def test_the_network_is_told_where_and_how_much_noise(small, monkeypatch):
    spots, levels = [], []
    places, waves = qwen.places, qwen.level_waves
    monkeypatch.setattr(qwen, "places", lambda ids, *rest: (spots.append(ids), places(ids, *rest))[1])
    monkeypatch.setattr(qwen, "level_waves", lambda level, device: (levels.append(level), waves(level, device))[1])
    with torch.inference_mode():
        network = made_up(qwen.Qwen()).to(torch.bfloat16)
        network(wave(1, 64, 5, 8, k=0.7), network.look_up(wave(1, 20, 64, k=0.9)), 0.978453)
    assert spots[0][[0, 7]].tolist() == [[0, 0, 0], [7, 7, 7]]
    assert spots[1][[0, 1, 8, -1]].tolist() == [[20, -3, -4], [20, -3, -3], [20, -2, -4], [20, 1, 3]], "after the words, the middle at 0"
    assert levels == [0, 0.98046875], "rounded twice, as in training: 978.453 -> 980, and 0.98 -> this"


def test_the_picture_is_comfyuis(monkeypatch):
    # Made in the same way. In 64 bits the two agreed to ten places.
    decoder, encoder = made_up(qwen.Decoder(4)).double(), made_up(qwen.Encoder(32)).double()
    with torch.inference_mode():
        whole = decoder(wave(1, 64, 6, 4, k=0.3).double())
        assert whole.shape == (1, 3, 96, 64) and whole.flatten()[:4].tolist() == pytest.approx([13.96475, 11.3957, -2.87731, -4.73754], abs=1e-3)
        seen = encoder(wave(1, 3, 64, 96, k=0.05).double())
        assert seen.shape == (1, 64, 4, 6) and seen.flatten()[:4].tolist() == pytest.approx([469.85092, -164.66976, 818.86816, 417.34778], abs=1e-2)
        monkeypatch.setattr(qwen, "STRIP", 2000)
        assert torch.allclose(decoder(wave(1, 64, 6, 4, k=0.3).double()), whole, atol=1e-8), "in strips it is the same"


def test_drawing_after_pictures_is_comfyuis(small):
    # Made in the same way, with two pictures of other shapes among the words.
    with torch.inference_mode():
        network, text = made_up(qwen.Qwen()), wave(1, 20, 64, k=0.9)
        known = network.look_up(text, [wave(1, 64, 4, 7, k=0.3), wave(1, 64, 5, 6, k=0.2)], [5, 11], (4, 7))
        assert known.place == 20 + 7 + 6 and known.kept[0][0].shape[2] == 20 + 28 + 30
        assert network(wave(1, 64, 4, 7, k=0.7), known, 0.7).flatten()[:4].tolist() == pytest.approx([0.06475, 0.92855, 1.27101, 1.12023], abs=1e-3)


def test_looking_at_a_picture_is_comfyuis(monkeypatch):
    for name, value in {"LOOK": 48, "LOOK_HEADS": 4, "LOOK_INNER": 64, "LOOKS": 3, "TOLD_AT": (0, 1), "READ": 64}.items():
        monkeypatch.setattr(qwen, name, value)
    with torch.inference_mode():
        words, told = made_up(qwen.Looker())(wave(1, 3, 96, 160, k=0.05))
    assert words.shape == (1, 15, 64) and words.flatten()[:4].tolist() == pytest.approx([0.864, -0.26488, 0.38468, -1.14267], abs=1e-3)
    assert len(told) == 2 and told[1].flatten()[:4].tolist() == pytest.approx([1.68055, 0.15063, -2.14974, 1.61126], abs=1e-3)


def test_a_picture_has_rows_and_columns_for_the_reader():
    cos, _ = qwen.reader_turns([4, (3, 5), 2], torch.zeros(1))
    turn = torch.arccos(cos[:, :3])  # the fastest of the order, the row and the column
    speed = 1 / 5e6 ** (torch.arange(3) / 64)
    last = cos[-1, :3]  # after the picture, the longer side is what counts
    assert torch.allclose(last, torch.cos(10 * speed), atol=1e-5)
    assert torch.allclose(cos[4 + 5 + 2, :3], torch.cos(torch.tensor([4, 4 + 1, 4 + 2]) * speed), atol=1e-5) and turn.shape == (21, 3)


def test_numbers_become_colours():
    made = torch.tensor([[[-1.0, 0.0]], [[1.0, 3.0]], [[-5.0, 0.5]]])[None]  # red, green and blue of one row
    picture = picturelib.picture(made)
    assert picture.size == (2, 1) and [picture.getpixel((x, 0)) for x in (0, 1)] == [(0, 255, 0), (127, 255, 191)]


@pytest.fixture
def where(small, monkeypatch, tmp_path):
    """Files of the right names with small networks in them, and the place for time that the file of the VAE has."""
    pytest.importorskip("tokenizers")
    from safetensors.torch import save_file

    decoder, encoder = qwen.Decoder, qwen.Encoder
    for name, value in {"LOOK": 48, "LOOK_HEADS": 4, "LOOK_INNER": 64, "LOOKS": 3, "TOLD_AT": (0, 1)}.items():
        monkeypatch.setattr(qwen, name, value)
    monkeypatch.setattr(qwen, "Decoder", lambda: decoder(4))
    layers = {f"model.layers.{i}.{k}": v.clone() for i in range(2) for k, v in made_up(flux2.ReaderLayer(64, 96)).state_dict().items()}
    layers = {k: v * 0.5 if k.startswith("model.layers.1.") else v for k, v in layers.items()}  # no two alike
    eyes = {f"model.visual.{k}": v.clone() for k, v in made_up(qwen.Looker()).state_dict().items()}
    save_file({"model.embed_tokens.weight": wave(151936, 64, k=0.33), **layers, **eyes}, tmp_path / "clip")
    save_file({k: v.clone() for k, v in made_up(qwen.Qwen()).state_dict().items()}, tmp_path / "unet")
    monkeypatch.setattr(qwen, "Encoder", lambda: encoder(32))
    timed = {k: v.unsqueeze(2) if v.dim() == 4 and ".middle.1." not in k else v.unsqueeze(1) if k.endswith("gamma") and ".middle.1." not in k else v
             for k, v in (made_up(decoder(4)).state_dict() | made_up(encoder(32)).state_dict()).items()}
    save_file({k: v.contiguous().clone() for k, v in timed.items()}, tmp_path / "vae")
    files = {key: tmp_path / key for key in ("clip", "unet", "vae")}
    yield files
    for file in files.values():  # pytest keeps its folders, and these are large
        file.unlink()


def test_the_whole_way(where, monkeypatch):
    seen, told, shown = [], [], []
    painter = qwenlib.Qwen("concept", ["an owl", "a fox"], where, device="cpu")
    forward, kept = painter.network.forward, dict(painter.known)

    def watched(now, words, level):
        seen.append((level, now.clone(), words))
        return forward(now, words, level) * 0 + 1

    monkeypatch.setattr(painter.network, "forward", watched)
    decode = painter.decoder.forward
    monkeypatch.setattr(painter.decoder, "forward", lambda x: (shown.append(x), decode(x))[1])
    picture = painter("a fox", 7, 64, lambda word, share: told.append(share), last=True)
    assert picture.size == (64, 64) and picture.mode == "RGB" and told == sorted(told)
    noise = torch.randn(1, 64, 4, 4, generator=torch.Generator().manual_seed(7))
    assert [level for level, *_ in seen] == [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568] and torch.equal(seen[0][1], noise)
    assert torch.allclose(shown[0], noise - 1, atol=1e-5), "from all noise to none, along the way the network says"
    assert all(words is kept["a fox"] for *_, words in seen) and painter.network is None
    # What the task says of itself is read but not passed on: im_start, user, line end, a, fox, im_end, line end, im_start, assistant, line end.
    assert [words.kept[0][0].shape[2] for words in kept.values()] == [words.place for words in kept.values()] == [10, 10]


def test_the_task_is_read_first(where, monkeypatch):
    """The words that are passed on were read after the task, each knowing only those before it."""
    heard = []
    look_up = qwen.Qwen.look_up
    monkeypatch.setattr(qwen.Qwen, "look_up", lambda self, text, *rest: (heard.append(text), look_up(self, text, *rest))[1])
    qwenlib.Qwen("concept", ["a fox", "a fox sleeps"], where, device="cpu")
    assert torch.allclose(heard[0][:, :5], heard[1][:, :5], atol=1e-5) and not torch.allclose(heard[0][:, 5:7], heard[1][:, 5:7], atol=1e-2)
    monkeypatch.setattr(qwenlib, "TASK", "<|im_start|>system\nSing.<|im_end|>\n")
    qwenlib.Qwen("concept", ["a fox"], where, device="cpu")
    # How it was when the real reader agreed with ComfyUI's to 0.03 %.
    assert heard[0][0, 0, :4].tolist() == pytest.approx([-0.16081, 0.05044, 0.21968, 0.58652], abs=1e-3)
    assert heard[0][0, -1, :4].tolist() == pytest.approx([-0.25433, -0.30157, -0.47483, -0.79653], abs=1e-3)
    assert heard[2].shape == heard[0].shape and not torch.allclose(heard[2], heard[0], atol=1e-2)


def test_pictures_are_read_and_drawn_after(where, monkeypatch):
    heard = []
    look_up = qwen.Qwen.look_up
    monkeypatch.setattr(qwen.Qwen, "look_up", lambda self, *all: (heard.append(all), look_up(self, *all))[1])
    blank, photo = Image.new("RGB", (400, 100), "white"), Image.linear_gradient("L").resize((90, 100))
    painter = qwenlib.Qwen("turnaround", ["a fox"], where, device="cpu", after=[blank, photo], size=128)
    assert painter("a fox", 7).size == (256, 64), "in the shape of the first"
    text, pictures, before, shape = heard[0]
    assert [tuple(picture.shape) for picture in pictures] == [(1, 64, 4, 16), (1, 64, 8, 8)] and shape == (4, 16)
    # Before the first: im_start, user, line end, <image1> in 4 pieces, the mark where a picture begins. What stood for the pictures is gone.
    marks = [i for i, token in enumerate(painter_tokens("a fox", 2)) if token == "<|image_pad|>"]
    assert before == [marks[0], marks[1] - 1] and text.shape[1] == len(painter_tokens("a fox", 2)) - 2
    other = qwenlib.Qwen("turnaround", ["a fox"], where, device="cpu", after=[blank, photo.rotate(180)], size=128)
    changed = (heard[1][0] - text).abs()
    assert changed[:, :before[1]].max() == 0 and changed[:, before[1]:].min(dim=1).values.max() > 1e-6, "only what comes after it knows of a picture"
    assert torch.equal(heard[1][1][0], pictures[0]) and not torch.allclose(heard[1][1][1], pictures[1], atol=1e-2)
    assert other("a fox", 7).tobytes() != painter("a fox", 7).tobytes()


def painter_tokens(text, pictures):
    from native import words

    return words.qwen3().encode(qwenlib.ASKED.format(" ".join(qwenlib.SHOWN.format(i + 1) for i in range(pictures)) + text)).tokens


def test_the_slower_model_becomes_quick_with_a_lora(where, monkeypatch):
    from safetensors.torch import save_file

    monkeypatch.setattr(qwenlib, "find_model_path", lambda *_: None)
    monkeypatch.setattr(qwenlib, "need_path", lambda _, kind, name, source: kind)
    assert qwenlib.files("concept") == {"clip": "text_encoders", "vae": "vae", "unet": "diffusion_models", "lora": "loras"}
    name = "transformer_blocks.1.attn.to_q"
    up, down = wave(256, 4, k=0.5), wave(4, 256, k=0.8)
    save_file({f"diffusion_model.{name}.lora_up.weight": up, f"diffusion_model.{name}.lora_down.weight": down,
               f"diffusion_model.{name}.alpha": torch.tensor(2.0)}, where["unet"].with_name("lora"))
    before = qwenlib.Qwen("concept", [], where, device="cpu").network.get_submodule(name).weight
    after = qwenlib.Qwen("concept", [], {**where, "lora": where["unet"].with_name("lora")}, device="cpu").network.get_submodule(name).weight
    assert torch.allclose((after - before).float(), up @ down / 2, atol=0.02)


def test_a_wrong_file_is_named(where):
    where["vae"].write_bytes(b"nothing")
    with pytest.raises(SystemExit, match="vae is not the file this model needs"):
        qwenlib.Qwen("concept", ["a fox"], where, device="cpu")


def test_large_pictures_and_long_descriptions_ask_for_more():
    pytest.importorskip("tokenizers")
    assert qwenlib.needs(512) < qwenlib.needs(1024) < qwenlib.needs(2048) < 12000
    assert qwenlib.needs(1024, "एक सुंदर लोमड़ी " * 100) > qwenlib.needs(1024, "a beautiful fox " * 100) > qwenlib.needs(1024) + 100


def test_a_description_becomes_a_picture(tmp_path, monkeypatch):
    class Fake:
        def __init__(self, stage_name, texts, where, report):
            assert texts[0].startswith("an owl. ")

        def __call__(self, text, seed, size, report, last):
            assert (seed, size, last) == (3, 512, True)
            return Image.new("RGB", (size, size), "red")

    concept = load("concept")
    monkeypatch.setattr(qwenlib, "Qwen", Fake)
    monkeypatch.setattr(qwenlib, "files", lambda _: {"unet": tmp_path / "qwen.safetensors"})
    monkeypatch.setenv("STUDIO_MIN_FREE_GPU_MIB", "0")
    (tmp_path / "concept").mkdir()
    (tmp_path / "concept/params.json").write_text(json.dumps({"enabled": True, "prompt": "an owl", "model": "qwen-image", "resolution": 512, "seed": 3}))
    monkeypatch.setattr("sys.argv", ["run.py", "--job", str(tmp_path)])
    concept.main()
    made = json.loads((tmp_path / "concept/result.json").read_text())
    assert Image.open(tmp_path / made["outputs"]["image"]).size == (512, 512)
    assert made["metrics"]["model"] == "qwen-image" and made["metrics"]["models"] == {"unet": "qwen.safetensors"}
