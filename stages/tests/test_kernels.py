"""The kernels for the graphics card against what they stand for in plain PyTorch. They are skipped without such a card."""

import pytest

torch = pytest.importorskip("torch")
from native import flux2, kernels, packed  # noqa: E402

CARD = torch.device("cuda")
on_the_card = pytest.mark.skipif(not (torch.cuda.is_available() and kernels.ready(CARD)), reason="no graphics card that runs the kernels")


def matrix(outside, inside, turn=256, bias=True):
    dice = torch.Generator().manual_seed(5)
    return packed.Packed(packed.INT8, torch.randint(-127, 128, (outside, inside), dtype=torch.int8, generator=dice), torch.rand(outside, generator=dice) / 100,
                         turn=turn, bias=torch.randn(outside, generator=dice).bfloat16() if bias else None)


def off(got, wanted):
    return float((got.float() - wanted.float()).norm() / wanted.float().norm())


@on_the_card
@pytest.mark.parametrize("rows, inside, outside, turn, bias", [(700, 1536, 1000, 256, True), (3, 512, 384, 256, False), (1200, 384, 136, 0, True)])
def test_a_product_rounds_as_comfyui_does(rows, inside, outside, turn, bias):
    layer = matrix(outside, inside, turn, bias).to(CARD)
    x = torch.randn(1, rows, inside, device=CARD, generator=torch.Generator(CARD).manual_seed(1)).bfloat16() * 3
    with torch.inference_mode():
        quick, slow = layer(x), layer._as_comfyui(x)
    assert quick.shape == slow.shape == (1, rows, outside) and quick.dtype == torch.bfloat16
    assert (quick == slow).float().mean() > 0.999


@on_the_card
def test_a_row_of_nothing_stays_nothing():
    with torch.inference_mode():
        assert not matrix(128, 256, bias=False).to(CARD)(torch.zeros(2, 256, dtype=torch.bfloat16, device=CARD)).any()


@on_the_card
def test_attention_to_all_blocks_is_attention():
    q, k, v = torch.randn(3, 1, 4, 1000, 128, device=CARD, generator=torch.Generator(CARD).manual_seed(2)).bfloat16()
    exact = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    with torch.inference_mode():
        assert off(kernels.picked_attention(q, k, v, 1.0), exact) < 0.02


@on_the_card
def test_attention_finds_the_blocks_that_count_and_sums_up_the_rest():
    dice = torch.Generator(CARD).manual_seed(3)
    # Each block of tokens is about one thing, and every fifth block is about the same.
    things = torch.randn(1, 2, 5, 128, device=CARD, generator=dice).repeat(1, 1, 6, 1).repeat_interleave(64, 2)[:, :, :1900]
    q, k = ((things + 0.3 * torch.randn(things.shape, device=CARD, generator=dice)).bfloat16() for _ in range(2))
    v = torch.randn(things.shape, device=CARD, generator=dice).bfloat16()
    exact = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    with torch.inference_mode():
        assert off(kernels.picked_attention(q, k, v, 0.2), exact) < 0.05
        # With keys that are all the same nothing is lost by leaving blocks out.
        same = k[:, :, :1].expand_as(k)
        assert off(kernels.picked_attention(q, same, v + 1, 0.1), (v + 1).float().mean(2, keepdim=True).expand_as(v)) < 0.01


def test_without_the_kernels_pytorch_does_the_work(monkeypatch):
    assert not kernels.ready(torch.device("cpu"))
    monkeypatch.setattr(kernels, "multiplied", lambda *_: pytest.fail("a kernel was asked"))
    monkeypatch.setattr(kernels, "picked_attention", lambda *_: pytest.fail("a kernel was asked"))
    monkeypatch.setattr(flux2, "MANY", 8)
    x = torch.randn(5, 512, generator=torch.Generator().manual_seed(4)).bfloat16()
    layer = matrix(64, 512)
    assert off(layer(x), layer(x.float())) < 0.03
    block = flux2.Block()
    block.share = 0.2
    q = torch.randn(1, 2, 16, 128)
    assert block.seen(q, q, q).shape == (1, 16, 256)


def test_what_takes_the_kernels_place_when_they_fail(monkeypatch):
    """A card that Triton cannot build for."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    monkeypatch.setattr(torch, "Generator", lambda *_: (_ for _ in ()).throw(RuntimeError("no compiler")))
    kernels.ready.cache_clear()
    try:
        assert not kernels.ready(CARD)
    finally:
        kernels.ready.cache_clear()
