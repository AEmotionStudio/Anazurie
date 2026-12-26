"""The fast detail pass: what can be checked without a graphics card or PyTorch's models."""

import sys
import types

import pytest
from conftest import STAGES, load


@pytest.fixture
def lean():
    pytest.importorskip("torch")
    sys.path.insert(0, str(STAGES / "geometry"))
    import lean_forward

    return lean_forward


@pytest.mark.parametrize("depth", [3, 8, 17, 21, 22, 24])
def test_each_late_block_gets_the_skip_the_model_gives_it(lean, depth):
    """The model puts the early blocks' outputs on a stack and the late ones take them off."""
    stack, wanted = [], {}
    for layer in range(depth):
        if layer > depth // 2:
            wanted[layer] = stack.pop()
        if layer < depth // 2:
            stack.append(layer)
    assert lean.skip_sources(depth) == wanted


def test_only_layers_with_a_row_for_each_token_run_in_int8(lean):
    assert lean.in_int8("blocks.3.mlp.fc1", 6144, 1536)
    assert lean.in_int8("decoder.res_blocks.0.compact_proj", 1536, 2048)
    assert not lean.in_int8("blocks.3.attn2.to_k", 1536, 5120)  # the picture's rows
    assert not lean.in_int8("decoder.res_blocks.0.adaLN_modulation.1", 12288, 1536)
    assert not lean.in_int8("blocks.3.adaLN_modulation.1", 9216, 1536)  # one row that moves every token
    assert not lean.in_int8("x_embedder", 1536, 512)
    assert not lean.in_int8("blocks.3.mlp.fc1", 6144, 1500)  # no kernel for this width


def test_the_second_pass_is_left_out_only_where_guidance_is_off(lean):
    torch = pytest.importorskip("torch")
    model = types.SimpleNamespace()
    fast = lean.FastDenoiser(model, torch.device("cpu"), {"cfg_interval": [0.1, 0.9]}, int8=False)
    asked = []
    fast._pass = lambda x, index, t, cond, empty: asked.append(empty) or ("empty" if empty else "picture")
    picture, nothing = torch.ones(1, 2, 3), torch.zeros(1, 2, 3)
    for t, second in ((0.0, "picture"), (0.5, "empty"), (0.95, "picture")):
        time = torch.tensor([t])
        assert fast._forward(None, None, [slice(0, 1)], time, picture) == "picture"
        assert fast._forward(None, None, [slice(0, 1)], time, nothing) == second
    assert asked == [False, False, True, False]


class Weights:
    """A denoiser that only notes where it was sent."""

    def __init__(self):
        self.place = "memory"

    def to(self, place):
        self.place = place


class Pipe:
    device = "cpu"

    def __init__(self):
        self._denoisers = {res: ({}, Weights()) for res in (512, 1024)}


@pytest.fixture
def stages(lean, stage_of, monkeypatch):
    """FastStages with a pass that fails as told, and a denoiser that only counts."""
    torch = pytest.importorskip("torch")
    import int8_kernels

    monkeypatch.setattr(int8_kernels, "ready", lambda device: None)

    class Running:
        tokens = 7

        def __init__(self, denoiser, device, sampling, int8):
            self.int8 = int8

        def __enter__(self):
            seen.append(self.int8)
            return self

        def __exit__(self, *_):
            pass

        def leave_card(self):
            left.append(True)

    seen, drawn, left = [], [], []
    monkeypatch.setattr(lean, "FastDenoiser", Running)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def make(failure, int8=True):
        def run_stage(vertices, faces, pixels, res, sampling, generator, threshold, max_tokens, on_sampling_step):
            make.tokens.append(max_tokens)
            drawn.append(float(torch.rand(1, generator=generator)))
            if seen[-1] and failure is not None:
                raise failure
            on_sampling_step(res, 1, 2)
            assert not left
            on_sampling_step(res, 2, 2)
            assert left  # the model is off the card before the mesh is made
            left.clear()
            return "mesh"

        return load("geometry").FastStages(stage_of("geometry"), Pipe(), run_stage, int8)

    make.tokens = []
    make.seen, make.drawn, make.random = seen, drawn, torch.Generator().manual_seed(1)
    return make


def test_a_broken_kernel_is_replaced_and_reported(stages):
    fast = stages(RuntimeError("no compiler"))
    assert fast(None, None, None, 512, {}, stages.random, None, 120000, lambda *step: None) == "mesh"
    assert stages.seen == [True, False] and stages.drawn[0] == stages.drawn[1]  # done again from the same random numbers
    assert fast(None, None, None, 1024, {}, stages.random, None, 120000, lambda *step: None) == "mesh"
    assert stages.seen == [True, False, False]  # and the next pass does not try them again
    assert fast.report()["arithmetic"] == {"512": "bf16", "1024": "bf16"} and "no compiler" in fast.report()["warning"]


def test_working_kernels_leave_no_warning(stages):
    fast = stages(None)
    assert fast(None, None, None, 512, {}, stages.random, None, 120000, lambda *step: None) == "mesh"
    assert fast.report() == {"arithmetic": {"512": "int8"}, "tokens": {"512": 7}}


def test_a_finished_stage_gives_its_memory_back(stages):
    fast = stages(RuntimeError("no compiler"))  # tried twice, so it has to be there for the second time
    fast(None, None, None, 512, {}, stages.random, None, 120000, lambda *step: None)
    assert [weights.place for _, weights in fast.pipe._denoisers.values()] == ["meta", "memory"]


def test_full_precision_never_touches_the_kernels(stages, monkeypatch):
    import int8_kernels

    monkeypatch.setattr(int8_kernels, "ready", lambda device: pytest.fail("the INT8 kernels were checked"))
    fast = stages(None, int8=False)
    assert fast(None, None, None, 512, {}, stages.random, None, 120000, lambda *step: None) == "mesh"
    assert fast.report() == {"arithmetic": {"512": "bf16"}, "tokens": {"512": 7}}


def test_too_little_memory_is_not_hidden(stages):
    torch = pytest.importorskip("torch")
    with pytest.raises(torch.OutOfMemoryError):
        stages(torch.OutOfMemoryError("full"))(None, None, None, 512, {}, stages.random, None, 120000, lambda *step: None)
    assert stages.seen == [True]
