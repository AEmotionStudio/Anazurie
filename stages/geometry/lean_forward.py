"""Direct3D-V3's denoiser in about two thirds of the graphics memory, or in half of it with its big products in INT8.

    with FastDenoiser(denoiser, device, sampling, int8=True):
        ...                          # the pipeline calls the denoiser as usual

The forward pass is adapted from the one Igor Aherne wrote for spellcast3d (his fork of Direct3D-V3, commit a51e6aa, file
direct3d/models/lean.py; MIT, see THIRD-PARTY-NOTICES.md). It does the model's own arithmetic, but keeps less on the card:
the table of tokens is changed in place, block after block; the attention's inputs are made a part at a time; and the
skips, and the last layers' state, wait in the computer's memory. Changed here: the late blocks get the right skips when the
number of blocks is even (his took each one block too early: right for the first release's odd number, noise all over the
mesh with 1.1), no kernel of its own for the decoder's norms, and the vendored model is used as it is.
"""

from __future__ import annotations

import int8_kernels
import torch
import torch.nn.functional as F
from int8_kernels import FEWEST_ROWS, Int8Linear, torch_attention

ROWS = 16384  # tokens at a time through the blocks
PATCH_ROWS = 1024  # and through the decoder's layers for single voxels, as the model does it itself
ROPE_ROWS = 4096
CONTEXT_LINEARS = ("attn2.to_k", "attn2.to_v")  # the picture's keys and values: few rows, made once a block


def skip_sources(depth: int) -> dict[int, int]:
    """Which early block's output each late block gets: the last one kept is the first one used."""
    kept = list(range(depth // 2))
    return {layer: kept.pop() for layer in range(depth // 2 + 1, depth)}


def in_int8(name: str, rows_out: int, columns_in: int) -> bool:
    """Whether the linear layer `name` works on a row for each token, which is where INT8 pays. (The decoder's modulation does
    too, but is used in halves; a block's is one row that moves every token, so an error there shows everywhere.)"""
    return (name.startswith(("blocks.", "decoder.res_blocks.")) and not name.endswith(CONTEXT_LINEARS)
            and ".adaLN_modulation." not in name and int8_kernels.suits(rows_out, columns_in))


def parts(count: int, size: int, start: int = 0) -> list[slice]:
    return [slice(at, min(at + size, count)) for at in range(start, count, size)]


class FastDenoiser:
    """Puts `model` (a SparseDiT) on the card with the lean forward, and leaves it as it was, on the CPU, afterwards."""

    def __init__(self, model, device: torch.device, sampling: dict, int8: bool) -> None:
        self.model, self.device, self.int8 = model, device, int8
        self.attend = int8_kernels.attention if int8 else torch_attention
        self.unguided = self._unguided_times(sampling)
        self.replaced: dict[str, torch.nn.Module] = {}
        self.host: torch.Tensor | None = None
        self.locked = False
        self.picture = self.last = None
        self.converted = self.tokens = 0

    @staticmethod
    def _unguided_times(sampling: dict) -> tuple[float, float] | None:
        """The times between which the guidance works; outside them its scale is 1 and the second pass cancels out."""
        interval = sampling.get("cfg_interval")
        return (float(interval[0]), float(interval[1])) if interval else None

    def __enter__(self) -> FastDenoiser:
        try:
            if self.int8:
                for name, layer in list(self.model.named_modules()):
                    if isinstance(layer, torch.nn.Linear) and in_int8(name, *layer.weight.shape):
                        self.model.set_submodule(name, Int8Linear(layer, self.device))
                        self.replaced[name] = layer
                self.converted = len(self.replaced)
            self.model.to(self.device)
            self.modulation = {id(block): Modulation(block) for block in self.model.decoder.res_blocks}
            self.model.forward = self._forward
        except BaseException:
            self.leave_card()
            raise
        return self

    def __exit__(self, *_) -> None:
        self.leave_card()

    def leave_card(self) -> None:
        """Can be called as soon as the last sampling step is done: making the mesh needs the room more than the model does."""
        self.model.__dict__.pop("forward", None)
        for name, layer in self.replaced.items():
            self.model.set_submodule(name, layer)
        self.replaced = {}
        self._release()
        self.modulation, self.picture, self.last = {}, None, None
        self.model.cpu()
        torch.cuda.empty_cache()

    # -- the sampler's two passes -------------------------------------------------

    def _forward(self, x, index, layout, t, cond):
        """The sampler asks twice a step: with the picture, then with an empty one of the same size."""
        if len(layout) != 1:
            raise ValueError("one object at a time")
        if self.picture is None:
            self.picture = cond
        if cond is self.picture:
            self.last = self._pass(x, index, t, cond, empty=False)
            return self.last
        if self.unguided is not None:
            low, high = self.unguided
            if not (float(t) < high and (low == 0 or float(t) > low)):
                return self.last  # guidance is off: the answer is the first pass's, whatever this one gives
        return self._pass(x, index, t, cond, empty=not bool(cond.any()))

    def _release(self) -> None:
        """Gives the waiting room back to the system."""
        if self.host is not None and self.locked:
            torch.cuda.current_stream(self.device).synchronize()
            torch.cuda.cudart().cudaHostUnregister(self.host.data_ptr())
        self.host, self.locked = None, False

    def _waiting_room(self, tokens: int, kept: int, width: int, patches: int, channels: int, dtype):
        """Room for the skips, and once those are used for the decoder's state: in RAM the card can read directly, or on
        the card when there is none."""
        count = tokens * max(kept * width, patches * channels)
        if self.host is None or self.host.numel() < count or self.host.dtype != dtype:
            self._release()
            # Locked here and not by PyTorch, which rounds up to the next power of two (4 GB for 2.1) and keeps it.
            self.host = torch.empty(count, dtype=dtype)
            self.locked = int(torch.cuda.cudart().cudaHostRegister(self.host.data_ptr(), count * self.host.element_size(), 0)) == 0
            if not self.locked:  # the system allows no more locked memory
                self.host = torch.empty(count, dtype=dtype, device=self.device)
        return self.host

    def _pass(self, x, index, t, cond, empty: bool):
        from direct3d.models.sparse_atten import calc_window_partition

        model, dtype, tokens = self.model, cond.dtype, len(x)
        self.tokens = tokens
        c = model.t_embedder(t.to(dtype) * model.time_factor)
        s = model.x_embedder(x.to(dtype))
        windows = [calc_window_partition(index, model.window_size, shift) for shift in (0, model.shift_window)]
        sources = skip_sources(model.depth)
        slot = {layer: number for number, layer in enumerate(sorted(sources.values()))}
        patches, channels = model.patch_size**3, model.decoder.res_blocks[0].channels
        room = self._waiting_room(tokens, len(slot), s.shape[1], patches, channels, s.dtype)
        skips = room[: len(slot) * tokens * s.shape[1]].view(len(slot), tokens, s.shape[1])
        for layer, block in enumerate(model.blocks):
            skip = skips[slot[sources[layer]]] if layer in sources else None
            self._block(block, s, c, None if empty and block.attn2.to_v.bias is None else cond, index, skip, windows)
            if layer in slot:
                skips[slot[layer]].copy_(s, non_blocking=True)
        state = room[: tokens * patches * channels].view(tokens, patches, channels)
        out = self._decoder(x, dtype, s, index, windows, state)
        torch.cuda.current_stream(self.device).synchronize()  # the next pass writes to the waiting room again
        return out.squeeze(-1).clamp(-1.0, 1.0)

    # -- one transformer block ----------------------------------------------------

    def _block(self, block, s, c, picture, index, skip, windows) -> None:
        """SparseDiTBlock.forward on the table of tokens `s`, in place. `picture` None: an empty one."""
        if skip is not None:
            for part in parts(len(s), ROWS):
                s[part] = block.skip_norm(block.skip_linear(torch.cat([skip[part].to(s.device, non_blocking=True), s[part]], dim=-1)))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaLN_modulation(c).squeeze(1).chunk(6, dim=1)
        halves = self._attention(block.attn1, lambda part: block.norm1(s[part]) * (1 + scale_msa) + shift_msa, len(s), index, windows)
        cross = block.attn2
        if picture is not None:
            keys = cross.k_norm(cross.to_k(picture[0]).unflatten(-1, (cross.num_heads, cross.head_dim)))
            values = cross.to_v(picture[0]).unflatten(-1, (cross.num_heads, cross.head_dim))
        for part in parts(len(s), ROWS):
            y = s[part] + self._attended(block.attn1, halves, windows, part) * gate_msa
            if picture is None:  # attention to nothing but zeros gives zeros
                y = y + cross.out_proj(y.new_zeros((1, y.shape[1])))
            else:
                queries = cross.q_norm(cross.to_q(block.norm2(y)).unflatten(-1, (cross.num_heads, cross.head_dim)))
                y = y + cross.out_proj(self._one(queries, keys, values).flatten(1))
            hidden = block.mlp.fc1(block.norm3(y) * (1 + scale_mlp) + shift_mlp)
            s[part] = y + block.mlp.fc2(block.mlp.gelu(hidden)) * gate_mlp

    def _one(self, q, k, v):
        return self.attend(q, k, v) if len(q) >= FEWEST_ROWS else torch_attention(q, k, v)

    def _attention(self, attn, inputs, tokens: int, index, windows) -> list[torch.Tensor]:
        """Attention.forward up to its last layer: half the heads look within windows, half within shifted windows. Each
        half's answer stays in the order of its windows; `_attended` picks the rows out."""
        half, tables = attn.num_heads // 2, [None, None]
        for part in parts(tokens, ROWS):
            h = inputs(part)
            q, k, v = (layer(h).unflatten(-1, (attn.num_heads, attn.head_dim)) for layer in (attn.to_q, attn.to_k, attn.to_v))
            del h
            for sub in parts(part.stop, ROPE_ROWS, part.start):
                at = slice(sub.start - part.start, sub.stop - part.start)
                q_sub, k_sub = attn.rope(q[at], k[at], index[sub, 1:])
                q_sub, k_sub = attn.q_norm(q_sub), attn.k_norm(k_sub)
                for number, heads in enumerate((slice(0, half), slice(half, None))):
                    if tables[number] is None:
                        tables[number] = q.new_empty((tokens, 3, half, attn.head_dim))
                    tables[number][windows[number][1][sub]] = torch.stack((q_sub[:, heads], k_sub[:, heads], v[at, heads]), dim=1)
            del q, k, v, q_sub, k_sub
        answers = []
        for number in range(2):
            table, tables[number] = tables[number], None
            answer, start = torch.empty_like(table[:, 0]), 0
            for length in windows[number][2]:
                answer[start : start + length] = self._one(*table[start : start + length].unbind(1))
                start += length
            answers.append(answer)
            del table
        return answers

    @staticmethod
    def _attended(attn, halves, windows, part):
        return attn.out_proj(torch.cat([halves[n][windows[n][1][part]] for n in range(2)], dim=1).flatten(1))

    # -- from tokens to voxels ----------------------------------------------------

    def _decoder(self, x, dtype, y, index, windows, state):
        """PixelAttentionDecoder.forward. What passes between its layers waits in `state`."""
        decoder, out = self.model.decoder, None
        for number, block in enumerate(decoder.res_blocks):
            def read(sub, first=number == 0):
                return decoder.input_proj(x[sub].to(dtype).unsqueeze(-1)) if first else state[sub].to(y.device, non_blocking=True)

            modulation = self.modulation[id(block)]

            def compact(part, block=block, read=read, modulation=modulation):
                rows = []
                for sub in parts(part.stop, PATCH_ROWS, part.start):
                    shift, scale = modulation(y[sub], early=True)
                    rows.append(block.compact_proj(((1 + scale) * block.norm1(read(sub)) + shift).flatten(1)))
                return torch.cat(rows)

            halves = self._attention(block.attn1, compact, len(y), index, windows)
            for part in parts(len(y), ROWS):
                attended = self._attended(block.attn1, halves, windows, part)
                for sub in parts(part.stop, PATCH_ROWS, part.start):
                    gate, shift, scale, mlp_gate = modulation(y[sub], early=False)
                    spread = block.compact_unproj(attended[sub.start - part.start : sub.stop - part.start])
                    voxels = read(sub) + gate * spread.reshape(-1, block.patch_size**3, block.channels)
                    voxels = voxels + mlp_gate * block.mlp((1 + scale) * block.norm2(voxels) + shift)
                    if number + 1 < len(decoder.res_blocks):
                        state[sub].copy_(voxels, non_blocking=True)
                        continue
                    final = decoder.final_layer(voxels)
                    if out is None:
                        out = final.new_empty((len(y), *final.shape[1:]))
                    out[sub] = final
            del halves, attended  # before the next block makes its tables
        return out


class Modulation:
    """A decoder block's modulation in the two halves it is used in, so that neither is worked out twice."""

    def __init__(self, block) -> None:
        linear = block.adaLN_modulation[1]
        self.shape = (block.patch_size**3, -1, block.channels)
        order = torch.arange(linear.out_features, device=linear.weight.device).view(block.patch_size**3, 6, block.channels)
        self.halves = [(linear.weight.detach()[rows], linear.bias.detach()[rows]) for rows in (order[:, :2].flatten(), order[:, 2:].flatten())]

    def __call__(self, y, early: bool):
        """Shift and scale before the attention; then gate, shift, scale and the MLP's gate."""
        return F.linear(F.silu(y), *self.halves[0 if early else 1]).view(len(y), *self.shape).unbind(dim=2)
