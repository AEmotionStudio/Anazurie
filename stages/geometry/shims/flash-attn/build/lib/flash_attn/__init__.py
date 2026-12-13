"""PyTorch-native stand-in for the FlashAttention 2 functions that Direct3D-V3
and VecShape call at inference time.

Why: building the real flash-attn from source compiles 96 large CUDA files. On
this machine that takes many hours and enough memory to bring the system down.
The models only use plain (non-causal, no-dropout) softmax attention, which
torch.nn.functional.scaled_dot_product_attention computes with the same maths
and its own memory-efficient CUDA kernels.

Covered: flash_attn_func, flash_attn_qkvpacked_func,
flash_attn_varlen_qkvpacked_func, flash_attn_varlen_kvpacked_func.
Anything else (causal masks, dropout, sliding windows, ALiBi) raises, so a
silent difference from the real library is not possible.

To use the real library instead, install it into the stage environment; it
replaces this package (see scripts/setup-geometry.sh).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__version__ = "2.8.3+studio.torch"
IS_TORCH_SHIM = True


def _check(dropout_p, causal, window_size, alibi_slopes, softcap, return_attn_probs):
    if dropout_p or causal or alibi_slopes is not None or softcap or return_attn_probs or tuple(window_size) != (-1, -1):
        raise NotImplementedError("flash_attn shim: only plain non-causal attention without dropout is supported")


def _attend(q, k, v, softmax_scale):
    """q [B, Sq, H, D], k/v [B, Sk, H, D] -> [B, Sq, H, D]."""
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=softmax_scale
    )
    return out.transpose(1, 2)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                    softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False):
    _check(dropout_p, causal, window_size, alibi_slopes, softcap, return_attn_probs)
    return _attend(q, k, v, softmax_scale)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1),
                              softcap=0.0, alibi_slopes=None, deterministic=False, return_attn_probs=False):
    """qkv [B, S, 3, H, D] -> [B, S, H, D]."""
    _check(dropout_p, causal, window_size, alibi_slopes, softcap, return_attn_probs)
    q, k, v = qkv.unbind(dim=2)
    return _attend(q, k, v, softmax_scale)


def _varlen(q, k, v, cu_q, cu_k, softmax_scale):
    """Packed sequences: q [Tq, H, D], k/v [Tk, H, D]; sequence i spans cu[i]:cu[i+1].

    Sequences with the same (query length, key length) are batched together, so
    no padding or masking is needed and the result is exact."""
    cu_q, cu_k = cu_q.long(), cu_k.long()
    len_q, len_k = cu_q[1:] - cu_q[:-1], cu_k[1:] - cu_k[:-1]
    if len_q.numel() != len_k.numel():
        raise ValueError("flash_attn shim: query and key batches differ in size")
    out = torch.empty_like(q)
    pairs, group = torch.unique(torch.stack([len_q, len_k], dim=1), dim=0, return_inverse=True)
    for index, (lq, lk) in enumerate(pairs.tolist()):
        if lq == 0:
            continue
        if lk == 0:
            raise ValueError("flash_attn shim: a query sequence has no keys")
        members = (group == index).nonzero(as_tuple=True)[0]
        rows_q = cu_q[members, None] + torch.arange(lq, device=q.device)
        rows_k = cu_k[members, None] + torch.arange(lk, device=q.device)
        out[rows_q] = _attend(q[rows_q], k[rows_k], v[rows_k], softmax_scale)
    return out


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p=0.0, softmax_scale=None, causal=False,
                                     window_size=(-1, -1), softcap=0.0, alibi_slopes=None, deterministic=False,
                                     return_attn_probs=False):
    """qkv [T, 3, H, D] -> [T, H, D]."""
    _check(dropout_p, causal, window_size, alibi_slopes, softcap, return_attn_probs)
    q, k, v = qkv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens, cu_seqlens, softmax_scale)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                                    softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0,
                                    alibi_slopes=None, deterministic=False, return_attn_probs=False):
    """q [Tq, H, D], kv [Tk, 2, H, D] -> [Tq, H, D]."""
    _check(dropout_p, causal, window_size, alibi_slopes, softcap, return_attn_probs)
    k, v = kv.unbind(dim=1)
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                           softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                           deterministic=False, return_attn_probs=False, block_table=None):
    _check(dropout_p, causal, window_size, alibi_slopes, softcap, return_attn_probs)
    if block_table is not None:
        raise NotImplementedError("flash_attn shim: block_table is not supported")
    return _varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)
