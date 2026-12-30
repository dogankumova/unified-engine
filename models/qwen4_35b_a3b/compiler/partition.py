"""Cuts the converted model for engine e of ten.

Engines 0..7 hold 256 columns of every stream, their part of the attention heads
and 32 router rows. All ten hold expert blocks and a tenth of the head.
"""

import functools
import os
import sys

import numpy as np
import torch

os.environ["DEVICE"] = "cpu"
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "convert"))
import image  # noqa: E402, F401  (puts the repository on the path)
import quant_lib  # noqa: E402
import reference_model as M  # noqa: E402
from ends import ENGINES, HEAD_ROWS  # noqa: E402
from locations import CONVERTED  # noqa: E402
from ops import HIDDEN, SLICE  # noqa: E402
from quant import to_bf16  # noqa: E402


def bf16(t):
    return t.to(torch.bfloat16).contiguous()


def run(start, n=SLICE):
    return torch.arange(start, start + n)


def own_slice(e):
    return slice(SLICE * e, SLICE * e + SLICE)


def own_columns(e):
    """The same 256 columns of each of the four streams."""
    return torch.cat([run(s * HIDDEN + SLICE * e) for s in range(4)])


def load(name, mmap=False):
    """Converted matrix -> (scales [rows, K/64], codes [rows, K/2])."""
    file = torch.load(os.path.join(CONVERTED, name + ".pt"), mmap=mmap)
    return file["scales"], file["codes"]


def flat(pair):
    return tuple(t.contiguous().reshape(-1).clone() for t in pair)


def rows_of(pair, rows):
    return flat([t[rows] for t in pair])


def fit(function, high, terms):
    """Polynomial with the smallest relative error on (0, high]."""
    u = np.linspace(high / 4000, high, 4000)
    w = 1 / function(u)
    solution = np.linalg.lstsq(np.vander(u, terms, increasing=True) * w[:, None], function(u) * w, rcond=None)
    return torch.tensor(solution[0], dtype=torch.float32)


SOFTPLUS = fit(lambda s: -np.log1p(-s) / s, 0.5, 6)  # -log(1 - s) / s
EXPONENTIAL = fit(lambda u: -np.expm1(-u) / u, 0.5, 4)  # (1 - exp(-u)) / u
EXP_MINUS_HALF = float(to_bf16(torch.tensor(np.exp(-0.5))))


def mixing_part(prefix, e, last=False):
    mixing = M.Mixing(prefix, last)
    norm = to_bf16(1 + mixing.norm).reshape(4, HIDDEN)
    down, up = load(prefix + "input_mix_weight_down"), load(prefix + "input_mix_weight_up")
    inject = torch.zeros(4, 5, SLICE)  # [stream][row][column]; row 0 is filled on the card
    if not last:
        by_stream = mixing.inject.reshape(4, 4, HIDDEN).transpose(0, 1)
        inject[:, 1:] = to_bf16(by_stream * norm[:, None])[..., own_slice(e)]

    def columns(t, per):  # `per` weights share one stored value
        starts = [(s * HIDDEN + SLICE * e) // per for s in range(4)]
        return torch.cat([t[:, a : a + SLICE // per] for a in starts])

    return {
        "norm": bf16(norm[:, own_slice(e)]),
        "down": flat((columns(down[0], 64), columns(down[1], 2))),
        "up": rows_of(up, own_columns(e)),
        "inject": bf16(inject),
    }


def linear_attention_part(prefix, e):
    qkv, z, out = (load(prefix + k) for k in ("in_proj_qkv", "in_proj_z", "out_proj"))
    prefix += "linear_attn."
    # rows k0 q0 k1 q1 of the two key/query heads, then the values of four heads
    q, k, v = 256 * e, 2048 + 256 * e, 4096 + 512 * e
    rows = torch.cat((run(k, 128), run(q, 128), run(k + 128, 128), run(q + 128, 128), run(v, 512)))
    heads = slice(4 * e, 4 * e + 4)
    convolution = M.weight(prefix + "conv1d.weight").reshape(8192, 4)[rows].flip(1).T
    return {
        "in": flat([torch.cat((a[rows], b[512 * e : 512 * e + 512])) for a, b in zip(qkv, z, strict=True)]),
        "out": rows_of(out, own_slice(e)),
        "convolution": bf16(convolution),
        "norm": bf16(M.weight(prefix + "norm.weight").reshape(-1)[:128]),
        "decay_beta": bf16(torch.cat([M.weight(prefix + k)[heads] for k in ("in_proj_a.weight", "in_proj_b.weight")])),
        "decay_bias": bf16(M.weight(prefix + "dt_bias").reshape(-1)[heads]),
        "rate": bf16(M.weight(prefix + "A_log").exp().reshape(-1)[heads]),
        "softplus": SOFTPLUS,
        "exponential": EXPONENTIAL,
        "exp_minus_half": EXP_MINUS_HALF,
    }


def full_attention_part(prefix, e):
    q, k, v, out = (load(prefix + name) for name in ("q_proj", "k_proj", "v_proj", "o_proj"))
    prefix += "self_attn."
    head, kv = 1024 * e, 256 * (e // 4)  # two query heads of [query, gate], one key/value head
    parts = ((q, head), (q, head + 512), (k, kv), (q, head + 256), (q, head + 768), (v, kv))
    angles = M.rotation_angles(2048)
    return {
        "in": flat([torch.cat([pair[i][run(at)] for pair, at in parts]) for i in (0, 1)]),
        "out": rows_of(out, own_slice(e)),
        "q_norm": bf16(1 + M.weight(prefix + "q_norm.weight")),
        "k_norm": bf16(1 + M.weight(prefix + "k_norm.weight")),
        "rotation": bf16(torch.cat((angles.cos(), angles.sin()), -1)),
    }


def expert_block(gate_up, down, b):
    """Neurons 64 b .. 64 b + 63 of an expert as one piece of memory."""
    neurons = torch.cat((run(64 * b, 64), run(512 + 64 * b, 64)))
    pieces = (gate_up[0][neurons], gate_up[1][neurons], down[0][:, b : b + 1], down[1][:, 32 * b : 32 * b + 32])
    return torch.cat([t.contiguous().reshape(-1).view(torch.uint8) for t in pieces])


def holds(e, expert):
    """Block (e - expert) mod 10 of an expert lies on engine e, if it exists."""
    return (e - expert) % ENGINES < 8


def experts_part(prefix, e):
    raw, experts = [], [k for k in range(256) if holds(e, k)]
    for at in range(0, 256, 16):
        gate_up = load(prefix + "experts_gate_up.%03d" % at, mmap=True)
        down = load(prefix + "experts_down.%03d" % at, mmap=True)
        for k in range(at, at + 16):
            if holds(e, k):
                i = k - at
                raw.append(expert_block([t[i] for t in gate_up], [t[i] for t in down], (e - k) % ENGINES))
    gate, up, down = (load(prefix + "shared.%s_proj" % k) for k in ("gate", "up", "down"))
    # Engines 8 and 9 never run router and shared expert; they get a copy so that all engines have the same layout.
    i, prefix = min(e, 7), prefix + "mlp."
    return {
        "experts": experts,
        "blocks": torch.stack(raw),
        "shared_block": expert_block([torch.cat(t) for t in zip(gate, up, strict=True)], down, i),
        "shared_gate": bf16(M.weight(prefix + "shared_expert_gate.weight")),
        "router": bf16(M.weight(prefix + "gate.weight")[32 * i : 32 * i + 32]),
    }


@functools.lru_cache(1)
def ngram_matrices():
    """Key and value matrix in 8 bit -> (block, key, value)."""

    def convert(w):
        codes, scales = quant_lib.quantize_if8(w.contiguous(), 64, int_variant=True)
        rows = len(w)
        codes = torch.frombuffer(bytearray(codes), dtype=torch.uint8).reshape(rows, -1)
        return torch.frombuffer(bytearray(scales), dtype=torch.bfloat16).reshape(rows, -1), codes

    block = M.NgramBlock()
    return block, convert(block.key), convert(block.value)


def ends_part(e):
    part = {"head": rows_of(load("lm_head"), slice(e * HEAD_ROWS, (e + 1) * HEAD_ROWS))}
    if e < 8:
        block, key, value = ngram_matrices()
        own = own_slice(e)
        norm = ((1 + block.norm_key) * (1 + block.norm_query)).reshape(4, HIDDEN)[:, own]
        part["key"], part["value"] = rows_of(key, own_columns(e)), rows_of(value, own)
        part["norm_key_query"] = bf16(norm)
        part["norm_convolution"] = bf16((1 + block.norm_convolution).reshape(4, HIDDEN)[:, own] * 32**0.5)
        part["convolution"] = bf16(block.convolution.reshape(4, HIDDEN, 4)[:, own].reshape(1024, 4).flip(1).T)
        part["mix1"] = mixing_part("hyper_connection_mixer.", e, last=True)
    return part


def layer_part(layer, e):
    prefix = "layers.%d." % layer
    part = {"experts": experts_part(prefix, e)}
    if e < 8:
        part["mix1"] = mixing_part(prefix + "attn_hyper_connection.", e)
        part["mix2"] = mixing_part(prefix + "mlp_hyper_connection.", e)
        part["attention"] = (full_attention_part if layer % 4 == 3 else linear_attention_part)(prefix, e)
    return part
