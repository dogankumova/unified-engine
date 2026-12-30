"""Qwen4-35B-A3B text model in plain PyTorch, one layer at a time from the original weights.

It serves two purposes: it collects the inputs of every matrix for the conversion,
and it is the reference the card's words are compared with. The sparse-attention
index of the original keeps every token up to a context of 2,048, so it is left out.
Set DEVICE=cpu, cuda or xpu; the default is the first accelerator found.
"""

import json
import os

import torch
import torch.nn.functional as F
from locations import CONFIG, META, NGRAM, WEIGHTS

torch.set_grad_enabled(False)
PREFIX = "model.language_model."
HIDDEN, EPSILON = 2048, 1e-6
SHARD_NAME = PREFIX + "layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight"


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"


DEVICE = os.environ.get("DEVICE") or default_device()
with open(META, encoding="utf-8") as _file:
    TENSORS = json.load(_file)


def raw(name, folder=WEIGHTS):
    """Memory-mapped BF16 tensor."""
    path, info = os.path.join(folder, name + ".bin"), TENSORS[name]
    return torch.from_file(path, shared=False, size=info["size"] // 2, dtype=torch.bfloat16).reshape(info["shape"])


def weight(name):
    return raw(PREFIX + name).to(DEVICE).float()


def rms_norm(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPSILON)


def stream_norm(x, w):
    """Norm of each of the four streams; the weight is stored as an offset from 1."""
    return rms_norm(x.unflatten(-1, (4, HIDDEN))).flatten(-2) * (1 + w)


class Mixing:
    """Four streams [.., 8192] -> input of a block [.., 2048] and the weight of its output in every stream."""

    def __init__(self, prefix, last=False):
        self.prefix, self.last = prefix, last
        self.norm = weight(prefix + "hc_norm.weight")
        self.down = weight(prefix + "input_mix_weight_down.weight")
        self.up = weight(prefix + "input_mix_weight_up.weight")
        self.inject = None if last else weight(prefix + "block_inject_weight.weight")

    def __call__(self, x, tap=None):
        y = stream_norm(x, self.norm)
        reduced = F.silu(y @ self.down.T / 4)
        if tap is not None:
            tap("down", y)
            tap("up", reduced)
        mixed = (torch.sigmoid(reduced @ self.up.T) * y).unflatten(-1, (4, HIDDEN)).mean(-2)
        return mixed if self.last else (mixed, 2 * torch.sigmoid(y @ self.inject.T / 4))


def add_block(x, y, w):
    """Streams + inject weight x block output."""
    return x + (y.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)


class LinearAttention:
    matrices = ("in_proj_qkv", "in_proj_z", "out_proj")

    def __init__(self, prefix):
        prefix += "linear_attn."
        self.w = {k: weight(prefix + k + ".weight") for k in self.matrices}
        self.convolution, self.a, self.b, self.norm = (
            weight(prefix + k + ".weight") for k in ("conv1d", "in_proj_a", "in_proj_b", "norm")
        )
        self.rate, self.bias = weight(prefix + "A_log").exp(), weight(prefix + "dt_bias")

    def __call__(self, x, w=None, tap=None):
        w = w or self.w
        batch, length, _ = x.shape
        beta = torch.sigmoid(x @ self.b.T)
        decay = torch.exp(-self.rate * F.softplus(x @ self.a.T + self.bias))
        qkv = F.pad((x @ w["in_proj_qkv"].T).transpose(1, 2), (3, 0))
        q, k, v = F.silu(F.conv1d(qkv, self.convolution, groups=8192)).transpose(1, 2).split([2048, 2048, 4096], -1)

        def unit(t):  # 16 heads of unit length, each used by two value heads
            t = t.reshape(batch, length, 16, 128)
            return (t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + EPSILON)).repeat_interleave(2, 2)

        q, k, v = unit(q) / 128**0.5, unit(k), v.reshape(batch, length, 32, 128)
        q, k, v = (t.transpose(0, 1).reshape(length, batch * 32, 128, 1) for t in (q, k, v))
        decay, beta = (t.transpose(0, 1).reshape(length, batch * 32, 1, 1) for t in (decay, beta))
        state = torch.zeros(batch * 32, 128, 128, device=x.device)  # [value][key]
        out = torch.empty(length, batch * 32, 128, 1, device=x.device)
        for i in range(length):
            state *= decay[i]
            state += (v[i] - torch.bmm(state, k[i])) * beta[i] * k[i].transpose(1, 2)
            out[i] = torch.bmm(state, q[i])
        out = out.reshape(length, batch, 32, 128).transpose(0, 1)
        gate = torch.sigmoid(x @ w["in_proj_z"].T).reshape(batch, length, 32, 128)
        y = (rms_norm(out) * self.norm * gate).flatten(-2)
        if tap is not None:
            tap(("in_proj_qkv", "in_proj_z"), x)
            tap(("out_proj",), y)
        return y @ w["out_proj"].T


ROTARY = 1.0 / (10000000 ** (torch.arange(0, 64, 2).float() / 64))


def rotation_angles(length):
    angles = torch.arange(length).float()[:, None] * ROTARY
    return torch.cat((angles, angles), -1)


def rotate(x):
    """x [batch, heads, length, 256]; the first 64 values of a head rotate with the position."""
    angles = rotation_angles(x.shape[2]).to(x.device)
    a, rest = x[..., :64], x[..., 64:]
    turned = torch.cat((-a[..., 32:], a[..., :32]), -1)
    return torch.cat((a * angles.cos() + turned * angles.sin(), rest), -1)


class FullAttention:
    matrices = ("q_proj", "k_proj", "v_proj", "o_proj")

    def __init__(self, prefix):
        prefix += "self_attn."
        self.w = {k: weight(prefix + k + ".weight") for k in self.matrices}
        self.q_norm, self.k_norm = weight(prefix + "q_norm.weight"), weight(prefix + "k_norm.weight")

    def __call__(self, x, w=None, tap=None):
        w = w or self.w
        batch, length, _ = x.shape
        q, gate = (x @ w["q_proj"].T).view(batch, length, 16, 512).chunk(2, -1)
        k = (x @ w["k_proj"].T).view(batch, length, 2, 256)
        v = (x @ w["v_proj"].T).view(batch, length, 2, 256)
        q = rotate((rms_norm(q) * (1 + self.q_norm)).transpose(1, 2))
        k = rotate((rms_norm(k) * (1 + self.k_norm)).transpose(1, 2)).repeat_interleave(8, 1)
        v = v.transpose(1, 2).repeat_interleave(8, 1)
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        scores = (q @ k.transpose(2, 3) / 16).masked_fill(future, float("-inf"))
        y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, 4096)
        y = y * torch.sigmoid(gate.reshape(batch, length, 4096))
        if tap is not None:
            tap(("q_proj", "k_proj", "v_proj"), x)
            tap(("o_proj",), y)
        return y @ w["o_proj"].T


class Experts:
    """Router, shared expert and 256 experts, 8 of them per token."""

    def __init__(self, prefix):
        prefix += "mlp."
        self.router, self.shared_gate = weight(prefix + "gate.weight"), weight(prefix + "shared_expert_gate.weight")
        self.shared = {k: weight(prefix + "shared_expert.%s.weight" % k) for k in ("gate_proj", "up_proj", "down_proj")}
        self.gate_up = raw(PREFIX + prefix + "experts.gate_up_proj").to(DEVICE)
        self.down = raw(PREFIX + prefix + "experts.down_proj").to(DEVICE)

    def __call__(self, x, expert=None, shared=None, tap=None):
        """expert(e) -> (gate_up, down) replaces the weights of expert e."""
        shape, x = x.shape, x.reshape(-1, HIDDEN)
        weights, chosen = (x @ self.router.T).softmax(-1).topk(8, -1)
        weights = (weights / weights.sum(-1, keepdim=True)).flatten()
        shared = shared or self.shared
        neurons = F.silu(x @ shared["gate_proj"].T) * (x @ shared["up_proj"].T)
        if tap is not None:
            tap(("gate_proj", "up_proj"), x)
            tap(("down_proj",), neurons)
        out = torch.sigmoid(x @ self.shared_gate.T) * (neurons @ shared["down_proj"].T)
        order = chosen.flatten().argsort(stable=True)
        counts = chosen.flatten().bincount(minlength=256).tolist()
        for e, places in enumerate(order.split(counts)):
            if not len(places):
                continue
            tokens = places.div(8, rounding_mode="floor")
            gate_up, down = expert(e) if expert else (self.gate_up[e].float(), self.down[e].float())
            inputs = x[tokens]
            gate, up = (inputs @ gate_up.T).chunk(2, -1)
            neurons = F.silu(gate) * up
            if tap is not None:
                tap(e, inputs, neurons)
            out.index_add_(0, tokens, (neurons @ down.T) * weights[places][:, None])
        return out.reshape(shape)


class NgramBlock:
    """In front of layer 1: 16 table rows per token, chosen by a hash of the last two and three tokens."""

    def __init__(self):
        prefix = "layers.1.ple."
        self.key, self.value, self.convolution, self.norm_key, self.norm_query, self.norm_convolution = (
            weight(prefix + n + ".weight")
            for n in ("key_proj", "value_proj", "conv1d", "norm_key", "norm_query", "norm_conv")
        )

    def __call__(self, x, rows):
        key = stream_norm(rows @ self.key.T, self.norm_key).unflatten(-1, (4, HIDDEN))
        query = stream_norm(x, self.norm_query).unflatten(-1, (4, HIDDEN))
        gate = (key * query).sum(-1, keepdim=True) / HIDDEN**0.5
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        y = (torch.sigmoid(gate) * (rows @ self.value.T).unsqueeze(-2)).flatten(-2)
        padded = F.pad(stream_norm(y, self.norm_convolution).transpose(1, 2), (9, 0))
        return x + y + F.silu(F.conv1d(padded, self.convolution, groups=8192, dilation=3)).transpose(1, 2)


def attention(layer):
    kind = FullAttention if layer % CONFIG["model"]["full_attention_every"] == 3 else LinearAttention
    return kind("layers.%d." % layer)


def embeddings(ids):
    """Every stream starts with the word's embedding."""
    return raw(PREFIX + "embed_tokens.weight")[ids].float().repeat(1, 1, 4)


def ngram_row_numbers(ids):
    """Row numbers [tokens][16] in the n-gram table."""
    c, end = CONFIG["ngram"], CONFIG["model"]["end_of_text"]
    m, out, history = c["multipliers"], [], [end, end, *ids]
    for i in range(2, len(history)):
        t0, t1, t2 = history[i], history[i - 1], history[i - 2]
        if t1 == end:
            t2 = end
        two = (t0 * m[0]) ^ (t1 * m[1])
        three = two ^ (t2 * m[2])
        two, three = ((h + 2**63) % 2**64 - 2**63 for h in (two, three))  # signed 64 bit, as in the original
        out.append([(two if j < 8 else three) % c["table_sizes"][j] + c["table_offsets"][j] for j in range(16)])
    return out


def ngram_rows(numbers):
    """[n, 16] row numbers -> [n, 2048] values, read from the table on disk."""
    numbers = torch.as_tensor(numbers)
    per_shard, flat = CONFIG["ngram"]["rows_per_shard"], numbers.flatten()
    order = flat.argsort()
    shards = flat[order].div(per_shard, rounding_mode="floor")
    out = torch.empty(len(flat), 128, dtype=torch.bfloat16)
    for shard in shards.unique().tolist():
        places = order[shards == shard]
        out[places] = raw(SHARD_NAME % shard, NGRAM)[flat[places] - shard * per_shard]
    return out.reshape(-1, HIDDEN)
