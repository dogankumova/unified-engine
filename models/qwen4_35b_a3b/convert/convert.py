"""Convert all matrices to 4 bit, layer by layer, with the inputs the original model really sees.

    python convert.py [--layers N]      -> QWEN4_DATA/converted/*.pt, {"codes", "scales"} per matrix

The calibration texts run through the original model once. In every layer the second moment of each matrix's inputs is
collected first, then the matrix is converted for it (quant.convert_4bit). Finished layers are not converted again; the
texts still have to pass through them.
"""

import argparse
import os
import time

import reference_model as M
import torch
import torch.nn.functional as F
from calibration import Moments, Texts, free_memory, through_ngram_block
from locations import CONFIG, CONVERTED
from quant import convert_4bit, pack_4bit, unpack_4bit

BATCH = 8  # texts at once
ROWS = 8192  # rows of a matrix converted at once
OWN_WEIGHT = 256  # an expert's own inputs are mixed with this many "average" ones, so rarely chosen experts stay safe


def path(name):
    return os.path.join(CONVERTED, name + ".pt")


def save(name, result):
    codes, scales = pack_4bit(*result)
    if not torch.equal(unpack_4bit(codes, scales), result[0]):
        raise RuntimeError("codes of %s do not reproduce its values" % name)
    torch.save({"codes": codes.cpu(), "scales": scales.cpu()}, path(name) + ".part")
    os.replace(path(name) + ".part", path(name))


def convert_matrix(name, weights, moment):
    parts = [convert_4bit(weights[None, at : at + ROWS], moment[None]) for at in range(0, len(weights), ROWS)]
    save(name, tuple(torch.cat([part[i][0] for part in parts]) for i in range(3)))


def convert_experts(prefix, experts, inputs, neurons, block_input):
    x = block_input.reshape(-1, M.HIDDEN)
    average, probe = x.T @ x / len(x), x[:: len(x) // 2048]
    for at in range(0, 256, 16):
        gate_up, down = experts.gate_up[at : at + 16].float(), experts.down[at : at + 16].float()
        moment_in = torch.empty(16, M.HIDDEN, M.HIDDEN, device=M.DEVICE)
        moment_out = torch.empty(16, 512, 512, device=M.DEVICE)
        for i in range(16):
            gate, up = (probe @ gate_up[i].T).chunk(2, -1)
            h, n = F.silu(gate) * up, OWN_WEIGHT
            moment_in[i], moment_out[i] = n * average, n * (h.T @ h) / len(h)
            if at + i in inputs:
                own, h = inputs.pop(at + i).to(M.DEVICE), neurons.pop(at + i).to(M.DEVICE)
                moment_in[i] += own.T @ own
                moment_out[i] += h.T @ h
                n += len(own)
            moment_in[i] /= n
            moment_out[i] /= n
        save(prefix + "experts_gate_up.%03d" % at, convert_4bit(gate_up, moment_in))
        save(prefix + "experts_down.%03d" % at, convert_4bit(down, moment_out))


def convert_layer(layer, x, rows, finished):
    """Convert one layer; x holds the streams of all calibration texts and is advanced by the layer."""
    prefix = "layers.%d." % layer
    mixing1, attention = M.Mixing(prefix + "attn_hyper_connection."), M.attention(layer)
    mixing2, experts = M.Mixing(prefix + "mlp_hyper_connection."), M.Experts(prefix)
    batches = range(0, len(x), BATCH)
    ngram = M.NgramBlock() if layer == 1 else None
    moments1, moments, moments2, block_inputs = Moments(), Moments(), Moments(), []
    for at in batches:
        streams = x[at : at + BATCH].to(M.DEVICE)
        if ngram:
            streams = through_ngram_block(streams, rows[at : at + BATCH], ngram)
        a, w = mixing1(streams, tap=moments1)
        streams = M.add_block(streams, attention(a, tap=moments), w)
        block_inputs.append(mixing2(streams, tap=moments2)[0])
        x[at : at + BATCH] = streams.cpu()

    inputs, neurons = {}, {}

    def tap(name, values, h=None):
        if isinstance(name, int):
            inputs[name], neurons[name] = values.cpu(), h.cpu()
        else:
            moments(name, values)

    block_inputs = torch.cat(block_inputs)
    out = experts(block_inputs, tap=tap)
    for at in batches:
        streams = x[at : at + BATCH].to(M.DEVICE)
        x[at : at + BATCH] = M.add_block(streams, out[at : at + BATCH], mixing2(streams)[1]).cpu()
    del out
    if finished:
        return
    for mixing, collected in ((mixing1, moments1), (mixing2, moments2)):
        convert_mixing(mixing, collected)
    for name, weights in attention.w.items():
        convert_matrix(prefix + name, weights, moments.of(name))
    for name, weights in experts.shared.items():
        convert_matrix(prefix + "shared." + name, weights, moments.of(name))
    convert_experts(prefix, experts, inputs, neurons, block_inputs)


def convert_mixing(mixing, moments):
    convert_matrix(mixing.prefix + "input_mix_weight_down", mixing.down, moments.of("down"))
    convert_matrix(mixing.prefix + "input_mix_weight_up", mixing.up, moments.of("up"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, default=CONFIG["model"]["layers"], help="stop after this many layers")
    args = parser.parse_args()
    os.makedirs(CONVERTED, exist_ok=True)
    started, texts = time.time(), Texts("calibration")
    x = texts.streams()
    for layer in range(args.layers):
        convert_layer(layer, x, texts.rows, finished=os.path.exists(path("layers.%d.experts_down.240" % layer)))
        free_memory()
        print("layer %d, %.0f s" % (layer, time.time() - started), flush=True)
    if args.layers < CONFIG["model"]["layers"]:
        return
    last, moments = M.Mixing("hyper_connection_mixer.", last=True), Moments()
    for at in range(0, len(x), BATCH):
        moments("head", last(x[at : at + BATCH].to(M.DEVICE), tap=moments))
    convert_mixing(last, moments)
    convert_matrix("lm_head", M.raw("lm_head.weight").to(M.DEVICE).float(), moments.of("head"))
    print("done, %.0f s" % (time.time() - started))


if __name__ == "__main__":
    main()
