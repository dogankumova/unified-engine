"""How often does the converted model choose the same next word as the original?

    python evaluate.py [--variant converted|bf16]

Both models read the evaluation texts, each with its own streams, so differences add up over the 40 layers as on the
cards. `bf16` keeps the original weights and rounds only the values between the blocks.
Writes QWEN4_DATA/evaluation.json and evaluation.npz (texts and the original's words, for `qwen4_35b_a3b_run.py test`).
"""

import argparse
import json
import os
import time

import numpy as np
import reference_model as M
import torch
import torch.nn.functional as F
from calibration import Texts, free_memory, through_ngram_block
from locations import CONVERTED, DATA
from quant import to_bf16, unpack_4bit


def load(name):
    file = torch.load(os.path.join(CONVERTED, name + ".pt"))
    return unpack_4bit(file["codes"].to(M.DEVICE), file["scales"].to(M.DEVICE))


def converted_mixing(prefix, last=False):
    mixing = M.Mixing(prefix, last)
    mixing.down, mixing.up = load(prefix + "input_mix_weight_down"), load(prefix + "input_mix_weight_up")
    if not last:
        mixing.inject = to_bf16(mixing.inject)
    return mixing


class Layer:
    """One layer with original or converted weights."""

    def __init__(self, layer, attention, experts, converted):
        prefix = "layers.%d." % layer
        make = converted_mixing if converted else M.Mixing
        self.mixing1, self.mixing2 = make(prefix + "attn_hyper_connection."), make(prefix + "mlp_hyper_connection.")
        self.attention, self.experts = attention, experts
        self.attention_weights = self.shared = self.expert = None
        if converted:
            self.attention_weights = {k: load(prefix + k) for k in attention.matrices}
            self.shared = {k: load(prefix + "shared." + k) for k in experts.shared}
            gate_up, down = (
                torch.cat([load(prefix + "experts_%s.%03d" % (k, at)).to(torch.bfloat16) for at in range(0, 256, 16)])
                for k in ("gate_up", "down")
            )
            self.expert = lambda e: (gate_up[e].float(), down[e].float())

    def __call__(self, x, rounding):
        x = rounding(x)
        a, w = self.mixing1(x)
        x = rounding(M.add_block(x, rounding(self.attention(rounding(a), self.attention_weights)), rounding(w)))
        a, w = self.mixing2(x)
        out = self.experts(rounding(a), expert=self.expert, shared=self.shared)
        return rounding(M.add_block(x, rounding(out), rounding(w)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=("converted", "bf16"), default="converted")
    variant, started = parser.parse_args().variant, time.time()
    converted, texts = variant == "converted", Texts("evaluation")
    roundings = {"original": lambda t: t, variant: to_bf16 if variant == "bf16" else lambda t: t}
    x = {name: texts.streams() for name in roundings}
    for number in range(40):
        attention, experts, ngram = (
            M.attention(number),
            M.Experts("layers.%d." % number),
            number == 1 and M.NgramBlock(),
        )
        for name, rounding in roundings.items():
            layer, streams = Layer(number, attention, experts, converted and name == variant), x[name].to(M.DEVICE)
            if ngram:
                streams = through_ngram_block(streams, texts.rows, ngram)
            x[name] = layer(streams, rounding).cpu()
            del layer, streams
            free_memory()
        change = (x[variant] - x["original"]).norm() / x["original"].norm()
        print(
            "layer %2d, %4.0f s, difference of the streams %.3f" % (number, time.time() - started, change), flush=True
        )
        del attention, experts, ngram
        free_memory()

    best, loss = {}, {}
    for name in roundings:
        use_4bit = converted and name == variant
        last = (converted_mixing if use_4bit else M.Mixing)("hyper_connection_mixer.", True)
        head = load("lm_head") if use_4bit else M.raw("lm_head.weight").to(M.DEVICE).float()
        words, losses = [], []
        for text, ids in zip(x[name], texts.ids.to(M.DEVICE), strict=True):
            scores = last(text.to(M.DEVICE)) @ head.T
            words.append(scores.argmax(-1).cpu())
            losses.append(F.cross_entropy(scores[:-1], ids[1:], reduction="none").cpu())
        best[name], loss[name] = torch.stack(words), torch.stack(losses)
        del last, head
        free_memory()

    same = (best[variant] == best["original"]).float()
    result = {
        "variant": variant,
        "words": same.numel(),
        "same_next_word": round(float(same.mean()), 4),
        "same_next_word_by_text": [[k, round(float(s.mean()), 4)] for k, s in zip(texts.kinds, same, strict=True)],
        "loss": round(float(loss[variant].mean()), 4),
        "loss_original": round(float(loss["original"].mean()), 4),
    }
    print(json.dumps(result, indent=1))
    with open(os.path.join(DATA, "evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    np.savez(os.path.join(DATA, "evaluation.npz"), ids=texts.ids.int().numpy(), kind=np.array(texts.kinds),
             top=best["original"].int().numpy())  # fmt: skip


if __name__ == "__main__":
    main()
