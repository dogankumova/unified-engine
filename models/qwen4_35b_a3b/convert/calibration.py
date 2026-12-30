"""Texts as tensors, and the second moments the 4-bit conversion needs."""

import json
import os

import torch
from locations import DATA
from reference_model import DEVICE, NgramBlock, embeddings, ngram_row_numbers, ngram_rows


class Texts:
    """The texts of one use ("calibration" or "evaluation") with their n-gram rows."""

    def __init__(self, use):
        with open(os.path.join(DATA, "texts.json"), encoding="utf-8") as f:
            texts = json.load(f)[use]
        self.kinds = [t["kind"] for t in texts]
        self.ids = torch.tensor([t["ids"] for t in texts])
        numbers = [n for t in texts for n in ngram_row_numbers(t["ids"])]
        self.rows = ngram_rows(numbers).reshape(*self.ids.shape, -1)

    def streams(self):
        return embeddings(self.ids)


def through_ngram_block(x, rows, block=None):
    return (block or NgramBlock())(x, rows.to(DEVICE).float())


class Moments:
    """Second moment x^T x / n of the inputs of every matrix; matrices with the same input share one."""

    def __init__(self):
        self.sums, self.counts, self.source = {}, {}, {}

    def __call__(self, names, x):
        names = (names,) if isinstance(names, str) else names
        x = x.reshape(-1, x.shape[-1])
        first = names[0]
        self.sums[first] = self.sums.get(first, 0) + x.T @ x
        self.counts[first] = self.counts.get(first, 0) + len(x)
        self.source |= dict.fromkeys(names, first)

    def of(self, name):
        first = self.source[name]
        return self.sums[first] / self.counts[first]


def free_memory():
    if DEVICE != "cpu":
        getattr(torch, DEVICE).empty_cache()
