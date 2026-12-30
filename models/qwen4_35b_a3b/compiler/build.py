"""Builds the memory images: weights cut for the engines, constants and all programs.

    python build.py [ENGINE ...]        default: all ten, one after the other

Per engine, in QWEN4_DATA/engines:
    eN.par   parameters           eN.json  addresses of buffers and programs
    eN.prg   programs             eN.npz   instruction bytes the host patches at run time
"""

import argparse
import json
import os
import time

import full_attention
import numpy as np
import torch
from ends import HEAD_ROWS, NGRAM_SHARE, Ends, HeadOnly
from experts import JOB_REGISTERS, MAX_JOBS, Experts
from full_attention import FullAttention
from image import PIECE, PROGRAMS, SHARED_SIZE, TENSORS, WINDOW, Shard
from linear_attention import LinearAttention
from ops import BF, HIDDEN, word
from partition import ends_part, layer_part
from streams import SHARE

# isort: split
import locations  # in convert/, which `partition` puts on the path

LAYERS, STREAM_ENGINES = 40, 8


def shared_buffers():
    """Buffers both engines of a card use, in the window of its first engine."""
    sizes = {"sh1": 8 * SHARE, "m1": HIDDEN, "og": 2 * HIDDEN, "sh2": 8 * SHARE, "m2": HIDDEN, "rout": 64,
             "exp": 2 * HIDDEN, "inbox": 8 * 512, "ng": 8 * NGRAM_SHARE, "log": 2 * HEAD_ROWS}  # fmt: skip
    addresses, at = {}, TENSORS
    for name, count in sizes.items():
        addresses[name] = at
        at += (count * BF + 4095) // 4096 * 4096
    if at > TENSORS + SHARED_SIZE:
        raise MemoryError("shared buffers")
    return addresses


def build(e, layers=LAYERS):
    """-> (shard, addresses for the host, arrays for the host)"""
    started, place, shared = time.time(), e % 2, shared_buffers()
    shard = Shard(place)
    x0, x1 = shard.buffer(1024), shard.buffer(1024)
    meta = {"engine": e, "sh": shared, "layers": [], "XS": x0, "XS2": x1}
    jobs = np.zeros((LAYERS, MAX_JOBS, 256, 32), np.uint8)  # [layer][job][expert]: "register of the job = its block"
    first_full = None
    for layer in range(layers):
        own = layer_part(layer, e)
        experts = Experts(shard, place, shared, own["experts"])
        programs = {"j": experts.jobs}
        for job, register in enumerate(JOB_REGISTERS):
            for expert, address in experts.block.items():
                jobs[layer, job, expert] = np.frombuffer(shard.add_set(register, word(address)), np.uint8)
        if e < STREAM_ENGINES:
            kind = FullAttention if layer % 4 == 3 else LinearAttention
            streams = kind(shard, e, place, shared, own, {"X0": x0, "X1": x1, "X2": x0})
            programs |= {"router": experts.router, "shared": experts.shared}
            programs |= {name: at for name, at in streams.programs.items() if name != "pos"}
            if kind is FullAttention and first_full is None:
                first_full = streams
        meta["layers"].append(programs)
        if layer % 10 == 9:
            used = ["%.0f" % (n / 1e6) for n in shard.used()]
            print("engine %d layer %d, %.0f s; MB used: parameters %s, tensors %s, programs %s"
                  % (e, layer, time.time() - started, *used), flush=True)  # fmt: skip

    arrays, own = {"enc": jobs}, ends_part(e)
    if e < STREAM_ENGINES:
        ends = Ends(shard, e, place, shared, own, {"X0": x0, "X1": x0})
        meta["E"] = ends.addr["ROWS"]
        if first_full:  # all full layers share the registers, so one program per token sets them
            meta["pos"] = first_full.programs["pos"]
            positions = [full_attention.position_bytes(shard, p) for p in range(full_attention.CONTEXT)]
            arrays["pos"] = np.stack([np.frombuffer(b, np.uint8) for b in positions])
    else:
        ends = HeadOnly(shard, place, shared, own)
    meta.update(ends.programs)

    parameters, tensors, programs = shard.used()
    if parameters > TENSORS or tensors > PROGRAMS - TENSORS or programs > WINDOW - PROGRAMS:
        raise MemoryError("engine %d does not fit its window" % e)
    base = shard.image.base
    meta |= {"par": [base, parameters], "prg": [base + PROGRAMS, programs], "ten": [base + TENSORS, tensors]}
    return shard, meta, arrays


def save(folder, shard, meta, arrays):
    os.makedirs(folder, exist_ok=True)
    stem = os.path.join(folder, "e%d." % meta["engine"])
    for name in ("par", "prg"):
        address, size = meta[name]
        with open(stem + name, "wb") as f:
            for at in range(0, size, PIECE):
                f.write(shard.image.read(address + at, min(PIECE, size - at)))
    np.savez(stem + "npz", **arrays)
    with open(stem + "json", "w", encoding="utf-8") as f:
        json.dump(meta, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engines", type=int, nargs="*", choices=range(10), default=list(range(10)))
    parser.add_argument("--layers", type=int, default=LAYERS, help="fewer layers for a quick check of the compiler")
    parser.add_argument("--out", default=locations.ENGINES)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    for e in args.engines:
        started = time.time()
        shard, meta, arrays = build(e, args.layers)
        save(args.out, shard, meta, arrays)
        print("engine %d done, %.0f s; MB: parameters %.1f, tensors %.1f, programs %.1f"
              % (e, time.time() - started, *(n / 1e6 for n in shard.used())), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
