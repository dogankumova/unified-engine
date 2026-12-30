"""Fetch the text part of the original model from Hugging Face, one raw BF16 file per tensor. A second run continues.

    python download.py weights      attention, experts, embedding, head, tokenizer   70 GB
    python download.py ngram        the n-gram table, stays on the SSD               41 GB
    python download.py --list       what is taken and what is skipped

HF_TOKEN (optional) and HF_ENDPOINT are used as in the huggingface_hub library.
"""

import argparse
import json
import os
import re
import shutil
import struct
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from locations import CONFIG, DATA, META, NGRAM, WEIGHTS

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
PIECE = 64 << 20


def fetch(file, start=None, size=None):
    request = urllib.request.Request("%s/%s/resolve/main/%s" % (ENDPOINT, CONFIG["model"]["hf_repo"], file))
    if os.environ.get("HF_TOKEN"):
        # unredirected: the token goes to the model host only, not to the storage it redirects to
        request.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    if size is not None:
        request.add_header("Range", "bytes=%d-%d" % (start, start + size - 1))
    problem = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                data = answer.read()
            if size is None or len(data) == size:
                return data
            problem = "%d bytes instead of %d" % (len(data), size)
        except OSError as error:
            problem = error
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("%s: %s" % (file, problem))


def read_index():
    """Name -> file, offset, size, shape of every tensor, from the headers of the safetensors files."""
    files = sorted(set(json.loads(fetch("model.safetensors.index.json"))["weight_map"].values()))

    def header(file):
        n = struct.unpack("<Q", fetch(file, 0, 8))[0]
        return file, 8 + n, json.loads(fetch(file, 8, n))

    tensors = {}
    with ThreadPoolExecutor(4) as pool:
        for file, base, entries in pool.map(header, files):
            for name, entry in entries.items():
                if name != "__metadata__":
                    start, end = entry["data_offsets"]
                    tensors[name] = {"file": file, "at": base + start, "size": end - start,
                                     "shape": entry["shape"], "dtype": entry["dtype"]}  # fmt: skip
    return tensors


def part_of(name):
    if "visual" in name or "mtp" in name:
        return "skipped"
    return "ngram" if "ngram_embedding.shard" in name else "weights"


def download(tensors, names, folder):
    os.makedirs(folder, exist_ok=True)

    def path(name):
        return os.path.join(folder, name + ".bin")

    def complete(name):
        return os.path.exists(path(name)) and os.path.getsize(path(name)) == tensors[name]["size"]

    todo = [n for n in names if not complete(n)]
    total = sum(tensors[n]["size"] for n in todo)
    if shutil.disk_usage(folder).free < total + (20 << 30):
        raise SystemExit("not enough disk space: %.0f GB and a reserve of 20 GB are needed" % (total / 1e9))
    left = {n: -(-tensors[n]["size"] // PIECE) for n in todo}
    lock, state = threading.Lock(), {"done": 0, "shown": time.time()}
    for name in todo:
        with open(path(name) + ".part", "wb"):
            pass

    def piece(job):
        name, offset = job
        entry = tensors[name]
        data = fetch(entry["file"], entry["at"] + offset, min(PIECE, entry["size"] - offset))
        with open(path(name) + ".part", "r+b") as f:
            f.seek(offset)
            f.write(data)
        with lock:
            state["done"] += len(data)
            left[name] -= 1
            finished = left[name] == 0
            if time.time() - state["shown"] > 10:
                state["shown"] = time.time()
                print("%.1f of %.1f GB" % (state["done"] / 1e9, total / 1e9), flush=True)
        if finished:
            os.replace(path(name) + ".part", path(name))

    jobs = [(n, offset) for n in todo for offset in range(0, tensors[n]["size"], PIECE)]
    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(piece, jobs):
            pass
    wrong = [n for n in names if not complete(n)]
    if wrong:
        raise SystemExit("incomplete: %s" % wrong)
    print("%d tensors complete in %s" % (len(names), folder))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", nargs="?", choices=("weights", "ngram"))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if not args.part and not args.list:
        parser.error("choose a part, or --list")
    tensors = read_index()
    if args.list:
        groups = defaultdict(lambda: [0, 0])
        for name, entry in tensors.items():
            group = groups[part_of(name), re.sub(r"\d+", "N", name)]
            group[0] += 1
            group[1] += entry["size"]
        for (part, name), (count, size) in sorted(groups.items()):
            print("%-8s %4d x %8.3f GB  %s" % (part, count, size / 1e9, name))
        return
    os.makedirs(os.path.dirname(META), exist_ok=True)
    with open(META, "w", encoding="utf-8") as f:
        json.dump(tensors, f)
    names = [n for n in tensors if part_of(n) == args.part]
    download(tensors, names, WEIGHTS if args.part == "weights" else NGRAM)
    if args.part == "weights":
        with open(os.path.join(DATA, "tokenizer.json"), "wb") as f:
            f.write(fetch("tokenizer.json"))


if __name__ == "__main__":
    main()
