"""The five cards as one model: loads the images, passes words in and out. The work per token is done in model.c."""

import ctypes as ct
import json
import mmap
import os
import struct
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "..", "qwen4_35b_a3b_config.json")
DATA = os.environ.get("QWEN4_DATA") or os.path.join(HERE, "..", "qwen4_35b_a3b_bin")
NGRAM = os.environ.get("QWEN4_NGRAM") or os.path.join(DATA, "ngram")
SHARD_FILE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight.bin"
EMBEDDING_FILE = "model.language_model.embed_tokens.weight.bin"

ENGINE_REGISTERS, ENGINE_STEP = 0x02000000, 0x10000
START_REGISTER, STATUS_REGISTER = 0x78, 0x54
RESET = 0x80008000
CHUNK = 4 << 20
LOWEST = 0xF14A  # -1e30 in BF16

u32, u64, i32 = ct.c_uint32, ct.c_uint64, ct.c_int32


class Layer(ct.Structure):
    _fields_ = [
        ("jobs_memory", u64 * 9 * 2),
        ("mix1_share", u32 * 2),
        ("mix1_sum", u32 * 2),
        ("attention1", u32 * 32 * 2),
        ("attention2", u32 * 16 * 2),
        ("attention_out", u32 * 2),
        ("mix2_sum", u32 * 2),
        ("finish", u32 * 2),
        ("group", u32 * 2),
        ("router", u32 * 2),
        ("shared", u32 * 2),
        ("jobs", u32 * 9 * 2),
    ]


class Card(ct.Structure):
    _fields_ = [
        *[(name, i32) for name in ("user", "c2h", "h2c", "first")],
        ("start_register", u64 * 2),
        ("status_register", u64 * 2),
        *[(name, u64) for name in ("share1", "mixed1", "heads", "share2", "mixed2")],
        *[(name, u64) for name in ("routed", "experts", "inbox", "ngram", "scores")],
        *[(name, u64 * 2) for name in ("streams", "rows", "position_memory")],
        ("job_bytes", ct.c_void_p * 2),
        ("position", u32 * 2),
        ("ngram1", u32 * 2),
        ("ngram2", u32 * 16 * 2),
        ("last_share", u32 * 2),
        ("last_sum", u32 * 2),
        ("head", u32 * 2),
        ("layer", Layer * 40),
    ]


class Model(ct.Structure):
    _fields_ = [
        ("card", ct.POINTER(Card)),
        ("threads", i32),
        ("core", i32 * 5),
        ("embedding", ct.c_void_p),
        ("table", ct.c_void_p),
        ("shard_rows", ct.c_int64),
        ("multipliers", ct.c_void_p),
        ("table_sizes", ct.c_void_p),
        ("table_offsets", ct.c_void_p),
        ("position_bytes", ct.c_void_p),
        ("lowest", ct.c_uint16),
    ]


Next = ct.CFUNCTYPE(ct.c_int, ct.c_int, ct.POINTER(ct.c_int), ct.POINTER(ct.c_float))

# names in eN.json -> names in model.c
BUFFERS = {"sh1": "share1", "m1": "mixed1", "og": "heads", "sh2": "share2", "m2": "mixed2", "rout": "routed",
           "exp": "experts", "inbox": "inbox", "ng": "ngram", "log": "scores"}  # fmt: skip
LAYER_PROGRAMS = {"a1": "mix1_share", "b1": "mix1_sum", "p3": "attention_out", "b2": "mix2_sum", "fin": "finish",
                  "group": "group", "router": "router", "shared": "shared"}  # fmt: skip


def word(address):
    return address >> 3


def pointer(array):
    return array.ctypes.data


class Cards:
    def __init__(self, devices=(0, 1, 2, 3, 4), cores=(1, 2, 3, 4, 5)):
        """devices: number of each card's /dev/xdmaN_*; the last one holds no slice of the streams.
        cores: host cores, one thread each (5 = one per card, 1 = one thread for all, -1 = not pinned)."""
        self.devices, self.engines = devices, os.path.join(DATA, "engines")
        self.meta = []
        for e in range(10):
            with open(os.path.join(self.engines, "e%d.json" % e), encoding="utf-8") as f:
                self.meta.append(json.load(f))
        self.cards, self.keep = (Card * 5)(), []  # keep: arrays the C code points to
        for i, device in enumerate(devices):
            self._describe(self.cards[i], i, device)
        with open(CONFIG, encoding="utf-8") as f:
            table = json.load(f)["ngram"]
        numbers = [np.array(table[k], np.int64) for k in ("multipliers", "table_sizes", "table_offsets")]
        files = [os.open(os.path.join(NGRAM, SHARD_FILE % s), os.O_RDONLY) for s in range(table["shards"])]
        files = np.array(files, np.int32)
        embedding = np.memmap(os.path.join(DATA, "weights", EMBEDDING_FILE), np.uint16, "r")
        self.keep += [*numbers, files, embedding]
        self.model = Model(
            self.cards, len(cores), (i32 * 5)(*cores), pointer(embedding), pointer(files), table["rows_per_shard"],
            *map(pointer, numbers), pointer(self.positions), LOWEST,
        )  # fmt: skip
        library = os.path.join(DATA, "model.so")
        source = os.path.join(HERE, "model.c")
        subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-pthread", "-o", library, source])
        self.library = ct.CDLL(library)
        if (self.library.card_size(), self.library.model_size()) != (ct.sizeof(Card), ct.sizeof(Model)):
            raise RuntimeError("cards.py and model.c describe different structures")

    def _describe(self, c, i, device):
        c.first = 2 * i
        c.user, c.c2h, c.h2c = (os.open("/dev/xdma%d_%s" % (device, n), os.O_RDWR) for n in ("user", "c2h_0", "h2c_0"))
        for short, name in BUFFERS.items():
            setattr(c, name, self.meta[2 * i]["sh"][short])
        for k in (0, 1):
            meta = self.meta[2 * i + k]
            arrays = np.load(os.path.join(self.engines, "e%d.npz" % (2 * i + k)))
            jobs = np.ascontiguousarray(arrays["enc"])
            self.keep.append(jobs)
            c.job_bytes[k] = pointer(jobs)
            c.start_register[k] = ENGINE_REGISTERS + k * ENGINE_STEP + START_REGISTER
            c.status_register[k] = ENGINE_REGISTERS + k * ENGINE_STEP + STATUS_REGISTER
            c.head[k], c.streams[k] = word(meta["head"]), meta["XS"]
            if i < 4:
                c.rows[k], c.position_memory[k] = meta["E"], meta["pos"]
                c.position[k], c.ngram1[k] = word(meta["pos"]), word(meta["ng1"])
                c.last_share[k], c.last_sum[k] = word(meta["a"]), word(meta["b"])
                c.ngram2[k][:] = [word(a) for a in meta["ng2"]]
                if i == k == 0:
                    self.positions = np.ascontiguousarray(arrays["pos"])
            for layer, programs in zip(c.layer, meta["layers"], strict=True):
                layer.jobs_memory[k][:] = programs["j"]
                layer.jobs[k][:] = [word(a) for a in programs["j"]]
                if i < 4:
                    for short, name in LAYER_PROGRAMS.items():
                        getattr(layer, name)[k] = word(programs[short])
                    for short, name in (("att1", "attention1"), ("att2", "attention2")):
                        for n, address in enumerate(programs[short]):
                            getattr(layer, name)[k][n] = word(address)

    def load(self, report=print):
        """Reset the engines, copy the images to the cards and compare every byte."""
        for c in self.cards:
            for k in (0, 1):
                started, engine = time.time(), c.first + k
                os.pwrite(c.user, struct.pack("<I", RESET), c.status_register[k])
                time.sleep(0.01)
                if struct.unpack("<I", os.pread(c.user, 4, c.status_register[k]))[0] >> 8 & 1:
                    raise RuntimeError("engine %d is busy after its reset" % engine)
                for name in ("par", "prg"):
                    address, size = self.meta[engine][name]
                    self._copy(c, os.path.join(self.engines, "e%d.%s" % (engine, name)), address, size)
                seconds = time.time() - started
                report(
                    "engine %d on card %d: written and read back, %.0f s" % (engine, self.devices[engine // 2], seconds)
                )
        self.clear()

    @staticmethod
    def _copy(c, path, address, size):
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
            if len(image) != size:
                raise RuntimeError("%s has %d bytes, expected %d" % (path, len(image), size))
            for at in range(0, size, CHUNK):
                data = image[at : at + CHUNK]
                written = os.pwrite(c.h2c, data, address + at)
                if written != len(data) or os.pread(c.c2h, len(data), address + at) != data:
                    raise RuntimeError("card memory differs from %s near byte %d" % (path, at))

    def clear(self):
        """New conversation: attention states and caches to zero."""
        zero = bytes(CHUNK)
        for c in self.cards:
            for k in (0, 1):
                address, size = self.meta[c.first + k]["ten"]
                for at in range(0, size, CHUNK):
                    os.pwrite(c.h2c, zero[: min(CHUNK, size - at)], address + at)

    def run(self, words, more=0, first=0, want=None, scores=None, after=None):
        """Process words[first:] and `more` words of the model's own choice.

        want    per step: compute scores? (default: always)
        scores  uint16 array [steps, 248320] for the BF16 scores
        after   called with (position, best four words, their scores); returns the next word, or -1 to stop
        Returns (words, times); see model.c for the columns of times.
        """
        given = len(words) - first
        steps = given + more
        out, times = np.zeros(first + steps + 1, np.int32), np.zeros((steps, 16))
        out[: len(words)] = words
        want = None if want is None else np.ascontiguousarray(want, np.uint8)
        optional = [None if a is None else ct.c_void_p(pointer(a)) for a in (want, scores)]
        code = self.library.run(
            ct.byref(self.model), ct.c_void_p(pointer(out)), first, given, steps, *optional,
            ct.c_void_p(pointer(times)), Next(after) if after else Next(),
        )  # fmt: skip
        if code:
            raise RuntimeError("the run stopped with code %d" % code)
        return out[: first + steps], times
