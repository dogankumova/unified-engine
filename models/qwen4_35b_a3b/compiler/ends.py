"""What lies outside the 40 equal layers: the n-gram block in front of layer 1, the last mixing and the head."""

import torch
from ops import BF, HIDDEN, STREAMS, A, B, Ops, one_hot
from streams import Streams

ENGINES = 10
HEAD_ROWS = 248320 // ENGINES
NGRAM_SHARE = 576  # one engine's sums: per stream [k x k, k x query], per stream [query x query], [v x v]; 9 rows


def compile_head(ops, place, shared):
    """This engine's tenth of the head: scores of 24,832 words."""
    to = shared["log"] + place * HEAD_ROWS * BF
    return ops.shard.place(lambda: ops.memory_matvec_4bit(shared["m1"], ops.head, HEAD_ROWS, HIDDEN, to))


class HeadOnly(Ops):
    """Engines 8 and 9 hold no slice of the streams."""

    def __init__(self, shard, place, shared, own):
        super().__init__(shard)
        self.head = shard.upload_matrix(own["head"])
        self.programs = {"head": compile_head(self, place, shared)}


class Ends(Streams):
    def setup(self, own):
        for name, count in (("ROWS", HIDDEN), ("VALUE", 256), ("SUMS_NGRAM", NGRAM_SHARE), ("GATE_SIZE", 256),
                            ("OUT_SIZE", 256), ("RING", 16 * 1024)):  # fmt: skip
            self.buffer(name, count)
        self.key, self.value, self.head = (self.shard.upload_matrix(own[name]) for name in ("key", "value", "head"))
        self.upload("NORM_KEY_QUERY", own["norm_key_query"])
        self.upload("NORM_CONVOLUTION", own["norm_convolution"])
        self.upload("CONVOLUTION", own["convolution"])
        self.upload("EPSILON_NGRAM", torch.stack([one_hot(0, value=HIDDEN * 1e-6)] * 8 + [torch.zeros(64)]))
        self.upload("SIGNS", torch.stack((one_hot(1), -one_hot(1), one_hot(0, value=1e-6))))

    def compile(self):
        place, p = self.shard.place, self.programs
        p["ng1"] = place(self.ngram1)
        p["ng2"] = [place(lambda n=n: self.ngram2(n)) for n in range(16)]
        p["a"] = place(self.first)
        p["b"] = place(lambda: self.mixed(1))
        p["head"] = compile_head(self, self.place_, self.shared)

    def ngram1(self):
        """Table rows -> key and value, own columns, and this engine's part of their square sums and products."""
        self.load("ROWS", 0, A(0), HIDDEN)
        self.matvec_8bit(A(0), self.value, 0, A(5120), HIDDEN, 256)
        self.store(A(5120), "VALUE", 0, 256)
        self.load("X0", 0, A(6144), 1024)
        self.load("NORM_KEY_QUERY", 0, B(0), 1024)
        for s in range(STREAMS):  # a sum of products = row times a matrix that holds the other row
            key, stream, matrix = A(4096 + 256 * s), A(6144 + 256 * s), 4096 + 512 * s
            self.matvec_8bit(A(0), self.key, s, key, HIDDEN, 256)
            self.scale(key, B(matrix), 256, 1.0)
            self.mul(stream, B(256 * s), B(matrix + 256), 256)
            self.matvec(key, B(matrix), A(8192 + 64 * s), 256, 2)
            self.scale(stream, B(8192 + 256 * s), 256, 1.0)
            self.matvec(stream, B(8192 + 256 * s), A(8448 + 64 * s), 256, 1)
        self.scale(A(5120), B(9216), 256, 1.0)
        self.matvec(A(5120), B(9216), A(8704), 256, 1)
        self.ue.sram_to_accelerator_memory(A(8192), self.shared["ng"] + NGRAM_SHARE * BF * self.part, NGRAM_SHARE)

    def root_of(self, name, row):
        """Scalar register = 8 / sqrt(value 0 of a row); bank A 1024 holds zeros."""
        self.load_bias(name, row)
        self.inverse_root(A(1024), 64)

    def ngram2(self, n):
        """All sums -> gate per stream, gated value, convolution over tokens n, n-3, n-6, n-9; result added."""
        load, shares = self.ue.accelerator_memory_to_sram, self.shared["ng"]
        load(shares, A(0), NGRAM_SHARE)
        load(shares + NGRAM_SHARE * BF, B(0), 7 * NGRAM_SHARE)
        for other in range(7):
            self.add(A(0), B(NGRAM_SHARE * other), A(0), NGRAM_SHARE)
        self.load("EPSILON_NGRAM", 0, B(4096), NGRAM_SHARE)
        self.add(A(0), B(4096), A(0), NGRAM_SHARE)
        self.store(A(0), "SUMS_NGRAM", 0, NGRAM_SHARE)
        self.load("ZERO", 0, A(1024), 64)
        self.load("SIGNS", 0, B(4736), 192)
        self.load("IDENTITY", 0, A(16384), 64)
        for s in range(STREAMS):  # gate g before the signed root, and |g| = relu(g) + relu(-g) at least 1e-6
            gate = A(2048 + 64 * s)
            self.root_of("SUMS_NGRAM", s)
            self.scale(A(64 * s), gate, 64)
            self.root_of("SUMS_NGRAM", 4 + s)
            self.scale(gate, gate, 64)
            self.scale(gate, gate, 64, 0.5**0.5)
            self.matvec(gate, B(4736), A(2560), 64, 1, act=self.relu)
            self.matvec(gate, B(4800), B(6656), 64, 1, act=self.relu)
            self.add(A(2560), B(6656), A(2560), 64)
            self.add(A(2560), B(4864), A(2816 + 64 * s), 64)
        self.store(A(2816), "GATE_SIZE", 0, 256)
        self.load("VALUE", 0, A(4096), 256)
        for s in range(STREAMS):  # sigmoid(g / sqrt|g|) x value; the square sum follows from the value's
            gate = A(3072 + 64 * s)
            self.root_of("GATE_SIZE", s)
            self.scale(A(2048 + 64 * s), gate, 64)
            self.scale(gate, gate, 64, 0.125)
            self.matvec(gate, B(4736), B(7168 + 64 * s), 64, 1, act=self.sigmoid)
            self.pick(16384, 0, 7168 + 64 * s)
            self.scale(A(4096), A(5120 + 256 * s), 256)
            self.scale(A(512), A(6144 + 64 * s), 64)
            self.scale(A(6144 + 64 * s), A(6144 + 64 * s), 64)
        self.load("EPSILON", 0, B(7424), 256)
        self.add(A(6144), B(7424), A(6144), 256)
        self.store(A(6144), "OUT_SIZE", 0, 256)
        for s in range(STREAMS):
            self.root_of("OUT_SIZE", s)
            self.scale(A(5120 + 256 * s), A(7168 + 256 * s), 256)
        self.load("NORM_CONVOLUTION", 0, B(8192), 1024)
        self.mul(A(7168), B(8192), A(8192), 1024)
        self.store(A(8192), "RING", n * 1024, 1024)
        self.load("CONVOLUTION", 0, B(16384), 4096)
        self.mul(A(8192), B(16384), B(20480), 1024)
        for tap in (1, 2, 3):
            self.load("RING", (n - 3 * tap) % 16 * 1024, A(9216), 1024)
            self.mul(A(9216), B(16384 + 1024 * tap), A(10240), 1024)
            self.add(A(10240), B(20480), B(20480) if tap < 3 else A(11264), 1024)
        self.load("IDENTITY", 0, B(24576), 4096)
        self.load("X0", 0, B(32768), 1024)
        for i in range(16):
            self.matvec(A(11264 + 64 * i), B(24576), B(28672 + 64 * i), 64, 64, act=self.silu)
        self.add(A(5120), B(28672), A(12288), 1024)
        self.add(A(12288), B(32768), A(12288), 1024)
        self.store(A(12288), "X1", 0, 1024)
