"""The four residual streams and the two mixings of a layer, one engine's 256 columns.

A mixing needs sums over all 2,048 columns. Every engine computes its share from
its own columns (`share`), the host passes the eight shares around, and every
engine adds them up and finishes its own columns (`mixed`).
"""

import torch
from ops import BF, HIDDEN, SLICE, STREAMS, A, B, Ops, one_hot

ALL = STREAMS * SLICE  # 1024 values: four streams, own columns
SHARE = 1280  # one engine's share: 4 x 256 products, then per stream a row [square sum, 4 inject sums]
MEAN = 0.25 * 32**0.5  # mean over the streams; the root of 32 completes the norm, which is taken over a row of 64


class Streams(Ops):
    def __init__(self, shard, part, place, shared, own, residual):
        """part = 0..7, the slice of the model; place = 0 or 1 on the card; shared = buffers both engines use;
        residual = the streams' own buffers, common to all layers."""
        super().__init__(shard)
        self.part, self.place_, self.shared, self.programs, self.mix = part, place, shared, {}, {}
        self.upload("IDENTITY", torch.eye(64))
        self.buffer("ZERO", 1024)
        self.upload("EPSILON", one_hot(0, value=HIDDEN * 1e-6).expand(4, 64).contiguous())
        self.setup(own)
        for name, count in (("X0", ALL), ("X1", ALL), ("X2", ALL), ("Y1", ALL), ("Y2", ALL), ("SUMS", 256),
                            ("INJECT1", 64), ("INJECT2", 64), ("ATTENTION", SLICE)):  # fmt: skip
            self.buffer(name, count)
        for i in (1, 2):
            weights = own.get("mix%d" % i)
            if weights:
                self.upload("NORM%d" % i, weights["norm"])
                self.upload("INJECT_WEIGHT%d" % i, weights["inject"])
                self.mix[i] = [shard.upload_matrix(weights[name]) for name in ("down", "up")]
        self.addr.update(residual)
        self.compile()

    def setup(self, own):
        raise NotImplementedError

    def compile(self):
        place, p = self.shard.place, self.programs
        p["a1"] = place(self.first)
        p["b1"] = place(lambda: self.mixed(1))
        p["p3"] = place(self.after_attention)
        p["b2"] = place(lambda: self.mixed(2))
        p["fin"] = place(self.finish)
        self.compile_attention()

    def share(self, i, x):
        """Streams at bank A `x` -> this engine's share of mixing i."""
        self.load("NORM%d" % i, 0, B(0), ALL)
        self.load("INJECT_WEIGHT%d" % i, 0, B(1024), 5120)
        self.mul(A(x), B(0), A(1024), ALL)
        self.store(A(1024), "Y%d" % i, 0, ALL)
        for s in range(STREAMS):
            # Row 0 of the inject matrix is replaced by the stream itself, so its product is the square sum.
            stream, matrix = A(x + SLICE * s), B(1024 + 1280 * s)
            self.scale(stream, matrix, SLICE, 1.0)
            self.matvec(stream, matrix, A(3072 + 64 * s), SLICE, 5)
            self.matvec_4bit(A(1024 + SLICE * s), self.mix[i][0], s, A(2048 + 256 * s), SLICE, 256)
        self.ue.sram_to_accelerator_memory(A(2048), self.shared["sh%d" % i] + self.part * SHARE * BF, SHARE)

    def mixed(self, i):
        """All eight shares -> own columns of the block's input, and the inject weights."""
        load, shares = self.ue.accelerator_memory_to_sram, self.shared["sh%d" % i]
        load(shares, A(0), SHARE)
        load(shares + SHARE * BF, B(0), 7 * SHARE)
        for other in range(7):
            self.add(A(0), B(SHARE * other), A(0), SHARE)
        self.load("EPSILON", 0, B(10240), 256)
        self.add(A(1024), B(10240), A(1024), 256)
        self.store(A(1024), "SUMS", 0, 256)
        self.load("ZERO", 0, A(1280), 64)
        self.load("Y%d" % i, 0, A(2048), ALL)
        for s in range(STREAMS):  # each stream times 8 / sqrt(its square sum + epsilon), and the sums over the streams
            self.load_bias("SUMS", s)
            self.inverse_root(A(1280), 64)
            bank = B if s else A
            self.scale(A(256 * s), bank(12288), 256)
            self.scale(A(1024 + 64 * s), bank(12544), 64)
            self.scale(A(2048 + SLICE * s), A(2048 + SLICE * s), SLICE)
            if s:
                self.add(A(12288), B(12288), A(12288), 256)
                self.add(A(12544), B(12544), A(12544), 64)
        self.scale(A(12288), A(12288), 256, MEAN)
        self.scale(A(12544), A(12544), 64, MEAN)
        self.load("IDENTITY", 0, B(16384), 4096)
        for row in range(4):
            self.matvec(A(12288 + 64 * row), B(16384), A(4096 + 64 * row), 64, 64, act=self.silu)
        self.matvec_4bit(A(4096), self.mix[i][1], 0, B(20480), 256, ALL, act=self.sigmoid)
        for s in range(STREAMS):  # gate x stream, mean over the streams
            self.mul(A(2048 + SLICE * s), B(20480 + SLICE * s), (B if s else A)(24576), SLICE)
            if s:
                self.add(A(24576), B(24576), A(24576), SLICE)
        self.scale(A(24576), A(24576), SLICE, MEAN)
        self.ue.sram_to_accelerator_memory(A(24576), self.shared["m%d" % i] + SLICE * BF * self.part, SLICE)
        self.matvec(A(12544), B(16384), A(25600), 64, 64, act=self.sigmoid)
        self.scale(A(25600), A(25600), 64, 2.0)
        self.store(A(25600), "INJECT%d" % i, 0, 64)

    def inject(self, i, source, to):
        """Streams + inject weight x block output (bank A 0) -> bank A 8192 and card memory."""
        self.load(source, 0, B(0), ALL)
        self.load("INJECT%d" % i, 0, B(1024), 64)
        self.load("IDENTITY", 0, A(4096), 4096)
        for s in range(STREAMS):
            self.pick(4096, 1 + s, 1024)
            self.scale(A(0), A(256), SLICE)
            self.add(A(256), B(SLICE * s), A(8192 + SLICE * s), SLICE)
        self.store(A(8192), to, 0, ALL)

    def first(self):
        self.load("X0", 0, A(8192), ALL)
        self.share(1, 8192)

    def after_attention(self):
        """All heads' values -> output matrix, add to the streams, own share of the second mixing."""
        self.memory_matvec_4bit(self.shared["og"], self.w_out, SLICE, 4096, self.addr["ATTENTION"])
        self.load("ATTENTION", 0, A(0), SLICE)
        self.inject(1, "X0", "X1")
        self.share(2, 8192)

    def finish(self):
        """Own columns of the ten engines' expert sums -> streams. Two are on the card, eight come from the host."""
        load, shared, offset = self.ue.accelerator_memory_to_sram, self.shared, SLICE * BF * self.part
        load(shared["exp"] + offset, A(0), SLICE)
        load(shared["exp"] + HIDDEN * BF + offset, B(4096), SLICE)
        load(shared["inbox"] + SLICE * BF * self.place_, B(4352), 8 * SLICE,
             stride_bytes_per_chunk=SLICE * BF, stride_jump_bytes=2 * SLICE * BF)  # fmt: skip
        for other in range(9):
            self.add(A(0), B(4096 + SLICE * other), A(0), SLICE)
        self.inject(2, "X1", "X2")
