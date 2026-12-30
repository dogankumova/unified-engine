"""Linear attention, one engine's share: 4 of the 32 value heads, 2 of the 16 key/query heads.

The state of a head is a matrix S [value, key] that decays and gets a rank-one
update at every token. Rewriting 4 x 128 x 128 values per token would cost more
than all the rest, so the last 16 updates stay pending as rows (KEYS, UPDATES):

    S_now = (1 - E) * S + sum over the pending updates p of W[p] * UPDATES[p] x KEYS[p]

E is one minus the product of the decays since the last fold, W[p] the decay
product since update p. Every 16 tokens `fold` moves the updates into S. A second
BF16 matrix CARRY keeps what the rounding of S dropped.
"""

import torch
from ops import BF, HIDDEN, A, B, one_hot
from streams import Streams

GROUP = 16  # tokens between two folds
HEAD = 128
CELL = HEAD * HEAD


def constant(value):
    return torch.full((64,), float(value))


def padded(values):
    return torch.cat((values.float(), torch.zeros(64 - len(values))))


class LinearAttention(Streams):
    def setup(self, own):
        w = own["attention"]
        # The order of buffers and parameters is frozen, it reproduces the measured images byte for byte (BUILD.md).
        # INPUT and GATED are replaced by the card's shared buffers below, SHARE and the second ZERO are spare.
        for name, count in (("INPUT", HIDDEN), ("DECAY", 1024), ("DECAY_LANES", 64), ("BETA", 512), ("ROWS", 1536),
                            ("RING", 4096), ("E", 1024), ("W", 64), ("KEYS", GROUP * 512), ("UPDATES", GROUP * 512),
                            ("S", 4 * CELL), ("CARRY", 4 * CELL), ("GATED", 512), ("SHARE", HIDDEN),
                            ("ZERO", 1024)):  # fmt: skip
            self.buffer(name, count)
        self.upload("IDENTITY", torch.eye(64))
        self.upload("CONVOLUTION", w["convolution"])
        self.upload("NORM", w["norm"].reshape(1, HEAD).repeat(4, 1))
        self.upload("NEW", torch.stack([one_hot(*range(4 * n, 4 * n + 4)) for n in range(GROUP)]))
        self.upload("HEADS", torch.stack([one_hot(*range(h, 64, 4)).expand(HEAD, 64) for h in range(4)]))
        self.upload("EPSILON_KEY", one_hot(0) * 1e-6)
        self.upload("EPSILON_OUT", one_hot(0) * HEAD * 128e-6)  # q comes without its 1/sqrt(128), so the epsilon grows
        self.w_in, self.w_out = (self.shard.upload_matrix(w[name]) for name in ("in", "out"))
        self.upload("DECAY_BETA", w["decay_beta"])
        self.upload("DECAY_BIAS", padded(w["decay_bias"]))
        polynomials = [constant(v) for v in (*w["softplus"], *w["exponential"])]
        self.upload("POLYNOMIALS", torch.stack([*polynomials, padded(w["rate"]), constant(w["exp_minus_half"])]))
        spread = [one_hot(*range(h, 64, 4)) for h in range(4)]
        self.upload("SPREAD", torch.stack([constant(1), constant(1), *spread]))
        self.exp_minus_half = w["exp_minus_half"]
        self.addr["INPUT"] = self.shared["m1"]
        self.addr["GATED"] = self.shared["og"] + 512 * BF * self.part

    def compile_attention(self):
        place, p = self.shard.place, self.programs
        p["att1"] = []
        p["att2"] = [place(lambda n=n: self.token(n)) for n in range(GROUP)]
        p["group"] = place(self.fold)

    def polynomial(self, first, terms, u, to):
        """u * p(u); the coefficients are rows of POLYNOMIALS, loaded at bank A 6144 and bank B 20480; u in bank B."""
        value = 6144 + 64 * (first + terms - 1)
        for row in range(first + terms - 2, first - 1, -1):
            self.mul(A(value), B(u), A(to), 64)
            self.add(A(to), B(20480 + 64 * row), A(to), 64)
            value = to
        self.mul(A(value), B(u), A(to), 64)

    def decays(self):
        """1 - decay = 1 - exp(-rate * softplus(a x + bias)) and beta = sigmoid(b x), spread for the steps of `token`.

        1 - decay is small, so it is computed directly and never as a difference from 1:
        softplus(z) = relu(z) - log(1 - sigmoid(-|z|)), 1 - exp(-t) in two pieces that meet at t = 0.5.
        """
        self.load("INPUT", 0, A(0), HIDDEN)
        self.load("DECAY_BETA", 0, B(0), 8 * HIDDEN)
        self.load_bias("DECAY_BIAS")
        self.ue.start_queue_for_bf16_matvec_operation(0, 0, A(0), B(0), A(4096), K=HIDDEN, N=8, bias_enable=True)
        self.load("IDENTITY", 0, B(16384), 4096)
        self.load("POLYNOMIALS", 0, B(20480), 768)
        self.load("POLYNOMIALS", 0, A(6144), 768)
        self.load("SPREAD", 0, A(7168), 384)
        self.load("IDENTITY", 0, A(8192), 4096)
        # softplus: z - 2 relu(z) = -|z|
        self.matvec(A(4096), B(16384), A(4160), 64, 64, act=self.relu)
        self.scale(A(4160), B(24576), 64, 2.0)
        self.scale(A(4160), B(24704), 64, 1.0)
        self.sub(A(4096), B(24576), A(4224), 64)
        self.matvec(A(4224), B(16384), B(24640), 64, 64, act=self.sigmoid)
        self.polynomial(0, 6, 24640, 4288)
        self.add(A(4288), B(24704), A(4288), 64)
        # t = rate * softplus, split into u = min(t, 0.5) and the rest
        self.mul(A(4288), B(20480 + 64 * 10), A(4352), 64)
        self.scale(A(4352), B(24768), 64, 1.0)
        self.matvec(A(4352), B(16384), A(4416), 64, 64, act=self.clamp_half)
        self.scale(A(4416), B(24832), 64, 1.0)
        self.sub(A(4416), B(24768), A(4480), 64)
        self.ue.exp_core(A(4480), A(4544), 64)
        self.scale(A(4544), B(24896), 64, self.exp_minus_half)
        self.sub(A(6144 + 64 * 11), B(24896), B(24960), 64)
        self.polynomial(6, 4, 24832, 4608)
        self.add(A(4608), B(24960), B(25024), 64)
        self.matvec(A(4096), B(16384), B(25088), 64, 64, act=self.sigmoid)
        for h in range(4):
            self.pick(8192, h, 25024)
            row = h // 2 * 4 + h % 2  # order of the lookups in `token`: keys of heads 0 1, queries of 0 1, then 2 3
            self.scale(A(7168), A(16384 + HEAD * row), HEAD)
            self.scale(A(7168), A(16384 + HEAD * (row + 2)), HEAD)
            self.scale(A(7296 + 64 * h), (B if h else A)(25152), 64)
            if h:
                self.add(A(25152), B(25152), A(25152), 64)
            self.pick(8192, 4 + h, 25088)
            self.scale(A(7168), A(17408 + HEAD * h), HEAD)
        self.store(A(16384), "DECAY", 0, 1024)
        self.store(A(17408), "BETA", 0, 512)
        self.store(A(25152), "DECAY_LANES", 0, 64)

    def unit(self, at, epsilon):
        """Four rows of 128 in bank A to root mean square 1, in place."""
        self.load_bias(epsilon)
        for row in range(4):
            self.inverse_root(A(at + row * HEAD), HEAD)
            self.scale(A(at + row * HEAD), A(at + row * HEAD), HEAD)

    def token(self, n):
        """One token; n = its place in the group of 16."""
        self.decays()
        self.memory_matvec_4bit(self.addr["INPUT"], self.w_in, 1536, HIDDEN, self.addr["ROWS"])

        # causal convolution over 4 tokens, silu; sigmoid of the output gate
        self.load("ROWS", 0, A(0), 1536)
        self.load("CONVOLUTION", 0, B(0), 4096)
        self.load("RING", 0, A(2048), 4096)
        self.mul(A(0), B(0), B(8192), 1024)
        for back in (1, 2, 3):
            self.mul(A(2048 + (n - back) % 4 * 1024), B(back * 1024), A(6144), 1024)
            self.add(A(6144), B(8192), B(8192) if back < 3 else A(7168), 1024)
        self.store(A(0), "RING", n % 4 * 1024, 1024)
        self.load("IDENTITY", 0, B(12288), 4096)
        for i in range(16):
            self.matvec(A(7168 + 64 * i), B(12288), A(8192 + 64 * i), 64, 64, act=self.silu)
        for i in range(8):
            self.matvec(A(1024 + 64 * i), B(12288), B(16384 + 64 * i), 64, 64, act=self.sigmoid)

        # unit length of k0 q0 k1 q1; a key is kept once per value head
        self.unit(8192, "EPSILON_KEY")
        self.scale(A(8192), A(8192), 512, HEAD**-0.5)
        for h in range(4):
            self.store(A(8192 + h // 2 * 256), "KEYS", n * 512 + h * HEAD, HEAD)

        # decay: E and the weights of the pending updates
        self.load("E", 0, B(20480), 1024)
        self.load("DECAY", 0, A(10240), 1024)
        self.mul(A(10240), B(20480), B(21504), 1024)
        self.sub(A(10240), B(21504), A(11264), 1024)
        self.add(A(11264), B(20480), B(20480), 1024)
        self.store(B(20480), "E", 0, 1024)
        self.load("W", 0, A(12288), 64)
        self.load("DECAY_LANES", 0, B(22528), 64)
        self.mul(A(12288), B(22528), B(22592), 64)
        self.sub(A(12288), B(22592), A(12352), 64)
        self.load("NEW", n * 64, B(22656), 64)
        self.add(A(12352), B(22656), B(22720), 64)
        self.store(B(22720), "W", 0, 64)

        # look up key and query in S
        for pair in (0, 1):
            self.load("S", pair * 2 * CELL, B(32768), 2 * CELL)
            for i in (0, 1):
                self.matvec(A(8192 + pair * 256 + i * HEAD), B(32768), A(16384 + pair * 512 + i * 256), HEAD, 256)
        self.mul(A(16384), B(20480), B(23552), 1024)
        self.sub(A(16384), B(23552), B(24576), 1024)

        # and in the pending updates: coefficients, then scaled rows
        self.load("KEYS", 0, B(65536), 512 * (n + 1))
        for row in range(4):
            self.matvec(A(8192 + row * HEAD), B(65536), A(17408 + 64 * row), HEAD, 4 * (n + 1))
        for row in range(4):
            self.mul(A(17408 + 64 * row), B(22720), B(25600 + 64 * row), 64)
        self.load("IDENTITY", 0, A(24576), 4096)
        if n:
            self.load("UPDATES", 0, A(32768), 512 * n)

        def add_pending(p, h, query, to=None):
            total = B(24576 + h // 2 * 512 + query * 256 + h % 2 * HEAD)
            self.pick(24576, 4 * p + h, 25600 + 64 * (h // 2 * 2 + query))
            self.scale(A(32768 + p * 512 + h * HEAD), A(20480), HEAD)
            self.add(A(20480), total, to or total, HEAD)

        for p in range(n):
            for h in range(4):
                add_pending(p, h, 0)
        for pair in (0, 1):  # the new update: beta * (value - what the key finds)
            self.sub(A(8704 + pair * 256), B(24576 + pair * 512), A(21504 + pair * 256), 256)
        self.load("BETA", 0, B(26624), 512)
        self.mul(A(21504), B(26624), A(32768 + n * 512), 512)
        self.store(A(32768 + n * 512), "UPDATES", n * 512, 512)
        for p in range(n + 1):
            for h in range(4):
                add_pending(p, h, 1, A(22528 + h * HEAD) if p == n else None)

        # norm and gate; the output matrix follows after the exchange
        self.unit(22528, "EPSILON_OUT")
        self.load("NORM", 0, B(27648), 512)
        self.mul(A(22528), B(27648), A(22528), 512)
        self.mul(A(22528), B(16384), A(22528), 512)
        self.store(A(22528), "GATED", 0, 512)

    def fold(self):
        """S += sum of W * UPDATES x KEYS - S * E with carry, then E = 0 and W = 0."""
        self.load("UPDATES", 0, A(0), 8192)
        self.load("IDENTITY", 0, A(8192), 4096)
        self.load("W", 0, B(0), 64)
        self.load("KEYS", 0, B(16384), 8192)
        self.load("E", 0, B(65536), 1024)
        for i in range(64):
            self.pick(8192, i, 0)
            self.scale(A(i * HEAD), B(8192 + i * HEAD), HEAD)
        for i in range(HEAD):  # transposed: 128 rows, lanes = 16 updates x 4 heads
            row = A(8192 + i % 64 * 64)
            self.matvec(row, B(8192 + i // 64 * 64), A(16384 + 64 * i), 64, 64, HEAD)
            self.matvec(row, B(16384 + i // 64 * 64), B(24576 + 64 * i), 64, 64, HEAD)
        self.load("HEADS", 0, B(32768), 32768)
        for h in range(4):
            e = 65536 + h // 2 * 512 + h % 2 * HEAD
            self.mul(A(16384), B(32768 + h * 8192), A(24576), 8192)
            for i in range(HEAD):
                self.matvec(A(24576 + 64 * i), B(24576), A(40960 + HEAD * i), 64, HEAD)
            self.load("S", h * CELL, A(65536), CELL)
            self.load("CARRY", h * CELL, B(114688), CELL)
            self.scale(A(65536), B(131072), CELL, 1.0)
            # change = updates - S * E + carry; new S = S + change
            self.pick(8192, 0, e)
            self.scale(A(65536), B(81920), CELL)
            self.sub(A(40960), B(81920), A(98304), CELL)
            self.add(A(98304), B(114688), A(98304), CELL)
            self.add(A(98304), B(131072), A(163840), CELL)
            self.store(A(163840), "S", h * CELL, CELL)
            # carry = change - (new S - S), decayed like the rest
            self.sub(A(163840), B(131072), B(147456), CELL)
            self.sub(A(98304), B(147456), A(98304), CELL)
            self.pick(8192, 0, e)
            self.scale(A(98304), B(147456), CELL)
            self.sub(A(98304), B(147456), A(98304), CELL)
            self.store(A(98304), "CARRY", h * CELL, CELL)
        self.load("ZERO", 0, A(0), 1024)
        self.store(A(0), "E", 0, 1024)
        self.store(A(0), "W", 0, 64)
