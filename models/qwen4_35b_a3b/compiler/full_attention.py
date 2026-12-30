"""Full attention with a cache, one engine's share: 2 of the 16 query heads and their key/value head.

Part 1 (one program per 64 tokens of context) computes the rows of the new token,
the scores of all cached keys and the values of the finished groups of 16 tokens.
Part 2 (one program per place in the group) adds the values of the newest tokens
row by row, so the transposed copy of the value cache is only updated once every
16 tokens (`columns`). All addresses that depend on the position come from seven
registers, set once per token by the program `pos`.
"""

import torch
from image import U
from ops import BF, HIDDEN, A, B, one_hot, word
from streams import Streams

CONTEXT = 2048
WIDTH = 256  # values of a head
GROUP = 16

# Registers, in units of 8 bytes: cache row, first row of the group, row of the rotation table, group inside its
# 64 tokens, row of the causal mask, the group's columns in the transposed cache, the group's identity rows
R_ROW, R_GROUP, R_ROTATION, R_FINISHED, R_MASK, R_COLUMN, R_IDENTITY = REGISTERS = range(40, 47)


def position_values(pos):
    group = pos // GROUP * GROUP
    return (
        pos * WIDTH * BF, group * WIDTH * BF, pos * 128 * BF, group % 64 // GROUP * 64 * BF,
        pos % 64 * 64 * BF, group * BF, group % 64 * 64 * BF,
    )  # fmt: skip


def position_bytes(shard, pos):
    """What the host writes into the program `pos` before it starts token number `pos`."""
    return b"".join(shard.add_set(r, word(v)) for r, v in zip(REGISTERS, position_values(pos), strict=True))


class FullAttention(Streams):
    def setup(self, own):
        w = own["attention"]
        for name, count in (("ROWS", 1536), ("K", CONTEXT * WIDTH), ("V", CONTEXT * WIDTH), ("VT", WIDTH * CONTEXT)):
            self.buffer(name, count)
        self.w_in, self.w_out = (self.shard.upload_matrix(w[name]) for name in ("in", "out"))
        turn, i = torch.zeros(64, 64), torch.arange(32)
        turn[i, i + 32], turn[i + 32, i] = -1, 1
        self.upload("TURN", turn)
        self.upload("GAMMA", torch.cat((w["q_norm"].float() / 16, w["q_norm"].float() / 16, w["k_norm"].float())))
        self.upload("EPSILON_ROW", one_hot(0, value=WIDTH * 1e-6))
        self.upload("ROTATION", w["rotation"])
        self.upload("MASK", torch.triu(torch.full((64, 64), -1e30), 1))
        self.upload("FINISHED", torch.stack([(torch.arange(64) < GROUP * g).float() for g in range(4)]))

    def compile_attention(self):
        place, p = self.shard.place, self.programs
        p["pos"] = place(self.set_registers)
        p["att1"] = [place(lambda n=n: self.part1(n)) for n in range(64, CONTEXT + 1, 64)]
        p["att2"] = [place(lambda n=n: self.part2(n)) for n in range(GROUP)]
        p["group"] = place(self.columns)

    def set_registers(self):
        for register in REGISTERS:
            self.ue.generate_instruction_add_set(register, 0)

    # card memory at the address of a buffer + a position register
    def address(self, name, register):
        target = self.ue.alloc_isa_reg()
        self.ue.generate_instruction_add_imm(register, word(self.addr[name]), target)
        return target

    def load_at(self, name, register, to, n):
        self.ue.accelerator_memory_to_sram(0, to, n, general_reg_src=self.address(name, register))
        self.ue.release_isa_reg()

    def store_at(self, source, name, register, n):
        self.ue.sram_to_accelerator_memory(source, 0, n, general_reg_src=self.address(name, register))
        self.ue.release_isa_reg()

    def load_bias_at(self, name, register):
        ue, address = self.ue, self.address(name, register)
        pointer = ue.alloc_inst_ptr()
        ue.generate_instruction_pbi_init(dma_length=128, inst_pointer_idx=pointer)
        ue.generate_instruction_pbi_inc(
            general_reg_src=address, pbi_field_select=U.PBI_FIELD.DRAM_ADDR, inst_pointer_idx=pointer
        )
        ue.ue_memcpy_from_dram(0, 0, U.MEMCPY_TYPE.BIAS_BRAM.value, 0, 0, inst_pointer_idx=pointer)
        ue.release_inst_ptr(pointer)
        ue.release_isa_reg()

    # Bank A: rows q0 q1 k gate0 gate1 v at 0, rotated half rows 2048, scores then weights 4096 and 6144,
    # newest V rows 16384, output 34816, identity rows 40960. Bank B: small things below 32768, cache tiles above.
    def part1(self, length):
        self.memory_matvec_4bit(self.shared["m1"], self.w_in, 1536, HIDDEN, self.addr["ROWS"])
        self.load("ROWS", 0, A(0), 1536)
        self.load_bias("EPSILON_ROW")
        for row in range(3):
            self.inverse_root(A(row * WIDTH), WIDTH)
            self.scale(A(row * WIDTH), A(row * WIDTH), WIDTH)
        self.load("GAMMA", 0, B(0), 3 * WIDTH)
        self.mul(A(0), B(0), A(0), 3 * WIDTH)
        self.load_at("ROTATION", R_ROTATION, B(1024), 128)
        self.load("TURN", 0, B(2048), 4096)
        for row in range(3):  # the first 64 values rotate: x * cos + turned(x) * sin
            x = A(row * WIDTH)
            self.matvec(x, B(2048), A(2048), 64, 64)
            self.mul(A(2048), B(1088), B(1152), 64)
            self.mul(x, B(1024), x, 64)
            self.add(x, B(1152), x, 64)
        self.store_at(A(2 * WIDTH), "K", R_ROW, WIDTH)
        self.store_at(A(5 * WIDTH), "V", R_ROW, WIDTH)

        tail = length - 64
        tiles = [(at, min(512, tail - at)) for at in range(0, tail, 512)] + [(tail, 64)]
        clear = 1
        for at, n in tiles:
            self.load("K", at * WIDTH, B(32768), n * WIDTH)
            if at == tail:
                self.load_bias_at("MASK", R_MASK)
            for h in (0, 1):
                self.ue.start_queue_for_bf16_matvec_operation(
                    clear, h, A(h * WIDTH), B(32768), A(4096 + h * CONTEXT + at),
                    K=WIDTH, N=n, bias_enable=at == tail, stride_z=64,
                )  # fmt: skip
                clear = 0
        self.load_at("FINISHED", R_FINISHED, B(1216), 64)
        for h in (0, 1):  # weights of the last 64 tokens are kept for part 2; here only finished groups count
            p = 4096 + h * CONTEXT
            self.ue.start_queue_for_bf16_softmax_operation(h, A(p), A(p), length)
            self.scale(A(p + tail), B(20480 + 64 * h), 64, 1.0)
            self.mul(A(p + tail), B(1216), A(p + tail), 64)
        for row in range(0, WIDTH, 64):
            stride = {} if length == CONTEXT else {
                "stride_bytes_per_chunk": length * BF, "stride_jump_bytes": CONTEXT * BF}  # fmt: skip
            source = self.addr["VT"] + row * CONTEXT * BF
            self.ue.accelerator_memory_to_sram(source, B(32768), 64 * length, **stride)
            for h in (0, 1):
                self.matvec(A(4096 + h * CONTEXT), B(32768), B(21504 + h * WIDTH + row), length, 64)

    def part2(self, n):
        self.load_at("IDENTITY", R_IDENTITY, A(40960), 1024)
        self.load_at("V", R_GROUP, A(16384), (n + 1) * WIDTH)
        self.load("IDENTITY", 0, B(14336), 4096)
        for t in range(n + 1):
            for h in (0, 1):
                self.pick(40960, t, 20480 + 64 * h)
                self.scale(A(16384 + t * WIDTH), A(32768), WIDTH)
                total = B(21504 + h * WIDTH)
                self.add(A(32768), total, A(34816 + h * WIDTH) if t == n else total, WIDTH)
        for i in range(8):
            self.matvec(A(768 + 64 * i), B(14336), B(24576 + 64 * i), 64, 64, act=self.sigmoid)
        self.mul(A(34816), B(24576), A(34816), 512)
        self.ue.sram_to_accelerator_memory(A(34816), self.shared["og"] + 512 * BF * self.part, 512)

    def columns(self):
        """The 16 finished rows of V -> 16 columns of the transposed copy VT."""
        self.load("IDENTITY", 0, A(0), 4096)
        self.load_at("V", R_GROUP, B(0), GROUP * WIDTH)
        target = self.address("VT", R_COLUMN)
        for i in range(WIDTH):
            self.matvec(A(i % 64 * 64), B(i // 64 * 64), A(8192 + 64 * i), 64, GROUP, stride=WIDTH)
            self.ue.sram_to_accelerator_memory(A(8192 + 64 * i), 0, GROUP, general_reg_src=target)
            self.ue.generate_instruction_add_imm(target, word(CONTEXT * BF))
        self.ue.release_isa_reg()
