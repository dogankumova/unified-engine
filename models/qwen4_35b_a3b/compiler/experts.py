"""Router, shared expert and the chosen experts, one engine's share.

An expert has 512 neurons = 8 blocks of 64, spread over 8 of the 10 engines. A
block is one piece of card memory [gate+up scales | gate+up codes | down scales |
down codes], so the host names a job with a single address, written into a register.
"""

import torch
from image import U
from ops import BF, HIDDEN, A, B, Ops, word

JOB_REGISTERS = (51, 52, 53, 54, 55, 56, 63, 49)  # weight address of each job, written by the host
MAX_JOBS = 8
SCALES1, CODES1, SCALES2, CODES2 = 8192, 131072, 4096, 65536  # bytes of the four pieces of a block
BLOCK_BYTES = SCALES1 + CODES1 + SCALES2 + CODES2

# On-chip places. Bank A: input | gate, up of 8 jobs | identity | hidden | sum.
# Bank B: silu(gate) | weights | identity | scratch
INPUT, GATE_UP, IDENTITY_A, NEURONS, TOTAL = 0, 2048, 4096, 8192, 10240
GATE, WEIGHTS, IDENTITY_B, SCRATCH = 0, 1024, 2048, 8192


class Experts(Ops):
    def __init__(self, shard, place, shared, own):
        super().__init__(shard)
        # INPUT, LOGITS, SUM and ROUTED only reserve room; their real places follow below (frozen layout, docs/BUILD.md)
        for name, count in (("INPUT", HIDDEN), ("LOGITS", 64), ("WEIGHTS", 64), ("SHARED", HIDDEN),
                            ("SUM", HIDDEN), ("ROUTED", 32)):  # fmt: skip
            self.buffer(name, count)
        self.upload("IDENTITY", torch.eye(64))
        self.upload("SHARED_GATE", own["shared_gate"].reshape(-1))
        self.upload("ROUTER", own["router"])
        blocks = shard.upload_raw(own["blocks"].contiguous())
        self.block = {expert: blocks + i * BLOCK_BYTES for i, expert in enumerate(own["experts"])}
        self.addr["SHARED_BLOCK"] = shard.upload_raw(own["shared_block"])
        self.addr.update(
            INPUT=shared["m2"], ROUTED=shared["rout"] + 32 * BF * place, SUM=shared["exp"] + HIDDEN * BF * place
        )
        self.compile()

    def compile(self):
        ue, self.jobs = self.ue, []
        for n in range(MAX_JOBS + 1):
            # The logits lie right in front of the program: the host needs one write per engine.
            logits = (ue.get_program_dram_addr() + 63) & ~63
            ue.allocate_program_dram(logits + 64 * BF - ue.get_program_dram_addr())
            self.addr["LOGITS"] = logits
            self.jobs.append(self.shard.place(lambda n=n: self.program(n)))
            if self.jobs[n] != logits + 64 * BF:
                raise RuntimeError("program does not follow its logits")
        self.shared = self.shard.place(self.shared_expert)
        self.router = self.shard.place(self.route)

    def pointers(self):
        ue = self.ue
        self.p = [ue.alloc_inst_ptr() for _ in range(4)]
        scales1, codes1, scales2, codes2 = self.p
        ue.generate_instruction_pbi_init(dma_length=SCALES1, inst_pointer_idx=scales1)
        ue.generate_instruction_pbi_init(
            dma_length=CODES1, output_size=128, uram_length=HIDDEN // 64, uram_a_start_addr=INPUT // 64,
            inst_pointer_idx=codes1,
        )  # fmt: skip
        ue.generate_instruction_pbi_init(dma_length=SCALES2, inst_pointer_idx=scales2)
        ue.generate_instruction_pbi_init(dma_length=CODES2, output_size=HIDDEN, uram_length=1, inst_pointer_idx=codes2)

    def matvec_block(self, scales, codes, register, scale_offset, code_offset, vector, to):
        """4-bit matrix of the block whose address is in `register` times a vector on the chip."""
        ue, field = self.ue, U.PBI_FIELD
        temp = ue.alloc_isa_reg()

        def set_field(pointer, name):
            ue.generate_instruction_pbi_inc(general_reg_src=temp, pbi_field_select=name, inst_pointer_idx=pointer)

        ue.generate_instruction_add_imm(register, word(scale_offset), temp)
        set_field(scales, field.DRAM_ADDR)
        ue.ue_memcpy_from_dram(0, 0, U.MEMCPY_TYPE.BRAM.value, 0, 0, inst_pointer_idx=scales)
        ue.generate_instruction_add_imm(register, word(code_offset), temp)
        set_field(codes, field.DRAM_ADDR)
        ue.generate_instruction_add_set(temp, vector // 64)
        set_field(codes, field.URAM_START_ADDR_Y)
        bank, row = ue.sram_address_to_uram_address(to)
        ue.generate_instruction_add_set(temp, row)
        set_field(codes, field.URAM_WRITEB_ADDR)
        ue.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=1, stride_z=1, lalu_a=0, lalu_b=0, lalu_mode=self.identity[0].value,
            scalar=0, uram_section=bank.value, uram_dst_addr=0, uram_wb_addr=0,
            uram_write_src=U.URAM_WRITE_SRC.URAM_WRITE_BACK.value,
            mode=U.UE_MODE.DOT_PRODUCT, data_type=U.TYPE.IF4.value, uram_a_start_addr=0, uram_b_start_addr=0,
            uram_length=0, dma_start_addr=0, dma_length=0, output_size=0, inst_pointer_idx=codes,
        )  # fmt: skip
        ue.release_isa_reg()

    def run_blocks(self, registers, weighted, fresh):
        """All jobs of a program. weighted: job i counts with lane i of WEIGHTS. fresh: the sum starts here."""
        self.pointers()
        scales1, codes1, scales2, codes2 = self.p
        for i, r in enumerate(registers):
            self.matvec_block(scales1, codes1, r, 0, SCALES1, INPUT, A(GATE_UP + 128 * i))
        for i in range(len(registers)):
            gate, up, neurons = A(GATE_UP + 128 * i), A(GATE_UP + 128 * i + 64), A(NEURONS + 64 * i)
            self.matvec(gate, B(IDENTITY_B), B(GATE + 64 * i), 64, 64, act=self.silu)
            self.mul(up, B(GATE + 64 * i), neurons, 64)
            if weighted:
                self.pick(IDENTITY_A, i, WEIGHTS)
                self.scale(neurons, neurons, 64)
        for i, r in enumerate(registers):
            start = fresh and i == 0
            to = A(TOTAL) if start else B(SCRATCH)
            self.matvec_block(scales2, codes2, r, SCALES1 + CODES1, SCALES1 + CODES1 + SCALES2, NEURONS + 64 * i, to)
            if not start:
                self.add(A(TOTAL), B(SCRATCH), A(TOTAL), HIDDEN)
        for pointer in reversed(self.p):
            self.ue.release_inst_ptr(pointer)

    def program(self, n):
        """Softmax over the 8 chosen logits, this engine's n jobs, plus its part of the shared expert."""
        if n == 0:
            self.load("SHARED", 0, A(0), HIDDEN)
            self.store(A(0), "SUM", 0, HIDDEN)
            return
        for register in JOB_REGISTERS[:n]:
            self.ue.generate_instruction_add_set(register, 0)  # overwritten by the host
        self.ue.matmat_mul_core(
            M=1, K=64, N=64, A_DRAM_ADDR=self.addr["LOGITS"], B_DRAM_ADDR=self.addr["IDENTITY"],
            OUTPUT_DRAM_ADDR=self.addr["WEIGHTS"], softmax_enable=True, softmax_epsilon=0,
        )  # fmt: skip
        self.load("INPUT", 0, A(INPUT), HIDDEN)
        self.load("IDENTITY", 0, A(IDENTITY_A), 4096)
        self.load("IDENTITY", 0, B(IDENTITY_B), 4096)
        self.load("WEIGHTS", 0, B(WEIGHTS), 64)
        self.load("SHARED", 0, A(TOTAL), HIDDEN)
        self.run_blocks(JOB_REGISTERS[:n], True, False)
        self.store(A(TOTAL), "SUM", 0, HIDDEN)

    def shared_expert(self):
        self.ue.generate_instruction_add_set(JOB_REGISTERS[0], word(self.addr["SHARED_BLOCK"]))
        self.load("INPUT", 0, A(INPUT), HIDDEN)
        self.load("IDENTITY", 0, A(IDENTITY_A), 4096)
        self.load("IDENTITY", 0, B(IDENTITY_B), 4096)
        self.run_blocks(JOB_REGISTERS[:1], False, True)
        self.load("SHARED_GATE", 0, B(SCRATCH), HIDDEN)
        self.matvec(A(INPUT), B(SCRATCH), B(WEIGHTS), HIDDEN, 1, act=self.sigmoid)
        self.pick(IDENTITY_A, 0, WEIGHTS)
        self.scale(A(TOTAL), A(TOTAL), HIDDEN)
        self.store(A(TOTAL), "SHARED", 0, HIDDEN)

    def route(self):
        """32 of the 256 router logits."""
        self.ue.matmat_mul_core(
            M=1, K=HIDDEN, N=32, A_DRAM_ADDR=self.addr["INPUT"], B_DRAM_ADDR=self.addr["ROUTER"],
            OUTPUT_DRAM_ADDR=self.addr["ROUTED"], is_B_quantized=False,
        )  # fmt: skip
