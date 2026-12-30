"""Short names for the operations the model is written in.

A(n) and B(n) are the on-chip addresses of value number n in the two activation
banks; the first operand of an operation lives in bank A, the second in bank B.
"""

import math

import torch
from image import U

BF = 2  # bytes of a BF16 value
HIDDEN = 2048
STREAMS = 4
SLICE = 256  # columns of every stream one engine holds


def A(n):
    return n * BF


def B(n):
    return U.URAM_B_BASE + n * BF


def word(address):
    """Registers and descriptors hold addresses in units of 8 bytes."""
    return address >> 3


def one_hot(*lanes, value=1.0):
    row = torch.zeros(64)
    row[list(lanes)] = value
    return row


class Ops:
    def __init__(self, shard):
        self.shard, self.ue, self.addr = shard, shard.ue, {}
        formats = self.ue._resolve_tensor_formats(None)

        def activation(kind, high=float("inf")):  # gelu, silu, sigmoid, clamp, log
            return self.ue._matmul_activation(*[i == kind for i in range(5)], 0.0, high, formats=formats)

        self.silu, self.sigmoid = activation(1), activation(2)
        self.relu, self.clamp_half = activation(3), activation(3, 0.5)
        self.identity = activation(None)

    # card memory
    def buffer(self, name, count):
        self.addr[name] = self.shard.buffer(count)

    def upload(self, name, tensor):
        self.addr[name] = self.shard.upload(tensor)

    def load(self, name, offset, to, n):
        self.ue.accelerator_memory_to_sram(self.addr[name] + offset * BF, to, n)

    def store(self, source, name, offset, n):
        self.ue.sram_to_accelerator_memory(source, self.addr[name] + offset * BF, n)

    def load_bias(self, name, row=0):
        self.ue.accelerator_memory_to_bias_sram(self.addr[name] + row * 64 * BF, 64)

    # element by element
    def add(self, a, b, to, n):
        self.ue.eltwise_add_core(a, b, to, n)

    def sub(self, a, b, to, n):
        self.ue.eltwise_sub_core(a, b, to, n)

    def mul(self, a, b, to, n):
        self.ue.eltwise_mul_core(a, b, to, n)

    def scale(self, source, to, n, value=None):
        """Times the scalar register, or times a constant."""
        mode = U.BROADCAST_MODE.LALU_RESULT if value is None else U.BROADCAST_MODE.SCALAR_IN_REG
        self.ue.start_queue_broadcast(U.UE_MODE.MUL_BROADCAST, mode, source, to, n, scalar=value)

    # scalar register
    def pick(self, identity, lane, row):
        """Scalar register = value `lane` of row `row` in bank B; `identity` = place of an identity matrix in bank A."""
        self.ue.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=0, stride_z=1,
            lalu_a=0xFF80, lalu_b=0x7F80, lalu_mode=U.LALU_MODE.CLAMP.value, scalar=0,  # clamp(-inf, inf)
            uram_section=U.URAM_SECTION.URAM_A.value, uram_dst_addr=0, uram_wb_addr=0,
            uram_write_src=U.URAM_WRITE_SRC.URAM_WB_DISABLE.value, mode=U.UE_MODE.BF16_DOT_PRODUCT, data_type=0,
            uram_a_start_addr=identity // 64 + lane, uram_b_start_addr=row // 64, uram_length=1,
            dma_start_addr=0, dma_length=64, output_size=1,
        )  # fmt: skip

    def inverse_root(self, vector, n):
        """Scalar register = sqrt(n) / sqrt(bias value 0 + square sum of n values)."""
        _, row = self.ue.sram_address_to_uram_address(vector)
        self.ue.ue_arithmetic_op(
            broadcast_mode=0, max_clear_en=0, stride_z=1,
            lalu_a=0, lalu_b=0, lalu_mode=U.LALU_MODE.MODE_RSQRT.value, scalar=self.ue.float_to_bf19(math.sqrt(n)),
            uram_section=U.URAM_SECTION.URAM_A.value, uram_dst_addr=0, uram_wb_addr=0,
            uram_write_src=U.URAM_WRITE_SRC.URAM_WB_DISABLE.value, mode=U.UE_MODE.RMS, data_type=0,
            uram_a_start_addr=row, uram_b_start_addr=0, uram_length=n // 64,
            dma_start_addr=0, dma_length=0, output_size=0, bias_adder_en=1,
        )  # fmt: skip

    # matrix times vector
    def matvec(self, vector, matrix, to, k, n, stride=64, act=None):
        """BF16 matrix [n, k] in bank B, rows `stride` values apart."""
        self.ue.start_queue_for_bf16_matvec_operation(
            0, 0, vector, matrix, to, K=k, N=n, stride_z=stride, **self._activation(act)
        )

    def matvec_4bit(self, vector, pair, part, to, k, n, act=None):
        """Part `part` of a 4-bit matrix, [n, k] each, streamed from card memory."""
        self.ue.accelerator_memory_to_scale_sram(pair[0] + part * (k * n // 32), k * n // 64)
        self.ue.start_queue_for_dot_product_operation(
            0, 0, vector, to, k, n, pair[1] + part * (k * n // 2), data_type=U.TYPE.IF4, **self._activation(act)
        )

    def matvec_8bit(self, vector, pair, part, to, k, n):
        self.ue.accelerator_memory_to_scale_sram(pair[0] + part * (k * n // 32), k * n // 64)
        self.ue.start_queue_for_dot_product_operation(
            0, 0, vector, to, k, n, pair[1] + part * (k * n), data_type=U.TYPE.IF8
        )

    def memory_matvec_4bit(self, source, pair, n, k, to):
        """The same from card memory to card memory, any size."""
        self.ue.quantized_matmat_core(
            M=1, K=k, N=n, A_DRAM_ADDR=source, B_DRAM_ADDR=pair[1], OUTPUT_DRAM_ADDR=to,
            SCALE_DRAM_ADDR=pair[0], C_DRAM_ADDR=None, bias_mode="broadcast_N", data_type=U.TYPE.IF4,
        )  # fmt: skip

    @staticmethod
    def _activation(act):
        return {} if act is None else {"lalu_mode": act[0], "lalu_a": act[1], "lalu_b": act[2]}
