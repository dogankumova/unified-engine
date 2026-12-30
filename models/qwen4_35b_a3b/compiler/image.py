"""An engine without a card.

Everything the runtime would write to card memory lands in a memory image of the
engine's 2 GB window. The model is cut and all programs are compiled this way on
any computer; the machine with the cards only copies the finished image.
"""

import contextlib
import io
import os
import random
import struct
import sys
import types

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
if os.name == "nt" and "fcntl" not in sys.modules:  # the runtime imports it, an image never locks a board
    stub = types.ModuleType("fcntl")
    stub.LOCK_SH = stub.LOCK_EX = stub.LOCK_NB = stub.LOCK_UN = 0
    stub.flock = stub.ioctl = lambda *args, **kwargs: 0
    sys.modules["fcntl"] = stub

import user_dma_core as U  # noqa: E402

HARDWARE_INFO = 0x84410AAC  # HW_INFO register of the Kintex-7 cards: two engines, 4 GB
FIRMWARE = 0xD0D2434E

# One engine's window: parameters | tensors (the first 1 MB holds the buffers both engines use) | programs
WINDOW = 1 << 31
PARAMS = 64 << 10
TENSORS = 0x74000000
SHARED_SIZE = 1 << 20
PROGRAMS = 0x78000000
IDENTITY_BYTES = 64 * 64 * 2
PIECE = 1 << 20

U.claim_dma_device = lambda *args, **kwargs: None
U.read_hardware_info = lambda: U.decode_hardware_info(HARDWARE_INFO)


class Image:
    """Sparse picture of one window in pieces of 1 MB; untouched memory reads as zero."""

    def __init__(self, engine):
        self.base, self.pieces = engine * WINDOW, {}

    def write(self, address, data):
        at, done = address - self.base, 0
        if not 0 <= at <= at + len(data) <= WINDOW:
            raise ValueError("address %#x is outside the engine's window" % address)
        while done < len(data):
            piece, offset = divmod(at + done, PIECE)
            n = min(len(data) - done, PIECE - offset)
            self.pieces.setdefault(piece, bytearray(PIECE))[offset : offset + n] = data[done : done + n]
            done += n

    def read(self, address, size):
        at, out = address - self.base, bytearray()
        while len(out) < size:
            piece, offset = divmod(at + len(out), PIECE)
            n = min(size - len(out), PIECE - offset)
            out += self.pieces.get(piece, bytes(PIECE))[offset : offset + n]
        return out


class ImageEngine(U.UnifiedEngine):
    """The repository's engine class with card memory replaced by an Image."""

    def __init__(self, image, **kwargs):
        self.image = image
        super().__init__(device="cpu", **kwargs)

    def dma_write(self, device, address, buffer, size):
        self.image.write(int(address), bytes(U.dma_payload(buffer, size)))
        return size

    def dma_read(self, device, address, buffer, size):
        data = torch.frombuffer(self.image.read(int(address), size), dtype=torch.uint8)
        buffer.reshape(-1).view(torch.uint8)[:size] = data
        return size

    def user_write_reg32(self, address, value):
        pass

    def user_read_reg32(self, address):
        return HARDWARE_INFO if address == U.UE_HW_INFO_ADDR else 0

    def get_hardware_version(self):
        return FIRMWARE


def quiet():
    """The runtime reports every capture; an image has thousands."""
    return contextlib.redirect_stdout(io.StringIO())


class Shard:
    """Engine 0 or 1 of a card: memory allocation, uploads and placing programs."""

    def __init__(self, engine):
        self.image = Image(engine)
        base = engine * WINDOW
        with quiet():
            U.set_dma_device("xdma0")
            U.configure_clock_from_hardware()
            self.ue = ImageEngine(
                self.image,
                BASE_ADDR=U.UE_0_BASE_ADDR + engine * 0x10000,
                params_dram_base=base + PARAMS,
                tensor_dram_base=base + TENSORS + SHARED_SIZE,
                program_dram_base=base + PROGRAMS,
            )
            self.ue.init_unified_engine(run_dram_self_test=False)
        self.upload(torch.eye(64))
        self._add_set = {}

    def used(self):
        """Bytes in use: parameters, tensors, programs."""
        ue, base = self.ue, self.image.base
        return (
            ue._next_params_dram_addr - base,
            ue._tensor_dram_addr - base - TENSORS,
            ue._next_program_dram_addr - base - PROGRAMS,
        )

    def upload(self, tensor):
        """Parameters in BF16 -> address."""
        tensor = tensor.detach().to(torch.bfloat16).contiguous()
        return self.upload_raw(tensor)

    def upload_raw(self, tensor):
        size = tensor.numel() * tensor.element_size()
        address = self.ue.allocate_params_dram(size)
        self.ue.dma_write(U.DMA_DEVICE_H2C, address, tensor, size)
        return address

    def upload_matrix(self, pair):
        """Quantized matrix (scales, codes) -> their two addresses."""
        return tuple(self.upload_raw(part) for part in pair)

    def buffer(self, count):
        """Room for `count` BF16 values, zero at the start -> address."""
        return self.ue.allocate_tensor_dram(count * 2)

    def place(self, emit):
        """Compile the instructions `emit` generates, write them to program memory -> start address."""
        ue = self.ue
        with quiet():
            ue.clear_capture_buffer()
            ue.start_capture()
            address = (ue.get_program_dram_addr() + 63) & ~63
            emit()
            ue.generate_instruction_halt()
            ue.stop_capture()
            ue.write_captured_instructions_to_dram(address)
            ue.allocate_program_dram(
                address - ue.get_program_dram_addr() + ue.get_capture_instruction_size_bytes() + 64
            )
            ue.clear_capture_buffer()
        return address

    def add_set(self, register, value):
        """The 32 instruction bytes of 'register = value'. The host writes them into a program before it starts it."""
        if register not in self._add_set:
            self._learn_add_set(register)
        words, bits = self._add_set[register]
        words = list(words)
        for bit, (word, position) in enumerate(bits):
            if value >> bit & 1:
                words[word] |= 1 << position
        return struct.pack("<8I", *words)

    def _learn_add_set(self, register):
        """Find the place of each of the 32 value bits by comparing the runtime's own encodings."""

        def words(value):
            ue = self.ue
            with quiet():
                ue.clear_capture_buffer()
                ue.start_capture()
                ue.generate_instruction_add_set(register, value)
                ue.stop_capture()
            result = [word & 0xFFFFFFFF for word in ue.capture_buffer[0].words]
            ue.clear_capture_buffer()
            return result

        zero, bits = words(0), []
        for bit in range(32):
            changed = [(i, a ^ b) for i, (a, b) in enumerate(zip(words(1 << bit), zero, strict=True)) if a != b]
            if len(changed) != 1 or changed[0][1].bit_count() != 1:
                raise RuntimeError("value bit %d of ADD_SET is not a single instruction bit" % bit)
            bits.append((changed[0][0], changed[0][1].bit_length() - 1))
        self._add_set[register] = zero, bits
        for value in [random.getrandbits(32) for _ in range(4)] + [0xFFFFFFFF]:
            if self.add_set(register, value) != struct.pack("<8I", *words(value)):
                raise RuntimeError("ADD_SET encoding of register %d is not reproduced" % register)
