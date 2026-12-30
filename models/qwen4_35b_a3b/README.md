# Qwen4-35B-A3B on five Kintex-7 cards

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), a mixture-of-experts language model, on five Apex cards with
two engines and 4 GB each. All matrix products, attention, routing scores, experts and output scores are computed on the
FPGAs. The host starts programs, moves data between the cards, reads two lookup tables and picks the largest values.

This is a text-only port with a context of 2,048 tokens.

| | |
|---|---:|
| Generation, 256-token answers | **20.9 tokens/s** |
| Prompt processing, one token at a time | 23.2 tokens/s |
| Same next word as the original BF16 model | 87.2 % |
| Power of the five cards while generating | 112.7 W |
| Energy of the five cards per token | 5.40 J |
| Model data on the cards | 18.5 GB, 4 bit |
| N-gram table on the host's SSD | 41 GB, 4 KB read per token |

Measured on 30 December 2026 with firmware `d0d2434e` at 266.67 MHz. Method, all results and a comparison with
Gemma 4 26B-A4B on the same machine: [docs/BENCHMARK.md](docs/BENCHMARK.md).

![Tokens per second by length of the context](docs/figures/speed_by_context.svg)

## Requirements

**Computer with the cards**

- Linux, the XDMA driver ([installation](../../README.md#installation)), five dual-engine Kintex-7 cards with 4 GB
- Firmware `d0d2434e` on every card ([update](../../README.md#7-updating-hw-bin-file))
- gcc, Python 3.10 or newer, `numpy`, `tokenizers`
- Six host cores: one thread per card on cores 1 to 5, everything else on core 0. `--cores 1` serves all cards from one core
- 61 GB on an SSD: images, n-gram table, embedding

**Computer that builds the images** (can be the same one; no card is needed, Linux or Windows)

- The Python environment of this repository ([requirements.txt](../../requirements.txt))
- A GPU with 16 GB for the conversion to 4 bit; 150 GB of disk space

## Quick start

```bash
cd models/qwen4_35b_a3b
export QWEN4_DATA=/data/qwen4            # weights, converted model, images
export QWEN4_NGRAM=/data/qwen4/ngram     # the n-gram table

# build: once, on any computer
python convert/download.py weights       # 70 GB
python convert/download.py ngram         # 41 GB
python convert/texts.py                  # texts for calibration and evaluation
python convert/convert.py                # 4-bit matrices, 20 GB
python convert/evaluate.py               # optional: compare with the original model
python compiler/build.py                 # one image per engine, 18.6 GB

# run: on the computer with the cards
python qwen4_35b_a3b_run.py load         # copy the images, read every byte back
python qwen4_35b_a3b_run.py say "Why is the sky blue?"
python qwen4_35b_a3b_run.py chat
python qwen4_35b_a3b_run.py test         # next words against the original model
```

The images stay in card memory until power-off or the next `load`. Every step is explained in
[docs/BUILD.md](docs/BUILD.md), including which files the run computer needs.

The host program opens the cards directly and does not take the board locks itself. On a shared machine, run it under
the repository's lock so that no other program can use a card at the same time:

```bash
python ../../pcie_lock.py all -- python qwen4_35b_a3b_run.py chat
```

## Files

| Path | Purpose |
|---|---|
| `qwen4_35b_a3b_run.py` | Command line: load, say, chat, test |
| `qwen4_35b_a3b_config.json` | Model dimensions, hardware, constants of the n-gram hash |
| `convert/` | Download, calibration, conversion to 4 bit, evaluation against the original |
| `compiler/` | Cuts the model for ten engines and compiles all programs into memory images |
| `host/model.c`, `host/cards.py` | Runs the images: program starts, transfers, table look-ups |
| `benchmark/` | Benchmark, analysis and the measured data |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | How the model is spread over the cards and computed |
| [`docs/BUILD.md`](docs/BUILD.md) | Build steps, memory layout, checks |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | Method and results |

## Limits

- Context of 2,048 tokens. The original model's sparse-attention index keeps every token up to this length, so it is left
  out; a longer context would need it, and larger caches.
- One conversation at a time, greedy choice of the next word.
- Prompts are processed one token at a time.
- Text only. The vision part and the multi-token prediction head of the original model are not converted.
- The number of cards is fixed at five.
