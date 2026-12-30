# Building the images

The build turns the original weights into one memory image per engine. It needs no card: the compiler runs the
repository's runtime against a memory image instead of a device. The computer with the cards only copies the result.

```
Hugging Face --download.py--> weights/ --convert.py--> converted/ --build.py--> engines/ --load--> cards
                                             ^
                          texts.py --> texts.json
```

## 1. Requirements

| | |
|---|---|
| Runtime | this repository, `user_dma_core.py` for firmware `d0d2434e` |
| Python | the environment of [requirements.txt](../../../requirements.txt); also run on Windows with Python and PyTorch |
| Conversion and evaluation | GPU with 16 GB through PyTorch `cuda` or `xpu`; `DEVICE=cpu` works and is slow |
| Compiler | CPU only |

| Folder or file | Size | Needed for |
|---|---:|---|
| `QWEN4_DATA/weights/` | 70 GB | building; the run needs only the embedding (1 GB) |
| `QWEN4_DATA/tokenizer.json` | 13 MB | choosing texts, running |
| `QWEN4_DATA/converted/` | 20 GB | building |
| `QWEN4_DATA/engines/` | 18.6 GB | running |
| `QWEN4_NGRAM/` | 41 GB | conversion, evaluation, running |

Without `QWEN4_DATA` the files go to `qwen4_35b_a3b_bin/` in the model folder, and the n-gram table to `ngram/` inside it.

## 2. Steps

### 2.1 Download

```bash
python convert/download.py --list      # what is taken and what is skipped
python convert/download.py weights
python convert/download.py ngram
```

Each tensor becomes one raw BF16 file. Finished tensors are not fetched again, so an interrupted download continues.
`HF_TOKEN` and `HF_ENDPOINT` are respected.

### 2.2 Texts

```bash
python convert/texts.py
```

Chooses 32 calibration texts of 1,024 tokens and, from other documents, 8 evaluation texts of 768 tokens. Both sets
consist in equal parts of Turkish and English Wikipedia, Python source code and conversations. The sources are public and
change over time, so a new selection gives an equivalent model but not identical bytes. Keep `texts.json` to repeat a
conversion.

### 2.3 Conversion to 4 bit

```bash
python convert/convert.py              # --layers N stops after N layers
```

Runs the calibration texts through the original model layer by layer and converts each layer for the inputs seen there
([method](ARCHITECTURE.md#2-number-formats)). Every packed matrix is unpacked and compared before it is written. A second
run continues after the last finished layer.

### 2.4 Evaluation (optional)

```bash
python convert/evaluate.py                    # converted model against the original
python convert/evaluate.py --variant bf16     # original weights, values between the blocks rounded to BF16
```

Writes `evaluation.json` and `evaluation.npz`. The second file is needed by `qwen4_35b_a3b_run.py test`.

### 2.5 Compiler

```bash
python compiler/build.py               # all ten engines
python compiler/build.py 0 3 --out DIR # some engines, another folder
python compiler/build.py 0 --layers 4  # quick check of the compiler
```

About 1.5 minutes per engine on a desktop CPU with three engines built at the same time.

| File | Content |
|---|---|
| `eN.par` | parameters, 1.75 to 1.89 GB |
| `eN.prg` | compiled programs, 10.6 MB (1.5 MB for engines 8 and 9) |
| `eN.json` | addresses of programs and buffers |
| `eN.npz` | instruction bytes the host writes at run time: expert jobs and positions |

### 2.6 Loading

Copy to the computer with the cards: `engines/`, `tokenizer.json`, the n-gram table, for `test` also `evaluation.npz`,
and from `weights/` only `model.language_model.embed_tokens.weight.bin`. Then

```bash
python qwen4_35b_a3b_run.py load --cards 0,1,2,3,4
```

resets the engines, writes the images and reads every byte back. `--cards` gives the XDMA numbers in the order of the
model; the last one holds no slice of the streams. The host program `model.c` is compiled with gcc at every start.

## 3. Memory layout of an engine

Both engines of a card have a window of 2 GB; the second one starts at 0x80000000. Offsets inside the window:

| Offset | Content |
|---|---|
| `0x00000000` | reserved, 64 KB |
| `0x00010000` | parameters |
| `0x74000000` | tensors; the first 1 MB of the first window holds the buffers both engines use |
| `0x78000000` | programs |

`load` clears the tensor area; so does the start of every conversation. `build.py` stops if an area is too small.

## 4. Checks

**The compiler is deterministic.** The same `converted/` folder gives the same bytes. All ten images built with this code
are identical, byte for byte, to the images used for the measurements in [BENCHMARK.md](BENCHMARK.md). To keep it that
way, the order in which buffers and parameters are placed is frozen. A few buffers are reserved but unused for this
reason; comments in the code mark them.

After a change to the compiler:

1. Build at least engine 0, engine 4 (second key/value head) and engine 8 (no streams) into another folder.
2. If the change should not alter the programs, compare the files with `cmp`.
3. If it should, load the images and run `qwen4_35b_a3b_run.py test`. The expected value is 87 % same next words.

**Firmware.** The programs are compiled for `d0d2434e`. For another firmware, use the runtime that belongs to it, set
`FIRMWARE` in `compiler/image.py` and build again.
