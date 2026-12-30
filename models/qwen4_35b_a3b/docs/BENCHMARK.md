# Benchmark

Speed, energy and accuracy of Qwen4-35B-A3B on five cards, and the same measurement for Gemma 4 26B-A4B on the same
machine. All figures here are computed from the files in [`benchmark/data`](../benchmark/data).

- [1. Summary](#1-summary)
- [2. Setup](#2-setup)
- [3. Method](#3-method)
- [4. Speed](#4-speed)
- [5. Power and energy](#5-power-and-energy)
- [6. Accuracy](#6-accuracy)
- [7. Comparison with Gemma 4 26B-A4B](#7-comparison-with-gemma-4-26b-a4b)
- [8. Limits of the measurement](#8-limits-of-the-measurement)
- [9. Repeating it](#9-repeating-it)

## 1. Summary

| | |
|---|---:|
| Generation | **20.87 tokens/s**, 47.9 ms per token |
| Prompt processing | 23.16 tokens/s, 43.2 ms per token |
| Fastest single token | 22.07 tokens/s |
| Power of the five cards while generating | 112.7 W |
| Energy of the five cards per generated token | 5.40 J, of which 1.73 J above idle |
| Same next word as the original BF16 model | 87.2 % |

## 2. Setup

| | |
|---|---|
| Cards | 5 x Kintex-7 XC7K480T, 4 GB, two engines each, PCIe Gen2 x4 |
| Firmware | `d0d2434e`, 266.67 MHz |
| Host | Intel Core i7-5930K, ASUS X99-DELUXE, 16 GB DDR4, Ubuntu |
| Host threads | 5, one per card, on cores 1 to 5; everything else on core 0 |
| N-gram table | on the host's SSD |
| Power meter | BENCHLAB, each card on its own slot power adapter |
| Date | 30 December 2026 |

The CPU and the RAM only orchestrate: they start programs, move data, look up table rows and compare numbers
([what runs where](ARCHITECTURE.md#9-host-program)).

## 3. Method

| Phase | What is measured |
|---|---|
| Idle | Model loaded, engines stopped, 45 s before and 45 s after the runs |
| Prompt | Prompt tokens, one at a time; scores are computed after the last one only |
| Generation | Six prompts, 256 tokens each, three passes: 18 answers, 4,608 tokens, greedy |
| Context | One text of 1,792 tokens, scores after every token |
| Single tokens | A second run with the time of every token: the six prompts and six short questions, three passes, 7,155 tokens |

- **Time** is taken on the host, from the start of a step to the chosen word. The first word of an answer belongs to the
  prompt phase.
- **Power** is the sum of the five 12 V card inputs, 19.9 samples per second. The first 0.5 s of each window is left out
  because of the meter's delay.
- **Energy** is mean power times duration, for every window on its own, then summed.
- **Accuracy** is measured with other texts, see [section 6](#6-accuracy).

## 4. Speed

| Phase | Tokens | Time | Tokens/s | ms/token |
|---|---:|---:|---:|---:|
| Generation | 4,608 | 220.8 s | **20.87** | 47.9 |
| Prompt | 558 | 24.1 s | 23.16 | 43.2 |

| Pass | 1 | 2 | 3 |
|---|---:|---:|---:|
| Tokens/s | 20.36 | 21.14 | 21.14 |

In the first pass the n-gram rows come from the SSD. In later passes the same words need the same rows, and the operating
system still has them in memory. For new text the first pass is the figure to expect.

Two short answers, of 22 and 27 tokens, ran at 20.1 and 21.1 tokens/s.

### Length of the context

![Tokens per second by length of the context](figures/speed_by_context.svg)

| Tokens in the context | Qwen4 | Gemma 4 |
|---|---:|---:|
| 0 to 255 | 20.64 | 24.08 |
| 256 to 511 | 20.32 | 23.19 |
| 512 to 767 | 20.01 | 22.39 |
| 768 to 1,023 | 19.96 | 21.27 |
| 1,024 to 1,279 | 19.61 | 20.79 |
| 1,280 to 1,535 | 19.50 | 20.55 |
| 1,536 to 1,791 | 19.47 | 20.33 |

Over 1,792 tokens Qwen4 loses 6 % of its speed and Gemma 4 loses 16 %. Thirty of the 40 Qwen4 layers use linear
attention, whose cost does not depend on the length of the context.

### Where the time goes

![Time of a token](figures/time_per_token.svg)

Taken from the 6,144 tokens of the accuracy test. The cards compute for about three quarters of the time. With a single
host thread for all five cards a token takes 67.5 ms.

## 5. Power and energy

| Five cards | Idle | Prompt | Generation |
|---|---:|---:|---:|
| Power | 76.7 W | 109.8 W | **112.7 W** |
| Energy per token | | 4.74 J | **5.40 J** |
| Energy per token above idle | | | 1.73 J |

Two thirds of the energy per token would be used in the same time without any computation, so a faster token is also a
cheaper one.

## 6. Accuracy

The original BF16 model and the converted model read the same eight texts of 768 tokens. After every token the most likely
next word is compared: 6,144 comparisons. The texts were not used for the conversion.

| Text | Same next word, two texts each |
|---|---:|
| Turkish, Wikipedia | 85.3 %, 84.5 % |
| English, Wikipedia | 81.5 %, 84.0 % |
| Python source code | 95.1 %, 85.6 % |
| Conversations | 89.5 %, 92.1 % |
| **All, on the cards** | **87.2 %** |
| All, reference implementation in PyTorch | 87.1 % |

The cards and the PyTorch reference agree to 0.1 points, so the programs on the cards add no error of their own that this
test can see. The mean loss per word is 1.837 for the converted model and 1.802 for the original.

For orientation, in the PyTorch reference:

| Weights | Values between the blocks | Same next word |
|---|---|---:|
| Original | BF16 | 95.4 % |
| All 8 bit | BF16 | 94.7 % |
| 4 bit, as on the cards | BF16 | 87.1 % |

## 7. Comparison with Gemma 4 26B-A4B

Same machine, cards, firmware, prompts and meter; Gemma was measured on 29 December 2026.

| | Qwen4-35B-A3B | Gemma 4 26B-A4B |
|---|---:|---:|
| Generation | 20.87 tokens/s | **24.79 tokens/s** |
| Prompt | 23.16 tokens/s | **28.19 tokens/s** |
| Fastest single token | 22.07 tokens/s | **28.13 tokens/s** |
| Short answers | 20.1 to 21.1 tokens/s | **26.1 to 26.6 tokens/s** |
| Speed after 1,536 tokens | 19.47 tokens/s | **20.33 tokens/s** |
| Power, idle | 76.7 W | 80.1 W |
| Power, generation | **112.7 W** | 119.4 W |
| Energy per token | 5.40 J | **4.81 J** |
| Energy per token above idle | 1.73 J | **1.58 J** |

The two ports do not do the same amount of work, and that favours Gemma:

| | Qwen4-35B-A3B | Gemma 4 26B-A4B |
|---|---|---|
| Chosen experts | all eight are computed | experts with a weight below 8 % are skipped |
| Output head | all 248,320 words | 163,200 of 262,144 words |

Tokens of the two models are not the same units either: each model splits text with its own vocabulary.

## 8. Limits of the measurement

- One conversation at a time, greedy choice, context up to 2,048 tokens.
- Accuracy means agreement with the original model. No standard question-and-answer benchmark was run.
- Card power covers the 12 V inputs. The 3.3 V supply of the slots and the host computer are not included.
- The meter was not checked against a second instrument.

## 9. Repeating it

```bash
python qwen4_35b_a3b_run.py load
python qwen4_35b_a3b_run.py test                              # accuracy and times on the cards
python benchmark/bench.py results --meter "my_power_logger"   # speed; --meter is optional
python benchmark/analyze.py results                           # summary.json and the figures
```

The command for `--meter` gets the path of a CSV file as its last argument and writes the time in Unix seconds and one
column per card in watts until it receives SIGTERM.

| File in `benchmark/data` | Content |
|---|---|
| `run.json` | time windows, all answers, time of every token of the context test |
| `peak.json` | time of every token in the second run |
| `power.csv` | power of each card |
| `step_times.json` | parts of a token's time |
| `gemma4_26b_summary.json` | results of Gemma 4 26B-A4B |
| `summary.json` | output of `analyze.py` |

The images can be reproduced byte for byte from the converted weights ([BUILD.md](BUILD.md#4-checks)). `host/` is a
cleaned-up edition of the program used for the measurement. Both were run against simulated cards and issue the same
register writes and transfers in the same order.
