# Architecture

How Qwen4-35B-A3B is divided over ten engines, and how one token is computed. Building the images is described in
[BUILD.md](BUILD.md), results in [BENCHMARK.md](BENCHMARK.md).

- [1. The model](#1-the-model)
- [2. Number formats](#2-number-formats)
- [3. Division over the engines](#3-division-over-the-engines)
- [4. One token](#4-one-token)
- [5. Linear attention with pending updates](#5-linear-attention-with-pending-updates)
- [6. Full attention](#6-full-attention)
- [7. Experts](#7-experts)
- [8. N-gram block](#8-n-gram-block)
- [9. Host program](#9-host-program)

## 1. The model

| | |
|---|---|
| Layers | 40: three with linear attention, then one with full attention, ten times |
| Hidden size | 2,048 |
| Residual streams | 4, combined by a learned mixing in front of every attention and expert block |
| Linear attention | 32 value heads and 16 key/query heads of 128, convolution over 4 tokens |
| Full attention | 16 query heads of 256, 2 key/value heads, output gate, rotary position on 64 of 256 values |
| Experts | 256 per layer with 512 neurons each, 8 chosen per token, plus one shared expert |
| N-gram block | In front of layer 1: 16 table rows chosen by the last two and three tokens |
| Vocabulary | 248,320 |

## 2. Number formats

| Data | Format |
|---|---|
| Attention, stream mixing, experts, output head | 4 bit |
| Key and value matrix of the n-gram block | INT8 |
| Router, norms, convolutions, gates, bias values | BF16 |
| Values between the matrices, attention state, caches | BF16 |

Every 64 weights along a row form a group with one BF16 scale. A 4-bit group is either FP4 (0, 0.5, 1, 1.5, 2, 3, 4, 6
with sign) or INT4 (-8 to 7). The engine reads the choice from the sign of the scale, so both kinds can be used within
one matrix at no cost.

The conversion works on the inputs the original model really sees. For every matrix it collects the second moment of the
inputs over 32 calibration texts, converts the columns one after the other, and compensates the error made so far in the
columns still to come. The product with real inputs then changes as little as possible. For each group, both formats and
25 scales are tried. An expert that is rarely chosen has few inputs of its own; its moment is mixed with the average
input of the layer.

## 3. Division over the engines

| | Cards 0 to 3, engines 0 to 7 | Card 4, engines 8 and 9 |
|---|---|---|
| Residual streams | 256 of 2,048 columns of all four streams | none |
| Linear attention | 4 value heads with their key/query heads | none |
| Full attention | 2 query heads with their key/value head | none |
| Router | 32 of 256 rows | none |
| Shared expert | 64 of 512 neurons | none |
| Experts | 1/10 of all blocks | 1/10 of all blocks |
| Output head | 24,832 of 248,320 rows | 24,832 of 248,320 rows |

An expert is cut into 8 blocks of 64 neurons. Block *b* of expert *k* lies on engine (*k* + *b*) mod 10. Eight chosen
experts give 64 blocks for ten engines, and the rotation spreads them even when the same experts are chosen often. No
expert is stored twice.

Card memory per engine is one window of 2 GB. The fullest engine uses 1.89 GB for weights, 43 MB for states, caches and
buffers, and 11 MB for programs.

## 4. One token

Each line is one program on every engine that takes part. Between two programs the engines' shares travel through the
host, because the cards have no direct connection.

| Step | Program | Values exchanged afterwards |
|---|---|---|
| Start | `pos`: position registers of the full attention | |
| Layer, 1 | `a1`: own columns' share of the first mixing | 8 shares of 1,280 |
| 2 | `b1`: add the shares, gate and combine the streams | block input, 2,048 |
| 3 | `att1`, `att2`: attention up to the output matrix | heads, 4,096 |
| 4 | `p3`: output matrix, add to the streams, share of the second mixing | 8 shares of 1,280 |
| 5 | `b2`: second mixing | block input, 2,048 |
| 6 | `router`, then `shared` | router values, 256 |
| 7 | `jobs`: own blocks of the eight chosen experts | 10 sums of 2,048 |
| 8 | `fin`: add the sums, add to the streams | |
| End | `a`, `b`: last mixing; `head`: scores of all words | 248,320 scores |

The n-gram block runs in front of layer 1. In every 16th token the program `group` updates the attention state of the
layer while the heads' values travel.

All programs are compiled in advance. What depends on the token or its position reaches them through registers and
through 32-byte instructions the host writes in front of a start: seven for the position, one for each expert job.

## 5. Linear attention with pending updates

The state of a value head is a 128 x 128 matrix *S*. At every token it decays and receives a rank-one update. Written
directly, each engine would rewrite 65,536 values per layer and token.

Instead the last 16 updates stay as pairs of rows, key *K* and update *U*. The state the model asks for is

```
S_now = (1 - E) * S + sum over pending updates p of W[p] * U[p] x K[p]
```

*E* is one minus the product of all decays since the last fold, *W[p]* the product of the decays since update *p*. A
look-up is one matrix product with *S* and one with at most 16 key rows. Every 16 tokens the program `group` folds the
updates into *S*.

Two details keep this accurate in BF16:

- **Carry.** The fold adds a small change to a large value, and BF16 has 8 significant bits. A second BF16 matrix keeps
  what rounding dropped and returns it at the next fold.
- **1 - decay is computed directly.** Decays are close to 1, where BF16 has a coarse grid. The program evaluates
  `1 - exp(-rate * softplus(z))` with polynomials for small arguments and never subtracts a decay from 1.

## 6. Full attention

The cache holds 2,048 keys and values per key/value head. The scores need the keys row by row, the weighted sum needs
the values column by column. A transposed copy of the values serves the second product; it is updated by `group` every 16
tokens, and the newest rows are added one by one in `att2`.

`att1` exists in 32 versions, one per 64 tokens of context, so a short conversation reads only the used part of the
cache. `att2` exists in 16 versions, one per place in the group of 16. The causal mask, the rotation row and all cache
addresses come from registers 40 to 46.

## 7. Experts

One block is a single piece of card memory:

| Scales of gate and up | Codes of gate and up | Scales of down | Codes of down | Total |
|---:|---:|---:|---:|---:|
| 8,192 B | 131,072 B | 4,096 B | 65,536 B | 208,896 B |

One address therefore names a job. For each layer the host

1. reads the 256 router values,
2. picks the eight largest,
3. writes the chosen router values and one "register = block address" instruction per job to each engine,
4. starts the program for that engine's number of jobs (0 to 8).

The engines compute the softmax over the eight values themselves. The shared expert runs while the host does steps 1 to
3, so this work is mostly hidden. No chosen expert is skipped, whatever its weight.

## 8. N-gram block

Two hashes, over the last two and the last three tokens, select 16 rows of 128 BF16 values from a table of 160 million
rows. The table has 41 GB and stays on the SSD. The host announces all 16 reads at once, so the drive serves them
together, and passes the rows to the engines. The key, value and gate products and the convolution run on the cards.

## 9. Host program

`host/model.c` runs one thread per card, pinned to a core. A thread starts the programs of its card, polls the status
registers, and copies shares between the card and a common buffer; the threads meet after every exchange. It can also
serve all cards from a single thread.

The host does no model arithmetic. It copies the embedding row of the word, computes the n-gram hash (integers), and
compares numbers: the eight largest router values and the largest scores.

Exchange per layer and card: 22.7 KB from the card and 66 KB to the card, about 3.5 MB per card and token in both
directions together.
