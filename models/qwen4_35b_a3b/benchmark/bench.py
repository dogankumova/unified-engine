"""Speed and energy benchmark; writes run.json, peak.json and, with --meter, power.csv.

    python bench.py OUT_DIR [--context-text FILE] [--meter "COMMAND"]

COMMAND logs the power of the card inputs: it gets the CSV path as its last argument, writes the columns `time` (Unix
seconds) and one column per rail in watts, and stops on SIGTERM. The images must be on the cards (`load`), and no other
program may use the cards.

Phases, each with its own time window so that power samples can be matched to it:
    idle      model loaded, engines stopped
    prefill   the prompt's tokens, one at a time, scores after the last one only
    decode    greedy answers to PROMPTS, 256 tokens each, three times
    context   one text of 1,792 tokens, scores after every token
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "host"))
from cards import DATA, Cards  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

REPEATS, ANSWER, IDLE_SECONDS, CONTEXT_TOKENS = 3, 256, 45, 1792
PROMPTS = [
    "Explain in detail how a refrigerator works.",
    "Write a Python function that parses a CSV file without using the csv module, and explain each step.",
    "A train covers 240 km in 3 hours. What is its average speed, and how far does it go in 5 hours? "
    "Explain step by step.",
    "Write a two-day travel plan for someone visiting Istanbul for the first time.",
    "Compare FPGAs and GPUs for running neural networks. Give advantages and disadvantages of each.",
    "Tell a short story about a lighthouse keeper who finds a message in a bottle.",
]
SHORT = [
    "Hi!",
    "Merhaba, nasılsın?",
    "Why is the sky blue?",
    "What is the capital of Türkiye?",
    "Count from 1 to 100, separated by commas.",
    "Türkiye'nin başkenti neresidir? Kısaca anlat.",
]
CHAT = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Bench:
    def __init__(self, cards):
        self.cards = cards
        self.tokenizer = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
        self.stop = {self.tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def answer(self, prompt):
        """Greedy answer. The first word comes from the prompt's last token, so decode = the words after it."""
        ids = self.encode(CHAT % prompt)
        self.cards.clear()
        out, at, first_word = [], [], []

        def after(position, best, scores):
            at.append(time.perf_counter())
            if position < len(ids) - 1:
                return 0
            if not out:
                first_word.append(time.time())
            out.append(best[0])
            return -1 if len(out) > ANSWER or best[0] in self.stop else best[0]

        want = np.zeros(len(ids) + ANSWER, np.uint8)
        begin, clock = time.time(), time.perf_counter()
        self.cards.run(ids, ANSWER, want=want, after=after)
        end, ms = time.time(), 1e3 * np.diff([clock, *at])
        return {
            "prefill_ms": ms[: len(ids)].round(3).tolist(),
            "decode_ms": ms[len(ids) :].round(3).tolist(),
            "text": self.tokenizer.decode(out, skip_special_tokens=False),
            "window": (begin, first_word[0], end),
        }

    def context(self, ids):
        self.cards.clear()
        at, begin, clock = [], time.time(), time.perf_counter()

        def after(position, best, scores):
            at.append(time.perf_counter())
            return 0

        self.cards.run(ids, after=after)
        return (1e3 * np.diff([clock, *at])).round(3).tolist(), begin, time.time()


def measure(bench, context_ids):
    windows, answers = [], []

    def idle(name):
        time.sleep(8)  # until the power has settled
        begin = time.time()
        time.sleep(IDLE_SECONDS)
        windows.append({"phase": name, "t0": begin, "t1": time.time(), "tokens": 0})

    idle("idle")
    for repeat in range(REPEATS):
        for i, prompt in enumerate(PROMPTS):
            r = bench.answer(prompt)
            begin, first_word, end = r["window"]
            labels = {"prompt": i, "rep": repeat}
            windows.append(
                {"phase": "prefill", "t0": begin, "t1": first_word, "tokens": len(r["prefill_ms"]), **labels}
            )
            windows.append({"phase": "decode", "t0": first_word, "t1": end, "tokens": len(r["decode_ms"]), **labels})
            answers.append({"prompt": prompt, "rep": repeat, "text": r["text"]})
            print("%d.%d: %.2f tokens/s" % (repeat, i, len(r["decode_ms"]) / (end - first_word)), flush=True)
    context_ms, begin, end = bench.context(context_ids)
    windows.append({"phase": "context", "t0": begin, "t1": end, "tokens": len(context_ids)})
    idle("idle_after")
    return {"windows": windows, "context_ms": context_ms, "answers": answers}


def single_words(bench):
    """The time of every single word, for the peak speed and the speed of short answers."""
    runs = []
    for repeat in range(REPEATS):
        for i, prompt in enumerate(PROMPTS + SHORT):
            r = bench.answer(prompt)
            del r["window"]
            runs.append({"set": "benchmark" if i < len(PROMPTS) else "short", "prompt": prompt, "rep": repeat, **r})
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--context-text", default=os.path.join(HERE, "..", "..", "..", "README.md"))
    parser.add_argument("--meter")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.sched_setaffinity(0, {0})  # everything but the five card threads
    bench = Bench(Cards())
    with open(args.context_text, encoding="utf-8") as f:
        context_ids = bench.encode(f.read())[:CONTEXT_TOKENS]
    if len(context_ids) < CONTEXT_TOKENS:
        parser.error("the context text is shorter than %d tokens" % CONTEXT_TOKENS)
    bench.answer("Hi!")

    def save(name, data):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)

    meter = None
    if args.meter:
        meter = subprocess.Popen([*shlex.split(args.meter), os.path.join(args.out, "power.csv")])
        time.sleep(3)
    try:
        save("run.json", measure(bench, context_ids))
    finally:
        if meter:
            meter.send_signal(signal.SIGTERM)
            meter.wait(10)
    save("peak.json", single_words(bench))


if __name__ == "__main__":
    main()
