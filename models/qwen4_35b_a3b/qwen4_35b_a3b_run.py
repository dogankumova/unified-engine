"""Qwen4-35B-A3B on five dual-engine Kintex-7 cards.

    python qwen4_35b_a3b_run.py load                        copy the images to the cards, read every byte back
    python qwen4_35b_a3b_run.py say "Why is the sky blue?"  one answer, greedy
    python qwen4_35b_a3b_run.py chat                        a conversation; an empty line starts a new one
    python qwen4_35b_a3b_run.py test                        same next word as the original model? (evaluation.npz)

The images stay on the cards until the next load or power-off, so `load` is needed once. No other program may use the
cards at the same time. Folders: QWEN4_DATA and QWEN4_NGRAM, see convert/locations.py.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "host"))
from cards import DATA, Cards  # noqa: E402

CONTEXT = 2048
TURN = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"


def numbers(text):
    return tuple(int(n) for n in text.split(","))


class Chat:
    def __init__(self, cards, limit, think):
        from tokenizers import Tokenizer

        self.cards, self.limit = cards, limit
        self.tokenizer = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
        self.stop = {self.tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
        self.turn = TURN if think else TURN + "<think>\n\n</think>\n\n"
        self.new()

    def new(self):
        self.cards.clear()
        self.words, self.fed = [], 0  # the conversation, and how much of it the cards have read

    def answer(self, question):
        close = "<|im_end|>\n" if self.words else ""
        self.words += self.tokenizer.encode(close + self.turn % question, add_special_tokens=False).ids
        given, start = len(self.words), self.fed
        room = min(self.limit, CONTEXT - given)
        if room < 1:
            raise ValueError("the conversation is longer than the context of %d tokens" % CONTEXT)
        want = np.zeros(given - start + room, np.uint8)
        out, shown = [], ""

        def after(position, best, scores):
            nonlocal shown
            if position < given - 1:
                return 0
            if best[0] in self.stop:
                return -1
            out.append(best[0])
            text = self.tokenizer.decode(out)
            if not text.endswith("\ufffd"):  # wait for the rest of a character
                print(text[len(shown) :], end="", flush=True)
                shown = text
            return best[0] if len(out) < room else -1

        _, times = self.cards.run(self.words, room - 1, first=start, want=want, after=after)
        steps = int((times[:, 9] > 0).sum())
        generated = times[given - start : steps, 9] / 1e3
        self.words += out
        self.fed = start + steps
        if len(generated):
            speed = (len(out), generated.mean(), 1e3 / generated.mean())
            print("\n[%d tokens, %.1f ms per token, %.1f tokens/s]" % speed)


def test(cards, length):
    """Reads the evaluation texts and compares the best next word at every position."""
    data, total = np.load(os.path.join(DATA, "evaluation.npz")), []
    for kind, ids, top in zip(data["kind"], data["ids"], data["top"], strict=True):
        cards.clear()
        _, times = cards.run(ids[:length])
        same = np.mean(times[:, 8].astype(int) == top[:length])
        total.append(same)
        compute, transfer, waiting, step = np.median(times[:, [0, 1, 2, 9]], 0) / 1e3
        print("%-8s %d tokens: same next word %.4f; %.2f ms per token (programs %.1f, transfers %.1f, threads %.1f)"
              % (kind, length, same, step, compute, transfer, waiting), flush=True)  # fmt: skip
    print("all: %.4f" % np.mean(total))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("load", "say", "chat", "test"))
    parser.add_argument("text", nargs="?", help="the question for `say`")
    parser.add_argument("--cards", type=numbers, default=(0, 1, 2, 3, 4), help="xdma numbers of the five cards")
    parser.add_argument("--cores", type=numbers, default=(1, 2, 3, 4, 5), help="host cores: five, or one for all cards")
    parser.add_argument("--tokens", type=int, default=512, help="longest answer")
    parser.add_argument("--length", type=int, default=768, help="tokens per text for `test`")
    parser.add_argument("--think", action="store_true", help="let the model reason before it answers")
    args = parser.parse_args()
    if len(args.cards) != 5 or len(args.cores) not in (1, 5):
        parser.error("five cards and one or five cores are needed")
    if args.command == "say" and not args.text:
        parser.error("say needs a question")
    cards = Cards(args.cards, args.cores)
    if args.command == "load":
        cards.load()
    elif args.command == "test":
        test(cards, args.length)
    elif args.command == "say":
        Chat(cards, args.tokens, args.think).answer(args.text)
    else:
        chat = Chat(cards, args.tokens, args.think)
        while True:
            try:
                question = input("\n> ").strip()
            except EOFError:
                break
            if question:
                chat.answer(question)
            else:
                chat.new()


if __name__ == "__main__":
    main()
