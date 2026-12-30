"""Choose the texts for calibration and, from other documents, for the evaluation -> QWEN4_DATA/texts.json

Four kinds: Turkish and English Wikipedia, Python source, and chats (OpenAssistant). Per kind 8 x 1,024 tokens for
calibration and 2 x 768 for the evaluation. Public text only.
"""

import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request

from locations import DATA
from tokenizers import Tokenizer

KINDS = ("turkish", "english", "code", "chat")
CALIBRATION, EVALUATION = (8, 1024), (2, 768)  # texts per kind, tokens per text
SOURCES = (
    "argparse.py", "heapq.py", "json/decoder.py", "textwrap.py", "statistics.py", "sched.py", "shutil.py", "queue.py",
    "csv.py", "zipfile/__init__.py", "bisect.py", "calendar.py", "fractions.py", "tarfile.py", "random.py", "string.py",
)  # fmt: skip


def rows(dataset, config, offset, length):
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": "train", "offset": offset, "length": length}
    )
    for attempt in range(6):
        time.sleep(1)  # polite: one request a second
        try:
            with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=60) as answer:
                return [entry["row"] for entry in json.loads(answer.read())["rows"]]
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(min(60, int(error.headers.get("Retry-After") or 5 * (attempt + 1))))
    raise RuntimeError("no answer from the dataset server")


def wikipedia(language):
    articles = []
    for offset in range(0, 400, 20):
        texts = [row["text"] for row in rows("wikimedia/wikipedia", "20231101." + language, offset, 20)]
        articles += [t for t in texts if len(t) > 7000]
        if len(articles) >= 16:
            break
    return articles[:16]


def source_code():
    folder, texts = os.path.dirname(os.__file__), []
    for name in SOURCES:
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            texts.append(f.read())
    return texts


def chats():
    messages = {}
    for offset in range(0, 2000, 100):
        messages |= {row["message_id"]: row for row in rows("OpenAssistant/oasst2", "default", offset, 100)}
    texts = []
    for answer in messages.values():
        question = messages.get(answer["parent_id"])
        if (question and answer["role"] == "assistant" and question["role"] == "prompter"
                and answer["lang"] in ("en", "es", "de", "tr") and len(answer["text"]) > 200):  # fmt: skip
            texts.append("<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n"
                         % (question["text"], answer["text"]))  # fmt: skip
    random.shuffle(texts)
    return texts


def cut(ids, length):
    start = random.randrange(0, max(1, len(ids) - length))
    return ids[start : start + length]


def main():
    random.seed(5)
    tokenizer = Tokenizer.from_file(os.path.join(DATA, "tokenizer.json"))
    (n_calib, t_calib), (n_eval, t_eval) = CALIBRATION, EVALUATION
    chosen = {"evaluation": [], "calibration": []}

    def take(use, kind, ids):
        chosen[use].append({"kind": kind, "ids": ids})

    documents = {"turkish": wikipedia("tr"), "english": wikipedia("en"), "code": source_code()}
    for kind, texts in documents.items():
        long = [ids for ids in (tokenizer.encode(t).ids for t in texts) if len(ids) >= t_calib]
        evaluation, calibration = long[:n_eval], long[n_eval:]
        if len(calibration) < 4:
            raise RuntimeError("too few long texts: " + kind)
        for ids in evaluation:
            take("evaluation", kind, cut(ids, t_eval))
        for i in range(n_calib):
            take("calibration", kind, cut(calibration[i % len(calibration)], t_calib))
    ids = [tokenizer.encode(t).ids for t in chats()]
    quarter = len(ids) // 4
    evaluation, calibration = sum(ids[:quarter], []), sum(ids[quarter:], [])
    for i in range(n_eval):
        take("evaluation", "chat", evaluation[i * t_eval : (i + 1) * t_eval])
    for i in range(n_calib):
        take("calibration", "chat", calibration[i * t_calib : (i + 1) * t_calib])
    if any(
        len(t["ids"]) != length
        for use, length in (("evaluation", t_eval), ("calibration", t_calib))
        for t in chosen[use]
    ):
        raise RuntimeError("a text is too short")
    with open(os.path.join(DATA, "texts.json"), "w", encoding="utf-8") as f:
        json.dump(chosen, f)
    print({use: sum(len(t["ids"]) for t in texts) for use, texts in chosen.items()})


if __name__ == "__main__":
    main()
