"""Where the large files live.

QWEN4_DATA   folder with weights/, converted/, engines/, meta.json (default: qwen4_35b_a3b_bin next to the model code)
QWEN4_NGRAM  folder with the n-gram table, 41 GB (default: QWEN4_DATA/ngram)
"""

import json
import os

MODEL_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("QWEN4_DATA") or os.path.join(MODEL_FOLDER, "qwen4_35b_a3b_bin")
NGRAM = os.environ.get("QWEN4_NGRAM") or os.path.join(DATA, "ngram")
WEIGHTS = os.path.join(DATA, "weights")
CONVERTED = os.path.join(DATA, "converted")
ENGINES = os.path.join(DATA, "engines")
META = os.path.join(DATA, "meta.json")

with open(os.path.join(MODEL_FOLDER, "qwen4_35b_a3b_config.json"), encoding="utf-8") as _file:
    CONFIG = json.load(_file)
