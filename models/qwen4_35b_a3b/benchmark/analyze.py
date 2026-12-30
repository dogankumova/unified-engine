"""run.json, peak.json and power.csv -> summary.json and the figures in docs/figures. Standard library only.

    python analyze.py [DATA_DIR]

Energy of a phase = mean power inside each of its time windows x the window's length, summed over the windows.
"""

import csv
import json
import os
import sys
from statistics import mean

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
FIGURES = os.path.join(HERE, "..", "docs", "figures")
SETTLE = 0.5  # seconds skipped at the start of a window (delay of the meter)
GROUP = 256


def read(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f) if name.endswith(".json") else [
            {k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]  # fmt: skip


def phase(windows, power, idle_watts=None):
    seconds, tokens = sum(w["t1"] - w["t0"] for w in windows), sum(w["tokens"] for w in windows)
    result = {"windows": len(windows), "seconds": seconds, "tokens": tokens}
    if power:
        energy = covered = 0.0
        for w in windows:
            samples = [watts for t, watts in power if w["t0"] + SETTLE <= t <= w["t1"]]
            if samples:
                energy += mean(samples) * (w["t1"] - w["t0"])
                covered += w["t1"] - w["t0"]
        result["watts"] = energy / covered
    if tokens:
        result["tokens_per_s"], result["ms_per_token"] = tokens / seconds, 1e3 * seconds / tokens
        if power:
            result["joules_per_token"] = result["watts"] * seconds / tokens
            if idle_watts:
                result["joules_per_token_above_idle"] = (result["watts"] - idle_watts) * seconds / tokens
    return result


def speed(ms):
    return 1e3 * len(ms) / sum(ms)


def summarize():
    run, peak = read("run.json"), read("peak.json")
    power = []
    if os.path.exists(os.path.join(DATA, "power.csv")):
        power = [(row.pop("time"), sum(row.values())) for row in read("power.csv")]

    def windows(*names):
        return [w for w in run["windows"] if w["phase"] in names]

    idle = phase(windows("idle", "idle_after"), power)
    decode = windows("decode")
    by_repeat = [
        phase([w for w in decode if w["rep"] == r], [])["tokens_per_s"] for r in sorted({w["rep"] for w in decode})
    ]
    short = [speed(r["decode_ms"]) for r in peak if len(r["decode_ms"]) < 32]
    ms = run["context_ms"]
    return {
        "idle": idle,
        "prefill": phase(windows("prefill"), power),
        "decode": phase(decode, power, idle.get("watts")),
        "decode_tokens_per_s_by_repeat": by_repeat,
        "fastest_token_per_s": 1e3 / min(t for r in peak for t in r["decode_ms"]),
        "answers_below_32_tokens_per_s": [min(short), max(short)],
        "context": [{"from": at, "to": at + GROUP - 1, "tokens_per_s": speed(ms[at : at + GROUP])}
                    for at in range(0, len(ms) - GROUP + 1, GROUP)],
    }  # fmt: skip


# ---------------------------------------------------------------- figures: white surface, one accent
INK, MUTED, GRID, ACCENT, WASH = "#0E1620", "#5A6470", "#DDE2E8", "#1C54C4", "#F1F4F7"


def text(x, y, content, size=13, fill=MUTED, anchor="start", weight=400):
    return ('<text x="%.1f" y="%.1f" font-size="%d" fill="%s" text-anchor="%s" font-weight="%d">%s</text>'
            % (x, y, size, fill, anchor, weight, content))  # fmt: skip


def save_svg(name, width, height, label, body):
    with open(os.path.join(FIGURES, name), "w", encoding="utf-8", newline="\n") as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" '
                'aria-label="%s" font-family="Archivo, Arial, sans-serif">\n<rect width="100%%" height="100%%" '
                'fill="#ffffff"/>\n%s\n</svg>\n' % (width, height, width, height, label, "\n".join(body)))  # fmt: skip


def context_figure(series):
    """series: (name, colour, tokens per second by group, place of the labels)"""
    width, height, left, right, top, bottom = 760, 330, 52, 640, 58, 272
    count = len(series[0][2])

    def x(i):
        return left + 24 + i * (right - left - 48) / (count - 1)

    def y(v):
        return bottom - v / 25 * (bottom - top)

    body = [text(20, 30, "Tokens per second by length of the context", 16, INK, weight=600)]
    for v in range(0, 26, 5):
        body.append(
            '<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (left, right, y(v), y(v), GRID if v else INK)
        )
        body.append(text(left - 10, y(v) + 4, v, 12, anchor="end"))
    for i in range(count):
        body.append(text(x(i), bottom + 20, format(GROUP * i, ","), 12, anchor="middle"))
    body.append(text((left + right) / 2, bottom + 44, "First token of each group of 256", 12, anchor="middle"))
    for name, colour, values, offset in series:
        points = " ".join("%.1f,%.1f" % (x(i), y(v)) for i, v in enumerate(values))
        body.append(
            '<polyline fill="none" stroke="%s" stroke-width="2.5" stroke-linejoin="round" points="%s"/>'
            % (colour, points)
        )
        body += ['<circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (x(i), y(v), colour) for i, v in enumerate(values)]
        body.append(text(x(0), y(values[0]) + offset, "%.1f" % values[0], 13, colour, "middle", 600))
        body.append(
            text(
                x(count - 1) + 14,
                y(values[-1]) + (0 if offset < 0 else 12),
                "%.1f %s" % (values[-1], name),
                13,
                colour,
                weight=600,
            )
        )
    label = "; ".join("%s: %.1f falling to %.1f" % (name, values[0], values[-1]) for name, _, values, _ in series)
    save_svg("speed_by_context.svg", width, height, "Tokens per second. " + label, body)


def time_figure(parts, note):
    width, height, left, right = 760, 156, 20, 740
    total = sum(ms for _, ms, _, _ in parts)
    body, at = [text(left, 30, "Where the time of a token goes, in ms", 16, INK, weight=600)], left
    for _, ms, fill, ink in parts:
        w = ms / total * (right - left)
        body.append('<rect x="%.1f" y="50" width="%.1f" height="40" fill="%s"/>' % (at, w - 2, fill))
        body.append(text(at + 10, 75, "%.1f" % ms, 14, ink, weight=600))
        at += w
    at = left
    for name, _, fill, _ in parts:
        body.append('<rect x="%.1f" y="101" width="12" height="12" fill="%s"/>' % (at, fill))
        body.append(text(at + 18, 112, name, 13, INK))
        at += 240
    body.append(text(left, 140, note, 12))
    save_svg("time_per_token.svg", width, height, ", ".join("%s %.1f ms" % (n, ms) for n, ms, _, _ in parts), body)


def main():
    summary = summarize()
    with open(os.path.join(DATA, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    os.makedirs(FIGURES, exist_ok=True)
    series = [("Qwen4", ACCENT, [c["tokens_per_s"] for c in summary["context"]], 22)]
    if os.path.exists(os.path.join(DATA, "gemma4_26b_summary.json")):
        gemma = read("gemma4_26b_summary.json")["context_tokens_per_s"]
        series.insert(0, ("Gemma 4", INK, gemma, -12))
    context_figure(series)
    if os.path.exists(os.path.join(DATA, "step_times.json")):
        t = read("step_times.json")
        colours = ((ACCENT, "#ffffff"), ("#A9C1F0", INK), (GRID, INK))
        parts = [(*part, *c) for part, c in zip(t["ms"].items(), colours, strict=True)]
        time_figure(parts, t["note"])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
