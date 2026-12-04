"""Show the scores of a model by language, next to the models of the paper.

    python eval/report.py my-model.jsonl.gz
    python eval/report.py                       # only the models of the paper
"""
import collections
import gzip
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFERENCE = [("Qwen3-4B (released)", "released-4b"), ("Multilingual-Reasoning-SFT", "sft-multilingual-4b"),
             ("Multilingual-Reasoning-RL-Mul", "rl-gated"), ("Multilingual-Reasoning-RL-Sum", "rl-additive")]
COLUMNS = (("correct", "C"), ("in language", "L"), ("finished", "T"), ("delivered", "J"))


def load(path):
    by = collections.defaultdict(list)
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        for r in map(json.loads, f):
            by[r["lang"]].append(r)
    return by


def line(name, by, langs):
    rate = lambda l, k: 100 * sum(r[k] for r in by[l]) / len(by[l])
    best = []
    for l in langs:
        hit = collections.defaultdict(bool)
        for r in by[l]:
            hit[r["pid"]] |= bool(r["J"])
        best.append(100 * sum(hit.values()) / len(hit))
    v = [sum(rate(l, k) for l in langs) / len(langs) for _, k in COLUMNS] + [sum(best) / len(best)]
    print(f"{name[:34]:34s}" + "".join(f"{x:13.1f}" for x in v))


def main():
    head = f"{'':34s}" + "".join(f"{c:>13s}" for c, _ in COLUMNS) + f"{'any sample':>13s}"
    langs = None
    if len(sys.argv) > 1:
        mine = load(sys.argv[1])
        print(f"{sys.argv[1]}: {sum(map(len, mine.values()))} responses, percent\n\n{head}")
        for l in mine:
            line(l, mine, [l])
        langs = [l for l in ("zh", "es", "fr", "ar", "ru") if l in mine]
        if not langs:
            return
        print()
        line("mean of " + ", ".join(langs), mine, langs)
    langs = langs or ["zh", "es", "fr", "ar", "ru"]
    print(f"\nModels of the paper, mean of {', '.join(langs)}; 70 problems, 16 samples\n\n{head}")
    for name, f in REFERENCE:
        line(name, load(os.path.join(HERE, "data", "metrics", f + ".jsonl.gz")), langs)


if __name__ == "__main__":
    main()
