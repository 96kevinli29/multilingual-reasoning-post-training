"""Score the step-200 RL training rollouts of the three runs (non-English prompts only).

The correctness-only run has no held-out evaluation. The paper reads it from these rollouts and
scores the additive and gated runs in the same way. Reads data/rollouts, writes data/rollouts_step200.csv.

L       the reasoning is mostly not in English (script share for Chinese, Arabic, Russian; langid for Spanish, French)
L_eval  the definition used in the evaluation (eval/score.py)

    python analysis/score_rollouts.py
"""
import argparse
import csv
import gzip
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import langid  # noqa: E402
import score  # noqa: E402

LIMIT = 16384
PREFIX = {"Solve the following math problem": "en", "请一步步解答下面的数学题": "zh", "Resuelve el siguiente problema": "es",
          "Résolvez le problème suivant": "fr", "حل المسألة الرياضية التالية": "ar", "Решите следующую задачу": "ru"}
MATH = [re.compile(p, re.S) for p in (r"\$\$.*?\$\$", r"\$[^$]*\$", r"\\\[.*?\\\]", r"\\\(.*?\\\)", r"```.*?```", r"\\[a-zA-Z]+", r"\d+")]


def english_share(text, lang):
    m = re.search(r"<think>(.*?)</think>", text, re.S)
    t = m.group(1) if m else text
    for p in MATH:
        t = p.sub(" ", t)
    if lang in ("zh", "ar", "ru"):
        letters = [c for c in t if c.isalpha()]
        return sum("a" <= c.lower() <= "z" for c in letters) / len(letters) if letters else math.nan
    t = t.strip()
    w = max(1, math.ceil(len(t) / 3))
    parts = [t[i:i + w] for i in range(0, len(t), w) if len(t[i:i + w].strip()) >= 40]
    return sum(langid.classify(p)[0] == "en" for p in parts) / len(parts) if parts else math.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    langid.set_languages(score.SIX)
    rows = []
    for run in ("correctness", "additive", "gated"):
        for line in gzip.open(os.path.join(ROOT, "data", "rollouts", run + ".jsonl.gz"), "rt", encoding="utf-8"):
            r = json.loads(line)
            lang, text = next(l for p, l in PREFIX.items() if p in r["input"]), r["output"] or ""
            en = english_share(text, lang) if lang != "en" else math.nan
            if not math.isfinite(en):
                continue
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            c, l = int(float(r["acc"]) == 1.0), int(en < .5)
            t = int(not (score.repetition(text) > .85 or n >= LIMIT - 8))
            frac = score.target_fraction(text, lang)
            rows.append({"run": run, "lang": lang, "C": c, "L": l, "T": t, "J": int(c and l and t), "tokens": n, "L_eval": int(frac is not None and frac >= .5)})
        q = [r for r in rows if r["run"] == run]
        print(run, len(q), {k: round(100 * sum(r[k] for r in q) / len(q), 1) for k in ("C", "L", "T", "J", "L_eval")})
    with open(os.path.join(ROOT, "data", "rollouts_step200.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
