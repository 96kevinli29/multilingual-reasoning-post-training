"""Write the PolyMath and MMLU-ProX-Lite problems with the prompts of the paper.

    python eval/build_benchmarks.py           # data/benchmarks/<language>/{polymath,mmluprox_lite}.jsonl

    python eval/run_eval.py --model <model> --out results/bench --problems data/benchmarks --sets polymath,mmluprox_lite --samples 1
    python eval/score.py --responses results/bench --problems data/benchmarks --out results/bench.jsonl.gz

The problems are downloaded from Qwen/PolyMath and li-lab/MMLU-ProX-Lite. 56 of the 500 PolyMath problems also occur
in our training data and are left out (data/polymath_excluded.json).
"""
import argparse
import json
import os

from datasets import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS, LETTERS = ["en", "zh", "es", "fr", "ar", "ru"], "ABCDEFGHIJ"
PROMPTS = json.load(open(os.path.join(ROOT, "data", "benchmark_prompts.json"), encoding="utf-8"))


def polymath(lang, skip, gold):
    for level in ("low", "medium", "high", "top"):
        for r in load_dataset("Qwen/PolyMath", lang, split=level):
            i = int(r["id"].rsplit("-", 1)[1])
            if f"{level}-{i}" in skip:
                continue
            pid = f"polymath__{level}_{i:03d}"
            gold.setdefault(pid, str(r["answer"]).strip())        # the English reference is used for every language
            yield {"source_problem_id": pid, "dataset": "polymath", "topic": level, "language": lang, "ground_truth": gold[pid],
                   "problem": r["question"], "prompt": PROMPTS[lang]["math"] + r["question"] + PROMPTS[lang]["end"]}


def mmluprox(lang):
    for r in load_dataset("li-lab/MMLU-ProX-Lite", lang, split="test"):
        options = [r[f"option_{k}"] for k in range(10)]
        while options[-1] in (None, "", "nan"):          # unused slots at the end
            options.pop()
        body = r["question"].strip() + "\n\n" + "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(options))
        yield {"source_problem_id": f"mmluprox__{r['question_id']}", "dataset": "mmluprox_lite", "topic": r["category"], "language": lang,
               "ground_truth": r["answer"], "problem": body, "prompt": PROMPTS[lang]["choice"] + body + PROMPTS[lang]["end"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "benchmarks"))
    a = ap.parse_args()
    skip, gold = set(json.load(open(os.path.join(ROOT, "data", "polymath_excluded.json")))), {}
    for lang in LANGS:
        os.makedirs(os.path.join(a.out, lang), exist_ok=True)
        for name, rows in (("polymath", polymath(lang, skip, gold)), ("mmluprox_lite", mmluprox(lang))):
            rows = list(rows)
            with open(os.path.join(a.out, lang, name + ".jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            print(lang, name, len(rows))


if __name__ == "__main__":
    main()
