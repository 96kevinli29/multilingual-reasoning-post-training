"""Score generated responses: correct (C), in the target language (L), terminated (T), delivered (J).

    J = C and L and T, decided per response.

C  the last \\boxed{...}, or the text after the last localized answer marker, verified against the
   reference with math_verify. MMLU-ProX answers are compared by option letter. No answer -> 0.
L  the visible <think> block without mathematics is split into sentence-like segments (at most 60,
   evenly sampled). langid labels each segment; L = 1 if at least half are in the target language.
T  the response ended before the token limit and its repetition score is at most 0.85.

Input   a directory with per_sample_shard_*.jsonl files written by run_eval.py
Output  one JSON line per response (no text), as in data/metrics

    python eval/score.py --responses results/my-model --out my-model.jsonl.gz
"""
import argparse
import glob
import gzip
import json
import os
import re
import sys
import zlib
from multiprocessing import Pool

import langid
from math_verify import parse, verify

SIX = ["en", "zh", "es", "fr", "ar", "ru"]
ELEVEN = SIX + ["is", "sv", "sw", "ta", "ur"]
L_THRESHOLD, LOOP_THRESHOLD = 0.5, 0.85

ANSWER_MARKERS = re.compile(
    r"(?:answer|final\s+answer|result)\s*[:：]|"
    r"(?:答案|最终答案|结果)\s*[:：]?\s*(?:是|为)?|"
    r"(?:respuesta(?:\s+final)?|resultado)\s*[:：]|"
    r"(?:r[ée]ponse(?:\s+finale)?|r[ée]sultat)\s*[:：]|"
    r"(?:الجواب|الإجابة|النتيجة)\s*[:：]?|"
    r"(?:ответ|итог|результат)\s*[:：]", re.I)
THINK = re.compile(r"<think>(.*?)</think>", re.S)
MATH = re.compile(r"(\$[^$]*\$|\\\[[^\]]*\\\]|\\\([^)]*\\\)|\\[a-zA-Z]+|[0-9]+)")


def final_answer(text):
    """Last brace-matched \\boxed{...}; otherwise the text after the last answer marker."""
    i = text.rfind("\\boxed")
    if i != -1 and (i := text.find("{", i)) != -1:
        depth = 0
        for j in range(i, min(len(text), i + 400)):
            depth += (text[j] == "{") - (text[j] == "}")
            if depth == 0:
                return text[i + 1:j].strip()
    last = None
    for m in ANSWER_MARKERS.finditer(text):
        tail = text[m.end():m.end() + 120].split("\n")[0].strip()
        last = tail or last
    return last


def option_letter(ans):
    """Option letter A-J of a multiple-choice answer, or None."""
    if ans is None:
        return None
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", ans)
    a = re.sub(r"[*_`$]", "", a).strip()
    a = re.sub(r"^(?:option|choice|选项|答案)\s*[:：]?\s*", "", a, flags=re.I).strip()
    m = (re.fullmatch(r"\(?\s*([A-J])\s*\)?\.?", a) or re.match(r"\(?([A-J])[\.\):：]", a)
         or re.match(r"([A-J])\s+[\(\[（0-9]", a) or re.search(r"\(([A-J])\)", a))
    return m.group(1) if m else None


def correct(ans, gold, dataset):
    if ans is None or gold is None:
        return 0
    if dataset == "mmluprox_lite":
        return int(option_letter(ans) == gold)
    try:
        return int(bool(verify(parse(str(gold)), parse(ans))))
    except Exception:
        return 0


def reasoning(text):
    m = THINK.search(text)
    if m:
        return m.group(1)
    return text.split("<think>", 1)[1] if "<think>" in text else text


def target_fraction(text, lang):
    t = MATH.sub(" ", reasoning(text))
    seg = [s.strip() for s in re.split(r"[.!?\n。！？]+", t) if len(s.strip()) > 12]
    if len(seg) > 60:
        step = len(seg) / 60
        seg = [seg[int(i * step)] for i in range(60)]
    if not seg:
        return None
    return round(sum(langid.classify(s)[0] == lang for s in seg) / len(seg), 4)


def repetition(text):
    raw = text.encode("utf-8")
    return round(max(0.0, 1 - len(zlib.compress(raw)) / len(raw)), 3) if len(raw) >= 80 else 0.0


def score(r, gold):
    text = r.get("response") or ""
    ans = final_answer(text)
    c = correct(ans, gold.get(r["source_problem_id"]), r["dataset"])
    frac = target_fraction(text, r["language"])
    rep = repetition(text)
    limit, loop = int(r["finish_reason"] == "length"), int(rep > LOOP_THRESHOLD)
    ok_l, ok_t = int(frac is not None and frac >= L_THRESHOLD), int(not limit and not loop)
    return {"pid": r["source_problem_id"], "dataset": r["dataset"], "lang": r["language"], "sample": r["sample_idx"],
            "C": c, "L": ok_l, "T": ok_t, "J": int(c and ok_l and ok_t), "limit": limit, "loop": loop,
            "target_fraction": frac, "repetition": rep, "tokens": r["new_tokens"]}


_GOLD = None


def _init(gold, langs):
    global _GOLD
    _GOLD = gold
    langid.set_languages(langs)


def _one(line):
    return score(json.loads(line), _GOLD)


def load_gold(root=None):
    """Reference answers {problem id: answer}; they are the same in every language."""
    if root is None:
        from datasets import load_dataset
        return {r["source_problem_id"]: r["ground_truth"] for s in ("aime_2026", "amc23")
                for r in load_dataset("96kevinli29/Multilingual-Math-Reasoning-Eval", "en", split=s)}
    files = sorted(glob.glob(os.path.join(root, "en", "*.jsonl")))
    if not files:
        sys.exit(f"no reference answers in {root}/en")
    return {r["source_problem_id"]: r["ground_truth"] for f in files for r in map(json.loads, open(f, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--problems", help="directory with the reference answers; default: the Hugging Face dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--eleven", action="store_true", help="let langid choose among all eleven languages")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    gold = load_gold(a.problems)
    lines = [l for f in sorted(glob.glob(os.path.join(a.responses, "per_sample_shard_*.jsonl")))
             for l in open(f, encoding="utf-8") if l.strip()]
    if not lines:
        sys.exit(f"no per_sample_shard_*.jsonl in {a.responses}")
    with Pool(a.workers, _init, (gold, ELEVEN if a.eleven else SIX)) as p:
        rows = p.map(_one, lines, chunksize=32)
    rows.sort(key=lambda r: (r["dataset"], r["lang"], r["pid"], r["sample"]))
    op = gzip.open if a.out.endswith(".gz") else open
    with op(a.out, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    n = len(rows)
    print(f"{a.out}: {n} responses  C {sum(r['C'] for r in rows) / n:.1%}  L {sum(r['L'] for r in rows) / n:.1%}  "
          f"T {sum(r['T'] for r in rows) / n:.1%}  J {sum(r['J'] for r in rows) / n:.1%}")


if __name__ == "__main__":
    main()
