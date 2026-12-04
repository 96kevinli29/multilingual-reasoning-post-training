"""Rebuild the result tables of the paper from the scored responses in data/.

    python reproduce.py            # all tables, about a minute, no GPU
    python reproduce.py 1 2 S7     # only Table 1, Table 2 and Table S7

Prints the tables and writes them to outputs/tables/*.md. Entries are percentages.
"""
import collections
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
import stats as S  # noqa: E402
from stats import NAME, NE, SIX, at16, efficiency, failure, limit_only, load, mean, mean16, rate, within  # noqa: E402

SEED = 20260727
LANGS = [NAME[l] for l in SIX]
TABLES = {}


def table(number, title, *header):
    """Register a function that returns the rows of one table."""
    def wrap(f):
        TABLES[number] = (title, header, f)
        return f
    return wrap


def n1(v, sign=""):
    return f"{v:{sign}.1f}"


def csv_rows(name):
    return list(csv.DictReader(open(os.path.join(S.DATA, name), encoding="utf-8")))


def rollouts(run):
    """Step-200 training rollouts, written by analysis/score_rollouts.py."""
    return [{k: (v if k in ("run", "lang") else int(v)) for k, v in r.items()} for r in csv_rows("rollouts_step200.csv") if r["run"] == run]


def response_cells(by):
    return [n1(mean(by, "C")), n1(mean(by, "L")), n1(mean(by, failure))]


# ------------------------------------------------------------------ main paper
@table("1", "The main bottleneck shifts from language to termination to accuracy",
       "model", "correct C", "language L", "term. failure 1-T", "J@1", "J(8K)", "J@16", "tokens", "efficiency, % of English")
def _():
    for lab, name, eff in (("8B released", "released-8b", 1), ("8B + multilingual SFT", "sft-multilingual-8b", 1), ("4B released", "released-4b", 1),
                           ("4B + multilingual SFT", "sft-multilingual-4b", 1), ("4B + English-only SFT", "sft-english-43k", 0),
                           ("4B + RL, correctness only (training rollouts)", None, 0), ("4B + RL, additive", "rl-additive", 1), ("4B + RL, gated", "rl-gated", 1)):
        if name is None:
            q = rollouts("correctness")
            yield [lab, n1(rate(q, "C")), n1(rate(q, "L")), n1(rate(q, failure)), n1(rate(q, "J")), "-", "-", f"{np.mean([r['tokens'] for r in q]) / 1000:.1f}K", "-"]
            continue
        by = load(name)
        yield [lab] + response_cells(by) + [n1(mean(by, "J")), n1(mean(by, within(8192))), n1(mean16(by, "J")), f"{S.tokens(by) / 1000:.1f}K",
                                            f"{np.mean([efficiency(by, l) for l in NE]):.0f}" if eff else "-"]


BENCH = (("4B released", "released-4b"), ("8B released", "released-8b"), ("Gemma-4-E4B", "gemma-4-e4b"), ("DeepSeek-R1-Distill-Llama-8B", "deepseek-llama-8b"),
         ("4B + multilingual SFT", "sft-multilingual-4b"), ("4B + English-only SFT", "sft-english-43k"), ("4B + RL, additive", "rl-additive"), ("4B + RL, gated", "rl-gated"))


@table("2", "The same pattern recurs on PolyMath (first five columns) and MMLU-ProX-Lite (last five)",
       "model", *(["C", "L", "1-T", "J", "J(8K)"] * 2))
def _():
    for lab, name in BENCH:
        c = []
        for ds in ("polymath", "mmluprox_lite"):
            by = load("benchmarks/" + name, ds)
            c += response_cells(by) + [n1(mean(by, "J")), n1(mean(by, within(8192)))]
        yield [lab] + c


# ------------------------------------------------------------------ appendix
def difficulty():
    by = load("released-4b")
    return 100 * np.corrcoef([list(S.per_problem(by[l], "C").values()) for l in SIX])


@table("S1", "The same problems are hard in every language (Pearson correlation x 100)", "", *LANGS)
def _():
    m = difficulty()
    for i, l in enumerate(SIX):
        yield [NAME[l]] + ["-" if i == k else f"{m[i, k]:.0f}" for k in range(6)]


def overlap():
    bad = set(json.load(open(os.path.join(S.DATA, "overlap_with_rl_corpus.json"))))
    return {n: (mean16(load(n), "J"), mean16(load(n), "J", keep=lambda p: p not in bad)) for n in ("released-4b", "sft-multilingual-4b", "rl-additive", "rl-gated")}


@table("S2", "Removing problems that overlap with the RL corpus", "model", "all 70 problems", "56 without overlap", "change", "change beyond SFT")
def _():
    v = overlap()
    base = v["sft-multilingual-4b"][1] - v["sft-multilingual-4b"][0]
    for lab, n in (("4B released", "released-4b"), ("+ multilingual SFT", "sft-multilingual-4b"), ("+ additive RL", "rl-additive"), ("+ gated RL", "rl-gated")):
        a, b = v[n]
        yield [lab, n1(a), n1(b), f"{b - a:+.1f}", f"{b - a - base:+.1f}" if n.startswith("rl") else "-"]


@table("S3", "Qwen3-14B translates mathematics more faithfully than Hunyuan-MT-7B",
       "language", "translator", "answer kept", "numbers kept", "LaTeX intact", "truncated", "faithfulness (1-5)")
def _():
    mech = {(r["lang"], r["arm"]): r for r in csv_rows("translator_mechanical.csv")}
    judge = {r["lang"]: r for r in csv_rows("translator_judge.csv")}
    for l in NE:
        for arm, lab, k in (("qwen14b", "Qwen3-14B", "qwen_faithful"), ("hunyuan", "Hunyuan-MT-7B", "huny_faithful")):
            yield [NAME[l], lab] + [n1(100 * float(mech[l, arm][c])) for c in ("boxed", "digit", "latex", "trunc")] + [f"{float(judge[l][k]):.2f}"]


def corpus_audit(corpus):
    d = collections.defaultdict(list)
    for r in csv_rows("corpus_audit.csv"):
        if r["corpus"] == corpus:
            d[r["lang"]].append(r)
    return {l: {k: np.mean([float(r[k]) for r in q if r[k] != ""]) for k in ("coherence", "fidelity", "has_answer", "math_intact", "little_english")}
            for l, q in d.items()}


@table("S4", "Quality of the 4B multilingual corpus", "language", "coherence (1-5)", "language fidelity (1-5)", "has an answer", "mathematics intact", "little or no English left")
def _():
    d = corpus_audit("4b-multilingual")
    for l in NE:
        yield [NAME[l], f"{d[l]['coherence']:.2f}", f"{d[l]['fidelity']:.2f}"] + [n1(100 * d[l][k]) for k in ("has_answer", "math_intact", "little_english")]
    e = corpus_audit("english-source")["en"]
    yield ["English (untranslated)", f"{e['coherence']:.2f}", "-", n1(100 * e["has_answer"]), n1(100 * e["math_intact"]), "-"]


@table("S7", "J@16 for every model", "model", *LANGS, "non-English mean J@16", "non-English mean C@16")
def _():
    for lab, n in [("4B released", "released-4b"), ("4B + multilingual SFT", "sft-multilingual-4b"), ("+ additive RL", "rl-additive"), ("+ gated RL", "rl-gated"),
                   ("8B released", "released-8b"), ("8B + multilingual SFT", "sft-multilingual-8b"), ("4B + English-only SFT (9.8K)", "sft-english-10k"),
                   ("4B + English-only SFT (43K, matched)", "sft-english-43k")] + [(f"4B + {NAME[l]}-only SFT", "sft-" + NAME[l].lower()) for l in NE]:
        by = load(n)
        yield [lab] + [n1(at16(by, l, "J")) if l in by else "-" for l in SIX] + ([n1(mean16(by, "J")), n1(mean16(by, "C"))] if len(by) == 6 else ["-", "-"])


@table("S8", "Released models in eleven languages, with 95% intervals over problems",
       "model", "language", "C@16", "J@16", "L", "1-T", "limit, no loop", "looping", "tokens")
def _():
    for lab, name in (("Qwen3-4B", "released-4b"), ("Qwen3-8B", "released-8b")):
        rng = np.random.default_rng(SEED - 1)
        for l in SIX + S.EXTRA:
            q, c = load(name if l in SIX else name + "-extra")[l], []
            for k in "CJ":
                hit = [100.0 * (v > 0) for v in S.per_problem(q, k).values()]
                lo, hi = np.percentile(S.bootstrap(hit, rng), [2.5, 97.5])
                c.append(f"{np.mean(hit):.1f} [{lo:.1f}, {hi:.1f}]")
            yield [lab, NAME[l]] + c + [n1(rate(q, "L")), n1(rate(q, failure)), n1(rate(q, limit_only)), n1(rate(q, "loop")), f"{np.mean([r['tokens'] for r in q]):,.0f}"]


@table("S9", "In five further languages, released models reason in English (L from langid; last three columns from a blind LLM judge)",
       "model", "language", "C@16", "J@16", "L", "in English", "in target", "target share")
def _():
    judge = collections.defaultdict(list)
    for r in csv_rows("judge_extra_languages.csv"):
        judge[r["model"], r["lang"]].append(r)
    for lab, name in (("Qwen3-4B", "released-4b"), ("Qwen3-8B", "released-8b")):
        by = load(name + "-extra")
        for l in S.EXTRA:
            q = judge[name, l]
            yield [lab, NAME[l], n1(at16(by, l, "C")), n1(at16(by, l, "J")), n1(rate(by[l], "L")), n1(rate(q, lambda r: r["label"] == "english")),
                   n1(rate(q, lambda r: r["label"] == "target")), n1(100 * np.mean([float(r["target_fraction"]) for r in q if r["target_fraction"]]))]


@table("S10", "Released models of four kinds on the 70-problem evaluation", "model", "English C", "non-English C", "L", "1-T", "J@1", "J@16")
def _():
    for lab, name in (("Qwen3-4B", "released-4b"), ("Qwen3-8B", "released-8b"), ("Gemma-4-E4B", "gemma-4-e4b"), ("DeepSeek-R1-Distill-Llama-8B", "deepseek-llama-8b")):
        by = load(name)
        yield [lab, n1(rate(by["en"], "C"))] + response_cells(by) + [n1(mean(by, "J")), n1(mean16(by, "J"))]


@table("S11", "Change from the released model, in points (* significant after Holm correction over the five languages)",
       "comparison", "language", "J@1", "C", "1-T", "looping", "limit, no loop")
def _():
    split = np.random.default_rng(SEED)
    for lab, a, b in (("4B -> multilingual SFT", "released-4b", "sft-multilingual-4b"), ("8B -> multilingual SFT", "released-8b", "sft-multilingual-8b"),
                      ("4B -> English-only SFT (9.8K)", "released-4b", "sft-english-10k")):
        A, B, col = load(a), load(b), []
        for key in ("J", "C", failure, "loop", limit_only):
            part = key in ("loop", limit_only)
            r = [S.paired(B[l], A[l], key, split if part else np.random.default_rng(20260720)) for l in SIX]
            sig = [False] + S.holm([max(x[3], 1 / 2000) if part else x[3] for x in r[1:]])
            col.append(([x[0] for x in r], sig))
        for i, l in enumerate(SIX):
            yield [lab, NAME[l]] + [n1(v[i], "+") + "*" * int(s[i]) for v, s in col]
        yield [lab, "non-English mean"] + [n1(np.mean(v[1:]), "+") for v, _ in col]


SFTS = (("4B released", "-", "released-4b"), ("Multilingual SFT", "43,218", "sft-multilingual-4b"), ("English-only SFT", "9,800", "sft-english-10k"),
        ("English-only SFT, matched", "43,218", "sft-english-43k"))


def correct_given_lt(rows):
    return rate([r for r in rows if r["L"] and r["T"]], "C")


@table("S12", "English-only SFT loses as much accuracy as multilingual SFT", "model", "traces", "English C given L,T", "English 1-T", "English J@1",
       "non-English L", "non-English 1-T", "non-English J@1")
def _():
    for lab, n, name in SFTS:
        by = load(name)
        yield [lab, n, n1(correct_given_lt(by["en"])), n1(rate(by["en"], failure)), n1(rate(by["en"], "J")), n1(mean(by, "L")), n1(mean(by, failure)), n1(mean(by, "J"))]


@table("S13", "Termination failure follows the language of the reasoning", "1-T", *LANGS)
def _():
    for lab, _n, name in SFTS:
        yield [lab] + [n1(rate(load(name)[l], failure)) for l in SIX]
    yield ["tokens per text, relative to English"] + [f"{S.FACTOR[l]:.3f}" for l in SIX]


@table("S14", "Only rewards with a language term keep the target language", "measured on", "reward", "C", "L", "1-T", "J")
def _():
    for lab, run in (("correctness only", "correctness"), ("additive", "additive"), ("gated", "gated")):
        q = rollouts(run)
        yield ["training rollouts", lab, n1(rate(q, "C")), n1(rate(q, "L")), n1(rate(q, failure)), n1(rate(q, "J"))]
    for lab, name in (("additive", "rl-additive"), ("gated", "rl-gated")):
        by = load(name)
        yield ["held-out evaluation", lab] + response_cells(by) + [n1(mean(by, "J"))]


@table("S15", "RL helps most at small token limits (J within B tokens)", "model", "2K", "4K", "8K", "12K", "16K", "24K")
def _():
    for lab, n in (("Multilingual SFT", "sft-multilingual-4b"), ("Additive RL", "rl-additive"), ("Gated RL", "rl-gated")):
        yield [lab] + [n1(mean(load(n), within(b * 1024))) for b in (2, 4, 8, 12, 16, 24)]


@table("S16", "J by language on PolyMath (first six columns) and MMLU-ProX-Lite (last six)", "model", *(SIX * 2))
def _():
    for lab, name in BENCH:
        yield [lab] + [n1(rate(load("benchmarks/" + name, ds)[l], "J")) for ds in ("polymath", "mmluprox_lite") for l in SIX]


def benchmark_gain(name, ds, key, seed=0):
    """Gain of an RL model over SFT in non-English J, with a 95% bootstrap interval over problems."""
    a, b = ({p: np.mean([S.per_problem(load("benchmarks/" + m, ds)[l], key)[p] for l in NE]) for p in S.per_problem(load("benchmarks/" + m, ds)["zh"], key)}
            for m in (name, "sft-multilingual-4b"))
    d = np.array([100 * (a[p] - b[p]) for p in a])
    lo, hi = np.percentile(S.bootstrap(d, np.random.default_rng(seed)), [2.5, 97.5])
    return d.mean(), lo, hi


@table("S17", "Gain of RL over SFT in non-English J, in points", "model", "PolyMath, full limit", "PolyMath, 8K", "MMLU-ProX-Lite, full limit", "MMLU-ProX-Lite, 8K")
def _():
    for lab, n in (("Additive RL", "rl-additive"), ("Gated RL", "rl-gated")):
        yield [lab] + ["{:+.1f} [{:.1f}, {:.1f}]".format(*benchmark_gain(n, ds, k)) for ds in ("polymath", "mmluprox_lite") for k in ("J", within(8192))]


@table("S18", "Share of responses that reason in X", "problem", "asked for", "model", *[NAME[l] for l in NE])
def _():
    for prob, ask, suffix in (("in X", "X", None), ("English", "X", "to-x"), ("in X", "English", "to-english")):
        for lab, p, m in (("4B released", "released", "released-4b"), ("Multilingual SFT", "sft", "sft-multilingual-4b"),
                          ("Additive RL", "rl-additive", "rl-additive"), ("Gated RL", "rl-gated", "rl-gated")):
            by = load(f"probe/{p}-{suffix}" if suffix else m)
            yield [prob, ask, lab] + [n1(rate(by[l], "L")) for l in NE]


CHAIN = (("4B released", "released-4b"), ("4B + multilingual SFT", "sft-multilingual-4b"), ("+ additive RL", "rl-additive"), ("+ gated RL", "rl-gated"),
         ("8B released", "released-8b"), ("8B + multilingual SFT", "sft-multilingual-8b"))


@table("S19", "The efficiency gap comes mainly from failed attempts (% of the same model's English)",
       "model", "all attempts, adjusted", "all attempts, raw", "delivered only, adjusted", "delivered only, raw", "token yield")
def _():
    for lab, name in CHAIN:
        by = load(name)
        m = lambda size, d: f"{np.mean([efficiency(by, l, size, d) for l in NE]):.0f}"
        every = all(any(r["J"] for r in by[l]) for l in NE)
        yield [lab, m(S.adjusted, 0), m(S.raw, 0)] + ([m(S.adjusted, 1), m(S.raw, 1)] if every else ["-", "-"]) + [f"{S.relative_yield(by):.0f}"]


@table("S20", "Efficiency by language, adjusted (raw), % of the same model's English", "model", "tokens counted", *[NAME[l] for l in NE])
def _():
    for lab, name in CHAIN:
        by = load(name)
        for d, t in ((0, "all attempts"), (1, "delivered only")):
            c = []
            for l in NE:
                n = sum(r["J"] for r in by[l])
                c.append("-" if d and not n else "too few" if d and n < 20 else f"{efficiency(by, l, S.adjusted, d):.0f} ({efficiency(by, l, S.raw, d):.0f})")
            yield [lab, t] + c


@table("S21", "Token yield: share of generated tokens that belong to delivered solutions", "model", *LANGS)
def _():
    for lab, name in CHAIN:
        yield [lab] + [n1(S.token_yield(load(name)[l])) for l in SIX]


def build(number):
    title, header, f = TABLES[number]
    return title, list(header), list(f())


def markdown(number, title, header, rows):
    line = lambda c: "| " + " | ".join(c) + " |"
    return "\n".join([f"### Table {number}. {title}", "", line(header), "|" + "---|" * len(header)] + [line(r) for r in rows]) + "\n"


def main():
    out = os.path.join(S.ROOT, "outputs", "tables")
    os.makedirs(out, exist_ok=True)
    for k in sys.argv[1:] or TABLES:
        if k not in TABLES:
            sys.exit(f"no Table {k}; choose from {', '.join(TABLES)} (S5 and S6 list training settings, see train/)")
        md = markdown(k, *build(k))
        print(md)
        open(os.path.join(out, f"table_{k}.md"), "w", encoding="utf-8").write(md)
    print("written to", out)


if __name__ == "__main__":
    main()
