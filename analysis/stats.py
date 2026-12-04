"""Load the scored responses and compute the quantities reported in the paper.

Each file in data/metrics holds one JSON line per generated response:
pid, dataset, lang, sample, C, L, T, J, limit, loop, target_fraction, repetition, tokens.
All rates are returned in percent.
"""
import collections
import functools
import gzip
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SIX = ["en", "zh", "es", "fr", "ar", "ru"]
NE = SIX[1:]
EXTRA = ["is", "sv", "sw", "ta", "ur"]
NAME = {"en": "English", "zh": "Chinese", "es": "Spanish", "fr": "French", "ar": "Arabic", "ru": "Russian",
        "is": "Icelandic", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil", "ur": "Urdu"}
# tokens needed for the same problem text, relative to English (Qwen3 tokenizer; data/encoding_factor.json)
FACTOR = json.load(open(os.path.join(DATA, "encoding_factor.json")))
FULL = 24576


@functools.lru_cache(None)
def load(name, dataset=None):
    """{language: [rows]} for data/metrics/<name>.jsonl.gz, sorted by problem and sample."""
    by = collections.defaultdict(list)
    with gzip.open(os.path.join(DATA, "metrics", name + ".jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if dataset is None or r["dataset"] == dataset:
                by[r["lang"]].append(r)
    return dict(by)


def rate(rows, key):
    f = key if callable(key) else (lambda r: r[key])
    return 100 * sum(bool(f(r)) for r in rows) / len(rows)


def mean(by, key, langs=NE):
    """Mean over languages of the per-language rate."""
    return sum(rate(by[l], key) for l in langs) / len(langs)


def at16(by, lang, key, keep=lambda pid: True):
    """Share of problems with at least one success in 16 samples (the unbiased pass@16 for K=16)."""
    hit = collections.defaultdict(bool)
    for r in by[lang]:
        if keep(r["pid"]):
            hit[r["pid"]] |= bool(r[key])
    return 100 * sum(hit.values()) / len(hit)


def mean16(by, key, langs=NE, keep=lambda pid: True):
    return sum(at16(by, l, key, keep) for l in langs) / len(langs)


def within(limit):
    return lambda r: r["J"] and r["tokens"] <= limit


def failure(r):
    return not r["T"]


def limit_only(r):
    return r["limit"] and not r["loop"]


def tokens(by, langs=NE):
    return sum(np.mean([r["tokens"] for r in by[l]]) for l in langs) / len(langs)


# ------------------------------------------------------------------ efficiency
def adjusted(r):
    """Token count divided by the encoding factor when the response is in the target language."""
    return r["tokens"] / FACTOR[r["lang"]] if r["L"] else float(r["tokens"])


def raw(r):
    return float(r["tokens"])


def per_token(rows, size, delivered_only=False):
    used = [size(r) for r in rows if r["J"] or not delivered_only]
    return sum(r["J"] for r in rows) / sum(used) if used else 0.0


def efficiency(by, lang, size=adjusted, delivered_only=False):
    """Delivered solutions per token, as a percentage of the same model's English."""
    return 100 * per_token(by[lang], size, delivered_only) / per_token(by["en"], size, delivered_only)


def token_yield(rows):
    return 100 * sum(r["tokens"] for r in rows if r["J"]) / sum(r["tokens"] for r in rows)


def relative_yield(by):
    ne = [r for l in NE for r in by[l]]
    return 100 * token_yield(ne) / token_yield(by["en"])


def lengths(by, lang, size):
    d = collections.defaultdict(list)
    for r in by[lang]:
        if r["J"]:
            d[r["pid"]].append(size(r))
    return d


def same_problem_efficiency(by, lang, size=adjusted):
    """Delivered length in English over delivered length in `lang`, on problems delivered in both."""
    a, b = lengths(by, lang, size), lengths(by, "en", size)
    both = set(a) & set(b)
    return 100 * sum(np.mean(b[p]) for p in both) / sum(np.mean(a[p]) for p in both)


def length_ratio(by, lang, size=adjusted):
    """Per-problem ratio of median delivered lengths (lang / English), on problems delivered in both."""
    a, b = lengths(by, lang, size), lengths(by, "en", size)
    return np.array([np.median(a[p]) / np.median(b[p]) for p in sorted(set(a) & set(b))])


# ------------------------------------------------------------------ uncertainty: the unit is the problem
def per_problem(rows, key):
    f = key if callable(key) else (lambda r: r[key])
    d = collections.defaultdict(list)
    for r in rows:
        d[r["pid"]].append(float(bool(f(r))))
    return {p: np.mean(v) for p, v in sorted(d.items())}


def bootstrap(values, rng, n=2000):
    values = np.asarray(values, dtype=float)
    draws = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return draws


def paired(child, parent, key, rng):
    """Mean paired difference in points, 95% interval and two-sided bootstrap p-value."""
    a, b = per_problem(child, key), per_problem(parent, key)
    d = np.array([100 * (a[p] - b[p]) for p in a])
    draws = bootstrap(d, rng)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return d.mean(), lo, hi, min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))


def holm(p, alpha=.05):
    order, run, out = np.argsort(p), 0.0, [False] * len(p)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        out[i] = run < alpha
    return out
