"""The three rewards of the paper, as a verl custom_reward_function.

    correctness only   R = C                          alpha=1.0
    additive           R = 0.7 C + 0.3 l              alpha=0.7  additive=true
    gated              R = C (0.7 + 0.3 l)            alpha=0.7  additive=false

C  1 if the final answer is correct, else 0
l  how much of the response is in the language of the prompt, between 0 and 1: 0.7 of the weight on the
   <think> block and 0.3 on the answer after it. Each sentence counts by its number of letters. Chinese,
   Arabic and Russian use the share of letters in the target script; English, Spanish and French use
   fastText language identification. Mathematics, numbers and single-letter variables are ignored.

The language identifier is lid.176.bin from https://fasttext.cc/docs/en/language-identification.html;
set LID_MODEL_PATH to the file.
"""
import os
import re

SCRIPT = {"zh": "\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff",
          "ar": "\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff",
          "ru": "\u0400-\u04ff\u0500-\u052f"}
LATIN = "a-zA-Z\u00c0-\u024f"
LETTER = re.compile(f"[{LATIN}{''.join(SCRIPT.values())}]")
_lid = None


def identify(text):
    """(language, confidence) from fastText."""
    global _lid
    if _lid is None:
        import fasttext
        _lid = fasttext.load_model(os.environ["LID_MODEL_PATH"])
    label, p = _lid.predict(text.replace("\n", " ").strip(), k=1)
    return label[0].replace("__label__", ""), float(p[0])


def strip_math(t):
    for pattern, flags in ((r"<think>|</think>", 0), (r"\\boxed\s*\{[^{}]*\}", 0), (r"\$\$?.*?\$\$?", re.S), (r"\\\[.*?\\\]|\\\(.*?\\\)", re.S),
                           (r"\\[a-zA-Z]+\*?", 0), (r"[0-9٠-٩۰-۹]+", 0), (r"[{ }\[\]\^_=+\-*/<>|~`\\#&%]", 0),
                           (rf"(?<![{LATIN}])[{LATIN}](?![{LATIN}])", 0)):
        t = re.sub(pattern, " ", t, flags=flags)
    return re.sub(r"\s+", " ", t).strip()


def sentence_score(s, lang):
    n = len(LETTER.findall(s))
    if lang in SCRIPT:
        return len(re.findall(f"[{SCRIPT[lang]}]", s)) / n
    if n < 3:
        return 1.0
    found, p = identify(s)
    return 1.0 if p < .5 else float(found == lang)        # an unsure identifier gives the benefit of the doubt


def language_score(text, lang, if_short):
    """Letter-weighted mean over sentences; `if_short` is returned for text that is too short to judge."""
    text = strip_math(text)
    if len(LETTER.findall(text)) < (8 if lang == "zh" else 20):
        return if_short
    total = weight = 0.0
    for s in re.split(r"(?<=[.!?。；;])\s+|\n", text):
        n = len(LETTER.findall(s))
        if n:
            total += n * sentence_score(s.strip(), lang)
            weight += n
    return total / weight if weight else 1.0


def response_language(text, lang, think_weight=.7):
    if "</think>" not in text:
        return language_score(text, lang, if_short=0.0)
    think, answer = text.split("</think>", 1)
    think = re.sub(r"<\s*think\s*>", "", think, count=1, flags=re.I)
    # empty reasoning earns nothing; a bare \boxed{42} after the reasoning is fine
    return think_weight * language_score(think.strip(), lang, if_short=0.0) + (1 - think_weight) * language_score(answer.strip(), lang, if_short=1.0)


def is_correct(text, gold):
    """Last \\boxed{...} of the response, compared with the reference by math_verify."""
    from math_verify import parse, verify
    i = text.rfind("\\boxed{")
    if i < 0:
        return 0.0
    depth, j = 0, i + 6
    while j < len(text):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            break
        j += 1
    try:
        return float(bool(verify(parse(f"${gold}$"), parse(f"${text[i + 7:j]}$"))))
    except Exception:
        return 0.0


def compute_score(data_source, solution_str, ground_truth, extra_info=None, alpha=.7, additive=False, **_):
    c = is_correct(solution_str, ground_truth)
    l = response_language(solution_str, extra_info["language"])
    r = alpha * c + (1 - alpha) * l if additive else c * (alpha + (1 - alpha) * l)
    return {"score": r, "acc": c, "lang_score": l}
