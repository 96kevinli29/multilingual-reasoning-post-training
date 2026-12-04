"""Download the training data from Hugging Face and write the parquet files that verl reads.

    python train/prepare_data.py sft      # data/train/sft/{train,test}.parquet     43,218 traces in six languages
    python train/prepare_data.py rl       # data/train/rl/{train,val_<lang>}.parquet  16,754 prompts + AIME-2026

The RL prompts of the paper differ from the dataset in two ways: one English sentence that asks for a
\\boxed{} answer follows the localized instruction, and the closing "Answer: $Answer" line is dropped.
"""
import os
import re
import sys

from datasets import load_dataset

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "train")
BOXED = " Please reason step by step, and put your final answer within \\boxed{}."
LANGS = ["en", "zh", "es", "fr", "ar", "ru"]


def rl_prompt(text):
    """Instruction, boxed request, problem; without the closing answer-format line."""
    instruction, body = text.split("\n\n", 1)
    head, sep, last = body.rpartition("\n\n")
    if sep and re.search(r"Answer: ?\$Answer", last):
        body = head
    return instruction + BOXED + "\n\n" + body


def verl_row(prompt, answer, lang, source, split, index):
    return {"data_source": source, "prompt": [{"role": "user", "content": prompt}], "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(answer)}, "extra_info": {"language": lang, "split": split, "index": index}}


def sft():
    d = load_dataset("96kevinli29/OpenR1-Math-Multilingual-43k")
    os.makedirs(OUT + "/sft", exist_ok=True)
    for split in d:
        d[split].to_parquet(f"{OUT}/sft/{split}.parquet")
        print(split, len(d[split]))


def rl():
    from datasets import Dataset
    os.makedirs(OUT + "/rl", exist_ok=True)
    d = load_dataset("96kevinli29/DAPO-Math-17K-Multilingual", split="train")
    rows = [verl_row(rl_prompt(r["prompt"][0]["content"]), r["reward_model"]["ground_truth"], r["language"], "dapo_math", "train", i) for i, r in enumerate(d)]
    Dataset.from_list(rows).to_parquet(OUT + "/rl/train.parquet")
    print("train", len(rows))
    for l in LANGS:
        v = load_dataset("96kevinli29/Multilingual-Math-Reasoning-Eval", l, split="aime_2026")
        rows = [verl_row(r["prompt"], r["ground_truth"], l, "aime2026_" + l, "test", i) for i, r in enumerate(v)]
        Dataset.from_list(rows).to_parquet(f"{OUT}/rl/val_{l}.parquet")
        print("validation", l, len(rows))


if __name__ == "__main__":
    {"sft": sft, "rl": rl}[sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)]()
