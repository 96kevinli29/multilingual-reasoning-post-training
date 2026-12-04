"""Generate responses with vLLM for the multilingual evaluation.

    # the main evaluation: 70 problems, six languages, 16 samples each
    python eval/run_eval.py --model 96kevinli29/Qwen3-4B-Multilingual-Reasoning-RL-Mul --out results/rl-mul

    # a quick look at any model: 3 problems per set, Spanish and French, 2 samples
    python eval/run_eval.py --model Qwen/Qwen3-4B --out results/try --languages es,fr --limit 3 --samples 2

Writes <out>/per_sample_shard_000.jsonl with the full text of every response. Score it with eval/score.py.
Problems come from the Hugging Face dataset Multilingual-Math-Reasoning-Eval, or from --problems
<dir>/<language>/<set>.jsonl (the probe prompts in data/probe and the files of eval/build_benchmarks.py).
To use several nodes, start one process per node with --shard k --shards n and the same --out.
"""
import argparse
import json
import os

DATASET = "96kevinli29/Multilingual-Math-Reasoning-Eval"


def load_problems(a):
    rows = []
    for lang in a.languages.split(","):
        for name in a.sets.split(","):
            if a.problems:
                path = os.path.join(a.problems, lang, name + ".jsonl")
                d = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            else:
                from datasets import load_dataset
                d = list(load_dataset(DATASET, lang, split=name))
            rows += d[:a.limit] if a.limit else d
    return rows[a.shard::a.shards]


def think_tags(text, model):
    """Bring the reasoning of other model families into <think>...</think>, which score.py reads."""
    if "gemma-4" in model.lower():
        return text.replace("<|channel>thought\n", "<think>\n", 1).replace("<channel|>", "</think>", 1)
    if "r1-distill" in model.lower() and not text.lstrip().startswith("<think>"):
        return "<think>\n" + text            # its chat template already opens the tag in the prompt
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face name or local path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--languages", default="en,zh,es,fr,ar,ru", help="also available: is,sv,sw,ta,ur")
    ap.add_argument("--sets", default="aime_2026,amc23")
    ap.add_argument("--problems", help="local directory instead of the Hugging Face dataset")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=24576)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N problems of each set")
    ap.add_argument("--gpus", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    rows = load_problems(a)
    print(f"{len(rows)} problems x {a.samples} samples")
    import transformers
    from transformers import AutoTokenizer
    if not hasattr(transformers.Qwen2Tokenizer, "all_special_tokens_extended"):      # vLLM 0.11 with transformers 5
        transformers.Qwen2Tokenizer.all_special_tokens_extended = property(lambda t: t.all_special_tokens)
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
    llm = LLM(model=a.model, tensor_parallel_size=a.gpus, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=.9, enforce_eager=True)
    params = SamplingParams(n=a.samples, temperature=.7, top_p=.95, max_tokens=a.max_tokens, seed=a.seed,
                            skip_special_tokens="gemma-4" not in a.model.lower())   # Gemma marks its reasoning with special tokens
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"per_sample_shard_{a.shard:03d}.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r, o in zip(rows, llm.generate(prompts, params)):
            for i, s in enumerate(o.outputs):
                f.write(json.dumps({"model": a.model, "language": r["language"], "dataset": r["dataset"], "source_problem_id": r["source_problem_id"],
                                    "sample_idx": i, "new_tokens": len(s.token_ids), "finish_reason": s.finish_reason,
                                    "response": think_tags(s.text, a.model)}, ensure_ascii=False) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
