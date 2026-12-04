# Evaluation

A response is **delivered** (J) if it is correct (C), in the requested language (L) and finished (T). All three are decided for each
response by [`score.py`](score.py).

| | A response counts when |
|---|---|
| **C** correct | the last `\boxed{}` answer, or the text after the last answer marker, matches the reference ([math_verify](https://github.com/huggingface/Math-Verify)) |
| **L** in the language | at least half of up to 60 segments of the visible reasoning are in the target language ([langid](https://github.com/saffsd/langid.py)) |
| **T** finished | it ends before 24,576 tokens and does not loop (repetition score at most 0.85) |

## The main evaluation

```bash
python eval/run_eval.py --model 96kevinli29/Qwen3-4B-Multilingual-Reasoning-RL-Mul --out results/rl-mul
python eval/score.py --responses results/rl-mul --out results/rl-mul.jsonl.gz
python eval/report.py results/rl-mul.jsonl.gz
```

For the five additional languages add `--languages is,sv,sw,ta,ur` to the first command and `--eleven` to the second.

## PolyMath and MMLU-ProX-Lite

```bash
python eval/build_benchmarks.py       # downloads both and writes data/benchmarks
python eval/run_eval.py --model <model> --out results/bench --problems data/benchmarks --sets polymath,mmluprox_lite --samples 1
python eval/score.py --responses results/bench --problems data/benchmarks --out results/bench.jsonl.gz
```

## Does the model follow an instruction to switch languages?

[`data/probe`](../data/probe) has 30 problems per language in two versions: `to-x` states an English problem and asks, in English, for
reasoning in another language; `to-english` states the problem in another language and asks, in that language, for English reasoning.

```bash
python eval/run_eval.py --model <model> --out results/to-x --problems data/probe/to-x --samples 4
python eval/score.py --responses results/to-x --problems data/probe/to-x --out results/to-x.jsonl.gz
```

`L` is the share of responses that reason in the language of the folder: Spanish for `es/`, in both versions.

## Versions used for the paper

Qwen3 models: vLLM 0.11.2, transformers 5.9.0, torch 2.9.0. Gemma-4 and DeepSeek-R1-Distill-Llama: vLLM 0.32.0, transformers 5.19.0, torch 2.13.0.
