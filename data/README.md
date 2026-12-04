# Data in this repository

The models, the training data and the benchmark are on [Hugging Face](../README.md#download). This folder has what the tables of the paper are computed from.

| File | Contents |
|---|---|
| `metrics/*.jsonl.gz` | main evaluation, one line per response |
| `metrics/benchmarks/` | PolyMath and MMLU-ProX-Lite |
| `metrics/probe/` | the language-instruction probe |
| `rollouts/*.jsonl.gz` | 256 training responses of each RL run at step 200: `input`, `output`, `acc` |
| `rollouts_step200.csv` | their scores (`analysis/score_rollouts.py`) |
| `curves/*.csv` | training and validation curves of the nine SFT and three RL runs |
| `judge_reasoning_language.csv` | a blind LLM judge on 768 responses: in which language is the reasoning? |
| `judge_extra_languages.csv` | the same for the five additional languages |
| `translator_*.csv`, `corpus_audit.csv` | comparison of the two translators, quality of the translated training data |
| `probe/` | prompts of the probe |
| `encoding_factor.json` | tokens needed for the same text, relative to English |
| `overlap_with_rl_corpus.json`, `polymath_excluded.json` | evaluation problems that also occur in the training data |

Fields of `metrics`: `pid`, `dataset`, `lang`, `sample` identify the response; `C` correct, `L` in the language, `T` finished, `J` all three;
`limit` reached 24,576 tokens, `loop` repetition score above 0.85; `target_fraction` share of segments in the target language; `tokens` length.

Names: `released-4b`, `released-8b` (and `-extra` for the five additional languages), `sft-multilingual-4b`, `sft-multilingual-8b`, `sft-english-43k`,
`sft-english-10k`, `sft-chinese` and so on, `rl-gated` (RL-Mul), `rl-additive` (RL-Sum), `gemma-4-e4b`, `deepseek-llama-8b`.
