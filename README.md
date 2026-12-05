<div align="center">

# What Does Post-Training Change in Multilingual Reasoning?

**Models, data and code for reasoning models that think in the user's language**

AAAI 2027

[![Paper](https://img.shields.io/badge/arXiv-2609.37104-b31b1b)](https://arxiv.org/abs/2609.37104)
[![Project page](https://img.shields.io/badge/project-page-2F8A68)](https://seafill.info/multilingual-reasoning/)
[![Models](https://img.shields.io/badge/🤗-models-ffcc4d)](#download)
[![Data](https://img.shields.io/badge/🤗-data-ffcc4d)](#download)

</div>

![Where 100 non-English responses end up at each stage](assets/overview.png)

Ask an open reasoning model a math problem in French, Spanish, or Arabic and it often finds the answer, but it reasons in
English. A user who cannot read that reasoning cannot check it, learn from it, or catch an unsafe step, so the same model
serves them less fairly and less safely. We audit released models from three families in eleven languages, then follow
Qwen3-4B from release through multilingual SFT to RL and check whether each response is **correct**, **in the requested
language** and **finished**. Only then do we call it *delivered*.

| Mean of Chinese, Spanish, French, Arabic, Russian | correct | in the language | finished | **delivered** |
|---|:---:|:---:|:---:|:---:|
| Qwen3-4B, as released | 76.2% | 39.8% | 95.3% | **28.6%** |
| + multilingual SFT | 61.4% | 99.4% | 78.9% | **60.2%** |
| + RL with a language reward | 61.7% | 99.7% | 98.2% | **61.4%** |

SFT fixes the language but makes many responses loop. RL removes the loops and halves the length of the responses. If the reward
checks only correctness, the model goes back to English.

## Download

**Models**

| Model | What it is | Use it for |
|---|---|---|
| [Qwen3-4B-Multilingual-Reasoning-RL-Mul](https://huggingface.co/96kevinli29/Qwen3-4B-Multilingual-Reasoning-RL-Mul) | 4B, SFT + RL, gated reward | answering in the user's language |
| [Qwen3-4B-Multilingual-Reasoning-RL-Sum](https://huggingface.co/96kevinli29/Qwen3-4B-Multilingual-Reasoning-RL-Sum) | 4B, SFT + RL, additive reward | same, with shorter responses |
| [Qwen3-4B-Multilingual-Reasoning-SFT](https://huggingface.co/96kevinli29/Qwen3-4B-Multilingual-Reasoning-SFT) | 4B, multilingual SFT | a starting point for your own RL |
| [Qwen3-8B-Multilingual-Reasoning-SFT](https://huggingface.co/96kevinli29/Qwen3-8B-Multilingual-Reasoning-SFT) | 8B, multilingual SFT | the same at 8B |

Controls: English-only SFT on [43K](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-English-43k) and
[10K](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-English-10k) traces, and one model each for
[Chinese](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-Chinese-10k),
[Spanish](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-Spanish-10k),
[French](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-French-10k),
[Arabic](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-Arabic-10k) and
[Russian](https://huggingface.co/96kevinli29/Qwen3-4B-Math-SFT-Russian-10k).

**Data**

| Dataset | Contents |
|---|---|
| [OpenR1-Math-Multilingual-43k](https://huggingface.co/datasets/96kevinli29/OpenR1-Math-Multilingual-43k) | 43,218 long chain-of-thought solutions in six languages (trains the 4B model) |
| [OpenR1-Math-Multilingual-56k](https://huggingface.co/datasets/96kevinli29/OpenR1-Math-Multilingual-56k) | 56,307 solutions, filtered for correctness (trains the 8B model) |
| [DAPO-Math-17K-Multilingual](https://huggingface.co/datasets/96kevinli29/DAPO-Math-17K-Multilingual) | 16,754 RL prompts in six languages |
| [Multilingual-Math-Reasoning-Eval](https://huggingface.co/datasets/96kevinli29/Multilingual-Math-Reasoning-Eval) | the benchmark: 70 competition problems in eleven languages |

## Use a model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "96kevinli29/Qwen3-4B-Multilingual-Reasoning-RL-Mul"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype="auto", device_map="auto")

question = "Resuelve el siguiente problema paso a paso, razonando enteramente en español.\n\n¿Cuántos números primos hay entre 50 y 100?"
text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True)
out = model.generate(**tok(text, return_tensors="pt").to(model.device), max_new_tokens=8192, do_sample=True, temperature=0.7)
print(tok.decode(out[0], skip_special_tokens=True))          # the reasoning between <think> tags is in Spanish
```

## Evaluate your own model

```bash
git clone https://github.com/96kevinli29/multilingual-reasoning-post-training && cd multilingual-reasoning-post-training
pip install -r requirements.txt

python eval/run_eval.py --model <your model> --out results/mine               # needs a GPU and vLLM
python eval/score.py --responses results/mine --out results/mine.jsonl.gz     # correct? in the language? finished?
python eval/report.py results/mine.jsonl.gz                                   # by language, next to our models
```

Add `--languages es,fr --limit 3 --samples 2` to the first command for a quick try. The full evaluation is 70 problems in six
languages with 16 samples each and up to 24,576 tokens per response.

## Reproduce the paper

**The tables, in about two minutes and without a GPU.** [`data/metrics`](data) holds the score of each of the 144,896 responses behind
the paper.

```bash
pip install numpy
python reproduce.py            # every result table, also written to outputs/tables
python reproduce.py 1 2 S7     # only these
```

**The responses.** Run `eval/run_eval.py` and `eval/score.py` on the models above. Responses are sampled, so expect small differences.
PolyMath, MMLU-ProX-Lite and the language probe are described in [`eval/README.md`](eval/README.md).

**The models.** [`train/README.md`](train/README.md) has one script for SFT and one for the three RL runs, with the settings of the paper.

| Folder | Contents |
|---|---|
| [`reproduce.py`](reproduce.py), [`analysis/`](analysis) | from scored responses to the tables |
| [`eval/`](eval) | generate, score and report; the definitions of *correct*, *in the language* and *finished* are in [`score.py`](eval/score.py) |
| [`train/`](train) | data preparation, SFT, RL, and the [three rewards](train/reward.py) |
| [`data/`](data) | scores, RL rollouts, training curves, judge labels |

## Citation

If you use the models, the data or the benchmark, please cite:

```bibtex
@article{li2026posttraining,
  title   = {What Does Post-Training Change in Multilingual Reasoning?},
  author  = {Li, Hongyang and Li, Xiao and Wu, Caesar and Danoy, Gr{\'e}goire and Bouvry, Pascal},
  journal = {arXiv preprint arXiv:2609.37104},
  year    = {2026},
  note    = {Accepted at AAAI 2027}
}
```

Code: MIT license. Models and training data: Apache 2.0, see their cards. Built by the authors with the
[Sea-Fill Community](https://huggingface.co/SeaFill2025). Questions are welcome in the issues.
