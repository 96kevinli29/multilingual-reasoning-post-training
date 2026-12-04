# Training

Both stages use [verl](https://github.com/volcengine/verl). The scripts contain the settings of the paper; you only choose the data and the reward.
If you just need the models, [download them](../README.md#download).

## 1. Multilingual SFT

```bash
python train/prepare_data.py sft      # 43,218 traces in six languages
bash train/sft.sh                     # 16 GPUs (A100 40 GB); the paper uses the checkpoint after epoch 2
```

| Model of the paper | Data | Change |
|---|---|---|
| Qwen3-4B, multilingual | OpenR1-Math-Multilingual-43k | defaults |
| Qwen3-8B, multilingual | OpenR1-Math-Multilingual-56k | `MODEL=Qwen/Qwen3-8B EPOCHS=2 SAVE_FREQ=3519`, checkpoint after epoch 1 |
| Qwen3-4B, English-only 43K | the same 43,218 problems in English, from OpenR1-Math (not a separate dataset) | defaults |
| Qwen3-4B, single language | 9,179 to 9,800 traces of one language (not a separate dataset) | `GPUS=4` (batch 4), checkpoint after epoch 1 |

`keep_think.py` matters: with the stock chat template, verl removes the `<think>` block of the training examples and the model learns only the
final answers.

## 2. RL with one of three rewards

```bash
python train/prepare_data.py rl       # 16,754 prompts; validation on AIME-2026 in six languages
export LID_MODEL_PATH=/path/to/lid.176.bin      # https://fasttext.cc/docs/en/language-identification.html
bash train/rl.sh gated                # or: additive, correctness. 8 GPUs, 200 steps
```

| | Reward | What happens |
|---|---|---|
| `correctness` | `C` | loops disappear, but the model returns to English |
| `additive` | `0.7 C + 0.3 l` | loops disappear, the language stays |
| `gated` | `C (0.7 + 0.3 l)` | loops disappear, the language stays |

`C` is 1 for a correct answer and `l` is the share of the response in the language of the prompt. Both are in [`reward.py`](reward.py), which
gives the same correctness and language scores as the code of the paper on the 768 step-200 rollouts in [`data/rollouts`](../data/rollouts).

The RL runs of the paper used our copy of verl with FSDP and vLLM 0.11.0. `sft.sh` and `rl.sh` state the same settings for public verl. verl 0.8.0.dev
(commit 3bbdece) accepts all options; we have not repeated the full runs with these scripts.

Training and validation curves of all runs are in [`data/curves`](../data/curves).
