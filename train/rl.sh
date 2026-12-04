#!/bin/bash
# PPO from the multilingual SFT model with one of the three rewards of the paper. One node with 8 GPUs.
#
#   python train/prepare_data.py rl
#   export LID_MODEL_PATH=/path/to/lid.176.bin
#   bash train/rl.sh gated                 # or: additive, correctness
#
# The paper reads all three runs at step 200.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:?choose a reward: correctness, additive or gated}" in
  correctness) ALPHA=1.0; ADDITIVE=false ;;
  additive)    ALPHA=0.7; ADDITIVE=true ;;
  gated)       ALPHA=0.7; ADDITIVE=false ;;
  *) echo "unknown reward $1" >&2; exit 1 ;;
esac
: "${LID_MODEL_PATH:?set LID_MODEL_PATH to lid.176.bin (https://fasttext.cc/docs/en/language-identification.html)}"
MODEL=${MODEL:-96kevinli29/Qwen3-4B-Multilingual-Reasoning-SFT}
DATA=$PWD/data/train/rl
OUT=${OUT:-checkpoints/rl-$1}
VAL="['$DATA/val_en.parquet','$DATA/val_zh.parquet','$DATA/val_es.parquet','$DATA/val_fr.parquet','$DATA/val_ar.parquet','$DATA/val_ru.parquet']"
LIMIT=16384; SEQ=$((2048 + LIMIT))

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=gae algorithm.gamma=1.0 algorithm.lam=1.0 algorithm.use_kl_in_reward=False \
  data.train_files="$DATA/train.parquet" data.val_files="$VAL" \
  data.train_batch_size=32 data.max_prompt_length=2048 data.max_response_length=$LIMIT \
  data.filter_overlong_prompts=True data.truncation=error \
  custom_reward_function.path="$PWD/train/reward.py" custom_reward_function.name=compute_score \
  +custom_reward_function.reward_kwargs.alpha=$ALPHA +custom_reward_function.reward_kwargs.additive=$ADDITIVE \
  reward_model.reward_manager=dapo \
  +reward_model.reward_kwargs.max_resp_len=$LIMIT \
  +reward_model.reward_kwargs.overlong_buffer_cfg.enable=True \
  +reward_model.reward_kwargs.overlong_buffer_cfg.len=2048 \
  +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0 \
  +reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
  actor_rollout_ref.model.path="$MODEL" actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.lr_warmup_steps=10 actor_rollout_ref.actor.optim.weight_decay=0.1 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.entropy_coeff=0 actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$SEQ actor_rollout_ref.actor.ulysses_sequence_parallel_size=2 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.max_model_len=$SEQ actor_rollout_ref.rollout.max_num_batched_tokens=$SEQ \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
  critic.model.path="$MODEL" critic.model.use_remove_padding=True critic.model.enable_gradient_checkpointing=True \
  critic.optim.lr=1e-5 critic.optim.lr_warmup_steps=10 critic.optim.weight_decay=0.1 \
  critic.ppo_micro_batch_size_per_gpu=2 critic.ppo_max_token_len_per_gpu=$SEQ critic.ulysses_sequence_parallel_size=2 \
  trainer.critic_warmup=10 trainer.total_training_steps="${STEPS:-200}" \
  trainer.val_before_train=True trainer.test_freq=10 trainer.save_freq=100 \
  trainer.n_gpus_per_node=8 trainer.nnodes=1 trainer.logger='["console"]' \
  trainer.project_name=multilingual-reasoning trainer.experiment_name="rl-$1" trainer.default_local_dir="$OUT"
