#!/bin/bash
# Multilingual SFT of Qwen3-4B with verl, as in the paper: 16 GPUs, batch 16, epoch 2 is the released model.
#
#   python train/prepare_data.py sft
#   bash train/sft.sh                      # one node with 16 GPUs; set NNODES, NODE_RANK and MASTER_ADDR for several
#
# Other runs of the paper (see train/README.md):
#   DATA=<dir> MODEL=Qwen/Qwen3-8B EPOCHS=2 bash train/sft.sh
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen3-4B}
DATA=${DATA:-data/train/sft}
OUT=${OUT:-checkpoints/sft}
EPOCHS=${EPOCHS:-5}
GPUS=${GPUS:-16}; NNODES=${NNODES:-1}; BATCH=${BATCH:-$((GPUS * NNODES))}

# verl applies the chat template one message at a time, and the template of Qwen3 then drops the <think> block.
# This makes a local copy of the model whose template keeps it.
python train/keep_think.py --model "$MODEL" --out "$OUT/model"

torchrun --nnodes="$NNODES" --nproc_per_node="$GPUS" --node_rank="${NODE_RANK:-0}" \
  --master_addr="${MASTER_ADDR:-localhost}" --master_port="${MASTER_PORT:-29500}" \
  -m verl.trainer.sft_trainer \
  model.path="$OUT/model" \
  model.enable_gradient_checkpointing=true \
  model.enable_activation_offload=true \
  engine.model_dtype=bfloat16 \
  data.train_files="$DATA/train.parquet" \
  data.val_files="$DATA/test.parquet" \
  data.train_batch_size="$BATCH" \
  data.micro_batch_size_per_gpu=1 \
  data.max_length=32768 \
  data.max_token_len_per_gpu=98304 \
  data.truncation=left \
  data.enable_thinking_default=true \
  data.ignore_input_ids_mismatch=true \
  optim.lr=2e-5 \
  optim.lr_scheduler_type=cosine \
  optim.min_lr_ratio=0.1 \
  optim.lr_warmup_steps_ratio=0.01 \
  optim.weight_decay=0.1 \
  trainer.total_epochs="$EPOCHS" \
  trainer.save_freq="${SAVE_FREQ:-2701}" \
  trainer.test_freq=100 \
  trainer.nnodes="$NNODES" \
  trainer.n_gpus_per_node="$GPUS" \
  trainer.logger='["console"]' \
  trainer.project_name=multilingual-reasoning \
  trainer.experiment_name=sft \
  trainer.default_local_dir="$OUT"
