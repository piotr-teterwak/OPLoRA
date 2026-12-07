#!/usr/bin/env bash
# Train one Table 3 configuration on LLaMA-7B (commonsense_170k, 3 epochs, DoRA/LLM-Adapters protocol).
#
# Usage: bash train_table3.sh <method> [rank=32] [learning_rate=1e-4] [output_dir] [lora_alpha=2*rank]
#   method: lora | dora | oplora | opdora | opsadamw
# Defaults follow the paper (supplement Table 12): r=32, alpha=64, lr=1e-4, dropout 0.05, linear schedule,
# warmup ratio 0.03, batch 16, 3 epochs, MLP width 32. Table 3's r=16 rows: pass rank 16 (alpha 32).
# Run from this directory (the bundled peft is imported from ./peft/src).
set -euo pipefail

method=$1
rank=${2:-32}
lr=${3:-1e-4}
out=${4:-out/${method}_r${rank}}
alpha=${5:-$((2 * rank))}

extra=()
case "$method" in
  lora)     adapter=lora ;;
  dora)     adapter=dora ;;
  oplora)   adapter=oplora; extra=(--hypernetwork_hidden_dim 32) ;;
  opdora)   adapter=opdora; extra=(--hypernetwork_hidden_dim 32 --init_mode rescale) ;;
  opsadamw) adapter=oplora; extra=(--hypernetwork_hidden_dim 32 --use_sgd_projection True) ;;
  *) echo "unknown method: $method (expected lora|dora|oplora|opdora|opsadamw)" >&2; exit 1 ;;
esac

echo "method=$method adapter=$adapter rank=$rank alpha=$alpha lr=$lr out=$out ${extra[*]}"

python finetune.py \
    --base_model 'yahma/llama-7b-hf' \
    --data_path 'commonsense_170k.json' \
    --output_dir "$out" \
    --batch_size 16 --micro_batch_size 4 --num_epochs 3 \
    --learning_rate "$lr" --cutoff_len 256 --val_set_size 120 \
    --eval_step 80 --save_step 80 --adapter_name "$adapter" \
    --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]' \
    --lora_r "$rank" --lora_alpha "$alpha" --use_gradient_checkpointing \
    "${extra[@]}"
