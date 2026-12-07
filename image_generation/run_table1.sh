#!/usr/bin/env bash
# Table 1: finetune SDXL with LoRA / DoRA / OP-LoRA / OP-DoRA, generate one image per training caption,
# and report CMMD against the training images (lower is better).
#
# Usage: bash run_table1.sh <method> <dataset> [learning_rate=1e-4] [num_gpus=1]
#   method:  lora | dora | oplora | opdora
#   dataset: naruto | wikiart
# Paper settings (supplement Table 9): rank 4, alpha 4, dropout 0, lr 1e-4 constant, batch 1, 2 epochs,
# U-Net to_q/to_k/to_v/to_out, OP MLP width 32.
# For wikiart, first run: python prepare_wikiart_monet.py --output_dir wikiart_monet
set -euo pipefail

method=$1
dataset=$2
lr=${3:-1e-4}
ngpu=${4:-1}

MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
VAE_NAME="madebyollin/sdxl-vae-fp16-fix"

case "$method" in
  lora)   flags=() ;;
  dora)   flags=(--use_dora) ;;
  oplora) flags=(--use_oplora --oplora_hidden_dim 32) ;;
  opdora) flags=(--use_oplora --use_dora --oplora_hidden_dim 32) ;;
  *) echo "unknown method: $method (expected lora|dora|oplora|opdora)" >&2; exit 1 ;;
esac

case "$dataset" in
  naruto)  data=(--dataset_name lambdalabs/naruto-blip-captions); gen_data=lambdalabs/naruto-blip-captions; gt=gt_naruto ;;
  wikiart) data=(--train_data_dir wikiart_monet);                  gen_data=./wikiart_monet;                gt=wikiart_monet ;;
  *) echo "unknown dataset: $dataset (expected naruto|wikiart)" >&2; exit 1 ;;
esac

run=sdxl-${dataset}-${method}-lr${lr}

accelerate launch --num_processes "$ngpu" train_text_to_image_lora_sdxl.py \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --pretrained_vae_model_name_or_path="$VAE_NAME" \
  "${data[@]}" \
  --caption_column="text" \
  --resolution=1024 --random_flip \
  --train_batch_size=1 \
  --num_train_epochs=2 \
  --checkpointing_steps=500 \
  --learning_rate="$lr" \
  --lr_scheduler="constant" --lr_warmup_steps=0 \
  --mixed_precision="bf16" \
  --rank=4 \
  --seed=45 \
  --output_dir="$run" \
  "${flags[@]}"

# Generate one image per training caption with the finetuned adapter.
python generate_cmmd.py --model_path "$run" --dataset "$gen_data" --caption_column text --output_dir "generated_${run}"

# Ground-truth images (the wikiart folder already contains them).
if [ "$dataset" = naruto ] && [ ! -d "$gt" ]; then
  python dump_dataset_images.py --dataset lambdalabs/naruto-blip-captions --output_dir "$gt"
fi

python compute_mmd.py "generated_${run}" "$gt" | tee "${run}_cmmd.txt"
