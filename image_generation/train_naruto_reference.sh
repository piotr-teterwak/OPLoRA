#!/usr/bin/env bash

LR="$1"



export MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
export VAE_NAME="madebyollin/sdxl-vae-fp16-fix"
export DATASET_NAME="lambdalabs/naruto-blip-captions"


 #Launch training
#accelerate launch train_text_to_image_lora_sdxl.py \
#  --pretrained_model_name_or_path="$MODEL_NAME" \
#  --pretrained_vae_model_name_or_path="$VAE_NAME" \
#  --dataset_name="$DATASET_NAME" \
#  --caption_column="text" \
#  --resolution=1024 \
#  --random_flip \
#  --train_batch_size=1 \
#  --num_train_epochs=2 \
#  --checkpointing_steps=500 \
#  --learning_rate="$LR" \
#  --lr_scheduler="constant" \
#  --lr_warmup_steps=0 \
#  --mixed_precision="fp16" \
#  --seed=45 \
#  --output_dir="rebuttal-oplora-single_mlp-$1-bf16" \
#  --mixed_precision bf16


python generate_rebuttal.py --model_path "rebuttal-oplora-single_mlp-$1-bf16" --output_dir "generated_images_rebuttal_oplora-$1-single_mlp-bf16"

python compute_mmd_rebuttal.py "gt"  "generated_images_rebuttal_oplora-$1-single_mlp-bf16"
