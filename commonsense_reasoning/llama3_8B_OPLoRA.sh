# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Arguments:
# $1 = lora_r (rank)
# $2 = lora_alpha
# $3 = output_dir
# $4 = CUDA_VISIBLE_DEVICES
# $5 = learning_rate
# $6 = input_std

echo "lora_r: $1"
echo "lora_alpha: $2"
echo "output_dir: $3"
echo "CUDA_VISIBLE_DEVICES: $4"
echo "learning_rate: $5"
echo "input_std: $6"

python finetune.py \
    --base_model 'meta-llama/Meta-Llama-3-8B' \
    --data_path 'commonsense_170k.json' \
    --output_dir $3 \
    --batch_size 16  --micro_batch_size 4 --num_epochs 3 \
    --learning_rate $5 --cutoff_len 256 --val_set_size 120 \
    --eval_step 80 --save_step 80  --adapter_name oplora \
    --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]' \
    --lora_r $1 --lora_alpha $2 --use_gradient_checkpointing --input_std $6
