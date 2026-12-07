# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# Usage: bash scripts/image/opdora.sh [num_gpus=1] [lr=1e-3] [input_std=0.1] [rank=128] [mlp_width=4]   (defaults: paper Table 10)
set -- "${1:-1}" "${2:-1e-3}" "${3:-0.1}" "${4:-128}" "${5:-4}"

task=multitask

# or bart
model="bart"

echo $model

if [ $model == "t5" ]
then
    folder_prefix="VLT5"
    backbone="t5-base"
    batch_size=400
elif [ $model == "bart" ]
then
    folder_prefix="VLBart"
    backbone="facebook/bart-base"
    batch_size=300
fi

echo $folder_prefix
echo $backbone

feature=RN101


lora_dim=$4

project_name=bart_image_mlp_ablation
hidden_dim=$5   # OP-DoRA MLP width (paper Table 10: 32 for OP-LoRA, 4 for OP-DoRA)
run_name=opdora_loradim_${lora_dim}_lr_$2_${hidden_dim}
output=snap/${folder_prefix}_${task}/$run_name



# File that tracks used ports for the session
USED_PORTS_FILE="/tmp/used_ports_session.lock"

# Function to find the first available port that has not been used in this session
find_available_port() {
    for port in $(seq 26464 27000); do
        if ! nc -z localhost $port && ! grep -q $port $USED_PORTS_FILE; then
            echo $port
            return 0
        fi
    done
    return 1
}

# File-based locking mechanism to avoid race conditions
LOCKFILE="/tmp/port_lockfile.lock"
exec 200>$LOCKFILE

# Create the used ports file if it doesn't exist
if [ ! -f "$USED_PORTS_FILE" ]; then
    touch $USED_PORTS_FILE
fi

# Acquire the lock for the critical section
flock 200

# Find an available port within the locked section
master_port=$(find_available_port)

# The lock will be released as soon as this block finishes
# The critical section ends here

# If a valid port was not found, exit with an error
if [ -z "$master_port" ]; then
    echo "No available port found!"
    exit 1
else
    echo "Using master port: $master_port"
    # Mark the port as used by appending it to the used ports file
    echo $master_port >> $USED_PORTS_FILE
fi

flock -u 200

  TOKENIZERS_PARALLELISM=True PYTHONPATH=$PYTHONPATH:./src \
     python -m torch.distributed.launch \
    --nproc_per_node=$1 \
    --master_port=$master_port \
    src/${task}.py \
    --distributed --multiGPU \
    --optim adamw \
    --warmup_ratio 0.1 \
    --clip_grad_norm 5 \
    --lr $2 \
    --epochs 20 \
    --num_workers 4 \
    --backbone ${backbone} \
    --output $output  \
    --num_beams 5 \
    --use_tasks_prompts \
    --batch_size ${batch_size} \
    --valid_batch_size ${batch_size} \
    --use_dora \
    --unfreeze_bias \
    --unfreeze_layer_norms \
    --lora_settings \
    --lora_dim ${lora_dim} \
    --tasks "vqa,gqa,nlvr,caption" \
    --feature ${feature} --n_boxes 36 --downsample \
    --image_size "(224,224)" \
    --project_name $project_name \
    --run_name $run_name \
    --use_opdora \
    --input_std $3 \
    --hypernetwork_hidden_dim ${hidden_dim}


