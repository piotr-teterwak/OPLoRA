# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

task=multitask_video

# or bart
model="bart"

echo $model

if [ $model == "t5" ]
then
    folder_prefix="VLT5"
    backbone="t5-base"
    batch_size=300
elif [ $model == "bart" ]
then
    folder_prefix="VLBart"
    backbone="facebook/bart-base"
    batch_size=50
fi

echo $folder_prefix
echo $backbone

feature=ViT

batch_size=40
#50
lr=2.4e-4
#3e-4

lora_dim=128

project_name=bart_video
run_name=opdora_loradim_${lora_dim}_lr_${lr}_std_$2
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
    --lr ${lr} \
    --epochs 7 \
    --num_workers 4 \
    --backbone ${backbone} \
    --output $output  \
    --num_beams 5 \
    --use_dora \
    --unfreeze_bias \
    --lora_settings \
    --lora_dim ${lora_dim} \
    --batch_size ${batch_size} \
    --valid_batch_size ${batch_size} \
    --use_tasks_prompts \
    --tasks "tvqa,how2qa,tvc,yc2c" \
    --feature ${feature} --n_boxes 64 --downsample \
    --image_size "(224,224)" \
    --project_name $project_name \
    --run_name $run_name \
    --use_opdora \
    --input_std $2

## this is for generating the output for submitting to https://value-benchmark.github.io/#:~:text=What%20is%20VALUE%3F,understanding%20both%20video%20and%20subtitles.
python -m torch.distributed.launch \
    --nproc_per_node=$1 \
    --master_port=$master_port \
    src/${task}.py \
    --distributed --multiGPU \
    --optim adamw \
    --warmup_ratio 0.1 \
    --clip_grad_norm 5 \
    --lr ${lr} \
    --epochs 0 \
    --num_workers 4 \
    --backbone ${backbone} \
    --output $output  \
    --num_beams 5 \
    --use_dora \
    --load snap/${folder_prefix}_${task}/$run_name/LAST.pth \
    --unfreeze_bias \
    --lora_settings \
    --lora_dim ${lora_dim} \
    --batch_size ${batch_size} \
    --valid_batch_size ${batch_size} \
    --use_tasks_prompts \
    --tasks "tvqa,how2qa,tvc,yc2c" \
    --feature ${feature} --n_boxes 64 --downsample \
    --image_size "(224,224)" \
    --project_name $project_name \
    --run_name $run_name \
    --use_opdora \
    --input_std $2

