#!/bin/bash
# Run DreamBooth LoRA SDXL training on all 30 DreamBench subjects

export MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
export VAE_PATH="madebyollin/sdxl-vae-fp16-fix"

DATA_DIR="dreambench_data"
OUTPUT_BASE="dreambench_outputs"
mkdir -p "$OUTPUT_BASE"

# subject_name,class_token,is_live
declare -A CLASSES=(
  ["backpack"]="backpack"
  ["backpack_dog"]="backpack"
  ["bear_plushie"]="stuffed animal"
  ["berry_bowl"]="bowl"
  ["can"]="can"
  ["candle"]="candle"
  ["cat"]="cat"
  ["cat2"]="cat"
  ["clock"]="clock"
  ["colorful_sneaker"]="sneaker"
  ["dog"]="dog"
  ["dog2"]="dog"
  ["dog3"]="dog"
  ["dog5"]="dog"
  ["dog6"]="dog"
  ["dog7"]="dog"
  ["dog8"]="dog"
  ["duck_toy"]="toy"
  ["fancy_boot"]="boot"
  ["grey_sloth_plushie"]="stuffed animal"
  ["monster_toy"]="toy"
  ["pink_sunglasses"]="glasses"
  ["poop_emoji"]="toy"
  ["rc_car"]="toy"
  ["red_cartoon"]="cartoon"
  ["robot_toy"]="toy"
  ["shiny_sneaker"]="sneaker"
  ["teapot"]="teapot"
  ["vase"]="vase"
  ["wolf_plushie"]="stuffed animal"
)

# Live subjects (cats and dogs) get different validation prompts
LIVE_SUBJECTS="backpack_dog cat cat2 dog dog2 dog3 dog5 dog6 dog7 dog8"

for SUBJECT in "${!CLASSES[@]}"; do
  CLASS_TOKEN="${CLASSES[$SUBJECT]}"
  INSTANCE_DIR="${DATA_DIR}/${SUBJECT}"
  OUTPUT_DIR="${OUTPUT_BASE}/${SUBJECT}"

  if [ -d "$OUTPUT_DIR" ] && [ -f "$OUTPUT_DIR/pytorch_lora_weights.safetensors" ]; then
    echo "=== Skipping $SUBJECT (already trained) ==="
    continue
  fi

  # Pick a validation prompt based on live vs object
  if echo "$LIVE_SUBJECTS" | grep -qw "$SUBJECT"; then
    VAL_PROMPT="a sks ${CLASS_TOKEN} wearing a red hat"
  else
    VAL_PROMPT="a sks ${CLASS_TOKEN} in the jungle"
  fi

  echo "=== Training $SUBJECT (class: $CLASS_TOKEN) ==="
  echo "    Instance dir: $INSTANCE_DIR"
  echo "    Output dir:   $OUTPUT_DIR"
  echo "    Prompt:       a photo of sks $CLASS_TOKEN"
  echo "    Validation:   $VAL_PROMPT"

  accelerate launch train_dreambooth_lora_sdxl.py \
    --pretrained_model_name_or_path=$MODEL_NAME \
    --instance_data_dir=$INSTANCE_DIR \
    --pretrained_vae_model_name_or_path=$VAE_PATH \
    --output_dir=$OUTPUT_DIR \
    --mixed_precision="bf16" \
    --instance_prompt="a photo of sks ${CLASS_TOKEN}" \
    --resolution=1024 \
    --train_batch_size=1 \
    --gradient_accumulation_steps=4 \
    --learning_rate=1e-4 \
    --lr_scheduler="constant" \
    --lr_warmup_steps=0 \
    --max_train_steps=500 \
    --validation_prompt="$VAL_PROMPT" \
    --validation_epochs=25 \
    --use_oplora \
    --seed="0"

  echo "=== Finished $SUBJECT ==="
  echo ""
done

echo "All DreamBench subjects trained!"
