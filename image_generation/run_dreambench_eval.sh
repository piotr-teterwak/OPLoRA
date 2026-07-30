#!/bin/bash
# Run DreamBench evaluation for both OPLoRA and baseline LoRA models
# Both evaluations run in sdxl conda environment

set -e  # Exit on error

# Set HuggingFace cache

# Conda environment (use sdxl_baseline which has standard peft without hypernetwork)
CONDA_ENV="sdxl_baseline"

# Data directory with reference images
DATA_DIR="dreambench_data"

# Configuration
NUM_IMAGES_PER_PROMPT=4
SEED=42

echo "=========================================="
echo "DreamBench Evaluation Script"
echo "=========================================="
echo "Conda environment: $CONDA_ENV"
echo "Data directory: $DATA_DIR"
echo "Images per prompt: $NUM_IMAGES_PER_PROMPT"
echo "Seed: $SEED"
echo ""

# Activate conda environment
echo "Activating conda environment: $CONDA_ENV"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $CONDA_ENV

# Check if conda environment is activated
if [ "$CONDA_DEFAULT_ENV" != "$CONDA_ENV" ]; then
    echo "Error: Failed to activate conda environment $CONDA_ENV"
    exit 1
fi

echo "Successfully activated: $CONDA_DEFAULT_ENV"
echo ""

# ==========================================
# Evaluate OPLoRA models
# ==========================================
OPLORA_DIR="dreambench_oplora"
OPLORA_RESULTS="dreambench_results_oplora"

if [ -d "$OPLORA_DIR" ]; then
    echo "=========================================="
    echo "Evaluating OPLoRA models"
    echo "=========================================="
    echo "Model directory: $OPLORA_DIR"
    echo "Results directory: $OPLORA_RESULTS"
    echo ""

    python evaluate_dreambench.py \
        --lora_dir "$OPLORA_DIR" \
        --data_dir "$DATA_DIR" \
        --results_dir "$OPLORA_RESULTS" \
        --num_images_per_prompt $NUM_IMAGES_PER_PROMPT \
        --seed $SEED

    echo ""
    echo "OPLoRA evaluation complete!"
    echo "Results saved to: $OPLORA_RESULTS"
    echo ""
else
    echo "Warning: OPLoRA directory not found: $OPLORA_DIR"
    echo "Skipping OPLoRA evaluation"
    echo ""
fi

# ==========================================
# Evaluate baseline LoRA models
# ==========================================
BASELINE_DIR="dreambench_baseline"
BASELINE_RESULTS="dreambench_results_baseline"

if [ -d "$BASELINE_DIR" ]; then
    echo "=========================================="
    echo "Evaluating baseline LoRA models"
    echo "=========================================="
    echo "Model directory: $BASELINE_DIR"
    echo "Results directory: $BASELINE_RESULTS"
    echo ""

    python evaluate_dreambench.py \
        --lora_dir "$BASELINE_DIR" \
        --data_dir "$DATA_DIR" \
        --results_dir "$BASELINE_RESULTS" \
        --num_images_per_prompt $NUM_IMAGES_PER_PROMPT \
        --seed $SEED

    echo ""
    echo "Baseline LoRA evaluation complete!"
    echo "Results saved to: $BASELINE_RESULTS"
    echo ""
else
    echo "Warning: Baseline directory not found: $BASELINE_DIR"
    echo "Skipping baseline LoRA evaluation"
    echo ""
fi

# ==========================================
# Summary
# ==========================================
echo "=========================================="
echo "All evaluations complete!"
echo "=========================================="
echo ""

if [ -d "$OPLORA_RESULTS" ]; then
    echo "OPLoRA results:"
    if [ -f "$OPLORA_RESULTS/summary.json" ]; then
        cat "$OPLORA_RESULTS/summary.json"
    fi
    echo ""
fi

if [ -d "$BASELINE_RESULTS" ]; then
    echo "Baseline LoRA results:"
    if [ -f "$BASELINE_RESULTS/summary.json" ]; then
        cat "$BASELINE_RESULTS/summary.json"
    fi
    echo ""
fi

echo "Done!"
