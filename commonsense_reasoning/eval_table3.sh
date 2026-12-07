#!/usr/bin/env bash
# Evaluate a trained adapter on the 8 commonsense test sets and print the per-task and average accuracy.
#
# Usage: bash eval_table3.sh <adapter_dir>
# Works for LoRA, DoRA, OP-LoRA and OP-DoRA checkpoints (the adapter type is read from adapter_config.json).
set -euo pipefail

dir=$1
datasets=(boolq piqa social_i_qa hellaswag winogrande ARC-Easy ARC-Challenge openbookqa)

for ds in "${datasets[@]}"; do
  python commonsense_evaluate.py \
      --model LLaMA-7B \
      --adapter LoRA \
      --dataset "$ds" \
      --base_model 'yahma/llama-7b-hf' \
      --batch_size 1 \
      --lora_weights "$dir" | tee "$dir/$ds.txt"
done

python - "$dir" "${datasets[@]}" <<'EOF'
import re, sys
d, names = sys.argv[1], sys.argv[2:]
accs = []
for n in names:
    txt = open(f"{d}/{n}.txt").read()
    # commonsense_evaluate.py prints "test:<i>/<n> | accuracy <correct>  <running accuracy>"; keep the last one
    m = re.findall(r"accuracy\s+\d+\s+([0-9.]+)", txt)
    a = 100 * float(m[-1]) if m else float("nan")
    accs.append(a)
    print(f"{n:15s} {a:6.1f}")
print(f"{'AVG':15s} {sum(accs) / len(accs):6.1f}")
EOF
