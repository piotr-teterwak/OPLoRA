# OP-LoRA: The Blessing of Dimensionality with Overparameterized Low-Rank Adaptation

Official code for the CVPR 2026 Workshop (ECV) paper
[**OP-LoRA: The Blessing of Dimensionality with Overparameterized Low-Rank Adaptation**](https://openaccess.thecvf.com/content/CVPR2026W/ECV/papers/Teterwak_OP-LoRA_The_Blessing_of_Dimensionality_with_Overparameterized_Low-Rank_Adaptation_CVPRW_2026_paper.pdf)
by [Piotr Teterwak](https://piotr-teterwak.github.io), Kate Saenko, Bryan A. Plummer, and Ser-Nam Lim.

```bibtex
@inproceedings{teterwak2026oplora,
  title     = {{OP-LoRA}: The Blessing of Dimensionality with Overparameterized Low-Rank Adaptation},
  author    = {Teterwak, Piotr and Saenko, Kate and Plummer, Bryan A. and Lim, Ser-Nam},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year      = {2026}
}
```

![OP-LoRA overview](assets/teaser.png)

OP-LoRA reparameterizes each LoRA adapter with a small per-layer MLP
(hypernetwork) that predicts the low-rank matrices `A` and `B` from a learned
embedding, **at training time only**. The MLP adds no expressive power, but
the overparameterization acts as an implicit acceleration mechanism (an
adaptive per-direction step size plus a line-search-like update; Sec. 3.2).
After training the MLP is discarded — checkpoints, inference cost, and
storage are identical to standard LoRA at the same rank.

## Installation

```bash
conda create -n oplora python=3.10 -y
conda activate oplora
pip install torch torchvision  # per your CUDA version

# The canonical implementation: a peft fork with an opt-in use_oplora flag
pip install -e oplora_peft
```

Usage is identical to standard peft — OP-LoRA is one flag on `LoraConfig`:

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=4, lora_alpha=4, target_modules=["to_q", "to_k", "to_v"],
    use_oplora=True,          # OP-LoRA; combine with use_dora=True for OP-DoRA
    init_mode="zero_init",    # or "rescale": gate the update with a learned scalar
)
model = get_peft_model(base_model, config)
```

## Experiments

The three experiment folders are self-contained and use different software
stacks, so give each its own environment. Every launch script defaults to the
hyperparameters in the paper's supplementary material (Tables 9, 10 and 12);
pass arguments only to override them.

| Folder | Paper | Model | Adapter implementation |
|---|---|---|---|
| `image_generation/` | Table 1, DreamBooth (supp.) | Stable Diffusion XL 1.0 | `oplora_peft` |
| `vqa/` | Table 2 | VL-BART | built into `vqa/VL-T5/src/trainer_base.py` |
| `commonsense_reasoning/` | Table 3 | LLaMA-7B | bundled `commonsense_reasoning/peft` |

### Image generation (Table 1)

```bash
conda create -n oplora-sdxl python=3.10 -y && conda activate oplora-sdxl
pip install torch torchvision            # per your CUDA version
pip install -e oplora_peft
pip install -r image_generation/requirements.txt
cd image_generation

# WikiArt-Monet: build the 1,334-image Claude Monet subset with genre-only captions
python prepare_wikiart_monet.py --output_dir wikiart_monet
```

`run_table1.sh <method> <dataset> [lr] [num_gpus]` trains SDXL for two epochs
(rank 4, U-Net attention layers), generates one image per training caption and
writes the CMMD score (lower is better) to `<run>_cmmd.txt`:

```bash
for dataset in naruto wikiart; do
  for method in lora dora oplora opdora; do
    bash run_table1.sh $method $dataset
  done
done
```

The Naruto data (`lambdalabs/naruto-blip-captions`) is downloaded from the
Hugging Face Hub automatically.

**DreamBooth (supplementary).** Put the
[DreamBench](https://github.com/google/dreambooth) subjects in
`image_generation/dreambench_data/<subject>/`, then train OP-LoRA on all 30
subjects and evaluate DINO, CLIP-I and CLIP-T:

```bash
bash run_dreambench.sh                       # adapters go to dreambench_outputs/<subject>
python evaluate_dreambench.py --lora_dir dreambench_outputs \
    --data_dir dreambench_data --results_dir dreambench_results
```

The saved adapters contain only standard LoRA weights, so they load with
`pipe.load_lora_weights(...)` in an unmodified diffusers/peft install.

### Visual question answering with VL-BART (Table 2)

This code needs `transformers==4.2.1`, which in turn needs Python 3.8, plus
PyTorch 2.x for `torch.distributed.launch`.

```bash
conda create -n oplora-vqa python=3.8 -y && conda activate oplora-vqa
pip install torch==2.0.1                 # per your CUDA version
pip install -r vqa/VL-T5/requirements.txt
(cd vqa && python download_backbones.py)   # caches facebook/bart-base
python -c "import language_evaluation; language_evaluation.download('coco')"   # COCO caption metrics (needs Java)
```

The model uses the preprocessed CLIP-RN101 features released with
[VL-Adapter](https://github.com/ylsung/VL_adapter). Restore them into
`vqa/datasets/` (about 47 GB to download, 132 GB on disk), from the repository root:

```bash
git clone https://github.com/ylsung/VL_adapter /tmp/VL_adapter
python /tmp/VL_adapter/tools/restore_datasets.py --out vqa/datasets
```

Each script trains one multi-task model on VQAv2, GQA, NLVR2 and COCO captions
for 20 epochs (rank 128, learning rate 1e-3). Run them from `vqa/VL-T5/`; the
first argument is the number of GPUs:

```bash
cd vqa/VL-T5
bash scripts/image/lora.sh   4
bash scripts/image/dora.sh   4
bash scripts/image/oplora.sh 4      # MLP width 32
bash scripts/image/opdora.sh 4      # MLP width 4
```

Validation scores (VQA Karpathy val, GQA test-dev, NLVR2 val) are printed after
every epoch. The final VQA Karpathy-test and NLVR2 test-P accuracies are logged
to the offline W&B run (`wandb/offline-run-*/files/wandb-summary.json`).

### Commonsense reasoning with LLaMA-7B (Table 3)

This folder ships its own copy of peft (with the `oplora` and `opdora`
adapters) and imports it from the working directory. Use an environment
**without** another peft installed, and run everything from
`commonsense_reasoning/`:

```bash
conda create -n oplora-llm python=3.10 -y && conda activate oplora-llm
pip install torch                         # per your CUDA version
pip install "transformers<4.46" accelerate datasets sentencepiece fire bitsandbytes
cd commonsense_reasoning
```

Training and test data come from
[LLM-Adapters](https://github.com/AGI-Edgerunners/LLM-Adapters):

```bash
git clone https://github.com/AGI-Edgerunners/LLM-Adapters /tmp/LLM-Adapters
cp /tmp/LLM-Adapters/ft-training_set/commonsense_170k.json .
cp -r /tmp/LLM-Adapters/dataset .
```

`train_table3.sh <method> [rank] [lr] [output_dir]` trains on all eight tasks
jointly for 3 epochs (rank 32, alpha 64, learning rate 1e-4, MLP width 32), and
`eval_table3.sh <output_dir>` scores the eight test sets and prints the average:

```bash
for method in lora dora oplora opdora; do
  bash train_table3.sh $method                      # writes out/<method>_r32
  bash eval_table3.sh out/${method}_r32
done

# Rank-16 rows and OP-LoRA + ScaledAdamW projection
bash train_table3.sh lora     16 && bash eval_table3.sh out/lora_r16
bash train_table3.sh oplora   16 && bash eval_table3.sh out/oplora_r16
bash train_table3.sh opsadamw 16 && bash eval_table3.sh out/opsadamw_r16
```

Training a rank-32 OP-LoRA adapter on LLaMA-7B takes about 4 hours and 69 GB
on one H100.
