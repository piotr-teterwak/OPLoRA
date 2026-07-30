# OP-LoRA: The Blessing of Dimensionality with Overparameterized Low-Rank Adaptation

Official code for the CVPR 2026 Workshop (ECV) paper
[**OP-LoRA: The Blessing of Dimensionality with Overparameterized Low-Rank Adaptation**](https://openaccess.thecvf.com/content/CVPR2026W/ECV/papers/Teterwak_OP-LoRA_The_Blessing_of_Dimensionality_with_Overparameterized_Low-Rank_Adaptation_CVPRW_2026_paper.pdf)
by [Piotr Teterwak](https://cs-people.bu.edu/piotrt/), Kate Saenko, Bryan A. Plummer, and Ser-Nam Lim.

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

The paper's experiments live in `image_generation/`
(Table 1), `vqa/` (Table 2), and `commonsense_reasoning/` (Table 3).
