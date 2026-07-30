"""Generate one image per training caption from a finetuned SDXL LoRA adapter.

Used for CMMD evaluation (Table 1): generate over all training captions, then
compare CLIP embeddings of generated vs ground-truth images with compute_mmd.py.

Usage:
    # Naruto (HF hub dataset)
    python generate_cmmd.py --model_path sdxl-naruto-oplora \
        --dataset lambdalabs/naruto-blip-captions --caption_column text \
        --output_dir generated_naruto

    # WikiArt-Monet (local imagefolder from prepare_wikiart_monet.py)
    python generate_cmmd.py --model_path sdxl-wikiart-oplora \
        --dataset ./wikiart_monet --caption_column text \
        --output_dir generated_wikiart
"""

import argparse
import os

import torch
from datasets import load_dataset
from diffusers import DiffusionPipeline
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, help="directory with the trained LoRA weights")
    ap.add_argument("--dataset", required=True, help="HF dataset name, or local imagefolder directory")
    ap.add_argument("--caption_column", default="text")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--base_model", default="stabilityai/stable-diffusion-xl-base-1.0")
    ap.add_argument("--num_inference_steps", type=int, default=30)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if os.path.isdir(args.dataset):
        dataset = load_dataset("imagefolder", data_dir=args.dataset, split="train")
    else:
        dataset = load_dataset(args.dataset, split="train")

    pipe = DiffusionPipeline.from_pretrained(args.base_model, torch_dtype=torch.float16)
    pipe.load_lora_weights(args.model_path)
    pipe.to("cuda")
    generator = None if args.seed is None else torch.Generator("cuda").manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    for i, d in tqdm(enumerate(dataset), total=len(dataset)):
        prompt = d[args.caption_column]
        image = pipe(
            prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images[0]
        image.save(os.path.join(args.output_dir, f"sample_{i}.png"))


if __name__ == "__main__":
    main()
