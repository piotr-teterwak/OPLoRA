"""Dump a dataset's images to a folder, for use as the CMMD ground-truth set.

Usage:
    python dump_dataset_images.py --dataset lambdalabs/naruto-blip-captions --output_dir gt_naruto

(For WikiArt-Monet this is unnecessary: the folder written by
prepare_wikiart_monet.py already contains the ground-truth images.)
"""

import argparse
import os

from datasets import load_dataset
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--image_column", default="image")
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    if os.path.isdir(args.dataset):
        dataset = load_dataset("imagefolder", data_dir=args.dataset, split="train")
    else:
        dataset = load_dataset(args.dataset, split="train")

    os.makedirs(args.output_dir, exist_ok=True)
    for i, d in tqdm(enumerate(dataset), total=len(dataset)):
        d[args.image_column].convert("RGB").save(os.path.join(args.output_dir, f"gt_{i}.png"))


if __name__ == "__main__":
    main()
