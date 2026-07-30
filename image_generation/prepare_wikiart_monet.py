"""Build the WikiArt-Monet dataset used in Table 1.

Filters huggan/wikiart to Claude Monet (1334 images) and captions each image
as "A painting of genre <genre>." — the artist is deliberately not mentioned,
so the style must be learned from the images.

Output is an imagefolder dataset (images + metadata.jsonl) usable both as
--train_data_dir for train_text_to_image_lora_sdxl.py and as the ground-truth
folder for CMMD evaluation.

Usage:
    python prepare_wikiart_monet.py --output_dir wikiart_monet
"""

import argparse
import json
import os

from datasets import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="wikiart_monet")
    ap.add_argument("--artist", default="claude-monet")
    args = ap.parse_args()

    ds = load_dataset("huggan/wikiart", split="train")
    artist_names = ds.features["artist"].names
    genre_names = ds.features["genre"].names
    artist_idx = artist_names.index(args.artist)
    ds = ds.filter(lambda ex: ex["artist"] == artist_idx)
    print(f"{args.artist}: {len(ds)} images")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "metadata.jsonl"), "w") as meta:
        for i, ex in enumerate(ds):
            fname = f"{i:05d}.jpg"
            ex["image"].convert("RGB").save(os.path.join(args.output_dir, fname))
            genre = genre_names[ex["genre"]].replace("_", " ")
            caption = f"A painting of genre {genre}."
            meta.write(json.dumps({"file_name": fname, "text": caption}) + "\n")
    print(f"wrote imagefolder dataset to {args.output_dir}/")


if __name__ == "__main__":
    main()
