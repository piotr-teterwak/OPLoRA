import argparse
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from tqdm import tqdm
import os
import json

parser = argparse.ArgumentParser(description="CLIP score of generated images vs dataset captions")
parser.add_argument("image_dir", help="directory of generated sample_<i>.png images")
parser.add_argument("dataset_dir", help="HF dataset (load_from_disk) with a 'description' column")
parser.add_argument("--output_file", default="clip_scores.json")
args = parser.parse_args()
image_dir, output_file = args.image_dir, args.output_file

# Load CLIP model (standard ViT-B/32)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load dataset for prompts
from datasets import load_from_disk
dataset = load_from_disk(args.dataset_dir)

# Compute CLIP scores
scores = []
results = []

for i, d in tqdm(enumerate(dataset), total=len(dataset)):
    image_path = os.path.join(image_dir, f"sample_{i}.png")

    if not os.path.exists(image_path):
        print(f"Warning: {image_path} not found, skipping")
        continue

    prompt = d['description']
    image = Image.open(image_path).convert("RGB")

    # Process inputs
    inputs = processor(text=[prompt], images=image, return_tensors="pt", padding=True).to(device)

    # Get embeddings
    with torch.no_grad():
        outputs = model(**inputs)
        # Normalized embeddings
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)

        # Cosine similarity (CLIP score)
        score = (image_embeds @ text_embeds.T).item()

    scores.append(score)
    results.append({"index": i, "prompt": prompt, "score": score})

# Compute statistics
mean_score = sum(scores) / len(scores)
min_score = min(scores)
max_score = max(scores)

# Print results
print(f"\n{'='*50}")
print(f"CLIP Score Results for: {image_dir}")
print(f"{'='*50}")
print(f"Number of images: {len(scores)}")
print(f"Mean CLIP score:  {mean_score:.4f}")
print(f"Min CLIP score:   {min_score:.4f}")
print(f"Max CLIP score:   {max_score:.4f}")
print(f"{'='*50}")

# Save results
output_data = {
    "image_dir": image_dir,
    "num_images": len(scores),
    "mean_score": mean_score,
    "min_score": min_score,
    "max_score": max_score,
    "per_image_scores": results
}

with open(output_file, "w") as f:
    json.dump(output_data, f, indent=2)

print(f"\nResults saved to: {output_file}")
