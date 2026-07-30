"""CMMD evaluation (Table 1): MMD between CLIP ViT-B/32 embeddings of two
image folders (generated vs ground truth), RBF kernel gamma=10, scaled x1000.
Lower is better.

Usage:
    python compute_mmd.py <generated_dir> <ground_truth_dir>

Requires OpenAI CLIP: pip install git+https://github.com/openai/CLIP.git
"""

import argparse
import os
import torch
import clip
from PIL import Image
from sklearn.metrics.pairwise import rbf_kernel
import numpy as np
from tqdm import tqdm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("generated_dir")
parser.add_argument("ground_truth_dir")
parser.add_argument("--gamma", type=float, default=10.0)
args = parser.parse_args()

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

def load_images_from_folder(folder):
    images = []
    for filename in os.listdir(folder):
        if filename.endswith(".png") or filename.endswith(".jpg") or filename.endswith(".jpeg"):
            img_path = os.path.join(folder, filename)
            image = Image.open(img_path).convert("RGB")
            images.append(image)
    return images

def compute_clip_embeddings(images):
    embeddings = []
    for image in tqdm(images):
        image_preprocessed = preprocess(image).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = model.encode_image(image_preprocessed)
            embedding /= embedding.norm(dim=-1, keepdim=True)
            embeddings.append(embedding.cpu().numpy())
    embeddings = np.vstack(embeddings)
    return embeddings

def compute_mmd(embeddings1, embeddings2, gamma=1.0):
    # Compute Gaussian kernels
    K_11 = rbf_kernel(embeddings1, embeddings1, gamma=gamma)
    K_22 = rbf_kernel(embeddings2, embeddings2, gamma=gamma)
    K_12 = rbf_kernel(embeddings1, embeddings2, gamma=gamma)

    # MMD formula
    mmd = K_11.mean() + K_22.mean() - 2 * K_12.mean()
    return mmd

# Load images from both folders
images1 = load_images_from_folder(args.generated_dir)
images2 = load_images_from_folder(args.ground_truth_dir)

# Compute CLIP embeddings
embeddings1 = compute_clip_embeddings(images1)
embeddings2 = compute_clip_embeddings(images2)


# Compute MMD
mmd_value = compute_mmd(embeddings1, embeddings2, gamma=args.gamma) * 1000
print(f"CMMD({args.generated_dir}, {args.ground_truth_dir}) = {mmd_value}")

