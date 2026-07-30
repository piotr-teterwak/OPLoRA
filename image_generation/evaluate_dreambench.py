"""
DreamBench Evaluation Script

Evaluates trained LoRA models on DreamBench metrics:
- DINO: Subject fidelity using DINO ViT features
- CLIP-I: Subject fidelity using CLIP image features
- CLIP-T: Text alignment using CLIP text-image similarity

Usage:
    python evaluate_dreambench.py --lora_dir dreambench_oplora --results_dir dreambench_results
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import numpy as np
import pandas as pd

from diffusers import DiffusionPipeline, AutoencoderKL
from transformers import CLIPProcessor, CLIPModel, AutoImageProcessor, AutoModel


# DreamBench subject metadata: subject_name -> (class_token, is_live)
SUBJECTS = {
    "backpack": ("backpack", False),
    "backpack_dog": ("backpack", False),
    "bear_plushie": ("stuffed animal", False),
    "berry_bowl": ("bowl", False),
    "can": ("can", False),
    "candle": ("candle", False),
    "cat": ("cat", True),
    "cat2": ("cat", True),
    "clock": ("clock", False),
    "colorful_sneaker": ("sneaker", False),
    "dog": ("dog", True),
    "dog2": ("dog", True),
    "dog3": ("dog", True),
    "dog5": ("dog", True),
    "dog6": ("dog", True),
    "dog7": ("dog", True),
    "dog8": ("dog", True),
    "duck_toy": ("toy", False),
    "fancy_boot": ("boot", False),
    "grey_sloth_plushie": ("stuffed animal", False),
    "monster_toy": ("toy", False),
    "pink_sunglasses": ("glasses", False),
    "poop_emoji": ("toy", False),
    "rc_car": ("toy", False),
    "red_cartoon": ("cartoon", False),
    "robot_toy": ("toy", False),
    "shiny_sneaker": ("sneaker", False),
    "teapot": ("teapot", False),
    "vase": ("vase", False),
    "wolf_plushie": ("stuffed animal", False),
}

# DreamBench evaluation prompts (from original paper)
PROMPTS_LIVE = [
    "a {class} in the jungle",
    "a {class} in the snow",
    "a {class} on the beach",
    "a {class} on a cobblestone street",
    "a {class} on top of pink fabric",
    "a {class} on top of a wooden floor",
    "a {class} with a city in the background",
    "a {class} with a mountain in the background",
    "a {class} with a blue house in the background",
    "a {class} on top of a purple rug in a forest",
    "a {class} wearing a red hat",
    "a {class} wearing a santa hat",
    "a {class} wearing a rainbow scarf",
    "a {class} wearing a black top hat and a monocle",
    "a {class} in a chef outfit",
    "a {class} in a firefighter outfit",
    "a {class} in a police outfit",
    "a {class} wearing pink glasses",
    "a {class} wearing a yellow shirt",
    "a {class} in a purple wizard outfit",
    "a red {class}",
    "a purple {class}",
    "a shiny {class}",
    "a wet {class}",
    "a cube shaped {class}",
]

PROMPTS_OBJECT = [
    "a {class} in the jungle",
    "a {class} in the snow",
    "a {class} on the beach",
    "a {class} on a cobblestone street",
    "a {class} on top of pink fabric",
    "a {class} on top of a wooden floor",
    "a {class} with a city in the background",
    "a {class} with a mountain in the background",
    "a {class} with a blue house in the background",
    "a {class} on top of a purple rug in a forest",
    "a {class} with a wheat field in the background",
    "a {class} with a tree and autumn leaves in the background",
    "a {class} with the Eiffel Tower in the background",
    "a {class} floating on top of water",
    "a {class} floating in an ocean of milk",
    "a {class} on top of green grass with sunflowers around it",
    "a {class} on top of a mirror",
    "a {class} on top of the sidewalk in a crowded street",
    "a {class} on top of a dirt road",
    "a {class} on top of a white rug",
    "a red {class}",
    "a purple {class}",
    "a shiny {class}",
    "a wet {class}",
    "a cube shaped {class}",
]


class DreamBenchEvaluator:
    def __init__(self, device="cuda"):
        self.device = device

        # Load CLIP model
        print("Loading CLIP model...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.clip_model.eval()

        # Load DINO model
        print("Loading DINO model...")
        self.dino_model = AutoModel.from_pretrained("facebook/dino-vits16").to(device)
        self.dino_processor = AutoImageProcessor.from_pretrained("facebook/dino-vits16")
        self.dino_model.eval()

        # Load diffusion pipeline
        print("Loading SDXL pipeline...")
        vae = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix",
            torch_dtype=torch.float16
        )
        self.pipe = DiffusionPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            vae=vae,
            torch_dtype=torch.float16,
        ).to(device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def get_clip_image_features(self, images, batch_size=32):
        """Extract CLIP image features."""
        all_features = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            inputs = self.clip_processor(images=batch, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            features = self.clip_model.get_image_features(**inputs)
            features = F.normalize(features, dim=-1)
            all_features.append(features)
        return torch.cat(all_features, dim=0)

    @torch.no_grad()
    def get_clip_text_features(self, texts):
        """Extract CLIP text features."""
        inputs = self.clip_processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        features = self.clip_model.get_text_features(**inputs)
        features = F.normalize(features, dim=-1)
        return features

    @torch.no_grad()
    def get_dino_features(self, images, batch_size=32):
        """Extract DINO features."""
        all_features = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            inputs = self.dino_processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.dino_model(**inputs)
            features = outputs.last_hidden_state[:, 0]  # CLS token
            features = F.normalize(features, dim=-1)
            all_features.append(features.cpu())
        return torch.cat(all_features, dim=0)

    def load_reference_images(self, data_dir, subject):
        """Load reference images for a subject."""
        subject_dir = Path(data_dir) / subject
        images = []
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            for img_path in subject_dir.glob(ext):
                img = Image.open(img_path).convert("RGB")
                images.append(img)
        return images

    def generate_images(self, prompts, num_images_per_prompt=4, seed=42):
        """Generate images for given prompts."""
        generator = torch.Generator(device=self.device).manual_seed(seed)
        all_images = []

        for prompt in prompts:
            images = self.pipe(
                prompt,
                num_images_per_prompt=num_images_per_prompt,
                num_inference_steps=25,
                generator=generator,
            ).images
            all_images.extend(images)

        return all_images

    def compute_pairwise_similarity(self, features1, features2):
        """Compute average pairwise cosine similarity."""
        features1 = features1.cpu()
        features2 = features2.cpu()
        sim_matrix = features1 @ features2.T
        return sim_matrix.mean().item()

    def evaluate_subject(
        self,
        subject,
        lora_dir,
        data_dir,
        results_dir,
        num_images_per_prompt=4,
        seed=42,
    ):
        """Evaluate a single subject."""
        class_token, is_live = SUBJECTS[subject]
        prompts_template = PROMPTS_LIVE if is_live else PROMPTS_OBJECT

        # Create prompts with sks identifier token
        prompts = [f"a sks {class_token} " + t.replace("a {class}", "").strip()
                   for t in prompts_template]
        # Cleaner approach: replace {class} with "sks <class>"
        prompts = [t.replace("{class}", f"sks {class_token}") for t in prompts_template]

        # Load LoRA weights
        lora_path = Path(lora_dir) / subject
        self.pipe.load_lora_weights(str(lora_path))

        # Generate images
        print(f"  Generating {len(prompts) * num_images_per_prompt} images...")
        generated_images = self.generate_images(prompts, num_images_per_prompt, seed)

        # Save generated images
        subject_results_dir = Path(results_dir) / subject
        subject_results_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(generated_images):
            prompt_idx = i // num_images_per_prompt
            img.save(subject_results_dir / f"gen_{prompt_idx:02d}_{i % num_images_per_prompt}.png")

        # Load reference images
        reference_images = self.load_reference_images(data_dir, subject)
        print(f"  Loaded {len(reference_images)} reference images")

        if len(reference_images) == 0:
            print(f"  Warning: No reference images found for {subject}")
            self.pipe.unload_lora_weights()
            return None

        # Compute features
        print("  Computing features...")
        gen_clip_features = self.get_clip_image_features(generated_images)
        ref_clip_features = self.get_clip_image_features(reference_images)
        gen_dino_features = self.get_dino_features(generated_images)
        ref_dino_features = self.get_dino_features(reference_images)

        # Compute CLIP-T (text alignment) - use prompts without "sks" for fair eval
        eval_prompts = [t.replace("{class}", class_token) for t in prompts_template]
        text_features = self.get_clip_text_features(eval_prompts)

        # Each prompt has num_images_per_prompt images
        clip_t_scores = []
        for i in range(len(text_features)):
            start_idx = i * num_images_per_prompt
            end_idx = start_idx + num_images_per_prompt
            img_feats = gen_clip_features[start_idx:end_idx].cpu()
            text_feat = text_features[i].cpu()
            score = (img_feats @ text_feat.unsqueeze(1)).mean().item()
            clip_t_scores.append(score)

        # Compute metrics
        clip_i = self.compute_pairwise_similarity(gen_clip_features, ref_clip_features)
        dino = self.compute_pairwise_similarity(gen_dino_features, ref_dino_features)
        clip_t = np.mean(clip_t_scores)

        # Unload LoRA
        self.pipe.unload_lora_weights()

        return {
            "subject": subject,
            "class_token": class_token,
            "is_live": is_live,
            "clip_i": clip_i,
            "dino": dino,
            "clip_t": clip_t,
            "num_generated": len(generated_images),
            "num_reference": len(reference_images),
        }


def main():
    parser = argparse.ArgumentParser(description="Evaluate DreamBench LoRA models")
    parser.add_argument("--lora_dir", type=str, default="dreambench_oplora",
                        help="Directory containing trained LoRA weights")
    parser.add_argument("--data_dir", type=str, default="dreambench_data",
                        help="Directory containing reference images")
    parser.add_argument("--results_dir", type=str, default="dreambench_results",
                        help="Directory to save results and generated images")
    parser.add_argument("--num_images_per_prompt", type=int, default=4,
                        help="Number of images to generate per prompt")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for generation")
    parser.add_argument("--subjects", type=str, nargs="+", default=None,
                        help="Specific subjects to evaluate (default: all)")
    args = parser.parse_args()

    # Create results directory
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Initialize evaluator
    evaluator = DreamBenchEvaluator()

    # Determine subjects to evaluate
    subjects = args.subjects if args.subjects else list(SUBJECTS.keys())

    # Filter to subjects that have trained weights
    available_subjects = []
    for subject in subjects:
        lora_path = Path(args.lora_dir) / subject / "pytorch_lora_weights.safetensors"
        if lora_path.exists():
            available_subjects.append(subject)
        else:
            print(f"Warning: Skipping {subject} (no trained weights found)")

    print(f"\nEvaluating {len(available_subjects)} subjects...")

    # Evaluate each subject
    results = []
    for subject in tqdm(available_subjects, desc="Evaluating subjects"):
        print(f"\nEvaluating {subject}...")
        try:
            result = evaluator.evaluate_subject(
                subject=subject,
                lora_dir=args.lora_dir,
                data_dir=args.data_dir,
                results_dir=args.results_dir,
                num_images_per_prompt=args.num_images_per_prompt,
                seed=args.seed,
            )
            if result:
                results.append(result)
                print(f"  CLIP-I: {result['clip_i']:.4f}, DINO: {result['dino']:.4f}, CLIP-T: {result['clip_t']:.4f}")
        except Exception as e:
            print(f"  Error evaluating {subject}: {e}")
            continue

    # Compute aggregate metrics
    if results:
        df = pd.DataFrame(results)

        # Overall averages
        avg_clip_i = df["clip_i"].mean()
        avg_dino = df["dino"].mean()
        avg_clip_t = df["clip_t"].mean()

        # Live vs object averages
        live_df = df[df["is_live"] == True]
        object_df = df[df["is_live"] == False]

        summary = {
            "overall": {
                "clip_i": avg_clip_i,
                "dino": avg_dino,
                "clip_t": avg_clip_t,
                "num_subjects": len(df),
            },
            "live_subjects": {
                "clip_i": live_df["clip_i"].mean() if len(live_df) > 0 else None,
                "dino": live_df["dino"].mean() if len(live_df) > 0 else None,
                "clip_t": live_df["clip_t"].mean() if len(live_df) > 0 else None,
                "num_subjects": len(live_df),
            },
            "object_subjects": {
                "clip_i": object_df["clip_i"].mean() if len(object_df) > 0 else None,
                "dino": object_df["dino"].mean() if len(object_df) > 0 else None,
                "clip_t": object_df["clip_t"].mean() if len(object_df) > 0 else None,
                "num_subjects": len(object_df),
            },
        }

        # Save results
        df.to_csv(results_dir / "per_subject_results.csv", index=False)
        with open(results_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Print summary
        print("\n" + "=" * 60)
        print("DREAMBENCH EVALUATION RESULTS")
        print("=" * 60)
        print(f"\nOverall ({len(df)} subjects):")
        print(f"  CLIP-I (subject fidelity): {avg_clip_i:.4f}")
        print(f"  DINO (subject fidelity):   {avg_dino:.4f}")
        print(f"  CLIP-T (text alignment):   {avg_clip_t:.4f}")

        if len(live_df) > 0:
            print(f"\nLive subjects ({len(live_df)} subjects):")
            print(f"  CLIP-I: {live_df['clip_i'].mean():.4f}")
            print(f"  DINO:   {live_df['dino'].mean():.4f}")
            print(f"  CLIP-T: {live_df['clip_t'].mean():.4f}")

        if len(object_df) > 0:
            print(f"\nObject subjects ({len(object_df)} subjects):")
            print(f"  CLIP-I: {object_df['clip_i'].mean():.4f}")
            print(f"  DINO:   {object_df['dino'].mean():.4f}")
            print(f"  CLIP-T: {object_df['clip_t'].mean():.4f}")

        print(f"\nResults saved to {results_dir}/")


if __name__ == "__main__":
    main()
