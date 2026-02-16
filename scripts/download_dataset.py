"""Download the SROIE dataset from HuggingFace and save locally."""

import json
import os
import sys

from datasets import load_dataset


def download_sroie(output_dir: str = "data") -> None:
    """Download SROIE dataset images and ground truth to local directory."""
    images_dir = os.path.join(output_dir, "images")
    gt_dir = os.path.join(output_dir, "ground_truth")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    print("Loading dataset from HuggingFace...")
    ds = load_dataset("abwabai/sroie-donut")

    for split_name in ds:
        split = ds[split_name]
        print(f"Processing split '{split_name}' with {len(split)} samples...")

        for idx, sample in enumerate(split):
            sample_id = f"{split_name}_{idx}"

            # Save image
            image = sample["image"]
            image_path = os.path.join(images_dir, f"{sample_id}.jpg")
            image.save(image_path)

            # Parse and save ground truth
            gt_raw = sample.get("ground_truth", "")
            try:
                gt_parsed = json.loads(gt_raw)
                # The dataset wraps fields inside {"gt_parse": {...}}
                gt_fields = gt_parsed.get("gt_parse", gt_parsed)
            except (json.JSONDecodeError, TypeError):
                gt_fields = {"raw": gt_raw}

            gt_path = os.path.join(gt_dir, f"{sample_id}.json")
            with open(gt_path, "w") as f:
                json.dump(gt_fields, f, indent=2)

        print(f"  Saved {len(split)} images and ground truth files.")

    print(f"Dataset downloaded to {output_dir}/")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data"
    download_sroie(out)
