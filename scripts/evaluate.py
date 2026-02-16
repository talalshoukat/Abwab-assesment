"""
Evaluation Script

Runs the pipeline on SROIE dataset samples and compares against ground truth.
Reports per-field accuracy (exact match and fuzzy match).
"""

import argparse
import json
import logging
import os
import sys

from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.pipeline import process_image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

FIELDS = ["company", "address", "date", "total"]


def normalize(s: str) -> str:
    """Normalize a string for fuzzy comparison."""
    return " ".join(s.lower().strip().split())


def fuzzy_match(pred: str, gt: str) -> bool:
    """Check if prediction matches ground truth after normalization."""
    return normalize(pred) == normalize(gt)


def contained_match(pred: str, gt: str) -> bool:
    """Check if one string contains the other (after normalization)."""
    p, g = normalize(pred), normalize(gt)
    return p in g or g in p


def load_samples(data_dir: str = "data"):
    """Load image paths and ground truth from the downloaded dataset."""
    images_dir = os.path.join(data_dir, "images")
    gt_dir = os.path.join(data_dir, "ground_truth")

    if not os.path.exists(images_dir):
        print(f"Error: {images_dir} not found. Run 'python scripts/download_dataset.py' first.")
        sys.exit(1)

    samples = []
    for fname in sorted(os.listdir(gt_dir)):
        if not fname.endswith(".json"):
            continue
        sample_id = fname.replace(".json", "")
        img_path = os.path.join(images_dir, f"{sample_id}.jpg")
        gt_path = os.path.join(gt_dir, fname)

        if not os.path.exists(img_path):
            continue

        with open(gt_path) as f:
            gt = json.load(f)

        samples.append({"id": sample_id, "image_path": img_path, "ground_truth": gt})

    return samples


def evaluate(data_dir: str = "data", limit: int | None = None, output_path: str | None = None):
    """Run evaluation on the dataset."""
    samples = load_samples(data_dir)
    if limit:
        samples = samples[:limit]

    print(f"Evaluating {len(samples)} samples...\n")

    exact_counts = {f: 0 for f in FIELDS}
    fuzzy_counts = {f: 0 for f in FIELDS}
    contained_counts = {f: 0 for f in FIELDS}
    total = 0
    results = []

    for i, sample in enumerate(samples):
        print(f"[{i+1}/{len(samples)}] Processing {sample['id']}...")

        result = process_image(sample["image_path"])
        gt = sample["ground_truth"]
        pred = result.fields if result.success else {f: "" for f in FIELDS}

        sample_result = {
            "id": sample["id"],
            "success": result.success,
            "error": result.error,
            "str_output": result.str_output,
            "predicted": pred,
            "ground_truth": gt,
            "matches": {},
        }

        total += 1
        for field in FIELDS:
            p = pred.get(field, "")
            g = gt.get(field, "")
            exact = p.strip() == g.strip()
            fuzzy = fuzzy_match(p, g)
            contained = contained_match(p, g)

            if exact:
                exact_counts[field] += 1
            if fuzzy:
                fuzzy_counts[field] += 1
            if contained:
                contained_counts[field] += 1

            sample_result["matches"][field] = {
                "exact": exact,
                "fuzzy": fuzzy,
                "contained": contained,
            }

        results.append(sample_result)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total samples: {total}\n")

    print(f"{'Field':<12} {'Exact':>8} {'Fuzzy':>8} {'Contained':>10}")
    print("-" * 42)
    for field in FIELDS:
        e = exact_counts[field] / total * 100 if total else 0
        f_ = fuzzy_counts[field] / total * 100 if total else 0
        c = contained_counts[field] / total * 100 if total else 0
        print(f"{field:<12} {e:>7.1f}% {f_:>7.1f}% {c:>9.1f}%")

    avg_exact = sum(exact_counts.values()) / (len(FIELDS) * total) * 100 if total else 0
    avg_fuzzy = sum(fuzzy_counts.values()) / (len(FIELDS) * total) * 100 if total else 0
    print("-" * 42)
    print(f"{'Average':<12} {avg_exact:>7.1f}% {avg_fuzzy:>7.1f}%")

    # Save detailed results
    out = output_path or os.path.join(data_dir, "results.json")
    with open(out, "w") as f_out:
        json.dump(results, f_out, indent=2)
    print(f"\nDetailed results saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate pipeline on SROIE dataset")
    parser.add_argument("--data-dir", default="data", help="Path to data directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--output", default=None, help="Output path for detailed results JSON")
    args = parser.parse_args()

    evaluate(data_dir=args.data_dir, limit=args.limit, output_path=args.output)
