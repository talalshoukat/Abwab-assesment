"""
Interactive Viewer

Debug tool to inspect pipeline results per image. Shows:
- STR output (spatial text rendering)
- Extracted fields vs ground truth
- Per-field match/mismatch highlighting

Usage:
    python scripts/viewer.py --index 0           # View a specific sample
    python scripts/viewer.py --index 0 --live     # Run pipeline live (not from saved results)
    python scripts/viewer.py --results data/results.json --index 5
    python scripts/viewer.py --browse             # Browse all results interactively
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

console = Console()
FIELDS = ["company", "address", "date", "total"]


def load_results(results_path: str) -> list[dict]:
    with open(results_path) as f:
        return json.load(f)


def display_sample(sample: dict, show_str: bool = True):
    """Display a single sample result with rich formatting."""
    console.rule(f"[bold blue]Sample: {sample['id']}")

    # STR Output
    if show_str and sample.get("str_output"):
        console.print(Panel(
            sample["str_output"],
            title="[bold cyan]STR Output (Spatial Text Rendering)",
            border_style="cyan",
            expand=False,
        ))

    # Comparison table
    table = Table(title="Field Comparison", box=box.ROUNDED, show_lines=True)
    table.add_column("Field", style="bold", width=10)
    table.add_column("Predicted", width=40)
    table.add_column("Ground Truth", width=40)
    table.add_column("Match", width=8, justify="center")

    gt = sample.get("ground_truth", {})
    pred = sample.get("predicted", {})
    matches = sample.get("matches", {})

    for field in FIELDS:
        p = pred.get(field, "")
        g = gt.get(field, "")
        m = matches.get(field, {})

        if m.get("exact"):
            match_str = Text("EXACT", style="bold green")
        elif m.get("fuzzy"):
            match_str = Text("FUZZY", style="bold yellow")
        elif m.get("contained"):
            match_str = Text("PARTIAL", style="bold yellow")
        else:
            match_str = Text("MISS", style="bold red")

        table.add_row(field, p or "(empty)", g or "(empty)", match_str)

    console.print(table)

    if sample.get("error"):
        console.print(f"[bold red]Error: {sample['error']}")

    console.print()


def run_live(index: int, data_dir: str = "data"):
    """Run the pipeline live on a specific sample and display results."""
    from scripts.evaluate import load_samples, normalize
    from src.pipeline import process_image

    samples = load_samples(data_dir)
    if index >= len(samples):
        console.print(f"[red]Index {index} out of range (max {len(samples) - 1})")
        return

    sample = samples[index]
    console.print(f"[bold]Running pipeline on {sample['id']}...")

    result = process_image(sample["image_path"])
    gt = sample["ground_truth"]
    pred = result.fields if result.success else {f: "" for f in FIELDS}

    # Build matches
    matches = {}
    for field in FIELDS:
        p = pred.get(field, "")
        g = gt.get(field, "")
        np_, ng = normalize(p), normalize(g)
        matches[field] = {
            "exact": p.strip() == g.strip(),
            "fuzzy": np_ == ng,
            "contained": np_ in ng or ng in np_,
        }

    display_sample({
        "id": sample["id"],
        "str_output": result.str_output,
        "predicted": pred,
        "ground_truth": gt,
        "matches": matches,
        "error": result.error,
    })


def browse_results(results_path: str):
    """Interactive browser for all results."""
    results = load_results(results_path)
    idx = 0

    while True:
        display_sample(results[idx])
        console.print(f"[dim]Showing {idx + 1} / {len(results)}[/dim]")
        console.print("[dim]Commands: (n)ext, (p)rev, (q)uit, or enter a number[/dim]")

        try:
            cmd = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            break

        if cmd in ("q", "quit"):
            break
        elif cmd in ("n", "next", ""):
            idx = min(idx + 1, len(results) - 1)
        elif cmd in ("p", "prev"):
            idx = max(idx - 1, 0)
        elif cmd.isdigit():
            new_idx = int(cmd)
            if 0 <= new_idx < len(results):
                idx = new_idx
            else:
                console.print(f"[red]Invalid index. Range: 0-{len(results) - 1}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive pipeline result viewer")
    parser.add_argument("--index", type=int, default=None, help="View a specific sample by index")
    parser.add_argument("--results", default="data/results.json", help="Path to results JSON")
    parser.add_argument("--data-dir", default="data", help="Path to data directory")
    parser.add_argument("--live", action="store_true", help="Run pipeline live instead of using saved results")
    parser.add_argument("--browse", action="store_true", help="Browse all results interactively")
    parser.add_argument("--no-str", action="store_true", help="Hide STR output in display")
    args = parser.parse_args()

    if args.live and args.index is not None:
        run_live(args.index, args.data_dir)
    elif args.browse:
        if not os.path.exists(args.results):
            console.print(f"[red]Results file not found: {args.results}")
            console.print("[yellow]Run 'python scripts/evaluate.py' first, or use --live --index N")
            sys.exit(1)
        browse_results(args.results)
    elif args.index is not None:
        if not os.path.exists(args.results):
            console.print(f"[red]Results file not found: {args.results}")
            console.print("[yellow]Run 'python scripts/evaluate.py' first, or use --live --index N")
            sys.exit(1)
        results = load_results(args.results)
        if args.index >= len(results):
            console.print(f"[red]Index {args.index} out of range (max {len(results) - 1})")
            sys.exit(1)
        display_sample(results[args.index], show_str=not args.no_str)
    else:
        parser.print_help()
