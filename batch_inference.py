"""
Batch inference script — processes all images in a folder.
Reuses YOLO and Depth models across images for efficiency.
Outputs go to: outputs/<folder_name>/<image_name>/
Skips depth estimation if both hot heel and furnace top are not detected.
A summary with statistics is printed at the end and saved to the batch folder.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from single_image_inference import (
    load_yolo_model,
    load_depth_model,
    process_image,
)
from depth_models import AVAILABLE as DEPTH_BACKENDS, MODEL_SIZES


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp'}


# ═══════════════════════════════════════════════════════════════════════════════
# Batch Summary
# ═══════════════════════════════════════════════════════════════════════════════


def _fmt(val, fmt=".2f"):
    return f"{val:{fmt}}" if val is not None else "N/A"


def _stat_line(label, values, unit=""):
    return (f"  {label:<35} avg={np.mean(values):>7.2f}{unit}  "
            f"min={np.min(values):>7.2f}{unit}  "
            f"max={np.max(values):>7.2f}{unit}  "
            f"std={np.std(values):>6.2f}{unit}")


def print_batch_summary(all_results, output_dir, elapsed,
                        weights_path, depth_model_name):
    """Print and save aggregate statistics."""
    total = len(all_results)
    with_hh = sum(1 for r in all_results if r['has_hot_heel'])
    with_ft = sum(1 for r in all_results if r['has_furnace_top'])
    with_both = sum(1 for r in all_results if r['has_both'])
    skipped = sum(1 for r in all_results if r.get('skipped', False))

    # Collect values from images with both detections
    hh_rel, ft_rel, empty_rel = [], [], []
    hh_met, ft_met, empty_met = [], [], []

    for r in all_results:
        if not r['has_both'] or not r['distances']:
            continue
        for _, rel, _, metric in r['hot_heels']:
            hh_rel.append(rel)
            if metric is not None:
                hh_met.append(metric)
        for _, rel, _, metric in r['furnace_tops']:
            ft_rel.append(rel)
            if metric is not None:
                ft_met.append(metric)
        for _, _, diff, _, _, metric_empty, _, _ in r['distances']:
            empty_rel.append(diff)
            if metric_empty is not None:
                empty_met.append(metric_empty)

    sep = "=" * 80
    thin = "─" * 80
    lines = [
        "", sep,
        "BATCH SUMMARY",
        sep,
        "",
        "  Models:",
        f"    YOLO weights:     {weights_path}",
        f"    Depth model:      {depth_model_name}",
        f"    Calibration:      Inverse depth, rim ref = 1.575m",
        "",
        thin,
        "  Detection Results:",
        thin,
        f"    Total images:                    {total}",
    ]

    if total:
        lines += [
            f"    Hot heel detected:               {with_hh:>4} / {total}  ({with_hh/total*100:.0f}%)",
            f"    Furnace top detected:            {with_ft:>4} / {total}  ({with_ft/total*100:.0f}%)",
            f"    Both detected (depth computed):  {with_both:>4} / {total}  ({with_both/total*100:.0f}%)",
            f"    Skipped (no depth):              {skipped:>4} / {total}  ({skipped/total*100:.0f}%)",
        ]
    lines.append("")

    if with_both > 0 and empty_met:
        # Metric statistics
        lines += [
            thin,
            f"  Metric Depth Statistics ({with_both} images):",
            thin,
            _stat_line("Furnace rim depth (metric):", ft_met, "m"),
            _stat_line("Hot heel depth (metric):", hh_met, "m"),
            _stat_line("Empty cylinder depth (metric):", empty_met, "m"),
            "",
        ]

        # Relative statistics
        lines += [
            thin,
            f"  Relative Depth Statistics ({with_both} images):",
            thin,
            _stat_line("Furnace rim (relative):", ft_rel),
            _stat_line("Hot heel (relative):", hh_rel),
            _stat_line("Depth difference (relative):", empty_rel),
            "",
        ]

        # Per-image breakdown
        hdr = (f"  {'Image':<28} "
               f"{'Rim(rel)':>9} {'Heel(rel)':>9} {'Diff(rel)':>9} │ "
               f"{'Rim(m)':>8} {'Heel(m)':>8} {'Empty(m)':>9}")
        lines += [
            thin,
            "  Per-Image Breakdown:",
            thin,
            hdr,
            f"  {'─'*28} {'─'*9} {'─'*9} {'─'*9} │ {'─'*8} {'─'*8} {'─'*9}",
        ]

        for r in all_results:
            if not r['has_both'] or not r['distances']:
                continue
            ft_r = r['furnace_tops'][0][1] if r['furnace_tops'] else None
            hh_r = r['hot_heels'][0][1] if r['hot_heels'] else None
            diff_r = r['distances'][0][2] if r['distances'] else None
            ft_m = r['furnace_tops'][0][3] if r['furnace_tops'] else None
            hh_m = r['hot_heels'][0][3] if r['hot_heels'] else None
            ed_m = r['distances'][0][5] if r['distances'] else None

            lines.append(
                f"  {r['image']:<28} "
                f"{_fmt(ft_r):>9} {_fmt(hh_r):>9} {_fmt(diff_r):>9} │ "
                f"{_fmt(ft_m):>8} {_fmt(hh_m):>8} {_fmt(ed_m):>9}"
            )
        lines.append("")

    else:
        lines.append("  No images had both hot heel and furnace top detected.")
        lines.append("")

    # Skipped images
    skipped_imgs = [r for r in all_results if r.get('skipped', False)]
    if skipped_imgs:
        lines += [thin, "  Skipped Images (missing detection):", thin]
        for r in skipped_imgs:
            missing = []
            if not r['has_hot_heel']:
                missing.append("hot heel")
            if not r['has_furnace_top']:
                missing.append("furnace top")
            lines.append(f"    {r['image']:<30} missing: {', '.join(missing)}")
        lines.append("")

    # Timing
    lines += [
        thin,
        f"  Total time: {elapsed:.1f}s"
        + (f"  ({elapsed/total:.1f}s avg per image)" if total else ""),
        sep,
    ]

    summary = "\n".join(lines)
    print(summary)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "batch_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\nSummary saved to: {summary_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Batch YOLO + Depth inference on a folder of images"
    )
    default_weights = r"hotheel_yolo26_run_100epochs-2026\hotheel_yolo26_run_100epochs\weights\best.pt"

    parser.add_argument("--folder", type=str, required=True,
                        help="Path to folder containing input images")
    parser.add_argument("--weights", type=str, default=default_weights)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--depth-backend", choices=DEPTH_BACKENDS,
                        default='depth_anything',
                        help=f"Depth model backend: {DEPTH_BACKENDS}")
    size_help = " | ".join(f"{k}: {v}" for k, v in MODEL_SIZES.items())
    parser.add_argument("--depth-size", type=str, default='vitl',
                        help=f"Model size/variant per backend — {size_help}")
    parser.add_argument("--depth-mode", choices=['inverse', 'linear'], default='inverse',
                        help="Depth scaling: inverse (Scale/Rel) or linear (a*Rel+b)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    # Collect images
    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"No images found in {folder}")
        return

    output_base = Path("outputs") / f"{folder.name}_{args.depth_backend}_{args.depth_size}"

    # Load models ONCE
    print(f"Found {len(images)} images in {folder}\n")
    print("=" * 70)
    print("LOADING MODELS (one-time)")
    print("=" * 70)
    yolo_model = load_yolo_model(args.weights)
    model_names = yolo_model.names
    depth_model = load_depth_model(args.depth_backend, args.depth_size)

    # Process each image
    all_results = []
    start_time = time.time()

    for i, image_path in enumerate(images, 1):
        print(f"\n{'━'*70}")
        print(f"  [{i}/{len(images)}] {image_path.name}")
        print(f"{'━'*70}")

        try:
            result = process_image(
                image_path=str(image_path),
                conf_threshold=args.conf,
                yolo_model=yolo_model,
                depth_model=depth_model,
                model_names=model_names,
                output_base=str(output_base),
                require_both=True,
                depth_mode=args.depth_mode,
            )
            all_results.append(result)
        except Exception as e:
            print(f"  ❌ Error: {e}")
            all_results.append({
                'image': image_path.name,
                'has_hot_heel': False,
                'has_furnace_top': False,
                'has_both': False,
                'hot_heels': [],
                'furnace_tops': [],
                'distances': [],
                'skipped': True,
            })

    elapsed = time.time() - start_time
    print_batch_summary(all_results, output_base, elapsed,
                        args.weights, depth_model.name)


if __name__ == "__main__":
    main()
