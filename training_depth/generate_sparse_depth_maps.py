"""
generate_sparse_depth_maps.py
==============================
Converts depth_annotations.csv (produced by annotate_hotheel_depth.py)
into sparse depth-label numpy arrays, one .npy file per image.

Each .npy file is a float32 array of shape (H, W) where:
  • pixels INSIDE the annotated hot-heel bounding box → depth_m value
  • all other pixels                                  → 0.0  (= "ignore")

These sparse maps are the training targets for fine-tuning Depth Anything V2
with a masked SILog loss.

Output folder structure
-----------------------
  <out-dir>/
    ├── image_name_1.npy
    ├── image_name_2.npy
    └── ...
  <out-dir>/preview/            (if --preview flag is given)
    ├── image_name_1_depth_label.jpg   (colour-coded visualisation)
    └── ...

Usage
-----
  python generate_sparse_depth_maps.py
  python generate_sparse_depth_maps.py --csv depth_annotations.csv \\
      --out-dir sparse_depth_labels --preview
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
#  Core conversion
# ══════════════════════════════════════════════════════════════════════════════
def csv_to_npy(csv_path: Path, out_dir: Path, make_preview: bool):
    """
    Read CSV, produce one .npy sparse depth map per row.
    """
    if not csv_path.exists():
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "preview"
    if make_preview:
        preview_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("[WARN] CSV is empty — nothing to convert.")
        return

    print(f"\n{'='*60}")
    print(f"  Sparse Depth Map Generator")
    print(f"{'─'*60}")
    print(f"  CSV rows     : {len(rows)}")
    print(f"  Output dir   : {out_dir}")
    print(f"  Previews     : {'yes' if make_preview else 'no'}")
    print(f"{'='*60}\n")

    ok_count   = 0
    fail_count = 0

    for row in rows:
        img_path = Path(row["image_path"])
        if not img_path.exists():
            print(f"  [WARN] Image not found, skipping: {img_path}")
            fail_count += 1
            continue

        # Parse bbox and depth
        try:
            x1      = int(row["x1"])
            y1      = int(row["y1"])
            x2      = int(row["x2"])
            y2      = int(row["y2"])
            depth_m = float(row["depth_m"])
        except (KeyError, ValueError) as e:
            print(f"  [WARN] Bad row for {img_path.name}: {e}. Skipping.")
            fail_count += 1
            continue

        # Read image to get H, W
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [WARN] Cannot read image: {img_path.name}. Skipping.")
            fail_count += 1
            continue

        H, W = img.shape[:2]

        # Clamp bbox to image bounds
        x1 = max(0, min(x1, W - 1))
        x2 = max(0, min(x2, W - 1))
        y1 = max(0, min(y1, H - 1))
        y2 = max(0, min(y2, H - 1))

        # Build sparse depth map (HW float32, 0 = ignore)
        depth_map = np.zeros((H, W), dtype=np.float32)
        depth_map[y1:y2 + 1, x1:x2 + 1] = depth_m   # fill entire bbox

        # Save .npy
        npy_name = img_path.stem + ".npy"
        npy_path = out_dir / npy_name
        np.save(str(npy_path), depth_map)

        # ── Optional colour-coded preview image ───────────────────────────
        if make_preview:
            _save_preview(img, depth_map, x1, y1, x2, y2, depth_m,
                          preview_dir, img_path.stem)

        print(f"  ✓  {img_path.name}  →  {npy_name}  "
              f"[bbox {x1},{y1}→{x2},{y2}  depth={depth_m:.2f}m]")
        ok_count += 1

    print(f"\n{'═'*60}")
    print(f"  Done: {ok_count} maps written, {fail_count} skipped.")
    print(f"  Output : {out_dir.resolve()}")
    if make_preview:
        print(f"  Previews: {preview_dir.resolve()}")
    print(f"{'═'*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  Preview image builder
# ══════════════════════════════════════════════════════════════════════════════
def _save_preview(original_img, depth_map, x1, y1, x2, y2,
                  depth_m, preview_dir, stem):
    """
    Save a side-by-side image:
      Left  : original image with annotated bbox drawn
      Right : depth label map visualised as a heatmap
               (annotated region = warm colours, unannotated = dark)
    """
    vis_orig = original_img.copy()
    # Draw the annotated bbox
    cv2.rectangle(vis_orig, (x1, y1), (x2, y2), (0, 220, 0), 2)
    label = f"depth={depth_m:.2f}m"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    lx = x1
    ly = max(y1 - th - 8, 0)
    cv2.rectangle(vis_orig, (lx, ly), (lx + tw + 6, ly + th + 8),
                  (0, 220, 0), -1)
    cv2.putText(vis_orig, label, (lx + 3, ly + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

    # Build depth heatmap
    # Normalise: annotated region has depth_m, background is 0.
    # Use a fixed colour for annotated region → easy to verify.
    depth_vis = np.zeros_like(original_img)
    annotated_mask = depth_map > 0
    if annotated_mask.any():
        # Fill annotated region with a heatmap colour
        # Map depth_m to INFERNO colormap (just pick a representative colour)
        norm_val = np.clip((depth_m - 1.0) / (6.0 - 1.0), 0.0, 1.0)   # 1–6m range
        colour_idx = int(norm_val * 255)
        fake_map = np.zeros((depth_map.shape[0], depth_map.shape[1]),
                            dtype=np.uint8)
        fake_map[annotated_mask] = colour_idx
        heatmap = cv2.applyColorMap(fake_map, cv2.COLORMAP_INFERNO)
        # Keep background dark
        heatmap[~annotated_mask] = [20, 20, 20]
        depth_vis = heatmap

    # Add label to depth panel
    label2 = f"Sparse label  {depth_m:.2f} m"
    cv2.putText(depth_vis, label2, (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1,
                cv2.LINE_AA)

    # Resize both to same height then concatenate
    H_orig, W_orig = vis_orig.shape[:2]
    H_dep,  W_dep  = depth_vis.shape[:2]
    if H_orig != H_dep:
        scale = H_orig / H_dep
        depth_vis = cv2.resize(depth_vis,
                               (int(W_dep * scale), H_orig),
                               interpolation=cv2.INTER_NEAREST)

    # Add thin divider
    divider = np.full((H_orig, 4, 3), 80, dtype=np.uint8)
    combined = np.concatenate([vis_orig, divider, depth_vis], axis=1)

    out_path = preview_dir / (stem + "_depth_label.jpg")
    cv2.imwrite(str(out_path), combined,
                [cv2.IMWRITE_JPEG_QUALITY, 90])


# ══════════════════════════════════════════════════════════════════════════════
#  Also export a manifest CSV listing every image → npy pair
# ══════════════════════════════════════════════════════════════════════════════
def write_manifest(csv_path: Path, out_dir: Path):
    """Write <out_dir>/manifest.csv: image_path, npy_path, depth_m"""
    manifest_path = out_dir / "manifest.csv"
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_path = Path(row["image_path"])
            npy_path = out_dir / (img_path.stem + ".npy")
            rows.append({
                "image_path": str(img_path),
                "npy_path":   str(npy_path),
                "depth_m":    row["depth_m"],
                "x1": row["x1"], "y1": row["y1"],
                "x2": row["x2"], "y2": row["y2"],
                "cx": row["cx"], "cy": row["cy"],
            })

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "npy_path", "depth_m",
                           "x1", "y1", "x2", "y2", "cx", "cy"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Manifest written: {manifest_path}")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Convert depth_annotations.csv → sparse .npy depth maps"
    )
    p.add_argument(
        "--csv", default="depth_annotations.csv",
        help="Path to annotations CSV (default: depth_annotations.csv)"
    )
    p.add_argument(
        "--out-dir", default="sparse_depth_labels",
        help="Output directory for .npy files (default: sparse_depth_labels)"
    )
    p.add_argument(
        "--preview", action="store_true",
        help="Also save side-by-side preview images for visual verification"
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    csv_path = Path(args.csv)
    out_dir  = Path(args.out_dir)

    csv_to_npy(csv_path, out_dir, args.preview)
    write_manifest(csv_path, out_dir)
