"""
annotate_hotheel_depth.py
=========================
Interactive tool to manually assign metric depth values (in metres) to the
centermost hot-heel bounding box in each image.

Workflow
--------
1. Scans every image in --image-dir (default: EAF_HotHeel-2/train).
2. Runs YOLO to detect the centermost hot-heel bbox.
3. Shows the image in an OpenCV window with:
     - GREEN  box  → hot heel (the one that will be annotated)
     - ORANGE box  → other hot-heel detections (ignored)
     - BLUE   box  → furnace_top
4. In the TERMINAL it prints the image name and prompts you to type a depth.
5. Your answer is appended to depth_annotations.csv (resumable across sessions).
6. Press Ctrl-C at any time — progress is saved.

Controls (terminal prompt)
--------------------------
  <number>   : assign that depth in metres  (e.g. 3.2)
  s / skip   : skip this image (no annotation written)
  q / quit   : stop and save everything so far

Output
------
  depth_annotations.csv  (same folder as this script)
    columns: image_path, x1, y1, x2, y2, cx, cy, depth_m

Usage
-----
  python annotate_hotheel_depth.py
  python annotate_hotheel_depth.py --image-dir path/to/images --conf 0.3
  python annotate_hotheel_depth.py --image-dir path/to/images --out annotations.csv
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ─── Default paths ────────────────────────────────────────────────────────────
DEFAULT_WEIGHTS = (
    r"hotheel_yolo26_run_100epochs-2026"
    r"\hotheel_yolo26_run_100epochs\weights\best.pt"
)
DEFAULT_IMAGE_DIR = r"EAF_HotHeel-2\train"
DEFAULT_OUT_CSV   = "depth_annotations.csv"

# ─── Depth range guidance shown to the user ───────────────────────────────────
DEPTH_MIN = 2.9
DEPTH_MAX = 3.7

# ─── Colours (BGR) ────────────────────────────────────────────────────────────
COL_HOTHEEL_MAIN  = (0,   220,  0  )   # bright green  — annotated box
COL_HOTHEEL_OTHER = (0,   140, 255)    # orange        — ignored boxes
COL_FURNACE_TOP   = (255, 80,  30 )    # blue          — furnace top
COL_CENTER_DOT    = (255, 255, 255)    # white dot at bbox centre
COL_OVERLAY_BG    = (30,   30,  30)    # dark panel background


# ══════════════════════════════════════════════════════════════════════════════
#  Helper: pick the centermost hot-heel bbox
# ══════════════════════════════════════════════════════════════════════════════
def get_centermost_hot_heel(boxes, names, image_width):
    """
    Returns the box index of the hot-heel closest to the horizontal
    centre of the image (or of the furnace_top bbox if detected).
    Also returns lists of (main_idx, other_idxs, furnace_idxs).
    """
    hh_idxs   = []
    ft_idxs   = []
    ft_cx     = image_width / 2.0   # fallback reference

    for i, box in enumerate(boxes):
        cls_name = names[int(box.cls[0].item())].lower()
        if "hot" in cls_name and "heel" in cls_name:
            hh_idxs.append(i)
        elif "furnace" in cls_name or "top" in cls_name:
            ft_idxs.append(i)

    # Use furnace_top centre if available
    if ft_idxs:
        ft_box = boxes[ft_idxs[0]]
        x1, _, x2, _ = ft_box.xyxy[0].cpu().numpy()
        ft_cx = (x1 + x2) / 2.0

    if not hh_idxs:
        return None, [], ft_idxs

    # Find hh closest to ft_cx
    best_idx  = None
    best_dist = float("inf")
    for i in hh_idxs:
        x1, _, x2, _ = boxes[i].xyxy[0].cpu().numpy()
        hh_cx = (x1 + x2) / 2.0
        dist  = abs(hh_cx - ft_cx)
        if dist < best_dist:
            best_dist = dist
            best_idx  = i

    other_idxs = [i for i in hh_idxs if i != best_idx]
    return best_idx, other_idxs, ft_idxs


# ══════════════════════════════════════════════════════════════════════════════
#  Helper: draw the annotated preview image
# ══════════════════════════════════════════════════════════════════════════════
def build_preview(image, boxes, names, main_idx, other_idxs, ft_idxs,
                  image_name, current_num, total_num):
    vis = image.copy()
    h, w = vis.shape[:2]

    def draw_box(idx, color, label_prefix=""):
        box = boxes[idx]
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
        conf = float(box.conf[0].item())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cls_name = names[int(box.cls[0].item())]

        # Bounding box
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # Centre dot
        cv2.circle(vis, (cx, cy), 6, COL_CENTER_DOT, -1)
        cv2.circle(vis, (cx, cy), 7, color, 2)

        # Label background + text
        label = f"{label_prefix}{cls_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lx, ly = x1, max(y1 - th - 8, 0)
        cv2.rectangle(vis, (lx, ly), (lx + tw + 6, ly + th + 6), color, -1)
        cv2.putText(vis, label, (lx + 3, ly + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)

    # Draw other hot heels first (dimmer)
    for i in other_idxs:
        draw_box(i, COL_HOTHEEL_OTHER, "")

    # Draw furnace tops
    for i in ft_idxs:
        draw_box(i, COL_FURNACE_TOP, "")

    # Draw main hot heel (on top, brighter)
    if main_idx is not None:
        draw_box(main_idx, COL_HOTHEEL_MAIN, "► ")

        # Also shade the bbox region lightly
        box = boxes[main_idx]
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
        overlay = vis.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), COL_HOTHEEL_MAIN, -1)
        cv2.addWeighted(overlay, 0.12, vis, 0.88, 0, vis)

    # ── Top info bar ─────────────────────────────────────────────────────────
    bar_h = 42
    cv2.rectangle(vis, (0, 0), (w, bar_h), COL_OVERLAY_BG, -1)
    progress = f"[{current_num}/{total_num}]  {image_name}"
    hint     = f"Type depth ({DEPTH_MIN}–{DEPTH_MAX} m) in terminal | s=skip | q=quit"
    cv2.putText(vis, progress, (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 240, 200), 1, cv2.LINE_AA)
    cv2.putText(vis, hint, (8, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 200, 255), 1, cv2.LINE_AA)

    # ── Legend in bottom-left corner ─────────────────────────────────────────
    legend_items = [
        (COL_HOTHEEL_MAIN,  "Hot Heel (annotate this)"),
        (COL_HOTHEEL_OTHER, "Hot Heel (ignored)"),
        (COL_FURNACE_TOP,   "Furnace Top"),
    ]
    lx0, ly0 = 8, h - 10 - len(legend_items) * 22
    for i, (col, lbl) in enumerate(legend_items):
        ly = ly0 + i * 22
        cv2.rectangle(vis, (lx0, ly), (lx0 + 16, ly + 14), col, -1)
        cv2.putText(vis, lbl, (lx0 + 22, ly + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1,
                    cv2.LINE_AA)

    return vis


# ══════════════════════════════════════════════════════════════════════════════
#  Load already-annotated images from CSV (for resume support)
# ══════════════════════════════════════════════════════════════════════════════
def load_done_images(csv_path):
    done = set()
    if not Path(csv_path).exists():
        return done
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            done.add(row["image_path"])
    return done


# ══════════════════════════════════════════════════════════════════════════════
#  Main annotation loop
# ══════════════════════════════════════════════════════════════════════════════
def annotate(args):
    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"[ERROR] YOLO weights not found: {weights_path}")
        sys.exit(1)

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"[ERROR] Image directory not found: {image_dir}")
        sys.exit(1)

    # Collect images
    exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}
    all_images = sorted([p for p in image_dir.iterdir()
                         if p.suffix.lower() in exts])
    if not all_images:
        print(f"[ERROR] No images found in {image_dir}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  EAF Hot Heel Depth Annotation Tool")
    print(f"{'='*60}")
    print(f"  Images found : {len(all_images)}")
    print(f"  YOLO weights : {weights_path}")
    print(f"  Output CSV   : {args.out}")
    print(f"  Depth range  : {DEPTH_MIN} – {DEPTH_MAX} m")
    print(f"{'='*60}\n")

    # Resume support
    done_images = load_done_images(args.out)
    remaining   = [p for p in all_images if str(p) not in done_images]
    skipped_early = len(all_images) - len(remaining)
    if skipped_early:
        print(f"  Resuming: {skipped_early} images already annotated, "
              f"{len(remaining)} remaining.\n")

    if not remaining:
        print("  All images already annotated. Nothing left to do.")
        return

    # Load YOLO
    print("Loading YOLO model …")
    model = YOLO(str(weights_path))
    names = model.names
    print(f"  Classes: {names}\n")

    # CSV writer (append mode so we can resume)
    csv_exists = Path(args.out).exists()
    csv_file   = open(args.out, "a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(
            ["image_path", "x1", "y1", "x2", "y2", "cx", "cy", "depth_m"]
        )
        csv_file.flush()

    total         = len(remaining)
    annotated_cnt = 0
    skipped_cnt   = 0
    no_detect_cnt = 0

    try:
        for idx, img_path in enumerate(remaining, start=1):
            print(f"\n[{idx}/{total}] {img_path.name}")

            # ── Load image ───────────────────────────────────────────────────
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"  ⚠  Could not read image. Skipping.")
                skipped_cnt += 1
                continue

            h, w = image.shape[:2]

            # ── Run YOLO ─────────────────────────────────────────────────────
            results = model(image, conf=args.conf, verbose=False)
            boxes   = results[0].boxes

            main_idx, other_idxs, ft_idxs = get_centermost_hot_heel(
                boxes, names, w
            )

            if main_idx is None:
                print(f"  ✗ No hot-heel detected. Skipping.")
                no_detect_cnt += 1
                # Still show the image briefly so user can see
                preview = build_preview(image, boxes, names,
                                        None, [], ft_idxs,
                                        img_path.name, idx + skipped_early,
                                        len(all_images))
                preview = _fit_to_screen(preview, args.max_display_width)
                cv2.imshow("EAF Depth Annotator", preview)
                cv2.waitKey(600)
                continue

            # ── Get bbox info ────────────────────────────────────────────────
            x1, y1, x2, y2 = [int(v) for v in
                               boxes[main_idx].xyxy[0].cpu().numpy()]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            print(f"  Hot heel bbox : [{x1}, {y1}, {x2}, {y2}]  "
                  f"centre: ({cx}, {cy})")

            # ── Build and show preview ────────────────────────────────────────
            preview = build_preview(image, boxes, names,
                                    main_idx, other_idxs, ft_idxs,
                                    img_path.name, idx + skipped_early,
                                    len(all_images))
            preview = _fit_to_screen(preview, args.max_display_width)
            cv2.imshow("EAF Depth Annotator", preview)
            cv2.waitKey(1)   # refresh window without blocking

            # ── Terminal prompt ──────────────────────────────────────────────
            while True:
                try:
                    raw = input(
                        f"  Depth [{DEPTH_MIN}–{DEPTH_MAX} m] "
                        f"(or s=skip, q=quit): "
                    ).strip().lower()
                except EOFError:
                    raw = "q"

                if raw in ("q", "quit"):
                    print("\n  Quit requested. Progress saved.")
                    csv_file.close()
                    cv2.destroyAllWindows()
                    _print_summary(annotated_cnt, skipped_cnt,
                                   no_detect_cnt, args.out)
                    return

                if raw in ("s", "skip", ""):
                    print(f"  → Skipped.")
                    skipped_cnt += 1
                    break

                try:
                    depth = float(raw)
                except ValueError:
                    print(f"  ✗ Enter a number (e.g. 3.2), 's' to skip, "
                          f"or 'q' to quit.")
                    continue

                # Soft range warning (not enforced — user knows best)
                if not (DEPTH_MIN - 0.5 <= depth <= DEPTH_MAX + 0.5):
                    confirm = input(
                        f"  ⚠  {depth} m is outside the expected range "
                        f"({DEPTH_MIN}–{DEPTH_MAX} m). "
                        f"Accept anyway? [y/N]: "
                    ).strip().lower()
                    if confirm not in ("y", "yes"):
                        continue   # re-ask

                # Write to CSV
                csv_writer.writerow(
                    [str(img_path), x1, y1, x2, y2, cx, cy, depth]
                )
                csv_file.flush()
                print(f"  ✓ Saved  depth = {depth} m")
                annotated_cnt += 1
                break

    except KeyboardInterrupt:
        print("\n\n  Interrupted. Progress saved.")

    finally:
        csv_file.close()
        cv2.destroyAllWindows()

    _print_summary(annotated_cnt, skipped_cnt, no_detect_cnt, args.out)


# ══════════════════════════════════════════════════════════════════════════════
#  Utility helpers
# ══════════════════════════════════════════════════════════════════════════════
def _fit_to_screen(image, max_w):
    """Resize image to fit within max_w pixels wide (keeps aspect ratio)."""
    h, w = image.shape[:2]
    if w <= max_w:
        return image
    scale = max_w / w
    return cv2.resize(image, (max_w, int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def _print_summary(annotated, skipped, no_detect, csv_path):
    print(f"\n{'='*60}")
    print(f"  Session summary")
    print(f"{'─'*60}")
    print(f"  Annotated this session : {annotated}")
    print(f"  Skipped (manual)       : {skipped}")
    print(f"  Skipped (no detection) : {no_detect}")
    print(f"  Annotations saved to   : {csv_path}")
    print(f"{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Interactive hot-heel metric depth annotator"
    )
    p.add_argument(
        "--weights", default=DEFAULT_WEIGHTS,
        help=f"YOLO weights (.pt). Default: {DEFAULT_WEIGHTS}"
    )
    p.add_argument(
        "--image-dir", default=DEFAULT_IMAGE_DIR,
        help=f"Folder of images to annotate. Default: {DEFAULT_IMAGE_DIR}"
    )
    p.add_argument(
        "--out", default=DEFAULT_OUT_CSV,
        help=f"Output CSV path. Default: {DEFAULT_OUT_CSV}"
    )
    p.add_argument(
        "--conf", type=float, default=0.25,
        help="YOLO confidence threshold (default: 0.25)"
    )
    p.add_argument(
        "--max-display-width", type=int, default=1280,
        help="Max pixel width for the display window (default: 1280)"
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    annotate(args)
