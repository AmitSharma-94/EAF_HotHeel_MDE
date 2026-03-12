"""
infer_finetuned.py
==================
Run inference with a fine-tuned Depth Anything V2 checkpoint.

Loads the checkpoint saved by finetune_depth_anything.py and predicts depth
for one or more images.  Outputs a colourised depth map and prints the
predicted metric depth at the hot-heel bounding-box centre.

Usage
─────
  python infer_finetuned.py \\
      --checkpoint checkpoints/final_vitl.pt \\
      --image path/to/image.jpg

  # Batch mode (folder of images)
  python infer_finetuned.py \\
      --checkpoint checkpoints/best_vitl.pt \\
      --folder path/to/images/ \\
      --out-dir inference_results
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from depth_utils import (
    REPO_MAP,
    NORM_MEAN,
    NORM_STD,
    IMAGE_EXTENSIONS,
    get_device,
    get_centermost_hot_heel_coords,
    image_to_tensor,
    visualise_depth,
    make_side_by_side,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Load fine-tuned model
# ═══════════════════════════════════════════════════════════════════════════════
def load_finetuned(checkpoint_path, device):
    """
    Load a fine-tuned DepthAnythingForDepthEstimation model.

    Returns: (model, input_size, max_depth, encoder_name)
    """
    from transformers import AutoModelForDepthEstimation

    ckpt = torch.load(checkpoint_path, map_location=device)

    encoder_name = ckpt.get("encoder", "vitl")
    input_size   = ckpt.get("input_size", 518)
    max_depth    = ckpt.get("max_depth", 10.0)
    epoch        = ckpt.get("epoch", "?")

    repo_id = REPO_MAP[encoder_name]
    print(f"\n  Checkpoint : {checkpoint_path}")
    print(f"  Encoder    : {encoder_name}")
    print(f"  Epoch      : {epoch}")
    print(f"  Max depth  : {max_depth} m")

    model = AutoModelForDepthEstimation.from_pretrained(repo_id)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()

    return model, input_size, max_depth, encoder_name


# ═══════════════════════════════════════════════════════════════════════════════
#  Inference
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_depth(model, image_bgr, input_size, device):
    """
    Run depth prediction on a single image.

    Returns: depth_map (H_orig, W_orig) float32 numpy array
    """
    H_orig, W_orig = image_bgr.shape[:2]

    img_t = image_to_tensor(image_bgr, input_size).to(device)

    outputs    = model(pixel_values=img_t)
    pred_depth = outputs.predicted_depth  # (1, H_out, W_out)

    pred_depth = F.interpolate(
        pred_depth.unsqueeze(1),
        size=(H_orig, W_orig),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

    return pred_depth


def run_single(model, yolo_model, image_path, input_size, device, out_dir, max_depth):
    """Predict and save results for one image."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"  ✗ Cannot read: {image_path}")
        return None

    H, W = image_bgr.shape[:2]
    
    # Run YOLO to find centermost hot heel first
    if yolo_model is not None:
        results = yolo_model(image_bgr, verbose=False)
        hot_heel_box = get_centermost_hot_heel_coords(results[0], W)
    else:
        hot_heel_box = None

    if hot_heel_box is None:
        print(f"  {image_path.name}")
        print(f"    --> Skipped: No centermost hot heel detected.")
        return None

    # Calculate depth since we have a hot heel
    depth = predict_depth(model, image_bgr, input_size, device)

    x1, y1, x2, y2 = [int(v) for v in hot_heel_box]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    
    center_depth = float(depth[cy, cx])

    # Draw bbox in green, center point in red
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(image_bgr, (cx, cy), 5, (0, 0, 255), -1)
    
    # Annotate depth on the image
    label_text = f"Depth: {center_depth:.2f}m"
    # Create background for text readability
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(image_bgr, (x1, max(y1 - th - 10, 0)), (x1 + tw + 10, max(y1, th + 10)), (0, 0, 0), -1)
    cv2.putText(image_bgr, label_text, (x1 + 5, max(y1 - 5, th + 5)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    print(f"  {image_path.name}")
    print(f"    depth range : [{depth.min():.3f}, {depth.max():.3f}] m")
    print(f"    Hot Heel metric depth: {center_depth:.3f} m")

    # Save colourised depth map
    depth_vis  = visualise_depth(depth, vmin=0, vmax=max_depth)
    out_path   = out_dir / f"{image_path.stem}_depth_finetuned.jpg"
    cv2.imwrite(str(out_path), depth_vis, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Save raw depth as .npy
    npy_path = out_dir / f"{image_path.stem}_depth_finetuned.npy"
    np.save(str(npy_path), depth)

    # Save side-by-side
    depth_resized = cv2.resize(depth_vis, (image_bgr.shape[1], image_bgr.shape[0]))
    combined = make_side_by_side(image_bgr, depth_resized)
    comb_path = out_dir / f"{image_path.stem}_comparison.jpg"
    cv2.imwrite(str(comb_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 90])

    print(f"    saved → {out_path.name}")
    
    return center_depth


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(
        description="Inference with fine-tuned Depth Anything V2 checkpoint"
    )
    p.add_argument("--checkpoint", required=True,
                   help="Path to .pt checkpoint from finetune_depth_anything.py")
    p.add_argument("--image", default=None,
                   help="Single image path")
    p.add_argument("--folder", default=None,
                   help="Folder of images for batch inference")
    p.add_argument("--yolo-weights", default=r"..\hotheel_yolo26_run_100epochs-2026\hotheel_yolo26_run_100epochs\weights\best.pt",
                   help="Path to YOLO v26 weights for hot heel detection")
    p.add_argument("--out-dir", default="inference_results",
                   help="Output directory (default: inference_results)")
    args = p.parse_args()

    if args.image is None and args.folder is None:
        print("[ERROR] Provide --image or --folder")
        sys.exit(1)

    device = get_device()

    model, input_size, max_depth, encoder = load_finetuned(
        args.checkpoint, device
    )
    
    yolo_model = None
    if args.yolo_weights and Path(args.yolo_weights).exists():
        print(f"  Loading YOLO model : {args.yolo_weights}")
        yolo_model = YOLO(args.yolo_weights)
    elif args.yolo_weights:
        print(f"  [WARN] YOLO weights not found at: {args.yolo_weights}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = IMAGE_EXTENSIONS
    
    results_list = []

    if args.image:
        d = run_single(model, yolo_model, Path(args.image), input_size, device, out_dir, max_depth)
        if d is not None:
            results_list.append((Path(args.image).name, d))
    elif args.folder:
        folder = Path(args.folder)
        images = sorted([f for f in folder.iterdir() if f.suffix.lower() in exts])
        print(f"\n  Found {len(images)} images in {folder}\n")
        for img_path in images:
            d = run_single(model, yolo_model, img_path, input_size, device, out_dir, max_depth)
            if d is not None:
                results_list.append((img_path.name, d))
                
    # Write summary if any hot heels were found
    if results_list:
        summary_file = out_dir / "batch_summary.txt"
        depths = [r[1] for r in results_list]
        avg_depth = sum(depths) / len(depths)
        min_depth = min(depths)
        max_depth_val = max(depths)
        
        with open(summary_file, "w") as f:
            f.write("Hot Heel Depth Batch Summary\n")
            f.write("============================\n\n")
            f.write(f"Images with Hot Heel: {len(results_list)}\n")
            f.write(f"Average Depth:        {avg_depth:.3f} m\n")
            f.write(f"Minimum Depth:        {min_depth:.3f} m\n")
            f.write(f"Maximum Depth:        {max_depth_val:.3f} m\n")
            f.write(f"Depth Range:          {max_depth_val - min_depth:.3f} m\n\n")
            f.write("Image Breakdown:\n")
            f.write("----------------\n")
            for img_name, d_val in results_list:
                f.write(f"{img_name}: {d_val:.3f} m\n")
                
        print(f"\n  Saved batch summary to {summary_file}")
    else:
        print("\n  Summary: No hot heels were detected in any of the images.")


if __name__ == "__main__":
    main()
