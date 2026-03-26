"""
infer_finetuned.py
==================
Run inference with a fine-tuned depth model.
Supports Depth Anything V2, Depth Anything V3, and ZoeDepth checkpoints.

Outputs a colourised depth map and prints the
predicted metric depth at the hot-heel bounding-box centre.

Usage
─────
  # Single image DA2
  python batch_inference_trained_depth.py \
      --model-type da2 \
      --checkpoint training_depth/checkpoints/final_vitl.pt \
      --image path/to/image.jpg

  # Batch mode ZoeDepth
  python batch_inference_trained_depth.py \
      --model-type zoe \
      --checkpoint training_depth/checkpoints_zoe_nordost/final_zoe_ZoeD_N.pt \
      --folder path/to/images/ \
      --out-dir inference_results_zoe
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

from training_depth.helpers.depth_utils import (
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


def _patch_beit_drop_path():
    try:
        from timm.models.beit import Block as BeitBlock
        if not hasattr(BeitBlock, "drop_path"):
            def _drop_path_compat(self):
                return self.drop_path1
            BeitBlock.drop_path = property(_drop_path_compat)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
#  Load fine-tuned model
# ═══════════════════════════════════════════════════════════════════════════════
def load_finetuned(checkpoint_path, model_type, device):
    """
    Load a fine-tuned model of the specified type.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)

    encoder_name = ckpt.get("encoder", "vitl" if model_type != "zoe" else "ZoeD_N")
    input_size   = ckpt.get("input_size", 518)
    max_depth    = ckpt.get("max_depth", 10.0)
    epoch        = ckpt.get("epoch", "?")

    print(f"\n  Model Type : {model_type.upper()}")
    print(f"  Checkpoint : {checkpoint_path}")
    print(f"  Encoder    : {encoder_name}")
    print(f"  Epoch      : {epoch}")
    print(f"  Max depth  : {max_depth} m")

    if model_type == "da2":
        from transformers import AutoModelForDepthEstimation
        repo_id = REPO_MAP[encoder_name]
        model = AutoModelForDepthEstimation.from_pretrained(repo_id)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

    elif model_type == "da3":
        da3_repo_path = Path(__file__).parent / "Depth-Anything-3"
        if not da3_repo_path.exists():
            da3_repo_path = Path(__file__).parent / "Depth-Anything-3-main"
        src_path = da3_repo_path / "src"
        if str(src_path) not in sys.path:
            sys.path.append(str(src_path))
        from depth_anything_3.api import DepthAnything3

        REPO_MAP_V3 = {
            "vits": "da3-small",
            "vitb": "da3-base",
            "vitl": "da3-large",
        }
        repo_model_name = REPO_MAP_V3.get(encoder_name, encoder_name)
        model = DepthAnything3(model_name=repo_model_name)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)

    elif model_type == "zoe":
        _patch_beit_drop_path()
        original_load_state_dict = torch.nn.Module.load_state_dict
        def lenient_load(self, state_dict, strict=True, assign=False):
            clean_dict = {
                k: v for k, v in state_dict.items() 
                if "relative_position_index" not in k
            }
            return original_load_state_dict(self, clean_dict, strict=False, assign=assign)
            
        torch.nn.Module.load_state_dict = lenient_load
        try:
            model = torch.hub.load("isl-org/ZoeDepth", encoder_name, pretrained=False, trust_repo=True)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
        finally:
            torch.nn.Module.load_state_dict = original_load_state_dict
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device).eval()
    return model, input_size, max_depth, encoder_name


# ═══════════════════════════════════════════════════════════════════════════════
#  Inference
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def predict_depth(model, model_type, image_bgr, input_size, device):
    H_orig, W_orig = image_bgr.shape[:2]
    img_t = image_to_tensor(image_bgr, input_size).to(device)

    if model_type == "da2":
        outputs = model(pixel_values=img_t)
        pred_depth = outputs.predicted_depth.unsqueeze(1)
        
    elif model_type == "da3":
        # DA3 expects 5D input: [B, S, C, H, W] where sequence_length (S) = 1 for images
        outputs = model.model(x=img_t.unsqueeze(1))
        pred_depth = outputs["depth"]
        if pred_depth.dim() == 3:
            pred_depth = pred_depth.unsqueeze(1)
            
    elif model_type == "zoe":
        outputs = model(img_t)
        if isinstance(outputs, dict) and "metric_depth" in outputs:
            pred_depth = outputs["metric_depth"]
        else:
            pred_depth = outputs
            
    # Interpolate back to original resolution
    pred_depth = F.interpolate(
        pred_depth,
        size=(H_orig, W_orig),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

    return pred_depth


def run_single(model, model_type, yolo_model, image_path, input_size, device, out_dir, max_depth):
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"  ✗ Cannot read: {image_path}")
        return None

    H, W = image_bgr.shape[:2]
    
    if yolo_model is not None:
        results = yolo_model(image_bgr, verbose=False)
        hot_heel_box = get_centermost_hot_heel_coords(results[0], W)
    else:
        hot_heel_box = None

    if hot_heel_box is None:
        print(f"  {image_path.name}")
        print(f"    --> Skipped: No centermost hot heel detected.")
        return None

    depth = predict_depth(model, model_type, image_bgr, input_size, device)

    x1, y1, x2, y2 = [int(v) for v in hot_heel_box]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    
    center_depth = float(depth[cy, cx])

    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(image_bgr, (cx, cy), 5, (0, 0, 255), -1)
    
    label_text = f"Depth: {center_depth:.2f}m"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(image_bgr, (x1, max(y1 - th - 10, 0)), (x1 + tw + 10, max(y1, th + 10)), (0, 0, 0), -1)
    cv2.putText(image_bgr, label_text, (x1 + 5, max(y1 - 5, th + 5)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    print(f"  {image_path.name}")
    print(f"    depth range : [{depth.min():.3f}, {depth.max():.3f}] m")
    print(f"    Hot Heel metric depth: {center_depth:.3f} m")

    out_path = out_dir / f"{image_path.stem}_annotated.jpg"
    cv2.imwrite(str(out_path), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"    saved → {out_path.name}")
    
    return center_depth


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(
        description="Batch Inference with fine-tuned depth models"
    )
    p.add_argument("--model-type", choices=["da2", "da3", "zoe"], required=True,
                   help="Model family to run inference with")
    p.add_argument("--checkpoint", required=True,
                   help="Path to .pt checkpoint")
    p.add_argument("--image", default=None,
                   help="Single image path")
    p.add_argument("--folder", default=None,
                   help="Folder of images for batch inference")
    p.add_argument("--yolo-weights", default=r"hotheel_yolo26_run_100epochs-2026\hotheel_yolo26_run_100epochs\weights\best.pt",
                   help="Path to YOLO weights for hot heel detection")
    p.add_argument("--out-dir", default="inference_results",
                   help="Output directory (default: inference_results)")
    args = p.parse_args()

    if args.image is None and args.folder is None:
        print("[ERROR] Provide --image or --folder")
        sys.exit(1)

    device = get_device()

    model, input_size, max_depth, encoder = load_finetuned(
        args.checkpoint, args.model_type, device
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
        d = run_single(model, args.model_type, yolo_model, Path(args.image), input_size, device, out_dir, max_depth)
        if d is not None:
            results_list.append((Path(args.image).name, d))
    elif args.folder:
        folder = Path(args.folder)
        images = sorted([f for f in folder.iterdir() if f.suffix.lower() in exts])
        print(f"\n  Found {len(images)} images in {folder}\n")
        for img_path in images:
            d = run_single(model, args.model_type, yolo_model, img_path, input_size, device, out_dir, max_depth)
            if d is not None:
                results_list.append((img_path.name, d))
                
    if results_list:
        summary_file = out_dir / f"batch_summary_{args.model_type}.txt"
        depths = [r[1] for r in results_list]
        avg_depth = sum(depths) / len(depths)
        min_depth = min(depths)
        max_depth_val = max(depths)
        
        with open(summary_file, "w") as f:
            f.write(f"Hot Heel Depth Batch Summary [{args.model_type.upper()}]\n")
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
