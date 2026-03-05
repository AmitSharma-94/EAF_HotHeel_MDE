"""
finetune_depth_anything.py
==========================
Fine-tune Depth Anything V2 for metric depth estimation using sparse
annotations (hot-heel bounding-box depth labels).

Strategy (optimised for ≤50 images)
───────────────────────────────────
  • Freeze the DINOv2 encoder → only train the DPT decoder head
  • Masked SILog loss → computed ONLY at annotated pixels (npy > 0)
  • Heavy augmentation → horizontal flip, colour jitter, Gaussian noise
  • Cosine LR schedule with warmup
  • Gradient accumulation for effective larger batch size
  • Train/val split for early-stopping monitoring

Usage
─────
  python finetune_depth_anything.py \\
      --encoder vitl \\
      --manifest sparse_depth_labels/manifest.csv \\
      --epochs 100 \\
      --batch-size 2 \\
      --lr 1e-5 \\
      --save-dir checkpoints

  # Smaller/faster test run
  python finetune_depth_anything.py \\
      --encoder vits --epochs 5 --batch-size 1 --val-split 0.0
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


# ═══════════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════════
REPO_MAP = {
    "vits": "depth-anything/Depth-Anything-V2-Small-hf",
    "vitb": "depth-anything/Depth-Anything-V2-Base-hf",
    "vitl": "depth-anything/Depth-Anything-V2-Large-hf",
}

INPUT_SIZE = 518          # Depth Anything V2 native input resolution
NORM_MEAN  = [0.485, 0.456, 0.406]
NORM_STD   = [0.229, 0.224, 0.225]


# ═══════════════════════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════════════════════
class SparseDepthDataset(Dataset):
    """
    Loads RGB images + sparse depth ground-truth .npy files.
    
    The .npy file is a float32 (H, W) array where:
      >0  = annotated pixel with metric depth in metres
      0   = unlabelled / ignore
    
    During training, augmentations are applied consistently to both
    image and depth label.
    """

    def __init__(self, manifest_rows, base_dir, manifest_dir,
                 input_size=INPUT_SIZE,
                 augment=True, max_depth=10.0, oversample=1):
        """
        Args:
            manifest_rows: list of dicts from manifest.csv
            base_dir:      directory that image_path paths are relative to
            manifest_dir:  directory that npy_path paths are relative to
            input_size:    resize target (square)
            augment:       whether to apply train-time augmentations
            max_depth:     clamp depth GT to this value
            oversample:    repeat dataset N times per epoch (for tiny datasets)
        """
        self.rows         = manifest_rows
        self.base_dir     = Path(base_dir)
        self.manifest_dir = Path(manifest_dir)
        self.input_size   = input_size
        self.augment      = augment
        self.max_depth    = max_depth
        self.oversample   = oversample

    def __len__(self):
        return len(self.rows) * self.oversample

    def __getitem__(self, idx):
        row = self.rows[idx % len(self.rows)]

        # ── Load image (BGR → RGB, float32 [0,1]) ───────────────────────
        img_path = self.base_dir / row["image_path"]
        img_bgr  = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # ── Load sparse depth label ──────────────────────────────────────
        npy_path  = self.manifest_dir / row["npy_path"]
        depth_gt  = np.load(str(npy_path)).astype(np.float32)  # (H, W)

        # ── Resize to input_size × input_size ────────────────────────────
        img      = cv2.resize(img,      (self.input_size, self.input_size),
                              interpolation=cv2.INTER_LINEAR)
        depth_gt = cv2.resize(depth_gt, (self.input_size, self.input_size),
                              interpolation=cv2.INTER_NEAREST)  # NEAREST to keep exact depth values

        # ── Augmentations ────────────────────────────────────────────────
        if self.augment:
            img, depth_gt = self._augment(img, depth_gt)

        # ── Build mask (annotated pixels) ────────────────────────────────
        mask = (depth_gt > 0).astype(np.float32)

        # ── Clamp depth ──────────────────────────────────────────────────
        depth_gt = np.clip(depth_gt, 0.0, self.max_depth)

        # ── Normalise image (ImageNet mean/std) ──────────────────────────
        img = (img - np.array(NORM_MEAN, dtype=np.float32)) / \
              np.array(NORM_STD, dtype=np.float32)

        # ── Convert to tensors (C, H, W) ────────────────────────────────
        img_t   = torch.from_numpy(img.transpose(2, 0, 1))         # (3, H, W)
        depth_t = torch.from_numpy(depth_gt).unsqueeze(0)           # (1, H, W)
        mask_t  = torch.from_numpy(mask).unsqueeze(0)                # (1, H, W)

        return img_t, depth_t, mask_t

    def _augment(self, img, depth):
        """Apply train-time augmentations consistently to image + depth."""
        # Horizontal flip (50%)
        if random.random() > 0.5:
            img   = np.fliplr(img).copy()
            depth = np.fliplr(depth).copy()

        # Colour jitter (image only — depth labels stay unchanged)
        # Brightness ±15%
        if random.random() > 0.5:
            factor = random.uniform(0.85, 1.15)
            img = np.clip(img * factor, 0.0, 1.0)

        # Contrast ±15%
        if random.random() > 0.5:
            factor = random.uniform(0.85, 1.15)
            mean   = img.mean()
            img    = np.clip((img - mean) * factor + mean, 0.0, 1.0)

        # Gaussian noise (σ ~ 0.01)
        if random.random() > 0.5:
            noise = np.random.normal(0, 0.01, img.shape).astype(np.float32)
            img   = np.clip(img + noise, 0.0, 1.0)

        # Gamma correction
        if random.random() > 0.5:
            gamma = random.uniform(0.8, 1.2)
            img   = np.clip(np.power(img, gamma), 0.0, 1.0)

        return img, depth


# ═══════════════════════════════════════════════════════════════════════════════
#  Loss Function
# ═══════════════════════════════════════════════════════════════════════════════
class MaskedSILogLoss(nn.Module):
    """
    Scale-Invariant Logarithmic loss computed only at masked (annotated) pixels.
    
    SILog = sqrt( mean(d²) - λ * mean(d)² ) * 10
    where d = log(pred) - log(gt)
    
    This is the standard loss for metric depth estimation used in
    Depth Anything V2's official training.
    """

    def __init__(self, variance_focus=0.85, eps=1e-6):
        super().__init__()
        self.variance_focus = variance_focus
        self.eps = eps

    def forward(self, pred, target, mask):
        """
        Args:
            pred:   (B, 1, H, W) predicted depth (positive, in metres)
            target: (B, 1, H, W) ground-truth depth
            mask:   (B, 1, H, W) binary mask (1 = annotated pixel)
        Returns:
            scalar loss
        """
        # Flatten
        pred   = pred.reshape(-1)
        target = target.reshape(-1)
        mask   = mask.reshape(-1).bool()

        if mask.sum() < 2:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        pred_m   = pred[mask].clamp(min=self.eps)
        target_m = target[mask].clamp(min=self.eps)

        d = torch.log(pred_m) - torch.log(target_m)

        silog = torch.sqrt(
            (d ** 2).mean() - self.variance_focus * (d.mean() ** 2) + 1e-8
        ) * 10.0

        return silog


class MaskedL1Loss(nn.Module):
    """Simple L1 loss at masked pixels only — used as auxiliary regulariser."""

    def forward(self, pred, target, mask):
        pred   = pred.reshape(-1)
        target = target.reshape(-1)
        mask   = mask.reshape(-1).bool()

        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        return F.l1_loss(pred[mask], target[mask])


# ═══════════════════════════════════════════════════════════════════════════════
#  Logger Setup
# ═══════════════════════════════════════════════════════════════════════════════
class SimpleLogger:
    """Intercepts print calls and writes them to a log file as well as stdout."""
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log_file = open(filepath, "a", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()


# ═══════════════════════════════════════════════════════════════════════════════
#  Model Setup
# ═══════════════════════════════════════════════════════════════════════════════
def load_model(encoder_name, max_depth, device):
    """
    Load Depth Anything V2 from HuggingFace and prepare for fine-tuning.
    
    Returns: (model, processor)
    """
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    repo_id = REPO_MAP[encoder_name]
    print(f"\n  Loading {repo_id} …")

    processor = AutoImageProcessor.from_pretrained(repo_id)
    model     = AutoModelForDepthEstimation.from_pretrained(repo_id)

    # ── Freeze encoder (DINOv2 backbone) ─────────────────────────────────
    frozen_count  = 0
    trainable_count = 0
    for name, param in model.named_parameters():
        if "backbone" in name or "embeddings" in name:
            param.requires_grad = False
            frozen_count += param.numel()
        else:
            param.requires_grad = True
            trainable_count += param.numel()

    print(f"  Frozen params (encoder) : {frozen_count / 1e6:.1f}M")
    print(f"  Trainable params (head) : {trainable_count / 1e6:.1f}M")

    model = model.to(device)
    return model, processor


# ═══════════════════════════════════════════════════════════════════════════════
#  Training Loop
# ═══════════════════════════════════════════════════════════════════════════════
def train(args):
    # ── Checkpoint dir & Logging ─────────────────────────────────────────
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    log_path = save_dir / f"training_log_{args.encoder}_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    sys.stdout = SimpleLogger(log_path)
    print(f"Logging training output to: {log_path}")

    # ── Device ───────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("\n  ⚠  No GPU detected — training on CPU (will be slow)")

    # ── Load manifest ────────────────────────────────────────────────────
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"  [ERROR] Manifest not found: {manifest_path}")
        sys.exit(1)

    # Resolve base directory for relative image/npy paths in the manifest.
    # Default: parent of the training_depth folder (i.e. eaf_depth/)
    if args.base_dir:
        base_dir = Path(args.base_dir)
    else:
        # training_depth/sparse_depth_labels/manifest.csv → go up to eaf_depth/
        base_dir = manifest_path.resolve().parent.parent.parent

    rows = []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if not rows:
        print("  [ERROR] Manifest is empty.")
        sys.exit(1)

    print(f"\n  Manifest  : {manifest_path}  ({len(rows)} samples)")
    print(f"  Base dir  : {base_dir}")

    # ── Train / val split ────────────────────────────────────────────────
    random.seed(args.seed)
    indices = list(range(len(rows)))
    random.shuffle(indices)

    n_val   = max(0, int(len(rows) * args.val_split))
    n_train = len(rows) - n_val

    train_rows = [rows[i] for i in indices[:n_train]]
    val_rows   = [rows[i] for i in indices[n_train:]] if n_val > 0 else []

    print(f"  Train     : {len(train_rows)} images")
    print(f"  Val       : {len(val_rows)} images")

    # ── Datasets & loaders ───────────────────────────────────────────────
    # Oversample: with 5 images, oversample ×20 gives 100 steps per epoch
    oversample = max(1, args.oversample_target // max(len(train_rows), 1))

    # npy paths in the manifest already include "sparse_depth_labels\" prefix,
    # so resolve relative to the manifest's grandparent (training_depth/)
    manifest_dir = manifest_path.resolve().parent.parent

    train_ds = SparseDepthDataset(
        train_rows, base_dir, manifest_dir,
        input_size=INPUT_SIZE,
        augment=True,
        max_depth=args.max_depth,
        oversample=oversample,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = None
    if val_rows:
        val_ds = SparseDepthDataset(
            val_rows, base_dir, manifest_dir,
            input_size=INPUT_SIZE,
            augment=False,
            max_depth=args.max_depth,
            oversample=1,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    print(f"  Oversample: ×{oversample}  → {len(train_ds)} train steps/epoch")

    # ── Model ────────────────────────────────────────────────────────────
    model, processor = load_model(args.encoder, args.max_depth, device)

    # ── Loss ─────────────────────────────────────────────────────────────
    silog_loss = MaskedSILogLoss(variance_focus=0.85).to(device)
    l1_loss    = MaskedL1Loss().to(device)

    # ── Optimiser ────────────────────────────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # Cosine decay with warmup
    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = min(total_steps // 10, 50)
    scheduler    = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))

    # ── Resume ───────────────────────────────────────────────────────────
    start_epoch = 0
    best_val_loss = float("inf")
    if args.resume and Path(args.resume).exists():
        print(f"\n  Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        print(f"  Resuming from epoch {start_epoch}")

    # ── Training header ──────────────────────────────────────────────────
    print(f"\n{'═'*72}")
    print(f"  Fine-Tuning Depth Anything V2 ({args.encoder})")
    print(f"{'─'*72}")
    print(f"  Encoder    : {args.encoder}   (frozen)")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}  (grad accum ×{args.grad_accum} "
          f"→ effective {args.batch_size * args.grad_accum})")
    print(f"  LR         : {args.lr}")
    print(f"  Max depth  : {args.max_depth} m")
    print(f"  Save dir   : {save_dir}")
    print(f"{'═'*72}\n")

    global_step = 0

    # ── Epoch loop ───────────────────────────────────────────────────────
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss    = 0.0
        epoch_silog   = 0.0
        epoch_l1      = 0.0
        epoch_batches = 0
        t0 = time.time()

        optimizer.zero_grad()

        for batch_idx, (images, depth_gt, mask) in enumerate(train_loader):
            images   = images.to(device)
            depth_gt = depth_gt.to(device)
            mask     = mask.to(device)

            # ── Forward ──────────────────────────────────────────────
            outputs = model(pixel_values=images)
            pred_depth = outputs.predicted_depth  # (B, H_out, W_out)

            # Upscale prediction to match GT size
            pred_depth = F.interpolate(
                pred_depth.unsqueeze(1),
                size=(INPUT_SIZE, INPUT_SIZE),
                mode="bilinear",
                align_corners=False,
            )  # (B, 1, H, W)

            # Ensure positive predictions for log loss
            pred_depth = pred_depth.clamp(min=1e-3)

            # ── Loss (SILog + 0.1 * L1) ─────────────────────────────
            loss_s = silog_loss(pred_depth, depth_gt, mask)
            loss_l = l1_loss(pred_depth, depth_gt, mask)
            loss   = loss_s + 0.1 * loss_l

            loss = loss / args.grad_accum
            loss.backward()

            epoch_loss  += loss.item() * args.grad_accum
            epoch_silog += loss_s.item()
            epoch_l1    += loss_l.item()
            epoch_batches += 1

            # ── Gradient accumulation step ───────────────────────────
            if (batch_idx + 1) % args.grad_accum == 0 or \
               (batch_idx + 1) == len(train_loader):
                # Gradient clipping
                nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)

                optimizer.step()
                optimizer.zero_grad()

                # LR warmup
                global_step += 1
                if global_step <= warmup_steps:
                    warmup_factor = global_step / warmup_steps
                    for pg in optimizer.param_groups:
                        pg["lr"] = args.lr * warmup_factor
                else:
                    scheduler.step()

        # ── Epoch stats ──────────────────────────────────────────────────
        avg_loss  = epoch_loss  / max(epoch_batches, 1)
        avg_silog = epoch_silog / max(epoch_batches, 1)
        avg_l1    = epoch_l1    / max(epoch_batches, 1)
        elapsed   = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"  Epoch {epoch+1:3d}/{args.epochs}  │  "
              f"loss={avg_loss:.4f}  silog={avg_silog:.4f}  l1={avg_l1:.4f}  │  "
              f"lr={current_lr:.2e}  │  {elapsed:.1f}s")

        # ── Validation ───────────────────────────────────────────────────
        val_loss = None
        if val_loader is not None and (epoch + 1) % args.val_every == 0:
            val_loss = validate(model, val_loader, silog_loss, l1_loss,
                                device, args)
            print(f"           ╰─ val_loss={val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_checkpoint(
                    model, optimizer, epoch, best_val_loss, args,
                    save_dir / f"best_{args.encoder}.pt"
                )

        # ── Periodic checkpoint ──────────────────────────────────────────
        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            _save_checkpoint(
                model, optimizer, epoch,
                val_loss if val_loss is not None else avg_loss, args,
                save_dir / f"epoch_{epoch+1:03d}_{args.encoder}.pt"
            )

    # ── Final save ───────────────────────────────────────────────────────
    final_path = save_dir / f"final_{args.encoder}.pt"
    _save_checkpoint(model, optimizer, args.epochs - 1, best_val_loss, args,
                     final_path)

    print(f"\n{'═'*72}")
    print(f"  Training complete!")
    print(f"  Final checkpoint : {final_path}")
    print(f"  Best val loss    : {best_val_loss:.4f}")
    print(f"{'═'*72}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  Validation
# ═══════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def validate(model, val_loader, silog_loss, l1_loss, device, args):
    model.eval()
    total_loss  = 0.0
    num_batches = 0

    for images, depth_gt, mask in val_loader:
        images   = images.to(device)
        depth_gt = depth_gt.to(device)
        mask     = mask.to(device)

        outputs    = model(pixel_values=images)
        pred_depth = outputs.predicted_depth

        pred_depth = F.interpolate(
            pred_depth.unsqueeze(1),
            size=(INPUT_SIZE, INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        pred_depth = pred_depth.clamp(min=1e-3)

        loss_s = silog_loss(pred_depth, depth_gt, mask)
        loss_l = l1_loss(pred_depth, depth_gt, mask)
        loss   = loss_s + 0.1 * loss_l

        total_loss  += loss.item()
        num_batches += 1

    model.train()
    return total_loss / max(num_batches, 1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Checkpoint helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _save_checkpoint(model, optimizer, epoch, val_loss, args, path):
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss":        val_loss,
        "encoder":              args.encoder,
        "max_depth":            args.max_depth,
        "input_size":           INPUT_SIZE,
    }, str(path))
    print(f"           ╰─ saved → {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune Depth Anything V2 with sparse metric depth labels"
    )

    # Model
    p.add_argument("--encoder", choices=["vits", "vitb", "vitl"], default="vitl",
                   help="Encoder size (default: vitl)")
    p.add_argument("--max-depth", type=float, default=10.0,
                   help="Maximum metric depth in metres (default: 10.0)")

    # Data
    p.add_argument("--manifest", default="sparse_depth_labels/manifest.csv",
                   help="Path to manifest.csv from generate_sparse_depth_maps.py")
    p.add_argument("--val-split", type=float, default=0.2,
                   help="Fraction of data to hold out for validation (default: 0.2)")
    p.add_argument("--base-dir", default=None,
                   help="Base directory for resolving image/npy paths in the manifest. "
                        "Default: auto-detected from manifest path (eaf_depth/ root)")
    p.add_argument("--oversample-target", type=int, default=100,
                   help="Target steps per epoch via oversampling (default: 100)")

    # Training
    p.add_argument("--epochs", type=int, default=100,
                   help="Number of training epochs (default: 100)")
    p.add_argument("--batch-size", type=int, default=2,
                   help="Batch size per GPU (default: 2)")
    p.add_argument("--grad-accum", type=int, default=4,
                   help="Gradient accumulation steps (default: 4)")
    p.add_argument("--lr", type=float, default=1e-5,
                   help="Learning rate (default: 1e-5)")
    p.add_argument("--weight-decay", type=float, default=0.01,
                   help="AdamW weight decay (default: 0.01)")
    p.add_argument("--num-workers", type=int, default=2,
                   help="DataLoader workers (default: 2)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed (default: 42)")

    # Checkpoints
    p.add_argument("--save-dir", default="checkpoints",
                   help="Directory for checkpoints (default: checkpoints)")
    p.add_argument("--save-every", type=int, default=10,
                   help="Save checkpoint every N epochs (default: 10)")
    p.add_argument("--val-every", type=int, default=5,
                   help="Run validation every N epochs (default: 5)")
    p.add_argument("--resume", default=None,
                   help="Path to checkpoint to resume from")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train(args)
