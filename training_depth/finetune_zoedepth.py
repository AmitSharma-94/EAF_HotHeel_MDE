"""
finetune_zoedepth.py
====================
Fine-tune ZoeDepth for metric depth estimation using sparse
annotations (hot-heel bounding-box depth labels).

Strategy (optimised for ≤50 images)
───────────────────────────────────
  • Freeze the core MiDaS encoder → only train the ZoeDepth bins/heads
  • Masked SILog loss → computed ONLY at annotated pixels (npy > 0)
  • Heavy augmentation → horizontal flip, colour jitter, Gaussian noise
  • Cosine LR schedule with warmup
  • Gradient accumulation for effective larger batch size
  • Train/val split for early-stopping monitoring

Usage
─────
  python finetune_zoedepth.py \
      --encoder ZoeD_N \
      --manifest sparse_depth_labels/manifest.csv \
      --epochs 100 \
      --batch-size 2 \
      --lr 1e-5 \
      --save-dir checkpoints_zoe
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
import matplotlib.pyplot as plt

from depth_utils import (
    NORM_MEAN,
    NORM_STD,
    INPUT_SIZE,
    SimpleLogger,
    get_device,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════════════════════
class SparseDepthDataset(Dataset):
    def __init__(self, manifest_rows, base_dir, manifest_dir,
                 input_size=INPUT_SIZE,
                 augment=True, max_depth=10.0, oversample=1):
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

        img_path = self.base_dir / row["image_path"]
        img_bgr  = cv2.imread(str(img_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        npy_path  = self.manifest_dir / row["npy_path"]
        depth_gt  = np.load(str(npy_path)).astype(np.float32)

        img      = cv2.resize(img,      (self.input_size, self.input_size),
                              interpolation=cv2.INTER_LINEAR)
        depth_gt = cv2.resize(depth_gt, (self.input_size, self.input_size),
                              interpolation=cv2.INTER_NEAREST)

        if self.augment:
            img, depth_gt = self._augment(img, depth_gt)

        mask = (depth_gt > 0).astype(np.float32)
        depth_gt = np.clip(depth_gt, 0.0, self.max_depth)

        img = (img - np.array(NORM_MEAN, dtype=np.float32)) / \
              np.array(NORM_STD, dtype=np.float32)

        img_t   = torch.from_numpy(img.transpose(2, 0, 1))
        depth_t = torch.from_numpy(depth_gt).unsqueeze(0)
        mask_t  = torch.from_numpy(mask).unsqueeze(0)

        return img_t, depth_t, mask_t

    def _augment(self, img, depth):
        if random.random() > 0.5:
            img   = np.fliplr(img).copy()
            depth = np.fliplr(depth).copy()

        if random.random() > 0.5:
            factor = random.uniform(0.85, 1.15)
            img = np.clip(img * factor, 0.0, 1.0)

        if random.random() > 0.5:
            factor = random.uniform(0.85, 1.15)
            mean   = img.mean()
            img    = np.clip((img - mean) * factor + mean, 0.0, 1.0)

        if random.random() > 0.5:
            noise = np.random.normal(0, 0.01, img.shape).astype(np.float32)
            img   = np.clip(img + noise, 0.0, 1.0)

        if random.random() > 0.5:
            gamma = random.uniform(0.8, 1.2)
            img   = np.clip(np.power(img, gamma), 0.0, 1.0)

        return img, depth


# ═══════════════════════════════════════════════════════════════════════════════
#  Loss Function
# ═══════════════════════════════════════════════════════════════════════════════
class MaskedSILogLoss(nn.Module):
    def __init__(self, variance_focus=0.85, eps=1e-6):
        super().__init__()
        self.variance_focus = variance_focus
        self.eps = eps

    def forward(self, pred, target, mask):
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
    def forward(self, pred, target, mask):
        pred   = pred.reshape(-1)
        target = target.reshape(-1)
        mask   = mask.reshape(-1).bool()

        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        return F.l1_loss(pred[mask], target[mask])


# ═══════════════════════════════════════════════════════════════════════════════
#  Model Setup
# ═══════════════════════════════════════════════════════════════════════════════
def load_model(encoder_name, max_depth, device):
    print(f"\n  Loading ZoeDepth ({encoder_name}) from Torch Hub …")
    # ZoeDepth encoder choices usually include: ZoeD_N, ZoeD_K, ZoeD_NK
    # ── Handle timm >0.9 compatibility via load_state_dict monkeypatch ──
    original_load_state_dict = torch.nn.Module.load_state_dict
    def lenient_load(self, state_dict, strict=True, assign=False):
        # Filter out defunct relative_position_index keys that modern BEiT/timm hates
        clean_dict = {
            k: v for k, v in state_dict.items() 
            if "relative_position_index" not in k
        }
        return original_load_state_dict(self, clean_dict, strict=False, assign=assign)
        
    torch.nn.Module.load_state_dict = lenient_load
    try:
        model = torch.hub.load("isl-org/ZoeDepth", encoder_name, pretrained=True)
    except Exception as e:
        print(f"  [ERROR] Failed to load ZoeDepth {encoder_name} from torch.hub: {e}")
        sys.exit(1)
    finally:
        # Restore normal loading behaviour
        torch.nn.Module.load_state_dict = original_load_state_dict

    frozen_count  = 0
    trainable_count = 0
    
    # Freeze the MiDaS core, keep the Zoe metric head trainable
    for name, param in model.named_parameters():
        if "core" in name or "pretrained" in name:
            param.requires_grad = False
            frozen_count += param.numel()
        else:
            param.requires_grad = True
            trainable_count += param.numel()

    print(f"  Frozen params (core) : {frozen_count / 1e6:.1f}M")
    print(f"  Trainable params (zoe head) : {trainable_count / 1e6:.1f}M")

    model = model.to(device)
    return model, None


# ═══════════════════════════════════════════════════════════════════════════════
#  Plotting Function
# ═══════════════════════════════════════════════════════════════════════════════
def plot_metrics(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, label='Train Loss', color='blue', marker='o', markersize=4)
    if val_losses and any(v is not None for v in val_losses):
        val_epochs = [i+1 for i, v in enumerate(val_losses) if v is not None]
        val_vals = [v for v in val_losses if v is not None]
        plt.plot(val_epochs, val_vals, label='Val Loss', color='red', marker='s', markersize=5)
        
    plt.title('Training and Validation Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (SILog + 0.1 * L1)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  Training Loop
# ═══════════════════════════════════════════════════════════════════════════════
def train(args):
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_path = save_dir / f"training_log_zoe_{args.encoder}_{timestamp}.txt"
    sys.stdout = SimpleLogger(log_path)
    print(f"Logging training output to: {log_path}")

    device = get_device()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"  [ERROR] Manifest not found: {manifest_path}")
        sys.exit(1)

    if args.base_dir:
        base_dir = Path(args.base_dir)
    else:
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

    random.seed(args.seed)
    indices = list(range(len(rows)))
    random.shuffle(indices)

    n_val   = max(0, int(len(rows) * args.val_split))
    n_train = len(rows) - n_val

    train_rows = [rows[i] for i in indices[:n_train]]
    val_rows   = [rows[i] for i in indices[n_train:]] if n_val > 0 else []

    print(f"  Train     : {len(train_rows)} images")
    print(f"  Val       : {len(val_rows)} images")

    oversample = max(1, args.oversample_target // max(len(train_rows), 1))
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

    model, processor = load_model(args.encoder, args.max_depth, device)

    silog_loss = MaskedSILogLoss(variance_focus=0.85).to(device)
    l1_loss    = MaskedL1Loss().to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps  = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = min(total_steps // 10, 50)
    scheduler    = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1))

    start_epoch = 0
    best_val_loss = float("inf")
    
    history_train_loss = []
    history_val_loss = []

    if args.resume and Path(args.resume).exists():
        print(f"\n  Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        
        if "history_train_loss" in ckpt:
            history_train_loss = ckpt["history_train_loss"]
            history_val_loss = ckpt["history_val_loss"]
        
        print(f"  Resuming from epoch {start_epoch}")

    print(f"\n{'═'*72}")
    print(f"  Fine-Tuning ZoeDepth ({args.encoder})")
    print(f"{'─'*72}")
    print(f"  Encoder    : {args.encoder}   (frozen core)")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}  (grad accum ×{args.grad_accum} "
          f"→ effective {args.batch_size * args.grad_accum})")
    print(f"  LR         : {args.lr}")
    print(f"  Max depth  : {args.max_depth} m")
    print(f"  Save dir   : {save_dir}")
    print(f"{'═'*72}\n")

    global_step = 0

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

            outputs = model(images)
            
            # ZoeDepth returns a dictionary containing 'metric_depth' under standard forward
            if isinstance(outputs, dict) and "metric_depth" in outputs:
                pred_depth = outputs["metric_depth"]
            else:
                pred_depth = outputs

            pred_depth = F.interpolate(
                pred_depth,  # pred_depth is already (B, 1, H, W)
                size=(INPUT_SIZE, INPUT_SIZE),
                mode="bilinear",
                align_corners=False,
            )

            pred_depth = pred_depth.clamp(min=1e-3)

            loss_s = silog_loss(pred_depth, depth_gt, mask)
            loss_l = l1_loss(pred_depth, depth_gt, mask)
            loss   = loss_s + 0.1 * loss_l

            loss = loss / args.grad_accum
            loss.backward()

            epoch_loss  += loss.item() * args.grad_accum
            epoch_silog += loss_s.item()
            epoch_l1    += loss_l.item()
            epoch_batches += 1

            if (batch_idx + 1) % args.grad_accum == 0 or \
               (batch_idx + 1) == len(train_loader):
                nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()

                global_step += 1
                if global_step <= warmup_steps:
                    warmup_factor = global_step / warmup_steps
                    for pg in optimizer.param_groups:
                        pg["lr"] = args.lr * warmup_factor
                else:
                    scheduler.step()

        avg_loss  = epoch_loss  / max(epoch_batches, 1)
        avg_silog = epoch_silog / max(epoch_batches, 1)
        avg_l1    = epoch_l1    / max(epoch_batches, 1)
        elapsed   = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        
        history_train_loss.append(avg_loss)

        print(f"  Epoch {epoch+1:3d}/{args.epochs}  │  "
              f"loss={avg_loss:.4f}  silog={avg_silog:.4f}  l1={avg_l1:.4f}  │  "
              f"lr={current_lr:.2e}  │  {elapsed:.1f}s")

        val_loss = None
        if val_loader is not None and (epoch + 1) % args.val_every == 0:
            val_loss = validate(model, val_loader, silog_loss, l1_loss,
                                device, args)
            print(f"           ╰─ val_loss={val_loss:.4f}")
            history_val_loss.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_checkpoint(
                    model, optimizer, epoch, best_val_loss, args,
                    save_dir / f"best_zoe_{args.encoder}.pt",
                    history_train_loss, history_val_loss
                )
        else:
            history_val_loss.append(None)

        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            _save_checkpoint(
                model, optimizer, epoch,
                val_loss if val_loss is not None else avg_loss, args,
                save_dir / f"epoch_{epoch+1:03d}_zoe_{args.encoder}.pt",
                history_train_loss, history_val_loss
            )
            
            plot_metrics(history_train_loss, history_val_loss, save_dir / f"loss_curve_zoe_{timestamp}.png")

    final_path = save_dir / f"final_zoe_{args.encoder}.pt"
    _save_checkpoint(model, optimizer, args.epochs - 1, best_val_loss, args,
                     final_path, history_train_loss, history_val_loss)
                     
    plot_metrics(history_train_loss, history_val_loss, save_dir / f"loss_curve_zoe_{timestamp}.png")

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

        outputs = model(images)
        if isinstance(outputs, dict) and "metric_depth" in outputs:
            pred_depth = outputs["metric_depth"]
        else:
            pred_depth = outputs

        pred_depth = F.interpolate(
            pred_depth,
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
def _save_checkpoint(model, optimizer, epoch, val_loss, args, path, history_train_loss=None, history_val_loss=None):
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss":        val_loss,
        "encoder":              args.encoder,
        "max_depth":            args.max_depth,
        "input_size":           INPUT_SIZE,
        "history_train_loss":   history_train_loss,
        "history_val_loss":     history_val_loss,
    }, str(path))
    print(f"           ╰─ saved → {path.name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune ZoeDepth with sparse metric depth labels"
    )

    p.add_argument("--encoder", choices=["ZoeD_N", "ZoeD_K", "ZoeD_NK"], default="ZoeD_N",
                   help="ZoeDepth model variant (default: ZoeD_N)")
    p.add_argument("--max-depth", type=float, default=10.0,
                   help="Maximum metric depth in metres (default: 10.0)")

    p.add_argument("--manifest", default="sparse_depth_labels/manifest.csv",
                   help="Path to manifest.csv from generate_sparse_depth_maps.py")
    p.add_argument("--val-split", type=float, default=0.2,
                   help="Fraction of data to hold out for validation (default: 0.2)")
    p.add_argument("--base-dir", default=None,
                   help="Base directory for resolving image/npy paths in the manifest.")
    p.add_argument("--oversample-target", type=int, default=100,
                   help="Target steps per epoch via oversampling (default: 100)")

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

    p.add_argument("--save-dir", default="checkpoints_zoe",
                   help="Directory for checkpoints (default: checkpoints_zoe)")
    p.add_argument("--save-every", type=int, default=10,
                   help="Save checkpoint every N epochs (default: 10)")
    p.add_argument("--val-every", type=int, default=5,
                   help="Run validation every N epochs (default: 5)")
    p.add_argument("--resume", default=None,
                   help="Path to checkpoint to resume from")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train(args)
