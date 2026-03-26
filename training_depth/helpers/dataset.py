import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from helpers.depth_utils import NORM_MEAN, NORM_STD, INPUT_SIZE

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
