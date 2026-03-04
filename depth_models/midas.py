"""
MiDaS v3.1 backend via torch.hub (Intel ISL).
Supports dpt_swin2_large_384, dpt_large_384, dpt_beit_large_512 variants.
"""

import cv2
import numpy as np
import torch

from .base import DepthModel


class MiDaSV3(DepthModel):

    MODEL_MAP = {
        'large': 'DPT_Large',
        'hybrid': 'DPT_Hybrid',
        'swin2': 'DPT_Swin2_L_384',
        'beit': 'DPT_BEiT_L_512',
    }

    def __init__(self, model_size='large'):
        self.model_size = model_size
        self.model_type = self.MODEL_MAP.get(model_size, 'DPT_Large')
        self.device = None
        self.model = None
        self.transform = None

    @property
    def name(self):
        return f"MiDaS v3.1 ({self.model_type})"

    def load(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"\nLoading {self.name} on {self.device}...")

        self.model = torch.hub.load("intel-isl/MiDaS", self.model_type)
        self.model.to(self.device)
        self.model.eval()

        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if 'BEiT' in self.model_type or 'Swin' in self.model_type:
            self.transform = midas_transforms.beit512_transform
        elif 'DPT' in self.model_type:
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

    def predict(self, image_path):
        if self.model is None:
            self.load()

        raw = cv2.imread(image_path)
        if raw is None:
            raise ValueError(f"Could not load image: {image_path}")
        image_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        original_h, original_w = image_rgb.shape[:2]

        print("Generating depth map...")
        input_batch = self.transform(image_rgb).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)

        # Upscale to original resolution
        depth = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(original_h, original_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        print(f"Depth map: shape={depth.shape}, "
              f"range=[{depth.min():.2f}, {depth.max():.2f}]")
        return depth
