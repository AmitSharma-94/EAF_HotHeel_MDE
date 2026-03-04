"""
Depth Anything V2 backend.
Supports vits, vitb, vitl model sizes via HuggingFace transformers.
"""

import cv2
import numpy as np
import torch

from .base import DepthModel


class DepthAnythingV2(DepthModel):

    REPO_MAP = {
        'vits': "depth-anything/Depth-Anything-V2-Small-hf",
        'vitb': "depth-anything/Depth-Anything-V2-Base-hf",
        'vitl': "depth-anything/Depth-Anything-V2-Large-hf",
    }

    def __init__(self, model_size='vitl'):
        self.model_size = model_size
        self.repo_id = self.REPO_MAP.get(model_size, self.REPO_MAP['vitl'])
        self.device = None
        self.processor = None
        self.model = None

    @property
    def name(self):
        return f"Depth Anything V2 ({self.model_size})"

    def load(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"\nLoading {self.name} on {self.device}...")
        self.processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            self.repo_id
        ).to(self.device)

    def predict(self, image_path):
        if self.model is None:
            self.load()

        raw = cv2.imread(image_path)
        if raw is None:
            raise ValueError(f"Could not load image: {image_path}")
        image_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        print("Generating depth map...")
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            predicted = self.model(**inputs).predicted_depth

        # Upscale to original resolution
        depth = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=image_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        print(f"Depth map: shape={depth.shape}, "
              f"range=[{depth.min():.2f}, {depth.max():.2f}]")
        return depth
