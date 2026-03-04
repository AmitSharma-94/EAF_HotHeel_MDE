"""
Marigold depth estimation backend via HuggingFace diffusers.
Diffusion-based approach — slower but may handle unusual scenes better.
"""

import cv2
import numpy as np
import torch

from .base import DepthModel


class MarigoldDepth(DepthModel):

    def __init__(self, model_size=None):
        # model_size is ignored — Marigold has one model
        self.device = None
        self.pipe = None

    @property
    def name(self):
        return "Marigold v1"

    def load(self):
        from diffusers import MarigoldDepthPipeline

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype = torch.float16 if self.device == 'cuda' else torch.float32

        print(f"\nLoading {self.name} on {self.device}...")
        self.pipe = MarigoldDepthPipeline.from_pretrained(
            "prs-eth/marigold-depth-lcm-v1-0",
            torch_dtype=dtype,
            variant="fp16" if self.device == 'cuda' else None,
        ).to(self.device)

    def predict(self, image_path):
        if self.pipe is None:
            self.load()

        from PIL import Image

        raw = cv2.imread(image_path)
        if raw is None:
            raise ValueError(f"Could not load image: {image_path}")
        image_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        original_h, original_w = image_rgb.shape[:2]

        pil_image = Image.fromarray(image_rgb)

        print("Generating depth map (diffusion)...")
        output = self.pipe(
            pil_image,
            num_inference_steps=4,      # LCM variant is fast with few steps
            ensemble_size=1,
        )

        depth = output.prediction[0, 0]  # (H, W) tensor
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()

        # Resize to original if needed
        if depth.shape[0] != original_h or depth.shape[1] != original_w:
            depth = cv2.resize(depth, (original_w, original_h),
                               interpolation=cv2.INTER_CUBIC)

        depth = depth.astype(np.float32)
        print(f"Depth map: shape={depth.shape}, "
              f"range=[{depth.min():.4f}, {depth.max():.4f}]")
        return depth
