"""
Abstract base class for depth estimation backends.
All depth models must implement this interface.
"""

from abc import ABC, abstractmethod
import numpy as np


class DepthModel(ABC):
    """
    Base class for depth estimation backends.

    Every backend returns a float32 array (H×W) where higher values = closer.
    The pipeline doesn't care what model produced it.
    """

    @abstractmethod
    def load(self):
        """Load model weights onto device. Called once before inference."""

    @abstractmethod
    def predict(self, image_path: str) -> np.ndarray:
        """
        Run depth estimation on an image.

        Args:
            image_path: Path to input image.

        Returns:
            np.ndarray: Raw depth map (H×W float32). Higher = closer to camera.
        """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for logs and summaries."""
