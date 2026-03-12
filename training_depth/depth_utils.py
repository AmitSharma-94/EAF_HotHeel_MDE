"""
depth_utils.py
==============
Shared utilities for the training_depth pipeline.

Importable helpers used by:
  • annotate_hotheel_depth.py
  • finetune_depth_anything.py
  • generate_sparse_depth_maps.py
  • infer_finetuned.py
"""

import sys
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch


# ═══════════════════════════════════════════════════════════════════════════════
#  Shared Constants
# ═══════════════════════════════════════════════════════════════════════════════

# HuggingFace model IDs for each Depth Anything V2 encoder size
REPO_MAP = {
    "vits": "depth-anything/Depth-Anything-V2-Small-hf",
    "vitb": "depth-anything/Depth-Anything-V2-Base-hf",
    "vitl": "depth-anything/Depth-Anything-V2-Large-hf",
}

# ImageNet normalisation constants (must match training)
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

# Image extensions recognised across all scripts
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}

# Depth Anything V2 native input resolution (must match training)
INPUT_SIZE = 518


# ═══════════════════════════════════════════════════════════════════════════════
#  Device Selection
# ═══════════════════════════════════════════════════════════════════════════════
def get_device(verbose: bool = True) -> torch.device:
    """
    Return the best available torch device (CUDA > CPU).

    Args:
        verbose: If True, print device info to stdout.

    Returns:
        torch.device
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            print(f"  GPU  : {torch.cuda.get_device_name(0)}")
            print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        if verbose:
            print("  ⚠  No GPU detected — running on CPU (will be slow)")
    return device


# ═══════════════════════════════════════════════════════════════════════════════
#  Image File Discovery
# ═══════════════════════════════════════════════════════════════════════════════
def collect_images(folder: Path) -> list:
    """
    Return a sorted list of image Paths under *folder*
    matching IMAGE_EXTENSIONS.

    Args:
        folder: Directory to search (non-recursive).

    Returns:
        Sorted list of Path objects.
    """
    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  YOLO Hot-Heel Detection
# ═══════════════════════════════════════════════════════════════════════════════
def get_centermost_hot_heel_boxes(boxes, names, image_width: int):
    """
    Identify the hot-heel bounding box closest to the horizontal centre
    of the image (or to the furnace_top centre if one is detected).

    Compatible with the ultralytics ``Results.boxes`` API used when
    calling model() with the full YOLO result object.

    Args:
        boxes:       result[0].boxes  (ultralytics Boxes object, iterable)
        names:       model.names      (int → class-name dict)
        image_width: pixel width of the source image

    Returns:
        Tuple of (main_idx, other_idxs, ft_idxs) where indices refer to
        positions in *boxes*.  main_idx is None when no hot heel is found.
    """
    hh_idxs = []
    ft_idxs = []
    ft_cx   = image_width / 2.0   # fallback reference

    for i, box in enumerate(boxes):
        cls_name = names[int(box.cls[0].item())].lower()
        if "hot" in cls_name and "heel" in cls_name:
            hh_idxs.append(i)
        elif "furnace" in cls_name or "top" in cls_name:
            ft_idxs.append(i)

    # Prefer furnace_top centre as the reference x
    if ft_idxs:
        ft_box = boxes[ft_idxs[0]]
        x1, _, x2, _ = ft_box.xyxy[0].cpu().numpy()
        ft_cx = (x1 + x2) / 2.0

    if not hh_idxs:
        return None, [], ft_idxs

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


def get_centermost_hot_heel_coords(
    result, image_width: int
) -> Optional[Tuple[float, float, float, float]]:
    """
    Simplified variant that returns only the (x1, y1, x2, y2) tuple of
    the best hot-heel box, or None if nothing is found.

    Useful in inference scripts that don't need other/furnace indices.

    Args:
        result:      single ultralytics Results object (result[0])
        image_width: pixel width of the source image

    Returns:
        (x1, y1, x2, y2) as floats, or None.
    """
    hot_heels    = []
    furnace_tops = []

    for box in result.boxes:
        cls_id   = int(box.cls[0].cpu().item())
        cls_name = result.names[cls_id].lower()
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        if "hot" in cls_name and "heel" in cls_name:
            hot_heels.append((x1, y1, x2, y2))
        elif "furnace" in cls_name or "top" in cls_name:
            furnace_tops.append((x1, y1, x2, y2))

    if not hot_heels:
        return None

    if furnace_tops:
        ft_x1, _, ft_x2, _ = furnace_tops[0]
        reference_x = (ft_x1 + ft_x2) / 2.0
    else:
        reference_x = image_width / 2.0

    best_hh   = None
    min_dist  = float("inf")
    for hh in hot_heels:
        hh_x1, _, hh_x2, _ = hh
        hh_cx = (hh_x1 + hh_x2) / 2.0
        dist  = abs(hh_cx - reference_x)
        if dist < min_dist:
            min_dist = dist
            best_hh  = hh

    return best_hh


# ═══════════════════════════════════════════════════════════════════════════════
#  Image Pre-processing (Depth Anything V2)
# ═══════════════════════════════════════════════════════════════════════════════
def preprocess_image(
    image_bgr: np.ndarray,
    input_size: int,
) -> np.ndarray:
    """
    Convert a BGR uint8 image to a normalised float32 (H, W, 3) array
    ready for Depth Anything V2.

    Steps:
      1. BGR → RGB
      2. float32 in [0, 1]
      3. Resize to (input_size × input_size)
      4. ImageNet normalisation

    Args:
        image_bgr:  (H, W, 3) uint8 BGR image from cv2.imread
        input_size: target square side length (e.g. 518)

    Returns:
        (input_size, input_size, 3) float32 numpy array
    """
    img = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    img = (img - np.array(NORM_MEAN, dtype=np.float32)) / \
          np.array(NORM_STD, dtype=np.float32)
    return img


def image_to_tensor(image_bgr: np.ndarray, input_size: int) -> torch.Tensor:
    """
    Preprocess a BGR image and convert to a (1, 3, H, W) float32 tensor.

    Args:
        image_bgr:  (H, W, 3) uint8 BGR image
        input_size: target square side length

    Returns:
        torch.Tensor of shape (1, 3, input_size, input_size)
    """
    img = preprocess_image(image_bgr, input_size)
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)


# ═══════════════════════════════════════════════════════════════════════════════
#  Depth Map Visualisation
# ═══════════════════════════════════════════════════════════════════════════════
def visualise_depth(
    depth_map: np.ndarray,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colormap: int = cv2.COLORMAP_INFERNO,
) -> np.ndarray:
    """
    Colourise a float32 depth map as a uint8 BGR image.

    Args:
        depth_map: (H, W) float32 depth values
        vmin:      minimum depth for normalisation (default: depth_map.min())
        vmax:      maximum depth for normalisation (default: depth_map.max())
        colormap:  OpenCV colormap constant (default: COLORMAP_INFERNO)

    Returns:
        (H, W, 3) uint8 BGR colour image
    """
    if vmin is None:
        vmin = float(depth_map.min())
    if vmax is None:
        vmax = float(depth_map.max())

    depth_norm = np.clip((depth_map - vmin) / (vmax - vmin + 1e-6), 0.0, 1.0)
    depth_u8   = (depth_norm * 255).astype(np.uint8)
    return cv2.applyColorMap(depth_u8, colormap)


# ═══════════════════════════════════════════════════════════════════════════════
#  OpenCV Display Utilities
# ═══════════════════════════════════════════════════════════════════════════════
def fit_to_screen(image: np.ndarray, max_width: int) -> np.ndarray:
    """
    Resize *image* so its width does not exceed *max_width*, preserving
    the aspect ratio.  Returns the original image if it already fits.

    Args:
        image:     (H, W, 3) numpy image array
        max_width: maximum allowed pixel width

    Returns:
        Resized (or original) image array
    """
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    return cv2.resize(image, (max_width, int(h * scale)),
                      interpolation=cv2.INTER_AREA)


def make_side_by_side(
    left: np.ndarray,
    right: np.ndarray,
    divider_width: int = 4,
    divider_color: int = 80,
) -> np.ndarray:
    """
    Concatenate two BGR images horizontally with a thin divider strip.
    The right image is height-matched to the left image if necessary.

    Args:
        left:           Left BGR image
        right:          Right BGR image
        divider_width:  Pixel width of the grey divider bar
        divider_color:  Grey value (0–255) for the divider

    Returns:
        Combined (H, W_left + divider_width + W_right, 3) image
    """
    H_left  = left.shape[0]
    H_right = right.shape[0]

    if H_left != H_right:
        scale = H_left / H_right
        W_right = int(right.shape[1] * scale)
        right = cv2.resize(right, (W_right, H_left),
                           interpolation=cv2.INTER_NEAREST)

    divider = np.full((H_left, divider_width, 3), divider_color, dtype=np.uint8)
    return np.concatenate([left, divider, right], axis=1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Logging
# ═══════════════════════════════════════════════════════════════════════════════
class SimpleLogger:
    """
    Tee stdout to both the terminal and a log file.

    Usage::

        sys.stdout = SimpleLogger("training_log.txt")

    Both ``write`` and ``flush`` are delegated to the original terminal
    stdout and the log file simultaneously.
    """

    def __init__(self, filepath: Union[str, Path]):
        self.terminal = sys.stdout
        self.log_file = open(filepath, "a", encoding="utf-8")

    def write(self, message: str):
        self.terminal.write(message)
        self.log_file.write(message)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()
