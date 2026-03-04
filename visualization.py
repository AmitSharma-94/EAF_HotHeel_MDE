"""
Visualization and output helpers for YOLO + Depth inference.
Handles drawing annotations, overlays, color scales, and output management.
"""

import sys
from pathlib import Path

import cv2
import numpy as np


# ═══════════════════════════════════════════════════════════════════════════════
# Output Manager
# ═══════════════════════════════════════════════════════════════════════════════


class _TeeWriter:
    """Writes to both the original stdout and a log file simultaneously."""

    def __init__(self, log_file, original_stdout):
        self._log_file = log_file
        self._original = original_stdout

    def write(self, text):
        self._original.write(text)
        self._log_file.write(text)
        self._log_file.flush()

    def flush(self):
        self._original.flush()
        self._log_file.flush()

    # Forward any other attribute access to original stdout
    def __getattr__(self, name):
        return getattr(self._original, name)


class OutputManager:
    """
    Manages the output directory structure and logging.

    Creates:  outputs/<image_stem>/
    Contains: all output images + log.txt

    Usage:
        with OutputManager(image_path) as out:
            # all print() calls are logged to out.log_path automatically
            cv2.imwrite(out.path("depth_map.jpg"), img)
    """

    def __init__(self, image_path, output_base=None):
        self.image_stem = Path(image_path).stem
        base = Path(output_base) if output_base else Path("outputs")
        self.output_dir = base / self.image_stem
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "log.txt"
        self._log_file = None
        self._original_stdout = None

    def path(self, filename):
        """Return full path for an output file inside the run folder."""
        return str(self.output_dir / filename)

    def __enter__(self):
        self._original_stdout = sys.stdout
        self._log_file = open(self.log_path, "w", encoding="utf-8")
        sys.stdout = _TeeWriter(self._log_file, self._original_stdout)
        print(f"Output directory: {self.output_dir.resolve()}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._original_stdout
        if self._log_file:
            self._log_file.close()
        return False


def draw_geometric_annotations(image, geometric_data):
    """
    Draw depth measurement annotations (points, lines, labels) on an image.

    Args:
        image: Image to draw on (numpy array, BGR)
        geometric_data: List of annotation dicts with keys:
            'furnace_center', 'furnace_rim', 'hot_heel', 'empty_depth'

    Returns:
        image: Annotated image
    """
    if not geometric_data:
        return image

    annotation = geometric_data[0] if isinstance(geometric_data, list) else geometric_data

    if not isinstance(annotation, dict) or 'furnace_center' not in annotation:
        return image

    # Extract points
    fc_x, fc_y, fc_depth = annotation['furnace_center']
    rim_x, rim_y, rim_depth = annotation['furnace_rim']
    hh_x, hh_y, hh_depth = annotation['hot_heel']
    empty_depth = annotation['empty_depth']

    # Draw colored circles with white outlines
    _draw_point(image, fc_x, fc_y, color=(255, 165, 0))   # Orange — furnace center
    _draw_point(image, rim_x, rim_y, color=(0, 255, 0))    # Green  — rim
    _draw_point(image, hh_x, hh_y, color=(0, 0, 255))      # Red    — hot heel

    # Line from rim to hot heel
    cv2.line(image, (int(rim_x), int(rim_y)), (int(hh_x), int(hh_y)),
             (255, 255, 0), 3)

    # Labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    _draw_label(image, f"Furnace Center (Ref): {fc_depth:.2f}m",
                int(fc_x) + 15, int(fc_y), font, 0.6, (255, 165, 0))
    _draw_label(image, f"Rim (Avg): {rim_depth:.2f}m",
                int(rim_x) + 15, int(rim_y) - 10, font, 0.6, (0, 255, 0))
    _draw_label(image, f"Liquid Surface: {hh_depth:.2f}m",
                int(hh_x) + 15, int(hh_y), font, 0.6, (0, 0, 255))

    # Empty depth label centered on connecting line
    mid_x = int((rim_x + hh_x) / 2)
    mid_y = int((rim_y + hh_y) / 2)
    depth_label = f"Empty Depth: {empty_depth:.2f}m"
    (w, h), _ = cv2.getTextSize(depth_label, font, 0.7, 3)
    lx = mid_x - w // 2
    ly = mid_y - 10
    cv2.rectangle(image, (lx - 4, ly - h - 6), (lx + w + 4, ly + 4), (0, 0, 0), -1)
    cv2.putText(image, depth_label, (lx, ly), font, 0.7, (255, 255, 0), 3)

    return image


def draw_color_scale(image, min_val, max_val, camera_calib=None):
    """
    Append a vertical grayscale color-scale legend to the right side of an image.

    Args:
        image: Source image (BGR)
        min_val: Minimum relative depth value
        max_val: Maximum relative depth value
        camera_calib: Optional CameraCalibration for metric tick labels

    Returns:
        Image with legend appended (wider by 120 px)
    """
    height, width = image.shape[:2]
    legend_width = 120
    legend_img = np.full((height, legend_width, 3), 255, dtype=np.uint8)

    bar_x, bar_y, bar_w = 20, 40, 30
    bar_h = height - 80

    # Gradient: top=white (close), bottom=black (far)
    gradient = np.linspace(255, 0, bar_h).astype(np.uint8)
    gradient = np.repeat(gradient[:, np.newaxis], bar_w, axis=1)
    gradient_bgr = cv2.merge([gradient, gradient, gradient])
    legend_img[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w] = gradient_bgr

    cv2.rectangle(legend_img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (0, 0, 0), 1)

    # Title
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(legend_img, "Depth", (bar_x, bar_y - 20), font, 0.5, (0, 0, 0), 1)
    if camera_calib:
        cv2.putText(legend_img, "(m)", (bar_x, bar_y - 5), font, 0.5, (0, 0, 0), 1)

    # Tick labels at top / middle / bottom
    vals = [max_val, (max_val + min_val) / 2, min_val]
    y_positions = [bar_y, bar_y + bar_h // 2, bar_y + bar_h]

    for val, y_pos in zip(vals, y_positions):
        if camera_calib and val > 0:
            metric = camera_calib.relative_to_metric(val)
            label = f"{metric:.1f}m" if metric else f"{val:.1f}"
        else:
            label = f"{val:.1f}"

        cv2.line(legend_img, (bar_x + bar_w, y_pos), (bar_x + bar_w + 5, y_pos), (0, 0, 0), 1)
        cv2.putText(legend_img, label, (bar_x + bar_w + 8, y_pos + 5), font, 0.4, (0, 0, 0), 1)

    return np.hstack((image, legend_img))


def visualize_depth_map(raw_depth, image_path, save_path, detections=None,
                        model_names=None, geometric_data=None, camera_calib=None):
    """
    Create a visualized depth map image from a raw depth array.
    Overlays bounding boxes, geometric annotations, and a color scale.

    Args:
        raw_depth: Raw depth array (H×W float32) from compute_depth()
        image_path: Path to original image (used only for size reference if needed)
        save_path: Where to save the output image
        detections: YOLO detections to overlay
        model_names: Class ID → name mapping
        geometric_data: Annotation dicts for draw_geometric_annotations()
        camera_calib: Optional CameraCalibration for metric labels

    Returns:
        None (saves image to save_path)
    """
    # Normalize to 0-255 grayscale
    depth_normalized = (raw_depth * 255 / np.max(raw_depth)).astype(np.uint8)
    depth_colored = cv2.cvtColor(depth_normalized, cv2.COLOR_GRAY2BGR)

    # Overlay detection bounding boxes
    if detections is not None and model_names is not None:
        depth_colored = _overlay_detections(depth_colored, raw_depth, detections,
                                            model_names, camera_calib)

    # Geometric annotations (dots, lines, labels)
    if geometric_data:
        depth_colored = draw_geometric_annotations(depth_colored, geometric_data)

    # Color-scale legend
    d_min, d_max = float(raw_depth.min()), float(raw_depth.max())
    depth_colored = draw_color_scale(depth_colored, d_min, d_max, camera_calib)

    cv2.imwrite(save_path, depth_colored)
    print(f"Depth map saved to: {save_path}")


# ── Private helpers ──────────────────────────────────────────────────────────


def _draw_point(image, x, y, color, radius=8):
    """Draw a filled circle with a white outline."""
    pt = (int(x), int(y))
    cv2.circle(image, pt, radius, color, -1)
    cv2.circle(image, pt, radius + 1, (255, 255, 255), 2)


def _draw_label(image, text, x, y, font, scale, color, thickness=2):
    """Draw text with a black background rectangle for readability."""
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(image, (x - 2, y - h - 4), (x + w + 2, y + 2), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, scale, color, thickness)


def _overlay_detections(depth_colored, raw_depth, detections, model_names, camera_calib):
    """Draw bounding boxes + depth labels on a depth map image."""
    for box in detections.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().item())
        cls_name = model_names[cls_id]
        conf = box.conf[0].cpu().item()

        is_hot_heel = 'hot' in cls_name.lower() and 'heel' in cls_name.lower()
        color = (0, 0, 255) if is_hot_heel else (0, 255, 0)

        if is_hot_heel:
            # Region-based median (matches calculate_distances logic)
            h, w = raw_depth.shape[:2]
            mx = max(1, int((x2 - x1) * 0.25))
            my = max(1, int((y2 - y1) * 0.25))
            ry1 = np.clip(y1 + my, 0, h - 1)
            ry2 = np.clip(y2 - my, 0, h - 1)
            rx1 = np.clip(x1 + mx, 0, w - 1)
            rx2 = np.clip(x2 - mx, 0, w - 1)
            if ry2 > ry1 and rx2 > rx1:
                depth_value = float(np.median(raw_depth[ry1:ry2+1, rx1:rx2+1]))
            else:
                cx = min((x1 + x2) // 2, w - 1)
                cy = min((y1 + y2) // 2, h - 1)
                depth_value = raw_depth[cy, cx]
            # Mark center point for visual reference
            cx = min((x1 + x2) // 2, w - 1)
            cy = min((y1 + y2) // 2, h - 1)
            cv2.circle(depth_colored, (cx, cy), 5, (255, 255, 255), -1)
            cv2.circle(depth_colored, (cx, cy), 6, color, 2)
        else:
            # Average boundary depth
            boundary = []
            for x in range(x1, x2 + 1):
                if 0 <= y1 < raw_depth.shape[0] and 0 <= x < raw_depth.shape[1]:
                    boundary.append(raw_depth[y1, x])
                if 0 <= y2 < raw_depth.shape[0] and 0 <= x < raw_depth.shape[1]:
                    boundary.append(raw_depth[y2, x])
            for y in range(y1, y2 + 1):
                if 0 <= y < raw_depth.shape[0] and 0 <= x1 < raw_depth.shape[1]:
                    boundary.append(raw_depth[y, x1])
                if 0 <= y < raw_depth.shape[0] and 0 <= x2 < raw_depth.shape[1]:
                    boundary.append(raw_depth[y, x2])
            depth_value = np.mean(boundary) if boundary else 0

        # Bounding box
        cv2.rectangle(depth_colored, (x1, y1), (x2, y2), color, 2)

        # Labels
        label = f"{cls_name} ({conf:.2f})"
        if camera_calib and depth_value > 0:
            metric = camera_calib.relative_to_metric(depth_value)
            depth_label = f"D: {metric:.2f}m" if metric else f"D: {depth_value:.1f}"
        else:
            depth_label = f"D: {depth_value:.1f}"

        (w1, h1), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        (w2, h2), _ = cv2.getTextSize(depth_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(depth_colored, (x1, y1 - h1 - h2 - 10),
                      (x1 + max(w1, w2) + 5, y1), color, -1)
        cv2.putText(depth_colored, label, (x1 + 2, y1 - h2 - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(depth_colored, depth_label, (x1 + 2, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return depth_colored
