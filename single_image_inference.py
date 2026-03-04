"""
YOLO + Depth Inference Script
Detects 'furnace top' and 'hot heel' classes, computes depth
via pluggable depth backends, and measures empty cylinder depth.
"""

import math
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from visualization import (
    draw_geometric_annotations,
    visualize_depth_map,
    OutputManager,
)
from depth_models import get_depth_model, AVAILABLE as DEPTH_BACKENDS, MODEL_SIZES


# ═══════════════════════════════════════════════════════════════════════════════
# Camera Calibration
# ═══════════════════════════════════════════════════════════════════════════════


class CameraCalibration:
    """
    Camera calibration for MOOG PIEPER FK-CM-4526-5-2-IQ.
    Supports two depth models:
        'inverse': Metric = Scale / Relative  (standard, but amplifies noise at low values)
        'linear':  Metric = a * Relative + b  (stable, no noise amplification)
    """

    def __init__(self, focal_length_mm=5.0, hfov_degrees=51.0,
                 image_width=704, image_height=576,
                 sensor_width_mm=4.8, sensor_height_mm=3.6,
                 depth_mode='inverse'):
        self.depth_mode = depth_mode
        self.image_width = image_width
        self.image_height = image_height

        # Focal length in pixels (from FOV)
        hfov_rad = math.radians(hfov_degrees)
        self.fx = image_width / (2 * math.tan(hfov_rad / 2))
        self.fy = (focal_length_mm / sensor_height_mm) * image_height

        # Principal point (image center)
        self.cx = image_width / 2.0
        self.cy = image_height / 2.0

        # Calibration parameters
        self.depth_scale = None  # for inverse mode
        self._linear_a = None   # for linear mode: Metric = a * Relative + b
        self._linear_b = None

        print(f"\nCamera Calibration Initialized:")
        print(f"  Mode: {depth_mode}")
        print(f"  Image: {image_width}×{image_height} px")
        print(f"  Intrinsics: fx={self.fx:.1f}, fy={self.fy:.1f}")

    # ── Calibration methods ──────────────────────────────────────────────────

    def calibrate(self, relative_depth, known_distance_meters,
                  max_relative=None, min_distance_meters=1.0):
        """
        Calibrate from a reference measurement.

        For inverse mode:  Scale = Distance × Relative
        For linear mode:   Uses (relative_depth → known_distance) and
                           (max_relative → min_distance) as two anchor points.
        """
        if relative_depth == 0:
            print("Warning: Cannot calibrate with zero relative depth")
            return None

        if self.depth_mode == 'inverse':
            self.depth_scale = known_distance_meters * relative_depth
            print(f"\nCalibrated (inverse): scale={self.depth_scale:.4f}")
            print(f"  Reference: rel={relative_depth:.4f} → {known_distance_meters:.2f}m")
            return self.depth_scale

        else:  # linear
            # Two-point linear fit:
            #   Point 1: (max_relative → min_distance)  [closest to camera = highest value]
            #   Point 2: (relative_depth → known_distance)  [rim reference]
            # Linear: Metric = a * Relative + b
            # Higher relative = closer = smaller metric distance
            if max_relative is None or max_relative == relative_depth:
                # Fallback: assume slope from single point
                self._linear_a = 0
                self._linear_b = known_distance_meters
            else:
                self._linear_a = (min_distance_meters - known_distance_meters) / \
                                 (max_relative - relative_depth)
                self._linear_b = known_distance_meters - self._linear_a * relative_depth
            print(f"\nCalibrated (linear): a={self._linear_a:.6f}, b={self._linear_b:.4f}")
            print(f"  Ref 1: rel={relative_depth:.2f} → {known_distance_meters:.2f}m (rim)")
            if max_relative:
                est = self._linear_a * max_relative + self._linear_b
                print(f"  Ref 2: rel={max_relative:.2f} → {est:.2f}m (max/closest)")
            return self._linear_a

    def estimate_depth_scale(self, max_relative_depth, est_min_distance=2.0):
        """Fallback estimation."""
        if max_relative_depth == 0:
            return None
        if self.depth_mode == 'inverse':
            self.depth_scale = est_min_distance * max_relative_depth
        else:
            self._linear_a = -est_min_distance / max_relative_depth
            self._linear_b = est_min_distance * 2
        print(f"\nDepth Scale Estimated (⚠️ use reference for precision)")
        return self.depth_scale or self._linear_a

    # ── Conversion ───────────────────────────────────────────────────────────

    def relative_to_metric(self, relative_depth):
        """Convert relative depth → metric distance (meters)."""
        if self.depth_mode == 'inverse':
            if self.depth_scale is None or relative_depth == 0:
                return None
            return self.depth_scale / relative_depth
        else:  # linear
            if self._linear_a is None:
                return None
            return self._linear_a * relative_depth + self._linear_b

    def pixel_to_3d(self, x, y, depth_meters):
        """Unproject pixel (x, y) + depth to 3-D world coordinates (X, Y, Z)."""
        Z = depth_meters
        X = (x - self.cx) * Z / self.fx
        Y = (y - self.cy) * Z / self.fy
        return X, Y, Z


# ═══════════════════════════════════════════════════════════════════════════════
# YOLO Inference
# ═══════════════════════════════════════════════════════════════════════════════


def load_yolo_model(model_path):
    """Load YOLO model once for reuse across multiple images."""
    from ultralytics import YOLO
    print(f"Loading YOLO model from: {model_path}")
    return YOLO(model_path)


def run_yolo_inference(model_path, image_path, conf_threshold=0.25,
                       save_path=None, model=None):
    """
    Run YOLO inference on an image and save the annotated result.

    Args:
        model: Pre-loaded YOLO model (optional). If None, loads from model_path.

    Returns:
        results: YOLO results list
    """
    if model is None:
        model = load_yolo_model(model_path)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("Warning: CUDA not available, using CPU for YOLO.")
    results = model(image, conf=conf_threshold, device=device)

    result = results[0]
    annotated = result.plot()

    # Print detection summary
    print(f"\nDetections: {len(result.boxes)}")
    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        conf = box.conf[0].cpu().item()
        cls_name = model.names[int(box.cls[0].cpu().item())]
        print(f"  [{i+1}] {cls_name} ({conf:.0%})  bbox=[{x1},{y1},{x2},{y2}]  "
              f"size={x2-x1}×{y2-y1}")

    # Save
    out = save_path or "output_annotated.jpg"
    cv2.imwrite(out, annotated)
    print(f"Annotated image saved to: {out}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Hot Heel Filtering
# ═══════════════════════════════════════════════════════════════════════════════


def filter_centermost_hot_heel(detections, model_names):
    """
    Keep only the hot heel detection closest to the furnace top's horizontal center.
    Other classes are left unchanged.
    """
    if len(detections.boxes) == 0:
        return detections

    hot_heel_indices = []
    furnace_center_x = None

    for idx, box in enumerate(detections.boxes):
        cls_name = model_names[int(box.cls[0].cpu().item())].lower()
        if 'hot' in cls_name and 'heel' in cls_name:
            hot_heel_indices.append(idx)
        elif ('furnace' in cls_name or 'top' in cls_name) and furnace_center_x is None:
            x1, _, x2, _ = box.xyxy[0].cpu().numpy()
            furnace_center_x = (x1 + x2) / 2.0

    # Nothing to filter
    if len(hot_heel_indices) <= 1 or furnace_center_x is None:
        return detections

    # Find closest hot heel
    best_idx = min(hot_heel_indices, key=lambda i: abs(
        (detections.boxes[i].xyxy[0][0].cpu().item() +
         detections.boxes[i].xyxy[0][2].cpu().item()) / 2.0 - furnace_center_x
    ))

    keep = [i for i in range(len(detections.boxes))
            if i not in hot_heel_indices or i == best_idx]

    keep_tensor = torch.tensor(keep, dtype=torch.long)
    from ultralytics.engine.results import Boxes
    detections.boxes = Boxes(detections.boxes.data[keep_tensor], detections.boxes.orig_shape)

    print(f"Filtered hot heels: kept 1 (centermost), removed {len(hot_heel_indices) - 1}")
    return detections


# ═══════════════════════════════════════════════════════════════════════════════
# Depth Model Loading (via depth_models package)
# ═══════════════════════════════════════════════════════════════════════════════


def load_depth_model(backend='depth_anything', model_size='vitl'):
    """Create and load a depth model backend."""
    model = get_depth_model(backend=backend, model_size=model_size)
    model.load()
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Distance Calculation
# ═══════════════════════════════════════════════════════════════════════════════


def _sample_boundary_depth(depth_map, x1, y1, x2, y2, step_divisor=20):
    """Sample depth values along all four edges of a bounding box."""
    h, w = depth_map.shape[:2]
    samples = []
    x_step = max(1, (x2 - x1) // step_divisor)
    y_step = max(1, (y2 - y1) // step_divisor)

    for x in range(x1, x2 + 1, x_step):
        xc = np.clip(x, 0, w - 1)
        samples.append(float(depth_map[np.clip(y1, 0, h - 1), xc]))  # top
        samples.append(float(depth_map[np.clip(y2, 0, h - 1), xc]))  # bottom

    for y in range(y1, y2 + 1, y_step):
        yc = np.clip(y, 0, h - 1)
        samples.append(float(depth_map[yc, np.clip(x1, 0, w - 1)]))  # left
        samples.append(float(depth_map[yc, np.clip(x2, 0, w - 1)]))  # right

    return samples


def _sample_region_median(depth_map, x1, y1, x2, y2, margin_frac=0.25):
    """
    Sample the inner region of a bounding box and return the median depth.
    Uses the inner 50% (margin_frac=0.25 on each side) to avoid edge artifacts.
    Much more robust than a single center pixel.
    """
    h, w = depth_map.shape[:2]
    mx = max(1, int((x2 - x1) * margin_frac))
    my = max(1, int((y2 - y1) * margin_frac))

    ry1 = np.clip(y1 + my, 0, h - 1)
    ry2 = np.clip(y2 - my, 0, h - 1)
    rx1 = np.clip(x1 + mx, 0, w - 1)
    rx2 = np.clip(x2 - mx, 0, w - 1)

    # Ensure valid region
    if ry2 <= ry1 or rx2 <= rx1:
        # Fallback to center pixel
        cy = np.clip((y1 + y2) // 2, 0, h - 1)
        cx = np.clip((x1 + x2) // 2, 0, w - 1)
        return float(depth_map[cy, cx])

    roi = depth_map[ry1:ry2+1, rx1:rx2+1]
    return float(np.median(roi))


def calculate_distances(detections, depth_map, model_names,
                        camera_calib=None, verbose=True):
    """
    Calculate the empty cylinder depth between hot heel and furnace top.

    Returns:
        dict with keys: 'hot_heels', 'furnace_tops', 'distances', 'geometric_vis_data'
    """
    hot_heels = []
    furnace_tops = []

    for box in detections.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        cls_name = model_names[int(box.cls[0].cpu().item())].lower()

        if 'hot' in cls_name and 'heel' in cls_name:
            # Region-based median depth (inner 50% of bbox)
            rel_depth = _sample_region_median(depth_map, x1, y1, x2, y2)
            metric = camera_calib.relative_to_metric(rel_depth) if camera_calib else None
            hot_heels.append(((x1, y1, x2, y2), rel_depth, cls_name, metric))

        elif 'furnace' in cls_name or 'top' in cls_name:
            # Average rim (boundary) depth
            boundary = _sample_boundary_depth(depth_map, x1, y1, x2, y2)
            rim_depth = float(np.mean(boundary)) if boundary else 0.0
            metric = camera_calib.relative_to_metric(rim_depth) if camera_calib else None
            furnace_tops.append(((x1, y1, x2, y2), rim_depth, cls_name, metric))

    # Pairwise distances
    distances = []
    for hh_idx, (hh_bbox, hh_depth, _, hh_metric) in enumerate(hot_heels):
        for ft_idx, (ft_bbox, ft_depth, _, ft_metric) in enumerate(furnace_tops):
            depth_diff = abs(hh_depth - ft_depth)
            empty_depth = (hh_metric - ft_metric) if (hh_metric and ft_metric) else None

            if verbose:
                print(f"\n  --- Hot Heel {hh_idx+1} ---")
                print(f"    Rim relative:  {ft_depth:.4f}")
                print(f"    Heel relative: {hh_depth:.4f}")
                print(f"    Raw diff:      {depth_diff:.4f}")
                if camera_calib and empty_depth is not None:
                    print(f"    Metric rim:    {ft_metric:.3f}m")
                    print(f"    Metric heel:   {hh_metric:.3f}m")
                    print(f"    Empty depth:   {empty_depth:.3f}m")

            distances.append((hh_idx, ft_idx, depth_diff, hh_depth, ft_depth,
                              empty_depth, None, None))

    # Build geometric annotation data
    geo_data = _build_geometric_data(hot_heels, furnace_tops, distances,
                                     depth_map, camera_calib)

    return {
        'hot_heels': hot_heels,
        'furnace_tops': furnace_tops,
        'distances': distances,
        'geometric_vis_data': geo_data,
    }


def _build_geometric_data(hot_heels, furnace_tops, distances,
                           depth_map, camera_calib):
    """Build annotation dict for draw_geometric_annotations()."""
    if not furnace_tops or not hot_heels or not distances:
        return []

    ft_bbox, _, _, ft_metric = furnace_tops[0]
    ft_x1, ft_y1, ft_x2, ft_y2 = ft_bbox
    fc_x, fc_y = (ft_x1 + ft_x2) // 2, (ft_y1 + ft_y2) // 2

    # Furnace center depth
    fc_x_safe = np.clip(fc_x, 0, depth_map.shape[1] - 1)
    fc_y_safe = np.clip(fc_y, 0, depth_map.shape[0] - 1)
    fc_rel = float(depth_map[fc_y_safe, fc_x_safe])
    fc_metric = camera_calib.relative_to_metric(fc_rel) if camera_calib else None

    # Rim point with max depth (for visual marker)
    boundary_pts = []
    for x in range(ft_x1, ft_x2 + 1, max(1, (ft_x2 - ft_x1) // 20)):
        xs = np.clip(x, 0, depth_map.shape[1] - 1)
        for ys in [np.clip(ft_y1, 0, depth_map.shape[0] - 1),
                    np.clip(ft_y2, 0, depth_map.shape[0] - 1)]:
            boundary_pts.append((xs, ys, float(depth_map[ys, xs])))
    for y in range(ft_y1, ft_y2 + 1, max(1, (ft_y2 - ft_y1) // 20)):
        ys = np.clip(y, 0, depth_map.shape[0] - 1)
        for xs in [np.clip(ft_x1, 0, depth_map.shape[1] - 1),
                    np.clip(ft_x2, 0, depth_map.shape[1] - 1)]:
            boundary_pts.append((xs, ys, float(depth_map[ys, xs])))

    if not boundary_pts:
        return []

    rim_x, rim_y, _ = max(boundary_pts, key=lambda p: p[2])
    rim_metric = ft_metric  # use average rim depth for the label

    # Hot heel
    hh_bbox, _, _, hh_metric = hot_heels[0]
    hh_x = (hh_bbox[0] + hh_bbox[2]) // 2
    hh_y = (hh_bbox[1] + hh_bbox[3]) // 2

    empty = distances[0][5]  # metric empty depth

    if all(v is not None for v in [fc_metric, rim_metric, hh_metric, empty]):
        return [{
            'furnace_center': (fc_x, fc_y, fc_metric),
            'furnace_rim': (rim_x, rim_y, rim_metric),
            'hot_heel': (hh_x, hh_y, hh_metric),
            'empty_depth': empty,
        }]
    return []


# ═══════════════════════════════════════════════════════════════════════════════
# Shared Pipeline
# ═══════════════════════════════════════════════════════════════════════════════


def process_image(image_path, weights_path=None, conf_threshold=0.25,
                  depth_backend='depth_anything', depth_model_size='vitl',
                  run_depth=True,
                  yolo_model=None, depth_model=None, model_names=None,
                  output_base=None, require_both=False, **kwargs):
    """
    Full inference pipeline for a single image.

    Args:
        image_path: Path to input image
        weights_path: YOLO weights (needed if yolo_model is None)
        conf_threshold: YOLO confidence threshold
        depth_backend: Depth model backend name (e.g. 'depth_anything', 'midas')
        depth_model_size: Model variant (e.g. 'vitl', 'large')
        run_depth: Whether to run depth estimation
        yolo_model: Pre-loaded YOLO model (optional, for batch)
        depth_model: Pre-loaded DepthModel object (optional, for batch)
        model_names: Pre-loaded class names dict (optional, for batch)
        output_base: Custom output base directory (optional)
        require_both: If True, skip depth when both classes aren't detected

    Returns:
        dict: {
            'image', 'has_hot_heel', 'has_furnace_top', 'has_both',
            'hot_heels', 'furnace_tops', 'distances', 'skipped'
        }
    """
    image_path = str(image_path)
    image_name = Path(image_path).name

    # Load models if not provided
    if yolo_model is None:
        yolo_model = load_yolo_model(weights_path)
    if model_names is None:
        model_names = yolo_model.names

    # ── YOLO detection ───────────────────────────────────────────────────
    print("=" * 60)
    print(f"Processing: {image_name}")
    print("=" * 60)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    device = 0 if torch.cuda.is_available() else 'cpu'
    yolo_results = yolo_model(image, conf=conf_threshold, device=device)
    detections = yolo_results[0]
    detections = filter_centermost_hot_heel(detections, model_names)

    # Detection summary
    print(f"\nDetections: {len(detections.boxes)}")
    for i, box in enumerate(detections.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        conf = box.conf[0].cpu().item()
        cls = model_names[int(box.cls[0].cpu().item())]
        print(f"  [{i+1}] {cls} ({conf:.0%})  bbox=[{x1},{y1},{x2},{y2}]")

    # Classify detections
    has_hh, has_ft = False, False
    for box in detections.boxes:
        cn = model_names[int(box.cls[0].cpu().item())].lower()
        if 'hot' in cn and 'heel' in cn:
            has_hh = True
        elif 'furnace' in cn or 'top' in cn:
            has_ft = True

    base_result = {
        'image': image_name,
        'has_hot_heel': has_hh,
        'has_furnace_top': has_ft,
        'has_both': has_hh and has_ft,
        'hot_heels': [],
        'furnace_tops': [],
        'distances': [],
        'skipped': False,
    }

    # ── Early exit if required classes are missing ────────────────────────
    if not run_depth:
        return base_result

    if require_both and not (has_hh and has_ft):
        missing = []
        if not has_hh:
            missing.append("hot heel")
        if not has_ft:
            missing.append("furnace top")
        print(f"  ⏭ Skipping depth — missing: {', '.join(missing)}")
        base_result['skipped'] = True
        return base_result

    # ── Depth + Distance + Visualize (inside output folder) ──────────────
    with OutputManager(image_path, output_base=output_base) as out:
        # Save YOLO annotated image
        cv2.imwrite(out.path("annotated.jpg"), detections.plot())

        # Depth estimation
        if depth_model is None:
            depth_model = load_depth_model(depth_backend, depth_model_size)
        depth_map = depth_model.predict(image_path)

        # Calibrate
        depth_mode = kwargs.get('depth_mode', 'inverse')
        camera_calib = CameraCalibration(depth_mode=depth_mode)
        temp = calculate_distances(detections, depth_map, model_names,
                                    verbose=False)
        if temp['furnace_tops']:
            camera_calib.calibrate(
                temp['furnace_tops'][0][1], 1.575,
                max_relative=float(np.max(depth_map)),
            )
        else:
            camera_calib.estimate_depth_scale(np.max(depth_map))

        # Distance analysis
        results = calculate_distances(detections, depth_map, model_names,
                                       camera_calib)

        # Print results
        for idx, (bbox, d, name, m) in enumerate(results['hot_heels']):
            ms = f" ({m:.2f}m)" if m else ""
            print(f"  Hot Heel #{idx+1}: rel={d:.2f}{ms}  bbox={list(bbox)}")

        for idx, (bbox, d, name, m) in enumerate(results['furnace_tops']):
            ms = f" ({m:.2f}m)" if m else ""
            print(f"  Furnace Top #{idx+1}: rim_avg={d:.2f}{ms}  bbox={list(bbox)}")

        if results['distances']:
            print(f"\n  Empty Cylinder Depth:")
            for hh_i, ft_i, diff, _, _, metric, _, _ in results['distances']:
                print(f"    HH#{hh_i+1}: {diff:.2f} rel"
                      + (f" → {metric:.2f}m" if metric else ""))

        # Visualize
        visualize_depth_map(
            depth_map, image_path, out.path("depth_map.jpg"),
            detections=detections, model_names=model_names,
            geometric_data=results['geometric_vis_data'],
            camera_calib=camera_calib,
        )

        annotated_rgb = detections.plot()
        annotated_rgb = draw_geometric_annotations(
            annotated_rgb, results['geometric_vis_data'])
        cv2.imwrite(out.path("annotated_with_depth.jpg"), annotated_rgb)
        print(f"  Outputs → {out.output_dir}")

    base_result.update({
        'hot_heels': results['hot_heels'],
        'furnace_tops': results['furnace_tops'],
        'distances': results['distances'],
    })
    return base_result


# ═══════════════════════════════════════════════════════════════════════════════
# Main (single-image CLI)
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="YOLO + Depth Anything V2: furnace top / hot heel detection & depth"
    )
    default_weights = r"hotheel_yolo26_run_100epochs-2026\hotheel_yolo26_run_100epochs\weights\best.pt"

    parser.add_argument("--weights", type=str, default=default_weights)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--depth-backend", choices=DEPTH_BACKENDS,
                        default='depth_anything',
                        help=f"Depth model backend: {DEPTH_BACKENDS}")
    size_help = " | ".join(f"{k}: {v}" for k, v in MODEL_SIZES.items())
    parser.add_argument("--depth-size", type=str, default='vitl',
                        help=f"Model size/variant per backend — {size_help}")
    parser.add_argument("--depth-mode", choices=['inverse', 'linear'], default='inverse',
                        help="Depth scaling: inverse (Scale/Rel) or linear (a*Rel+b)")
    args = parser.parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")
    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    result = process_image(
        image_path=args.image,
        weights_path=args.weights,
        conf_threshold=args.conf,
        depth_backend=args.depth_backend,
        depth_model_size=args.depth_size,
        run_depth=args.depth,
        depth_mode=args.depth_mode,
    )

    print("\n" + "=" * 70)
    print("All tasks completed!")
    print("=" * 70)


if __name__ == "__main__":
    main()

