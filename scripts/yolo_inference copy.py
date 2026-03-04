"""
YOLO v26n + Depth Anything V2 Inference Script
Detects 'furnace top' and 'hot heel' classes, visualizes bounding boxes,
and generates depth maps from the input image.
"""

import cv2
import numpy as np
from ultralytics import YOLO
import argparse
from pathlib import Path
import torch
from depth_anything_v2.dpt import DepthAnythingV2
import math


class CameraCalibration:
    """
    Camera calibration for MOOG PIEPER FK-CM-4526-5-2-IQ
    Converts relative depth values to real-world metric distances.
    """
    
    def __init__(self, focal_length_mm=5.0, hfov_degrees=51.0, 
                 image_width=704, image_height=576,
                 sensor_width_mm=4.8, sensor_height_mm=3.6):
        """
        Initialize camera calibration parameters.
        
        Args:
            focal_length_mm: Lens focal length in millimeters
            hfov_degrees: Horizontal field of view in degrees
            image_width: Image width in pixels
            image_height: Image height in pixels
            sensor_width_mm: Sensor width in millimeters (1/3" sensor = 4.8mm)
            sensor_height_mm: Sensor height in millimeters (1/3" sensor = 3.6mm)
        """
        self.focal_length_mm = focal_length_mm
        self.hfov_degrees = hfov_degrees
        self.image_width = image_width
        self.image_height = image_height
        self.sensor_width_mm = sensor_width_mm
        self.sensor_height_mm = sensor_height_mm
        
        # Calculate focal length in pixels using FOV (more reliable)
        hfov_rad = math.radians(hfov_degrees)
        self.fx = image_width / (2 * math.tan(hfov_rad / 2))
        
        # Calculate fy maintaining aspect ratio
        self.fy = (focal_length_mm / sensor_height_mm) * image_height
        
        # Principal point (optical center, usually image center)
        self.cx = image_width / 2.0
        self.cy = image_height / 2.0
        
        # Scale factor for depth conversion (to be calibrated)
        self.depth_scale = None
        
        print(f"\nCamera Calibration Initialized:")
        print(f"  Focal Length: {focal_length_mm}mm")
        print(f"  Horizontal FOV: {hfov_degrees}°")
        print(f"  Image Size: {image_width}×{image_height} px")
        print(f"  Sensor: 1/3\" ({sensor_width_mm}×{sensor_height_mm} mm)")
        print(f"  Intrinsics: fx={self.fx:.2f}, fy={self.fy:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}")
    
    def calibrate_depth_scale(self, relative_depth, known_distance_meters):
        """
        Calibrate the depth scale using a reference measurement.
        
        Args:
            relative_depth: Depth value from depth map at reference point
            known_distance_meters: Known real-world distance in meters
        """
        self.depth_scale = known_distance_meters / relative_depth
        print(f"\nDepth Scale Calibrated: {self.depth_scale:.4f} meters/unit")
        return self.depth_scale
    
    def estimate_depth_scale(self, max_relative_depth, estimated_max_distance_meters=10.0):
        """
        Estimate depth scale based on scene assumptions.
        This is less accurate than calibration with known reference.
        
        Args:
            max_relative_depth: Maximum depth value in the depth map
            estimated_max_distance_meters: Estimated maximum distance in scene
        """
        self.depth_scale = estimated_max_distance_meters / max_relative_depth
        print(f"\nDepth Scale Estimated: {self.depth_scale:.4f} meters/unit")
        print("  (⚠️  Estimation may not be accurate - use reference calibration for precision)")
        return self.depth_scale
    
    def relative_to_metric(self, relative_depth):
        """
        Convert relative depth value to metric distance (meters).
        
        Args:
            relative_depth: Depth value from depth map
            
        Returns:
            float: Distance in meters (or None if not calibrated)
        """
        if self.depth_scale is None:
            return None
        return relative_depth * self.depth_scale
    
    def pixel_to_3d(self, x, y, depth_meters):
        """
        Convert pixel coordinates and depth to 3D world coordinates.
        
        Args:
            x, y: Pixel coordinates
            depth_meters: Depth in meters
            
        Returns:
            tuple: (X, Y, Z) in meters
        """
        Z = depth_meters
        X = (x - self.cx) * Z / self.fx
        Y = (y - self.cy) * Z / self.fy
        return X, Y, Z


def run_yolo_inference(model_path, image_path, conf_threshold=0.25, save_path=None):
    """
    Run YOLO inference on an image and visualize results.
    
    Args:
        model_path (str): Path to YOLO weights file (.pt)
        image_path (str): Path to input image
        conf_threshold (float): Confidence threshold for detections
        save_path (str, optional): Path to save output image. If None, displays only.
    
    Returns:
        results: YOLO results object
    """
    
    # Load the YOLO model
    print(f"Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    
    # Load the image
    print(f"Loading image from: {image_path}")
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Run inference
    print("Running inference...")
    results = model(image, conf=conf_threshold)
    
    # Get the first result (single image)
    result = results[0]
    
    # Visualize results on the image
    print("Visualizing detections...")
    annotated_image = result.plot()
    
    # Print detection summary
    print(f"\nDetections found: {len(result.boxes)}")
    
    if len(result.boxes) > 0:
        print("\nDetection Details:")
        print("-" * 80)
        
        for i, box in enumerate(result.boxes):
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Get confidence and class
            conf = box.conf[0].cpu().item()
            cls_id = int(box.cls[0].cpu().item())
            cls_name = model.names[cls_id]
            
            print(f"Detection {i+1}:")
            print(f"  Class: {cls_name}")
            print(f"  Confidence: {conf:.2%}")
            print(f"  Bounding Box: [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
            print(f"  Size: {int(x2-x1)} x {int(y2-y1)} pixels")
            print()
    
    # Try to display the image (may fail on some systems without GUI support)
    try:
        cv2.imshow("YOLO Detection Results", annotated_image)
        print("\nPress any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error as e:
        print(f"\nWarning: Could not display image window (OpenCV GUI error).")
        print("This is common on systems without proper GUI support.")
        print("The annotated image will be saved instead.")
        # If display failed and no save path was provided, create a default one
        if not save_path:
            save_path = "output_annotated.jpg"
    
    # Save the annotated image
    if save_path:
        cv2.imwrite(save_path, annotated_image)
        print(f"\nAnnotated image saved to: {save_path}")
    else:
        # Always save if display worked but no save path was given
        default_save = "output_annotated.jpg"
        cv2.imwrite(default_save, annotated_image)
        print(f"\nAnnotated image saved to: {default_save}")
    
    return results


def filter_centermost_hot_heel(detections, model_names):
    """
    Filter hot heel detections to keep only the one closest to the horizontal center
    of the furnace top bounding box.
    
    Args:
        detections: YOLO detection results
        model_names: Dictionary mapping class IDs to names
    
    Returns:
        detections: Filtered detections with only the centermost hot heel
    """
    if len(detections.boxes) == 0:
        return detections
    
    # Separate detections into hot heels and furnace tops
    hot_heel_indices = []
    furnace_top_bbox = None
    
    for idx, box in enumerate(detections.boxes):
        cls_id = int(box.cls[0].cpu().item())
        cls_name = model_names[cls_id].lower()
        
        if 'hot' in cls_name and 'heel' in cls_name:
            hot_heel_indices.append(idx)
        elif 'furnace' in cls_name or 'top' in cls_name:
            # Get the first furnace top bbox
            if furnace_top_bbox is None:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                furnace_top_bbox = (int(x1), int(y1), int(x2), int(y2))
    
    # If no hot heels or no furnace top, return as is
    if len(hot_heel_indices) == 0 or furnace_top_bbox is None:
        return detections
    
    # If only one hot heel, nothing to filter
    if len(hot_heel_indices) == 1:
        return detections
    
    # Calculate horizontal center of furnace top
    ft_x1, ft_y1, ft_x2, ft_y2 = furnace_top_bbox
    furnace_center_x = (ft_x1 + ft_x2) / 2.0
    
    # Find the hot heel closest to the furnace center
    min_distance = float('inf')
    centermost_idx = None
    
    for idx in hot_heel_indices:
        box = detections.boxes[idx]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        hh_center_x = (x1 + x2) / 2.0
        
        distance = abs(hh_center_x - furnace_center_x)
        if distance < min_distance:
            min_distance = distance
            centermost_idx = idx
    
    # Create a mask for indices to keep
    indices_to_keep = []
    for idx in range(len(detections.boxes)):
        if idx not in hot_heel_indices or idx == centermost_idx:
            indices_to_keep.append(idx)
    
    # Convert to tensor indices
    import torch
    keep_tensor = torch.tensor(indices_to_keep, dtype=torch.long)
    
    # Filter the boxes data directly
    filtered_data = detections.boxes.data[keep_tensor]
    
    # Create new Boxes object with filtered data
    from ultralytics.engine.results import Boxes
    filtered_boxes = Boxes(filtered_data, detections.boxes.orig_shape)
    
    # Update the detections object
    detections.boxes = filtered_boxes
    
    print(f"\nFiltered hot heels: kept centermost (closest to furnace center)")
    print(f"  Removed {len(hot_heel_indices) - 1} hot heel(s), kept 1")
    
    return detections


def calculate_distances(detections, depth_map, model_names, camera_calib=None):
    """
    Calculate relative distances between hot heel and furnace top detections using depth.
    
    Args:
        detections: YOLO detection results
        depth_map: Raw depth map (numpy array)
        model_names: Dictionary mapping class IDs to names
        camera_calib: CameraCalibration object (optional, for metric conversion)
    
    Returns:
        dict: {
            'hot_heels': [(bbox, center_depth, class_name, metric_depth), ...],
            'furnace_tops': [(bbox, boundary_avg_depth, class_name, metric_depth), ...],
            'distances': [(hh_idx, ft_idx, distance, hh_depth, ft_depth, metric_distance), ...]
        }
    """
    
    hot_heels = []
    furnace_tops = []
    
    # Process each detection
    for box in detections.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        cls_id = int(box.cls[0].cpu().item())
        cls_name = model_names[cls_id].lower()
        
        # Calculate depth based on class type
        if 'hot' in cls_name and 'heel' in cls_name:
            # Hot heel: use center point depth
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            # Ensure center is within bounds
            center_x = max(0, min(center_x, depth_map.shape[1] - 1))
            center_y = max(0, min(center_y, depth_map.shape[0] - 1))
            
            center_depth = float(depth_map[center_y, center_x])
            
            # Convert to metric if calibration available
            metric_depth = camera_calib.relative_to_metric(center_depth) if camera_calib else None
            
            hot_heels.append(((x1, y1, x2, y2), center_depth, cls_name, metric_depth))
            
        elif 'furnace' in cls_name or 'top' in cls_name:
            # Furnace top: use average of boundary pixels
            boundary_depths = []
            
            # Top and bottom edges
            for x in range(x1, x2 + 1):
                x = max(0, min(x, depth_map.shape[1] - 1))
                # Top edge
                if 0 <= y1 < depth_map.shape[0]:
                    boundary_depths.append(depth_map[y1, x])
                # Bottom edge
                if 0 <= y2 < depth_map.shape[0]:
                    boundary_depths.append(depth_map[y2, x])
            
            # Left and right edges
            for y in range(y1, y2 + 1):
                y = max(0, min(y, depth_map.shape[0] - 1))
                # Left edge
                if 0 <= x1 < depth_map.shape[1]:
                    boundary_depths.append(depth_map[y, x1])
                # Right edge
                if 0 <= x2 < depth_map.shape[1]:
                    boundary_depths.append(depth_map[y, x2])
            
            boundary_avg_depth = float(np.mean(boundary_depths)) if boundary_depths else 0.0
            
            # Convert to metric if calibration available
            metric_depth = camera_calib.relative_to_metric(boundary_avg_depth) if camera_calib else None
            
            furnace_tops.append(((x1, y1, x2, y2), boundary_avg_depth, cls_name, metric_depth))
    
    # Calculate all pairwise distances
    distances = []
    geometric_vis_data = []  # For visualization
    
    for hh_idx, (hh_bbox, hh_depth, hh_name, hh_metric) in enumerate(hot_heels):
        hh_x1, hh_y1, hh_x2, hh_y2 = hh_bbox
        hh_center_x = (hh_x1 + hh_x2) / 2.0  # Use float for accuracy
        hh_center_y = (hh_y1 + hh_y2) / 2.0
        
        for ft_idx, (ft_bbox, ft_depth, ft_name, ft_metric) in enumerate(furnace_tops):
            ft_x1, ft_y1, ft_x2, ft_y2 = ft_bbox
            
            # Step 1: Get center points of left and right vertical edges of furnace top
            left_center_x = ft_x1
            left_center_y = (ft_y1 + ft_y2) / 2.0
            
            right_center_x = ft_x2
            right_center_y = (ft_y1 + ft_y2) / 2.0
            
            # Simple depth difference (for reference)
            depth_difference = abs(hh_depth - ft_depth)
            
            # Calculate geometric distance
            metric_distance_3d = None
            horizontal_distance_2d = None
            vertical_distance_2d = None
            
            if camera_calib and hh_metric is not None and ft_metric is not None:
                # Get depths at the two furnace top edge centers
                left_y_idx = int(left_center_y)
                right_y_idx = int(right_center_y)
                left_x_idx = int(left_center_x)
                right_x_idx = int(right_center_x)
                
                # Ensure indices are within bounds
                left_y_idx = max(0, min(left_y_idx, depth_map.shape[0] - 1))
                right_y_idx = max(0, min(right_y_idx, depth_map.shape[0] - 1))
                left_x_idx = max(0, min(left_x_idx, depth_map.shape[1] - 1))
                right_x_idx = max(0, min(right_x_idx, depth_map.shape[1] - 1))
                
                left_depth_relative = float(depth_map[left_y_idx, left_x_idx])
                right_depth_relative = float(depth_map[right_y_idx, right_x_idx])
                
                left_depth_metric = camera_calib.relative_to_metric(left_depth_relative)
                right_depth_metric = camera_calib.relative_to_metric(right_depth_relative)
                
                # Convert to 3D world coordinates
                # Hot heel center
                hh_X, hh_Y, hh_Z = camera_calib.pixel_to_3d(hh_center_x, hh_center_y, hh_metric)
                
                # Furnace top left vertical center
                ft_left_X, ft_left_Y, ft_left_Z = camera_calib.pixel_to_3d(
                    left_center_x, left_center_y, left_depth_metric
                )
                
                # Furnace top right vertical center
                ft_right_X, ft_right_Y, ft_right_Z = camera_calib.pixel_to_3d(
                    right_center_x, right_center_y, right_depth_metric
                )
                
                # Step 2 & 3: Calculate distance using X-constant vertical projection
                # The perpendicular line must have constant X (vertical drop in YZ plane)
                # This creates a right angle between the yellow reference line and magenta perpendicular
                
                # Vector from left to right point (line direction)
                line_vec = np.array([
                    ft_right_X - ft_left_X,
                    ft_right_Y - ft_left_Y,
                    ft_right_Z - ft_left_Z
                ])
                
                line_length = np.linalg.norm(line_vec)
                
                if line_length > 0:
                    # Find the point on the reference line with the same X as hot heel
                    # Parametric equation: P = ft_left + t * line_vec
                    # We want P.X = hh_X
                    # ft_left_X + t * (ft_right_X - ft_left_X) = hh_X
                    
                    delta_x = ft_right_X - ft_left_X
                    
                    if abs(delta_x) > 1e-6:  # Avoid division by zero
                        # Solve for t
                        t = (hh_X - ft_left_X) / delta_x
                        
                        # Clamp t to [0, 1] to stay on line segment
                        t = max(0.0, min(1.0, t))
                        
                        # Calculate projection point on reference line
                        projection_3d_X = ft_left_X + t * (ft_right_X - ft_left_X)
                        projection_3d_Y = ft_left_Y + t * (ft_right_Y - ft_left_Y)
                        projection_3d_Z = ft_left_Z + t * (ft_right_Z - ft_left_Z)
                        
                        # Verify X constraint (should be equal to hh_X)
                        # Force exact match to ensure true vertical line
                        projection_3d_X = hh_X
                        
                    else:
                        # Line is vertical in X, use closest point
                        # Just project normally
                        line_unit = line_vec / line_length
                        to_heel = np.array([hh_X - ft_left_X, hh_Y - ft_left_Y, hh_Z - ft_left_Z])
                        t_dist = np.dot(to_heel, line_unit)
                        t_dist = max(0, min(line_length, t_dist))
                        
                        projection_3d_X = ft_left_X + t_dist * line_unit[0]
                        projection_3d_Y = ft_left_Y + t_dist * line_unit[1]
                        projection_3d_Z = ft_left_Z + t_dist * line_unit[2]
                        t = t_dist / line_length
                    
                    # Calculate perpendicular distance (3D Euclidean)
                    # Since X is the same, this is distance in YZ plane
                    perpendicular_distance = np.sqrt(
                        (hh_Y - projection_3d_Y)**2 + 
                        (hh_Z - projection_3d_Z)**2
                    )
                    
                    # Calculate 2D pixel distances for visualization
                    horizontal_distance_2d = abs(hh_center_x - (left_center_x + right_center_x) / 2.0)
                    vertical_distance_2d = abs(hh_center_y - left_center_y)
                    
                    metric_distance_3d = perpendicular_distance
                    
                    # Convert projection point back to pixel coordinates
                    # Use the parameter t from 3D calculation
                    projection_px_x = left_center_x + t * (right_center_x - left_center_x)
                    projection_px_y = left_center_y + t * (right_center_y - left_center_y)
                    
                    # Print 3D coordinates for this triangle
                    print(f"\n  --- Triangle {hh_idx + 1} → Furnace Top {ft_idx + 1} ---")
                    print(f"  Hot Heel Center (HH):")
                    print(f"    3D: X={hh_X:.3f}m, Y={hh_Y:.3f}m, Z={hh_Z:.3f}m")
                    print(f"  Furnace Left Edge (FL):")
                    print(f"    3D: X={ft_left_X:.3f}m, Y={ft_left_Y:.3f}m, Z={ft_left_Z:.3f}m")
                    print(f"  Furnace Right Edge (FR):")
                    print(f"    3D: X={ft_right_X:.3f}m, Y={ft_right_Y:.3f}m, Z={ft_right_Z:.3f}m")
                    print(f"  Projection Point (Proj):")
                    print(f"    3D: X={projection_3d_X:.3f}m, Y={projection_3d_Y:.3f}m, Z={projection_3d_Z:.3f}m")
                    print(f"  Perpendicular Distance: {perpendicular_distance:.3f}m")
                    
                    # Store geometric data for visualization
                    geometric_vis_data.append({
                        'hh_center_px': (hh_center_x, hh_center_y),
                        'ft_left_px': (left_center_x, left_center_y),
                        'ft_right_px': (right_center_x, right_center_y),
                        'projection_px': (projection_px_x, projection_px_y),
                        'hh_3d': (hh_X, hh_Y, hh_Z),
                        'ft_left_3d': (ft_left_X, ft_left_Y, ft_left_Z),
                        'ft_right_3d': (ft_right_X, ft_right_Y, ft_right_Z),
                        'projection_3d': (projection_3d_X, projection_3d_Y, projection_3d_Z)
                    })
            
            distances.append((
                hh_idx, ft_idx, depth_difference, hh_depth, ft_depth, 
                metric_distance_3d, horizontal_distance_2d, vertical_distance_2d
            ))

    
    return {
        'hot_heels': hot_heels,
        'furnace_tops': furnace_tops,
        'distances': distances,
        'geometric_vis_data': geometric_vis_data
    }


def generate_depth_map(image_path, save_path=None, model_size='vits', detections=None, model_names=None, geometric_data=None):

    """
    Generate depth map using Depth Anything V2.
    
    Args:
        image_path (str): Path to input image
        save_path (str, optional): Path to save depth map. If None, saves as 'depth_map.jpg'
        model_size (str): Model size - 'vits' (small), 'vitb' (base), or 'vitl' (large)
        detections: YOLO detection results to overlay (optional)
        model_names: Dictionary mapping class IDs to names (optional)
        geometric_data: Geometric calculation data for visualization (optional)
    
    Returns:
        depth_map: Numpy array containing the depth map
    """
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Model configurations
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
    }
    
    # Load Depth Anything V2 model
    print(f"Loading Depth Anything V2 model ({model_size})...")
    model = DepthAnythingV2(**model_configs[model_size])
    
    # Download model weights if not available
    try:
        from huggingface_hub import hf_hub_download
        model_path = hf_hub_download(
            repo_id=f"depth-anything/Depth-Anything-V2-{model_size.upper()}",
            filename="depth_anything_v2_{}.pth".format(model_size)
        )
        model.load_state_dict(torch.load(model_path, map_location=device))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        print("Attempting to use model without pretrained weights...")
    
    model = model.to(device).eval()
    
    # Load image
    print(f"Loading image from: {image_path}")
    raw_image = cv2.imread(image_path)
    
    if raw_image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Generate depth map
    print("Generating depth map...")
    with torch.no_grad():
        depth = model.infer_image(raw_image)
    
    # Normalize depth map for visualization
    depth_normalized = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth_normalized = depth_normalized.astype(np.uint8)
    
    # Apply colormap for better visualization
    depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    
    # Overlay detections on depth map if provided
    if detections is not None and model_names is not None:
        print("Overlaying bounding boxes on depth map...")
        
        for box in detections.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            cls_id = int(box.cls[0].cpu().item())
            cls_name = model_names[cls_id]
            conf = box.conf[0].cpu().item()
            
            # Determine color based on class
            if 'hot' in cls_name.lower() and 'heel' in cls_name.lower():
                color = (0, 0, 255)  # RED for hot heel
                # Mark center point
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                cv2.circle(depth_colored, (center_x, center_y), 5, (255, 255, 255), -1)
                cv2.circle(depth_colored, (center_x, center_y), 6, color, 2)
                
                # Get center depth value
                depth_value = depth[center_y, center_x]
            else:
                color = (0, 255, 0)  # GREEN for furnace top
                # Get average boundary depth
                boundary_depths = []
                for x in range(x1, x2 + 1):
                    if 0 <= y1 < depth.shape[0] and 0 <= x < depth.shape[1]:
                        boundary_depths.append(depth[y1, x])
                    if 0 <= y2 < depth.shape[0] and 0 <= x < depth.shape[1]:
                        boundary_depths.append(depth[y2, x])
                for y in range(y1, y2 + 1):
                    if 0 <= y < depth.shape[0] and 0 <= x1 < depth.shape[1]:
                        boundary_depths.append(depth[y, x1])
                    if 0 <= y < depth.shape[0] and 0 <= x2 < depth.shape[1]:
                        boundary_depths.append(depth[y, x2])
                depth_value = np.mean(boundary_depths) if boundary_depths else 0
            
            # Draw bounding box
            cv2.rectangle(depth_colored, (x1, y1), (x2, y2), color, 2)
            
            # Add label with class name and depth
            label = f"{cls_name} ({conf:.2f})"
            depth_label = f"D: {depth_value:.1f}"
            
            # Background for text
            (w1, h1), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            (w2, h2), _ = cv2.getTextSize(depth_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            
            cv2.rectangle(depth_colored, (x1, y1 - h1 - h2 - 10), (x1 + max(w1, w2) + 5, y1), color, -1)
            cv2.putText(depth_colored, label, (x1 + 2, y1 - h2 - 7), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(depth_colored, depth_label, (x1 + 2, y1 - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Draw geometric visualization if provided
    if geometric_data:
        for geom in geometric_data:
            hh_center_px = geom['hh_center_px']
            ft_left_px = geom['ft_left_px']
            ft_right_px = geom['ft_right_px']
            projection_px = geom['projection_px']
            hh_3d = geom['hh_3d']
            ft_left_3d = geom['ft_left_3d']
            ft_right_3d = geom['ft_right_3d']
            projection_3d = geom['projection_3d']
            
            # Convert to integer pixel coordinates
            hh_pt = (int(hh_center_px[0]), int(hh_center_px[1]))
            ft_left_pt = (int(ft_left_px[0]), int(ft_left_px[1]))
            ft_right_pt = (int(ft_right_px[0]), int(ft_right_px[1]))
            proj_pt = (int(projection_px[0]), int(projection_px[1]))
            
            # Draw triangle (hot heel center to two furnace top edge centers)
            cv2.line(depth_colored, hh_pt, ft_left_pt, (255, 255, 0), 2)  # Cyan line
            cv2.line(depth_colored, hh_pt, ft_right_pt, (255, 255, 0), 2)  # Cyan line
            cv2.line(depth_colored, ft_left_pt, ft_right_pt, (0, 255, 255), 3)  # Yellow reference line (thicker)
            
            # Draw perpendicular line from hot heel to projection point
            cv2.line(depth_colored, hh_pt, proj_pt, (255, 0, 255), 3)  # Magenta perpendicular (thicker)
            
            # Draw points
            cv2.circle(depth_colored, hh_pt, 6, (0, 0, 255), -1)  # Red - hot heel
            cv2.circle(depth_colored, ft_left_pt, 6, (0, 255, 0), -1)  # Green - furnace left
            cv2.circle(depth_colored, ft_right_pt, 6, (0, 255, 0), -1)  # Green - furnace right
            cv2.circle(depth_colored, proj_pt, 6, (255, 0, 255), -1)  # Magenta - projection
            
            # Add coordinate labels with background
            def draw_label(img, text, position, color=(255, 255, 255), bg_color=(0, 0, 0)):
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.35
                thickness = 1
                (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                x, y = position
                # Draw background rectangle
                cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + 2), bg_color, -1)
                # Draw text
                cv2.putText(img, text, (x + 2, y - 2), font, font_scale, color, thickness)
            
            # Label hot heel
            hh_label = f"HH: ({hh_3d[0]:.2f}, {hh_3d[1]:.2f}, {hh_3d[2]:.2f})m"
            draw_label(depth_colored, hh_label, (hh_pt[0] + 10, hh_pt[1] - 10), (0, 0, 255))
            
            # Label furnace left
            ft_left_label = f"FL: ({ft_left_3d[0]:.2f}, {ft_left_3d[1]:.2f}, {ft_left_3d[2]:.2f})m"
            draw_label(depth_colored, ft_left_label, (ft_left_pt[0] - 100, ft_left_pt[1]), (0, 255, 0))
            
            # Label furnace right
            ft_right_label = f"FR: ({ft_right_3d[0]:.2f}, {ft_right_3d[1]:.2f}, {ft_right_3d[2]:.2f})m"
            draw_label(depth_colored, ft_right_label, (ft_right_pt[0] + 10, ft_right_pt[1]), (0, 255, 0))
            
            # Label projection point
            proj_label = f"Proj: ({projection_3d[0]:.2f}, {projection_3d[1]:.2f}, {projection_3d[2]:.2f})m"
            draw_label(depth_colored, proj_label, (proj_pt[0] + 10, proj_pt[1] + 15), (255, 0, 255))
    
    # Save depth map
    if save_path is None:
        save_path = "depth_map.jpg"
    
    cv2.imwrite(save_path, depth_colored)
    print(f"Depth map saved to: {save_path}")
    
    # Also save grayscale depth
    depth_gray_path = save_path.replace('.jpg', '_grayscale.jpg')
    cv2.imwrite(depth_gray_path, depth_normalized)
    print(f"Grayscale depth map saved to: {depth_gray_path}")
    
    return depth




def main():
    """Main function to parse arguments and run inference."""
    
    parser = argparse.ArgumentParser(
        description="Run YOLO v26n inference on an image with furnace top and hot heel detection"
    )
    
    # Default weights path
    default_weights = r"hotheel_yolo26_run_100epochs-2026\hotheel_yolo26_run_100epochs\weights\best.pt"
    
    parser.add_argument(
        "--weights",
        type=str,
        default=default_weights,
        help=f"Path to YOLO model weights file (.pt) (default: {default_weights})"
    )
    
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )
    
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (default: 0.25)"
    )
    
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Path to save annotated image (optional)"
    )
    
    parser.add_argument(
        "--depth",
        action="store_true",
        help="Generate depth map in addition to object detection"
    )
    
    parser.add_argument(
        "--depth-save",
        type=str,
        default="depth_map.jpg",
        help="Path to save depth map (default: depth_map.jpg)"
    )
    
    parser.add_argument(
        "--depth-model",
        type=str,
        choices=['vits', 'vitb', 'vitl'],
        default='vits',
        help="Depth model size: vits (small/fast), vitb (medium), vitl (large/accurate) (default: vits)"
    )
    
    args = parser.parse_args()
    
    # Verify files exist
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")
    
    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")
    
    # Run YOLO inference
    print("=" * 80)
    print("YOLO OBJECT DETECTION")
    print("=" * 80)
    yolo_results = run_yolo_inference(
        model_path=args.weights,
        image_path=args.image,
        conf_threshold=args.conf,
        save_path=args.save
    )
    
    # Get the first result (single image)
    detections = yolo_results[0]
    
    # Load YOLO model to get class names
    from ultralytics import YOLO
    yolo_model = YOLO(args.weights)
    model_names = yolo_model.names
    
    # Filter to keep only the centermost hot heel
    detections = filter_centermost_hot_heel(detections, model_names)
    
    # Run depth estimation if requested
    if args.depth:
        print("\n" + "=" * 80)
        print("DEPTH MAP GENERATION")
        print("=" * 80)
        
        # Initialize camera calibration
        camera_calib = CameraCalibration(
            focal_length_mm=5.0,
            hfov_degrees=51.0,
            image_width=704,
            image_height=576
        )
        
        # First pass: generate depth map without geometric overlay
        depth_map = generate_depth_map(
            image_path=args.image,
            save_path=None,  # Don't save yet
            model_size=args.depth_model,
            detections=detections,
            model_names=model_names,
            geometric_data=None  # No geometry yet
        )
        
        # Estimate depth scale (can be improved with reference measurement)
        max_depth = np.max(depth_map)
        camera_calib.estimate_depth_scale(max_depth, estimated_max_distance_meters=10.0)
        
        # Calculate distances between hot heels and furnace tops
        distance_results = None
        if len(detections.boxes) > 0:
            print("\n" + "=" * 80)
            print("DISTANCE ANALYSIS")
            print("=" * 80)
            
            distance_results = calculate_distances(detections, depth_map, model_names, camera_calib)
            
            # Second pass: generate depth map WITH geometric visualization
            depth_map_final = generate_depth_map(
                image_path=args.image,
                save_path=args.depth_save,
                model_size=args.depth_model,
                detections=detections,
                model_names=model_names,
                geometric_data=distance_results['geometric_vis_data']
            )
            
            # Print hot heel detections
            if distance_results['hot_heels']:
                print(f"\nHot Heels Detected: {len(distance_results['hot_heels'])}")
                for idx, (bbox, depth, name, metric) in enumerate(distance_results['hot_heels']):
                    x1, y1, x2, y2 = bbox
                    metric_str = f" ({metric:.2f}m)" if metric else ""
                    print(f"  Hot Heel #{idx + 1}:")
                    print(f"    Center depth: {depth:.2f} units{metric_str}")
                    print(f"    BBox: [{x1}, {y1}, {x2}, {y2}]")
            else:
                print("\nNo hot heels detected.")
            
            # Print furnace top detections
            if distance_results['furnace_tops']:
                print(f"\nFurnace Tops Detected: {len(distance_results['furnace_tops'])}")
                for idx, (bbox, depth, name, metric) in enumerate(distance_results['furnace_tops']):
                    x1, y1, x2, y2 = bbox
                    metric_str = f" ({metric:.2f}m)" if metric else ""
                    print(f"  Furnace Top #{idx + 1}:")
                    print(f"    Boundary avg depth: {depth:.2f} units{metric_str}")
                    print(f"    BBox: [{x1}, {y1}, {x2}, {y2}]")
            else:
                print("\nNo furnace tops detected.")
            
            # Print distance matrix
            if distance_results['distances']:
                print(f"\n3D Perpendicular Distances (Hot Heel → Furnace Top):")
                print("-" * 80)
                for hh_idx, ft_idx, depth_diff, hh_depth, ft_depth, metric_dist, h_dist_2d, v_dist_2d in distance_results['distances']:
                    print(f"  Hot Heel #{hh_idx + 1} → Furnace Top #{ft_idx + 1}:")
                    print(f"    Depth difference: {depth_diff:.2f} units")
                    if metric_dist:
                        print(f"    Perpendicular 3D distance: {metric_dist:.2f}m")
                        if h_dist_2d and v_dist_2d:
                            print(f"    (Horizontal offset: {h_dist_2d:.1f}px, Vertical offset: {v_dist_2d:.1f}px)")
            else:
                print("\nNo distances to calculate (missing hot heel or furnace top detections).")



    
    print("\n" + "=" * 80)
    print("All tasks completed successfully!")
    print("=" * 80)



if __name__ == "__main__":
    main()
