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
        # Standard Inverse Depth Model: Distance = Scale / Relative_Value
        # Therefore: Scale = Distance * Relative_Value
        if relative_depth == 0:
            return 0
            
        self.depth_scale = known_distance_meters * relative_depth
        print(f"\nDepth Scale Calibrated: {self.depth_scale:.4f} (Distance * Relative)")
        return self.depth_scale
    
    def calibrate_with_delta(self, relative_val_1, relative_val_2, known_delta_meters):
        """
        Calibrate scale using the known distance (delta) between two points.
        Using Standard Inverse Logic: D = Scale / Rel
        Delta = |D1 - D2| = |Scale/Rel1 - Scale/Rel2| = Scale * |1/Rel1 - 1/Rel2|
        Scale = Delta / |1/Rel1 - 1/Rel2|
        """
        if relative_val_1 == 0 or relative_val_2 == 0:
            return None
        
        inverse_diff = abs(1.0/relative_val_1 - 1.0/relative_val_2)
        if inverse_diff == 0:
            return None
            
        self.depth_scale = known_delta_meters / inverse_diff
        print(f"\nCorrection Calibration (Delta-Based):")
        print(f"  Point 1 Relative: {relative_val_1:.4f}")
        print(f"  Point 2 Relative: {relative_val_2:.4f}")
        print(f"  Known Delta: {known_delta_meters:.3f}m")
        print(f"  Calculated Scale: {self.depth_scale:.4f}")
        return self.depth_scale

    def estimate_depth_scale(self, max_relative_depth, estimated_max_distance_meters=10.0):
        """
        Estimate depth scale based on scene assumptions.
        This is less accurate than calibration with known reference.
        
        Args:
            max_relative_depth: Maximum depth value in the depth map
            estimated_max_distance_meters: Estimated maximum distance in scene
        """
        # Assuming max_relative_depth corresponds to the Point of Interest
        # Using Inverse Logic: Scale = Distance * Relative
        if max_relative_depth == 0:
            return 0
            
        # Assume closest point (max relative) is around 2 meters away
        estimated_min_distance = 2.0
        self.depth_scale = estimated_min_distance * max_relative_depth
        print(f"\nDepth Scale Estimated: {self.depth_scale:.4f}")
        print("  (⚠️  Estimation may not be accurate - use reference calibration for precision)")
        return self.depth_scale
    
    def relative_to_metric(self, relative_depth):
        """Convert relative depth value to metric depth (meters from camera)."""
        if self.depth_scale is None or relative_depth == 0:
            return None
        
        # Standard Inverse Depth Model: Distance = Scale / Relative_Value
        return self.depth_scale / relative_depth
    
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
    
    def calibrate_with_reference(self,relative_depth_value, real_world_distance_meters, max_relative_depth=None):
        """
        Calibrate depth scale using a known real-world reference measurement.
        
        Args:
            relative_depth_value: The relative depth value from the depth map at reference point
            real_world_distance_meters: The actual distance in meters to that point
            max_relative_depth: Ignored in linear model (kept for compatibility)
        """
        if relative_depth_value == 0:
            print("Warning: Cannot calibrate with zero relative depth value")
            return
        
        # Standard Inverse Depth Model: Distance = Scale / Relative_Value
        # Therefore: Scale = Distance * Relative_Value
        self.depth_scale = real_world_distance_meters * relative_depth_value
            
        print(f"\nCalibration complete using reference measurement:")
        print(f"  Relative depth at reference: {relative_depth_value:.3f}")
        print(f"  Real-world distance: {real_world_distance_meters:.2f}m")
        print(f"  Depth scale constant: {self.depth_scale:.4f}")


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
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("Warning: CUDA not available, using CPU for YOLO inference.")
    results = model(image, conf=conf_threshold, device=device)
    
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


def calculate_distances(detections, depth_map, model_names, camera_calib=None, verbose=True):
    """
    Calculate relative distances between hot heel and furnace top detections using depth.
    
    Args:
        detections: YOLO detection results
        depth_map: Raw depth map (numpy array)
        model_names: Dictionary mapping class IDs to names
        camera_calib: CameraCalibration object (optional, for metric conversion)
        verbose: If True, print debug information
    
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
            # Furnace top: find the boundary point NEAREST to camera (max depth value)
            # Sample all boundary edges to find the closest point
            boundary_depths = []
            
            # Top edge
            for x in range(x1, x2 + 1, max(1, (x2 - x1) // 20)):
                x_safe = max(0, min(x, depth_map.shape[1] - 1))
                y_safe = max(0, min(y1, depth_map.shape[0] - 1))
                boundary_depths.append(float(depth_map[y_safe, x_safe]))
            
            # Bottom edge
            for x in range(x1, x2 + 1, max(1, (x2 - x1) // 20)):
                x_safe = max(0, min(x, depth_map.shape[1] - 1))
                y_safe = max(0, min(y2, depth_map.shape[0] - 1))
                boundary_depths.append(float(depth_map[y_safe, x_safe]))
            
            # Left edge
            for y in range(y1, y2 + 1, max(1, (y2 - y1) // 20)):
                x_safe = max(0, min(x1, depth_map.shape[1] - 1))
                y_safe = max(0, min(y, depth_map.shape[0] - 1))
                boundary_depths.append(float(depth_map[y_safe, x_safe]))
            
            # Right edge
            for y in range(y1, y2 + 1, max(1, (y2 - y1) // 20)):
                x_safe = max(0, min(x2, depth_map.shape[1] - 1))
                y_safe = max(0, min(y, depth_map.shape[0] - 1))
                boundary_depths.append(float(depth_map[y_safe, x_safe]))
            
            # Find the Average depth value of the rim (represents the Furnace Top Plane)
            rim_depth = float(np.mean(boundary_depths)) if boundary_depths else 0.0
            
            # Convert to metric if calibration available
            metric_depth = camera_calib.relative_to_metric(rim_depth) if camera_calib else None
            
            furnace_tops.append(((x1, y1, x2, y2), rim_depth, cls_name, metric_depth))
    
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
            
            # Calculate metric depth if calibration available
            metric_depth_empty = None
            
            if verbose:
                print(f"\n  --- Depth Debug Info: Hot Heel {hh_idx + 1} ---")
                print(f"  [Relative Units] (Output from Depth Model)")
                print(f"    Furnace Rim Avg (Reference, Val_Ref): {ft_depth:.4f}")
                print(f"    Hot Heel Center (Target, Val_Target): {hh_depth:.4f}")
                print(f"    Raw Difference (Delta):               {abs(ft_depth - hh_depth):.4f}")

            if camera_calib and hh_metric is not None and ft_metric is not None:
                # Furnace setup (viewed from above):
                # - Furnace top rim = top edge of cylinder (CLOSEST to camera, High Relative Value)
                # - Hot heel = on liquid surface inside cylinder (FARTHER from camera, Low Relative Value)
                # - Measurement = depth of empty space from rim to liquid surface
                
                # Calculate empty depth
                # Inverse Logic: Distance is inversely proportional to relative value.
                # Metric = Scale / Relative
                # Heel Depth should be > Rim Depth
                metric_depth_empty = hh_metric - ft_metric
                
                if verbose:
                    print(f"  [Metric Units] (Calculated via Inverse Logic)")
                    print(f"    Logic: Metric = Scale / Val")
                    print(f"    Scale Constant: {camera_calib.depth_scale:.4f}")
                    print(f"    Step 1: Metric Rim = {camera_calib.depth_scale:.4f} / {ft_depth:.4f} = {ft_metric:.3f}m")
                    print(f"    Step 2: Metric Heel = {camera_calib.depth_scale:.4f} / {hh_depth:.4f} = {hh_metric:.3f}m")
                    print(f"    Step 3: Empty Depth = {hh_metric:.3f}m - {ft_metric:.3f}m = {metric_depth_empty:.3f}m")
            
            distances.append((
                hh_idx, ft_idx, depth_difference, hh_depth, ft_depth, 
                metric_depth_empty, None, None  # No horizontal/vertical offsets needed
            ))
            

    
    # Collect furnace center position for annotation (needed for calibration visualization)
    furnace_center_annotation = None
    if furnace_tops and hot_heels:
        ft_bbox = furnace_tops[0][0]  # First furnace top
        ft_x1, ft_y1, ft_x2, ft_y2 = ft_bbox
        furnace_center_x = (ft_x1 + ft_x2) // 2
        furnace_center_y = (ft_y1 + ft_y2) // 2
        
        # Get depth at furnace center
        fc_x_safe = max(0, min(furnace_center_x, depth_map.shape[1] - 1))
        fc_y_safe = max(0, min(furnace_center_y, depth_map.shape[0] - 1))
        fc_depth_relative = float(depth_map[fc_y_safe, fc_x_safe])
        fc_depth_metric = camera_calib.relative_to_metric(fc_depth_relative) if camera_calib else None
        
        # Get hot heel data
        hh_bbox, hh_depth, hh_name, hh_metric = hot_heels[0]
        hh_x1, hh_y1, hh_x2, hh_y2 = hh_bbox
        hh_center_x = (hh_x1 + hh_x2) // 2
        hh_center_y = (hh_y1 + hh_y2) // 2
        
        # Find rim point (max depth on boundary)
        # Scan boundary to find actual pixel location of max depth
        boundary_points = []
        for x in range(ft_x1, ft_x2 + 1, max(1, (ft_x2 - ft_x1) // 20)):
            x_safe = max(0, min(x, depth_map.shape[1] - 1))
            for y_idx in [ft_y1, ft_y2]:  # Top and bottom edges
                y_safe = max(0, min(y_idx, depth_map.shape[0] - 1))
                boundary_points.append((x_safe, y_safe, float(depth_map[y_safe, x_safe])))
        
        for y in range(ft_y1, ft_y2 + 1, max(1, (ft_y2 - ft_y1) // 20)):
            y_safe = max(0, min(y, depth_map.shape[0] - 1))
            for x_idx in [ft_x1, ft_x2]:  # Left and right edges
                x_safe = max(0, min(x_idx, depth_map.shape[1] - 1))
                boundary_points.append((x_safe, y_safe, float(depth_map[y_safe, x_safe])))
        
        # Find point with maximum depth (for visual marker only)
        if boundary_points:
            rim_x, rim_y, rim_depth_relative = max(boundary_points, key=lambda p: p[2])
            
            # Use the AVERAGE rim metric depth for annotation text, as requested
            # ft_metric was calculated earlier as the average depth of the rim
            rim_depth_metric = ft_metric if ft_metric is not None else (camera_calib.relative_to_metric(rim_depth_relative) if camera_calib else None)
            
            # Get empty depth from distances if available
            empty_depth = distances[0][5] if distances and distances[0][5] is not None else None
            
            if all([fc_depth_metric, rim_depth_metric, hh_metric, empty_depth]):
                furnace_center_annotation = {
                    'furnace_center': (furnace_center_x, furnace_center_y, fc_depth_metric),
                    'furnace_rim': (rim_x, rim_y, rim_depth_metric),
                    'hot_heel': (hh_center_x, hh_center_y, hh_metric),
                    'empty_depth': empty_depth
                }
                geometric_vis_data.append(furnace_center_annotation)
    
    return {
        'hot_heels': hot_heels,
        'furnace_tops': furnace_tops,
        'distances': distances,
        'geometric_vis_data': geometric_vis_data
    }



def draw_geometric_annotations(image, geometric_data):
    """
    Draw geometric annotations (points, lines, labels) on an image.
    
    Args:
        image: Image to draw on (numpy array)
        geometric_data: List of geometric data dictionaries
        
    Returns:
        image: Annotated image
    """
    if not geometric_data:
        return image
        
        # Label projection point


    # Draw depth measurement annotations if provided
    if len(geometric_data) > 0:
        # Get annotation data from first entry (there should only be one after filtering)
        annotation = geometric_data[0] if isinstance(geometric_data, list) else geometric_data
        
        if isinstance(annotation, dict) and 'furnace_center' in annotation:
            # Extract points
            fc_x, fc_y, fc_depth = annotation['furnace_center']
            rim_x, rim_y, rim_depth = annotation['furnace_rim']
            hh_x, hh_y, hh_depth = annotation['hot_heel']
            empty_depth = annotation['empty_depth']
            
            # Draw points
            cv2.circle(image, (int(fc_x), int(fc_y)), 8, (255, 165, 0), -1)  # Orange - furnace center
            cv2.circle(image, (int(fc_x), int(fc_y)), 9, (255, 255, 255), 2)  # White outline
            
            cv2.circle(image, (int(rim_x), int(rim_y)), 8, (0, 255, 0), -1)  # Green - rim
            cv2.circle(image, (int(rim_x), int(rim_y)), 9, (255, 255, 255), 2)
            
            cv2.circle(image, (int(hh_x), int(hh_y)), 8, (0, 0, 255), -1)  # Red - hot heel
            cv2.circle(image, (int(hh_x), int(hh_y)), 9, (255, 255, 255), 2)
            
            # Draw line from rim to hot heel showing cylinder depth
            cv2.line(image, (int(rim_x), int(rim_y)), (int(hh_x), int(hh_y)), (255, 255, 0), 3)  # Cyan line
            
            # Add labels
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            # Furnace center label (calibration reference)
            fc_label = f"Furnace Center (Ref): {fc_depth:.2f}m"
            (w, h), _ = cv2.getTextSize(fc_label, font, font_scale, thickness)
            label_pos = (int(fc_x) + 15, int(fc_y))
            cv2.rectangle(image, (label_pos[0] - 2, label_pos[1] - h - 4), 
                         (label_pos[0] + w + 2, label_pos[1] + 2), (0, 0, 0), -1)
            cv2.putText(image, fc_label, label_pos, font, font_scale, (255, 165, 0), thickness)
            
            # Rim label
            rim_label = f"Rim (Avg): {rim_depth:.2f}m"
            (w, h), _ = cv2.getTextSize(rim_label, font, font_scale, thickness)
            label_pos = (int(rim_x) + 15, int(rim_y) - 10)
            cv2.rectangle(image, (label_pos[0] - 2, label_pos[1] - h - 4), 
                         (label_pos[0] + w + 2, label_pos[1] + 2), (0, 0, 0), -1)
            cv2.putText(image, rim_label, label_pos, font, font_scale, (0, 255, 0), thickness)
            
            # Hot heel label
            hh_label = f"Liquid Surface: {hh_depth:.2f}m"
            (w, h), _ = cv2.getTextSize(hh_label, font, font_scale, thickness)
            label_pos = (int(hh_x) + 15, int(hh_y))
            cv2.rectangle(image, (label_pos[0] - 2, label_pos[1] - h - 4), 
                         (label_pos[0] + w + 2, label_pos[1] + 2), (0, 0, 0), -1)
            cv2.putText(image, hh_label, label_pos, font, font_scale, (0, 0, 255), thickness)
            
            # Empty cylinder depth label (on the connecting line)
            mid_x = int((rim_x + hh_x) / 2)
            mid_y = int((rim_y + hh_y) / 2)
            depth_label = f"Empty Depth: {empty_depth:.2f}m"
            (w, h), _ = cv2.getTextSize(depth_label, font, font_scale + 0.1, thickness + 1)
            label_pos = (mid_x - w // 2, mid_y - 10)
            cv2.rectangle(image, (label_pos[0] - 4, label_pos[1] - h - 6), 
                         (label_pos[0] + w + 4, label_pos[1] + 4), (0, 0, 0), -1)
            cv2.putText(image, depth_label, label_pos, font, font_scale + 0.1, (255, 255, 0), thickness + 1)
            
    return image


def draw_color_scale(image, min_val, max_val, camera_calib=None):
    """
    Draw a color scale legend on the right side of the image.
    
    Args:
        image: The source image (depth map)
        min_val: Minimum relative depth value in the image
        max_val: Maximum relative depth value in the image
        camera_calib: Optional calibration object to convert to meters
        
    Returns:
        image_with_legend: Image with legend appended to the right
    """
    height, width = image.shape[:2]
    legend_width = 120
    
    # Create legend image (white background)
    legend_img = np.full((height, legend_width, 3), 255, dtype=np.uint8)
    
    # Define gradient bar dimensions
    bar_x = 20
    bar_y = 40
    bar_w = 30
    bar_h = height - 80
    
    # Create gradient
    # Grayscale: Top (255) is White/Close, Bottom (0) is Black/Far/Deep
    gradient = np.linspace(255, 0, bar_h).astype(np.uint8)
    gradient = np.repeat(gradient[:, np.newaxis], bar_w, axis=1)
    
    # Create 3-channel grayscale gradient (BGR)
    gradient_colored = cv2.merge([gradient, gradient, gradient])
    
    # Place gradient on legend image
    legend_img[bar_y:bar_y+bar_h, bar_x:bar_x+bar_w] = gradient_colored
    
    # Draw border around bar
    cv2.rectangle(legend_img, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (0, 0, 0), 1)
    
    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    color = (0, 0, 0)
    
    # Title
    cv2.putText(legend_img, "Depth", (bar_x, bar_y - 20), font, font_scale, color, thickness)
    if camera_calib:
        cv2.putText(legend_img, "(m)", (bar_x, bar_y - 5), font, font_scale, color, thickness)
    
    # Calculate values for ticks
    # Relative values: max_val is Yellow (Top), min_val is Black (Bottom)
    vals = [max_val, (max_val + min_val) / 2, min_val]
    y_positions = [bar_y, bar_y + bar_h // 2, bar_y + bar_h]
    
    for val, y_pos in zip(vals, y_positions):
        label = ""
        if camera_calib and val > 0:
            # Convert to meters using inverse model
            # val is relative depth (metric = scale / relative)
            metric_dist = camera_calib.relative_to_metric(val)
            if metric_dist:
                label = f"{metric_dist:.1f}m"
        else:
            label = f"{val:.1f}"
            
        # Draw tick line
        cv2.line(legend_img, (bar_x + bar_w, y_pos), (bar_x + bar_w + 5, y_pos), color, 1)
        # Draw text
        cv2.putText(legend_img, label, (bar_x + bar_w + 8, y_pos + 5), font, 0.4, color, 1)

    # Concatenate images
    return np.hstack((image, legend_img))


def generate_depth_map(image_path, save_path=None, model_size='vitl', detections=None, model_names=None, geometric_data=None, camera_calib=None):
    """
    Generate depth map using Depth Anything V2 via Transformers (matching depth_anythingv2.py).
    """
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    
    # Set device
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"\nUsing device: {device}")
    else:
        device = 'cpu'
        print("\nWarning: CUDA not available, using CPU.")

    # Checkpoints mapping (matching depth_anythingv2.py logic roughly, but using the HF ID for V2 Large)
    # depth_anythingv2.py uses: "depth-anything/Depth-Anything-V2-Large-hf"
    # We will support the size argument but default to Large as requested
    
    repo_id = "depth-anything/Depth-Anything-V2-Large-hf"
    if model_size == 'vits':
        repo_id = "depth-anything/Depth-Anything-V2-Small-hf"
    elif model_size == 'vitb':
        repo_id = "depth-anything/Depth-Anything-V2-Base-hf"
        
    print(f"Loading Depth Anything V2 model from {repo_id}...")
    
    try:
        processor = AutoImageProcessor.from_pretrained(repo_id)
        model = AutoModelForDepthEstimation.from_pretrained(repo_id).to(device)
    except Exception as e:
        print(f"Error loading model from Hugging Face: {e}")
        # Fallback or exit? For now let it crash if this fails as exact match is requested
        raise e

    # Load image
    print(f"Loading image from: {image_path}")
    raw_image = cv2.imread(image_path)
    if raw_image is None:
        raise ValueError(f"Could not load image from {image_path}")
        
    # Standard RGB conversion for the processor
    image_rgb = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
    
    # Inference
    print("Generating depth map...")
    depth_input = processor(images=image_rgb, return_tensors="pt").to(device)
    
    with torch.no_grad():
        inference_outputs = model(**depth_input)
        computed_depth = inference_outputs.predicted_depth
        
    # Interpolate to original size
    # transformer's predicted_depth might be lower res, ensure it matches input
    prediction = torch.nn.functional.interpolate(
        computed_depth.unsqueeze(1),
        size=image_rgb.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()
    
    depth = prediction.cpu().numpy()
    
    # Normalization Logic from depth_anythingv2.py:
    # depth_image = (depth_image * 255 / np.max(depth_image)).astype('uint8')
    depth_normalized = (depth * 255 / np.max(depth)).astype(np.uint8)
    
    # User requested Grayscale only (Darkest/Black = Deepest/Far, White = Closest)
    # Convert single channel to 3-channel BGR so we can draw colored annotations
    depth_colored = cv2.cvtColor(depth_normalized, cv2.COLOR_GRAY2BGR)
    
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
                
                # Get center depth value from RAW depth (relative units)
                # Ensure coordinates are within bounds
                cy = min(center_y, depth.shape[0]-1)
                cx = min(center_x, depth.shape[1]-1)
                depth_value = depth[cy, cx]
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
            
            # Format depth label (Metric if available, else Relative)
            if camera_calib and depth_value > 0:
                metric_dist = camera_calib.relative_to_metric(depth_value)
                if metric_dist:
                    depth_label = f"D: {metric_dist:.2f}m"
                else:
                    depth_label = f"D: {depth_value:.1f}"
            else:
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
        depth_colored = draw_geometric_annotations(depth_colored, geometric_data)
        
    # Add color scale legend
    d_min = float(depth.min())
    d_max = float(depth.max())
    depth_colored = draw_color_scale(depth_colored, d_min, d_max, camera_calib)
    
    # Save depth map
    if save_path is None:
        save_path = "depth_map.jpg"
    
    cv2.imwrite(save_path, depth_colored)
    print(f"Depth map (grayscale) saved to: {save_path}")
    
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
        default='vitl',
        help="Depth model size: vits (small/fast), vitb (medium), vitl (large/accurate) (default: vitl)"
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
        
        # First pass: generate depth map without annotations
        depth_map = generate_depth_map(
            image_path=args.image,
            save_path=None,  # Don't save yet
            model_size=args.depth_model,
            detections=detections,
            model_names=model_names
        )
        
        # Estimate depth scale (can be improved with reference measurement)
        max_depth = np.max(depth_map)
        
        # Use reference calibration if we have detections
        if len(detections.boxes) > 0:
            # Get furnace top center depth for calibration
            # First, run a preliminary distance calculation to get furnace center
            temp_results = calculate_distances(detections, depth_map, model_names, None, verbose=False)
            
            if temp_results['furnace_tops']:
                # Get Rim Depth (Reference)
                rim_relative_avg = temp_results['furnace_tops'][0][1]
                
                # User requested Hardcoded Rim Distance: 1.575m.
                # This ensures the Empty Depth is ~3.4m on the reference image.
                known_distance = 1.575
                
                print(f"Calibration Reference: Hardcoded Furnace Rim Distance = {known_distance}m")
                print(f"  (Relative Depth: {rim_relative_avg:.4f})")
                
                # Calibrate using reference (Standard Inverse Logic)
                camera_calib.calibrate_with_reference(rim_relative_avg, known_distance, max_depth)
                

            else:
                # Fallback to automatic estimation
                camera_calib.estimate_depth_scale(max_depth, estimated_max_distance_meters=10.0)
        else:
            # Fallback to automatic estimation
            camera_calib.estimate_depth_scale(max_depth, estimated_max_distance_meters=10.0)
        
        # Calculate distances between hot heels and furnace tops
        distance_results = None
        if len(detections.boxes) > 0:
            print("\n" + "=" * 80)
            print("DISTANCE ANALYSIS")
            print("=" * 80)
            
            distance_results = calculate_distances(detections, depth_map, model_names, camera_calib)
            
            # Second pass: generate depth map with annotations
            depth_map_final = generate_depth_map(
                image_path=args.image,
                save_path=args.depth_save,
                model_size=args.depth_model,
                detections=detections,
                model_names=model_names,
                geometric_data=distance_results['geometric_vis_data'],
                camera_calib=camera_calib  # Pass calibration for metric scale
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
                    print(f"    Rim avg depth: {depth:.2f} units{metric_str}")
                    print(f"    BBox: [{x1}, {y1}, {x2}, {y2}]")
                # Furnace top info is already printed above and drawn in draw_geometric_annotations
            else:
                print("\nNo furnace tops detected.")
            
            # Print distance matrix
            if distance_results['distances']:
                print(f"\nEmpty Cylinder Depth (Furnace Rim → Liquid Surface):")
                print("-" * 80)
                for hh_idx, ft_idx, depth_diff, hh_depth, ft_depth, metric_depth, _, _ in distance_results['distances']:
                    print(f"  Hot Heel #{hh_idx + 1}:")
                    print(f"    Depth difference: {depth_diff:.2f} relative units")
                    if metric_depth:
                        print(f"    Empty cylinder depth: {metric_depth:.2f}m")
            else:
                print("\nNo distances to calculate (missing hot heel or furnace top detections).")

            # Annotate and save the RGB image with geometric data
            print("\nAnnotating RGB image with depth info...")
            # We already have detections, so let's use them to create the base annotated image
            # Note: We need to load the original image again or use the one from YOLO if available
            # detections.plot() returns the BGR image with bounding boxes
            annotated_rgb = detections.plot()
            
            # Overlay geometric annotations
            annotated_rgb = draw_geometric_annotations(annotated_rgb, distance_results['geometric_vis_data'])
            
            # Save the fully annotated RGB image
            rgb_save_path = "output_annotated_with_depth.jpg"
            if args.save:
                rgb_save_path = str(Path(args.save).with_name(Path(args.save).stem + "_with_depth" + Path(args.save).suffix))
                
            cv2.imwrite(rgb_save_path, annotated_rgb)
            print(f"Annotated RGB image with depth info saved to: {rgb_save_path}")



    
    print("\n" + "=" * 80)
    print("All tasks completed successfully!")
    print("=" * 80)



if __name__ == "__main__":
    main()
