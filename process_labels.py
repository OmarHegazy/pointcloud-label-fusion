import json
import os
import yaml

import numpy as np

from typing import List, Dict, Tuple
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from plyfile import PlyData


class InputStream:
    def __init__(self, data):
        self.data = data
        self.i = 0

    def read(self, size):
        out = self.data[self.i:self.i + size]
        self.i += size
        return int(out, 2)


def access_bit(data, num):
    """ from bytes array to bits by num position"""
    base = int(num // 8)
    shift = 7 - int(num % 8)
    return (data[base] & (1 << shift)) >> shift


def bytes2bit(data):
    """ get bit string from bytes data"""
    return ''.join([str(access_bit(data, i)) for i in range(len(data) * 8)])


def rle_to_mask(rle: List[int], height: int, width: int) -> np.array:
    """
    Converts rle to image mask
    Args:
        rle: your long rle
        height: original_height
        width: original_width

    Returns: np.array
    """

    rle_input = InputStream(bytes2bit(rle))

    num = rle_input.read(32)
    word_size = rle_input.read(5) + 1
    rle_sizes = [rle_input.read(4) + 1 for _ in range(4)]

    i = 0
    out = np.zeros(num, dtype=np.uint8)
    while i < num:
        x = rle_input.read(1)
        j = i + 1 + rle_input.read(rle_sizes[rle_input.read(2)])
        if x:
            val = rle_input.read(word_size)
            out[i:j] = val
            i = j
        else:
            while i < j:
                val = rle_input.read(word_size)
                out[i] = val
                i += 1

    image = np.reshape(out, [height, width, 4])[:, :, 3]
    return image


# Label mapping
LABEL_MAPPING = {
    "background": 0,
    "Wall": 1,
    "Ceiling": 2,
    "Closet": 3,
    "Machine": 4,
    "Floor": 5,
    "Shelf": 6,
    "Door": 7,
    "Desk": 8,
    "Holes Desk": 9,
    "Trolly": 10,
    "Clamp Blue": 11,
    "Clamp Green": 12,
    "Saw": 13,
    "Vent": 14,
    "Desk Lamp": 15,
    "Vacuum": 16,
    "Boxes": 17,
    "Upright Table": 18
}

NUM_LABELS = len(LABEL_MAPPING)


def load_cameras_yaml(yaml_path: str) -> Dict[str, dict]:
    """
    Load camera parameters from YAML file.
    
    Returns:
        Dict mapping image filename -> {pose, fx, fy, cx, cy, width, height}
    """
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    cameras = {}
    for entry in data:
        # Extract filename
        filename = os.path.basename(entry['file'])
        
        # Extrinsics:
        pose = np.array(entry['extrinsics']).reshape(4, 4)
        
        # Intrinsics:
        K = np.array(entry['intrinsics']).reshape(3, 3)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        
        cameras[filename] = {
            'pose': pose,
            'fx': fx,
            'fy': fy,
            'cx': cx,
            'cy': cy,
            'width': entry['width'],
            'height': entry['height']
        }
    
    print(f"Loaded {len(cameras)} cameras from YAML")
    return cameras


def load_point_cloud(ply_path: str) -> np.ndarray:
    """
    Load point cloud from PLY file.
    
    Returns:
        points: (N, 3) array of XYZ coordinates
    """
    plydata = PlyData.read(ply_path)
    vertex = plydata['vertex']
    
    points = np.vstack([vertex['x'], vertex['y'], vertex['z']]).T
    
    print(f"Loaded {len(points)} points from PLY")
    return points


def load_depth_map(exr_path: str) -> np.ndarray:
    """
    Load depth map from EXR file.
    
    Returns:
        depth: (H, W) array of depth values in meters
    """
    import OpenEXR
    import Imath
    
    exr_file = OpenEXR.InputFile(exr_path)
    header = exr_file.header()
    
    dw = header['dataWindow']
    width = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1
    
    channels = list(header['channels'].keys())
    channel_name = channels[0]
    
    pt = Imath.PixelType(Imath.PixelType.FLOAT)
    channel_data = exr_file.channel(channel_name, pt)
    
    depth = np.frombuffer(channel_data, dtype=np.float32).reshape(height, width)
    
    return depth


def frustum_culling(points, pose, fx, fy, cx, cy, image_width, image_height, 
                    frustum_near_plane=0.01, frustum_far_plane=20):
    """
    Project points into camera and filter to those within the view frustum.
    
    Returns:
        in_frustum_mask: boolean mask of points in frustum
        points_pixel: (N, 3) pixel coords [x, y, depth]
        points_camera: (N, 4) points in camera space
    """
    points_homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    points_camera = (np.linalg.inv(pose) @ points_homogeneous.T).T

    points_proj = points_camera[:, :3] / points_camera[:, 2:3]
    points_pixel = np.zeros_like(points_proj)
    points_pixel[:, 0] = points_proj[:, 0] * fx + cx
    points_pixel[:, 1] = points_proj[:, 1] * fy + cy
    points_pixel[:, 2] = points_camera[:, 2]
    
    in_frustum_mask = (points_pixel[:, 2] > frustum_near_plane) & (points_pixel[:, 2] < frustum_far_plane)
    in_frustum_mask &= (points_pixel[:, 0] >= 0) & (points_pixel[:, 0] < image_width)
    in_frustum_mask &= (points_pixel[:, 1] >= 0) & (points_pixel[:, 1] < image_height)

    return in_frustum_mask, points_pixel, points_camera


def occlusion_check(points_pixel: np.ndarray, depth_map: np.ndarray, 
                    tolerance: float = 0.05) -> np.ndarray:
    """
    Check which points are visible (not occluded) using rendered depth map.
    
    Args:
        points_pixel: (N, 3) array with [pixel_x, pixel_y, depth]
        depth_map: (H, W) rendered depth
        tolerance: depth tolerance in meters
        
    Returns:
        visible_mask: boolean mask of non-occluded points
    """
    # Get integer pixel coordinates
    px = points_pixel[:, 0].astype(int)
    py = points_pixel[:, 1].astype(int)
    point_depth = points_pixel[:, 2]
    
    # Look up rendered depth at each pixel
    rendered_depth = depth_map[py, px]
    
    # Point is visible if its depth is close to rendered depth
    # (within tolerance means it's the surface we rendered)
    visible_mask = np.abs(point_depth - rendered_depth) < tolerance
    
    return visible_mask


def process_single_image(sample: dict) -> Tuple[str, np.ndarray]:
    """
    Process a single image sample from Label Studio export.
    
    Returns:
        image_file: filename
        label_map: (H, W) array with label IDs
    """
    image_file = sample["data"]["image"].split("-")[-1]
    masks = sample["annotations"][0]["result"]
    
    # Collect masks with their labels
    masks_with_labels = []

    for i in range(len(masks)):
        # Get label (handle both keypoint and brush)
        label = None
        if "brushlabels" in masks[i]["value"]:
            label = masks[i]["value"]["brushlabels"][0]
        elif "keypointlabels" in masks[i]["value"]:
            label = masks[i]["value"]["keypointlabels"][0]

        # Get mask if RLE exists
        if label and "rle" in masks[i]["value"]:
            decoded_mask = rle_to_mask(
                masks[i]["value"]["rle"], 
                masks[i]["original_height"], 
                masks[i]["original_width"]
            )
            decoded_mask = (decoded_mask > 0).astype(np.uint8)
            masks_with_labels.append((label, decoded_mask))

    # If no masks, return empty label map
    if not masks_with_labels:
        # Default size from your YAML
        return image_file, np.zeros((800, 1200), dtype=np.uint8)

    # Get dimensions from first mask
    height, width = masks_with_labels[0][1].shape

    # Majority vote: accumulate votes per pixel
    vote_counts = np.zeros((height, width, NUM_LABELS), dtype=np.uint16)

    for label_name, mask in masks_with_labels:
        if label_name in LABEL_MAPPING:
            label_id = LABEL_MAPPING[label_name]
            vote_counts[:, :, label_id] += mask
        else:
            print(f"  Warning: Unknown label '{label_name}' in {image_file}")

    # Resolve: take argmax where there are votes, else 0 (background)
    has_votes = vote_counts.sum(axis=2) > 0
    label_map = np.zeros((height, width), dtype=np.uint8)
    label_map[has_votes] = vote_counts[has_votes].argmax(axis=1)

    return image_file, label_map


def process_all_images(file_path: str) -> Dict[str, np.ndarray]:
    """
    Process all images from Label Studio export.
    
    Returns:
        Dictionary mapping image filename -> label map (H, W)
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Processing {len(data)} images...")
    print(f"Using label mapping: {LABEL_MAPPING}\n")

    image_labels = {}
    
    for idx, sample in enumerate(data):
        image_file, label_map = process_single_image(sample)
        image_labels[image_file] = label_map
        
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(data)} images")

    print(f"\nDone! Processed {len(image_labels)} images.")
    
    return image_labels


if __name__ == "__main__":
    
    BASE_DIR = '/workspace'
    json_file_path = 'project-6-at-2025-12-11-23-41-b38a3178.json'
    yaml_path = os.path.join(BASE_DIR, 'database_leica_samples.yaml')
    ply_path = os.path.join(BASE_DIR, '2025_05_21_workshop_2_0.001_clean.ply')
    depth_dir = os.path.join(BASE_DIR, 'depth')
    
    # === PARAMETERS ===
    DEPTH_TOLERANCE = 0.05  # 5cm tolerance for occlusion check
    
    # === STEP 1: Load all data ===
    print("=" * 50)
    print("STEP 1: Loading data...")
    print("=" * 50)
    
    # Load label maps from Label Studio export
    image_labels = process_all_images(json_file_path)
    
    # Load camera parameters
    cameras = load_cameras_yaml(yaml_path)
    
    # Load point cloud
    points = load_point_cloud(ply_path)
    num_points = len(points)
    
    # === STEP 2: Initialize vote accumulator ===
    # For each point, track votes from each view
    # Shape: (num_points, num_labels)
    vote_counts = np.zeros((num_points, NUM_LABELS), dtype=np.uint16)
    
    # === STEP 3: Process each image ===
    print("\n" + "=" * 50)
    print("STEP 2: Projecting points into each view...")
    print("=" * 50)
    
    processed = 0
    for image_file, label_map in image_labels.items():
        # Check if we have camera params for this image
        if image_file not in cameras:
            print(f"  Warning: No camera params for {image_file}, skipping")
            continue
        
        cam = cameras[image_file]
        
        # Construct depth map path (image0001.jpg -> image0001.exr)
        depth_file = image_file.replace('.jpg', '.exr')
        depth_path = os.path.join(depth_dir, depth_file)
        
        if not os.path.exists(depth_path):
            print(f"  Warning: No depth map for {image_file}, skipping")
            continue
        
        # Load depth map
        depth_map = load_depth_map(depth_path)
        
        # Frustum culling
        in_frustum, points_pixel, _ = frustum_culling(
            points, 
            cam['pose'], 
            cam['fx'], cam['fy'], 
            cam['cx'], cam['cy'],
            cam['width'], cam['height']
        )
        
        if not np.any(in_frustum):
            continue
        
        # Get indices and pixel coords of points in frustum
        frustum_indices = np.where(in_frustum)[0]
        frustum_pixels = points_pixel[in_frustum]
        
        # Occlusion check
        visible_mask = occlusion_check(frustum_pixels, depth_map, DEPTH_TOLERANCE)
        
        # Get final visible point indices
        visible_indices = frustum_indices[visible_mask]
        visible_pixels = frustum_pixels[visible_mask]
        
        if len(visible_indices) == 0:
            continue
        
        # Look up labels for visible points
        px = visible_pixels[:, 0].astype(int)
        py = visible_pixels[:, 1].astype(int)
        labels = label_map[py, px]
        
        # Accumulate votes
        for idx, label_id in zip(visible_indices, labels):
            vote_counts[idx, label_id] += 1
        
        processed += 1
        if processed % 100 == 0:
            print(f"  Processed {processed} images...")
    
    print(f"\nProcessed {processed} images total")
    
    # === STEP 4: Majority vote ===
    print("\n" + "=" * 50)
    print("STEP 3: Computing majority vote...")
    print("=" * 50)
    
    # Points with at least one vote
    has_votes = vote_counts.sum(axis=1) > 0
    
    # Final labels (default to 0 = background)
    final_labels = np.zeros(num_points, dtype=np.uint8)
    final_labels[has_votes] = vote_counts[has_votes].argmax(axis=1)
    
    # Stats
    labeled_count = np.sum(final_labels > 0)
    print(f"Points with labels: {labeled_count}/{num_points} ({100*labeled_count/num_points:.1f}%)")
    print("\nLabel distribution:")
    for label_name, label_id in LABEL_MAPPING.items():
        count = np.sum(final_labels == label_id)
        if count > 0:
            print(f"  {label_name} (ID={label_id}): {count} points")
    
    # === STEP 5: Save results ===
    print("\n" + "=" * 50)
    print("STEP 4: Saving results...")
    print("=" * 50)
    
    output_path = 'labeled_pointcloud.txt'
    
    # Save as: X Y Z Label
    output_data = np.column_stack([points, final_labels])
    np.savetxt(output_path, output_data, fmt='%.6f %.6f %.6f %d', 
               header='X Y Z Label', comments='')
    
    print(f"Saved to {output_path}")
    print("Done!")