import json
import os

import numpy as np

from typing import List, Dict, Tuple
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt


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


# Fixed label mapping based on your Label Studio setup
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
    json_file_path = 'project-6-at-2025-12-11-23-41-b38a3178.json' 
    
    # Process all images
    image_labels = process_all_images(json_file_path)
    
    # Print sample stats for first image
    first_image = list(image_labels.keys())[0]
    first_label_map = image_labels[first_image]
    
    print(f"\nSample - {first_image}:")
    print(f"  Shape: {first_label_map.shape}")
    for label_name, label_id in LABEL_MAPPING.items():
        count = np.sum(first_label_map == label_id)
        if count > 0:
            print(f"  {label_name} (ID={label_id}): {count} pixels")

