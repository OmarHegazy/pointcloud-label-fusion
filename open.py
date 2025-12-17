import json
import os

import numpy as np

from typing import List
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
    # print('RLE params:', num, 'values,', word_size, 'word_size,', rle_sizes, 'rle_sizes')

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

def process_label_studio_export(file_path):
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    images_files = [sample["data"]["image"].split("-")[1] for sample in data]
    labels = []
    
    for sample in data:
        image_file = sample["data"]["image"].split("-")[1]
        masks = sample["annotations"][0]["result"]
        decoded_masks = []
    
        for i in range(len(masks)):
            # rle = masks[i]["value"]["rle"]
            if "brushlabels" in masks[i]["value"]:
                label = masks[i]["value"]["brushlabels"]
            elif "keypointlabels" in masks[i]["value"]:
                label = masks[i]["value"]["keypointlabels"]
            labels.append(label)

            if "rle" in masks[i]["value"]:
                decoded_masks.append(rle_to_mask(masks[i]["value"]["rle"], masks[i]["original_height"], masks[i]["original_width"]))

        decoded_masks = np.array(decoded_masks) / 255.0

        # if len(decoded_masks) > 0:
        #     plt.figure(figsize=(10, 10))
            
        #     # Note: To plot the original image, you would need to load it here.
        #     image = plt.imread(os.path.join("leica_samples", image_file))
        #     plt.imshow(image)

        #     # Combine all mask layers into one 2D array for visualization
        #     combined_mask = np.max(decoded_masks, axis=0)
            
        #     plt.imshow(combined_mask, alpha=0.8)
        #     plt.show()


    labels = [len(l) for l in labels]
    kind_of_labels = set(labels)


if __name__ == "__main__":
    # Replace 'export.json' with your actual Label Studio export filename
    json_file_path = 'project-6-at-2025-12-11-23-41-b38a3178.json' 
    
    process_label_studio_export(json_file_path)