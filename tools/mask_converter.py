import os
from pathlib import Path

import numpy as np
from PIL import Image

# Resolved from this file, so the script works from any working directory.
MASK_DIR = Path(__file__).resolve().parent.parent / "data" / "base" / "mask_modif"
OUTPUT_DIR = MASK_DIR.parent / "mask_rgb"

def class_to_rgb(mask_class, color_map):
    """Converts a class-index mask to an RGB mask.

    Args:
        mask_class: (H, W) array of class indices.
        color_map: {(R, G, B): [class indices drawn with this color]}.

    Returns:
        (H, W, 3) uint8 RGB mask.
    """
    mask_rgb = np.zeros((*mask_class.shape, 3), dtype=np.uint8)
    for color, class_ids in color_map.items():
        match = np.isin(mask_class, class_ids)
        mask_rgb[match] = np.array(color)
    return mask_rgb

if __name__ == '__main__':
    OUTPUT_DIR.mkdir(exist_ok=True)
    for d, r, f in os.walk(MASK_DIR):
        for file in f:
            img = Image.open(os.path.join(d, file))
            mask_array = np.array(img)
            inv_color_map = {
                (0, 0, 0): [1,5,6,7],  # Unlabelled
                (255, 255, 0): [2],  # Building
                (0, 64, 255): [4],  #water
                (240, 30, 44): [3],  # Road
            }
            converted_mask = class_to_rgb(mask_array, inv_color_map)
            Image.fromarray(converted_mask).save(OUTPUT_DIR / file)
