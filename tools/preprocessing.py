import os
import cv2
import numpy as np
import albumentations as A
from tqdm import tqdm
from pathlib import Path
from PIL import Image

# ------------------------------------------------------------------ #
#  CONFIGURATION                                                       #
# ------------------------------------------------------------------ #
# Resolved from this file, so the script works from any working directory.
data_path        = Path(__file__).resolve().parent.parent / "data"
img_input_path   = data_path / "base" / "img"
mask_input_path  = data_path / "base" / "mask"
img_output_path  = data_path / "processed" / "img"
mask_output_path = data_path / "processed" / "mask"

TARGET_RATIO     = (4, 3)       # width : height
TARGET_SIZE      = (640, 480)   # (width, height) after resize
N_AUGMENTATIONS  = 0            # augmented variants per image

# ------------------------------------------------------------------ #
#  PIPELINE ALBUMENTATIONS                                             #
# ------------------------------------------------------------------ #
augmentation_pipeline = A.Compose([
    A.HorizontalFlip(p=0.4),
    A.VerticalFlip(p=0.4),
    A.ShiftScaleRotate(
        shift_limit=0.05,
        scale_limit=0.1,
        rotate_limit=15,
        border_mode=cv2.BORDER_REFLECT,
        p=0.5
    ),
    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=0.5
    ),
    A.HueSaturationValue(
        hue_shift_limit=20,
        sat_shift_limit=30,
        val_shift_limit=20,
        p=0.3
    ),
    A.GaussianBlur(blur_limit=(3, 5), p=0.2)
])

# ------------------------------------------------------------------ #
#  FONCTIONS                                                           #
# ------------------------------------------------------------------ #
def crop_to_ratio(image: np.ndarray, mask: np.ndarray, ratio: tuple) -> tuple:
    """Center-crops the image and mask to the target ratio."""
    h, w = image.shape[:2]
    target_w, target_h = ratio

    if w / h > target_w / target_h:
        # Too wide: crop the sides
        new_w = int(h * target_w / target_h)
        x_start = (w - new_w) // 2
        image = image[:, x_start:x_start + new_w]
        mask  = mask[:, x_start:x_start + new_w]
    else:
        # Too tall: crop the top and bottom
        new_h = int(w * target_h / target_w)
        y_start = (h - new_h) // 2
        image = image[y_start:y_start + new_h, :]
        mask  = mask[y_start:y_start + new_h, :]

    return image, mask


def resize_pair(image: np.ndarray, mask: np.ndarray, size: tuple) -> tuple:
    """Resizes to size = (width, height); the mask uses NEAREST so classes are not interpolated."""
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    mask  = cv2.resize(mask,  size, interpolation=cv2.INTER_NEAREST)
    return image, mask


def save_pair(image: np.ndarray, mask: np.ndarray, img_out: str, mask_out: str):
    Image.fromarray(image).save(img_out,  quality=95, subsampling=0)
    Image.fromarray(mask).save(mask_out)


def process_pair(img_file: str):
    img_path  = os.path.join(img_input_path,  img_file)
    # Images may be .jpg (auto_masking.py output) or .png; masks are always .png.
    stem = os.path.splitext(img_file)[0]
    mask_file = stem + ".png"
    msk_path  = os.path.join(mask_input_path, mask_file)

    if not os.path.exists(msk_path):
        print(f"  Missing mask for {img_file}, skipped.")
        return

    image = np.array(Image.open(img_path).convert("RGB"))
    mask  = np.array(Image.open(msk_path).convert("RGB"))

    # 1. Crop to 4:3
    image, mask = crop_to_ratio(image, mask, TARGET_RATIO)

    # 2. Resize
    image, mask = resize_pair(image, mask, TARGET_SIZE)

    # 3. Save the original version (no augmentation)
    save_pair(
        image, mask,
        os.path.join(img_output_path,  f"{stem}_orig.jpg"),
        os.path.join(mask_output_path, f"{stem}_orig.png"),
    )

    # 4. Augmentations
    for i in range(N_AUGMENTATIONS):
        augmented = augmentation_pipeline(image=image, mask=mask)
        save_pair(
            augmented["image"], augmented["mask"],
            os.path.join(img_output_path,  f"{stem}_aug{i:02d}.jpg"),
            os.path.join(mask_output_path, f"{stem}_aug{i:02d}.png"),
        )


# ------------------------------------------------------------------ #
#  MAIN                                                                #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    os.makedirs(img_output_path,  exist_ok=True)
    os.makedirs(mask_output_path, exist_ok=True)

    files = [f for f in os.listdir(img_input_path) if (f.endswith(".jpg") or f.endswith(".png"))]
    print(f"{len(files)} images found, {N_AUGMENTATIONS} augmentations each "
          f"-> {len(files) * (N_AUGMENTATIONS + 1)} output pairs.")

    for img_file in tqdm(files):
        process_pair(img_file)

    print("Preprocessing done.")