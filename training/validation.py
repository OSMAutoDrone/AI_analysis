"""Runs the prediction and IoU computation on the test split after training."""
import numpy as np
import torch
from data_setup import MaskColorMap
from predictions import predict_mask
import segmentation_models_pytorch as smp
import utils
from PIL import Image
import json
import os
from pathlib import Path

# Resolved from this file, so the script works from any working directory.
TRAINING_DIR = Path(__file__).resolve().parent
TEST_DIR = TRAINING_DIR / "train_split" / "test"
MODEL_PATH = TRAINING_DIR / "UNet_Model_Output" / "test_model.pth"
# Written by train.py when the model was trained on normalized images.
NORMALIZATION_PATH = MODEL_PATH.with_name(f"{MODEL_PATH.stem}_normalization.json")


if __name__ == '__main__':

    ENCODER = 'efficientnet-b4'
    ENCODER_WEIGHTS = 'imagenet'
    ACTIVATION = 'softmax2d'

    # create segmentation model with pretrained encoder
    model = smp.Unet(
        encoder_name=ENCODER,
        encoder_weights=ENCODER_WEIGHTS,
        classes=4,
        activation=ACTIVATION,
    )
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    normalization = None
    if NORMALIZATION_PATH.is_file():
        with open(NORMALIZATION_PATH) as f:
            normalization = json.load(f)
    base_path = TEST_DIR / "img"
    color_map = {color.value: idx for idx, color in enumerate(MaskColorMap)}

    for d, r, f in os.walk(base_path):
        for file in f:
            img = Image.open(os.path.join(d, file))
            mask = Image.open(TEST_DIR / "mask" / file.replace(".jpg", ".png"))

            img_arr = np.array(img)
            mask_arr = np.array(mask.convert('RGB'))
            mask_arr = utils.rgb_to_class(mask_arr, color_map)

            img_model = img_arr.transpose(2, 0, 1)
            img_tensor = utils.np_to_tensor(img_model)
            if normalization is not None:
                mean = torch.tensor(normalization["mean"]).view(1, 3, 1, 1)
                std = torch.tensor(normalization["std"]).view(1, 3, 1, 1)
                img_tensor = (img_tensor - mean) / std

            res = predict_mask(img_tensor, model, "cpu")  # (1, C, H, W)
            predicted_mask = torch.argmax(res[0], dim=0)  # (H, W) long tensor

            iou = utils.compute_iou(predicted_mask, mask_arr, "cpu", num_classes=4)
            print(f"IoU score for {file}: {iou:.4f}")

            display_mask = predicted_mask.numpy()
            utils.display(original_image=img_arr, mask=mask_arr, predicted_mask=display_mask)

