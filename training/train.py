"""
Trains a Semantic Segmentation of Aerial Imagery Model.
"""

import torch
import splitfolders
import numpy as np
import torch.optim as optim
import segmentation_models_pytorch as smp
import utils,engine,data_setup,predictions
import json

from pathlib import Path
from torch.optim import lr_scheduler

# Resolved from this file, so the script works from any working directory.
TRAINING_DIR = Path(__file__).resolve().parent
DATA_DIR = TRAINING_DIR.parent / "data"
MODEL_OUTPUT_DIR = TRAINING_DIR / "UNet_Model_Output"
MODEL_NAME = "model_full_v02"


if __name__ == "__main__":
    # Set the manual seeds
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Setup target device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device: ", device)

    # Setup hyperparameters
    NUM_EPOCHS = 5
    BATCH_SIZE = 16
    # Augmentations of data_setup.get_transforms; they also normalize the images with the
    # training set's mean and std, which are then saved next to the model for the ONNX export.
    USE_DATA_AUGMENTATION = False

    loss = []
    IoUs = []

    data_dir = str(DATA_DIR / "processed")
    output_dir = str(TRAINING_DIR / "train_split" / "osm_only")

    # ---Train/Test split, uncomment if needed---
    # splitfolders.ratio(data_dir, output=output_dir, ratio=(0.8, 0.1, 0.1))

    
    data_augmentation = None
    if USE_DATA_AUGMENTATION:
        means, stds = data_setup.get_means_stds(output_dir=output_dir)
        data_augmentation = data_setup.get_transforms(means=means, stds=stds)

    # Create DataLoaders with help from data_setup.py
    dataloaders, dataset_sizes = data_setup.create_dataloaders(
        output_dir=output_dir,
        data_augmentation=data_augmentation,
        batch_size=BATCH_SIZE
    )

    #  Create segmentation model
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

    ## Model inItialization
    model = model.to(device)
    metric_UNet = utils.MeanIoU()
    criterion_UNet = utils.MultiDiceLoss()
    optimizer_UNet = optim.Adam(model.parameters(), lr=0.0005)
    exp_lr_scheduler_UNet = lr_scheduler.StepLR(optimizer_UNet, step_size=7, gamma=0.1)

    # Trainer
    trainer = engine.Trainer(model=model,
                             dataloaders=dataloaders,
                             epochs=NUM_EPOCHS,
                             metric=metric_UNet,
                             criterion=criterion_UNet, 
                             optimizer=optimizer_UNet,
                             scheduler=exp_lr_scheduler_UNet,
                             save_dir=str(MODEL_OUTPUT_DIR),
                             device=device,
                             save_checkpoint=True)
    print("Starting training...")

    ## Training process
    model_results = trainer.train_model()
    trainer.save_best_model(MODEL_NAME)
    if USE_DATA_AUGMENTATION:
        # Read by tools/export_onnx.py, which builds the normalization into the ONNX model.
        with open(MODEL_OUTPUT_DIR / f"{MODEL_NAME}_normalization.json", "w") as f:
            json.dump({"mean": means.tolist(), "std": stds.tolist()}, f, indent=2)

    ## Evaluate the model
    outputs = predictions.evaluate_model(model=model, dataloaders=dataloaders['val'], 
                                         metric=metric_UNet,criterion=criterion_UNet,
                                         device=device)

    ## Display the predictions
    (DATA_DIR / "results").mkdir(parents=True, exist_ok=True)
    images, masks = next(iter(dataloaders['test']))
    i = 0
    for idx in range(len(images)):
        if i >= 10:
            break
        i = i+1
        original_image = np.transpose(images[idx])
        ground_truth_mask = np.transpose(np.argmax(masks[idx], axis=0, keepdims=True))
        res = predictions.predict_mask(img=images, model=model, device=device)
        predicted_mask = np.transpose(np.argmax(res[idx].to('cpu'), axis=0, keepdims=True))
        utils.display(path=str(DATA_DIR / "results" / f"full_part02_{idx}"), save=True, original_image=original_image, ground_truth_mask=ground_truth_mask, predicted_mask=predicted_mask)