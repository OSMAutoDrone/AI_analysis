# training

Trains the U-Net that segments aerial images into buildings, water and roads, using masks
generated from OpenStreetMap (see `tools/`). The trained model is exported to ONNX for the QGIS
plugin (`qgis_plugin/`).

This code started from
[Semantic Segmentation of Aerial Imagery](https://github.com/Followb1ind1y/Semantic-Segmentation-of-Aerial-Imagery)
by Followb1ind1y (Apache-2.0, see `LICENSE`), adapted to 4 classes and to OSM-generated masks.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r training/requirements.txt
```
For GPU training, install PyTorch first, see the header of `requirements.txt`.

## Model

| | |
|---|---|
| Architecture | U-Net, `segmentation_models_pytorch` |
| Encoder | `efficientnet-b4`, ImageNet weights |
| Classes | 4: unlabelled, building, water, road (colors in `tools/README.md`) |
| Input | RGB 640×480, values scaled to [0, 1], no mean/std normalization |
| Output | `softmax2d` probabilities, one channel per class |
| Loss | `MultiDiceLoss` (Dice averaged over building, water, road) |
| Metric | `MeanIoU` (IoU averaged over building, water, road) |
| Optimizer | Adam, lr 5e-4, `StepLR` (step 7, gamma 0.1) |

## Full workflow

All commands are run from the project root.

1. **Source images**: georeferenced RGB rasters in `data/source/` (the current ones are
   EPSG:3857 GeoTIFFs at 0.25 m/px, 2048×1536 px).
2. **OSM masks**: `python tools/auto_masking.py` queries OpenStreetMap for each image and writes
   `data/base/img/`, `data/base/mask/` and `data/base/viz/`.
3. **Review**: `python tools/data_reviewer.py` to discard the samples whose OSM mask does not
   match the image (missing or misplaced features).
4. **Preprocessing**: `python tools/preprocessing.py` crops and resizes the kept pairs to 640×480
   in `data/processed/`.
5. **Train/val/test split**: uncomment the `splitfolders.ratio(...)` line of `train.py` (80/10/10)
   to create `training/train_split/osm_only/{train,val,test}/{img,mask}/`.
6. **Training**: `python training/train.py`. Checkpoints go to
   `training/UNet_Model_Output/checkpoint/`, the best model to
   `training/UNet_Model_Output/model_full_v02.pth`, sample predictions to `data/results/`.
7. **Evaluation**: `python training/validation.py` prints the IoU of each test image and shows its
   prediction.
8. **Export**: `python tools/export_onnx.py` writes
   `qgis_plugin/osm_segmentation_iou/models/model.onnx`.

## Files

| File | Purpose |
|---|---|
| `train.py` | Training script: hyperparameters, data split, model, training loop, evaluation |
| `data_setup.py` | Dataset, DataLoaders, mask color map, one-hot encoding, augmentations |
| `engine.py` | `Trainer`: training/validation loop, checkpoints, best model |
| `predictions.py` | Model evaluation on a DataLoader, mask prediction |
| `utils.py` | Losses, metrics, model saving/loading, plotting |
| `validation.py` | IoU and visualization on the test split after training |

## Configuration

The settings are at the top of `train.py`'s main block:
- `NUM_EPOCHS`, `BATCH_SIZE`;
- `data_dir` (preprocessed data) and `output_dir` (split dataset);
- training starts from the ImageNet encoder weights; to resume from a checkpoint, load its
  `model_state_dict`, `optimizer_state_dict` and `scheduler_state_dict` before creating the `Trainer`;
- `USE_DATA_AUGMENTATION` (off by default) enables the augmentations of
  `data_setup.get_transforms`. They also normalize the images with the training set's mean and
  std, saved to `UNet_Model_Output/<model>_normalization.json`. `validation.py` applies it, and
  `tools/export_onnx.py` builds it into the ONNX model, so the QGIS plugin needs no change.

`validation.py` loads `UNet_Model_Output/test_model.pth`; change the path to evaluate another
model.
