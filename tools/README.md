# tools

Scripts to build the training dataset from OpenStreetMap, and to export the trained model for the
QGIS plugin. Run them from any folder: data paths are resolved from the scripts' location
(`data/` and `OSM-class-lists/` at the project root). Dependencies: `training/requirements.txt`.

| File | Purpose | Run as script |
|---|---|---|
| `auto_masking.py` | Rasterizes OSM features into RGB class masks. `build_dataset()` turns each georeferenced image of `data/source/` into an image, a mask and a side-by-side visualization in `data/base/{img,mask,viz}/`. Also imported by the QGIS plugin. | `python tools/auto_masking.py` |
| `overpass_router.py` | Downloads the OSM features of a bounding box from the Overpass API (query template: `data/OSM_request.txt`), with mirrors, retries and timeouts, and converts them to a GeoDataFrame. Used by `auto_masking.py`. | No |
| `segmentation_metrics.py` | Class list and colors, RGB mask to class-index conversion, per-class IoU (used by the QGIS plugin). | No |
| `data_reviewer.py` | Manual review of the generated dataset: shows each visualization of `data/base/viz/`; the left arrow key discards the sample (deletes its image and mask, moves the visualization to `data/base/discarted/`), the right arrow key keeps it. | `python tools/data_reviewer.py` |
| `preprocessing.py` | Center-crops the reviewed pairs of `data/base/{img,mask}/` to 4:3, resizes them to 640×480 and writes them, with optional augmentations, to `data/processed/{img,mask}/`. | `python tools/preprocessing.py` |
| `mask_converter.py` | Converts class-index masks (e.g. masks corrected in an external tool) from `data/base/mask_modif/` to RGB masks in `data/base/mask_rgb/`. | `python tools/mask_converter.py` |
| `export_onnx.py` | Exports a trained checkpoint (`.pth`) to ONNX for the QGIS plugin and checks the ONNX output against PyTorch. | `python tools/export_onnx.py [--checkpoint ...] [--output ...]` |

## Mask classes

Defined in `segmentation_metrics.py` (and `MaskColorMap` in `training/data_setup.py`):

| Index | Class | RGB | OSM features |
|---|---|---|---|
| 0 | unlabelled | (0, 0, 0) | everything else |
| 1 | building | (255, 255, 0) | `building=*` polygons |
| 2 | water | (0, 64, 255) | `natural=water` polygons |
| 3 | road | (240, 30, 44) | `highway=*` lines listed in `OSM-class-lists/highway.txt` (widened by a binary dilation, see `road_masking`), `highway=*` and `amenity=parking` polygons |

Classes are drawn in this order: water, roads, buildings; a later class overwrites an earlier one.

## Notes

- `auto_masking.py`, `overpass_router.py` and `segmentation_metrics.py` are copied into the QGIS
  plugin by `qgis_plugin/deploy.py`: a change there changes both the training masks and the
  plugin's OSM masks. They must keep working in QGIS's Python, which has no cv2, matplotlib,
  tqdm nor albumentations (import those inside the functions that need them).
- `data_reviewer.py` uses the key names of a French Windows keyboard layout (`"gauche"`,
  `"droite"`); use `"left"` and `"right"` on an English layout.
