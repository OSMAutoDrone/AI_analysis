# OSM Segmentation IoU (QGIS plugin)

Compares the U-Net segmentation (building, water, road) of an orthophoto with OpenStreetMap and
maps the IoU of each tile.

## Pipeline

```
Orthophoto GeoTIFF → reprojected to EPSG:3857 at the target resolution → square tiles
   (or Z/X/Y tile folder → zoom closest to the target resolution)
            → skip mostly transparent tiles
            → OSM features (one Overpass query, or loaded vector layers)
            → per tile: ONNX prediction + OSM rasterization → per-class IoU
            → layers: IoU heatmap, segmentation raster, OSM mask raster
```

## Inputs

- **Orthophoto (GeoTIFF)**, e.g. ODM's `odm_orthophoto.tif`: pick a raster layer of the project, or
  use `...` to load a file (it is added to the project as a layer). The image is reprojected on the
  fly to EPSG:3857 (like the training data) at the target resolution, then cut into a regular grid of
  *tile size* × *tile size* pixels starting at its top-left corner. The parts of edge tiles outside
  the image count as transparent.
- **Tile folder (Z/X/Y)**: `<z>/<x>/<y>.png` as written by OpenDroneMap; the zoom level closest to
  the target resolution is used, one tile = one heatmap cell.

The model was trained at about 0.5 m/px: keep the target resolution close to that.

## Outputs

| Layer | Content |
|---|---|
| IoU heatmap | One polygon per tile: `iou_mean`, `iou_building`, `iou_water`, `iou_road`, `valid_frac`. Red = low IoU, green = high IoU. |
| Segmentation | Model classes; background is transparent. |
| OSM mask | OSM classes rasterized like the training masks (`tools/auto_masking.py`). |

IoU rules (`tools/segmentation_metrics.py`):
- transparent pixels are ignored;
- a class absent from both the prediction and OSM gets a NULL IoU and does not count in the mean;
- a tile with none of the classes in either mask gets `iou_mean = 1`.

The rasters are temporary files; use the export options to keep them.

## Code layout

| Path | Role |
|---|---|
| `osm_segmentation_iou.py` | Menu entry, dialog wiring, adds the result layers |
| `osm_segmentation_iou_dialog_base.ui` | Dialog layout (edit with Qt Designer) |
| `segmentation_task.py` | Runs the pipeline in the background (`QgsTask`) |
| `output_layers.py` | GeoTIFF writing, layer creation and styles |
| `vector_input.py` | Converts loaded OSM vector layers to a GeoDataFrame |
| `dependency_installer.py` | Installs the missing Python packages with pip (`QgsTask`), see `core/dependencies.py` for the package list |
| `core/` | QGIS-independent pipeline: tile sources (`geotiff_source.py`, `tile_source.py`), ONNX inference, IoU loop |
| `shared/` (deployed only) | Copies of `tools/auto_masking.py`, `overpass_router.py`, `segmentation_metrics.py` |

## Installation (users)

1. Download `osm_segmentation_iou.zip` from the repository's **Releases** page (not GitHub's
   *Code > Download ZIP*, which contains the whole repository and cannot be installed as a plugin).
2. In QGIS: *Plugins > Manage and Install Plugins > Install from ZIP*, select the ZIP, then
   *Install Plugin*.
3. Open *Plugins > OSM Segmentation IoU*. The first time, the plugin lists the Python packages
   QGIS does not include (onnxruntime, rasterio, overpy, mercantile) and offers to install them.
   Click *Yes*: they are installed in the background with pip, for the current Windows user only
   (`pip install --user`, no administrator rights needed). The dialog opens when the installation
   is done. pip's output is in *View > Panels > Log Messages*, *OSM Segmentation IoU* tab.

If the automatic installation fails (no internet, proxy, blocked pip...), install the packages
manually as described in [step 2 below](#2-install-the-dependencies), then restart QGIS.

## Modifying the plugin (developers)

Everything below runs in the **OSGeo4W Shell**, installed with QGIS (Windows Start menu >
*QGIS 3.x* > *OSGeo4W Shell*). Its `python` is QGIS's own Python, the one the plugin runs in:
no virtual environment to create or manage, and what works in the shell works in QGIS.

### 1. Get the code

```
cd C:\path\to\AI_analysis
```
(`git clone` the repository first if needed.) All the commands below are run from this
project root.

### 2. Install the dependencies

Check the numpy version QGIS ships:
```
python -c "import numpy; print(numpy.__version__)"
```
then install the missing packages, pinning numpy to that version (e.g. `1.26.4`):
```
python -m pip install --user onnxruntime rasterio overpy mercantile "numpy==1.26.4"
```
- `--user` installs into your Windows user folder: no administrator rights needed, and QGIS's
  own folder (under *Program Files*) is left untouched.
- The numpy pin stops pip from upgrading numpy, which would break QGIS's GDAL bindings.
- geopandas, scipy and pillow already come with QGIS. The full list the plugin checks is
  `REQUIRED_PACKAGES` in `osm_segmentation_iou/core/dependencies.py`: add any new dependency there
  too, so the automatic installer knows about it.

### 3. Edit, deploy, test

Where to make a change:

| To change... | Edit |
|---|---|
| Dialog layout | `osm_segmentation_iou/osm_segmentation_iou_dialog_base.ui` (Qt Designer, installed with QGIS) |
| Tiling, inference, IoU loop | `osm_segmentation_iou/core/` |
| Layers, colors, exports | `osm_segmentation_iou/output_layers.py` |
| OSM query | `data/OSM_request.txt` |
| Road types kept in the OSM masks | `OSM-class-lists/highway.txt` |
| Classes, colors, IoU rules, rasterization | `tools/segmentation_metrics.py`, `tools/auto_masking.py` |

The files in `tools/`, `data/` and `OSM-class-lists/` are shared with the training-dataset
generation, so a change there also changes the training masks. They are copied into the plugin
by `deploy.py`: always edit the originals, never the copies in the deployed `shared/` and
`resources/` folders (they are overwritten at each deploy).

Then install your version into your QGIS profile:
```
python qgis_plugin/deploy.py
```
and restart QGIS (or reload the plugin with the *Plugin Reloader* plugin, faster when iterating).
Use `--plugins-dir <folder>` to deploy into another QGIS profile.

### 4. Use another model

The plugin runs any ONNX model with:
- input: one float32 tensor `(1, 3, H, W)`, RGB scaled to `[0, 1]` (no mean/std normalization),
  with dynamic `H` and `W` (the plugin pads tiles to multiples of 32);
- output: `(1, 4, H, W)` scores, one channel per class in the order of `CLASSES` in
  `tools/segmentation_metrics.py` (unlabelled, building, water, road); the plugin takes the argmax.

To try a model without redeploying, select its `.onnx` file in the dialog's *Model* field. To
ship it with the plugin, replace `qgis_plugin/osm_segmentation_iou/models/model.onnx` and deploy
again. `.onnx` files are ignored by `.gitignore`: the model is not stored in the repository and
is only distributed inside the plugin ZIP attached to each GitHub Release.

A PyTorch checkpoint (`.pth`) from `training/` is converted with `tools/export_onnx.py`
(`--checkpoint` and `--output` options). This script needs PyTorch and
segmentation-models-pytorch: run it in the training environment, not in the OSGeo4W Shell
(installing PyTorch into QGIS's Python is heavy and risks replacing QGIS's numpy).
```
python tools/export_onnx.py --checkpoint training/UNet_Model_Output/<model>.pth
```
It also checks that the ONNX model gives the same output as the checkpoint. If the model was
trained on normalized images, the mean/std saved by `train.py` (`<model>_normalization.json`, next
to the checkpoint) is built into the ONNX model, so its input stays RGB in `[0, 1]`.

### 5. Build the ZIP for users

Increase `version` in `osm_segmentation_iou/metadata.txt`, then:
```
python qgis_plugin/deploy.py --zip
```
This writes `dist/osm_segmentation_iou.zip` (plugin code + shared modules + OSM resources +
model), ready for *Install from ZIP*. Attach it to a GitHub Release whose tag matches the
version, so the release's source code archive matches the plugin.

## Known limitations

- Tiles are processed one by one, but the two result mosaics are kept in memory
  (about 2 bytes per pixel at the target resolution).
- One Overpass query covers the whole area: very large orthophotos may hit the server timeout.
- Vector layers must have OSM tags as fields (`highway`, `building`, `natural`, `amenity`), as QuickOSM does.
