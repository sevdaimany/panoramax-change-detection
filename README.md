# CYWS-360: Change Detection in Panoramic Street-Level Imagery

A change-detection model for 360° equirectangular images, built on top of [CYWS-3D](https://github.com/ragavsachdeva/CYWS-3D) and adapted for [Panoramax](https://panoramax.fr/) data.

Given two panoramic images of the same location captured at different times, the model localises what has changed and returns bounding boxes for each changed region.


## How it works

The pipeline has four stages:

1. **Feature extraction** — A frozen DINOv3 ViT-Base backbone (`vit_base_patch16_dinov3`) extracts multi-scale features from both images simultaneously. `dynamic_img_size=True` lets the model handle wide panoramic resolutions natively via Rotary Position Embeddings.

2. **3D feature registration** — The `FeatureRegistrationModule` geometrically aligns features from image 1 onto the viewpoint of image 2 and vice versa. In panorama mode this uses equirectangular-to-3D back-projection followed by a rigid transform (estimated from precomputed depth maps and relative camera poses). The difference between each image and its warped counterpart is fed to the decoder.

3. **UNet encoder-decoder** — A UNet processes the difference features and fuses them with the first DINOv3 layer via a `FeatureFusionBlock`, producing dense per-pixel feature maps at the input resolution.

4. **CenterNet detection head** — An MMDetection `CenterNetHead` predicts a heatmap, width/height, and offset for each image, producing axis-aligned bounding boxes around changed objects.


## Project structure

```
.
├── src/cyws360/
│   ├── model.py                # Model, FeatureBackbone, CenterNet head wiring
│   ├── registeration_module.py # 3D / 2D feature warping and registration
│   ├── geometry.py             # Equirect projection, coordinate transforms
│   ├── building_blocks.py      # DownSamplingBlock, FeatureFusionBlock, Sequence2SpatialBlock
│   ├── unet.py / unet_base.py  # UNet decoder
│   ├── eval.py / eval2.py      # mAP evaluator
│   ├── depthpromodule.py       # Depth estimation wrapper
│   ├── segmentation.py         # Segmentation utilities
│   └── correspondence_extractor.py
├── src/vendor/                 # Bundled third-party libraries
│   ├── RoMa / RoMaV2           # Feature matching
│   ├── UniDepth                # Metric depth estimation
│   ├── Depth-Anything-3        # Monocular depth
│   ├── DAP                     # Dense alignment
│   └── map-anything
├── training/
│   ├── dataset.py              # ChangeDetectionDataset
│   ├── pl_model.py             # PyTorch Lightning module
│   ├── evaluation.py           # Validation loop / mAP computation
│   └── callbacks.py            # Image prediction logger, metric printer
├── train.py                    # Entry point for training and testing
├── config.yml                  # All hyperparameters and paths
├── city_splits.json            # Train / val / test city splits
├── run_train.sh                # SLURM job script
└── cyws-3d.ckpt                # Pre-trained CYWS-3D weights (starting point)
```


## Dataset format

Each sample lives in a directory and contains:

| File | Description |
|---|---|
| `02_prev_1.png` / `03_center.png` / `04_next_1.png` | Reference frames (unchanged) |
| `03_center_changed.png` | Changed version of the centre frame |
| `*_bbox.txt` | Bounding boxes of the changed region |
| `metadata.json` | Sequence metadata |

Depth maps and relative camera poses are stored separately under `pipeline_poses_dir`:
- `{city}/{seq_id}/depth/{frame}.npz` — monocular depth maps
- `{city}/{seq_id}/poses/relative_poses.npz` — pre-computed extrinsics

Cities are split into train / val / test sets via `city_splits.json`.


## Setup

```bash
# Create and activate the environment
conda activate my360

# Install the package and vendored dependencies
pip install -e .
```



## Configuration

All settings live in `config.yml`. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `input_size` | `[320, 768]` | Height × Width fed to the model |
| `batch_size` | `8` | Per-GPU batch size |
| `epochs` | `50` | Total training epochs |
| `lr` | `0.0001` | Base learning rate |
| `lr_schedule` | `warmup_cosine` | `flat`, `cosine`, or `warmup_cosine` |
| `warmup_epochs` | `5` | Warm-up epochs (only for `warmup_cosine`) |
| `devices` | `3` | GPUs per node |
| `num_nodes` | `4` | Number of SLURM nodes |
| `panorama_mode` | `True` | Enable equirectangular geometry |
| `use_dinov3` | `True` | Use DINOv3 backbone (vs DINOv2) |
| `load_weights_from` | `cyws-3d.ckpt` | Pre-trained checkpoint to warm-start from |
| `data_path` | *(cluster path)* | Root of the labelled image data |
| `pipeline_poses_dir` | *(cluster path)* | Root of depth maps and poses |
| `output_dir` | *(cluster path)* | Where checkpoints and logs are written |

---

## Training

**Locally / interactively:**

```bash
python train.py
```

**On the SLURM cluster (4 nodes × 3 GPUs):**

```bash
sbatch run_train.sh
```

Training resumes automatically from the last checkpoint if one exists in `output_dir/checkpoints/`.

To continue a previous MLflow run, set `mlflow_previous_run_id` in `config.yml` to the existing run ID.



---
## Experiment Tracking (MLflow)

All training runs are tracked with MLflow:

- **Hyperparameters**: full `config.yml` is logged on every new run
- **Metrics per epoch**: `train_loss`, `val_loss`, `val_mAP`, `val_mAP@50`, `val_mAP@75`
- **Artifacts**: prediction visualizations (green = ground truth, red = predictions with
  confidence score) are saved and uploaded to the run on every validation epoch
- **Run resumption**: set `mlflow_previous_run_id` in `config.yml` to append metrics
  to an existing run when resuming from a checkpoint
- **Run lifecycle**: runs are explicitly closed as `FINISHED`, `FAILED`, or `KILLED`
  to avoid zombie runs after crashes or interruptions

To browse runs:
```bash
mlflow ui --backend-store-uri file:./mlruns
```

Training plots (loss curves, mAP curves, LR schedule) are generated by `plots/generate_training_plots.py`.

---

## Training Results

### Combined training curves

![Training curves combined](plots/training_curves_combined.png)

### Loss curves

![Loss curves](plots/loss_curves.png)

### mAP curves

![mAP curves](plots/map_curves.png)

### Learning rate schedule

![LR schedule](plots/lr_schedule.png)

### Loss vs mAP divergence

![Loss vs mAP divergence](plots/loss_vs_map_divergence.png)

### Example prediction (epoch 48)

![Example prediction epoch 48](plots/epoch048_batch0002.png)
