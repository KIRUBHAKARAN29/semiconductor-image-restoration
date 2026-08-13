# Semiconductor Inspection Image Restoration

A lightweight PyTorch baseline for restoring grayscale semiconductor inspection images affected by speckle noise, Gaussian noise, and 1×/2×/4× resolution reduction. It trains from paired degraded/ground-truth images and supports arbitrary image dimensions, nested folders, and filenames.

> This repository intentionally contains **no KLA data, trained checkpoints, or claimed restoration results**. Add the dataset locally, train a model, then evaluate it.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Use a CUDA-compatible PyTorch build if training on an NVIDIA GPU; see [pytorch.org](https://pytorch.org/get-started/locally/) for the matching install command.

## Dataset layout

Place paired images under separate roots. Pairs are matched first by their relative path, then by unique filename stem, so `lot_01/die_4.png` may pair with `lot_01/die_4.tif`. Supported formats are PNG, TIFF, BMP, JPG/JPEG.

```
data/
  train/
    degraded/lot_01/die_0001.png
    ground_truth/lot_01/die_0001.png
  val/
    degraded/...
    ground_truth/...
  test/
    degraded/...
    ground_truth/          # optional; required only for metrics
```

The degraded image can be 1×, 1/2×, or 1/4× the target dimensions. A training pair’s effective scale is inferred from its two image sizes. Filenames such as `*_speckle_*`, `*_gaussian_*`, `*_x2_*`, and `*_x4_*` are recorded as metadata for reporting, but are not required.

## Train

Edit `configs/default.yaml` or override any setting on the command line:

```bash
python train.py --config configs/default.yaml \
  --train-degraded data/train/degraded --train-target data/train/ground_truth \
  --val-degraded data/val/degraded --val-target data/val/ground_truth \
  --output-dir runs/exp01
```

Training is deterministic to the practical extent supported by your PyTorch/CUDA version. Checkpoints are saved as `runs/exp01/checkpoints/best.pt` and `last.pt`; they include model settings, epoch, optimizer state, and configuration. Resume with `--resume runs/exp01/checkpoints/last.pt`.

## Restore / evaluate

The evaluator only requires an input directory and output directory (plus a trained checkpoint). It preserves each input image's relative path under the output directory.

```bash
# Restore 2× low-resolution images. Metrics are skipped when no target directory is supplied.
python evaluate.py --checkpoint runs/exp01/checkpoints/best.pt \
  --test-dir data/test/degraded --output-dir restored_test_outputs/x2 --scale 2

# Restore 4× images and calculate PSNR/SSIM against held-out ground truth.
python evaluate.py --checkpoint runs/exp01/checkpoints/best.pt \
  --test-dir data/test/degraded --ground-truth-dir data/test/ground_truth \
  --output-dir restored_test_outputs/x4 --scale 4
```

For 1× denoising use `--scale 1`. If targets are supplied, output size is taken from each target automatically, so a mixed-scale test set can be evaluated with `--scale 1`.

## Outputs

```
restored_test_outputs/
  x2/
    lot_01/die_0001.png
    metrics.json            # when ground truth is supplied
```

Images are written as lossless PNGs. `metrics.json` contains per-image and mean PSNR/SSIM when targets are available.

## Method

`models.py` implements a residual U-Net. The degraded image is first interpolated to the requested target size, then the network predicts a detail residual. This makes one model usable for denoising and 2×/4× super-resolution on variable-size, one-channel inputs. Inputs and targets share a robust percentile-derived normalization range during paired training; degraded samples are not clipped before the network, so out-of-range noise is retained as a learnable signal. The loss is Charbonnier pixel loss + SSIM structural loss + Sobel edge loss.

## What still depends on the real dataset

You must supply the paired KLA (or equivalent authorized) images and choose a validation/test split. Running training will create learned weights; running evaluation will create actual restored outputs and meaningful PSNR/SSIM. The appropriate scale, patch size, normalization percentiles, and model capacity should be tuned against those images and your inspection acceptance criteria.
