# Lensless Reconstruction

This repository is a course project for lensless image reconstruction. Here are implemented and trained 5 computational imaging reconstruction methods for DigiCam dataset:

- `ADMM-100`: fixed ADMM baseline
- `Unrolled ADMM-20`: trainable ADMM parameters
- `Pre4 + LeADMM5 + Post4`: 8M LeADMM with preprocessor and postprocessor
- `Pre8 + LeADMM5`: 8M LeADMM with preprocessor only
- `LeADMM5 + Post8`: 8M LeADMM with postprocessor only

[Demo notebook](https://colab.research.google.com/drive/1HwpR_fPashJoHeF0Bdgl0W9a-gB8_yhX?usp=sharing)

[HuggingFace checkpoint repo](https://huggingface.co/mishgun100/lensless-reconstruction-checkpoints)

The demo notebook downloads checkpoints from Hugging Face, runs inference on a provided dataset, visualizes reconstructions, and calculates metrics.

## Installation

```bash
git clone https://github.com/DoubleM26/lensless-image-reconstruction.git
cd lensless-image-reconstruction
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Checkpoints

Download checkpoints from Hugging Face:

```bash
python download_checkpoints.py
```

Expected paths after download:

```text
checkpoints/unrolled_admm20/model_best.pth
checkpoints/leadmm5_prepost/model_best.pth
checkpoints/leadmm5_pre/model_best.pth
checkpoints/leadmm5_post/model_best.pth
```

## Training

Fixed ADMM evaluation:

```bash
python train.py -cn=admm100
```

Trainable models:

```bash
python train.py -cn=train_unrolled_admm20
python train.py -cn=train_leadmm5_prepost_staged
python train.py -cn=train_leadmm5_pre_staged
python train.py -cn=train_leadmm5_post_staged
```

## Inference

Inference supports custom datasets with this structure:

```bash
NameOfTheDirectoryWithData
├── lensless
│   ├── ImageID1.png
│   ├── ImageID2.png
│   .
│   .
│   .
│   └── ImageIDn.png
├── masks
│   ├── ImageID1.npy
│   ├── ImageID2.npy
│   .
│   .
│   .
│   └── ImageIDn.npy
└── lensed # ground truth original image, may not exist
    ├── ImageID1.png
    ├── ImageID2.png
    .
    .
    .
    └── ImageIDn.png
```

Set the params in `src/configs/inference.yaml` or run these commands:

ADMM-100:

```bash
python inference.py \
  model=admm \
  datasets.custom.directory=/path/to/custom_dataset \
  inferencer.save_path=reconstructions/admm100
```

Unrolled ADMM-20:

```bash
python inference.py \
  model=train_unrolled_admm20 \
  datasets.custom.directory=/path/to/custom_dataset \
  inferencer.from_pretrained=checkpoints/unrolled_admm20/model_best.pth \
  inferencer.save_path=reconstructions/unrolled_admm20
```

Pre4 + LeADMM5 + Post4:

```bash
python inference.py \
  model=leadmm5_prepost \
  model.psf_scale=1 \
  datasets.custom.directory=/path/to/custom_dataset \
  inferencer.from_pretrained=checkpoints/leadmm5_prepost/model_best.pth \
  inferencer.save_path=reconstructions/leadmm5_prepost
```

Pre8 + LeADMM5:

```bash
python inference.py \
  model=leadmm5_pre \
  model.psf_scale=1 \
  datasets.custom.directory=/path/to/custom_dataset \
  inferencer.from_pretrained=checkpoints/leadmm5_pre/model_best.pth \
  inferencer.save_path=reconstructions/leadmm5_pre
```

LeADMM5 + Post8:

```bash
python inference.py \
  model=leadmm5_post \
  model.psf_scale=1 \
  datasets.custom.directory=/path/to/custom_dataset \
  inferencer.from_pretrained=checkpoints/leadmm5_post/model_best.pth \
  inferencer.save_path=reconstructions/leadmm5_post
```

## Metrics

When ground-truth `lensed` images are available:

```bash
python calculate_metrics.py \
  pred_dir=data/saved/reconstructions/leadmm5_prepost/custom \
  target_dir=/path/to/custom_dataset/lensed
```

The script prints PSNR, MSE, SSIM, and LPIPS-VGG.

## Results

Metrics are reported on the DigiCam-Mirflickr-MultiMask-10K test split.

| Method | PSNR  | MSE | SSIM  | LPIPS-VGG |
|---|---:|---:|---:|---:|
| ADMM-100 | 12.029 | 0.0762 | 0.3508 |  0.7801 |
| Unrolled ADMM-20 | 11.866 | 0.0765 | 0.3304 | 0.7761 |
| Pre4 + LeADMM5 + Post4 |  17.317 | 0.0231 | 0.4573 | 0.5440 |
| Pre8 + LeADMM5 | 13.180 | 0.0579 | 0.25835 | 0.7228 |
| LeADMM5 + Post8 | 16.032 | 0.0294 | 0.3839 | 0.5801 |
