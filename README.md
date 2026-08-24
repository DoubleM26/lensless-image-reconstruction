# Physics-Informed Lensless Image Reconstruction

This project reconstructs RGB images from measurements taken by a
programmable-mask lensless camera. Without a lens, the sensor does not capture a
focused image. The mask spreads light across the sensor, and the original scene has
to be recovered using the mask's point spread function (PSF). The code combines
this camera model with learned optimization and image restoration networks.

The implementation is based on
[Learned Reconstructions for Practical Mask-Based Lensless Imaging](https://doi.org/10.1364/OE.27.028075)
and
[Towards Robust and Generalizable Lensless Imaging with Modular Learned Reconstruction](https://doi.org/10.1109/TCI.2025.3539448).

[Colab demo](https://colab.research.google.com/drive/1HwpR_fPashJoHeF0Bdgl0W9a-gB8_yhX?usp=sharing)
| [Pretrained models](https://huggingface.co/mishgun100/lensless-reconstruction-checkpoints)
| [Experiment report (Russian)](https://www.comet.com/doublem26/dl-project/reports/nhosDTtklxHgMQ9oNNDWz6Jhs)
| [Dataset](https://huggingface.co/datasets/bezzam/DigiCam-Mirflickr-MultiMask-10K)

## Problem

The image formation model can be written as `b = Hx + noise`. Here, `x` is the
unknown image, `H` is convolution with the mask-specific PSF, and `b` is the sensor
measurement. Recovering `x` from `b` is an ill-posed inverse problem. The learned
models keep this equation inside the reconstruction pipeline rather than replacing
it with a direct neural network.

## Methods

**ADMM-100** is the fixed baseline. It runs for 100 iterations, computes its updates
with FFTs, and uses total variation regularization to reduce artifacts.

**Unrolled ADMM-20** keeps the same algorithm but runs for 20 iterations and learns
four parameters for each iteration during training. It is a small intermediate
model between fixed ADMM and the larger neural models.

The three **LeADMM-5** models run five learned ADMM iterations and add a DRUNet
before ADMM, after ADMM, or in both places. Their parameter counts are similar, so
the results show how much each placement helps.

## Implementation

I implemented the reconstruction algorithms and DRUNet processors from the papers
without using the authors' reference code. The repository also contains PSF
generation from programmable masks, DigiCam preprocessing, model training, custom
dataset inference, checkpoint loading, and evaluation with four image metrics.

While testing ADMM, I found a scale mismatch between the simulated forward model
and the recorded measurements. Calibrating the PSF scale raised the baseline PSNR
from 7.2 to 12.0 dB.

For LeADMM, I first trained with `MSE + LPIPS`. For the final epochs, I lowered the
LPIPS weight and learning rate to focus more on PSNR. All runs and reconstructed
test samples were tracked with Comet ML.

## Results

Metrics are reported on the DigiCam-Mirflickr-MultiMask-10K test split.

| Method | PSNR (higher) | MSE (lower) | SSIM (higher) | LPIPS-VGG (lower) |
| --- | ---: | ---: | ---: | ---: |
| ADMM-100 | 12.029 | 0.0762 | 0.3508 | 0.7801 |
| Unrolled ADMM-20 | 11.866 | 0.0765 | 0.3304 | 0.7761 |
| **Pre4 + LeADMM5 + Post4** | **17.317** | **0.0231** | **0.4573** | **0.5440** |
| Pre8 + LeADMM5 | 13.180 | 0.0579 | 0.2584 | 0.7228 |
| LeADMM5 + Post8 | 16.032 | 0.0294 | 0.3839 | 0.5801 |

`Pre4 + LeADMM5 + Post4` reached 17.3 dB PSNR, compared with 12.0 dB for the fixed
ADMM baseline. Of the two single-processor models, the postprocessor version worked
better than the preprocessor version. Training curves, reconstructed samples, and
notes on the experiments are available in the
[report](https://www.comet.com/doublem26/dl-project/reports/nhosDTtklxHgMQ9oNNDWz6Jhs).

## Usage

```bash
git clone https://github.com/DoubleM26/lensless-image-reconstruction.git
cd lensless-image-reconstruction
pip install -r requirements.txt
python download_checkpoints.py
```

Run `Pre4 + LeADMM5 + Post4` on a custom dataset:

```bash
python inference.py \
  model=leadmm5_prepost \
  model.psf_scale=1 \
  datasets.custom.directory=/path/to/custom_dataset \
  inferencer.from_pretrained=checkpoints/leadmm5_prepost/model_best.pth \
  inferencer.save_path=reconstructions/leadmm5_prepost
```

The dataset must contain matching `lensless/*.png` measurements and `masks/*.npy`
files; an optional `lensed/` directory provides ground truth for evaluation.
Reconstructions are written to `data/saved/reconstructions/leadmm5_prepost/custom/`.
Training and the remaining model variants are configured through Hydra files in
`src/configs/`.

## Scope

This project was originally developed as part of a Deep Learning course.
