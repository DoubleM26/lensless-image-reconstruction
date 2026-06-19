from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from PIL import Image

from src.utils.io_utils import ROOT_PATH


def get_image(path, size=None):
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    array = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


@hydra.main(
    version_base=None, config_path="src/configs", config_name="calculate_metrics"
)
def main(config):
    device = config.device
    if config.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config.device = device

    pred_dir = ROOT_PATH / config.pred_dir
    target_dir = ROOT_PATH / config.target_dir
    pred_paths = sorted(pred_dir.glob("*.png"))

    metrics = instantiate(config.metrics)
    sums = {metric.name: 0 for metric in metrics}

    with torch.no_grad():
        for pred_path in pred_paths:
            target_path = target_dir / pred_path.name

            prediction = get_image(pred_path).unsqueeze(0).to(device)
            target_size = (prediction.shape[-1], prediction.shape[-2])
            lensed_roi = get_image(target_path, target_size).unsqueeze(0).to(device)

            batch = {"prediction": prediction, "lensed_roi": lensed_roi}
            for metric in metrics:
                sums[metric.name] += metric(**batch).item()

    print("Total images: ", len(pred_paths))
    for key, value in sums.items():
        print(key, ":", f"{value / len(pred_paths):.6f}")


if __name__ == "__main__":
    main()
