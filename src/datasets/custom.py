from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from src.lensless_helpers.preprocessor import get_dataset_object, get_roi


class CustomDirDataset(Dataset):
    def __init__(self, directory):
        directory = Path(directory)

        self.lensless_dir = directory / "lensless"
        self.masks_dir = directory / "masks"
        self.lensed_dir = directory / "lensed"

        self.has_lensed = self.lensed_dir.exists()

        self.ids = sorted(path.stem for path in self.lensless_dir.glob("*.png"))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, item):
        image_id = self.ids[item]

        lensless_path = self.lensless_dir / f"{image_id}.png"
        mask_path = self.masks_dir / f"{image_id}.npy"
        lensed_path = self.lensed_dir / f"{image_id}.png"

        lensless = Image.open(lensless_path).convert("RGB")
        mask = np.load(mask_path)

        if self.has_lensed:
            lensed = Image.open(lensed_path).convert("RGB")
        else:
            lensed = Image.new("RGB", lensless.size)

        lensed, lensless, psf = get_dataset_object(lensed, lensless, mask)
        psf = psf.squeeze(0)
        res = {
            "lensless": lensless,
            "psf": psf,
        }

        if self.has_lensed:
            lensed_roi = get_roi(lensed)
            res["lensed"] = lensed
            res["lensed_roi"] = lensed_roi

        for key in res.keys():
            res[key] = res[key].permute(2, 0, 1)

        return res
