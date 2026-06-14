import logging

import numpy as np
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset

from datasets import load_dataset
from src.lensless_helpers import get_dataset_object, get_roi

logger = logging.getLogger(__name__)


class DigiCamDataset(Dataset):
    def __init__(self, split, hf_repo):
        self.hf_repo = hf_repo
        self.ds = load_dataset(hf_repo, split=split)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, item):
        lensless, lensed, mask_id = self.ds[item].values()
        mask = self.get_mask(mask_id)

        # TODO: add psf cached
        lensed, lensless, psf = get_dataset_object(lensed, lensless, mask)
        psf = psf.squeeze(0)
        lensed_roi = get_roi(lensed)
        res = {
            "lensed": lensed,
            "lensless": lensless,
            "psf": psf,
            "lensed_roi": lensed_roi,
        }
        for key in res.keys():
            res[key] = res[key].permute(2, 0, 1)

        return res

    def get_mask(self, mask_id):
        filename = "masks/mask_" + str(mask_id) + ".npy"
        mask = hf_hub_download(
            repo_id=self.hf_repo,
            repo_type="dataset",
            filename=filename,
            tqdm_class=None,
        )
        return np.load(mask)
