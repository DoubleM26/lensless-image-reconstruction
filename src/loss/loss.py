import torch
import torch.nn.functional as F
from torch import nn


class Loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, prediction, lensed_roi, **batch):
        return {"loss": F.mse_loss(prediction, lensed_roi)}
