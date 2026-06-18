import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


class Loss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, prediction, lensed_roi, **batch):
        return {"loss": F.mse_loss(prediction, lensed_roi)}


class MSELPIPSLoss(nn.Module):
    def __init__(self, lpips_weight=1.0, net_type="vgg"):
        super().__init__()
        self.lpips_weight = lpips_weight
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type=net_type,
            normalize=True,
        )

    def forward(self, prediction, lensed_roi, **batch):
        prediction = prediction.clamp(0, 1)
        target = lensed_roi.clamp(0, 1)
        mse_loss = F.mse_loss(prediction, target)
        lpips_loss = self.lpips(prediction, target)
        loss = mse_loss + self.lpips_weight * lpips_loss
        return {
            "loss": loss,
            "mse_loss": mse_loss,
            "lpips_loss": lpips_loss,
        }
