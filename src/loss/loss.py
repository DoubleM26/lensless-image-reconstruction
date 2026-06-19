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


class ScheduledMSELPIPSLoss(MSELPIPSLoss):
    def __init__(
        self,
        initial_lpips_weight=1.0,
        finetune_lpips_weight=0.1,
        switch_epoch=10,
        net_type="vgg",
    ):
        super().__init__(lpips_weight=initial_lpips_weight, net_type=net_type)
        self.initial_lpips_weight = initial_lpips_weight
        self.finetune_lpips_weight = finetune_lpips_weight
        self.switch_epoch = switch_epoch

    def set_epoch(self, epoch):
        if epoch >= self.switch_epoch:
            self.lpips_weight = self.finetune_lpips_weight
        else:
            self.lpips_weight = self.initial_lpips_weight
