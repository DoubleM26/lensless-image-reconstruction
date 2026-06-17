import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from src.metrics import BaseMetric


class LPIPSMetric(BaseMetric):
    def __init__(self, device, net_type="vgg", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metric = LearnedPerceptualImagePatchSimilarity(
            net_type=net_type,
            normalize=True,
        ).to(device)
        self.metric.eval()

    @torch.no_grad()
    def __call__(self, prediction, lensed_roi, **batch):
        prediction = prediction.clamp(0, 1)
        target = lensed_roi.clamp(0, 1)
        return self.metric(prediction, target)
