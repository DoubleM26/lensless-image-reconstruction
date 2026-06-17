import torch.nn.functional as F

from src.metrics import BaseMetric


class MSEMetric(BaseMetric):
    def __call__(self, prediction, lensed_roi, **batch):
        prediction = prediction.clamp(0, 1)
        target = lensed_roi.clamp(0, 1)
        return F.mse_loss(prediction, target)
