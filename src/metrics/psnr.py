from torchmetrics.image import PeakSignalNoiseRatio

from src.metrics import BaseMetric


class PSNRMetric(BaseMetric):
    def __init__(self, data_range, device, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metric = PeakSignalNoiseRatio(data_range, dim=(1, 2, 3)).to(device)

    def __call__(self, prediction, lensed_roi, **batch):
        prediction = prediction.clamp(0, 1)
        target = lensed_roi.clamp(0, 1)

        return self.metric(prediction, target).mean()
