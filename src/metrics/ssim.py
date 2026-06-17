from torchmetrics.functional.image import structural_similarity_index_measure

from src.metrics import BaseMetric


class SSIMMetric(BaseMetric):
    def __init__(self, data_range=1.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.data_range = data_range

    def __call__(self, prediction, lensed_roi, **batch):
        prediction = prediction.clamp(0, 1)
        target = lensed_roi.clamp(0, 1)
        return structural_similarity_index_measure(
            prediction,
            target,
            data_range=self.data_range,
        )
