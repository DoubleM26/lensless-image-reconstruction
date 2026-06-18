import torch
from torch import nn

from src.model.admm import UnrolledADMM
from src.model.drunet import DRUNet


class LeADMM(nn.Module):
    def __init__(
        self,
        iters,
        mu1,
        mu2,
        mu3,
        tau,
        psf_scale,
        eps,
        roi_top,
        roi_left,
        roi_height,
        roi_width,
        use_preprocessor=False,
        use_postprocessor=False,
        pre_channels=None,
        post_channels=None,
        normalize_output=True,
    ):
        super().__init__()
        self.normalize_output = normalize_output
        self.eps = eps

        if use_preprocessor:
            self.pre = DRUNet(channels=pre_channels)
        else:
            self.pre = None

        if use_postprocessor:
            self.post = DRUNet(channels=post_channels)
        else:
            self.post = None

        self.admm = UnrolledADMM(
            iters=iters,
            mu1=mu1,
            mu2=mu2,
            mu3=mu3,
            tau=tau,
            psf_scale=psf_scale,
            eps=eps,
            roi_top=roi_top,
            roi_left=roi_left,
            roi_height=roi_height,
            roi_width=roi_width,
            clamp_output=False,
        )

    def forward(self, lensless, psf, **batch):
        if self.pre is not None:
            lensless = lensless + self.pre(lensless)

        outputs = self.admm(lensless=lensless, psf=psf, **batch)
        prediction = outputs["prediction"]
        admm_prediction = prediction

        if self.post is not None:
            prediction = prediction + self.post(prediction)

        if self.normalize_output:
            prediction = self._normalize_output(prediction)

        outputs["prediction"] = prediction
        outputs["admm_prediction"] = admm_prediction
        return outputs

    def _normalize_output(self, prediction):
        prediction = torch.clamp(prediction, min=0)
        scale = prediction.amax(dim=(-1, -2, -3), keepdim=True)
        return prediction / scale.clamp_min(self.eps)
