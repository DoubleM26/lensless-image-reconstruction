import torch.nn.functional as F
from torch import nn


class SimpleModel(nn.Module):
    def __init__(self, out_sz):
        super().__init__()
        self.out_sz = tuple(out_sz)
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 3, 3, padding=1)
        )

    def forward(self, lensless, **batch):
        x = F.interpolate(lensless, self.out_sz)
        return {"prediction": self.net(x)}
