import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x2 = self.conv1(x)
        x2 = self.act(x2)
        x2 = self.conv2(x2)
        return x + x2


class ResidualBlocks(nn.Module):
    def __init__(self, channels, num_blocks):
        super().__init__()
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

    def forward(self, x):
        return self.blocks(x)


class DRUNet(nn.Module):
    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        channels=(32, 64, 128, 256),
    ):
        super().__init__()

        c1, c2, c3, c4 = channels

        self.head = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        self.res1 = ResidualBlocks(c1, 4)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2)

        self.res2 = ResidualBlocks(c2, 4)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2)

        self.res3 = ResidualBlocks(c3, 4)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=2, stride=2)

        self.mid = ResidualBlocks(c4, 4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.res4 = ResidualBlocks(c3, 4)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.res5 = ResidualBlocks(c2, 4)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.res6 = ResidualBlocks(c1, 4)

        self.tail = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.pre_padding(x, 8)

        x1 = self.res1(self.head(x))
        x2 = self.res2(self.down1(x1))
        x3 = self.res3(self.down2(x2))
        x4 = self.mid(self.down3(x3))

        y = self.res4(self.up3(x4) + x3)
        y = self.res5(self.up2(y) + x2)
        y = self.res6(self.up1(y) + x1)
        y = self.tail(y)
        y = y[..., :h, :w]

        return y

    @staticmethod
    def pre_padding(x, scale):
        h, w = x.shape[-2:]
        pad_h = (scale - h % scale) % scale
        pad_w = (scale - w % scale) % scale

        return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
