from math import log

import torch
from torch import nn
from torch.nn import functional as F


class ADMMBase(nn.Module):
    def __init__(
        self,
        iters,
        psf_scale,
        eps,
        roi_top,
        roi_left,
        roi_height,
        roi_width,
        clamp_output=True,
    ):
        super().__init__()
        self.iters = iters

        self.psf_scale = psf_scale
        self.eps = eps

        self.roi_top = roi_top
        self.roi_left = roi_left
        self.roi_height = roi_height
        self.roi_width = roi_width
        self.clamp_output = clamp_output

    def get_params(self, i):
        raise NotImplementedError

    def center_padding(self, x, h, w):
        _, _, H, W = x.shape
        pad_h = h - H
        pad_w = w - W

        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))

    def psi_grads(self, x):
        dx = torch.roll(x, -1, dims=-1) - x
        dy = torch.roll(x, -1, dims=-2) - x
        return dx, dy

    def psi_grads_T(self, dx, dy):
        div_x = torch.roll(dx, 1, dims=-1) - dx
        div_y = torch.roll(dy, 1, dims=-2) - dy
        return div_x + div_y

    def shrink(self, x, threshold):
        return torch.sign(x) * torch.relu(torch.abs(x) - threshold)

    def diff_fft(self, h, w, diff_coord, ref):
        kernel = ref.new_zeros(1, 1, h, w)
        kernel[..., 0, 0] = -1
        kernel[..., diff_coord[0], diff_coord[1]] = 1
        return torch.fft.fft2(kernel, s=(h, w), dim=(-2, -1))

    def center_crop(self, x, shape):
        old_h, old_w = shape
        h, w = x.shape[-2:]
        top = (h - old_h) // 2
        left = (w - old_w) // 2
        return x[..., top : top + old_h, left : left + old_w]

    def forward(self, lensless, psf, **batch):
        h_sz, w_sz = lensless.shape[-2:]
        new_h = 1 << (2 * h_sz).bit_length()
        new_w = 1 << (2 * w_sz).bit_length()

        b = self.center_padding(lensless, new_h, new_w)
        psf = self.center_padding(psf, new_h, new_w)
        mask = self.center_padding(torch.ones_like(lensless), new_h, new_w)

        H = self.psf_scale * torch.fft.fft2(torch.fft.ifftshift(psf, dim=(-2, -1)))

        Dx = self.diff_fft(new_h, new_w, diff_coord=(0, 1), ref=lensless)
        Dy = self.diff_fft(new_h, new_w, diff_coord=(1, 0), ref=lensless)

        x = lensless.new_zeros(b.shape)

        a1 = lensless.new_zeros(b.shape)
        a3 = lensless.new_zeros(b.shape)
        a2_x = lensless.new_zeros(b.shape)
        a2_y = lensless.new_zeros(b.shape)

        for i in range(self.iters):
            mu1, mu2, mu3, tau = self.get_params(i)

            dx, dy = self.psi_grads(x)

            u_x = self.shrink(dx + a2_x / mu2, tau / mu2)
            u_y = self.shrink(dy + a2_y / mu2, tau / mu2)

            Hx = torch.fft.ifft2(torch.fft.fft2(x) * H).real
            v = (a1 + mu1 * Hx + b) / (mask + mu1)

            w = torch.relu(a3 / mu3 + x)

            r = (
                mu3 * w
                - a3
                + self.psi_grads_T(mu2 * u_x - a2_x, mu2 * u_y - a2_y)
                + torch.fft.ifft2(torch.fft.fft2(mu1 * v - a1) * H.conj()).real
            )
            denom = (
                mu1 * H.abs() ** 2
                + mu2 * (Dx.abs() ** 2 + Dy.abs() ** 2)
                + mu3
                + self.eps
            )

            x = torch.fft.ifft2(torch.fft.fft2(r) / denom).real

            dx_new, dy_new = self.psi_grads(x)
            Hx_new = torch.fft.ifft2(torch.fft.fft2(x) * H).real

            a1 = a1 + mu1 * (Hx_new - v)
            a2_x = a2_x + mu2 * (dx_new - u_x)
            a2_y = a2_y + mu2 * (dy_new - u_y)
            a3 = a3 + mu3 * (x - w)

        reconstruction = self.center_crop(x, lensless.shape[-2:])
        if self.clamp_output:
            reconstruction = reconstruction.clamp(0, 1)
        prediction = reconstruction[
            ...,
            self.roi_top : self.roi_top + self.roi_height,
            self.roi_left : self.roi_left + self.roi_width,
        ]
        return {
            "prediction": prediction,
            "reconstruction": reconstruction,
        }


class ADMM(ADMMBase):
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
        clamp_output=True,
    ):
        super().__init__(
            iters=iters,
            psf_scale=psf_scale,
            eps=eps,
            roi_top=roi_top,
            roi_left=roi_left,
            roi_height=roi_height,
            roi_width=roi_width,
            clamp_output=clamp_output,
        )
        self.mu1 = mu1
        self.mu2 = mu2
        self.mu3 = mu3
        self.tau = tau

    def get_params(self, i):
        return self.mu1, self.mu2, self.mu3, self.tau


class UnrolledADMM(ADMMBase):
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
        clamp_output=True,
    ):
        super().__init__(
            iters=iters,
            psf_scale=psf_scale,
            eps=eps,
            roi_top=roi_top,
            roi_left=roi_left,
            roi_height=roi_height,
            roi_width=roi_width,
            clamp_output=clamp_output,
        )

        self.mu1 = nn.Parameter(torch.full((iters,), log(mu1)))
        self.mu2 = nn.Parameter(torch.full((iters,), log(mu2)))
        self.mu3 = nn.Parameter(torch.full((iters,), log(mu3)))
        self.tau = nn.Parameter(torch.full((iters,), log(tau)))

    def get_params(self, i):
        return (
            self.mu1[i].exp(),
            self.mu2[i].exp(),
            self.mu3[i].exp(),
            self.tau[i].exp(),
        )
