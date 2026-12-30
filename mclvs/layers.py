"""Layers shared by the detectors and the image-label models."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def keras_init(module):
    """Glorot-uniform weights and zero biases for every convolution and linear layer."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return module


class L2Normalize(nn.Module):
    def forward(self, x):
        return F.normalize(x, p=2, dim=-1)


class ImageLinearTransform(nn.Module):
    """Random contrast and brightness a * I + b on a fraction p of the images (training only)."""

    def __init__(self, a=(0.8, 1.2), b=(-0.1, 0.1), p=0.8):
        super().__init__()
        self._a, self._b, self._p = a, b, p

    def forward(self, x):
        if not self.training:
            return x
        s = (x.shape[0], 1, 1, 1)
        a = torch.empty(s, device=x.device).uniform_(self._a[0], self._a[1])
        b = torch.empty(s, device=x.device).uniform_(self._b[0], self._b[1])
        m = (torch.rand(s, device=x.device) < self._p).to(x.dtype)
        return (m * a + 1 - m) * x + m * b


class WindowHead(nn.Module):
    """The window head, evaluated at every window offset of a feature map at once.

    For one 64 px window (16x16 features at stride 4, 8x8 at stride 8) the head is two 3x3 convolutions that reduce
    the window to 4x4, a linear layer, and GELU after each. Here the strides are replaced by dilations and the linear
    layer by a 4x4 convolution, so output position a covers the feature pixels a .. a + win - 1. At the window border
    the head reads the neighboring features instead of zero padding.
    """

    def __init__(self, dim, out_dim, stride):
        super().__init__()
        self.c1 = nn.Conv2d(dim, 64, 3, padding=1)
        self.c2 = nn.Conv2d(64, 64, 3, padding=2, dilation=2)
        self.c3 = nn.Conv2d(64, out_dim, 4, dilation=16 // stride)
        keras_init(self)
        bound = math.sqrt(6 / (64 * 16 + out_dim))  # Glorot initialization of the linear layer
        nn.init.uniform_(self.c3.weight, -bound, bound)

    def forward(self, z):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
            h = F.gelu(self.c1(z))
            h = F.gelu(self.c2(h))
            h = F.gelu(self.c3(h))
        return h.float()


def sample_map(m, ys, xs):
    """Bilinear read of a map (B, C, h, w) at continuous map coordinates ys, xs (B, ...); returns (B, ..., C).

    Pixel u spans [u, u + 1); outside the map the border value is used.
    """
    B, C, h, w = m.shape
    gy = (2 * ys / h - 1).reshape(B, -1, 1)
    gx = (2 * xs / w - 1).reshape(B, -1, 1)
    grid = torch.stack([gx, gy], -1).float()
    out = F.grid_sample(m.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[..., 0].permute(0, 2, 1).reshape(B, *ys.shape[1:], C)


def extract_patches(x, centers, sizes, out):
    """Bilinear crops of x (B, C, H, W) resized to out x out; pixels outside the image are zero.

    centers and sizes are (B, N, 2), in rows and columns. Returns (B, N, C, out, out).
    """
    B, C, H, W = x.shape
    N = centers.shape[1]
    t = (torch.arange(out, device=x.device, dtype=torch.float32) + 0.5) / out - 0.5
    ys = centers[..., 0, None] + sizes[..., 0, None] * t
    xs = centers[..., 1, None] + sizes[..., 1, None] * t
    gy = (2 * ys / H - 1)[:, :, :, None].expand(B, N, out, out)
    gx = (2 * xs / W - 1)[:, :, None, :].expand(B, N, out, out)
    grid = torch.stack([gx, gy], -1).reshape(B, N * out, out, 2)
    p = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return p.reshape(B, C, N, out, out).permute(0, 2, 1, 3, 4)
