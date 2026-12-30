"""Pretrained feature trunks: the first stages of DINOv3 ConvNeXt-L and layers 0-4 of YOLOv8s.

A trunk module has a submodule `trunk` with the pretrained layers, `pooled(x)`, which maps images in [0, 1] to a feature
map in 16-bit precision, `out_channels`, and `set_finetune`. Normalization statistics are never updated.
"""

import os
import sys

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

COCO_YOLOV8S = os.path.join("weights", "yolo", "yolov8s.pt")


def load_dinov3():
    """The full DINOv3 ConvNeXt-L, from $DINOV3_REPO (the code) and $DINOV3_WEIGHTS (the checkpoint)."""
    repo = os.path.abspath(os.environ.get("DINOV3_REPO", "dinov3"))
    weights = os.environ.get(
        "DINOV3_WEIGHTS", os.path.join("weights", "dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth")
    )
    for path, name in ((os.path.join(repo, "dinov3"), "DINOV3_REPO"), (weights, "DINOV3_WEIGHTS")):
        if not os.path.exists(path):
            raise FileNotFoundError(f"DINOv3 not found at {path}; set ${name}")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from dinov3.models.convnext import ConvNeXt, convnext_sizes

    net = ConvNeXt(**convnext_sizes["large"])
    net.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)
    return net


class _Trunk(nn.Module):
    finetune = False
    grad_checkpoint = True

    def set_finetune(self, on=True, grad_checkpoint=True):
        """Train the trunk too. With grad_checkpoint, activations are recomputed in the backward pass."""
        self.finetune, self.grad_checkpoint = bool(on), bool(grad_checkpoint)
        for p in self.trunk.parameters():
            p.requires_grad_(self.finetune)
        self.trunk.eval()
        return self

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()
        return self

    def normalize(self, x):
        return x

    def pooled(self, x):
        grad = self.finetune and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            z = self.normalize(x)
            if grad and self.grad_checkpoint:
                for m in self.trunk:
                    z = checkpoint(m, z, use_reentrant=False)
            else:
                z = self.trunk(z)
        return z.to(torch.bfloat16)


class DinoTrunk(_Trunk):
    """Stem and first blocks of DINOv3 ConvNeXt-L: stride 4 (192 channels) or stride 8 (384 channels)."""

    def __init__(self, stride=8):
        super().__init__()
        net = load_dinov3()
        if stride == 8:
            layers = [net.downsample_layers[0], *net.stages[0], net.downsample_layers[1], *net.stages[1][:2]]
        else:
            layers = [net.downsample_layers[0], *net.stages[0][:2]]
        self.trunk = nn.Sequential(*layers)
        self.out_channels = 384 if stride == 8 else 192
        self.register_buffer("mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)
        self.set_finetune(False)

    def normalize(self, x):
        return (x - self.mean) / self.std


class YoloTrunk(_Trunk):
    """First layers of YOLOv8s. Layers 0-4 have stride 8 and 128 channels, layers 0-2 stride 4 and 64 channels.

    The trunk sees whole images and small patches, so its batch normalization keeps the COCO statistics even when
    the weights are trained.
    """

    def __init__(self, weights=COCO_YOLOV8S, frozen=True, n_layers=5):
        super().__init__()
        os.environ.setdefault("YOLO_OFFLINE", "1")
        from ultralytics.nn.tasks import load_checkpoint

        net, _ = load_checkpoint(weights)
        layers = list(net.float().model)[:n_layers]
        assert all(getattr(m, "f", -1) == -1 for m in layers), "the trunk layers must form a chain"
        self.trunk = nn.Sequential(*layers)
        self.out_channels = layers[-1].cv2.conv.out_channels
        self.set_finetune(not frozen)


TRUNKS = ("yolov8s", "yolov8s_frozen", "dinov3", "dinov3_stride4")


def build_trunk(name, weights=None):
    """Returns the trunk and its stride. weights: the COCO checkpoint of a YOLOv8s trunk."""
    assert name in TRUNKS, name
    if name.startswith("yolov8s"):
        return YoloTrunk(weights or COCO_YOLOV8S, frozen=name.endswith("_frozen")), 8
    stride = 4 if name == "dinov3_stride4" else 8
    return DinoTrunk(stride), stride
