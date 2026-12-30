"""Faster R-CNN with a ResNet-101-FPN backbone (torchvision), with the interface of the other models."""

import torch
import torch.nn as nn
from torchvision.models import ResNet101_Weights
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

from .layers import ImageLinearTransform

ANCHOR_SIZES = ((16,), (32,), (64,), (128,), (256,))  # one per pyramid level


class FasterRCNNDetector(nn.Module):
    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet_fpn_backbone(backbone_name="resnet101", weights=weights, trainable_layers=3)
        anchors = AnchorGenerator(sizes=ANCHOR_SIZES, aspect_ratios=((0.5, 1.0, 2.0),) * len(ANCHOR_SIZES))
        self.det = FasterRCNN(
            backbone,
            num_classes=n_classes,
            rpn_anchor_generator=anchors,
            min_size=960,
            max_size=1280,
            box_score_thresh=0.01,
            box_detections_per_img=100,
        )
        self.jitter = ImageLinearTransform()

    def forward(self, x, targets):
        """Training losses. torchvision has no ignore label, so ignore regions are filled with the image mean."""
        images, boxes = [], []
        for image, (gt, ignore) in zip(self.jitter(x), targets):
            image = image.clone()
            mean = image.mean(dim=(1, 2))[:, None, None]
            for y0, x0, y1, x1 in ignore.round().long().clamp_min(0).tolist():
                image[:, y0:y1, x0:x1] = mean
            images.append(image)
            boxes.append({"boxes": gt[:, [1, 0, 3, 2]], "labels": gt[:, 4].long()})
        return self.det(images, boxes)

    @torch.no_grad()
    def detect(self, x, **_):
        out = []
        for d in self.det(list(x)):
            boxes = d["boxes"][:, [1, 0, 3, 2]]
            out.append({"boxes": boxes, "scores": d["scores"], "classes": d["labels"], "windows": boxes})
        return out
