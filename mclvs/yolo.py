"""Ultralytics checkpoints behind the `detect` interface of the other models."""

import os

os.environ.setdefault("YOLO_OFFLINE", "1")

import torch
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression

from . import dc_yolov8  # noqa: F401  (its modules are needed to load DC-YOLOv8s checkpoints)


class YoloDetector:
    def __init__(self, path, device="cuda", half=False):
        net, ckpt = load_checkpoint(path)
        self.net = (net.half() if half else net.float()).to(device).eval()
        self.half = half
        epoch = int(ckpt.get("epoch", -1))  # counted from 0; -1 in the last checkpoint
        self.epoch = epoch + 1 if epoch >= 0 else int(ckpt.get("train_args", {}).get("epochs", 0))

    def eval(self):
        return self

    def parameters(self):
        return self.net.parameters()

    def predict(self, x):
        """Raw predictions, before non-maximum suppression."""
        p = self.net(x.half() if self.half else x)
        return p[0] if isinstance(p, (list, tuple)) else p

    @torch.no_grad()
    def detect(self, x, **_):
        out = []
        for d in non_max_suppression(self.predict(x).float(), conf_thres=0.01, iou_thres=0.5, max_det=100):
            boxes = d[:, [1, 0, 3, 2]]
            out.append({"boxes": boxes, "scores": d[:, 4], "classes": d[:, 5].long() + 1, "windows": boxes})
        return out
