#!/usr/bin/env python
"""Classify and refine sign windows with small heads on frozen features of increasing depth.

    python scripts/probe_backbone.py --trunk dinov3 --detector runs/mc_dinov3_sp0 --out results/probes/dinov3_sp0.csv

The windows are drawn once and are the same for all heads: per image up to 16 positive windows, up to 12 background
windows among 32 Monte Carlo samples of the detector, and 8 random background windows. Two kinds of heads are trained
for 30 epochs: a window head, which sees the feature map of the window, and a "point" head (two layers of 512 units),
which sees only the feature at its center. The values are measured on the windows of the held-out images.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mclvs.anchors import LEVELS, assign, box_iou, decode, encode, make_anchors
from mclvs.data import SignDataset, load_rgb, to_input
from mclvs.detector import PAD
from mclvs.layers import keras_init, sample_map
from mclvs.metrics import write_csv
from mclvs.runs import load_model, read_run
from mclvs.trunks import DinoTrunk, YoloTrunk, load_dinov3

N_POSITIVE, N_SAMPLED, N_RANDOM = 16, 12, 8
N_BACKGROUND_IMAGES = 400


class DinoFeatures(nn.Module):
    """DINOv3 ConvNeXt-L up to stage 3, block 9. depths: name -> (last layer, stride, does it get a window head)."""

    depths = {
        "stage 1, block 2": (2, 4, True),
        "stage 2, block 2": (6, 8, True),
        "stage 2, block 3": (7, 8, True),
        "stage 3, block 3": (11, 16, True),
        "stage 3, block 9": (17, 16, False),
    }

    def __init__(self):
        super().__init__()
        net = load_dinov3()
        layers = [net.downsample_layers[0], *net.stages[0], net.downsample_layers[1], *net.stages[1]]
        self.layers = nn.ModuleList([*layers, net.downsample_layers[2], *net.stages[2][:9]])
        self.normalize = DinoTrunk(4).cuda().normalize


class YoloFeatures(nn.Module):
    """YOLOv8s up to layer 6."""

    depths = {"layers 0-2": (2, 4, True), "layers 0-4": (4, 8, True), "layers 0-6": (6, 16, True)}

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(YoloTrunk(n_layers=7).trunk)
        self.normalize = nn.Identity()


def feature_map(trunk, x, last):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = trunk.normalize(x)
        for layer in trunk.layers[: last + 1]:
            z = layer(z)
    return z


def choose_windows(items, dataset, detector, anchors):
    """For each image: window indices, labels, regression targets and matched boxes."""
    H, W = dataset.frame
    out = []
    for it in items:
        target = dataset.targets["train"][it["key"]]
        signs = torch.tensor(target["gt"], device="cuda", dtype=torch.float32).reshape(-1, 5)
        ignore = torch.tensor(target["ignore"], device="cuda", dtype=torch.float32).reshape(-1, 4)
        labels, match, _ = assign(anchors, signs, ignore)
        objectness, log_q, _ = detector.proposals(to_input(load_rgb(dataset.path("train", it["key"]))))
        k, i, j = detector.draw(objectness, log_q, 32)[0].unbind(1)
        sampled = (k * (H // 8) + i) * (W // 8) + j

        def pick(index, n):
            return index[torch.randperm(len(index), device="cuda")[:n]]

        background = (labels == 0).nonzero().flatten()
        chosen = [
            pick((labels > 0).nonzero().flatten(), N_POSITIVE),
            pick(sampled[labels[sampled] == 0].unique(), N_SAMPLED),
        ]
        chosen.append(background[torch.randint(0, len(background), (N_RANDOM,), device="cuda")])
        index = torch.unique(torch.cat(chosen))
        label, positive = labels[index], labels[index] > 0
        boxes, offsets = torch.zeros(len(index), 4, device="cuda"), torch.zeros(len(index), 4, device="cuda")
        boxes[positive] = signs[match[index][positive], :4]
        offsets[positive] = encode(anchors[index[positive]], boxes[positive])
        out.append({"index": index, "label": label, "boxes": boxes, "offsets": offsets})
    return out


def extract(items, windows, dataset, trunk, last, stride, side):
    """Features (M, C, side, side) of the chosen windows, on the CPU; side = 1 reads the window center."""
    H, W = dataset.frame
    n_cells = (H // 8) * (W // 8)
    offset = torch.arange(side, device="cuda") - (side - 1) / 2
    out = []
    for it, w in zip(items, windows):
        x = to_input(load_rgb(dataset.path("train", it["key"])))
        level, cell = w["index"] // n_cells, w["index"] % n_cells
        cy, cx = (cell // (W // 8)) * 8 + 4.0, (cell % (W // 8)) * 8 + 4.0
        features = None
        for k in level.unique().tolist():
            f, sel = LEVELS[k], level == k
            h, v = round(H * f), round(W * f)
            xk = x
            if f != 1:
                xk = F.interpolate(x, size=(h, v), mode="bilinear", align_corners=False, antialias=f < 1)
            m = feature_map(trunk, F.pad(xk, (PAD,) * 4), last)
            ys = ((cy[sel] * h / H + PAD) / stride)[:, None, None] + offset[:, None]
            xs = ((cx[sel] * v / W + PAD) / stride)[:, None, None] + offset
            ys, xs = torch.broadcast_tensors(ys, xs)
            values = sample_map(m, ys[None], xs[None])[0].permute(0, 3, 1, 2).to(torch.bfloat16)
            if features is None:
                features = values.new_zeros(len(sel), *values.shape[1:])
            features[sel] = values
        out.append(features.cpu())
    return torch.cat(out)


class Head(nn.Module):
    """Window head of the detectors (side > 1) or a head on a single feature vector."""

    def __init__(self, dim, side, n_classes):
        super().__init__()
        self.window = side > 1
        if self.window:  # reduces the window to 4x4
            strides = {16: (2, 2), 8: (2, 1), 4: (1, 1)}[side]
            body = [nn.Conv2d(dim, 64, 3, stride=strides[0], padding=1), nn.GELU()]
            body += [nn.Conv2d(64, 64, 3, stride=strides[1], padding=1), nn.GELU()]
            self.body = keras_init(nn.Sequential(*body, nn.Flatten(), nn.Linear(1024, 128), nn.GELU()))
            width = 128
        else:
            width = 512
            layers = [
                nn.Flatten(),
                nn.LayerNorm(dim),
                nn.Linear(dim, width),
                nn.GELU(),
                nn.Linear(width, width),
                nn.GELU(),
            ]
            self.body = nn.Sequential(*layers)
        self.classifier, self.regressor = nn.Linear(width, n_classes), nn.Linear(width, 4)

    def forward(self, z):
        f = self.body(z.float())
        return self.classifier(F.normalize(f, dim=1) if self.window else f), self.regressor(f)


def train_head(head, features, windows, epochs=30, batch_size=256):
    optimizer = torch.optim.Adam(head.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    used = (windows["label"] >= 0).nonzero().flatten()
    for _ in range(epochs):
        for i in used[torch.randperm(len(used), device="cuda")].split(batch_size):
            logits, offsets = head(features[i.cpu()].cuda())
            label = windows["label"][i]
            loss = F.cross_entropy(logits, label)
            sign = label > 0
            if sign.any():
                loss = loss + F.smooth_l1_loss(offsets[sign], windows["offsets"][i][sign], beta=1 / 9)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
    return head


@torch.no_grad()
def test_head(head, features, windows, anchors):
    predictions = [head(f.cuda()) for f in features.split(1024)]
    logits, offsets = (torch.cat(p) for p in zip(*predictions))
    used = windows["label"] >= 0
    label, logits, offsets = windows["label"][used], logits[used], offsets[used]
    sign, predicted = label > 0, logits.argmax(1)
    order = torch.softmax(logits, 1)[:, 0].argsort()  # the most sign-like windows first
    hits = sign[order].float()
    precision = hits.cumsum(0) / torch.arange(1, len(hits) + 1, device=hits.device)
    boxes = decode(anchors[windows["index"][used][sign]], offsets[sign])
    return {
        "heldout_sign_windows": int(sign.sum()),
        "class_error": float((predicted[sign] != label[sign]).float().mean()),
        "AP_sign_vs_background": float((precision * hits).sum() / hits.sum()),
        "false_positive_rate": float((predicted[~sign] > 0).float().mean()),
        "mean_IoU": float(box_iou(boxes, windows["boxes"][used][sign]).diagonal().mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trunk", choices=("dinov3", "yolov8s"), required=True)
    ap.add_argument("--detector", required=True, help="run of a 5-scale Monte Carlo model; it also sets the partition")
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--out", required=True, help="csv file")
    ap.add_argument("--limit", type=int, help="number of images (for tests)")
    args = ap.parse_args()
    torch.manual_seed(0)
    dataset = SignDataset(read_run(args.detector)["split"], args.data)
    detector = load_model(args.detector, len(dataset.classes))
    signal = [it for it in dataset.items["train"] if it["label"]]
    background = [it for it in dataset.items["train"] if not it["label"]]
    chosen = np.random.RandomState(0).choice(len(background), N_BACKGROUND_IMAGES, replace=False)
    items = {"train": signal + [background[i] for i in chosen], "heldout": dataset.items["heldout"]}
    items = {part: v[: args.limit] for part, v in items.items()}
    anchors = make_anchors(*dataset.frame, "cuda")
    with torch.no_grad():
        windows = {part: choose_windows(v, dataset, detector, anchors) for part, v in items.items()}
    merged = {part: {k: torch.cat([w[k] for w in v]) for k in v[0]} for part, v in windows.items()}
    trunk = (DinoFeatures if args.trunk == "dinov3" else YoloFeatures)().cuda().eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rows = []
    for depth, (last, stride, has_window_head) in trunk.depths.items():
        for side in ([64 // stride] if has_window_head else []) + (
            [1] if args.trunk == "dinov3" and stride > 4 else []
        ):
            with torch.no_grad():
                features = {p: extract(items[p], windows[p], dataset, trunk, last, stride, side) for p in items}
            torch.manual_seed(0)
            head = Head(features["train"].shape[1], side, len(dataset.classes)).cuda()
            train_head(head, features["train"], merged["train"])
            row = {"trunk": args.trunk, "features": depth, "head": f"window {side}x{side}" if side > 1 else "point"}
            row |= {"head_parameters": sum(p.numel() for p in head.parameters())}
            rows.append(row | test_head(head, features["heldout"], merged["heldout"], anchors))
            print(rows[-1], flush=True)
            write_csv(args.out, rows)


if __name__ == "__main__":
    main()
