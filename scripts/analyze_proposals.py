#!/usr/bin/env python
"""Properties of the proposal distribution of a 5-scale Monte Carlo model on the test images.

    python scripts/analyze_proposals.py runs/mc_yolov8s_sp0

Writes to results/mtsd/<run>/:
  sample_budget.csv   mAP@0.5 for 2 to 128 samples (three random draws)
  scale_by_size.csv   for each sign: its size and the expected window side at its center
  calibration.npz     q(k | i, j) (q) and its training target, the normalized IoU of the positive windows (t), at the
                      cells of 128 samples (kind "sampled") and at the sign centers ("center"), where a window is
                      positive
  zoomed_features.csv for each sampled window at the zoomed levels: difference between the features computed from a
                      patch and from the complete level
"""

import argparse
import os

import numpy as np
import torch

from mclvs.anchors import WINDOW, assign, box_iou, box_side, decode, grid_centers
from mclvs.data import SignDataset, to_input
from mclvs.metrics import detection_map, write_csv
from mclvs.runs import load_model, read_run
from mclvs.selection import Proposals, draw_seed, make_generator


def center_cells(p, signs):
    """Cells nearest to the sign centers."""
    ys, xs = grid_centers(*p.x.shape[-2:], signs.device)
    cy, cx = (signs[:, 0] + signs[:, 2]) / 2, (signs[:, 1] + signs[:, 3]) / 2
    i = (cy[:, None] - ys).abs().argmin(1)
    return i * p.w + (cx[:, None] - xs).abs().argmin(1)


def scale_targets(p, signs):
    """The training target of q at every cell (h * w, S), and the cells with a positive window."""
    labels, _, iou = assign(p.anchors, signs, signs.new_zeros(0, 4))
    weights = (iou * (labels > 0)).view(p.n_scales, -1).T
    positive = (labels > 0).view(p.n_scales, -1).any(0)
    return weights / weights.sum(1, keepdim=True).clamp_min(1e-9), positive


def compare_features(model, p, windows):
    """Features and predictions from patches and from the complete zoomed levels."""
    H, W = p.x.shape[-2:]
    sparse, dense = p.features(windows), p.features(windows, dense=True)
    (logits_s, offsets_s), (logits_d, offsets_d) = model.predict(sparse), model.predict(dense)
    boxes = p.boxes(windows)
    iou = box_iou(decode(boxes, offsets_s), decode(boxes, offsets_d)).diagonal()
    border = torch.stack([boxes[:, 0], boxes[:, 1], H - boxes[:, 2], W - boxes[:, 3]]).min(0).values
    columns = {
        "scale": windows[:, 0],
        "distance_to_border": border,
        "relative_error": (sparse - dense).norm(dim=1) / dense.norm(dim=1),
        "class_changed": logits_s.argmax(1) != logits_d.argmax(1),
        "box_iou": iou,
    }
    return [dict(zip(columns, v)) for v in zip(*(c.tolist() for c in columns.values()))]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--out", default="results/mtsd")
    ap.add_argument("--step", type=int, default=1, help="use every step-th image (for tests)")
    args = ap.parse_args()
    run, info = args.run.rstrip("/"), read_run(args.run)
    dataset = SignDataset(info["split"], args.data)
    test, T = dataset.load("test", args.step), info["T"]
    model = load_model(run, len(dataset.classes))
    out = os.path.join(args.out, os.path.basename(run))
    os.makedirs(out, exist_ok=True)

    log_side = torch.log2(WINDOW * torch.tensor([2.0 ** (k / 2 - 1) for k in range(5)], device="cuda"))
    by_size, kinds, q, t, features = [], [], [], [], []
    for n, (image, signs) in enumerate(zip(test.images, test.gts)):
        p, signs = Proposals(model, to_input(image), T), signs.cuda()
        cells = p.draw_cells(128, make_generator(draw_seed(0, n)))
        windows = p.sample(128, make_generator(draw_seed(0, n)))
        zoomed = windows[windows[:, 0] < 2]
        if len(zoomed):
            features += compare_features(model, p, zoomed)
        if not len(signs):
            continue
        centers = center_cells(p, signs)
        expected = 2 ** (p.q(centers) * log_side).sum(1)
        by_size += [{"sign_size": a, "window_side": b} for a, b in zip(box_side(signs).tolist(), expected.tolist())]
        target, positive = scale_targets(p, signs)
        for kind, c in (("sampled", cells.unique()), ("center", centers)):
            c = c[positive[c]]
            kinds += [kind] * len(c)
            q.append(p.q(c).cpu().numpy())
            t.append(target[c].cpu().numpy())
    write_csv(os.path.join(out, "scale_by_size.csv"), by_size)
    write_csv(os.path.join(out, "zoomed_features.csv"), features)
    np.savez_compressed(os.path.join(out, "calibration.npz"), kind=kinds, q=np.concatenate(q), t=np.concatenate(t))

    budget = []
    for N in (2, 4, 8, 16, 32, 64, 128):
        scores = [detection_map(model, test, N=N, T=T, seed=200 + s) for s in range(3)]
        budget.append({"N": N, "mAP50": np.mean(scores), "sd": np.std(scores)})
        print(f"N = {N}: mAP@0.5 {np.mean(scores):.4f}", flush=True)
    write_csv(os.path.join(out, "sample_budget.csv"), budget)


if __name__ == "__main__":
    main()
