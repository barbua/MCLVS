#!/usr/bin/env python
"""Paired image bootstrap of the differences in mAP@0.5 between models on the MTSD test set.

    python scripts/bootstrap.py --out out/bootstrap

Every resample draws the 646 test images with replacement, the same draw for all models and partitions. The statistic is
the difference averaged over the five partitions; mc@128 is the mean over its five saved random draws. Needs the
detections (results/mtsd/*/dets_*.pt).
"""

import argparse
import os

import numpy as np

from mclvs.data import SignDataset
from mclvs.metrics import ap_per_class, match_records, mean, write_csv
from mclvs.results import interval, load_detections, resamples

MODELS = {
    "MC-YOLOv8s, top-512": ("mc_yolov8s", "top@512", 1),
    "MC-YOLOv8s, N=128": ("mc_yolov8s", "mc@128", 5),
    "MC-YOLOv8s frozen, N=128": ("mc_yolov8s_frozen", "mc@128", 5),
    "MC-DINOv3, N=128": ("mc_dinov3", "mc@128", 5),
    "Dense 5-scale": ("dense_yolov8s", "all", 1),
    "Hybrid, N=128": ("hybrid_yolov8s", "mc@128", 5),
    "Hybrid, top-512": ("hybrid_yolov8s", "top@512", 1),
    "Hybrid, all windows": ("hybrid_yolov8s", "all", 1),
    "YOLOv8n": ("yolov8n", "all", 1),
    "YOLOv8s": ("yolov8s", "all", 1),
    "YOLOv8s, layers 0-4 frozen": ("yolov8s_freeze5", "all", 1),
    "YOLOv8s, layers 0-9 frozen": ("yolov8s_freeze10", "all", 1),
    "DC-YOLOv8s": ("dc_yolov8s", "all", 1),
    "Faster R-CNN R101-FPN": ("faster_rcnn", "all", 1),
}
TOP, MC, FROZEN, DINO, DENSE, HYBRID_MC, HYBRID_TOP, HYBRID_ALL, V8N, V8S, FREEZE5, FREEZE10, DC, RCNN = MODELS
PAIRS = [(TOP, m) for m in (V8N, V8S, MC, DC, RCNN)]
PAIRS += [(MC, m) for m in (V8N, V8S, DC)]
PAIRS += [(DENSE, m) for m in (TOP, MC, V8S, V8N, DC)]
PAIRS += [(HYBRID_TOP, m) for m in (DENSE, TOP, V8S, V8N)]
PAIRS += [(HYBRID_MC, MC), (HYBRID_ALL, DENSE), (HYBRID_MC, V8N)]
PAIRS += [(FROZEN, m) for m in (V8S, MC, FREEZE10, FREEZE5)]
PAIRS += [(DINO, m) for m in (V8S, V8N, FREEZE10, RCNN)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/mtsd")
    ap.add_argument("--out", default="out/bootstrap")
    ap.add_argument("-B", type=int, default=2000, help="number of resamples")
    args = ap.parse_args()
    dataset = SignDataset("splits/mtsd_sp0", data="")
    gts, ignores, _ = dataset.boxes("test")

    records = {}  # model -> for each partition, for each draw: matched detections
    for model, (run, config, draws) in MODELS.items():
        folders = [os.path.join(args.results, f"{run}_sp{k}") for k in range(5)]
        records[model] = [
            [match_records(load_detections(f, config, d), gts, ignores, len(dataset.classes)) for d in range(draws)]
            for f in folders
        ]
        print("matched", model, flush=True)

    def score(model, weights=None):
        """mAP@0.5 on each partition."""
        return np.array([mean(mean(ap_per_class(*r, weights).values()) for r in draws) for draws in records[model]])

    observed = {m: score(m) for m in MODELS}
    boot = {m: [] for m in MODELS}
    for b, w in enumerate(resamples(len(gts), args.B), 1):
        for m in MODELS:
            boot[m].append(score(m, w))
        if b % 200 == 0:
            print(f"{b} resamples", flush=True)
    boot = {m: np.array(v) for m, v in boot.items()}  # (B, partitions)

    rows = []
    for a, b in PAIRS:
        d, resampled = observed[a] - observed[b], boot[a] - boot[b]
        lo, hi = interval(resampled.mean(1))
        share = float((resampled.mean(1) < 0).mean())
        row = {"A": a, "B": b, "difference": d.mean(), "ci_low": lo, "ci_high": hi, "share_A_below_B": share}
        rows.append(row | {f"difference_sp{k}": d[k] for k in range(5)})
        print(f"{a} - {b}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "differences.csv"), rows)
    write_csv(
        os.path.join(args.out, "mAP50.csv"),
        [{"model": m, **{f"sp{k}": v[k] for k in range(5)}, "mean": v.mean()} for m, v in observed.items()],
    )


if __name__ == "__main__":
    main()
