#!/usr/bin/env python
"""Print the main table of the paper from results/mtsd: mean and standard deviation over the five partitions.

python scripts/summarize_results.py [--per_partition]
"""

import argparse
import os

import numpy as np

from mclvs.results import read_summary

MODELS = {
    "Faster R-CNN R101-FPN": ("faster_rcnn", "all"),
    "YOLOv8n": ("yolov8n", "all"),
    "YOLOv8s": ("yolov8s", "all"),
    "DC-YOLOv8s": ("dc_yolov8s", "all"),
    "YOLOv8s, layers 0-9 frozen": ("yolov8s_freeze10", "all"),
    "YOLOv8s, layers 0-4 frozen": ("yolov8s_freeze5", "all"),
    "Dense 5-scale": ("dense_yolov8s", "all"),
    "Hybrid, N=128": ("hybrid_yolov8s", "mc@128"),
    "Hybrid, top-512": ("hybrid_yolov8s", "top@512"),
    "MC-DINOv3, N=16": ("mc_dinov3", "mc@16"),
    "MC-DINOv3, N=64": ("mc_dinov3", "mc@64"),
    "MC-DINOv3, N=128": ("mc_dinov3", "mc@128"),
    "MC-YOLOv8s, N=16": ("mc_yolov8s", "mc@16"),
    "MC-YOLOv8s, N=64": ("mc_yolov8s", "mc@64"),
    "MC-YOLOv8s, N=128": ("mc_yolov8s", "mc@128"),
    "MC-YOLOv8s, top-512": ("mc_yolov8s", "top@512"),
    "MC-YOLOv8s frozen, N=16": ("mc_yolov8s_frozen", "mc@16"),
    "MC-YOLOv8s frozen, N=64": ("mc_yolov8s_frozen", "mc@64"),
    "MC-YOLOv8s frozen, N=128": ("mc_yolov8s_frozen", "mc@128"),
}
COLUMNS = ("mAP50", "AP75", "mAP50_95", "image_error")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/mtsd")
    ap.add_argument("--per_partition", action="store_true")
    args = ap.parse_args()
    print(f"{'':28s}" + "".join(f"{c:>16s}" for c in COLUMNS))
    for name, (run, config) in MODELS.items():
        table = []
        for k in range(5):  # mean over at most five random draws; AP75 and mAP50_95 are from the first draw
            rows = read_summary(os.path.join(args.results, f"{run}_sp{k}"), config, draws=5)
            table.append([np.mean([r[c] for r in rows if r[c] is not None]) for c in COLUMNS])
        table = np.array(table)
        cells = (f"{m:9.3f} ±{s:.3f}" for m, s in zip(table.mean(0), table.std(0, ddof=1)))
        print(f"{name:28s}" + "".join(cells))
        if args.per_partition:
            print(f"{'  mAP50 per partition':28s}   " + "  ".join(f"{v:.3f}" for v in table[:, 0]))


if __name__ == "__main__":
    main()
