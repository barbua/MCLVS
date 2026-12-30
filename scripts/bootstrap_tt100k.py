#!/usr/bin/env python
"""TT100K: mAP@0.5 for signs of at least --min_size px and paired image bootstrap, averaged over the training seeds.

    python scripts/bootstrap_tt100k.py --out out/tt100k_18px.csv

The size is the square root of the box area; smaller signs become ignore regions. All models and seeds use the same
resamples. Needs the detections of evaluate_tt100k.py and the annotations made by data/build_tt100k.py.
"""

import argparse
import os

import numpy as np
import torch

from mclvs.anchors import box_side
from mclvs.data import SignDataset
from mclvs.metrics import ap_per_class, match_records, mean, write_csv
from mclvs.results import bootstrap_map, interval, load_detections

MODELS = {
    "MC, N=128": ("mc", "mc@128"),
    "MC, N=512": ("mc", "mc@512"),
    "MC, top-512": ("mc", "top@512"),
    "Dense": ("dense", "all"),
    "YOLOv8s": ("yolov8s", "all"),
    "YOLOv8n": ("yolov8n", "all"),
}
MC128, MC512, TOP, DENSE, V8S, V8N = MODELS
PAIRS = [(TOP, V8S), (TOP, V8N), (TOP, DENSE), (TOP, MC512)]
PAIRS += [(DENSE, V8S), (DENSE, V8N), (MC512, V8N), (MC128, V8N)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tt100k")
    ap.add_argument("--results", default="results/tt100k")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min_size", type=float, default=18)
    ap.add_argument("-B", type=int, default=1000)
    ap.add_argument("--out", required=True, help="csv file")
    args = ap.parse_args()
    dataset = SignDataset(f"{args.data}/split", args.data, f"{args.data}/images.json", f"{args.data}/targets.json")
    gts, ignores, _ = dataset.boxes("test")
    small = [box_side(g) < args.min_size for g in gts]
    ignores = [torch.cat([ig, g[s][:, :4]]) for ig, g, s in zip(ignores, gts, small)]
    gts = [g[~s] for g, s in zip(gts, small)]
    observed, boot = {}, {}
    for name, (model, config) in MODELS.items():
        matched = []
        for seed in args.seeds:
            dets = load_detections(os.path.join(args.results, f"seed{seed}", "detections", model), config)
            matched.append(match_records(dets, gts, ignores, len(dataset.classes)))
        observed[name] = mean(mean(ap_per_class(*m).values()) for m in matched)
        boot[name] = np.mean([bootstrap_map(*m, args.B) for m in matched], 0)
        print(f"{name}: mAP@0.5 {observed[name]:.4f}", flush=True)
    rows = []
    for a, b in PAIRS:
        lo, hi = interval(boot[a] - boot[b])
        rows.append({"A": a, "B": b, "difference": observed[a] - observed[b], "ci_low": lo, "ci_high": hi})
        print(f"{a} - {b}: {rows[-1]['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
