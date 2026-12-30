#!/usr/bin/env python
"""Detect speed-limit signs in image files with a 5-scale Monte Carlo model.

python scripts/detect.py street.jpg --run runs/mc_yolov8s_sp0 --config mc@128
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image, ImageDraw

from mclvs.data import letterbox, to_input
from mclvs.runs import load_model, read_run
from mclvs.selection import select_and_detect


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--run", default="runs/mc_yolov8s_sp0")
    ap.add_argument("--config", default="mc@128", help="window-selection rule, e.g. mc@128 or top@512")
    ap.add_argument("--min_score", type=float, default=0.5)
    ap.add_argument("--out", default="out/detect")
    args = ap.parse_args()
    with open("annotations/mtsd_classes.csv", newline="") as f:
        classes = [r["name"] for r in csv.DictReader(f)]
    model, T = load_model(args.run, len(classes)), read_run(args.run)["T"]
    os.makedirs(args.out, exist_ok=True)
    for path in args.images:
        image = letterbox(Image.open(path))  # the boxes refer to this 960 x 1280 image
        draw = ImageDraw.Draw(image)
        d = select_and_detect(model, to_input(np.asarray(image)), T, args.config, seed=0)
        print(path)
        for box, score, c in zip(d["boxes"].tolist(), d["scores"].tolist(), d["classes"].tolist()):
            if score >= args.min_score:
                y0, x0, y1, x1 = box
                print(f"  {classes[c]}  score {score:.2f}  x {x0:.0f}-{x1:.0f}  y {y0:.0f}-{y1:.0f}")
                draw.rectangle((x0, y0, x1, y1), outline="cyan", width=2)
                draw.text((x0, y1 + 2), f"{classes[c]} {score:.2f}", fill="cyan")
        image.save(os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + ".png"))


if __name__ == "__main__":
    main()
