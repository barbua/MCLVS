#!/usr/bin/env python
"""Copy the training and held-out images of a partition to the format of Ultralytics.

    python scripts/data/make_yolo_dataset.py --split splits/mtsd_sp0 --out data/yolo_mtsd_sp0

Ultralytics has no ignore label, so ignore regions are filled with the mean color of the image. These images are written
as PNG; the others are links to the original files. The held-out images are only used for Ultralytics' own logs.
"""

import argparse
import os

import numpy as np
from PIL import Image

from mclvs.data import MTSD_IMAGES, MTSD_TARGETS, SignDataset, load_rgb


def fill_regions(image, regions):
    """Fill regions (y0, x0, y1, x1) with the mean color."""
    image = image.copy()
    mean = image.reshape(-1, 3).mean(0)
    for y0, x0, y1, x1 in np.round(np.array(regions)).astype(int).clip(0).tolist():
        image[y0:y1, x0:x1] = mean
    return image


def label_lines(signs, H, W):
    """class cx cy w h, relative to the image size; classes are counted from 0 without the background."""
    lines = []
    for y0, x0, y1, x1, c in signs:
        x0, x1, y0, y1 = max(0.0, x0), min(W, x1), max(0.0, y0), min(H, y1)
        cx, cy, w, h = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H
        lines.append(f"{int(c) - 1} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
    return "".join(lines)


def write_yaml(out, classes):
    with open(os.path.join(out, "dataset.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/heldout\nnames:\n")
        f.writelines(f"  {i}: '{c}'\n" for i, c in enumerate(classes[1:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/mtsd")
    args = ap.parse_args()
    dataset = SignDataset(args.split, args.data, MTSD_IMAGES, MTSD_TARGETS)
    H, W = dataset.frame
    for part in ("train", "heldout"):
        images, labels = (os.path.join(args.out, kind, part) for kind in ("images", "labels"))
        os.makedirs(images)
        os.makedirs(labels)
        for item in dataset.items[part]:
            key, target = item["key"], dataset.targets[part][item["key"]]
            source = os.path.abspath(dataset.path(part, key))
            with open(os.path.join(labels, key + ".txt"), "w") as f:
                f.write(label_lines(target["gt"], H, W))
            if target["ignore"]:
                Image.fromarray(fill_regions(load_rgb(source), target["ignore"])).save(
                    os.path.join(images, key + ".png")
                )
            else:
                os.symlink(source, os.path.join(images, key + ".jpg"))
        print(part, len(dataset.items[part]), "images")
    write_yaml(args.out, dataset.classes)


if __name__ == "__main__":
    main()
