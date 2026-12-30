#!/usr/bin/env python
"""Prepare Tsinghua-Tencent 100K (2021 release) in the format of the MTSD data.

    python scripts/data/build_tt100k.py --zip tt100k_2021.zip --out data/tt100k

Classes: the 45 categories with at least 100 signs. Training images: the official ones, without 10% that are held out;
test images: the official ones. The models are trained on 1280x1280 crops at the original resolution, which are drawn
until every sign lies completely inside one of them; for a quarter of the images, a crop without signs is added. The
held-out and test images are the complete 2048x2048 images. Signs of other classes and signs cut by a crop are ignore
regions.

Writes images/{train,val}, images.json, targets.json, split/ and yolo/ (the same crops for Ultralytics).
"""

import argparse
import csv
import io
import json
import math
import os
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from make_yolo_dataset import fill_regions, label_lines, write_yaml
from PIL import Image

CROP, FULL = 1280, 2048
ROOT = "tt100k_2021/"


def read_signs(image, index):
    """Signs (y0, x0, y1, x1, class) and boxes of other classes."""
    signs, others = [], []
    for o in image["objects"]:
        b = o["bbox"]
        box = [max(0.0, b["ymin"]), max(0.0, b["xmin"]), min(float(FULL), b["ymax"]), min(float(FULL), b["xmax"])]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            continue
        if o["category"] in index:
            signs.append(box + [index[o["category"]]])
        else:
            others.append(box)
    return signs, others


def crop_boxes(signs, others, y0, x0):
    """The boxes in the coordinates of a crop; a sign that is cut becomes an ignore region."""
    inside, ignore = [], []
    for box in signs + others:
        b = [box[0] - y0, box[1] - x0, box[2] - y0, box[3] - x0]
        cut = [max(0, b[0]), max(0, b[1]), min(CROP, b[2]), min(CROP, b[3])]
        if cut[2] <= cut[0] or cut[3] <= cut[1]:
            continue
        if len(box) == 5 and cut == b:
            inside.append(b + [box[4]])
        else:
            ignore.append(cut)
    return inside, ignore


def draw_crops(signs, others, rng):
    """Corners of random crops."""

    def corner(lo, hi):
        """A crop position along one axis at which the crop contains [lo, hi]."""
        return int(rng.randint(max(0, math.ceil(hi) - CROP), min(FULL - CROP, int(lo)) + 1))

    crops, left = [], list(signs)
    while left:
        b = left[rng.randint(len(left))]
        y0, x0 = corner(b[0], b[2]), corner(b[1], b[3])
        crops.append((y0, x0))
        left = [s for s in left if not (s[0] >= y0 and s[1] >= x0 and s[2] <= y0 + CROP and s[3] <= x0 + CROP)]
    if rng.rand() < 0.25:
        for _ in range(50):
            y0, x0 = (int(v) for v in rng.randint(0, FULL - CROP + 1, 2))
            if not any(crop_boxes(signs, others, y0, x0)):
                crops.append((y0, x0))
                break
    return crops


def write_images(job):
    """Write the complete image or crops of it: (path, corner or None, regions to fill)."""
    archive, name, outputs = job
    with zipfile.ZipFile(archive) as z:
        data = z.read(ROOT + name)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    for path, corner, fill in outputs:
        if corner is None:
            with open(path, "wb") as f:
                f.write(data)
            continue
        y0, x0 = corner
        crop = image.crop((x0, y0, x0 + CROP, y0 + CROP))
        if fill:
            Image.fromarray(fill_regions(np.asarray(crop), fill)).save(path)
        else:
            crop.save(path, "JPEG", quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="data/tt100k")
    args = ap.parse_args()
    out = args.out
    with zipfile.ZipFile(args.zip) as z:
        images = json.loads(z.read(ROOT + "annotations_all.json"))["imgs"].values()
    images = {
        s: sorted((v for v in images if v["path"].startswith(s + "/")), key=lambda v: v["id"])
        for s in ("train", "test")
    }
    count = Counter(o["category"] for s in images.values() for v in s for o in v["objects"])
    classes = ["EMPTY"] + sorted(c for c, n in count.items() if n >= 100)
    index = {c: i for i, c in enumerate(classes) if i}
    folders = ["images/train", "images/val", "split"]
    folders += [f"yolo/{kind}/{part}" for kind in ("images", "labels") for part in ("train", "heldout")]
    for folder in folders:
        os.makedirs(os.path.join(out, folder), exist_ok=True)

    rng = np.random.RandomState(0)
    order = rng.permutation(len(images["train"]))
    heldout = {images["train"][i]["id"] for i in order[: round(0.1 * len(order))]}
    items, targets = {"train": [], "val": []}, {"train": {}, "val": {}}
    keys, jobs = {"train": [], "heldout": [], "test": []}, []

    def add(folder, part, key, signs, ignore):
        item = {"key": key, "label": 0, "sign_px": 0.0, "center": None}
        if signs:
            y0, x0, y1, x1, c = max(signs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            item = {"key": key, "label": c, "sign_px": max(y1 - y0, x1 - x0), "center": [(y0 + y1) / 2, (x0 + x1) / 2]}
        items[folder].append(item)
        targets[folder][key] = {"label": item["label"], "gt": signs, "ignore": ignore}
        keys[part].append(key)

    def yolo(part, key, signs, ignore, corner):
        with open(f"{out}/yolo/labels/{part}/{key}.txt", "w") as f:
            f.write(label_lines(signs, CROP, CROP))
        return f"{out}/yolo/images/{part}/{key}" + (".png" if ignore else ".jpg"), corner, ignore

    for v in images["train"]:
        signs, others = read_signs(v, index)
        crops, outputs = draw_crops(signs, others, rng), []
        if v["id"] in heldout:
            key = str(v["id"])
            add("train", "heldout", key, signs, others)
            outputs.append((f"{out}/images/train/{key}.jpg", None, None))
            for corner in crops[:1]:
                outputs.append(yolo("heldout", key, *crop_boxes(signs, others, *corner), corner))
        else:
            for n, corner in enumerate(crops):
                key = f"{v['id']}_{n}"
                inside, ignore = crop_boxes(signs, others, *corner)
                add("train", "train", key, inside, ignore)
                outputs.append((f"{out}/images/train/{key}.jpg", corner, None))
                outputs.append(yolo("train", key, inside, ignore, corner))
        jobs.append((args.zip, v["path"], outputs))
    for v in images["test"]:
        key = str(v["id"])
        add("val", "test", key, *read_signs(v, index))
        jobs.append((args.zip, v["path"], [(f"{out}/images/val/{key}.jpg", None, None)]))

    with open(f"{out}/images.json", "w") as f:
        json.dump({"meta": {"classes": classes}, **items}, f)
    with open(f"{out}/targets.json", "w") as f:
        json.dump({"meta": {"frame": [CROP, CROP]}, **targets}, f)
    for part, part_keys in keys.items():
        with open(f"{out}/split/{part}.csv", "w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([["key"], *([k] for k in part_keys)])
    write_yaml(f"{out}/yolo", classes)
    with ProcessPoolExecutor() as pool:
        list(pool.map(write_images, jobs, chunksize=8))
    print({part: len(k) for part, k in keys.items()}, "images,", len(classes) - 1, "classes")


if __name__ == "__main__":
    main()
