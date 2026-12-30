#!/usr/bin/env python
"""Prepare the complete MTSD validation split (5,320 images).

    python scripts/data/build_full_validation.py --annotations mtsd/mtsd_v2_fully_annotated --archive val.zip \\
        --test_images data/mtsd/val --out data/mtsd_full_val

No image is left out. A sign counts as ground truth if it is one of the 30 classes, is not flagged (occluded, out of
frame, dummy, ambiguous) and its shorter side has at least 20 px; every other speed-limit sign is an ignore region.
The 646 test images come first, and their files are reused. The list is written to --list.
"""

import argparse
import csv
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

from fetch_mtsd import save_letterboxed
from select_images import flags, to_frame


def convert(job):
    archive, key, path = job
    if not os.path.exists(path):
        with zipfile.ZipFile(archive) as z:
            save_letterboxed(z.read(f"images/{key}.jpg"), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True, help="folder with annotations/ and splits/")
    ap.add_argument("--archive", required=True, help="image archive of MTSD val")
    ap.add_argument("--test_images", default="data/mtsd/val")
    ap.add_argument("--out", default="data/mtsd_full_val")
    ap.add_argument("--list", default="annotations/mtsd_full_val.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open("annotations/mtsd_classes.csv", newline="") as f:
        classes = [r["name"] for r in csv.DictReader(f)]
    with open("splits/mtsd_sp0/test.csv", newline="") as f:
        test = [r["key"] for r in csv.DictReader(f)]
    with open(os.path.join(args.annotations, "splits", "val.txt")) as f:
        others = sorted(set(f.read().split()) - set(test))
    images, jobs = [], []
    for key in test + others:
        with open(os.path.join(args.annotations, "annotations", key + ".json")) as f:
            a = json.load(f)
        signs = []
        for o in a["objects"]:
            if "speed-limit" in o["label"]:
                box = to_frame(o["bbox"], a["height"], a["width"])
                c = classes.index(o["label"]) if o["label"] in classes else 0
                side = min(box[2] - box[0], box[3] - box[1])
                signs.append({"box": box, "class": c, "label": o["label"], "flags": flags(o), "min_side": side})
        images.append({"key": key, "in_test_set": key in test, "signs": signs})
        path = os.path.join(args.out, key + ".jpg")
        if key in others:
            jobs.append((args.archive, key, path))
        elif not os.path.lexists(path):
            os.symlink(os.path.abspath(os.path.join(args.test_images, key + ".jpg")), path)
    with open(args.list, "w") as f:
        json.dump({"classes": classes, "images": images}, f)
    with ProcessPoolExecutor() as pool:
        list(pool.map(convert, jobs, chunksize=16))
    print(len(images), "images")


if __name__ == "__main__":
    main()
