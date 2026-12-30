#!/usr/bin/env python
"""Rebuild the MTSD image lists, sign boxes and data partitions of the paper from the official annotations.

    python scripts/data/select_images.py --annotations mtsd/mtsd_v2_fully_annotated --out rebuilt

The files in annotations/ and splits/ were made this way; this script is only needed to check or change the selection.
MTSD's test split has no public annotations, so the test images are MTSD val, and the training and held-out images are
MTSD train.

Classes: every maximum-speed-limit label with a clean instance in at least 20 training images (30 classes). An instance
is clean if it is not occluded, out of frame, a dummy or ambiguous, and its shorter side has at least 20 px in the
960x1280 frame. Images: all images with a clean sign of these classes, and as many images without any speed-limit sign.
Other speed-limit signs in the selected images are ignore regions.
"""

import argparse
import csv
import json
import os
import random
from collections import Counter

import numpy as np

H, W, MIN_SIDE = 960, 1280, 20.0
PILOT = [f"regulatory--maximum-speed-limit-{v}--g1" for v in (30, 40, 50)]
HERE = os.path.dirname(os.path.abspath(__file__))
CLASS_FILE = os.path.join(HERE, "..", "..", "annotations", "mtsd_classes.csv")


def read_annotations(root):
    """{split: {key: annotation}} for train and val, by increasing key."""
    out = {}
    for split in ("train", "val"):
        with open(os.path.join(root, "splits", split + ".txt")) as f:
            keys = sorted(f.read().split())
        out[split] = {}
        for key in keys:
            with open(os.path.join(root, "annotations", key + ".json")) as f:
                out[split][key] = json.load(f)
    return out


def to_frame(box, height, width):
    """Annotated box -> (y0, x0, y1, x1) after letterboxing to H x W."""
    s = min(W / width, H / height)
    oy, ox = (H - height * s) / 2, (W - width * s) / 2
    return [box["ymin"] * s + oy, box["xmin"] * s + ox, box["ymax"] * s + oy, box["xmax"] * s + ox]


def flags(obj):
    return [f for f in ("occluded", "out-of-frame", "dummy", "ambiguous") if obj["properties"][f]]


def is_clean(obj, box):
    return not flags(obj) and min(box[2] - box[0], box[3] - box[1]) >= MIN_SIDE


def select_classes(train):
    """Maximum-speed-limit classes with a clean sign in at least 20 training images, most frequent first."""
    count = Counter()
    for a in train.values():
        count.update(
            {
                o["label"]
                for o in a["objects"]
                if "maximum-speed-limit" in o["label"]
                and "end-of" not in o["label"]
                and is_clean(o, to_frame(o["bbox"], a["height"], a["width"]))
            }
        )
    with open(CLASS_FILE, newline="") as f:  # the published order, which also decides ties
        published = [r["name"] for r in csv.DictReader(f)]
    order = {c: i for i, c in enumerate(published)}
    kept = [c for c, n in count.items() if n >= 20]
    return sorted(kept, key=lambda c: (-count[c], order.get(c, len(order)), c))


def pilot_backgrounds(annotations):
    """Keys of the images without a sign that were drawn for a pilot study with three classes. The paper's data
    reuse them, so that the draw is repeated here."""
    rng, out = random.Random(0), {}
    for split, images in annotations.items():
        signal, background = [], []
        for key, a in images.items():
            labels = {o["label"] for o in a["objects"] if "maximum-speed-limit" in o["label"]}
            if not labels:
                background.append(key)
            elif len(labels) == 1 and labels <= set(PILOT):
                s, sizes = min(W / a["width"], H / a["height"]), []
                for o in a["objects"]:
                    if o["label"] in labels and not set(flags(o)) - {"ambiguous"}:
                        b = o["bbox"]
                        sizes.append(((b["xmax"] - b["xmin"]) * (b["ymax"] - b["ymin"])) ** 0.5 * s)
                if sizes and max(sizes) >= MIN_SIDE:
                    signal.append(key)
        rng.shuffle(background)
        items = [(k, True) for k in signal] + [(k, False) for k in background[: len(signal)]]
        rng.shuffle(items)
        out[split] = [k for k, is_signal in items if not is_signal]
    return out


def build(annotations, classes):
    """The image list and the targets."""
    index = {c: i for i, c in enumerate(classes)}
    pilot, rng = pilot_backgrounds(annotations), np.random.RandomState(0)
    items, targets = {}, {}
    for split, images in annotations.items():
        items[split], targets[split], pool = [], {}, {}
        for key, a in images.items():
            size = {"height": a["height"], "width": a["width"]}
            signs, ignore = [], []
            for o in a["objects"]:
                if "speed-limit" in o["label"]:
                    box = to_frame(o["bbox"], **size)
                    if o["label"] in index and is_clean(o, box):
                        signs.append(box + [index[o["label"]]])
                    else:
                        ignore.append(box)
            if signs:
                y0, x0, y1, x1, label = max(signs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                center = [(y0 + y1) / 2, (x0 + x1) / 2]
                sign = {"label": label, "sign_px": max(y1 - y0, x1 - x0), "center": center}
                items[split].append({"key": key, **sign, **size})
                targets[split][key] = {"label": label, "gt": signs, "ignore": ignore}
            elif not ignore:
                pool[key] = {"key": key, "label": 0, "sign_px": 0.0, "center": None, **size}
        n = len(items[split])
        background = [k for k in pilot[split] if k in pool][:n]
        chosen = set(background)
        rest = [k for k in pool if k not in chosen]
        background += [rest[i] for i in rng.choice(len(rest), n - len(background), replace=False)]
        for key in background:
            items[split].append(pool[key])
            targets[split][key] = {"label": 0, "gt": [], "ignore": []}
    return items, targets


def heldout_split(items, seed, fraction=0.1):
    """Random split of the training images, stratified by label."""
    rng = np.random.RandomState(seed)
    train, heldout = [], []
    for label in sorted({it["label"] for it in items}):
        keys = sorted(it["key"] for it in items if it["label"] == label)
        order = [keys[i] for i in rng.permutation(len(keys))]
        n = round(fraction * len(keys))
        heldout += order[:n]
        train += order[n:]
    return train, heldout


def write_keys(path, keys):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["key"], *([k] for k in keys)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", required=True, help="folder with annotations/ and splits/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=5, help="number of training / held-out partitions")
    args = ap.parse_args()
    annotations = read_annotations(args.annotations)
    classes = ["EMPTY"] + select_classes(annotations["train"])
    items, targets = build(annotations, classes)
    folder = os.path.join(args.out, "annotations")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "mtsd_images.json"), "w") as f:
        json.dump({"meta": {"classes": classes}, **items}, f)
    with open(os.path.join(folder, "mtsd_targets.json"), "w") as f:
        json.dump({"meta": {"frame": [H, W], "box_format": "y0, x0, y1, x1, class"}, **targets}, f)
    with open(os.path.join(folder, "mtsd_classes.csv"), "w", newline="") as f:
        signs = {s: Counter(b[4] for t in targets[s].values() for b in t["gt"]) for s in targets}
        rows = [[i, c, signs["train"][i], signs["val"][i]] for i, c in enumerate(classes)]
        csv.writer(f, lineterminator="\n").writerows([["index", "name", "train_signs", "test_signs"], *rows])
    for seed in range(args.seeds):
        train, heldout = heldout_split(items["train"], seed)
        test = [it["key"] for it in items["val"]]
        for name, keys in (("train", train), ("heldout", heldout), ("test", test)):
            write_keys(os.path.join(args.out, "splits", f"mtsd_sp{seed}", name + ".csv"), keys)
    print({s: len(v) for s, v in items.items()}, "images,", len(classes) - 1, "classes")


if __name__ == "__main__":
    main()
