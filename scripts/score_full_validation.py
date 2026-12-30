#!/usr/bin/env python
"""Metrics on the complete MTSD validation split, from saved detections.

    python scripts/score_full_validation.py --out out/full_val            # signs of at least 20 px, as in training
    python scripts/score_full_validation.py --out out/full_val_all --min_side 0

Writes
  per_split.csv, summary.csv   accuracy on all images ("full"), on the 646 test images ("test"), on these without the 5
                               images whose place also occurs in the training data ("test_unique"), and in groups of
                               classes by the number of training signs
  sign_groups.csv              outcome at the score threshold for signs by size and visibility
  bootstrap.csv                paired image bootstrap of the differences in mAP@0.5
The score thresholds are those chosen on the held-out images by evaluate.py (results/mtsd/<run>/summary.csv).
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations

import numpy as np
import torch

from mclvs.anchors import box_iou
from mclvs.data import EvalSet
from mclvs.metrics import IOUS, ap_per_class, false_positives_per_image, match_records, mean, write_csv
from mclvs.results import bootstrap_map, interval, read_summary, split_name

# size and visibility groups: (flag, smallest size, largest size)
SIGN_GROUPS = {
    "clean >=20 px": (None, 20, np.inf),
    "clean 12-20 px": (None, 12, 20),
    "clean <12 px": (None, 0, 12),
    "occluded >=20 px": ("occluded", 20, np.inf),
    "occluded <20 px": ("occluded", 0, 20),
    "out-of-frame": ("out-of-frame", 0, np.inf),
    "dummy": ("dummy", 0, np.inf),
}
OUTCOMES = ("correct", "wrong_class", "below_tau", "not_localized")


def in_group(sign, group):
    flag, lo, hi = SIGN_GROUPS[group]
    visible = flag in sign["flags"] if flag else not sign["flags"]
    return bool(sign["class"]) and visible and lo <= sign["min_side"] < hi


def outcome(sign, d, tau):
    """What happened to a sign, from the detections with IoU >= 0.5."""
    if not len(d["boxes"]):
        return "not_localized"
    near = box_iou(torch.tensor([sign["box"]]), d["boxes"])[0] >= 0.5
    above = near & (d["scores"] > tau)
    if (above & (d["classes"] == sign["class"])).any():
        return "correct"
    if above.any():
        return "wrong_class"
    return "below_tau" if near.any() else "not_localized"


def is_covered(sign, windows):
    """Does an evaluated window contain the complete sign?"""
    y0, x0, y1, x1 = sign["box"]
    return bool(((windows[:, 0] <= y0) & (windows[:, 1] <= x0) & (windows[:, 2] >= y1) & (windows[:, 3] >= x1)).any())


def score(path, images, subsets, class_groups, classes, results, min_side, B):
    """All values of one run and window-selection rule."""
    torch.set_num_threads(1)
    run, config = os.path.basename(os.path.dirname(path)), os.path.basename(path)[5:-6].replace("_", "@")
    config = config if "@" in config else "all"
    tau = read_summary(os.path.join(results, run), config)[0]["tau"]
    dets = torch.load(path, weights_only=True)
    gts, ignores = [], []
    for it in images:
        eligible = [bool(s["class"]) and not s["flags"] and s["min_side"] >= min_side for s in it["signs"]]
        gt = [s["box"] + [s["class"]] for s, e in zip(it["signs"], eligible) if e]
        gts.append(torch.tensor(gt).reshape(-1, 5))
        ignores.append(torch.tensor([s["box"] for s, e in zip(it["signs"], eligible) if not e]).reshape(-1, 4))
    matched = [match_records(dets, gts, ignores, len(classes), t) for t in IOUS]
    row = {}
    for name, members in subsets.items():
        aps = [ap_per_class(*m, members) for m in matched]
        by_iou = [mean(a.values()) for a in aps]
        row |= {f"{name}:mAP50": by_iou[0], f"{name}:AP75": by_iou[5], f"{name}:mAP50_95": mean(by_iou)}
        if name == "full":
            row |= {f"full:mAP50 {g}": mean(a for c, a in aps[0].items() if c in cs) for g, cs in class_groups.items()}
        chosen = np.flatnonzero(members)
        data = EvalSet(None, [gts[i] for i in chosen], [ignores[i] for i in chosen], None, classes)
        found = total = 0
        for i in chosen:
            confident = dets[i]["scores"] > tau
            if len(gts[i]):
                same = gts[i][:, 4:5].long() == dets[i]["classes"][None]
                near = box_iou(gts[i][:, :4], dets[i]["boxes"]) >= 0.5
                found += int((near & same & confident).any(1).sum())
                total += len(gts[i])
        row[f"{name}:recall_tau"] = found / total
        row[f"{name}:false_positives_per_image"] = false_positives_per_image([dets[i] for i in chosen], data, tau)

    groups = {}
    for g in SIGN_GROUPS:
        signs = [(s, d) for it, d in zip(images, dets) for s in it["signs"] if in_group(s, g)]
        count = Counter(outcome(s, d, tau) for s, d in signs)
        groups[g] = {"n_signs": len(signs)} | {o: count[o] / len(signs) for o in OUTCOMES}
        covered = [is_covered(s, d["windows"]) for s, d in signs if "windows" in d]
        groups[g]["covered_by_a_window"] = mean(covered)
    boot = {g: bootstrap_map(*matched[0], B, cs) for g, cs in ({"all": None} | class_groups).items()}
    return run, config, row, groups, boot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", default="results/full_val/detections")
    ap.add_argument("--results", default="results/mtsd", help="results of evaluate.py, for the thresholds")
    ap.add_argument("--list", default="annotations/mtsd_full_val.json")
    ap.add_argument("--same_place", default="annotations/mtsd_same_place.csv")
    ap.add_argument("--out", default="out/full_val")
    ap.add_argument("--min_side", type=float, default=20, help="smaller signs are ignored (px)")
    ap.add_argument("-B", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    with open(args.list) as f:
        full = json.load(f)
    images, classes = full["images"], full["classes"]
    with open(args.same_place, newline="") as f:
        repeated = {r[k] for r in csv.DictReader(f) if r["set_a"] != r["set_b"] for k in ("a", "b")}
    in_test = np.array([it["in_test_set"] for it in images], float)
    unique = np.array([it["key"] not in repeated for it in images], float)
    subsets = {"full": np.ones(len(images)), "test": in_test, "test_unique": in_test * unique}
    with open("annotations/mtsd_classes.csv", newline="") as f:
        n_train = {int(r["index"]): int(r["train_signs"]) for r in csv.DictReader(f) if int(r["index"])}
    class_groups = {
        "train<50": {c for c, n in n_train.items() if n < 50},
        "train50-150": {c for c, n in n_train.items() if 50 <= n <= 150},
        "train>150": {c for c, n in n_train.items() if n > 150},
    }
    paths = [os.path.join(d, f) for d, _, files in sorted(os.walk(args.detections)) for f in sorted(files)]
    options = (images, subsets, class_groups, classes, args.results, args.min_side, args.B)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(partial(call_score, options), paths))

    models = defaultdict(dict)
    for run, config, *values in results:
        name, k = split_name(run)
        models[name, config][k] = values
    per_split, summary, groups, boot = [], [], [], []
    for (name, config), splits in models.items():
        head = {"model": name, "config": config}
        rows = [splits[k][0] for k in sorted(splits)]
        per_split += [head | {"split": k} | row for k, row in zip(sorted(splits), rows)]
        entry = head | {"splits": len(rows)}
        for key in rows[0]:
            entry |= {key: mean(r[key] for r in rows), key + " sd": float(np.std([r[key] for r in rows], ddof=1))}
        for g in splits[0][2]:
            lo, hi = interval(np.mean([s[2][g] for s in splits.values()], 0))
            entry |= {f"full:mAP50 {g} ci_low": lo, f"full:mAP50 {g} ci_high": hi}
        summary.append(entry)
        for g, first in splits[0][1].items():
            entry = {"group": g} | head | {"n_signs": first["n_signs"]}
            for key in (*OUTCOMES, "covered_by_a_window"):
                values = [s[1][g][key] for s in splits.values()]
                entry |= {key: mean(values), key + " sd": float(np.std(values, ddof=1))}
            groups.append(entry)
    for a, b in combinations(models, 2):
        for g in ("all", *class_groups):
            key = "full:mAP50" + ("" if g == "all" else " " + g)
            d = np.mean([models[a][k][2][g] - models[b][k][2][g] for k in models[a]], 0)
            observed = mean(models[a][k][0][key] - models[b][k][0][key] for k in models[a])
            lo, hi = interval(d)
            pair = {"A": " ".join(a), "B": " ".join(b), "classes": g}
            boot.append(pair | {"difference": observed, "ci_low": lo, "ci_high": hi})
    os.makedirs(args.out, exist_ok=True)
    for name, rows in (("per_split", per_split), ("summary", summary), ("sign_groups", groups), ("bootstrap", boot)):
        write_csv(os.path.join(args.out, name + ".csv"), rows)
    for r in summary:
        print(f"{r['model']} {r['config']}: mAP@0.5 {r['full:mAP50']:.3f} (all images), {r['test:mAP50']:.3f} (test)")


def call_score(options, path):
    return score(path, *options)


if __name__ == "__main__":
    main()
