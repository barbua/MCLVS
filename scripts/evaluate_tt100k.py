#!/usr/bin/env python
"""Select and test the TT100K models of one training seed.

    python scripts/evaluate_tt100k.py --seed 0

Runs: runs_tt100k/{mc,dense,yolov8s,yolov8n}_seed<seed>, with all their checkpoints. For every window-selection rule,
the checkpoint and the sampling temperature with the best held-out mAP@0.5 are used; the score threshold tau is the one
with the best held-out F1 score. The test images are used once, after the selection.

Writes to <out>/seed<seed>/: heldout.csv (all candidates), selection.json, summary.csv, bootstrap.csv and
detections/<model>/dets_*.pt.
"""

import argparse
import glob
import os
import time
from functools import partial
from itertools import combinations

import numpy as np
import torch
from evaluate_full_validation import image_loader

from mclvs.anchors import box_iou, box_side
from mclvs.data import SignDataset
from mclvs.metrics import IOUS, ap_per_class, cpu, match_records, mean, write_csv
from mclvs.results import bootstrap_map, file_name, interval, load_detections
from mclvs.runs import load_model, write_json
from mclvs.selection import Proposals, draw_seed, make_generator, select_and_detect

RULES = ["mc@128", "mc@256", "mc@512", "top@512", "top@2048"]
TEMPERATURES = (0.5, 1.0, 2.0)
SIZES = {"<18": (0, 18), "18-32": (18, 32), "32-96": (32, 96), ">96": (96, 1e9)}
DRAWS = 3


def checkpoints(run):
    if glob.glob(os.path.join(run, "weights_e*.pt")):
        paths = sorted(glob.glob(os.path.join(run, "weights_e*.pt")))
    else:
        paths = glob.glob(os.path.join(run, "weights", "epoch*.pt")) + glob.glob(
            os.path.join(run, "weights", "last.pt")
        )
        paths = [p for p in sorted(paths) if os.path.basename(p) != "epoch0.pt"]
    return [os.path.relpath(p, run) for p in paths]


@torch.no_grad()
def detect_candidates(model, images, candidates):
    """{(rule, T, draw): detections} with one proposal pass per image and temperature."""
    out = {c: [] for c in candidates}
    for n, x in enumerate(images):
        if candidates[0][0] == "all":
            out[candidates[0]].append(cpu(model.detect(x)[0]))
            continue
        for T in sorted({c[1] for c in candidates}):
            p = Proposals(model, x, T)
            for c in candidates:
                if c[1] == T:
                    out[c].append(p.detect(*p.select(c[0], make_generator(draw_seed(c[2], n)))))
    return {c: [{k: d[k] for k in ("boxes", "scores", "classes")} for d in v] for c, v in out.items()}


def best_f1_threshold(dets, gts, ignores):
    """The score threshold with the best F1 over all classes. A detection that matches no sign counts as an error,
    unless it touches an ignore region."""
    scored = []
    for d, g, ig in zip(dets, gts, ignores):
        if not len(d["boxes"]):
            continue
        iou = box_iou(d["boxes"], g[:, :4]) * (d["classes"][:, None] == g[None, :, 4])
        ignored = box_iou(d["boxes"], ig).max(1).values >= 0.1 if len(ig) else torch.zeros(len(d["boxes"]), dtype=bool)
        used = set()
        for t in d["scores"].argsort(descending=True, stable=True).tolist():
            j = int(iou[t].argmax()) if len(g) else -1
            hit = j >= 0 and float(iou[t, j]) >= 0.5 and j not in used
            if hit:
                used.add(j)
            if hit or not ignored[t]:
                scored.append((float(d["scores"][t]), hit))
    scored.sort(key=lambda v: -v[0])
    tp = np.cumsum([hit for _, hit in scored])
    f1 = 2 * tp / (np.arange(1, len(scored) + 1) + sum(len(g) for g in gts))
    return scored[int(f1.argmax())][0] - 1e-6


def test_metrics(dets, gts, ignores, n_classes, tau):
    aps = [mean(ap_per_class(*match_records(dets, gts, ignores, n_classes, t)).values()) for t in IOUS]
    out = {"mAP50": aps[0], "AP75": aps[5], "mAP50_95": mean(aps)}
    found, sizes, false = [], [], 0
    for d, g, ig in zip(dets, gts, ignores):
        above = d["scores"] > tau
        boxes, classes = d["boxes"][above], d["classes"][above]
        iou = box_iou(g[:, :4], boxes)
        sizes += box_side(g).tolist()
        found += ((iou >= 0.5) & (g[:, 4:5] == classes[None])).any(1).tolist()
        counted = torch.ones(len(boxes), dtype=torch.bool)
        if len(ig):
            counted &= (box_iou(boxes, ig) < 0.1).all(1) | (iou >= 0.5).any(0)
        false += int(counted.sum())
    found, sizes = np.array(found), np.array(sizes)
    out |= {"recall_tau": mean(found), "precision_tau": found.sum() / max(false, 1)}
    for name, (lo, hi) in SIZES.items():
        out |= {f"recall_tau {name}": mean(found[(sizes >= lo) & (sizes < hi)])}
        out |= {f"mAP50 {name}": band_map(dets, gts, ignores, n_classes, lo, hi)}
    return out


def band_map(dets, gts, ignores, n_classes, lo, hi):
    """mAP@0.5 for the signs of one size band; the others are ignored."""
    kept, signs, regions = [], [], []
    for d, g, ig in zip(dets, gts, ignores):
        inside = (box_side(g) >= lo) & (box_side(g) < hi)
        size = box_side(d["boxes"])
        keep = (size >= lo) & (size < hi)
        if inside.any() and len(size):
            keep |= box_iou(d["boxes"], g[inside][:, :4]).max(1).values >= 0.5
        kept.append({k: v[keep] for k, v in d.items()})
        signs.append(g[inside])
        regions.append(torch.cat([ig, g[~inside][:, :4]]))
    return mean(ap_per_class(*match_records(kept, signs, regions, n_classes)).values())


@torch.no_grad()
def latency(detect, images):
    ms = []
    for n, x in enumerate(images):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        detect(x, n)
        torch.cuda.synchronize()
        ms.append(1000 * (time.perf_counter() - t0))
    return float(np.median(ms[5:] or ms))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_tt100k")
    ap.add_argument("--data", default="data/tt100k")
    ap.add_argument("--out", default="results/tt100k")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="number of images (for tests)")
    ap.add_argument("-B", type=int, default=1000)
    args = ap.parse_args()
    out = os.path.join(args.out, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    dataset = SignDataset(f"{args.data}/split", args.data, f"{args.data}/images.json", f"{args.data}/targets.json")
    n_classes = len(dataset.classes)
    boxes = {part: [v[: args.limit] for v in dataset.boxes(part)[:2]] for part in ("heldout", "test")}

    def images(part, limit=args.limit):
        folder = os.path.join(args.data, "images", "val" if part == "test" else "train")
        return image_loader(folder, [it["key"] for it in dataset.items[part]][:limit])

    sweep = []
    for model_name in ("mc", "dense", "yolov8s", "yolov8n"):
        run = os.path.join(args.runs, f"{model_name}_seed{args.seed}")
        candidates = [(r, T, 0) for T in TEMPERATURES for r in RULES] if model_name == "mc" else [("all", 1.0, 0)]
        for name in checkpoints(run):
            model = load_model(run, n_classes, name)
            for (rule, T, _), dets in detect_candidates(model, images("heldout"), candidates).items():
                score = mean(ap_per_class(*match_records(dets, *boxes["heldout"], n_classes)).values())
                row = {"model": model_name, "checkpoint": name, "config": rule, "T": T, "mAP50": score}
                sweep.append(row | {"tau": best_f1_threshold(dets, *boxes["heldout"])})
            write_csv(os.path.join(out, "heldout.csv"), sweep)
            print(model_name, name, flush=True)
    selection = {}
    for row in sweep:
        key = f"{row['model']} {row['config']}"
        if key not in selection or row["mAP50"] > selection[key]["mAP50"]:
            selection[key] = row
    write_json(os.path.join(out, "selection.json"), selection)

    rows, boot, first = [], {}, {}
    for key, s in selection.items():
        run = os.path.join(args.runs, f"{s['model']}_seed{args.seed}")
        model = load_model(run, n_classes, s["checkpoint"])
        folder = os.path.join(out, "detections", s["model"])
        os.makedirs(folder, exist_ok=True)
        draws = range(DRAWS if s["config"].startswith("mc@") else 1)
        results = detect_candidates(model, images("test"), [(s["config"], s["T"], d) for d in draws])
        for (config, _, d), dets in results.items():
            torch.save(dets, os.path.join(folder, file_name(config, d)))
        values = [test_metrics(d, *boxes["test"], n_classes, s["tau"]) for d in results.values()]
        dets = load_detections(folder, s["config"])
        boot[key] = bootstrap_map(*match_records(dets, *boxes["test"], n_classes), args.B)
        first[key] = values[0]["mAP50"]
        lo, hi = interval(boot[key])
        row = {"model": s["model"], "config": s["config"]} | {k: mean(v[k] for v in values) for k in values[0]}
        row |= {"mAP50 ci_low": lo, "mAP50 ci_high": hi, "checkpoint": s["checkpoint"], "T": s["T"], "tau": s["tau"]}
        if s["config"] == "all":
            detect = partial(lambda m, x, n: m.detect(x), model)
        else:
            detect = partial(lambda m, s, x, n: select_and_detect(m, x, s["T"], s["config"], n), model, s)
        row |= {"ms_median": latency(detect, images("test", min(65, args.limit or 65)))}
        rows.append(row | {"parameters": sum(p.numel() for p in model.parameters())})
        write_csv(os.path.join(out, "summary.csv"), rows)
        print(f"{key}: mAP@0.5 {row['mAP50']:.4f}", flush=True)
    pairs = []
    for a, b in combinations(selection, 2):
        lo, hi = interval(boot[a] - boot[b])
        pairs.append({"A": a, "B": b, "difference": first[a] - first[b], "ci_low": lo, "ci_high": hi})
    write_csv(os.path.join(out, "bootstrap.csv"), pairs)


if __name__ == "__main__":
    main()
