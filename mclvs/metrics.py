"""Detection metrics.

A detection result is a dict with `boxes` (M, 4), `scores` (M,) and `classes` (M,). Detections on ignore regions are
dropped unless they match a sign.
"""

import csv

import numpy as np
import torch

from .anchors import box_area, box_inter, box_iou, box_side
from .data import to_input

IOUS = [0.5 + 0.05 * i for i in range(10)]
BANDS = {"<28": (0, 28), "28-40": (28, 40), "40-55": (40, 55), ">=55": (55, 1e9)}  # sign size, px


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def area_under_curve(recall, precision):
    """Area under the precision envelope (VOC, all points)."""
    r = np.concatenate([[0], recall, [1]])
    p = np.concatenate([[0], precision, [0]])
    p = np.maximum.accumulate(p[::-1])[::-1]
    i = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[i + 1] - r[i]) * p[i + 1]))


def match_records(dets, gts, ignores, n_classes, iou_thr=0.5):
    """Match detections with signs, greedily by score.

    Returns {class: (image index, true positive)} sorted by decreasing score, and the number of signs per image and
    class (n_images, n_classes). n_classes includes the background.
    """
    records = {c: [] for c in range(1, n_classes)}
    n_signs = np.zeros((len(gts), n_classes))
    for n, (d, g, ig) in enumerate(zip(dets, gts, ignores)):
        for c in g[:, 4].long().tolist():
            n_signs[n, c] += 1
        if not len(d["boxes"]):
            continue
        on_ignore = torch.zeros(len(d["boxes"]), dtype=torch.bool)
        if len(ig):
            on_ignore = (box_inter(d["boxes"], ig) / box_area(d["boxes"])[:, None]).max(1).values >= 0.5
        for c in d["classes"].unique().tolist():
            of_class = (d["classes"] == c).nonzero().flatten()
            signs = g[g[:, 4] == c][:, :4]
            iou = box_iou(d["boxes"][of_class], signs)
            used = set()
            for t in d["scores"][of_class].argsort(descending=True).tolist():
                score = float(d["scores"][of_class[t]])
                if len(signs):
                    j = int(iou[t].argmax())
                    if iou[t, j] >= iou_thr and j not in used:
                        used.add(j)
                        records[c].append((score, n, 1.0))
                        continue
                if not on_ignore[of_class[t]]:
                    records[c].append((score, n, 0.0))
    out = {}
    for c, r in records.items():
        r.sort(key=lambda v: -v[0])
        out[c] = (np.array([v[1] for v in r], int), np.array([v[2] for v in r], float))
    return out, n_signs


def ap_per_class(records, n_signs, weights=None):
    """AP of every class that has signs; weights (n_images,) counts how often each image is used."""
    w = np.ones(len(n_signs)) if weights is None else weights
    aps = {}
    for c, (image, tp) in records.items():
        total = float((n_signs[:, c] * w).sum())
        if total == 0:
            continue
        keep = w[image] > 0
        tp, count = tp[keep], w[image][keep]
        tps, fps = np.cumsum(tp * count), np.cumsum((1 - tp) * count)
        aps[c] = area_under_curve(tps / total, tps / np.maximum(tps + fps, 1e-9))
    return aps


def average_precision(dets, data, iou_thr=0.5):
    """AP per class of the detections in an EvalSet."""
    return ap_per_class(*match_records(dets, data.gts, data.ignores, len(data.classes), iou_thr))


# ---------------------------------------------------------------------------- image-level decisions
def top_detections(dets):
    """Score and class of the best detection of each image."""
    out = []
    for d in dets:
        n = len(d["scores"])
        out.append((float(d["scores"].max()), int(d["classes"][d["scores"].argmax()])) if n else (0.0, 0))
    return out


def image_error(dets, labels, tau):
    """Share of images whose label differs from the class of the best detection above tau (0 if there is none)."""
    return mean((c if s > tau else 0) != y for (s, c), y in zip(top_detections(dets), labels))


def best_threshold(dets, labels):
    """The score threshold with the lowest image error."""
    top = top_detections(dets)
    s, c, y = (np.array(v) for v in (*zip(*top), labels))
    best = (2.0, 0.5)
    for t in sorted({*s.tolist(), 0.5}):
        e = float(np.mean(np.where(s > t, c, 0) != y))
        if e < best[0]:
            best = (e, float(t))
    return best[1]


def false_positives_per_image(dets, data, tau):
    """Detections above tau that touch no sign (IoU < 0.1) and do not lie on an ignore region."""
    n = 0
    for d, g, ig in zip(dets, data.gts, data.ignores):
        b = d["boxes"][d["scores"] > tau]
        bad = torch.ones(len(b), dtype=torch.bool)
        if len(b) and len(g):
            bad &= box_iou(b, g[:, :4]).max(1).values < 0.1
        if len(b) and len(ig):
            bad &= (box_inter(b, ig) / box_area(b)[:, None].clamp_min(1e-9)).max(1).values < 0.5
        n += int(bad.sum())
    return n / len(dets)


def box_recall(dets, gts, key="boxes"):
    """Share of signs with IoU >= 0.5 with a detection of any score (or with an evaluated window)."""
    hit = total = 0
    for d, g in zip(dets, gts):
        total += len(g)
        if len(g) and len(d[key]):
            hit += int((box_iou(g[:, :4], d[key]).max(1).values >= 0.5).sum())
    return hit / max(total, 1)


# --------------------------------------------------------------------------------------- summaries
def band_metrics(dets, data, tau):
    """mAP@0.5 and recall at tau in each size band.

    Signs of another size become ignore regions, and detections of another size that match no sign of the band are
    dropped.
    """
    out = {}
    for name, (lo, hi) in BANDS.items():
        kept, signs, ignores, hit = [], [], [], 0
        for d, g, ig in zip(dets, data.gts, data.ignores):
            inside = (box_side(g) >= lo) & (box_side(g) < hi)
            gi = g[inside]
            size = box_side(d["boxes"])
            keep = (size >= lo) & (size < hi)
            if len(gi) and len(size):
                keep |= box_iou(d["boxes"], gi[:, :4]).max(1).values >= 0.5
                confident = (d["classes"][None] == gi[:, 4:5].long()) & (d["scores"] > tau)[None]
                hit += int(((box_iou(gi[:, :4], d["boxes"]) >= 0.5) & confident).any(1).sum())
            kept.append({k: d[k][keep] for k in ("boxes", "scores", "classes")})
            signs.append(gi)
            ignores.append(torch.cat([ig, g[~inside][:, :4]]))
        n = sum(len(g) for g in signs)
        aps = ap_per_class(*match_records(kept, signs, ignores, len(data.classes)))
        out |= {f"mAP50_{name}": mean(aps.values()), f"recall_tau_{name}": hit / max(n, 1), f"n_signs_{name}": n}
    return out


def summarize(dets, data, tau, all_ious=True):
    """The values reported in the paper for one set of detections."""
    aps = average_precision(dets, data)
    out = {
        "tau": tau,
        "mAP50": mean(aps.values()),
        "mAP50_frequent": mean(aps[c] for c in data.frequent),
        "mAP50_rare": mean(aps[c] for c in data.rare),
    }
    if all_ious:
        by_iou = [mean(average_precision(dets, data, t).values()) for t in IOUS]
        out |= {"AP75": by_iou[5], "mAP50_95": mean(by_iou)}
    with_sign = [i for i, y in enumerate(data.labels) if y > 0]
    return out | {
        "box_recall": box_recall(dets, data.gts),
        "image_error": image_error(dets, data.labels, tau),
        "class_error": image_error([dets[i] for i in with_sign], [data.labels[i] for i in with_sign], tau),
        "false_positives_per_image": false_positives_per_image(dets, data, tau),
        **band_metrics(dets, data, tau),
    }


SIGN_COLUMNS = ["image", "sign", "size", "n_signs", "class", "window_iou"]
SIGN_COLUMNS += ["det_iou_any", "det_iou_correct", "det_iou_any_tau", "det_iou_correct_tau"]


def sign_rows(dets, data, tau):
    """For each sign: the best IoU with an evaluated window and with a detection, of any or of the correct class, at
    any score or above tau."""
    rows = []
    for n, (d, g) in enumerate(zip(dets, data.gts)):
        if not len(g):
            continue
        iou = box_iou(g[:, :4], d["boxes"])
        correct = d["classes"][None] == g[:, 4:5].long()
        above = (d["scores"] > tau)[None].expand_as(correct)
        masks = (torch.ones_like(correct), correct, above, correct & above)
        columns = [box_iou(g[:, :4], d["windows"]).max(1).values if len(d["windows"]) else torch.zeros(len(g))]
        columns += [(iou * m).max(1).values if len(d["boxes"]) else torch.zeros(len(g)) for m in masks]
        for i, size in enumerate(box_side(g).tolist()):
            values = [round(float(c[i]), 4) for c in columns]
            rows.append([n, i, round(size, 2), len(g), int(g[i, 4])] + values)
    return rows


# --------------------------------------------------------------------------------- running a detector
def cpu(d):
    return {k: v.cpu() for k, v in d.items()}


@torch.no_grad()
def detect_all(model, data, seed=0, batch=4, **kw):
    """Detections of a model on every image of an EvalSet; kw is passed to model.detect."""
    model.eval()
    torch.manual_seed(seed)
    dets = []
    for i in range(0, len(data.images), batch):
        dets += [cpu(d) for d in model.detect(to_input(data.images[i : i + batch]), **kw)]
    return dets


def detection_map(model, data, **kw):
    return mean(average_precision(detect_all(model, data, **kw), data).values())


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
