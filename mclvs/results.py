"""Saved results: detections and summaries of the runs, and the paired bootstrap."""

import csv
import os
import re

import numpy as np
import torch

from .metrics import ap_per_class, mean


def file_name(config, draw=0):
    return f"dets_{config.replace('@', '_')}_d{draw}.pt"


def load_detections(folder, config, draw=0):
    return torch.load(os.path.join(folder, file_name(config, draw)), weights_only=True)


def read_summary(folder, config, draws=None):
    """The rows of summary.csv for one window-selection rule, with numbers converted."""
    with open(os.path.join(folder, "summary.csv"), newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["config"] == config]
    assert rows, (folder, config)
    rows.sort(key=lambda r: int(r["draw"]))
    return [{k: v if k == "config" else float(v) if v else None for k, v in r.items()} for r in rows[:draws]]


def split_name(run):
    """'mc_yolov8s_sp3' -> ('mc_yolov8s', 3)"""
    name, k = re.fullmatch(r"(.+)_sp(\d+)", os.path.basename(run.rstrip("/"))).groups()
    return name, int(k)


def resamples(n_images, B, seed=0):
    """How often each image is drawn in B bootstrap samples."""
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.bincount(rng.integers(0, n_images, n_images), minlength=n_images).astype(float)


def bootstrap_map(records, n_signs, B, classes=None):
    """mAP of B image resamples, the same for every model; classes: restrict the mean to these classes."""
    out = []
    for w in resamples(len(n_signs), B):
        aps = ap_per_class(records, n_signs, w)
        out.append(mean(a for c, a in aps.items() if classes is None or c in classes))
    return np.array(out)


def interval(values):
    """95% percentile interval."""
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return float(lo), float(hi)
