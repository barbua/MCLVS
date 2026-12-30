#!/usr/bin/env python
"""Evaluate trained models on the MTSD test images.

    python scripts/evaluate.py runs/mc_yolov8s_sp* runs/yolov8s_sp* --out results/mtsd
    python scripts/evaluate.py runs/mc_yolov8s_sp0 --configs mc@128:5,wor@m128:5,argmax@128:2,oracle@128:2

For each run it writes to <out>/<run>/:
  summary.csv      one row per window-selection rule and random draw: mAP@0.5, AP@0.75, mAP@0.5:0.95 (first draw), image
                   error, false positives per image, size bands, windows per image, time per image
  signs.csv.gz     one row per rule, draw and sign: best IoU with a window and with a detection
  dets_*.pt        the detections of every image
The rules of the 5-scale Monte Carlo models are described in mclvs/selection.py; `:5` means five random draws. The other
models have the rule `all`, and the 1-scale Monte Carlo model also has `mc@N`.

Everything is chosen on the held-out images: the checkpoint (run.json), the sampling temperature T (for N = 16; written
to run.json if it is not there yet), and, for each rule, the score threshold tau with the lowest image error.
"""

import argparse
import csv
import gzip
import os
import time
from collections import defaultdict

import numpy as np
import torch

from mclvs.data import SignDataset, to_input
from mclvs.metrics import (
    SIGN_COLUMNS,
    best_threshold,
    detect_all,
    detection_map,
    mean,
    sign_rows,
    summarize,
    write_csv,
)
from mclvs.runs import load_model, read_run, samples_of, update_run
from mclvs.selection import Proposals, draw_seed, make_generator

TEMPERATURES = (1.0, 0.5, 0.33, 0.25)
DEFAULT = {
    "mc": "mc@16:5,mc@64:5,mc@128:5,top@512,all",
    "hybrid": "mc@16:5,mc@64:5,mc@128:5,top@512,all",
    "mc_1scale": "mc@16:5,mc@64:5,mc@128:5,all",
}


def choose_temperature(run, model, heldout):
    """The temperature with the best held-out mAP@0.5 for N = 16 (mean of two draws)."""
    score = {T: mean(detection_map(model, heldout, N=16, T=T, seed=s) for s in range(2)) for T in TEMPERATURES}
    T = max(score, key=score.get)
    update_run(run, T=T, heldout_mAP50_by_T=score)
    return T


def parse_configs(text):
    """'mc@128:5,top@512' -> [('mc@128', 0), ..., ('mc@128', 4), ('top@512', 0)]"""
    out = []
    for item in text.split(","):
        name, _, draws = item.partition(":")
        out += [(name, d) for d in range(int(draws or 1))]
    return out


@torch.no_grad()
def scale_prior(model, heldout, T):
    """Mean of q(k | i, j) under p(i, j) over the held-out images."""
    total = 0
    for image in heldout.images:
        p = Proposals(model, to_input(image), T)
        total = total + (p.p.view(p.h, p.w, 1) * p.log_q.exp()).sum((0, 1))
    return total / len(heldout)


@torch.no_grad()
def run_rules(model, data, configs, T, prior, seed):
    """Detections and times (ms) of every (rule, draw) of a 5-scale model, with one proposal pass per image."""
    dets, ms = defaultdict(list), defaultdict(list)
    for n, image in enumerate(data.images):
        x = to_input(image)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        p = Proposals(model, x, T)
        torch.cuda.synchronize()
        proposal_time = time.perf_counter() - t0
        for config, draw in configs:
            s = draw_seed(draw, n, seed)
            rule_arg = config.partition("@")[2]
            matched = len(p.sample(int(rule_arg[1:]), make_generator(s))) if rule_arg.startswith("m") else None
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            windows, dense = p.select(config, make_generator(s), prior, data.gts[n].cuda(), matched)
            if dense:
                p._dense = None  # the zoomed maps are part of the time of each rule
            dets[config, draw].append(p.detect(windows, dense))
            ms[config, draw].append(1000 * (proposal_time + time.perf_counter() - t0))
    return dets, ms


@torch.no_grad()
def run_detector(model, data, configs, T, seed):
    """The same for the other models, with their `detect` method."""
    dets, ms = {}, {}
    for config, draw in configs:
        N = samples_of(config)
        dets[config, draw] = detect_all(model, data, seed + draw, N=N, T=T)
        times = []
        for image in data.images[:60]:
            x = to_input(image)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.detect(x, N=N, T=T)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - t0))
        ms[config, draw] = times
    return dets, ms


def evaluate(run, configs, dataset, step, out):
    info = read_run(run)
    heldout, test = dataset.load("heldout", step), dataset.load("test", step)
    model = load_model(run, len(dataset.classes))
    kind = info["model"]
    configs = parse_configs(configs or DEFAULT.get(kind, "all"))
    T = 1.0
    if kind in DEFAULT:
        T = info.get("T") or choose_temperature(run, model, heldout)
    first = [(c, 0) for c in dict.fromkeys(c for c, _ in configs)]
    if kind in ("mc", "hybrid"):
        prior = scale_prior(model, heldout, T) if any(c.startswith("prior") for c, _ in first) else None
        tuning, _ = run_rules(model, heldout, first, T, prior, seed=7)
        dets, ms = run_rules(model, test, configs, T, prior, seed=1000)
    else:
        tuning, _ = run_detector(model, heldout, first, T, seed=0)
        dets, ms = run_detector(model, test, configs, T, seed=100)
    taus = {c: best_threshold(tuning[c, 0], heldout.labels) for c, _ in first}

    os.makedirs(out, exist_ok=True)
    rows = []
    with gzip.open(os.path.join(out, "signs.csv.gz"), "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "draw"] + SIGN_COLUMNS)
        for (config, draw), d in dets.items():
            row = {"config": config, "draw": draw, "T": T} | summarize(d, test, taus[config], all_ious=draw == 0)
            row["windows"] = mean(len(x["windows"]) for x in d)
            if "n_zoomed" in d[0]:
                row["zoomed_windows"] = mean(x["n_zoomed"] for x in d)
            times = ms[config, draw][5:]
            row |= {"ms_median": float(np.median(times)), "ms_p95": float(np.percentile(times, 95))}
            rows.append(row)
            writer.writerows([config, draw, *r] for r in sign_rows(d, test, taus[config]))
            slim = [{k: x[k] for k in ("boxes", "scores", "classes")} for x in d]
            torch.save(slim, os.path.join(out, f"dets_{config.replace('@', '_')}_d{draw}.pt"))
            print(f"{os.path.basename(out)} {config} draw {draw}: mAP@0.5 {row['mAP50']:.4f}", flush=True)
    write_csv(os.path.join(out, "summary.csv"), rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/mtsd")
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--configs", help="window-selection rules, e.g. mc@128:5,top@512 (default: those of the paper)")
    ap.add_argument("--step", type=int, default=1, help="use every step-th image (for tests)")
    args = ap.parse_args()
    for run in args.runs:
        run = run.rstrip("/")
        dataset = SignDataset(read_run(run)["split"], args.data)
        evaluate(run, args.configs, dataset, args.step, os.path.join(args.out, os.path.basename(run)))


if __name__ == "__main__":
    main()
