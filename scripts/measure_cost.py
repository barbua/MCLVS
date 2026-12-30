#!/usr/bin/env python
"""Latency, FLOPs, peak GPU memory and GPU energy per image, one image at a time.

    python scripts/measure_cost.py runs/mc_yolov8s_sp0 --configs mc@16,mc@128,top@512,all --out out/cost_mc.csv
    python scripts/measure_cost.py runs/yolov8s_sp0 runs/dense_yolov8s_sp0 runs/faster_rcnn_sp0 --energy 30

Times are measured after five warm-up images with the GPU synchronized, from the image on the GPU to the detections.
For the 5-scale Monte Carlo models the stages are also timed, in a separate pass. FLOPs count convolutions and matrix
products. The peak memory includes the weights and one image. --energy S runs each model for S seconds and reads the
energy counter of the GPU, which covers the complete board; idle power is measured first.
"""

import argparse
import os
import time
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from mclvs.data import SignDataset, to_input
from mclvs.metrics import mean, write_csv
from mclvs.runs import load_model, read_run, samples_of
from mclvs.selection import Proposals, select_and_detect

WARMUP = 5
STAGES = {  # method -> name of the stage
    "level_maps": "trunk",
    "proposal_maps": "proposal_maps",
    "head_maps": "window_head",
    "zoomed_features": "zoomed_patches",
    "window_features": "feature_lookup",
    "predict": "classification",
    "postprocess": "postprocessing",
    "select": "selection",
}


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class StageTimer:
    """Adds up the time spent in the methods of STAGES, without that of nested stages."""

    def __init__(self, model):
        self.owners = [(Proposals if m == "select" else model, m, name) for m, name in STAGES.items()]
        self.total, self.nested = defaultdict(float), [0.0]

    def _wrap(self, method, name):
        def timed(*args, **kw):
            self.nested.append(0.0)
            t0 = now()
            out = method(*args, **kw)
            t = 1000 * (now() - t0)
            self.total[name] += t - self.nested.pop()
            self.nested[-1] += t
            return out

        return timed

    def __enter__(self):
        for owner, method, name in self.owners:
            setattr(owner, method, self._wrap(getattr(owner, method), name))
        return self

    def __exit__(self, *_):
        for owner, method, _ in self.owners[:-1]:
            delattr(owner, method)  # the method of the class is visible again
        Proposals.select = SELECT


SELECT = Proposals.select


def make_detect(model, kind, config, T):
    """A function that detects the signs in one input image."""
    if kind in ("mc", "hybrid"):
        return lambda x: select_and_detect(model, x, T, config, seed=0)
    N = samples_of(config)
    return lambda x: model.detect(x, N=N, T=T)


def measure(detect, images, energy_seconds, idle_power):
    """detect: function of an input image."""
    ms, memory, flops = [], [], []
    for image in images:
        x = to_input(image)
        torch.cuda.reset_peak_memory_stats()
        t0 = now()
        detect(x)
        ms.append(1000 * (now() - t0))
        memory.append(torch.cuda.max_memory_allocated() / 2**20)
    for image in images[:20]:
        with FlopCounterMode(display=False) as counter:
            detect(to_input(image))
        flops.append(counter.get_total_flops() / 1e9)
    out = {"ms_median": float(np.median(ms[WARMUP:])), "ms_p95": float(np.percentile(ms[WARMUP:], 95))}
    out |= {"GFLOPs": mean(flops), "peak_memory_MB": max(memory)}
    if energy_seconds:
        inputs = [to_input(image) for image in images[:80]]
        n, t0, e0 = 0, now(), energy()
        while now() - t0 < energy_seconds:
            for x in inputs:
                detect(x)
            n += len(inputs)
        seconds, joules = now() - t0, energy() - e0
        out |= {"J_per_image": joules / n, "J_above_idle": (joules - idle_power * seconds) / n}
    return out


def energy():
    """Energy used by the GPU since the driver was loaded, in joules."""
    import pynvml

    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex(0)) / 1000


def measure_idle_power(seconds=20):
    now()
    time.sleep(5)
    t0, e0 = time.perf_counter(), energy()
    time.sleep(seconds)
    return (energy() - e0) / (time.perf_counter() - t0)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--configs", default="mc@16,mc@64,mc@128,top@512,all", help="rules for the Monte Carlo models")
    ap.add_argument("--fp16", action="store_true", help="YOLO: 16-bit weights; Faster R-CNN: 16-bit autocast")
    ap.add_argument("--energy", type=float, default=0, metavar="S")
    ap.add_argument("--step", type=int, default=8, help="use every step-th test image")
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--out", default="out/cost.csv")
    args = ap.parse_args()
    dataset = SignDataset("splits/mtsd_sp0", args.data)
    images = dataset.load("test", args.step).images
    idle = measure_idle_power() if args.energy else 0.0
    rows = []
    for run in args.runs:
        info = read_run(run)
        kind, T = info["model"], info.get("T", 1.0)
        model = load_model(run, len(dataset.classes), half=args.fp16)
        parameters = list(model.parameters())
        size = {
            "parameters": sum(p.numel() for p in parameters),
            "weights_MB": sum(p.numel() * p.element_size() for p in parameters) / 2**20,
        }
        half = args.fp16 and kind == "faster_rcnn"
        configs = args.configs.split(",") if kind.startswith(("mc", "hybrid")) else ["all"]
        if kind == "mc_1scale":
            configs = [c for c in configs if c == "all" or c.startswith("mc@")]
        for config in configs:
            detect = make_detect(model, kind, config, T)
            with torch.autocast("cuda", dtype=torch.bfloat16) if half else nullcontext():
                row = {"model": os.path.basename(run.rstrip("/")), "config": config, "fp16": args.fp16} | size
                row |= measure(detect, images, args.energy, idle)
            if kind in ("mc", "hybrid"):
                with StageTimer(model) as timer:
                    for n, image in enumerate(images):
                        if n == WARMUP:
                            timer.total.clear()
                        detect(to_input(image))
                row |= {f"ms_{k}": v / (len(images) - WARMUP) for k, v in timer.total.items()}
            rows.append(row)
            print("  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
