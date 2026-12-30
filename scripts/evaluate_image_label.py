#!/usr/bin/env python
"""Evaluate the image-label models.

    python scripts/evaluate_image_label.py runs/ats_dinov3_sp* runs/mixture_dinov3_sp* --out results/mtsd

Of the saved checkpoints, the one with the lowest held-out image error is used (the earliest, if several are equal).
Writes <out>/<run>/image_errors.json: the image error over all test images and the class error over the images with a
sign, for five random draws.
"""

import argparse
import glob
import os
import re

import numpy as np
import torch

from mclvs.data import SignDataset, to_input
from mclvs.image_label import MODELS, checkpoint_path
from mclvs.runs import load_checkpoint, read_run, update_run, write_json


@torch.no_grad()
def predict(model, images, seed, batch=8):
    torch.manual_seed(seed)
    parts = [model(to_input(images[i : i + batch]))[0].argmax(1).cpu() for i in range(0, len(images), batch)]
    return torch.cat(parts).numpy()


def evaluate(run, args):
    info = read_run(run)
    dataset = SignDataset(info["split"], args.data)
    model = MODELS[info["model"]](len(dataset.classes), info["training"]["trunk"]).cuda().eval()
    heldout, test = dataset.load("heldout", args.step), dataset.load("test", args.step)
    epochs = sorted(int(re.search(r"e(\d+)\.pt", p)[1]) for p in glob.glob(os.path.join(run, "weights_e*.pt")))
    errors = {}
    for epoch in epochs:
        load_checkpoint(model, checkpoint_path(run, epoch))
        errors[epoch] = float((predict(model, heldout.images, 1000) != heldout.labels).mean())
        print(f"epoch {epoch}: held-out image error {errors[epoch]:.4f}", flush=True)
    best = min(errors, key=lambda e: (errors[e], e))
    if len(epochs) > 1:
        update_run(run, epoch=best, checkpoint=os.path.basename(checkpoint_path(run, best)), heldout_errors=errors)
    load_checkpoint(model, checkpoint_path(run, best))
    labels = np.array(test.labels)
    wrong = np.array([predict(model, test.images, 100 + d) != labels for d in range(args.draws)])
    image, cls = wrong.mean(1), wrong[:, labels > 0].mean(1)
    result = {
        "epoch": best,
        "image_error": float(image.mean()),
        "class_error": float(cls.mean()),
        "image_error_draws": image.tolist(),
        "class_error_draws": cls.tolist(),
    }
    out = os.path.join(args.out, os.path.basename(run))
    os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "image_errors.json"), result)
    print(f"{run}: test image error {image.mean():.4f}, class error {cls.mean():.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/mtsd")
    ap.add_argument("--data", default="data/mtsd")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--step", type=int, default=1, help="use every step-th image (for tests)")
    args = ap.parse_args()
    for run in args.runs:
        evaluate(run.rstrip("/"), args)


if __name__ == "__main__":
    main()
