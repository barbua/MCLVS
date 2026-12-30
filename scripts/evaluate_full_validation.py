#!/usr/bin/env python
"""Run models on the complete MTSD validation split (5,320 images) and save the detections.

    python scripts/evaluate_full_validation.py runs/mc_yolov8s_sp* --configs mc@128,top@512
    python scripts/evaluate_full_validation.py runs/dense_yolov8s_sp* runs/yolov8s_sp*

The images come from data/build_full_validation.py. score_full_validation.py computes the metrics.
"""

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader, Dataset

from mclvs.data import load_rgb
from mclvs.metrics import cpu
from mclvs.results import file_name
from mclvs.runs import load_model, read_run
from mclvs.selection import Proposals, draw_seed, make_generator


class ImageFiles(Dataset):
    def __init__(self, folder, keys):
        self.paths = [os.path.join(folder, k + ".jpg") for k in keys]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(load_rgb(self.paths[i]).copy()).permute(2, 0, 1)


def image_loader(folder, keys, workers=4):
    """Network inputs of single images."""
    for x in DataLoader(ImageFiles(folder, keys), batch_size=1, num_workers=workers, pin_memory=True):
        yield x.cuda(non_blocking=True).float() / 255.0


@torch.no_grad()
def detect_configs(model, images, configs, T):
    """{config: detections}; configs is ["all"] for the models without proposals."""
    out = {c: [] for c in configs}
    for n, x in enumerate(images):
        if configs == ["all"]:
            d = cpu(model.detect(x)[0])
            del d["windows"]  # every window was evaluated
            out["all"].append(d)
            continue
        p = Proposals(model, x, T)
        for c in configs:
            d = p.detect(*p.select(c, make_generator(draw_seed(0, n))))
            out[c].append({k: d[k] for k in ("boxes", "scores", "classes", "windows")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--configs", default="all", help="window-selection rules (mclvs/selection.py)")
    ap.add_argument("--data", default="data/mtsd_full_val")
    ap.add_argument("--list", default="annotations/mtsd_full_val.json")
    ap.add_argument("--out", default="results/full_val/detections")
    ap.add_argument("--limit", type=int, help="number of images (for tests)")
    args = ap.parse_args()
    with open(args.list) as f:
        images = json.load(f)
    keys = [it["key"] for it in images["images"]][: args.limit]
    for run in args.runs:
        run = run.rstrip("/")
        model = load_model(run, len(images["classes"]))
        T = read_run(run).get("T", 1.0)
        out = os.path.join(args.out, os.path.basename(run))
        os.makedirs(out, exist_ok=True)
        dets = detect_configs(model, image_loader(args.data, keys), args.configs.split(","), T)
        for config, d in dets.items():
            torch.save(d, os.path.join(out, file_name(config)))
        print(out, flush=True)


if __name__ == "__main__":
    main()
