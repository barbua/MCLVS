#!/usr/bin/env python
"""Train the YOLO baselines with Ultralytics, from COCO weights, and select the checkpoint on the held-out images.

    python scripts/train_yolo.py --model yolov8s --split splits/mtsd_sp0 --yolo_data data/yolo_mtsd_sp0 \\
        --out runs/yolov8s_sp0

--yolo_data is the copy of the training images made by data/make_yolo_dataset.py. The settings are Ultralytics'
defaults, except: input size 1280, 150 epochs, batch 8, SGD with learning rate 0.01, and no horizontal flips (a
mirrored speed-limit sign is not a sign). Checkpoints are saved every 10 epochs; as for the other models, the one with
the best held-out mAP@0.5 on the original images is used.
"""

import argparse
import glob
import os
import re

from mclvs.data import MTSD_IMAGES, MTSD_TARGETS, SignDataset
from mclvs.dc_yolov8 import make_initial_checkpoint
from mclvs.metrics import detection_map
from mclvs.runs import update_run
from mclvs.yolo import YoloDetector


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("yolov8n", "yolov8s", "dc_yolov8s"), required=True)
    ap.add_argument("--freeze", type=int, default=0, help="freeze the first layers: 5 or 10 in the paper")
    ap.add_argument("--split", required=True)
    ap.add_argument("--yolo_data", required=True, help="folder with dataset.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/mtsd", help="original images, for the checkpoint selection")
    ap.add_argument("--images", default=MTSD_IMAGES)
    ap.add_argument("--targets", default=MTSD_TARGETS)
    ap.add_argument("--weights", default="weights/yolo", help="folder with the COCO weights yolov8n.pt, yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set (for tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select_only", action="store_true", help="only select the checkpoint of a trained model")
    return ap.parse_args()


def train(args):
    from ultralytics import YOLO

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    if args.model == "dc_yolov8s":
        weights = os.path.join(out, "initial.pt")
        copied = make_initial_checkpoint(os.path.join(args.weights, "yolov8s.pt"), weights)
        print(f"{copied} tensors initialized from COCO")
    else:
        weights = os.path.join(args.weights, args.model + ".pt")
    YOLO(weights).train(
        data=os.path.join(args.yolo_data, "dataset.yaml"),
        epochs=args.epochs,
        imgsz=1280,
        batch=args.batch_size,
        workers=args.workers,
        seed=args.seed,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        fliplr=0.0,
        save_period=10,
        fraction=args.fraction,
        freeze=args.freeze or None,
        project=os.path.dirname(out),
        name=os.path.basename(out),
        exist_ok=True,
        pretrained=True,
        plots=False,
        deterministic=False,
    )


def checkpoints(run):
    """The checkpoints saved every 10 epochs, without the one after the first epoch, and the last one."""
    paths = {int(re.search(r"epoch(\d+)\.pt", p)[1]): p for p in glob.glob(os.path.join(run, "weights", "epoch*.pt"))}
    return [paths[e] for e in sorted(paths) if e > 0] + [os.path.join(run, "weights", "last.pt")]


def main():
    args = parse_args()
    if not args.select_only:
        train(args)
    heldout = SignDataset(args.split, args.data, args.images, args.targets).load("heldout")
    best = None
    for path in checkpoints(args.out):
        model = YoloDetector(path)
        score = detection_map(model, heldout)
        print(f"epoch {model.epoch}: held-out mAP@0.5 {score:.4f}", flush=True)
        if best is None or score > best[0]:
            best = (score, os.path.relpath(path, args.out), model.epoch)
    training = {k: getattr(args, k) for k in ("model", "freeze", "epochs", "batch_size", "seed")}
    update_run(args.out, model="yolo", split=args.split, training=training)
    update_run(args.out, checkpoint=best[1], epoch=best[2], heldout_mAP50=best[0])


if __name__ == "__main__":
    main()
